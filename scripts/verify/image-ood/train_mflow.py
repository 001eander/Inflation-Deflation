#!/usr/bin/env python
"""Train one 64-dimensional M-flow and score it with the archived methods.

Two stages, ten epochs each, following experiments/image-ood/03-mflow:
  M stage: outer two-scale Real NVP learns to reconstruct clean images from the
           first 8x8 channel (64 coordinates) of its output, minimising MSE.
  D stage: freeze the outer flow and fit four affine coupling blocks to the
           64-dimensional coordinate distribution by maximum likelihood.
Scores on the full test split: neg_mse, latent (per-dim log density),
manifold (latent total + negative log volume term) and neg_log_volume.
"""

from __future__ import annotations

import argparse
import csv
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate import evaluate_mflow
from image_common import (
    gpu_name,
    mflow_run_id,
    normalize_pixels,
    write_json,
)
from image_data import DEFAULT_DATA_ROOT, load_dataset
from image_flows import (
    ImageRealNVP,
    LatentFlow,
    flow_log_prob,
    project_u,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cifar10", "svhn"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs-per-stage", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--blocks-per-scale", type=int, default=4)
    parser.add_argument("--outer-hidden-layers", type=int, default=1)
    parser.add_argument("--outer-scale-clip", type=float, default=1.0)
    parser.add_argument(
        "--outer-zero-init", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--inner-blocks", type=int, default=4)
    parser.add_argument("--inner-hidden", type=int, default=128)
    parser.add_argument("--inner-hidden-layers", type=int, default=2)
    parser.add_argument("--inner-scale-clip", type=float, default=1.0)
    parser.add_argument(
        "--inner-zero-init", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--score-batch-size", type=int, default=16)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def encode_u(
    outer: ImageRealNVP, x_raw: torch.Tensor, batch_size: int = 500
) -> torch.Tensor:
    """Compute u (first channel of outer output) for raw images."""
    outer.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, x_raw.shape[0], batch_size):
            x = normalize_pixels(x_raw[start : start + batch_size])
            z, _ = outer.forward(x)
            outputs.append(z[:, 0].reshape(x.shape[0], 64).detach())
    return torch.cat(outputs, dim=0)


def validation_mse(
    outer: ImageRealNVP, val_raw: torch.Tensor, batch_size: int = 500
) -> float:
    outer.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, val_raw.shape[0], batch_size):
            xb = val_raw[start : start + batch_size]
            x = normalize_pixels(xb)
            z, _ = outer.forward(x)
            u = z[:, 0].reshape(xb.shape[0], 64)
            x_hat = project_u(outer, u)
            mse = (x_hat - x).pow(2).mean(dim=(1, 2, 3))
            total += float(mse.sum().item())
    return total / val_raw.shape[0]


def validation_latent_nll(
    inner: LatentFlow, val_u: torch.Tensor, batch_size: int = 500
) -> float:
    inner.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, val_u.shape[0], batch_size):
            u = val_u[start : start + batch_size]
            logp = flow_log_prob(inner, u)
            total += float((-(logp / inner.dim)).sum().item())
    return total / val_u.shape[0]


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() and not args.cpu:
        raise SystemExit("CUDA is required unless --cpu is given")
    if args.dim != 64:
        raise SystemExit("this reproduction fixes the M-flow dimension at 64")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = mflow_run_id(args.dataset, args.seed, args.dim)

    data = load_dataset(args.dataset, args.data_root)
    print(
        f"run={run_id} train={len(data.train)} val={len(data.val)} "
        f"test={len(data.test)} pos_test={data.n_positive_test} device={device}",
        flush=True,
    )
    train_raw = torch.from_numpy(data.train).to(device)
    val_raw = torch.from_numpy(data.val).to(device)
    n_train = len(data.train)

    # ------------------------------------------------------------------ M stage
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    outer = ImageRealNVP(
        width=args.width,
        blocks_per_scale=args.blocks_per_scale,
        hidden_layers=args.outer_hidden_layers,
        scale_clip=args.outer_scale_clip,
        zero_init=args.outer_zero_init,
    ).to(device)
    params_outer = sum(p.numel() for p in outer.parameters())
    optimizer = AdamW(outer.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs_per_stage)

    started_m = time.perf_counter()
    best_mse = float("inf")
    best_m_epoch = 0
    best_outer_state: dict[str, torch.Tensor] | None = None
    epochs_m_path = out_dir / "epochs_M.csv"
    with epochs_m_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["run", "stage", "epoch", "lr", "train_loss", "validation_loss"]
        )
        for epoch in range(1, args.epochs_per_stage + 1):
            lr = optimizer.param_groups[0]["lr"]
            outer.train()
            perm = np.random.default_rng([args.seed, epoch]).permutation(n_train)
            perm_t = torch.from_numpy(perm).to(device)
            train_sum = 0.0
            seen = 0
            for start in range(0, n_train, args.batch_size):
                end = min(start + args.batch_size, n_train)
                idx = perm_t[start:end]
                x = normalize_pixels(train_raw[idx])
                z, _ = outer.forward(x)
                u = z[:, 0].reshape(len(idx), 64)
                x_hat = project_u(outer, u)
                loss = F.mse_loss(x_hat, x)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                train_sum += float(loss.detach().item()) * len(idx)
                seen += len(idx)
            scheduler.step()
            train_loss = train_sum / seen
            val_loss = validation_mse(outer, val_raw)
            if val_loss < best_mse:
                best_mse = val_loss
                best_m_epoch = epoch
                best_outer_state = {
                    key: value.detach().cpu().clone()
                    for key, value in outer.state_dict().items()
                }
            writer.writerow(
                [
                    run_id,
                    "M",
                    epoch,
                    f"{lr:.17g}",
                    f"{train_loss:.17g}",
                    f"{val_loss:.17g}",
                ]
            )
            handle.flush()
            print(
                f"M epoch={epoch:02d} lr={lr:.8f} train_mse={train_loss:.6f} "
                f"val_mse={val_loss:.6f} best_epoch={best_m_epoch}",
                flush=True,
            )
    seconds_m = time.perf_counter() - started_m
    if best_outer_state is None:
        raise RuntimeError("M stage produced no checkpoint")
    outer.load_state_dict(best_outer_state)
    outer.to(device)
    for param in outer.parameters():
        param.requires_grad_(False)

    train_u = encode_u(outer, train_raw)
    val_u = encode_u(outer, val_raw)

    # ------------------------------------------------------------------ D stage
    torch.manual_seed(args.seed)
    inner = LatentFlow(
        dim=args.dim,
        blocks=args.inner_blocks,
        hidden=args.inner_hidden,
        hidden_layers=args.inner_hidden_layers,
        scale_clip=args.inner_scale_clip,
        zero_init=args.inner_zero_init,
    ).to(device)
    params_inner = sum(p.numel() for p in inner.parameters())
    optimizer_d = AdamW(inner.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler_d = CosineAnnealingLR(optimizer_d, T_max=args.epochs_per_stage)

    started_d = time.perf_counter()
    best_latent = float("inf")
    best_d_epoch = 0
    best_inner_state: dict[str, torch.Tensor] | None = None
    epochs_d_path = out_dir / "epochs_D.csv"
    with epochs_d_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["run", "stage", "epoch", "lr", "train_loss", "validation_loss"]
        )
        for epoch in range(1, args.epochs_per_stage + 1):
            lr = optimizer_d.param_groups[0]["lr"]
            inner.train()
            perm = np.random.default_rng([args.seed, 7919, epoch]).permutation(n_train)
            perm_t = torch.from_numpy(perm).to(device)
            train_sum = 0.0
            seen = 0
            for start in range(0, n_train, args.batch_size):
                end = min(start + args.batch_size, n_train)
                u = train_u[perm_t[start:end]]
                logp = flow_log_prob(inner, u)
                loss = -(logp / inner.dim).mean()
                optimizer_d.zero_grad(set_to_none=True)
                loss.backward()
                optimizer_d.step()
                train_sum += float(loss.detach().item()) * len(u)
                seen += len(u)
            scheduler_d.step()
            train_loss = train_sum / seen
            val_loss = validation_latent_nll(inner, val_u)
            if val_loss < best_latent:
                best_latent = val_loss
                best_d_epoch = epoch
                best_inner_state = {
                    key: value.detach().cpu().clone()
                    for key, value in inner.state_dict().items()
                }
            writer.writerow(
                [
                    run_id,
                    "D",
                    epoch,
                    f"{lr:.17g}",
                    f"{train_loss:.17g}",
                    f"{val_loss:.17g}",
                ]
            )
            handle.flush()
            print(
                f"D epoch={epoch:02d} lr={lr:.8f} train_nll={train_loss:.6f} "
                f"val_nll={val_loss:.6f} best_epoch={best_d_epoch}",
                flush=True,
            )
    seconds_d = time.perf_counter() - started_d
    if best_inner_state is None:
        raise RuntimeError("D stage produced no checkpoint")
    inner.load_state_dict(best_inner_state)
    inner.to(device)

    # ------------------------------------------------------------- test scoring
    test_raw = torch.from_numpy(data.test).to(device)
    scores, method_metrics, eval_info = evaluate_mflow(
        outer,
        inner,
        test_raw,
        data.test_labels,
        data.negative_labels,
        data.negative_names,
        batch_size=args.score_batch_size,
    )
    np.savez(out_dir / "scores.npz", **scores)
    classes_path = out_dir / "classes.csv"
    with classes_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "method", "negative", "auroc"])
        for method, result in method_metrics.items():
            for name in data.negative_names:
                writer.writerow(
                    [run_id, method, name, f"{result['per_class'][name]:.12g}"]
                )

    config = {
        "kind": "mflow",
        "run": run_id,
        "dataset": args.dataset,
        "seed": args.seed,
        "dim": args.dim,
        "epochs_per_stage": args.epochs_per_stage,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "width": args.width,
        "blocks_per_scale": args.blocks_per_scale,
        "outer_hidden_layers": args.outer_hidden_layers,
        "outer_scale_clip": args.outer_scale_clip,
        "outer_zero_init": args.outer_zero_init,
        "inner_blocks": args.inner_blocks,
        "inner_hidden": args.inner_hidden,
        "inner_hidden_layers": args.inner_hidden_layers,
        "inner_scale_clip": args.inner_scale_clip,
        "inner_zero_init": args.inner_zero_init,
        "score_batch_size": args.score_batch_size,
        "split_seed": 1224,
        "val_fraction": 0.1,
        "normalization": "(raw - 127.5) / 64",
        "selection": "M stage min validation MSE; D stage min validation latent NLL",
        "data_root": str(args.data_root),
        "n_train": len(data.train),
        "n_val": len(data.val),
        "n_test": len(data.test),
        "n_positive_test": data.n_positive_test,
    }
    write_json(out_dir / "config.json", config)
    torch.save(
        {
            "state_dict": best_outer_state,
            "config": config,
            "best_epoch": best_m_epoch,
            "val_mse": best_mse,
        },
        out_dir / "checkpoint_outer.pt",
    )
    torch.save(
        {
            "state_dict": best_inner_state,
            "config": config,
            "best_epoch": best_d_epoch,
            "val_nll_per_dim": best_latent,
        },
        out_dir / "checkpoint_inner.pt",
    )
    result = {
        **config,
        "params_outer": params_outer,
        "params_inner": params_inner,
        "params_total": params_outer + params_inner,
        "best_epoch_M": best_m_epoch,
        "val_mse": best_mse,
        "best_epoch_D": best_d_epoch,
        "val_latent_nll": best_latent,
        "methods": method_metrics,
        "eval_info": eval_info,
        "seconds_M": seconds_m,
        "seconds_D": seconds_d,
        "seconds_eval": eval_info["seconds"],
        "seconds_total": seconds_m + seconds_d + eval_info["seconds"],
        "host": socket.gethostname(),
        "gpu": gpu_name(),
        "argv": sys.argv,
    }
    write_json(out_dir / "metrics.json", result)
    summary = " ".join(
        f"{method}={method_metrics[method]['macro']:.6f}"
        for method in ("latent", "manifold", "neg_mse", "neg_log_volume")
    )
    print(
        f"done run={run_id} best_M={best_m_epoch} best_D={best_d_epoch} {summary} "
        f"seconds_total={result['seconds_total']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
