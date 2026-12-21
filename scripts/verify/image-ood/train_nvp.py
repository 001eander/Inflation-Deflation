#!/usr/bin/env python
"""Train one CIFAR-10 / SVHN single-class Real NVP detection model.

Protocol follows experiments/image-ood/01-noise-variance and 02-gaussian-grid:
  * target class label 1, fixed split seed 1224, 10% validation
  * 20 epochs, batch 100, AdamW lr 3e-4, weight decay 1e-6, cosine schedule
  * noise added at raw 8-bit pixel scale only during training
  * best checkpoint by clean target-class validation NLL per dimension
  * report macro and pooled AUROC over the nine negative classes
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate import evaluate_nvp
from image_common import (
    gpu_name,
    noisy_normalize_pixels,
    normalize_pixels,
    nvp_run_id,
    write_json,
)
from image_data import (
    DEFAULT_DATA_ROOT,
    PIXEL_LOG_SCALE,
    load_dataset,
)
from image_flows import ImageRealNVP, standard_normal_log_prob

DEFAULT_BATCH_SIZE = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cifar10", "svhn"], required=True)
    parser.add_argument(
        "--noise", choices=["none", "gaussian", "uniform"], default="none"
    )
    parser.add_argument("--variance", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--blocks-per-scale", type=int, default=4)
    parser.add_argument("--hidden-layers", type=int, default=1)
    parser.add_argument("--scale-clip", type=float, default=1.0)
    parser.add_argument(
        "--zero-init",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="zero-initialise coupling output layers (identity at start)",
    )
    parser.add_argument("--eval-batch-size", type=int, default=500)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true", help="allow running without CUDA")
    return parser.parse_args()


def validation_nll_per_dim(
    model: ImageRealNVP,
    val_raw: torch.Tensor,
    batch_size: int = 500,
) -> float:
    """Scaled-coordinate validation NLL per dimension (natural log)."""
    model.eval()
    dims = int(np.prod(val_raw.shape[1:]))
    total = 0.0
    with torch.no_grad():
        for start in range(0, val_raw.shape[0], batch_size):
            x = normalize_pixels(val_raw[start : start + batch_size])
            z, logdet = model.forward(x)
            logp = standard_normal_log_prob(z) + logdet
            total += float((-(logp / dims)).sum().item())
    return total / val_raw.shape[0]


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() and not args.cpu:
        raise SystemExit("CUDA is required unless --cpu is given")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.noise == "none" and args.variance != 0:
        raise SystemExit("--noise none requires --variance 0")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = nvp_run_id(args.dataset, args.noise, args.variance, args.seed, args.epochs)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    data = load_dataset(args.dataset, args.data_root)
    print(
        f"run={run_id} train={len(data.train)} val={len(data.val)} "
        f"test={len(data.test)} pos_test={data.n_positive_test} device={device}",
        flush=True,
    )

    train_raw = torch.from_numpy(data.train).to(device)
    val_raw = torch.from_numpy(data.val).to(device)

    model = ImageRealNVP(
        width=args.width,
        blocks_per_scale=args.blocks_per_scale,
        hidden_layers=args.hidden_layers,
        scale_clip=args.scale_clip,
        zero_init=args.zero_init,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params}", flush=True)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    dims = int(np.prod(data.train.shape[1:]))
    n_train = len(data.train)
    perm_rng_seed = args.seed

    epochs_path = out_dir / "epochs.csv"
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    noise_gen = torch.Generator(device=device)

    started = time.perf_counter()
    with epochs_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "epoch", "lr", "train_nll_per_dim", "val_nll_per_dim"])
        for epoch in range(1, args.epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            model.train()
            perm = np.random.default_rng([perm_rng_seed, epoch]).permutation(n_train)
            perm_t = torch.from_numpy(perm).to(device)
            train_sum = 0.0
            seen = 0
            for step, start in enumerate(range(0, n_train, args.batch_size), start=1):
                end = min(start + args.batch_size, n_train)
                idx = perm_t[start:end]
                noise_gen.manual_seed(
                    (args.seed * 1_000_003 + epoch * 10_007 + step) % (2**63 - 1)
                )
                x = noisy_normalize_pixels(
                    train_raw[idx], args.noise, args.variance, noise_gen
                )
                z, logdet = model.forward(x)
                logp = standard_normal_log_prob(z) + logdet
                loss = -(logp / dims).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                train_sum += float(loss.detach().item()) * len(idx)
                seen += len(idx)
            scheduler.step()

            train_nll = train_sum / seen + PIXEL_LOG_SCALE
            val_nll = validation_nll_per_dim(model, val_raw) + PIXEL_LOG_SCALE
            if val_nll < best_val:
                best_val = val_nll
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            writer.writerow(
                [
                    run_id,
                    epoch,
                    f"{lr:.17g}",
                    f"{train_nll:.17g}",
                    f"{val_nll:.17g}",
                ]
            )
            handle.flush()
            print(
                f"epoch={epoch:02d} lr={lr:.8f} train_nll={train_nll:.6f} "
                f"val_nll={val_nll:.6f} best_epoch={best_epoch}",
                flush=True,
            )
    seconds_train = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")

    model.load_state_dict(best_state)
    model.to(device)
    test_raw = torch.from_numpy(data.test).to(device)
    eval_started = time.perf_counter()
    scores, metrics = evaluate_nvp(
        model,
        test_raw,
        data.test_labels,
        data.negative_labels,
        data.negative_names,
        batch_size=args.eval_batch_size,
    )
    seconds_eval = time.perf_counter() - eval_started

    np.save(out_dir / "scores.npy", scores)
    classes_path = out_dir / "classes.csv"
    with classes_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "dataset", "negative", "auroc"])
        for name in data.negative_names:
            writer.writerow(
                [run_id, args.dataset, name, f"{metrics['per_class'][name]:.12g}"]
            )

    config = {
        "kind": "nvp",
        "run": run_id,
        "dataset": args.dataset,
        "noise": args.noise,
        "variance": args.variance,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "width": args.width,
        "blocks_per_scale": args.blocks_per_scale,
        "hidden_layers": args.hidden_layers,
        "scale_clip": args.scale_clip,
        "zero_init": args.zero_init,
        "split_seed": 1224,
        "val_fraction": 0.1,
        "normalization": "(raw + train_noise - 127.5) / 64",
        "selection": "minimum clean validation NLL per dimension",
        "data_root": str(args.data_root),
        "n_train": len(data.train),
        "n_val": len(data.val),
        "n_test": len(data.test),
        "n_positive_test": data.n_positive_test,
    }
    write_json(out_dir / "config.json", config)
    torch.save(
        {
            "state_dict": best_state,
            "config": config,
            "best_epoch": best_epoch,
            "val_nll": best_val,
        },
        out_dir / "checkpoint_best.pt",
    )
    result = {
        **config,
        "params": n_params,
        "best_epoch": best_epoch,
        "val_nll": best_val,
        "macro": metrics["macro"],
        "pooled": metrics["pooled"],
        "per_class": metrics["per_class"],
        "n_positive": metrics["n_positive"],
        "n_test": metrics["n_test"],
        "seconds_train": seconds_train,
        "seconds_eval": seconds_eval,
        "host": socket.gethostname(),
        "gpu": gpu_name(),
        "argv": sys.argv,
    }
    write_json(out_dir / "metrics.json", result)
    print(
        f"done run={run_id} best_epoch={best_epoch} val_nll={best_val:.6f} "
        f"macro={metrics['macro']:.6f} pooled={metrics['pooled']:.6f} "
        f"seconds_train={seconds_train:.1f} seconds_eval={seconds_eval:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
