#!/usr/bin/env python
"""Evaluate saved sphere/correlated checkpoints on the official KS grid.

Diagnostic only: this reads an official run directory, loads one or more
checkpoints into a fresh BNAF, and calls the official `calculate_KS_stats`.
Outputs go to a separate directory so the official run artifacts are untouched.

Example:
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_checkpoints.py \
      --run-dir outputs/sphere_correlated/sphere/correlated/normal/sig2_0.001_seed_2 \
      --output-dir outputs/diagnostics/checkpoint_eval/nid_sig2_0.001_seed_2 \
      --noise-type normal --sig2 0.001 --seed 2
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# The official modules live at the repository root; this script lives in scripts/.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets import load_simulator
from main_cluster import calculate_KS_stats
from models import BlockNeuralAutoregressiveFlow as BNAF


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--noise-type", required=True, help="normal, gaussian, or FOM")
    parser.add_argument("--sig2", type=float, required=True)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--precision", type=int, default=500)
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=["checkpoint_best.pt", "checkpoint.pt"],
    )
    return parser.parse_args()


def build_args(cli, device):
    return argparse.Namespace(
        dataset="sphere",
        latent_distribution="correlated",
        noise_type=cli.noise_type,
        sig2=cli.sig2,
        data_dim=3,
        hidden_dim=210,
        n_hidden=6,
        batch_size=200,
        seed=cli.seed,
        cuda=cli.cuda,
        device=device,
        output_dir=str(cli.output_dir),
        calculate_KS=True,
        plot=False,
        debug=False,
    )


def main():
    cli = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA is required to evaluate checkpoints")
    device = torch.device(f"cuda:{cli.cuda}")

    args = build_args(cli, device)
    simulator = load_simulator(args)
    model = BNAF(args.data_dim, args.n_hidden, args.hidden_dim).to(device)

    cli.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in cli.checkpoints:
        path = cli.run_dir / name
        if not path.is_file():
            print(f"missing checkpoint: {path}")
            summary.append((name, None, None))
            continue
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        step = checkpoint.get("step")
        out_dir = cli.output_dir / name.removesuffix(".pt")
        out_dir.mkdir(parents=True, exist_ok=True)
        args.output_dir = str(out_dir)

        print(f"=== {name} step={step} -> {out_dir}", flush=True)
        calculate_KS_stats(args, model, simulator, precision=cli.precision, tag="diag")
        ks = float(np.asarray(np.load(out_dir / "KS_diag.npy")).item())
        print(f"KS {name} (step={step}): {ks}", flush=True)
        summary.append((name, step, ks))

    summary_path = cli.output_dir / "summary.txt"
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("checkpoint\tstep\tKS\n")
        for name, step, ks in summary:
            handle.write(f"{name}\t{step}\t{ks}\n")
    print(f"summary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
