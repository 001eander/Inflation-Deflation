#!/usr/bin/env python
"""Quick GPU/CPU sanity check for the image-ood reproduction scripts."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from image_common import normalize_pixels
from image_data import DEFAULT_DATA_ROOT, load_dataset
from image_flows import (
    ImageRealNVP,
    LatentFlow,
    flow_log_prob,
    jacobian_logdet,
    project_u,
    standard_normal_log_prob,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--jacobian-batch", type=int, default=16)
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.cpu:
        raise SystemExit("CUDA is required unless --cpu is given")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"torch={torch.__version__} device={device} "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}"
    )

    for name, expected in (
        ("cifar10", (4500, 500, 10000, 1000)),
        ("svhn", (12475, 1386, 26032, 5099)),
    ):
        data = load_dataset(name, args.data_root)
        got = (len(data.train), len(data.val), len(data.test), data.n_positive_test)
        print(
            f"data {name}: train={got[0]} val={got[1]} test={got[2]} pos_test={got[3]}"
        )
        if got != expected:
            raise SystemExit(f"unexpected split sizes for {name}: {got} != {expected}")

    torch.manual_seed(0)
    outer = ImageRealNVP(width=48, blocks_per_scale=4, hidden_layers=1).to(device)
    inner = LatentFlow(dim=64, blocks=4, hidden=128, hidden_layers=2).to(device)
    print(
        f"params outer={sum(p.numel() for p in outer.parameters())} "
        f"inner={sum(p.numel() for p in inner.parameters())}"
    )
    x = normalize_pixels(torch.rand(100, 3, 32, 32, device=device) * 255.0)
    start = time.perf_counter()
    for _ in range(5):
        z, logdet = outer.forward(x)
        loss = -(standard_normal_log_prob(z) + logdet).mean() / 3072
        loss.backward()
    outer.zero_grad(set_to_none=True)
    seconds = (time.perf_counter() - start) / 5
    print(f"nvp forward+backward batch100: {seconds * 1000:.1f} ms")

    start = time.perf_counter()
    for _ in range(5):
        z, _ = outer.forward(x)
        u = z[:, 0].reshape(100, 64)
        x_hat = project_u(outer, u)
        loss = F.mse_loss(x_hat, x)
        loss.backward()
    outer.zero_grad(set_to_none=True)
    seconds = (time.perf_counter() - start) / 5
    print(f"mflow M-stage forward+backward batch100: {seconds * 1000:.1f} ms")

    u = torch.randn(args.jacobian_batch, 64, device=device)
    for param in outer.parameters():
        param.requires_grad_(False)
    outer.eval()
    start = time.perf_counter()
    log_vol = jacobian_logdet(outer, u)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    print(
        f"jacobian_logdet batch{args.jacobian_batch}: {seconds:.3f} s "
        f"({seconds / args.jacobian_batch * 1000:.1f} ms/image), "
        f"finite={int(torch.isfinite(log_vol).sum())}/{args.jacobian_batch}"
    )

    inner_loss = -flow_log_prob(inner, u).mean() / 64
    inner_loss.backward()
    print("inner flow forward+backward ok")


if __name__ == "__main__":
    main()
