"""Scoring / evaluation helpers for Real NVP and M-flow checkpoints."""

from __future__ import annotations

import time

import numpy as np
import torch
from image_common import normalize_pixels, scores_metrics
from image_data import PIXEL_LOG_SCALE
from image_flows import (
    ImageRealNVP,
    LatentFlow,
    flow_log_prob,
    jacobian_logdet,
    project_u,
    standard_normal_log_prob,
)


def nvp_log_density_raw(
    model: ImageRealNVP,
    test_raw: torch.Tensor,
    batch_size: int = 500,
) -> np.ndarray:
    """Raw-coordinate log densities (total over all 3072 pixel dims) per image."""
    device = next(model.parameters()).device
    model.eval()
    n = test_raw.shape[0]
    dims = int(np.prod(test_raw.shape[1:]))
    scores = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x = normalize_pixels(test_raw[start:end].to(device))
            z, logdet = model.forward(x)
            logp_scaled = standard_normal_log_prob(z) + logdet
            scores[start:end] = (logp_scaled - dims * PIXEL_LOG_SCALE).cpu().numpy()
    return scores


def evaluate_nvp(
    model: ImageRealNVP,
    test_raw: torch.Tensor,
    test_labels: np.ndarray,
    negative_labels: tuple[int, ...],
    negative_names: tuple[str, ...],
    batch_size: int = 500,
) -> tuple[np.ndarray, dict]:
    scores = nvp_log_density_raw(model, test_raw, batch_size=batch_size)
    metrics = scores_metrics(scores, test_labels, negative_labels, negative_names)
    return scores, metrics


def evaluate_mflow(
    outer: ImageRealNVP,
    inner: LatentFlow,
    test_raw: torch.Tensor,
    test_labels: np.ndarray,
    negative_labels: tuple[int, ...],
    negative_names: tuple[str, ...],
    batch_size: int = 16,
    progress_every: int = 100,
) -> tuple[dict[str, np.ndarray], dict, dict]:
    """Compute the four archived M-flow scores on the full test split.

    Returns per-image score arrays keyed by method, per-method AUROC metrics,
    and auxiliary evaluation info (timings / non-finite counts).
    """
    device = next(outer.parameters()).device
    outer.eval()
    inner.eval()
    n = test_raw.shape[0]
    keys = ("neg_mse", "latent", "neg_log_volume", "manifold")
    scores = {key: np.empty(n, dtype=np.float64) for key in keys}
    nonfinite = 0
    started = time.perf_counter()
    n_batches = (n + batch_size - 1) // batch_size
    for batch_idx, start in enumerate(range(0, n, batch_size)):
        end = min(start + batch_size, n)
        x = normalize_pixels(test_raw[start:end].to(device))
        with torch.no_grad():
            z, _ = outer.forward(x)
            u = z[:, 0].reshape(x.shape[0], 64)
            x_hat = project_u(outer, u)
            neg_mse = -((x_hat - x) ** 2).mean(dim=(1, 2, 3))
            latent_total = flow_log_prob(inner, u)
        log_volume = jacobian_logdet(outer, u)
        nonfinite += int((~torch.isfinite(log_volume)).sum().item())
        neg_log_volume = -log_volume
        manifold = latent_total.double() + neg_log_volume
        scores["neg_mse"][start:end] = neg_mse.double().cpu().numpy()
        scores["latent"][start:end] = (latent_total / inner.dim).double().cpu().numpy()
        scores["neg_log_volume"][start:end] = neg_log_volume.cpu().numpy()
        scores["manifold"][start:end] = manifold.cpu().numpy()
        if progress_every and (batch_idx + 1) % progress_every == 0:
            done = min(end, n)
            elapsed = time.perf_counter() - started
            print(
                f"  mflow eval {done}/{n} images ({elapsed:.1f}s, "
                f"{done / max(elapsed, 1e-9):.1f} img/s)",
                flush=True,
            )
    metrics = {
        method: scores_metrics(
            scores[method], test_labels, negative_labels, negative_names
        )
        for method in keys
    }
    info = {
        "seconds": time.perf_counter() - started,
        "nonfinite_log_volume": nonfinite,
        "score_batch_size": batch_size,
        "n_batches": n_batches,
    }
    return scores, metrics, info
