"""Shared helpers for the image-ood reproduction scripts."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from image_data import PIXEL_LOG_SCALE, PIXEL_MEAN, PIXEL_SCALE
from sklearn.metrics import roc_auc_score


def nvp_run_id(
    dataset: str, noise: str, variance: float, seed: int, epochs: int
) -> str:
    return f"{dataset}_id1_{noise}_var{variance:g}_seed{seed}_ep{epochs}"


def mflow_run_id(dataset: str, seed: int, dim: int = 64) -> str:
    return f"{dataset}_id1_mflow_d{dim}_seed{seed}"


def normalize_pixels(x_raw: torch.Tensor) -> torch.Tensor:
    return (x_raw - PIXEL_MEAN) / PIXEL_SCALE


def noisy_normalize_pixels(
    x_raw: torch.Tensor,
    noise: str,
    variance: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Add train-time noise in raw 8-bit pixel units, then scale like the archive."""
    x = x_raw
    if noise != "none" and variance > 0:
        if noise == "gaussian":
            noise_t = torch.randn(
                x_raw.shape, generator=generator, device=x_raw.device, dtype=x_raw.dtype
            )
            x = x_raw + noise_t * math.sqrt(variance)
        elif noise == "uniform":
            half_width = math.sqrt(3.0 * variance)
            uniform = torch.rand(
                x_raw.shape, generator=generator, device=x_raw.device, dtype=x_raw.dtype
            )
            x = x_raw + (2.0 * uniform - 1.0) * half_width
        else:
            raise ValueError(f"unknown noise: {noise!r}")
    return normalize_pixels(x)


def to_raw_nll_per_dim(scaled_nll_per_dim: float | torch.Tensor) -> Any:
    """Convert NLL per dimension from scaled pixels to raw 8-bit coordinates."""
    return scaled_nll_per_dim + PIXEL_LOG_SCALE


def gpu_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(value: Any) -> Any:
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"not JSON serializable: {type(value)!r}")

    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=default)
        handle.write("\n")


def scores_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    negative_labels: tuple[int, ...],
    negative_names: tuple[str, ...],
    positive_label: int = 1,
) -> dict[str, Any]:
    """Per-negative-class and macro/pooled AUROC.  Higher score = more ID-like."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    pos_mask = labels == positive_label
    pos_scores = scores[pos_mask]
    if pos_scores.size == 0:
        raise ValueError("no positive test images")
    per_class: dict[str, float] = {}
    for name, label in zip(negative_names, negative_labels):
        neg_mask = labels == label
        y_true = np.concatenate(
            [np.ones(pos_scores.size), np.zeros(int(neg_mask.sum()))]
        )
        y_score = np.concatenate([pos_scores, scores[neg_mask]])
        per_class[name] = float(roc_auc_score(y_true, y_score))
    neg_mask_all = np.isin(labels, list(negative_labels))
    y_true = np.concatenate(
        [np.ones(pos_scores.size), np.zeros(int(neg_mask_all.sum()))]
    )
    y_score = np.concatenate([pos_scores, scores[neg_mask_all]])
    pooled = float(roc_auc_score(y_true, y_score))
    macro = float(np.mean(list(per_class.values())))
    return {
        "macro": macro,
        "pooled": pooled,
        "per_class": per_class,
        "n_positive": int(pos_scores.size),
        "n_test": int(scores.size),
    }


class Timer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.start
