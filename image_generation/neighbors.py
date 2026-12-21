"""Feature-space nearest-neighbor memory checks and paired-evaluation helpers.

Generated and held-out real images are mapped through the same frozen feature
extractor; each sample's distance to its nearest training feature is compared
against the held-out real-to-train distance distribution.  Potential memorized
or excessively close generated samples are flagged by an explicit held-out
quantile threshold, and search/geometry libraries are verified to contain only
training-split sample IDs.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .common import sha256_bytes
from .latent_geometry import deterministic_subset_indices
from .sampling import save_paired_image_grid


class NeighborError(RuntimeError):
    """Raised for invalid features, missing artifacts or ID leakage."""


# ---------------------------------------------------------------------------
# Nearest-neighbor distance utilities
# ---------------------------------------------------------------------------


def _as_feature_matrix(
    value: Any,
    *,
    name: str,
    context: str,
    expected_dim: int | None = None,
) -> np.ndarray:
    try:
        array = np.asarray(value)
    except Exception as exc:
        raise NeighborError(f"invalid {name} in {context}: {exc}") from exc
    if array.ndim != 2:
        raise NeighborError(
            f"expected 2-D {name} with shape (N, D) in {context}, got shape "
            f"{tuple(array.shape)}"
        )
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise NeighborError(f"{name} must be non-empty in {context}")
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
        array.dtype, np.bool_
    ):
        raise NeighborError(f"{name} must be numeric in {context}")
    if expected_dim is not None and array.shape[1] != int(expected_dim):
        raise NeighborError(
            f"feature dimension mismatch in {context}: expected {int(expected_dim)}, "
            f"got {name} shape {tuple(array.shape)}"
        )
    values = np.ascontiguousarray(array, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise NeighborError(f"non-finite values in {name} ({context})")
    return values


def _as_vector(value: Any, *, name: str, expected_len: int, context: str) -> np.ndarray:
    try:
        array = np.asarray(value)
    except Exception as exc:
        raise NeighborError(f"invalid {name} in {context}: {exc}") from exc
    if array.ndim != 1 or len(array) != int(expected_len):
        raise NeighborError(
            f"{name} must be 1-D with length {int(expected_len)} in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
        array.dtype, np.bool_
    ):
        raise NeighborError(f"{name} must be numeric in {context}")
    values = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise NeighborError(f"non-finite values in {name} ({context})")
    return values


def _as_id_array(value: Any, *, name: str, context: str) -> np.ndarray:
    try:
        array = np.asarray(value)
    except Exception as exc:
        raise NeighborError(f"invalid {name} in {context}: {exc}") from exc
    if array.ndim != 1:
        raise NeighborError(
            f"{name} must be 1-D in {context}, got shape {tuple(array.shape)}"
        )
    if not np.issubdtype(array.dtype, np.integer):
        raise NeighborError(f"{name} must be integers in {context}")
    return array.astype(np.int64, copy=False)


def build_neighbor_index(
    library: Any, *, context: str = "nearest neighbor search"
) -> cKDTree:
    """Validate a feature library and build one reusable exact k-d tree."""
    library_array = _as_feature_matrix(library, name="library", context=context)
    return cKDTree(library_array)


def _validated_k(k: Any, library_size: int, context: str) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise NeighborError(f"k must be a positive integer in {context}, got {k!r}")
    k_value = int(k)
    if k_value > library_size:
        raise NeighborError(
            f"k={k_value} exceeds library size {library_size} in {context}"
        )
    return k_value


def _query_index_validated(
    index: cKDTree,
    query_array: np.ndarray,
    *,
    k_value: int,
    chunk_size: int | None,
    context: str,
) -> dict[str, np.ndarray]:
    if chunk_size is not None:
        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, (int, np.integer))
            or int(chunk_size) < 1
        ):
            raise NeighborError(
                f"chunk_size must be a positive integer in {context}, "
                f"got {chunk_size!r}"
            )
        chunk = int(chunk_size)
    else:
        chunk = None
    total = len(query_array)
    distances = np.empty((total, k_value), dtype=np.float64)
    indices = np.empty((total, k_value), dtype=np.int64)
    if chunk is None:
        chunk = max(total, 1)
    for start in range(0, total, chunk):
        stop = min(start + chunk, total)
        batch_distances, batch_indices = index.query(
            query_array[start:stop], k=k_value, workers=1
        )
        distances[start:stop] = np.asarray(batch_distances, dtype=np.float64).reshape(
            stop - start, k_value
        )
        indices[start:stop] = np.asarray(batch_indices, dtype=np.int64).reshape(
            stop - start, k_value
        )
    if not np.all(np.isfinite(distances)):
        raise NeighborError(f"non-finite nearest-neighbor distances in {context}")
    return {"distances": distances, "indices": indices}


def query_neighbor_index(
    index: cKDTree,
    queries: Any,
    *,
    k: int = 1,
    chunk_size: int | None = None,
    context: str = "nearest neighbor search",
) -> dict[str, np.ndarray]:
    """Query a prebuilt exact k-d tree in chunks with identical results."""
    if not isinstance(index, cKDTree):
        raise NeighborError(f"index must be a cKDTree in {context}")
    query_array = _as_feature_matrix(queries, name="queries", context=context)
    if query_array.shape[1] != int(index.m):
        raise NeighborError(
            f"feature dimension mismatch in {context}: expected {int(index.m)}, "
            f"got queries shape {tuple(query_array.shape)}"
        )
    k_value = _validated_k(k, int(index.n), context)
    return _query_index_validated(
        index, query_array, k_value=k_value, chunk_size=chunk_size, context=context
    )


def nearest_neighbor_search(
    queries: Any,
    library: Any,
    *,
    k: int = 1,
    chunk_size: int | None = None,
    context: str = "nearest neighbor search",
) -> dict[str, np.ndarray]:
    """Exact Euclidean k-nearest neighbors of queries in a feature library."""
    query_array = _as_feature_matrix(queries, name="queries", context=context)
    library_array = _as_feature_matrix(
        library,
        name="library",
        context=context,
        expected_dim=query_array.shape[1],
    )
    k_value = _validated_k(k, len(library_array), context)
    tree = cKDTree(library_array)
    return _query_index_validated(
        tree, query_array, k_value=k_value, chunk_size=chunk_size, context=context
    )


def nearest_neighbor_distance_stats(distances: Any) -> dict[str, Any]:
    """Distribution statistics for non-negative neighbor distances."""
    values = np.asarray(distances, dtype=np.float64)
    if values.ndim != 1:
        values = values.reshape(-1)
    if values.size == 0:
        raise NeighborError("distance array must not be empty")
    if not np.all(np.isfinite(values)):
        raise NeighborError("distance array contains non-finite values")
    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "p01": float(np.quantile(values, 0.01)),
        "p05": float(np.quantile(values, 0.05)),
        "p25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
        "finite": True,
    }


def ks_distance(sample_a: Any, sample_b: Any) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (no p-value)."""
    first = np.asarray(sample_a, dtype=np.float64).reshape(-1)
    second = np.asarray(sample_b, dtype=np.float64).reshape(-1)
    if first.size == 0 or second.size == 0:
        raise NeighborError("KS distance requires non-empty samples")
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        raise NeighborError("KS distance inputs contain non-finite values")
    first = np.sort(first)
    second = np.sort(second)
    combined = np.concatenate([first, second])
    cdf_first = np.searchsorted(first, combined, side="right") / float(first.size)
    cdf_second = np.searchsorted(second, combined, side="right") / float(second.size)
    return float(np.max(np.abs(cdf_first - cdf_second)))


def detect_memory_cases(
    distances: Any,
    *,
    sample_ids: Any,
    nearest_train_ids: Any,
    threshold: float,
    extreme_threshold: float | None = None,
    max_cases: int = 10,
) -> dict[str, Any]:
    """Flag generated samples whose 1-NN distance is at or below a threshold."""
    values = np.asarray(distances, dtype=np.float64)
    if values.ndim != 1:
        raise NeighborError("distances must be 1-D")
    if values.size == 0:
        raise NeighborError("distances must not be empty")
    if not np.all(np.isfinite(values)):
        raise NeighborError("distances contain non-finite values")
    ids = _as_id_array(sample_ids, name="sample_ids", context="detect memory cases")
    neighbors = _as_id_array(
        nearest_train_ids, name="nearest_train_ids", context="detect memory cases"
    )
    if len(ids) != len(values) or len(neighbors) != len(values):
        raise NeighborError(
            "distances, sample_ids and nearest_train_ids must have equal length"
        )
    if isinstance(threshold, bool):
        raise NeighborError("threshold must be finite and non-negative")
    threshold_value = float(threshold)
    if not np.isfinite(threshold_value) or threshold_value < 0.0:
        raise NeighborError(
            f"threshold must be finite and non-negative, got {threshold!r}"
        )
    extreme_value: float | None = None
    if extreme_threshold is not None:
        if isinstance(extreme_threshold, bool):
            raise NeighborError("extreme_threshold must be finite and non-negative")
        extreme_value = float(extreme_threshold)
        if not np.isfinite(extreme_value) or extreme_value < 0.0:
            raise NeighborError(
                f"extreme_threshold must be finite and non-negative, got "
                f"{extreme_threshold!r}"
            )
    if isinstance(max_cases, bool) or not isinstance(max_cases, (int, np.integer)):
        raise NeighborError("max_cases must be an integer")
    max_count = int(max_cases)
    if max_count < 0:
        raise NeighborError("max_cases must be non-negative")
    flagged = np.flatnonzero(values <= threshold_value)
    order = np.lexsort((ids[flagged], values[flagged]))
    flagged = flagged[order]
    case_ids = [int(ids[index]) for index in flagged]
    cases: list[dict[str, Any]] = []
    for index in flagged[:max_count]:
        distance = float(values[index])
        severity = (
            "extreme"
            if extreme_value is not None and distance <= extreme_value
            else "near"
        )
        cases.append(
            {
                "sample_id": int(ids[index]),
                "distance": distance,
                "nearest_train_id": int(neighbors[index]),
                "severity": severity,
                "threshold": threshold_value,
                "extreme_threshold": extreme_value,
            }
        )
    total = len(values)
    return {
        "definition": (
            "flagged as potential memory/near-duplicate when nearest train "
            "feature distance <= threshold; extreme when <= extreme_threshold"
        ),
        "threshold": threshold_value,
        "extreme_threshold": extreme_value,
        "flagged_count": len(flagged),
        "flagged_fraction": float(len(flagged) / total) if total else 0.0,
        "case_ids": case_ids,
        "cases_total": len(flagged),
        "cases": cases,
        "max_cases": max_count,
        "total": total,
    }


# ---------------------------------------------------------------------------
# Memory analysis across generated groups
# ---------------------------------------------------------------------------


@dataclass
class MemoryDistanceResult:
    distances: np.ndarray
    neighbor_indices: np.ndarray
    neighbor_ids: np.ndarray


@dataclass
class MemoryAnalysis:
    report: dict[str, Any]
    train_ids: np.ndarray
    heldout_ids: np.ndarray
    heldout: MemoryDistanceResult
    groups: dict[str, MemoryDistanceResult]
    group_sample_ids: dict[str, np.ndarray]
    threshold: float
    extreme_threshold: float


def analyze_memory(
    generated_features_by_group: Mapping[str, Any],
    heldout_features: Any,
    train_features: Any,
    *,
    train_ids: Any,
    heldout_ids: Any,
    generated_sample_ids: Mapping[str, Any] | None = None,
    memory_quantile: float = 0.05,
    max_cases: int = 10,
    extractor_info: dict[str, Any] | None = None,
    train_index: cKDTree | None = None,
    heldout_result: MemoryDistanceResult | None = None,
    chunk_size: int | None = 4096,
    context: str = "memory analysis",
) -> MemoryAnalysis:
    """Compare generated/held-out image-feature 1-NN distances to training."""
    train = _as_feature_matrix(train_features, name="train_features", context=context)
    heldout = _as_feature_matrix(
        heldout_features,
        name="heldout_features",
        context=context,
        expected_dim=train.shape[1],
    )
    if not isinstance(generated_features_by_group, Mapping) or not (
        generated_features_by_group
    ):
        raise NeighborError(
            f"generated_features_by_group must be a non-empty mapping ({context})"
        )
    quantile = float(memory_quantile)
    if not np.isfinite(quantile) or quantile < 0.0 or quantile > 1.0:
        raise NeighborError(
            f"memory_quantile must be finite and in [0, 1], got "
            f"{memory_quantile!r} ({context})"
        )
    train_id_array = _as_id_array(train_ids, name="train_ids", context=context)
    heldout_id_array = _as_id_array(heldout_ids, name="heldout_ids", context=context)
    if len(train_id_array) != len(train):
        raise NeighborError(
            f"train_ids length {len(train_id_array)} does not match train "
            f"features {len(train)} ({context})"
        )
    if len(heldout_id_array) != len(heldout):
        raise NeighborError(
            f"heldout_ids length {len(heldout_id_array)} does not match heldout "
            f"features {len(heldout)} ({context})"
        )
    if train_index is None:
        train_index = build_neighbor_index(train, context=context)
    elif not isinstance(train_index, cKDTree):
        raise NeighborError(f"train_index must be a cKDTree ({context})")
    elif int(train_index.n) != len(train) or int(train_index.m) != train.shape[1]:
        raise NeighborError(
            f"train_index shape does not match train features {tuple(train.shape)} "
            f"({context})"
        )
    if heldout_result is not None:
        heldout_distances = np.asarray(heldout_result.distances, dtype=np.float64)
        if heldout_distances.ndim != 1 or len(heldout_distances) != len(heldout):
            raise NeighborError(
                f"cached heldout distances must be 1-D with length {len(heldout)} "
                f"({context})"
            )
        if not np.all(np.isfinite(heldout_distances)):
            raise NeighborError(f"non-finite cached heldout distances ({context})")
        heldout_neighbor_indices = heldout_result.neighbor_indices
        if (
            not isinstance(heldout_neighbor_indices, np.ndarray)
            or heldout_neighbor_indices.ndim != 1
            or len(heldout_neighbor_indices) != len(heldout)
            or not np.issubdtype(heldout_neighbor_indices.dtype, np.integer)
        ):
            raise NeighborError(
                f"cached heldout neighbor indices must be integer 1-D with length "
                f"{len(heldout)} ({context})"
            )
        heldout_neighbor_indices = heldout_neighbor_indices.astype(np.int64, copy=False)
        if np.any(heldout_neighbor_indices < 0) or np.any(
            heldout_neighbor_indices >= len(train)
        ):
            raise NeighborError(
                f"cached heldout neighbor index out of range ({context})"
            )
        expected_neighbor_ids = train_id_array[heldout_neighbor_indices]
        cached_neighbor_ids = _as_id_array(
            heldout_result.neighbor_ids, name="heldout_neighbor_ids", context=context
        )
        if not np.array_equal(cached_neighbor_ids, expected_neighbor_ids):
            raise NeighborError(
                f"cached heldout neighbor ids do not match train ids ({context})"
            )
        heldout_result = MemoryDistanceResult(
            distances=heldout_distances,
            neighbor_indices=heldout_neighbor_indices,
            neighbor_ids=expected_neighbor_ids,
        )
    else:
        heldout_nn = query_neighbor_index(
            train_index,
            heldout,
            k=1,
            chunk_size=chunk_size,
            context=f"{context} heldout",
        )
        heldout_distances = heldout_nn["distances"][:, 0]
        heldout_neighbor_indices = heldout_nn["indices"][:, 0]
        heldout_result = MemoryDistanceResult(
            distances=heldout_distances,
            neighbor_indices=heldout_neighbor_indices,
            neighbor_ids=train_id_array[heldout_neighbor_indices],
        )
    threshold = float(np.quantile(heldout_distances, quantile))
    extreme_threshold = float(np.min(heldout_distances))
    heldout_stats = nearest_neighbor_distance_stats(heldout_distances)
    groups_report: dict[str, Any] = {}
    group_results: dict[str, MemoryDistanceResult] = {}
    group_ids: dict[str, np.ndarray] = {}
    for raw_label in sorted(str(key) for key in generated_features_by_group):
        features = _as_feature_matrix(
            generated_features_by_group[raw_label],
            name=f"generated_features[{raw_label}]",
            context=context,
            expected_dim=train.shape[1],
        )
        if generated_sample_ids is not None and raw_label in generated_sample_ids:
            sample_ids = _as_id_array(
                generated_sample_ids[raw_label],
                name=f"generated_sample_ids[{raw_label}]",
                context=context,
            )
        else:
            sample_ids = np.arange(len(features), dtype=np.int64)
        if len(sample_ids) != len(features):
            raise NeighborError(
                f"generated_sample_ids[{raw_label}] length {len(sample_ids)} does "
                f"not match features {len(features)} ({context})"
            )
        nn = query_neighbor_index(
            train_index,
            features,
            k=1,
            chunk_size=chunk_size,
            context=f"{context} group {raw_label}",
        )
        distances = nn["distances"][:, 0]
        neighbor_indices = nn["indices"][:, 0]
        neighbor_ids = train_id_array[neighbor_indices]
        stats = nearest_neighbor_distance_stats(distances)
        memory = detect_memory_cases(
            distances,
            sample_ids=sample_ids,
            nearest_train_ids=neighbor_ids,
            threshold=threshold,
            extreme_threshold=extreme_threshold,
            max_cases=max_cases,
        )
        heldout_median = float(heldout_stats["median"])
        group_results[raw_label] = MemoryDistanceResult(
            distances=distances,
            neighbor_indices=neighbor_indices,
            neighbor_ids=neighbor_ids,
        )
        group_ids[raw_label] = sample_ids
        groups_report[raw_label] = {
            "n_samples": len(features),
            "sample_ids_sha256": sha256_bytes(
                np.ascontiguousarray(sample_ids, dtype="<i8").tobytes()
            ),
            "distance_stats": stats,
            "memory": memory,
            "ks_statistic": ks_distance(distances, heldout_distances),
            "median_ratio": (
                float(stats["median"] / heldout_median)
                if heldout_median > 0.0
                else None
            ),
            "mean_ratio": (
                float(stats["mean"] / heldout_stats["mean"])
                if heldout_stats["mean"] > 0.0
                else None
            ),
            "closer_than_heldout_min_count": int(
                np.sum(distances <= extreme_threshold)
            ),
            "closer_than_heldout_quantile_count": int(np.sum(distances <= threshold)),
            "flagged_fraction": float(memory["flagged_fraction"]),
        }
    report: dict[str, Any] = {
        "feature_space": "frozen_extractor_penultimate_features",
        "distance_metric": "euclidean",
        "neighbor_k": 1,
        "n_train_library": len(train),
        "n_heldout": len(heldout),
        "feature_dim": int(train.shape[1]),
        "train_ids_sha256": sha256_bytes(
            np.ascontiguousarray(train_id_array, dtype="<i8").tobytes()
        ),
        "heldout_ids_sha256": sha256_bytes(
            np.ascontiguousarray(heldout_id_array, dtype="<i8").tobytes()
        ),
        "extractor": dict(extractor_info or {}),
        "thresholds": {
            "quantile": quantile,
            "heldout_quantile_distance": threshold,
            "heldout_min_distance": extreme_threshold,
            "definition": (
                "generated sample flagged when image-feature 1-NN distance to "
                "train library <= heldout real-to-train quantile; extreme when "
                "<= minimum heldout distance"
            ),
        },
        "heldout": {
            "n_samples": len(heldout),
            "distance_stats": heldout_stats,
            "nearest_train_ids_sha256": sha256_bytes(
                np.ascontiguousarray(heldout_result.neighbor_ids, dtype="<i8").tobytes()
            ),
        },
        "groups": groups_report,
        "finite": True,
    }
    return MemoryAnalysis(
        report=report,
        train_ids=train_id_array,
        heldout_ids=heldout_id_array,
        heldout=heldout_result,
        groups=group_results,
        group_sample_ids=group_ids,
        threshold=threshold,
        extreme_threshold=extreme_threshold,
    )


def memory_check_from_features(
    generated_features_by_group: Mapping[str, Any],
    heldout_features: Any,
    train_features: Any,
    *,
    train_ids: Any,
    heldout_ids: Any,
    generated_sample_ids: Mapping[str, Any] | None = None,
    memory_quantile: float = 0.05,
    max_cases: int = 10,
    extractor_info: dict[str, Any] | None = None,
    context: str = "memory analysis",
) -> dict[str, Any]:
    """Return the JSON-friendly memory report (see :func:`analyze_memory`)."""
    return analyze_memory(
        generated_features_by_group,
        heldout_features,
        train_features,
        train_ids=train_ids,
        heldout_ids=heldout_ids,
        generated_sample_ids=generated_sample_ids,
        memory_quantile=memory_quantile,
        max_cases=max_cases,
        extractor_info=extractor_info,
        context=context,
    ).report


# ---------------------------------------------------------------------------
# Plot rendering
# ---------------------------------------------------------------------------


def _matplotlib_pyplot():
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "image_generation_mplconfig"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def render_memory_distance_plot(analysis: MemoryAnalysis, path: Path | str) -> Path:
    """Plot empirical CDFs of generated vs held-out to-train NN distances."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    plt = _matplotlib_pyplot()
    report = analysis.report
    fig, axis = plt.subplots(figsize=(7.0, 4.5))
    heldout = np.sort(analysis.heldout.distances)
    axis.step(
        heldout,
        np.linspace(0.0, 1.0, len(heldout), endpoint=True),
        where="post",
        color="black",
        linewidth=2.0,
        label=f"held-out real (n={len(heldout)})",
    )
    colors = plt.get_cmap("tab10")
    group_order = sorted(analysis.groups)
    for index, label in enumerate(group_order):
        distances = np.sort(analysis.groups[label].distances)
        axis.step(
            distances,
            np.linspace(0.0, 1.0, len(distances), endpoint=True),
            where="post",
            color=colors(index % 10),
            linewidth=1.5,
            label=label,
        )
    threshold = analysis.threshold
    extreme = analysis.extreme_threshold
    axis.axvline(
        threshold,
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
        label=f"held-out q{report['thresholds']['quantile']:.2f} threshold",
    )
    axis.axvline(
        extreme,
        color="tab:red",
        linestyle=":",
        linewidth=1.0,
        label="held-out min threshold",
    )
    axis.set_xlabel("Euclidean distance to nearest training feature")
    axis.set_ylabel("empirical CDF")
    axis.set_title("Generated vs held-out real nearest-neighbor distance to train")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(target, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return target


def render_memory_examples_png(
    analysis: MemoryAnalysis,
    *,
    generated_images_by_group: Mapping[str, Any],
    heldout_images: Any,
    train_images: Any,
    path: Path | str,
    group: str | None = None,
    max_examples: int = 8,
    context: str = "memory examples",
) -> Path:
    """Render generated/held-out examples next to their nearest train images."""
    if not isinstance(analysis, MemoryAnalysis):
        raise NeighborError(
            f"expected a MemoryAnalysis in {context}, got {type(analysis).__name__}"
        )
    if not isinstance(generated_images_by_group, Mapping) or not (
        generated_images_by_group
    ):
        raise NeighborError(f"generated_images_by_group must be non-empty ({context})")
    if group is None:
        group = min(
            analysis.groups,
            key=lambda label: (
                -int(analysis.report["groups"][label]["memory"]["flagged_count"]),
                label,
            ),
        )
    if group not in analysis.groups:
        raise NeighborError(
            f"unknown group {group!r} in {context}; available: "
            f"{sorted(analysis.groups)}"
        )
    if group not in generated_images_by_group:
        raise NeighborError(f"missing generated images for group {group!r} ({context})")

    def _images(value: Any, name: str) -> np.ndarray:
        array = np.asarray(value)
        if array.ndim != 4 or array.shape[0] < 1:
            raise NeighborError(
                f"{name} must be non-empty (N, C, H, W) in {context}, got "
                f"{tuple(array.shape)}"
            )
        if not np.all(np.isfinite(array)):
            raise NeighborError(f"non-finite values in {name} ({context})")
        return array

    gen_images = _images(generated_images_by_group[group], "generated_images")
    held = _images(heldout_images, "heldout_images")
    train = _images(train_images, "train_images")
    if (
        gen_images.shape[1:] != held.shape[1:]
        or gen_images.shape[1:] != train.shape[1:]
    ):
        raise NeighborError(
            f"image shape mismatch in {context}: generated {gen_images.shape[1:]}, "
            f"heldout {held.shape[1:]}, train {train.shape[1:]}"
        )
    if isinstance(max_examples, bool) or int(max_examples) < 1:
        raise NeighborError(f"max_examples must be positive ({context})")
    count = min(int(max_examples), len(gen_images), len(held), len(train))
    if count < 1:
        raise NeighborError(f"no images available for memory examples ({context})")
    group_result = analysis.groups[group]
    sample_ids = analysis.group_sample_ids[group]
    order = np.lexsort((sample_ids, group_result.distances))
    flagged_ids = {
        int(value) for value in analysis.report["groups"][group]["memory"]["case_ids"]
    }
    if flagged_ids:
        flagged_indices = [
            int(index) for index in order if int(sample_ids[index]) in flagged_ids
        ]
        remaining = [
            int(index) for index in order if int(sample_ids[index]) not in flagged_ids
        ]
        selected_gen = (flagged_indices + remaining)[:count]
    else:
        selected_gen = [int(index) for index in order[:count]]
    held_order = np.lexsort((analysis.heldout_ids, analysis.heldout.distances))
    selected_held = [int(index) for index in held_order[:count]]
    generated_rows = gen_images[selected_gen]
    generated_neighbors = train[
        group_result.neighbor_indices[np.asarray(selected_gen, dtype=np.int64)]
    ]
    heldout_rows = held[selected_held]
    heldout_neighbors = train[
        analysis.heldout.neighbor_indices[np.asarray(selected_held, dtype=np.int64)]
    ]
    rows = {
        "1_generated": generated_rows,
        "2_generated_nearest_train": generated_neighbors,
        "3_heldout_real": heldout_rows,
        "4_heldout_nearest_train": heldout_neighbors,
    }
    return save_paired_image_grid(
        rows,
        path,
        max_images=count,
        pixel_scale=2,
        gap=2,
        context=context,
    )


# ---------------------------------------------------------------------------
# ID-library verification and split loading
# ---------------------------------------------------------------------------


def verify_id_library(
    ids: Any,
    *,
    train_ids: Any,
    val_ids: Any,
    test_ids: Any,
    library_name: str = "library",
    context: str = "id library verification",
) -> dict[str, Any]:
    """Verify that a search/geometry library contains only training IDs."""
    library_ids = _as_id_array(ids, name=f"{library_name}_ids", context=context)
    train = _as_id_array(train_ids, name="train_ids", context=context)
    validation = _as_id_array(val_ids, name="val_ids", context=context)
    test = _as_id_array(test_ids, name="test_ids", context=context)
    library_set = {int(value) for value in library_ids.tolist()}
    train_set = {int(value) for value in train.tolist()}
    val_set = {int(value) for value in validation.tolist()}
    test_set = {int(value) for value in test.tolist()}
    val_overlap = sorted(library_set & val_set)
    test_overlap = sorted(library_set & test_set)
    extra = sorted(library_set - train_set)
    if val_overlap:
        raise NeighborError(
            f"{library_name} leaked {len(val_overlap)} validation sample IDs in "
            f"{context} (first={val_overlap[0]})"
        )
    if test_overlap:
        raise NeighborError(
            f"{library_name} leaked {len(test_overlap)} test sample IDs in "
            f"{context} (first={test_overlap[0]})"
        )
    if extra:
        raise NeighborError(
            f"{library_name} contains {len(extra)} IDs absent from the training "
            f"split in {context} (first={extra[0]})"
        )
    sorted_ids = np.asarray(sorted(library_set), dtype="<i8")
    sorted_train = np.asarray(sorted(train_set), dtype="<i8")
    sorted_val = np.asarray(sorted(val_set), dtype="<i8")
    sorted_test = np.asarray(sorted(test_set), dtype="<i8")
    return {
        "library": str(library_name),
        "ok": True,
        "n_ids": len(library_ids),
        "n_unique_ids": len(library_set),
        "n_train_codec": len(train_set),
        "n_val_codec": len(val_set),
        "n_test_codec": len(test_set),
        "subset_of_train": True,
        "train_overlap": len(library_set & train_set),
        "val_overlap": 0,
        "test_overlap": 0,
        "extra_ids": 0,
        "ids_sha256": sha256_bytes(sorted_ids.tobytes()),
        "train_ids_sha256": sha256_bytes(sorted_train.tobytes()),
        "val_ids_sha256": sha256_bytes(sorted_val.tobytes()),
        "test_ids_sha256": sha256_bytes(sorted_test.tobytes()),
    }


def load_codec_split_ids(
    codec_dir: Path | str, *, context: str = "codec split ids"
) -> dict[str, np.ndarray]:
    """Read train/val/test sample IDs stored with frozen codec artifacts."""
    source = Path(codec_dir)
    result: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        path = source / f"{split}_ids.npy"
        if not path.is_file():
            raise NeighborError(f"missing codec split IDs file: {path} ({context})")
        try:
            array = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise NeighborError(
                f"failed to load codec split IDs from {path}: {exc} ({context})"
            ) from exc
        if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
            raise NeighborError(
                f"invalid codec split IDs in {path}: shape {array.shape}, dtype "
                f"{array.dtype} ({context})"
            )
        result[split] = array.astype(np.int64, copy=False)
    return result


def verify_codec_banks(
    *,
    feature_train_ids: Any,
    codec_dir: Path | str,
    geometry_dir: Path | str | None = None,
    context: str = "library verification",
) -> dict[str, Any]:
    """Verify feature retrieval and optional geometry banks are train-only."""
    split_ids = load_codec_split_ids(codec_dir, context=context)
    feature_report = verify_id_library(
        feature_train_ids,
        train_ids=split_ids["train"],
        val_ids=split_ids["val"],
        test_ids=split_ids["test"],
        library_name="feature_retrieval_library",
        context=context,
    )
    if geometry_dir is not None:
        ids_path = Path(geometry_dir) / "latent_ids.npy"
        if not ids_path.is_file():
            raise NeighborError(f"missing geometry latent IDs: {ids_path} ({context})")
        try:
            geometry_ids = np.load(ids_path, allow_pickle=False)
        except Exception as exc:
            raise NeighborError(
                f"failed to load geometry latent IDs from {ids_path}: {exc} ({context})"
            ) from exc
        geometry_report = verify_id_library(
            geometry_ids,
            train_ids=split_ids["train"],
            val_ids=split_ids["val"],
            test_ids=split_ids["test"],
            library_name="geometry_latent_bank",
            context=f"{context} geometry_dir={geometry_dir}",
        )
        geometry_report["geometry_dir"] = str(geometry_dir)
        geometry_report["applicable"] = True
    else:
        geometry_report = {
            "library": "geometry_latent_bank",
            "ok": True,
            "applicable": False,
            "verified": False,
        }
    return {
        "ok": True,
        "feature_library": feature_report,
        "geometry_library": geometry_report,
    }


def load_memory_image_splits(
    codec_dir: Path | str,
    dataset: str,
    heldout_split: str,
    *,
    data_root_override: str | None = None,
    max_train_samples: int | None = None,
    seed: int = 0,
    context: str = "memory split loading",
) -> dict[str, Any]:
    """Load training and held-out real images with IDs from the codec splits."""
    from .data import load_dataset

    source = Path(codec_dir)
    splits_path = source / "splits.json"
    if not splits_path.is_file():
        raise NeighborError(f"missing codec splits metadata: {splits_path} ({context})")
    try:
        splits_doc = json.loads(splits_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise NeighborError(
            f"failed to read codec splits metadata {splits_path}: {exc} ({context})"
        ) from exc
    if not isinstance(splits_doc, dict):
        raise NeighborError(
            f"invalid codec splits metadata in {splits_path} ({context})"
        )
    if str(splits_doc.get("dataset")) != str(dataset):
        raise NeighborError(
            f"codec splits dataset mismatch in {splits_path}: expected {dataset!r}, "
            f"got {splits_doc.get('dataset')!r} ({context})"
        )
    if heldout_split not in ("val", "test"):
        raise NeighborError(f"unsupported heldout split {heldout_split!r} ({context})")
    split_id = splits_doc.get("split_id")
    split_seed = int(splits_doc.get("split_seed", 1224))
    val_fraction = float(splits_doc.get("val_fraction", 0.1))
    max_samples = splits_doc.get("max_samples")
    if not isinstance(max_samples, dict):
        max_samples = {}
    source_info = splits_doc.get("source")
    data_root = data_root_override
    if data_root is None and isinstance(source_info, dict):
        data_root = source_info.get("data_root")
    if data_root is None:
        raise NeighborError(
            f"cannot determine data_root from {splits_path}; pass --data-root ({context})"
        )
    try:
        splits = load_dataset(
            dataset,
            data_root=data_root,
            split_seed=split_seed,
            val_fraction=val_fraction,
            max_train_samples=max_samples.get("train"),
            max_val_samples=max_samples.get("val"),
            max_test_samples=max_samples.get("test"),
        )
    except Exception as exc:
        raise NeighborError(
            f"failed to load dataset splits from {data_root}: {exc} ({context})"
        ) from exc
    if split_id is not None and str(split_id) != splits.split_id:
        raise NeighborError(
            f"split_id mismatch in {splits_path}: metadata={split_id!r}, "
            f"loaded={splits.split_id!r} ({context})"
        )
    recorded_splits = splits_doc.get("splits", {})
    for split_name, part in (
        ("train", splits.train),
        ("val", splits.val),
        ("test", splits.test),
    ):
        recorded = (
            recorded_splits.get(split_name, {})
            if isinstance(recorded_splits, dict)
            else {}
        )
        recorded_ids = recorded.get("ids") if isinstance(recorded, dict) else None
        if (
            recorded_ids is not None
            and list(map(int, recorded_ids)) != part.sample_ids.tolist()
        ):
            raise NeighborError(
                f"split {split_name!r} sample ids in {splits_path} do not match "
                f"loaded dataset ({context})"
            )
    train_images = np.ascontiguousarray(splits.train.images, dtype=np.float32)
    train_ids = np.ascontiguousarray(splits.train.sample_ids, dtype=np.int64)
    selected_indices = np.arange(len(train_ids), dtype=np.int64)
    if max_train_samples is not None:
        selected_indices = deterministic_subset_indices(
            len(train_ids), int(max_train_samples), seed=int(seed), code=404
        )
        train_images = np.ascontiguousarray(
            train_images[selected_indices], dtype=np.float32
        )
        train_ids = np.ascontiguousarray(train_ids[selected_indices], dtype=np.int64)
    heldout = getattr(splits, heldout_split)
    heldout_images = np.ascontiguousarray(heldout.images, dtype=np.float32)
    heldout_ids = np.ascontiguousarray(heldout.sample_ids, dtype=np.int64)
    return {
        "train_images": train_images,
        "train_ids": train_ids,
        "heldout_images": heldout_images,
        "heldout_ids": heldout_ids,
        "heldout_split": heldout_split,
        "split_id": splits.split_id,
        "split_seed": split_seed,
        "val_fraction": val_fraction,
        "max_samples": {
            key: (None if max_samples.get(key) is None else int(max_samples[key]))
            for key in ("train", "val", "test")
        },
        "max_train_samples": max_train_samples,
        "train_subset_seed": int(seed),
        "n_train_loaded": len(splits.train.sample_ids),
        "n_train_selected": len(train_ids),
        "n_heldout": len(heldout_ids),
        "data_root": str(data_root),
        "source": "real dataset split images",
    }


__all__ = [
    "MemoryAnalysis",
    "MemoryDistanceResult",
    "NeighborError",
    "analyze_memory",
    "build_neighbor_index",
    "detect_memory_cases",
    "ks_distance",
    "load_codec_split_ids",
    "load_memory_image_splits",
    "memory_check_from_features",
    "nearest_neighbor_distance_stats",
    "nearest_neighbor_search",
    "query_neighbor_index",
    "render_memory_distance_plot",
    "render_memory_examples_png",
    "verify_codec_banks",
    "verify_id_library",
]
