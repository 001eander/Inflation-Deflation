"""Feature-distribution metrics for generated and reconstructed images.

All functions operate on numeric feature arrays shaped ``(N, D)`` and cast
them to ``float64`` before computing statistics.  The public result fields are:

* ``frechet_distance``: squared Wasserstein-2 / Fréchet distance between two
  feature distributions (the FID numerator for Inception features).  It is
  computed from means and unbiased sample covariances via symmetric
  eigendecomposition (no complex square roots); tiny negative eigenvalues from
  floating-point round-off are clipped and genuinely non-PSD inputs fail.
* ``precision``: Improved Precision (Kynkäänniemi et al., 2019), i.e. the
  fraction of generated samples inside the k-NN ball manifold of the real
  reference set.
* ``recall`` / ``coverage``: Improved Recall, i.e. the fraction of real
  reference samples covered by the k-NN ball manifold of the generated set.
* ``reconstruction_frechet_distance``: the same Fréchet distance applied to
  feature vectors of reconstructed real images versus their real reference
  features.

Distance blocks are evaluated in chunks of ``chunk_size`` rows so that large
feature matrices do not materialise an ``N x M`` distance matrix at once.
Non-finite inputs or outputs always raise :class:`MetricError` with the
supplied context, never silently returning ``nan``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

DEFAULT_PR_K = 3
DEFAULT_CHUNK_SIZE = 1024


class MetricError(ValueError):
    """Raised for invalid features or non-finite metric computations."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _validate_features(
    features: Any,
    *,
    name: str,
    context: str,
    min_samples: int = 2,
    expected_dim: int | None = None,
) -> np.ndarray:
    try:
        array = np.asarray(features)
    except Exception as exc:
        raise MetricError(f"invalid {name} in {context}: {exc}") from exc
    if array.ndim != 2:
        raise MetricError(
            f"expected 2-D {name} with shape (N, D) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if array.shape[1] < 1:
        raise MetricError(f"{name} has no feature dimensions in {context}")
    if array.shape[0] < int(min_samples):
        raise MetricError(
            f"{name} needs at least {int(min_samples)} samples in {context}, "
            f"got {array.shape[0]}"
        )
    if expected_dim is not None and array.shape[1] != int(expected_dim):
        raise MetricError(
            f"feature dimension mismatch in {context}: expected D={int(expected_dim)}, "
            f"got {name} shape {tuple(array.shape)}"
        )
    if not np.all(np.isfinite(array)):
        raise MetricError(f"non-finite values in {name} ({context})")
    return np.ascontiguousarray(array, dtype=np.float64)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) < 1:
        raise MetricError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def _sqrt_psd(matrix: np.ndarray, *, name: str, context: str) -> np.ndarray:
    """Return a symmetric PSD square root, validating tiny negative modes."""
    symmetric = _symmetrize(matrix)
    if not np.all(np.isfinite(symmetric)):
        raise MetricError(f"non-finite covariance matrix for {name} ({context})")
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    if not np.all(np.isfinite(eigenvalues)):
        raise MetricError(f"non-finite eigenvalues for {name} ({context})")
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    tolerance = 1e-10 * scale
    minimum = float(np.min(eigenvalues))
    if minimum < -tolerance:
        raise MetricError(
            f"covariance matrix for {name} is not positive semidefinite in "
            f"{context}: min eigenvalue {minimum:.3e} < -{tolerance:.3e}"
        )
    clipped = np.clip(eigenvalues, 0.0, None)
    return (eigenvectors * np.sqrt(clipped)) @ eigenvectors.T


def _sample_covariance(features: np.ndarray) -> np.ndarray:
    centered = features - features.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / float(features.shape[0] - 1)
    return _symmetrize(covariance)


# ---------------------------------------------------------------------------
# Fréchet distance
# ---------------------------------------------------------------------------


def frechet_distance(
    features_a: Any,
    features_b: Any,
    *,
    context: str = "frechet_distance",
) -> float:
    """Fréchet distance between two ``(N, D)`` feature distributions.

    Uses unbiased sample covariances in ``float64`` and a symmetric
    eigendecomposition square root, so singular/rank-deficient covariances and
    tiny negative round-off eigenvalues are handled without complex numbers.
    """
    first = _validate_features(features_a, name="features_a", context=context)
    second = _validate_features(
        features_b,
        name="features_b",
        context=context,
        expected_dim=first.shape[1],
    )
    mean_diff = first.mean(axis=0) - second.mean(axis=0)
    mean_term = float(np.dot(mean_diff, mean_diff))
    cov_a = _sample_covariance(first)
    cov_b = _sample_covariance(second)
    sqrt_a = _sqrt_psd(cov_a, name="covariance_a", context=context)
    middle = _sqrt_psd(
        sqrt_a @ cov_b @ sqrt_a, name="covariance_product", context=context
    )
    trace_term = float(np.trace(middle))
    value = (
        mean_term + float(np.trace(cov_a)) + float(np.trace(cov_b)) - 2.0 * trace_term
    )
    if not np.isfinite(value):
        raise MetricError(f"non-finite frechet_distance ({context})")
    scale = max(
        1.0,
        abs(mean_term),
        abs(float(np.trace(cov_a))),
        abs(float(np.trace(cov_b))),
        abs(trace_term),
    )
    if value < 0.0:
        if value >= -1e-7 * scale:
            value = 0.0
        else:
            raise MetricError(
                f"frechet_distance became negative ({value:.3e}) in {context}"
            )
    return float(value)


# ---------------------------------------------------------------------------
# Improved precision and recall
# ---------------------------------------------------------------------------


def _pairwise_squared_distances(
    rows: np.ndarray, columns: np.ndarray, row_norms: np.ndarray, col_norms: np.ndarray
) -> np.ndarray:
    distances = row_norms[:, None] + col_norms[None, :] - 2.0 * (rows @ columns.T)
    return np.maximum(distances, 0.0, out=distances)


def _kth_neighbor_radii(
    points: np.ndarray, k: int, *, chunk_size: int, context: str
) -> np.ndarray:
    n_points = len(points)
    norms = np.sum(points**2, axis=1)
    radii = np.empty(n_points, dtype=np.float64)
    for start in range(0, n_points, chunk_size):
        stop = min(start + chunk_size, n_points)
        block = _pairwise_squared_distances(
            points[start:stop], points, norms[start:stop], norms
        )
        local_rows = np.arange(stop - start)
        block[local_rows, np.arange(start, stop)] = np.inf
        kth = np.partition(block, k - 1, axis=1)[:, k - 1]
        if not np.all(np.isfinite(kth)):
            raise MetricError(
                f"could not find k-th neighbor radius in {context} "
                f"(rows {start}:{stop})"
            )
        radii[start:stop] = np.sqrt(np.maximum(kth, 0.0))
    return radii


def _coverage_fraction(
    queries: np.ndarray,
    manifold: np.ndarray,
    radii: np.ndarray,
    *,
    chunk_size: int,
    context: str,
) -> tuple[float, int]:
    query_norms = np.sum(queries**2, axis=1)
    manifold_norms = np.sum(manifold**2, axis=1)
    radii_squared = radii**2
    tolerance = 1e-12 * max(1.0, float(np.max(radii_squared)))
    covered = 0
    for start in range(0, len(queries), chunk_size):
        stop = min(start + chunk_size, len(queries))
        distances = _pairwise_squared_distances(
            queries[start:stop],
            manifold,
            query_norms[start:stop],
            manifold_norms,
        )
        in_manifold = np.any(distances <= radii_squared[None, :] + tolerance, axis=1)
        covered += int(np.count_nonzero(in_manifold))
    if not np.isfinite(covered):  # pragma: no cover - defensive
        raise MetricError(f"non-finite coverage count in {context}")
    return float(covered / max(len(queries), 1)), covered


def improved_precision_recall(
    generated_features: Any,
    reference_features: Any,
    *,
    k: int = DEFAULT_PR_K,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    context: str = "improved_precision_recall",
) -> dict[str, Any]:
    """Improved Precision & Recall (Kynkäänniemi et al., 2019).

    Each point's manifold estimate is the hypersphere whose radius is the
    Euclidean distance to its ``k``-th nearest *other* point (self excluded).
    ``precision`` is the generated fraction covered by the reference
    manifold; ``recall`` (equivalently ``coverage``) is the reference fraction
    covered by the generated manifold.  Needs at least ``k + 1`` samples in
    both sets.  Distances are computed in row chunks of ``chunk_size``.
    """
    if isinstance(k, bool) or int(k) < 1:
        raise MetricError(f"k must be a positive integer, got {k!r}")
    k = int(k)
    chunk_size = _positive_int(chunk_size, "chunk_size")
    generated = _validate_features(
        generated_features, name="generated_features", context=context
    )
    reference = _validate_features(
        reference_features,
        name="reference_features",
        context=context,
        expected_dim=generated.shape[1],
    )
    for label, count in (
        ("generated_features", len(generated)),
        ("reference_features", len(reference)),
    ):
        if count <= k:
            raise MetricError(
                f"{label} needs at least k + 1 = {k + 1} samples in {context} "
                f"(k={k}), got {count}"
            )
    reference_radii = _kth_neighbor_radii(
        reference, k, chunk_size=chunk_size, context=f"{context} reference"
    )
    generated_radii = _kth_neighbor_radii(
        generated, k, chunk_size=chunk_size, context=f"{context} generated"
    )
    precision, covered_generated = _coverage_fraction(
        generated,
        reference,
        reference_radii,
        chunk_size=chunk_size,
        context=f"{context} precision",
    )
    recall, covered_reference = _coverage_fraction(
        reference,
        generated,
        generated_radii,
        chunk_size=chunk_size,
        context=f"{context} recall",
    )
    for value in (precision, recall):
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise MetricError(f"invalid precision/recall value {value!r} ({context})")
    return {
        "precision": float(precision),
        "recall": float(recall),
        "coverage": float(recall),
        "k": k,
        "chunk_size": chunk_size,
        "n_generated": len(generated),
        "n_reference": len(reference),
        "feature_dim": int(generated.shape[1]),
        "covered_generated": int(covered_generated),
        "covered_reference": int(covered_reference),
        "finite": True,
    }


# ---------------------------------------------------------------------------
# Combined metrics
# ---------------------------------------------------------------------------


def validate_metric_values(
    metrics: Mapping[str, Any], *, context: str = "metrics"
) -> None:
    """Recursively raise :class:`MetricError` if any numeric value is non-finite."""

    def _walk(value: Any, path: str) -> None:
        if value is None or isinstance(value, (str, bytes, bool)):
            return
        if isinstance(value, Mapping):
            for key, item in value.items():
                _walk(item, f"{path}.{key}" if path else str(key))
            return
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                _walk(item, f"{path}[{index}]")
            return
        if isinstance(value, (int, float, np.integer, np.floating)) and not np.isfinite(
            float(value)
        ):
            raise MetricError(
                f"non-finite value for {path or 'value'}: {value!r} ({context})"
            )

    _walk(metrics, "")


def distribution_metrics(
    generated_features: Any,
    reference_features: Any,
    *,
    reconstruction_features: Any | None = None,
    reconstruction_reference_features: Any | None = None,
    k: int = DEFAULT_PR_K,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    context: str = "distribution metrics",
) -> dict[str, Any]:
    """Compute Fréchet distance, improved precision/recall and reconstruction FID.

    ``reconstruction_features`` are compared with
    ``reconstruction_reference_features`` (defaults to ``reference_features``)
    via the same Fréchet distance.  Returns clearly named fields
    ``frechet_distance``, ``precision``, ``recall``, ``coverage`` and
    ``reconstruction_frechet_distance`` (``None`` when no reconstructions are
    given), plus sample counts, ``k``, ``feature_dim`` and ``finite``.
    """
    generated = _validate_features(
        generated_features, name="generated_features", context=context
    )
    reference = _validate_features(
        reference_features,
        name="reference_features",
        context=context,
        expected_dim=generated.shape[1],
    )
    frechet = frechet_distance(
        generated, reference, context=f"{context} frechet_distance"
    )
    precision_recall = improved_precision_recall(
        generated,
        reference,
        k=k,
        chunk_size=chunk_size,
        context=f"{context} precision_recall",
    )
    reconstruction_frechet: float | None = None
    n_reconstruction: int | None = None
    n_reconstruction_reference: int | None = None
    if reconstruction_features is not None:
        reconstruction = _validate_features(
            reconstruction_features,
            name="reconstruction_features",
            context=context,
            expected_dim=generated.shape[1],
        )
        recon_reference = _validate_features(
            reconstruction_reference_features
            if reconstruction_reference_features is not None
            else reference,
            name="reconstruction_reference_features",
            context=context,
            expected_dim=generated.shape[1],
        )
        reconstruction_frechet = frechet_distance(
            reconstruction,
            recon_reference,
            context=f"{context} reconstruction_frechet_distance",
        )
        n_reconstruction = len(reconstruction)
        n_reconstruction_reference = len(recon_reference)
    result: dict[str, Any] = {
        "frechet_distance": float(frechet),
        "fid": float(frechet),
        "precision": float(precision_recall["precision"]),
        "recall": float(precision_recall["recall"]),
        "coverage": float(precision_recall["coverage"]),
        "reconstruction_frechet_distance": reconstruction_frechet,
        "reconstruction_fid": reconstruction_frechet,
        "k": int(precision_recall["k"]),
        "chunk_size": int(precision_recall["chunk_size"]),
        "n_generated": len(generated),
        "n_reference": len(reference),
        "n_reconstruction": n_reconstruction,
        "n_reconstruction_reference": n_reconstruction_reference,
        "feature_dim": int(generated.shape[1]),
        "covered_generated": int(precision_recall["covered_generated"]),
        "covered_reference": int(precision_recall["covered_reference"]),
        "finite": True,
    }
    validate_metric_values(result, context=context)
    return result


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_PR_K",
    "MetricError",
    "distribution_metrics",
    "frechet_distance",
    "improved_precision_recall",
    "validate_metric_values",
]
