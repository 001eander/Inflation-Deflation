"""Neighborhood search, local PCA and multi-scale normal/tangent geometry.

The module provides the reusable geometry foundation for manifold diagnostics
(ticket #13) and the latent-geometry commands (ticket #16):

* :func:`find_neighborhoods` retrieves exact Euclidean ``k`` nearest neighbors
  from a library.  Queries can exclude themselves by sample identifier
  (``library_ids``/``query_ids``) or by explicit library row
  (``query_library_indices``); query points do not need to lie in the library.
  Duplicate coordinates with distinct sample identifiers are preserved.
* :func:`local_pca` computes the neighborhood mean, covariance eigenvalues,
  orthonormal tangent/normal bases and a numerical rank with an explicit
  relative eigenvalue tolerance.  Centering limits the rank to ``k - 1``.
* :func:`estimate_multiscale_geometry` evaluates local PCA over several
  neighborhood sizes, reports signed-flip-invariant normal angles and
  cross-scale principal angles between tangent/normal subspaces.
* :func:`assess_reliability` classifies neighborhoods with the reasons
  ``rank_deficient``, ``too_far``, ``unstable`` and ``no_normal_space``.

Normal/tangent projection helpers are re-exported from
:mod:`image_generation.updates` so callers can import all geometric primitives
from one place.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .updates import (
    normal_project,
    normal_projector_from_basis,
    tangent_project,
)

_ORTHONORMAL_TOLERANCE = 1e-6


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _as_matrix(value: Any, name: str, *, allow_1d: bool = False) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1 and allow_1d:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {array.shape}")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _validate_ids(ids: Sequence[Any], expected: int, name: str) -> list[Any]:
    values = list(ids)
    if len(values) != expected:
        raise ValueError(f"{name} must have length {expected}, got {len(values)}")
    try:
        unique = set(values)
    except TypeError as exc:  # unhashable identifiers
        raise ValueError(f"{name} entries must be hashable") from exc
    if len(unique) != len(values):
        raise ValueError(f"{name} entries must be unique")
    return values


def _normalize_rows(vectors: np.ndarray, name: str) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError(f"{name} contains a zero vector")
    return vectors / norms


def _validate_basis(basis: Any, name: str) -> np.ndarray:
    array = np.asarray(basis, dtype=np.float64)
    if array.ndim not in (2, 3):
        raise ValueError(f"{name} must be 2-D or 3-D, got shape {array.shape}")
    ambient = array.shape[-2]
    rank = array.shape[-1]
    if ambient < 1 or rank < 1:
        raise ValueError(f"{name} must have positive dimensions, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    gram = np.einsum("...dr,...ds->...rs", array, array)
    expected = np.broadcast_to(np.eye(rank, dtype=np.float64), gram.shape)
    if not np.allclose(gram, expected, atol=_ORTHONORMAL_TOLERANCE, rtol=0.0):
        raise ValueError(f"{name} columns must be orthonormal")
    return array


# ---------------------------------------------------------------------------
# Neighborhood search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Neighborhoods:
    """Exact Euclidean ``k`` nearest neighbors for a batch of queries."""

    indices: np.ndarray
    """``(M, k)`` integer library row indices ordered by distance."""

    distances: np.ndarray
    """``(M, k)`` Euclidean distances matching :attr:`indices`."""

    k: int
    library_size: int
    query_count: int

    @property
    def kth_distance(self) -> np.ndarray:
        """Distance to the farthest of the ``k`` selected neighbors."""
        return self.distances[:, -1]


def find_neighborhoods(
    library: Any,
    queries: Any,
    k: int,
    *,
    library_ids: Sequence[Any] | None = None,
    query_ids: Sequence[Any] | None = None,
    sample_ids: Sequence[Any] | None = None,
    query_library_indices: Sequence[int] | None = None,
    exclude_self: bool = False,
    index: Any | None = None,
) -> Neighborhoods:
    """Find the ``k`` nearest library points for every query point.

    Parameters
    ----------
    library:
        ``(N, D)`` finite array of library points.
    queries:
        ``(M, D)`` array of query points (a 1-D vector is treated as one query).
        Queries do not have to belong to the library.
    k:
        Number of neighbors per query.  Must be positive.
    library_ids, query_ids:
        Optional sample identifiers.  With ``exclude_self=True``, a library row
        is excluded from query ``j`` when its identifier equals
        ``query_ids[j]``.  This is identifier based: duplicate coordinates with
        different identifiers stay eligible, and coordinates alone never
        trigger self exclusion.  Library identifiers must be unique.
    sample_ids:
        Alias for ``library_ids`` (the library sample identifiers); provide at
        most one of the two.
    query_library_indices:
        Alternative explicit self-exclusion mapping: row index in ``library``
        for each query, or ``-1`` when the query is not in the library.
        Mutually exclusive with sample identifiers.
    exclude_self:
        Enable identifier/row based self exclusion.  When true, either
        ``library_ids`` and ``query_ids`` or ``query_library_indices`` must be
        provided.
    index:
        Optional prebuilt :class:`scipy.spatial.cKDTree` over ``library`` (in
        the same row order and coordinates).  When provided it is reused so a
        latent bank can build its search index once instead of per query.

    Raises
    ------
    ValueError
        For invalid shapes, non-finite inputs, missing/ambiguous exclusion
        arguments, or when a query has fewer than ``k`` eligible neighbors.
    """
    points = _as_matrix(library, "library")
    query_array = _as_matrix(queries, "queries", allow_1d=True)
    if points.shape[1] != query_array.shape[1]:
        raise ValueError(
            f"library ambient dimension {points.shape[1]} does not match "
            f"queries dimension {query_array.shape[1]}"
        )
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be a positive integer, got {k!r}")
    k = int(k)
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    n_library = points.shape[0]
    n_queries = query_array.shape[0]

    if sample_ids is not None:
        if library_ids is not None:
            raise ValueError("provide either sample_ids or library_ids, not both")
        library_ids = sample_ids
    excluded_indices: list[int | None] = [None] * n_queries
    if exclude_self:
        has_id_args = library_ids is not None or query_ids is not None
        if has_id_args and query_library_indices is not None:
            raise ValueError(
                "provide either library_ids/query_ids or query_library_indices, "
                "not both"
            )
        if has_id_args:
            if library_ids is None or query_ids is None:
                raise ValueError(
                    "exclude_self with sample identifiers requires both "
                    "library_ids and query_ids"
                )
            lib_ids = _validate_ids(library_ids, n_library, "library_ids")
            qry_ids = list(query_ids)
            if len(qry_ids) != n_queries:
                raise ValueError(
                    f"query_ids must have length {n_queries}, got {len(qry_ids)}"
                )
            id_to_index = {identifier: idx for idx, identifier in enumerate(lib_ids)}
            for query_index, identifier in enumerate(qry_ids):
                excluded_indices[query_index] = id_to_index.get(identifier)
        elif query_library_indices is not None:
            mapping = list(query_library_indices)
            if len(mapping) != n_queries:
                raise ValueError(
                    f"query_library_indices must have length {n_queries}, "
                    f"got {len(mapping)}"
                )
            for query_index, raw_index in enumerate(mapping):
                if isinstance(raw_index, bool) or not isinstance(
                    raw_index, (int, np.integer)
                ):
                    raise TypeError("query_library_indices entries must be integers")
                mapped_index = int(raw_index)
                if mapped_index < -1 or mapped_index >= n_library:
                    raise ValueError(
                        f"query_library_indices entry {mapped_index} out of range "
                        f"[-1, {n_library})"
                    )
                excluded_indices[query_index] = (
                    None if mapped_index == -1 else mapped_index
                )
        else:
            raise ValueError(
                "exclude_self=True requires library_ids/query_ids or "
                "query_library_indices"
            )

    if index is None:
        tree = cKDTree(points)
    else:
        tree = index
        if not hasattr(tree, "query") or int(getattr(tree, "n", -1)) != n_library:
            raise ValueError(
                "provided index does not match library size: expected "
                f"{n_library} points"
            )
        tree_data = np.asarray(getattr(tree, "data", None))
        if tree_data.shape != points.shape:
            raise ValueError(
                "provided index data shape does not match library: "
                f"{tree_data.shape} vs {points.shape}"
            )
    k_request = min(n_library, k + (1 if exclude_self else 0))
    distances, indices = tree.query(query_array, k=k_request)
    distances = np.asarray(distances, dtype=np.float64).reshape(n_queries, k_request)
    indices = np.asarray(indices, dtype=np.int64).reshape(n_queries, k_request)

    result_indices = np.empty((n_queries, k), dtype=np.int64)
    result_distances = np.empty((n_queries, k), dtype=np.float64)
    for query_index in range(n_queries):
        excluded = excluded_indices[query_index]
        candidate_indices = indices[query_index]
        candidate_distances = distances[query_index]
        if excluded is not None:
            keep = candidate_indices != excluded
            candidate_indices = candidate_indices[keep]
            candidate_distances = candidate_distances[keep]
        if candidate_indices.size < k:
            available = candidate_indices.size
            raise ValueError(
                f"query {query_index} has only {available} eligible neighbors "
                f"after self exclusion; requested k={k}"
            )
        # cKDTree already sorts by distance; break exact ties by library index
        # so results are deterministic and duplicate points are reproducible.
        order = np.lexsort((candidate_indices, candidate_distances))[:k]
        result_indices[query_index] = candidate_indices[order]
        result_distances[query_index] = candidate_distances[order]
    return Neighborhoods(
        indices=result_indices,
        distances=result_distances,
        k=k,
        library_size=n_library,
        query_count=n_queries,
    )


# ---------------------------------------------------------------------------
# Local PCA
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalPCA:
    """Result of a local principal component analysis of one neighborhood."""

    mean: np.ndarray
    """``(D,)`` neighborhood mean ``m``."""

    tangent_basis: np.ndarray
    """``(D, r)`` orthonormal tangent basis ``U`` stored in columns."""

    normal_basis: np.ndarray
    """``(D, D - r)`` orthonormal normal basis in columns."""

    eigenvalues: np.ndarray
    """``(D,)`` covariance eigenvalues in descending order."""

    eigenvectors: np.ndarray
    """``(D, D)`` eigenvectors in columns matching :attr:`eigenvalues`."""

    numerical_rank: int
    """Number of eigenvalues strictly above :attr:`eigenvalue_threshold`."""

    relative_tolerance: float
    """Relative eigenvalue tolerance used for the numerical rank."""

    eigenvalue_threshold: float
    """Absolute threshold ``relative_tolerance * max(eigenvalue)``."""

    tangent_dim: int
    """Dimension ``r`` of the returned tangent basis."""

    ambient_dim: int
    num_neighbors: int
    kth_distance: float | None
    rank_deficient: bool

    @property
    def normal_dim(self) -> int:
        return int(self.ambient_dim - self.tangent_dim)

    @property
    def normal(self) -> np.ndarray:
        """Single normal vector when the normal space is one-dimensional."""
        if self.normal_basis.shape[1] != 1:
            raise ValueError(
                f"normal space has dimension {self.normal_basis.shape[1]}, "
                "not 1; use normal_basis instead"
            )
        return self.normal_basis[:, 0]


def local_pca(
    points: Any,
    neighbor_indices: Sequence[int] | np.ndarray | None = None,
    *,
    k: int | None = None,
    tangent_dim: int | None = None,
    relative_tolerance: float = 1e-6,
    kth_distance: float | None = None,
) -> LocalPCA:
    """Run local PCA on a neighborhood point cloud.

    Parameters
    ----------
    points:
        Either a ``(N, D)`` library array (when ``neighbor_indices`` selects
        rows) or the ``(k, D)`` neighborhood point cloud itself.
    neighbor_indices:
        Optional 1-D integer row indices into ``points`` selecting the
        neighborhood.  When omitted, all rows of ``points`` are used.
    k:
        Optional expected neighborhood size; when given it must match the
        number of selected points.
    tangent_dim:
        Requested tangent dimension ``r``.  When omitted, ``r`` is the
        numerical rank.  Passing a known intrinsic dimension (for example
        ``2`` on the sphere and Swiss Roll) keeps the tangent dimension fixed
        across neighborhoods even when curvature leaks into the remaining
        covariance eigenvalues.
    relative_tolerance:
        Eigenvalues are considered numerically nonzero when strictly greater
        than ``relative_tolerance * max(eigenvalue)``.  If all eigenvalues are
        zero the threshold is zero and the numerical rank is zero.
    kth_distance:
        Optional distance to the farthest neighbor, echoed into the result.

    Notes
    -----
    The covariance is the population covariance ``X_c^T X_c / k``.  After
    centering its mathematical rank is at most ``min(D, k - 1)``; the reported
    rank is capped accordingly.  Exact duplicate points or a single point give
    a zero covariance, numerical rank 0 and an orthonormal (arbitrary)
    eigenbasis without NaNs; callers should inspect :attr:`rank_deficient` and
    the eigenvalues.  Eigenvector signs are canonicalized (largest-magnitude
    entry positive) for deterministic outputs.
    """
    array = _as_matrix(points, "points", allow_1d=True)
    n_rows, ambient_dim = array.shape
    if neighbor_indices is not None:
        raw_indices = np.asarray(neighbor_indices)
        if raw_indices.ndim != 1:
            raise ValueError(
                f"neighbor_indices must be 1-D, got shape {raw_indices.shape}"
            )
        if not np.issubdtype(raw_indices.dtype, np.integer):
            raise ValueError("neighbor_indices must have an integer dtype")
        indices = raw_indices.astype(np.int64, copy=False)
        if indices.size < 1:
            raise ValueError("neighbor_indices must not be empty")
        if np.any(indices < 0) or np.any(indices >= n_rows):
            raise ValueError(f"neighbor_indices out of range for {n_rows} rows")
        neighborhood = array[indices]
        if k is not None and int(k) != len(indices):
            raise ValueError(f"k={k} does not match {len(indices)} neighbor indices")
    else:
        if k is not None and int(k) != n_rows:
            raise ValueError(f"k={k} does not match {n_rows} neighborhood rows")
        neighborhood = array

    if isinstance(relative_tolerance, bool):
        raise TypeError("relative_tolerance must be a non-negative number")
    tolerance = float(relative_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            f"relative_tolerance must be finite and non-negative, got "
            f"{relative_tolerance!r}"
        )
    if tangent_dim is not None:
        if isinstance(tangent_dim, bool) or not isinstance(
            tangent_dim, (int, np.integer)
        ):
            raise TypeError(f"tangent_dim must be an integer, got {tangent_dim!r}")
        requested_dim = int(tangent_dim)
        if requested_dim < 0 or requested_dim > ambient_dim:
            raise ValueError(
                f"tangent_dim must satisfy 0 <= r <= {ambient_dim}, got {requested_dim}"
            )
    else:
        requested_dim = None
    if kth_distance is not None:
        kth = float(kth_distance)
        if not np.isfinite(kth) or kth < 0.0:
            raise ValueError(
                f"kth_distance must be finite and non-negative, got {kth_distance!r}"
            )
    else:
        kth = None

    num_neighbors = int(neighborhood.shape[0])
    mean = neighborhood.mean(axis=0)
    centered = neighborhood - mean
    covariance = (centered.T @ centered) / float(num_neighbors)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0.0, None)
    eigenvectors = eigenvectors[:, order]
    # Canonicalize signs of each eigenvector for deterministic output.
    for column in range(ambient_dim):
        vector = eigenvectors[:, column]
        pivot = int(np.argmax(np.abs(vector)))
        if vector[pivot] < 0.0:
            eigenvectors[:, column] = -vector
    max_eigenvalue = float(eigenvalues[0]) if ambient_dim else 0.0
    threshold = tolerance * max_eigenvalue if max_eigenvalue > 0.0 else 0.0
    if max_eigenvalue > 0.0:
        rank = int(np.sum(eigenvalues > threshold))
    else:
        rank = 0
    rank = min(rank, ambient_dim, num_neighbors - 1)
    chosen_dim = rank if requested_dim is None else requested_dim
    tangent_basis = np.ascontiguousarray(eigenvectors[:, :chosen_dim])
    normal_basis = np.ascontiguousarray(eigenvectors[:, chosen_dim:])
    return LocalPCA(
        mean=mean,
        tangent_basis=tangent_basis,
        normal_basis=normal_basis,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        numerical_rank=rank,
        relative_tolerance=tolerance,
        eigenvalue_threshold=float(threshold),
        tangent_dim=int(chosen_dim),
        ambient_dim=int(ambient_dim),
        num_neighbors=num_neighbors,
        kth_distance=kth,
        rank_deficient=bool(rank < chosen_dim),
    )


# ---------------------------------------------------------------------------
# Angles, subspaces and cross-scale stability
# ---------------------------------------------------------------------------


def normal_angle_degrees(estimate: Any, reference: Any) -> np.ndarray:
    """Angle in degrees between normal directions, invariant to sign flips.

    Both inputs must have identical shapes ending in the ambient dimension.
    Vectors are normalized before ``arccos(|dot|)`` so ``n`` and ``-n`` give
    the same angle.  Zero or non-finite vectors raise ``ValueError``.
    """
    est = np.asarray(estimate, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if est.shape != ref.shape:
        raise ValueError(
            f"estimate shape {est.shape} does not match reference shape {ref.shape}"
        )
    if est.ndim < 1 or est.shape[-1] < 1:
        raise ValueError("normal vectors must have a non-empty trailing dimension")
    if not np.all(np.isfinite(est)) or not np.all(np.isfinite(ref)):
        raise ValueError("normal vectors contain non-finite values")
    unit_est = _normalize_rows(est, "estimate")
    unit_ref = _normalize_rows(ref, "reference")
    cosine = np.sum(unit_est * unit_ref, axis=-1)
    return np.degrees(np.arccos(np.clip(np.abs(cosine), 0.0, 1.0)))


def principal_angles_degrees(basis_a: Any, basis_b: Any) -> np.ndarray:
    """Principal angles in degrees between orthonormal column subspaces.

    Accepts single bases ``(D, r_a)``/``(D, r_b)`` or batches
    ``(M, D, r_a)``/``(M, D, r_b)``.  Singular values of ``A^T B`` give the
    cosines of the principal angles; the returned angles are sorted ascending
    along the last axis (0 degrees means identical directions).
    """
    a = _validate_basis(basis_a, "basis_a")
    b = _validate_basis(basis_b, "basis_b")
    if a.ndim != b.ndim:
        raise ValueError("basis_a and basis_b must have the same number of dimensions")
    if a.shape[-2] != b.shape[-2]:
        raise ValueError(f"ambient dimensions differ: {a.shape[-2]} vs {b.shape[-2]}")
    if a.ndim == 3 and a.shape[0] != b.shape[0]:
        raise ValueError(f"batch sizes differ: {a.shape[0]} vs {b.shape[0]}")
    if a.ndim == 2:
        grams = a.T @ b
    else:
        grams = np.einsum("mdk,mdl->mkl", a, b)
    singular_values = np.linalg.svd(grams, compute_uv=False)
    cosines = np.clip(singular_values, 0.0, 1.0)
    angles = np.degrees(np.arccos(cosines))
    return np.sort(angles, axis=-1)


def subspace_overlap(basis_a: Any, basis_b: Any) -> np.ndarray | float:
    """Mean ``cos^2`` of the principal angles between equal-rank subspaces.

    Returns ``1`` for identical subspaces and ``0`` for orthogonal subspaces.
    The result is a float for single bases and an ``(M,)`` array for batches.
    """
    a = np.asarray(basis_a, dtype=np.float64)
    b = np.asarray(basis_b, dtype=np.float64)
    if a.ndim == b.ndim and a.shape[-1] != b.shape[-1]:
        raise ValueError(
            "subspace_overlap requires bases with the same number of columns "
            f"({a.shape[-1]} vs {b.shape[-1]})"
        )
    angles = principal_angles_degrees(basis_a, basis_b)
    squared_cosine = np.cos(np.radians(angles)) ** 2
    overlap = np.mean(squared_cosine, axis=-1)
    if np.ndim(overlap) == 0:
        return float(overlap)
    return overlap


def normal_space_angle_degrees(normal_basis: Any, reference_normals: Any) -> np.ndarray:
    """Angle from unit reference direction(s) to a normal subspace in degrees.

    For a one-dimensional normal space this equals the sign-invariant
    ``arccos(|dot|)`` normal angle.  For higher-dimensional normal spaces the
    angle is ``arccos(||B^T n||)``; a reference inside the normal subspace has
    angle 0 and a reference orthogonal to it has angle 90 degrees.
    """
    basis = _validate_basis(normal_basis, "normal_basis")
    ref = np.asarray(reference_normals, dtype=np.float64)
    ambient = basis.shape[-2]
    if not np.all(np.isfinite(ref)):
        raise ValueError("reference_normals contains non-finite values")
    if ref.ndim == 1:
        if ref.shape[0] != ambient:
            raise ValueError(
                f"reference vector dimension {ref.shape[0]} does not match "
                f"normal basis ambient dimension {ambient}"
            )
        unit_ref = _normalize_rows(ref, "reference_normals")
        if basis.ndim == 2:
            coeffs = basis.T @ unit_ref
            cosine = float(np.linalg.norm(coeffs))
            return np.asarray(np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0))))
        batch = basis.shape[0]
        ref_batch = np.broadcast_to(unit_ref, (batch, ambient))
        coeffs = np.einsum("mdk,md->mk", basis, ref_batch)
        cosine = np.linalg.norm(coeffs, axis=-1)
        return np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))
    if ref.ndim != 2:
        raise ValueError(f"reference_normals must be 1-D or 2-D, got shape {ref.shape}")
    if ref.shape[1] != ambient:
        raise ValueError(
            f"reference dimension {ref.shape[1]} does not match basis ambient "
            f"dimension {ambient}"
        )
    unit_ref = _normalize_rows(ref, "reference_normals")
    if basis.ndim == 2:
        coeffs = unit_ref @ basis
        cosine = np.linalg.norm(coeffs, axis=-1)
        return np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))
    if unit_ref.shape[0] != basis.shape[0]:
        raise ValueError(
            f"batch size mismatch: {unit_ref.shape[0]} vs {basis.shape[0]}"
        )
    coeffs = np.einsum("mdk,md->mk", basis, unit_ref)
    cosine = np.linalg.norm(coeffs, axis=-1)
    return np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))


# ---------------------------------------------------------------------------
# TwoNN global intrinsic dimension
# ---------------------------------------------------------------------------


ROUNDING_RULES: tuple[str, ...] = ("round", "floor", "ceil")


@dataclass(frozen=True)
class TwoNNResult:
    """Global intrinsic-dimension estimate using the TwoNN estimator.

    The estimator uses the ratio ``mu_i = r_{i,2} / r_{i,1}`` of the distances
    to the two nearest *other* points and ``d = 1 / mean(log(mu_i))``.  Points
    with ``r_{i,1} == 0`` (exact duplicate coordinates) have an undefined
    ratio and are excluded from the primary estimate; a second estimate on
    deduplicated coordinates and deterministic bootstrap stability quantify
    their effect.  When the rounded dimension reaches the ambient dimension
    (or no valid ratio exists) the result is marked ``not_evaluable`` because
    there is no nonzero normal space.
    """

    ambient_dim: int
    n_samples: int
    rounding_rule: str
    n_unique_coordinates: int
    duplicate_count: int
    duplicate_fraction: float
    n_valid_ratios: int
    d_est: float | None
    d_est_deduplicated: float | None
    n_valid_ratios_deduplicated: int
    duplicate_effect: float | None
    bootstrap_std: float | None
    bootstrap_ci_low: float | None
    bootstrap_ci_high: float | None
    bootstrap_replicates: int
    bootstrap_seed: int
    d_used: int | None
    relative_codimension: float | None
    relative_codimension_est: float | None
    status: str
    reason: str
    has_normal_space: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimator": "twonn",
            "ambient_dim": int(self.ambient_dim),
            "n_samples": int(self.n_samples),
            "rounding_rule": self.rounding_rule,
            "n_unique_coordinates": int(self.n_unique_coordinates),
            "duplicate_count": int(self.duplicate_count),
            "duplicate_fraction": float(self.duplicate_fraction),
            "n_valid_ratios": int(self.n_valid_ratios),
            "d_est": self.d_est,
            "d_est_deduplicated": self.d_est_deduplicated,
            "n_valid_ratios_deduplicated": int(self.n_valid_ratios_deduplicated),
            "duplicate_effect": self.duplicate_effect,
            "bootstrap_std": self.bootstrap_std,
            "bootstrap_ci_low": self.bootstrap_ci_low,
            "bootstrap_ci_high": self.bootstrap_ci_high,
            "bootstrap_replicates": int(self.bootstrap_replicates),
            "bootstrap_seed": int(self.bootstrap_seed),
            "d_used": self.d_used,
            "relative_codimension": self.relative_codimension,
            "relative_codimension_est": self.relative_codimension_est,
            "status": self.status,
            "reason": self.reason,
            "has_normal_space": bool(self.has_normal_space),
        }


def _twonn_log_ratios(points: np.ndarray) -> np.ndarray:
    """Return finite ``log(r2 / r1)`` values for points with two neighbors."""
    n_points = int(points.shape[0])
    if n_points < 3:
        return np.zeros(0, dtype=np.float64)
    tree = cKDTree(points)
    k_query = min(n_points, 4)
    distances, indices = tree.query(points, k=k_query)
    distances = np.asarray(distances, dtype=np.float64).reshape(n_points, k_query)
    indices = np.asarray(indices, dtype=np.int64).reshape(n_points, k_query)
    logs: list[float] = []
    for row in range(n_points):
        keep = indices[row] != row
        others = distances[row][keep]
        if others.size < 2:
            continue
        r1 = float(others[0])
        r2 = float(others[1])
        if not (np.isfinite(r1) and np.isfinite(r2)):
            continue
        if r1 <= 0.0 or r2 < r1:
            continue
        # r2 == r1 (exact distance tie) is a valid log-ratio of zero.
        logs.append(float(np.log(r2) - np.log(r1)))
    return np.asarray(logs, dtype=np.float64)


def _twonn_dimension_from_logs(log_ratios: np.ndarray) -> float | None:
    if log_ratios.size == 0:
        return None
    total = float(np.sum(log_ratios))
    if not np.isfinite(total) or total <= 0.0:
        return None
    estimate = float(log_ratios.size) / total
    if not np.isfinite(estimate) or estimate <= 0.0:
        return None
    return estimate


def _round_dimension(value: float, rule: str) -> int:
    if rule == "round":
        return int(np.floor(value + 0.5))
    if rule == "floor":
        return int(np.floor(value))
    if rule == "ceil":
        return int(np.ceil(value))
    raise ValueError(f"unknown rounding rule: {rule!r}")


def estimate_twonn(
    points: Any,
    *,
    rounding_rule: str = "round",
    bootstrap: int = 200,
    seed: int = 0,
) -> TwoNNResult:
    """Estimate the global intrinsic dimension with TwoNN.

    Parameters
    ----------
    points:
        ``(N, D)`` finite finite array of samples in ambient dimension ``D``.
    rounding_rule:
        How to turn the continuous ``d_est`` into the integer tangent
        dimension ``d_used``: ``"round"`` (default, half-up via floor(x+0.5)),
        ``"floor"`` or ``"ceil"``.
    bootstrap:
        Number of deterministic bootstrap resamples of the neighbor log-ratios
        used for the stability standard deviation and 95% interval.  ``0``
        disables the bootstrap.
    seed:
        Seed for the deterministic bootstrap.
    """
    if not isinstance(rounding_rule, str) or rounding_rule not in ROUNDING_RULES:
        raise ValueError(
            f"unknown rounding rule: {rounding_rule!r}; expected one of "
            f"{ROUNDING_RULES}"
        )
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, (int, np.integer)):
        raise TypeError(f"bootstrap must be a non-negative integer, got {bootstrap!r}")
    bootstrap_count = int(bootstrap)
    if bootstrap_count < 0:
        raise ValueError(f"bootstrap must be non-negative, got {bootstrap}")
    array = _as_matrix(points, "points")
    n_samples, ambient_dim = array.shape

    unique_rows, counts = np.unique(array, axis=0, return_counts=True)
    n_unique = int(unique_rows.shape[0])
    duplicate_count = int(np.sum(counts[counts > 1]))
    duplicate_fraction = float(duplicate_count) / float(n_samples)

    log_ratios = _twonn_log_ratios(array)
    n_valid = int(log_ratios.size)
    d_est = _twonn_dimension_from_logs(log_ratios)

    unique_log_ratios = _twonn_log_ratios(unique_rows)
    n_valid_unique = int(unique_log_ratios.size)
    d_est_deduplicated = _twonn_dimension_from_logs(unique_log_ratios)
    duplicate_effect: float | None = None
    if duplicate_count > 0 and d_est is not None and d_est_deduplicated is not None:
        duplicate_effect = float(d_est - d_est_deduplicated)

    bootstrap_std: float | None = None
    bootstrap_ci_low: float | None = None
    bootstrap_ci_high: float | None = None
    if bootstrap_count > 0 and n_valid > 0:
        rng = np.random.default_rng(int(seed))
        draws: list[float] = []
        for _ in range(bootstrap_count):
            indices = rng.integers(0, n_valid, size=n_valid)
            estimate = _twonn_dimension_from_logs(log_ratios[indices])
            if estimate is not None:
                draws.append(estimate)
        if len(draws) >= 2:
            samples = np.asarray(draws, dtype=np.float64)
            bootstrap_std = float(np.std(samples, ddof=1))
            bootstrap_ci_low = float(np.quantile(samples, 0.025))
            bootstrap_ci_high = float(np.quantile(samples, 0.975))
        elif len(draws) == 1:
            bootstrap_std = 0.0
            bootstrap_ci_low = float(draws[0])
            bootstrap_ci_high = float(draws[0])

    if n_samples < 3:
        status = "not_evaluable"
        reason = "insufficient_samples"
    elif n_valid == 0 or d_est is None:
        status = "not_evaluable"
        reason = "no_valid_ratios"
    else:
        status = "ok"
        reason = ""

    d_used: int | None = None
    relative_codimension: float | None = None
    relative_codimension_est: float | None = None
    if d_est is not None:
        relative_codimension_est = float(ambient_dim - d_est) / float(ambient_dim)
    if status == "ok" and d_est is not None:
        d_used = _round_dimension(d_est, rounding_rule)
        relative_codimension = float(ambient_dim - d_used) / float(ambient_dim)
        if d_used < 1:
            status = "not_evaluable"
            reason = "degenerate_intrinsic_dim"
        elif d_used >= ambient_dim:
            status = "not_evaluable"
            reason = "d_used_ge_D_no_normal_space"
    has_normal_space = bool(
        status == "ok" and d_used is not None and d_used < ambient_dim
    )
    return TwoNNResult(
        ambient_dim=int(ambient_dim),
        n_samples=int(n_samples),
        rounding_rule=rounding_rule,
        n_unique_coordinates=n_unique,
        duplicate_count=duplicate_count,
        duplicate_fraction=duplicate_fraction,
        n_valid_ratios=n_valid,
        d_est=d_est,
        d_est_deduplicated=d_est_deduplicated,
        n_valid_ratios_deduplicated=n_valid_unique,
        duplicate_effect=duplicate_effect,
        bootstrap_std=bootstrap_std,
        bootstrap_ci_low=bootstrap_ci_low,
        bootstrap_ci_high=bootstrap_ci_high,
        bootstrap_replicates=bootstrap_count,
        bootstrap_seed=int(seed),
        d_used=d_used,
        relative_codimension=relative_codimension,
        relative_codimension_est=relative_codimension_est,
        status=status,
        reason=reason,
        has_normal_space=has_normal_space,
    )


# ---------------------------------------------------------------------------
# Reliability and multi-scale geometry
# ---------------------------------------------------------------------------


RELIABILITY_REASONS: tuple[str, ...] = (
    "",
    "rank_deficient",
    "too_far",
    "unstable",
    "no_normal_space",
)


@dataclass(frozen=True)
class ReliabilityReport:
    """Per-query reliability flags and their failure reasons."""

    reliable: np.ndarray
    """``(M,)`` boolean array; true exactly when :attr:`reason` is empty."""

    reason: np.ndarray
    """``(M,)`` string array; empty string for reliable neighborhoods."""

    counts: dict[str, int]
    """Number of queries per reason (``"ok"`` counts reliable queries)."""


def assess_reliability(
    numerical_rank: Any,
    kth_distance: Any,
    *,
    ambient_dim: int,
    tangent_dim: int,
    direction_change_degrees: Any = None,
    rank_required: int | None = None,
    max_kth_distance: float | None = None,
    max_direction_change_degrees: float | None = None,
) -> ReliabilityReport:
    """Classify local neighborhoods as reliable or fallback with a reason.

    Priority order: ``no_normal_space`` (when ``tangent_dim >= ambient_dim``),
    ``rank_deficient`` (``numerical_rank < rank_required``, default
    ``tangent_dim``), ``too_far`` (``kth_distance > max_kth_distance``) and
    ``unstable`` (non-finite or ``direction_change_degrees >
    max_direction_change_degrees``).  Thresholds that are omitted disable the
    corresponding check.  ``a posteriori`` callers can calibrate the thresholds
    on validation data and keep the reason counts.
    """
    if isinstance(ambient_dim, bool) or not isinstance(ambient_dim, (int, np.integer)):
        raise TypeError("ambient_dim must be an integer")
    ambient = int(ambient_dim)
    if ambient < 1:
        raise ValueError(f"ambient_dim must be positive, got {ambient}")
    if isinstance(tangent_dim, bool) or not isinstance(tangent_dim, (int, np.integer)):
        raise TypeError("tangent_dim must be an integer")
    tangent = int(tangent_dim)
    if tangent < 0 or tangent > ambient:
        raise ValueError(f"tangent_dim must satisfy 0 <= d <= {ambient}, got {tangent}")
    ranks = np.atleast_1d(np.asarray(numerical_rank))
    distances = np.atleast_1d(np.asarray(kth_distance, dtype=np.float64))
    if ranks.ndim != 1 or distances.ndim != 1:
        raise ValueError("numerical_rank and kth_distance must be 1-D")
    if ranks.shape != distances.shape:
        raise ValueError(
            f"length mismatch: numerical_rank {ranks.shape} vs kth_distance "
            f"{distances.shape}"
        )
    if ranks.size == 0:
        raise ValueError("reliability inputs must not be empty")
    if not np.issubdtype(ranks.dtype, np.integer):
        if not np.all(np.isfinite(ranks)) or not np.all(ranks == np.round(ranks)):
            raise ValueError("numerical_rank must contain integers")
        ranks = ranks.astype(np.int64)
    if np.any(ranks < 0):
        raise ValueError("numerical_rank must be non-negative")
    if not np.all(np.isfinite(distances)) or np.any(distances < 0.0):
        raise ValueError("kth_distance must be finite and non-negative")
    changes: np.ndarray | None = None
    if direction_change_degrees is not None:
        changes = np.atleast_1d(np.asarray(direction_change_degrees, dtype=np.float64))
        if changes.ndim != 1 or changes.shape != distances.shape:
            raise ValueError(
                "direction_change_degrees must be a 1-D array matching kth_distance"
            )
    required = tangent if rank_required is None else int(rank_required)
    if required < 0 or required > ambient:
        raise ValueError(
            f"rank_required must satisfy 0 <= rank <= {ambient}, got {required}"
        )
    if max_kth_distance is not None:
        max_kth_distance = float(max_kth_distance)
        if not np.isfinite(max_kth_distance) or max_kth_distance < 0.0:
            raise ValueError("max_kth_distance must be finite and non-negative")
    if max_direction_change_degrees is not None:
        max_direction_change_degrees = float(max_direction_change_degrees)
        if (
            not np.isfinite(max_direction_change_degrees)
            or max_direction_change_degrees < 0.0
        ):
            raise ValueError(
                "max_direction_change_degrees must be finite and non-negative"
            )

    reasons = np.full(distances.shape, "", dtype=object)
    if tangent >= ambient:
        reasons[:] = "no_normal_space"
    else:
        rank_bad = ranks < required
        reasons[rank_bad] = "rank_deficient"
        if max_kth_distance is not None:
            too_far = distances > max_kth_distance
            reasons[(reasons == "") & too_far] = "too_far"
        if changes is not None and max_direction_change_degrees is not None:
            unstable = (~np.isfinite(changes)) | (
                changes > max_direction_change_degrees
            )
            reasons[(reasons == "") & unstable] = "unstable"
    counts = {"ok": 0}
    for reason in RELIABILITY_REASONS[1:]:
        counts[reason] = 0
    for reason in reasons:
        key = str(reason) if reason else "ok"
        counts[key] = counts.get(key, 0) + 1
    reliable = np.asarray([reason == "" for reason in reasons], dtype=bool)
    return ReliabilityReport(reliable=reliable, reason=reasons, counts=counts)


@dataclass(frozen=True)
class ScaleGeometry:
    """Batched local PCA geometry for one neighborhood size ``k``."""

    k: int
    neighbor_indices: np.ndarray
    kth_distance: np.ndarray
    mean: np.ndarray
    tangent_basis: np.ndarray
    normal_basis: np.ndarray
    eigenvalues: np.ndarray
    numerical_rank: np.ndarray
    rank_deficient: np.ndarray
    normal_angle_degrees: np.ndarray | None
    tangent_dim: int
    ambient_dim: int

    @property
    def normal_dim(self) -> int:
        return int(self.ambient_dim - self.tangent_dim)


@dataclass(frozen=True)
class MultiScaleGeometry:
    """Multi-scale local PCA estimates and cross-scale subspace angles."""

    k_values: tuple[int, ...]
    tangent_dim: int
    ambient_dim: int
    query_count: int
    scales: tuple[ScaleGeometry, ...]
    tangent_cross_scale_degrees: np.ndarray
    normal_cross_scale_degrees: np.ndarray
    true_normals: np.ndarray | None = None

    @property
    def normal_dim(self) -> int:
        return int(self.ambient_dim - self.tangent_dim)

    def scale(self, k: int) -> ScaleGeometry:
        for scale in self.scales:
            if scale.k == int(k):
                return scale
        raise KeyError(
            f"unknown neighborhood scale k={k}; available scales: {self.k_values}"
        )

    def tangent_max_change_degrees(self) -> np.ndarray:
        """Maximum tangent principal angle against other scales, ``(M, S)``."""
        if self.tangent_cross_scale_degrees.shape[1] <= 1:
            return np.zeros((self.query_count, 1), dtype=np.float64)
        return np.max(self.tangent_cross_scale_degrees, axis=-1)

    def normal_max_change_degrees(self) -> np.ndarray:
        """Maximum normal principal angle against other scales, ``(M, S)``."""
        if self.normal_dim == 0:
            return np.full(
                (self.query_count, len(self.k_values)), np.nan, dtype=np.float64
            )
        if self.normal_cross_scale_degrees.shape[1] <= 1:
            return np.zeros((self.query_count, 1), dtype=np.float64)
        return np.max(self.normal_cross_scale_degrees, axis=-1)


def estimate_multiscale_geometry(
    library: Any,
    queries: Any,
    k_values: Sequence[int],
    *,
    tangent_dim: int,
    library_ids: Sequence[Any] | None = None,
    query_ids: Sequence[Any] | None = None,
    sample_ids: Sequence[Any] | None = None,
    query_library_indices: Sequence[int] | None = None,
    exclude_self: bool = False,
    relative_tolerance: float = 1e-6,
    true_normals: Any = None,
) -> MultiScaleGeometry:
    """Estimate local tangent/normal geometry across several neighborhood sizes.

    Every ``k`` in ``k_values`` triggers exact neighbor search against the
    clean ``library`` followed by :func:`local_pca` with the fixed
    ``tangent_dim`` (the known/estimated intrinsic dimension).  Cross-scale
    tangent and normal stability are reported as maximum principal angles
    between every pair of scales.  ``true_normals`` (optional ``(M, D)`` unit
    vectors) yields sign-flip-invariant normal angles; when there is no normal
    space (``tangent_dim == ambient_dim``) those angles and the normal
    cross-scale matrix are NaN and callers should classify the queries as
    ``no_normal_space``.
    """
    points = _as_matrix(library, "library")
    query_array = _as_matrix(queries, "queries", allow_1d=True)
    if points.shape[1] != query_array.shape[1]:
        raise ValueError(
            f"library ambient dimension {points.shape[1]} does not match "
            f"queries dimension {query_array.shape[1]}"
        )
    ambient_dim = int(points.shape[1])
    query_count = int(query_array.shape[0])
    if isinstance(tangent_dim, bool) or not isinstance(tangent_dim, (int, np.integer)):
        raise TypeError("tangent_dim must be an integer")
    tangent = int(tangent_dim)
    if tangent < 1 or tangent > ambient_dim:
        raise ValueError(
            f"tangent_dim must satisfy 1 <= d <= {ambient_dim}, got {tangent}"
        )
    raw_k = list(k_values)
    if not raw_k:
        raise ValueError("k_values must contain at least one neighborhood size")
    parsed_k: list[int] = []
    for value in raw_k:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"neighborhood sizes must be integers, got {value!r}")
        parsed_k.append(int(value))
    if any(value < 1 for value in parsed_k):
        raise ValueError("neighborhood sizes must be positive")
    if len(set(parsed_k)) != len(parsed_k):
        raise ValueError("k_values must not contain duplicates")
    sorted_k = tuple(sorted(parsed_k))

    normal_array: np.ndarray | None = None
    if true_normals is not None:
        raw_normals = np.asarray(true_normals, dtype=np.float64)
        if raw_normals.ndim == 1:
            raw_normals = raw_normals.reshape(1, -1)
        if raw_normals.ndim != 2 or raw_normals.shape[1] != ambient_dim:
            raise ValueError(
                f"true_normals must have shape ({query_count}, {ambient_dim}) "
                f"or ({ambient_dim},), got {raw_normals.shape}"
            )
        if raw_normals.shape[0] != query_count:
            raise ValueError(
                f"true_normals count {raw_normals.shape[0]} does not match "
                f"query count {query_count}"
            )
        if not np.all(np.isfinite(raw_normals)):
            raise ValueError("true_normals contains non-finite values")
        normal_array = _normalize_rows(raw_normals, "true_normals")

    normal_dim = ambient_dim - tangent
    scale_entries: list[ScaleGeometry] = []
    for k in sorted_k:
        neighborhoods = find_neighborhoods(
            points,
            query_array,
            k,
            library_ids=library_ids,
            query_ids=query_ids,
            sample_ids=sample_ids,
            query_library_indices=query_library_indices,
            exclude_self=exclude_self,
        )
        means = np.empty((query_count, ambient_dim), dtype=np.float64)
        tangent_bases = np.empty((query_count, ambient_dim, tangent), dtype=np.float64)
        normal_bases = np.empty(
            (query_count, ambient_dim, normal_dim), dtype=np.float64
        )
        eigenvalues = np.empty((query_count, ambient_dim), dtype=np.float64)
        ranks = np.empty(query_count, dtype=np.int64)
        deficient = np.empty(query_count, dtype=bool)
        for query_index in range(query_count):
            result = local_pca(
                points[neighborhoods.indices[query_index]],
                tangent_dim=tangent,
                relative_tolerance=relative_tolerance,
                kth_distance=float(neighborhoods.distances[query_index, -1]),
            )
            means[query_index] = result.mean
            tangent_bases[query_index] = result.tangent_basis
            normal_bases[query_index] = result.normal_basis
            eigenvalues[query_index] = result.eigenvalues
            ranks[query_index] = result.numerical_rank
            deficient[query_index] = result.rank_deficient
        if normal_array is not None:
            if normal_dim > 0:
                angles = np.asarray(
                    normal_space_angle_degrees(normal_bases, normal_array),
                    dtype=np.float64,
                )
            else:
                angles = np.full(query_count, np.nan, dtype=np.float64)
        else:
            angles = None
        scale_entries.append(
            ScaleGeometry(
                k=k,
                neighbor_indices=neighborhoods.indices,
                kth_distance=neighborhoods.distances[:, -1],
                mean=means,
                tangent_basis=tangent_bases,
                normal_basis=normal_bases,
                eigenvalues=eigenvalues,
                numerical_rank=ranks,
                rank_deficient=deficient,
                normal_angle_degrees=angles,
                tangent_dim=tangent,
                ambient_dim=ambient_dim,
            )
        )

    scale_count = len(scale_entries)
    tangent_cross = np.zeros((query_count, scale_count, scale_count), dtype=np.float64)
    if normal_dim > 0:
        normal_cross: np.ndarray = np.zeros(
            (query_count, scale_count, scale_count), dtype=np.float64
        )
    else:
        normal_cross = np.full(
            (query_count, scale_count, scale_count), np.nan, dtype=np.float64
        )
    for first in range(scale_count):
        for second in range(first + 1, scale_count):
            tangent_angles = principal_angles_degrees(
                scale_entries[first].tangent_basis,
                scale_entries[second].tangent_basis,
            )
            tangent_change = np.max(tangent_angles, axis=-1)
            tangent_cross[:, first, second] = tangent_change
            tangent_cross[:, second, first] = tangent_change
            if normal_dim > 0:
                normal_angles = principal_angles_degrees(
                    scale_entries[first].normal_basis,
                    scale_entries[second].normal_basis,
                )
                normal_change = np.max(normal_angles, axis=-1)
                normal_cross[:, first, second] = normal_change
                normal_cross[:, second, first] = normal_change
    return MultiScaleGeometry(
        k_values=sorted_k,
        tangent_dim=tangent,
        ambient_dim=ambient_dim,
        query_count=query_count,
        scales=tuple(scale_entries),
        tangent_cross_scale_degrees=tangent_cross,
        normal_cross_scale_degrees=normal_cross,
        true_normals=normal_array,
    )


__all__ = [
    "RELIABILITY_REASONS",
    "ROUNDING_RULES",
    "LocalPCA",
    "MultiScaleGeometry",
    "Neighborhoods",
    "ReliabilityReport",
    "ScaleGeometry",
    "TwoNNResult",
    "assess_reliability",
    "estimate_multiscale_geometry",
    "estimate_twonn",
    "find_neighborhoods",
    "local_pca",
    "normal_angle_degrees",
    "normal_project",
    "normal_projector_from_basis",
    "normal_space_angle_degrees",
    "principal_angles_degrees",
    "subspace_overlap",
    "tangent_project",
]
