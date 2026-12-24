"""Generic normal-space geometry estimation and sample denoising.

This module is shared by groups F (isotropic inflation + normal-score
denoising) and E (normal inflation + normal-score denoising).  It loads a
frozen latent-geometry run, estimates a local tangent/normal space at arbitrary
generation points against the training-only latent bank, and applies either:

* the normal-score update ``y + alpha * sigma2_dir * P_N(y) g_theta(y)`` where
  ``g_theta`` is the full flow log-density input gradient (including logdet), or
* the local PCA affine projection ``m + U U^T (y - m)``.

Unreliable neighborhoods fall back to the input unchanged, are counted in the
denominator, and are reported by reason (``too_far``, ``rank_deficient``,
``unstable`` or ``no_normal_space``).  When the geometry run is
``not_evaluable`` or there is no normal space, every sample is marked
``no_normal_space`` and no denoising update is applied.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import geometry
from .latent_geometry import (
    LatentBank,
    LatentGeometryError,
    QueryGeometryResult,
    ScaleGeometryResult,
    load_codec_latent_artifacts,
    load_geometry_diagnostics,
    summarize_reliability,
    validate_training_bank,
)
from .updates import (
    local_pca_projection,
    normal_project,
    normal_score_update,
    tangent_project,
)

RELIABILITY_KEYS: tuple[str, ...] = (
    "ok",
    "too_far",
    "rank_deficient",
    "unstable",
    "no_normal_space",
)


class DenoiseError(RuntimeError):
    """Raised for invalid, missing, corrupt or non-finite geometry/denoise data."""


# ---------------------------------------------------------------------------
# Geometry reference loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeometryReference:
    """Validated frozen geometry run plus its training-only latent bank."""

    geometry_dir: Path
    geometry_id: str
    dataset: str
    status: str
    reason: str
    not_evaluable: bool
    tangent_dim: int
    ambient_dim: int
    reference_k: int
    k_values: tuple[int, ...]
    relative_tolerance: float
    thresholds: dict[str, Any]
    max_kth_distance: float | None
    max_direction_change_degrees: float | None
    bank: LatentBank | None
    binding: dict[str, Any]
    library_verification: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def normal_dim(self) -> int:
        return max(int(self.ambient_dim) - int(self.tangent_dim), 0)

    @property
    def evaluable(self) -> bool:
        return (
            self.status == "ok"
            and not self.not_evaluable
            and self.tangent_dim >= 1
            and self.tangent_dim < self.ambient_dim
            and self.bank is not None
        )


def _wrap_geometry_error(
    geometry_dir: Path, exc: Exception, action: str
) -> DenoiseError:
    return DenoiseError(
        f"failed to {action} geometry run {geometry_dir}: {type(exc).__name__}: {exc}"
    )


def _first_non_none(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _parse_k_values(values: Any, *, context: str, minimum: int = 2) -> tuple[int, ...]:
    if values is None:
        raise DenoiseError(f"geometry configuration is missing k_values ({context})")
    raw = list(values)
    if not raw:
        raise DenoiseError(f"k_values must not be empty ({context})")
    parsed: list[int] = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise DenoiseError(f"k_values must be integers, got {value!r} ({context})")
        number = int(value)
        if number < minimum:
            raise DenoiseError(
                f"k_values entries must be >= {minimum}, got {number} ({context})"
            )
        parsed.append(number)
    if len(set(parsed)) != len(parsed):
        raise DenoiseError(f"k_values must not contain duplicates ({context})")
    return tuple(sorted(parsed))


def _optional_non_negative_threshold(
    value: Any, name: str, *, context: str
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise DenoiseError(f"{name} must be a finite non-negative number ({context})")
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise DenoiseError(
            f"{name} must be finite and non-negative, got {value!r} ({context})"
        )
    return number


def _validate_binding_value(
    name: str,
    expected: str | None,
    recorded: Any,
    *,
    geometry_dir: Path,
) -> None:
    if expected is None:
        return
    if recorded is None:
        raise DenoiseError(
            f"geometry run {geometry_dir} is missing {name} binding "
            f"(expected {expected!r})"
        )
    if str(recorded) != str(expected):
        raise DenoiseError(
            f"github geometry {name} mismatch in {geometry_dir}: expected "
            f"{expected!r}, recorded {recorded!r}"
        )


def load_geometry_reference(
    geometry_dir: Path | str,
    *,
    codec_dir: Path | str | None = None,
    dataset: str | None = None,
    latent_dim: int | None = None,
    expected_codec_id: str | None = None,
    expected_codec_weights_hash: str | None = None,
    expected_normalization_id: str | None = None,
    expected_split_id: str | None = None,
    verify_training_only: bool = True,
) -> GeometryReference:
    """Load a completed geometry run and its training-only latent bank.

    Uses :func:`latent_geometry.load_geometry_diagnostics`, which verifies all
    recorded artifact hashes and accepts ``ok``/``not_evaluable`` runs.  The
    persisted k-d tree bank is loaded with :meth:`LatentBank.load` and checked
    to contain only training split sample IDs (no validation/test leakage)
    unless ``verify_training_only`` is disabled.
    """
    source = Path(geometry_dir)
    try:
        diagnostics = load_geometry_diagnostics(source)
    except LatentGeometryError as exc:
        raise _wrap_geometry_error(source, exc, "load") from exc
    except Exception as exc:
        raise _wrap_geometry_error(source, exc, "load") from exc
    geometry_doc = dict(diagnostics.get("geometry") or {})
    config_doc = diagnostics.get("config") or {}
    config = dict(config_doc.get("config", {})) if isinstance(config_doc, dict) else {}
    manifest = dict(diagnostics.get("manifest") or {})
    thresholds_doc = diagnostics.get("thresholds") or {}
    if not isinstance(thresholds_doc, dict):
        raise DenoiseError(
            f"invalid thresholds.json in geometry run {source}: expected an object"
        )

    recorded_dataset = _first_non_none(
        geometry_doc.get("dataset"), config.get("dataset"), manifest.get("dataset")
    )
    geometry_dataset = "" if recorded_dataset is None else str(recorded_dataset).lower()
    if (
        dataset is not None
        and geometry_dataset
        and geometry_dataset != str(dataset).lower()
    ):
        raise DenoiseError(
            f"geometry run dataset mismatch in {source}: expected "
            f"{str(dataset).lower()!r}, recorded {geometry_dataset!r}"
        )
    resolved_dataset = geometry_dataset or (
        str(dataset).lower() if dataset is not None else ""
    )

    ambient_raw = _first_non_none(
        geometry_doc.get("latent_dim"),
        geometry_doc.get("D"),
        config.get("latent_dim"),
        manifest.get("D"),
    )
    try:
        ambient_dim = int(ambient_raw)
    except (TypeError, ValueError) as exc:
        raise DenoiseError(
            f"geometry run {source} is missing a valid latent dimension"
        ) from exc
    if ambient_dim < 1:
        raise DenoiseError(
            f"geometry run {source} has invalid latent dimension {ambient_dim}"
        )
    if latent_dim is not None and ambient_dim != int(latent_dim):
        raise DenoiseError(
            f"geometry run latent dimension mismatch in {source}: expected "
            f"{int(latent_dim)}, recorded {ambient_dim}"
        )

    tangent_raw = _first_non_none(
        geometry_doc.get("evaluation_tangent_dim"),
        geometry_doc.get("tangent_dim"),
        config.get("tangent_dim"),
        manifest.get("tangent_dim"),
        ambient_dim,
    )
    try:
        tangent_dim = int(tangent_raw)
    except (TypeError, ValueError) as exc:
        raise DenoiseError(
            f"geometry run {source} has invalid tangent dimension {tangent_raw!r}"
        ) from exc
    if tangent_dim < 0 or tangent_dim > ambient_dim:
        raise DenoiseError(
            f"geometry run {source} tangent_dim={tangent_dim} is outside "
            f"[0, {ambient_dim}]"
        )

    manifest_status = str(manifest.get("status", "ok"))
    not_evaluable = bool(
        manifest_status == "not_evaluable"
        or geometry_doc.get("not_evaluable")
        or geometry_doc.get("status") == "not_evaluable"
    )
    status = "not_evaluable" if not_evaluable else "ok"
    geometry_reason = str(
        _first_non_none(
            geometry_doc.get("reason"),
            manifest.get("geometry_reason"),
            manifest.get("reason") if not_evaluable else None,
            "",
        )
        or ""
    )
    if not_evaluable and not geometry_reason:
        geometry_reason = "geometry not evaluable"

    max_kth = _optional_non_negative_threshold(
        thresholds_doc.get("max_kth_distance"),
        "max_kth_distance",
        context=str(source),
    )
    max_direction = _optional_non_negative_threshold(
        thresholds_doc.get("max_direction_change_degrees"),
        "max_direction_change_degrees",
        context=str(source),
    )
    reference_raw = _first_non_none(
        thresholds_doc.get("reference_k"),
        geometry_doc.get("reference_k"),
        config.get("reference_k"),
    )
    if reference_raw is None:
        raise DenoiseError(
            f"geometry run {source} is missing reference_k configuration"
        )
    try:
        reference_k = int(reference_raw)
    except (TypeError, ValueError) as exc:
        raise DenoiseError(
            f"geometry run {source} has invalid reference_k={reference_raw!r}"
        ) from exc

    k_raw = _first_non_none(
        thresholds_doc.get("k_values"),
        geometry_doc.get("k_values"),
        config.get("k_values"),
    )
    k_values = _parse_k_values(k_raw, context=str(source))
    if reference_k not in k_values:
        raise DenoiseError(
            f"geometry run {source} reference_k={reference_k} is not in "
            f"k_values={k_values}"
        )

    tolerance_raw = _first_non_none(
        geometry_doc.get("relative_tolerance"),
        config.get("relative_tolerance"),
        thresholds_doc.get("relative_tolerance"),
        1e-6,
    )
    relative_tolerance = float(tolerance_raw)
    if not np.isfinite(relative_tolerance) or relative_tolerance < 0.0:
        raise DenoiseError(
            f"geometry run {source} has invalid relative_tolerance="
            f"{relative_tolerance!r}"
        )

    binding = dict(geometry_doc.get("binding") or {})
    recorded_codec_id = _first_non_none(
        binding.get("codec_id"),
        geometry_doc.get("codec_id"),
        config.get("codec_id"),
        manifest.get("codec_id"),
    )
    recorded_weights_hash = _first_non_none(
        binding.get("codec_weights_hash"),
        binding.get("weights_hash"),
        geometry_doc.get("codec_weights_hash"),
        config.get("codec_weights_hash"),
        manifest.get("codec_weights_hash"),
    )
    recorded_normalization_id = _first_non_none(
        binding.get("normalization_id"),
        geometry_doc.get("normalization_id"),
        config.get("normalization_id"),
        manifest.get("normalization_id"),
    )
    recorded_split_id = _first_non_none(
        binding.get("split_id"),
        geometry_doc.get("split_id"),
        config.get("split_id"),
        manifest.get("split_id"),
    )
    _validate_binding_value(
        "codec_id",
        expected_codec_id,
        recorded_codec_id,
        geometry_dir=source,
    )
    _validate_binding_value(
        "codec_weights_hash",
        expected_codec_weights_hash,
        recorded_weights_hash,
        geometry_dir=source,
    )
    _validate_binding_value(
        "normalization_id",
        expected_normalization_id,
        recorded_normalization_id,
        geometry_dir=source,
    )
    _validate_binding_value(
        "split_id",
        expected_split_id,
        recorded_split_id,
        geometry_dir=source,
    )

    try:
        bank = LatentBank.load(source)
    except Exception as exc:
        raise _wrap_geometry_error(source, exc, "load latent bank from") from exc
    if bank.dim != ambient_dim:
        raise DenoiseError(
            f"latent bank dimension mismatch in {source}: bank has {bank.dim}, "
            f"geometry records {ambient_dim}"
        )

    resolved_codec_dir: Path | None
    if codec_dir is not None:
        resolved_codec_dir = Path(codec_dir)
    else:
        recorded_codec_dir = _first_non_none(
            config.get("codec_dir"), binding.get("codec_dir")
        )
        resolved_codec_dir = (
            None if recorded_codec_dir is None else Path(str(recorded_codec_dir))
        )
    if verify_training_only:
        if resolved_codec_dir is None or not resolved_codec_dir.is_dir():
            raise DenoiseError(
                f"cannot verify training-only latent bank for geometry run "
                f"{source}: codec directory unavailable "
                f"({resolved_codec_dir})"
            )
        try:
            codec_artifacts = load_codec_latent_artifacts(
                resolved_codec_dir,
                dataset=resolved_dataset or None,
                latent_dim=ambient_dim,
                verify_weights=False,
                verify_run_files=False,
            )
        except Exception as exc:
            raise DenoiseError(
                f"failed to load codec latent artifacts from {resolved_codec_dir} "
                f"for training-only bank verification of {source}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if (
            recorded_codec_id is not None
            and str(recorded_codec_id) != codec_artifacts.codec_id
        ):
            raise DenoiseError(
                f"geometry codec_id mismatch in {source}: geometry records "
                f"{recorded_codec_id!r}, codec dir {resolved_codec_dir} has "
                f"{codec_artifacts.codec_id!r}"
            )
        if (
            recorded_normalization_id is not None
            and str(recorded_normalization_id) != codec_artifacts.normalization_id
        ):
            raise DenoiseError(
                f"geometry normalization_id mismatch in {source}: geometry records "
                f"{recorded_normalization_id!r}, codec dir has "
                f"{codec_artifacts.normalization_id!r}"
            )
        if (
            recorded_split_id is not None
            and str(recorded_split_id) != codec_artifacts.split_id
        ):
            raise DenoiseError(
                f"geometry split_id mismatch in {source}: geometry records "
                f"{recorded_split_id!r}, codec dir has {codec_artifacts.split_id!r}"
            )
        try:
            validation = validate_training_bank(bank, codec_artifacts)
        except LatentGeometryError as exc:
            raise DenoiseError(
                f"geometry latent bank failed training-only verification in "
                f"{source}: {exc}"
            ) from exc
        library_verification = {
            **validation,
            "ok": True,
            "verified": True,
            "library": "geometry_latent_bank",
            "codec_dir": str(resolved_codec_dir),
        }
    else:
        library_verification = {
            "ok": True,
            "verified": False,
            "library": "geometry_latent_bank",
        }

    return GeometryReference(
        geometry_dir=source.resolve(),
        geometry_id=str(
            _first_non_none(
                diagnostics.get("geometry_id"),
                geometry_doc.get("geometry_id"),
                manifest.get("geometry_id"),
                source.name,
            )
        ),
        dataset=resolved_dataset,
        status=status,
        reason=geometry_reason,
        not_evaluable=not_evaluable,
        tangent_dim=tangent_dim,
        ambient_dim=ambient_dim,
        reference_k=reference_k,
        k_values=k_values,
        relative_tolerance=relative_tolerance,
        thresholds=dict(thresholds_doc),
        max_kth_distance=max_kth,
        max_direction_change_degrees=max_direction,
        bank=bank,
        binding=binding,
        library_verification=library_verification,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Generation-point geometry
# ---------------------------------------------------------------------------


def make_neighborhood_id(geometry_id: str, reference_k: int) -> str:
    """Stable identifier for the neighborhood configuration at generation points."""
    return f"nb_{geometry_id}_refk{int(reference_k)}"


def _as_query_matrix(value: Any, dim: int, *, context: str) -> np.ndarray:
    try:
        array = np.asarray(value)
    except Exception as exc:
        raise DenoiseError(f"invalid queries in {context}: {exc}") from exc
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise DenoiseError(
            f"expected 2-D queries with shape (N, {dim}) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if array.shape[0] < 1 or array.shape[1] != dim:
        raise DenoiseError(
            f"expected non-empty queries with trailing dimension {dim} in "
            f"{context}, got shape {tuple(array.shape)}"
        )
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
        array.dtype, np.bool_
    ):
        raise DenoiseError(f"queries must be numeric in {context}")
    values = np.ascontiguousarray(array, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise DenoiseError(f"non-finite queries in {context}")
    return values


def summarize_reasons(reasons: Any) -> dict[str, Any]:
    """Count reliable/fallback reasons and their fractions over all samples."""
    items = [str(item) if item is not None else "" for item in list(reasons)]
    counts = {key: 0 for key in RELIABILITY_KEYS}
    for reason in items:
        key = reason if reason else "ok"
        counts[key] = counts.get(key, 0) + 1
    total = len(items)
    fractions = {
        key: (float(value) / float(total) if total else 0.0)
        for key, value in counts.items()
    }
    reliable_count = int(counts.get("ok", 0))
    return {
        "total": int(total),
        "count": int(total),
        "reliable_count": reliable_count,
        "reliable_fraction": float(fractions.get("ok", 0.0)),
        "unreliable_count": int(total - reliable_count),
        "unreliable_fraction": (
            float(total - reliable_count) / float(total) if total else 0.0
        ),
        "counts": counts,
        "fractions": fractions,
    }


@dataclass
class GenerationGeometryResult:
    """Local normal-space geometry estimated at a batch of generation points."""

    geometry_id: str
    geometry_dir: str
    geometry_status: str
    geometry_reason: str
    not_evaluable: bool
    evaluable: bool
    neighborhood_id: str
    tangent_dim: int
    ambient_dim: int
    normal_dim: int
    reference_k: int
    k_values: tuple[int, ...]
    relative_tolerance: float
    query_count: int
    mean: np.ndarray
    tangent_basis: np.ndarray
    normal_basis: np.ndarray
    kth_distance: np.ndarray
    numerical_rank: np.ndarray
    direction_change_degrees: np.ndarray
    reliable: np.ndarray
    reason: np.ndarray
    neighbor_indices: np.ndarray
    neighbor_distances: np.ndarray
    neighbor_ids: np.ndarray
    counts: dict[str, int]
    fractions: dict[str, float]
    total: int
    reliable_count: int
    reliable_fraction: float
    unreliable_count: int
    unreliable_fraction: float
    thresholds: dict[str, Any]
    timings: dict[str, float]
    retrieval_ms: float | None = None
    local_pca_ms: float | None = None

    def summary(self) -> dict[str, Any]:
        """JSON-friendly geometry/retry summary (without per-sample arrays)."""
        return {
            "geometry_id": self.geometry_id,
            "geometry_dir": self.geometry_dir,
            "geometry_status": self.geometry_status,
            "geometry_reason": self.geometry_reason,
            "not_evaluable": bool(self.not_evaluable),
            "evaluable": bool(self.evaluable),
            "neighborhood_id": self.neighborhood_id,
            "tangent_dim": int(self.tangent_dim),
            "ambient_dim": int(self.ambient_dim),
            "normal_dim": int(self.normal_dim),
            "reference_k": int(self.reference_k),
            "k_values": [int(k) for k in self.k_values],
            "relative_tolerance": float(self.relative_tolerance),
            "query_count": int(self.query_count),
            "total": int(self.total),
            "counts": {key: int(value) for key, value in self.counts.items()},
            "fractions": {key: float(value) for key, value in self.fractions.items()},
            "reliable_count": int(self.reliable_count),
            "reliable_fraction": float(self.reliable_fraction),
            "unreliable_count": int(self.unreliable_count),
            "unreliable_fraction": float(self.unreliable_fraction),
            "thresholds": dict(self.thresholds),
            "timings": {key: float(value) for key, value in self.timings.items()},
            "retrieval_ms": self.retrieval_ms,
            "local_pca_ms": self.local_pca_ms,
            "reasons": [str(item) for item in self.reason.tolist()],
        }


def _parse_effective_thresholds(
    reference: GeometryReference,
    override: Mapping[str, Any] | None,
    *,
    context: str,
) -> dict[str, Any]:
    thresholds = dict(reference.thresholds)
    if override:
        thresholds.update(dict(override))
    max_kth = _optional_non_negative_threshold(
        thresholds.get("max_kth_distance", reference.max_kth_distance),
        "max_kth_distance",
        context=context,
    )
    max_direction = _optional_non_negative_threshold(
        thresholds.get(
            "max_direction_change_degrees",
            reference.max_direction_change_degrees,
        ),
        "max_direction_change_degrees",
        context=context,
    )
    thresholds["max_kth_distance"] = max_kth
    thresholds["max_direction_change_degrees"] = max_direction
    return thresholds


def estimate_generation_geometry(
    queries: Any,
    reference: GeometryReference,
    *,
    k_values: Sequence[int] | None = None,
    reference_k: int | None = None,
    relative_tolerance: float | None = None,
    thresholds: Mapping[str, Any] | None = None,
    query_ids: Any | None = None,
    exclude_self: bool = False,
    context: str = "generation geometry",
) -> GenerationGeometryResult:
    """Estimate tangent/normal spaces at generation points using a train bank.

    Multi-scale local PCA is computed for every configured ``k`` and
    cross-scale principal angles provide the direction stability.  Reliability
    classification uses the geometry run's validation-calibrated thresholds
    (with optional overrides) and the same priority order as
    :func:`geometry.assess_reliability`.  If the geometry run is
    ``not_evaluable`` or has no normal space, no retrieval is performed and all
    samples are marked ``no_normal_space`` so callers keep the input unchanged.

    When ``exclude_self`` is true, ``query_ids`` supplies one sample identifier
    per query and a library row is excluded from that query when its sample ID
    matches.  This is used when estimating normal spaces at clean training
    points; generation queries leave the default ``exclude_self=False``.
    """
    started = time.perf_counter()
    if not isinstance(reference, GeometryReference):
        raise DenoiseError(
            f"reference must be a GeometryReference in {context}, got "
            f"{type(reference).__name__}"
        )
    ambient_dim = int(reference.ambient_dim)
    query_array = _as_query_matrix(queries, ambient_dim, context=context)
    query_count = int(query_array.shape[0])
    resolved_query_ids: list[Any] | None = None
    if exclude_self:
        if query_ids is None:
            raise DenoiseError(f"exclude_self=True requires query_ids ({context})")
        try:
            resolved_query_ids = list(query_ids)
        except TypeError as exc:
            raise DenoiseError(
                f"query_ids must be a sequence of sample identifiers ({context})"
            ) from exc
        if len(resolved_query_ids) != query_count:
            raise DenoiseError(
                f"query_ids length {len(resolved_query_ids)} does not match "
                f"query count {query_count} ({context})"
            )
    effective_k = (
        tuple(reference.k_values)
        if k_values is None
        else _parse_k_values(k_values, context=context)
    )
    effective_ref_k = (
        int(reference.reference_k) if reference_k is None else int(reference_k)
    )
    if effective_ref_k not in effective_k:
        raise DenoiseError(
            f"reference_k={effective_ref_k} must be one of k_values={effective_k} "
            f"({context})"
        )
    tolerance = (
        float(reference.relative_tolerance)
        if relative_tolerance is None
        else float(relative_tolerance)
    )
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise DenoiseError(
            f"relative_tolerance must be finite and non-negative, got "
            f"{relative_tolerance!r} ({context})"
        )
    effective_thresholds = _parse_effective_thresholds(
        reference, thresholds, context=context
    )
    tangent_dim = int(reference.tangent_dim)
    normal_dim = max(ambient_dim - tangent_dim, 0)
    evaluable = bool(
        reference.evaluable
        and 1 <= tangent_dim < ambient_dim
        and reference.bank is not None
        and reference.bank.dim == ambient_dim
        and len(reference.bank) >= min(effective_k)
    )
    neighborhood_id = make_neighborhood_id(reference.geometry_id, effective_ref_k)
    if not evaluable:
        reason_text = reference.reason or (
            "no normal space"
            if tangent_dim >= ambient_dim
            else "geometry not evaluable"
        )
        reasons = np.full(query_count, "no_normal_space", dtype=object)
        summary = summarize_reasons(reasons.tolist())
        elapsed = time.perf_counter() - started
        timings = {
            "retrieval_s": 0.0,
            "local_pca_s": 0.0,
            "geometry_s": float(elapsed),
            "retrieval_ms_per_query": 0.0,
            "local_pca_ms_per_query": 0.0,
        }
        return GenerationGeometryResult(
            geometry_id=reference.geometry_id,
            geometry_dir=str(reference.geometry_dir),
            geometry_status="not_evaluable",
            geometry_reason=reason_text,
            not_evaluable=True,
            evaluable=False,
            neighborhood_id=neighborhood_id,
            tangent_dim=tangent_dim,
            ambient_dim=ambient_dim,
            normal_dim=normal_dim,
            reference_k=effective_ref_k,
            k_values=effective_k,
            relative_tolerance=tolerance,
            query_count=query_count,
            mean=np.zeros((query_count, ambient_dim), dtype=np.float64),
            tangent_basis=np.zeros((query_count, ambient_dim, 0), dtype=np.float64),
            normal_basis=np.zeros((query_count, ambient_dim, 0), dtype=np.float64),
            kth_distance=np.zeros(query_count, dtype=np.float64),
            numerical_rank=np.zeros(query_count, dtype=np.int64),
            direction_change_degrees=np.zeros(query_count, dtype=np.float64),
            reliable=np.zeros(query_count, dtype=bool),
            reason=reasons,
            neighbor_indices=np.zeros((query_count, 0), dtype=np.int64),
            neighbor_distances=np.zeros((query_count, 0), dtype=np.float64),
            neighbor_ids=np.zeros((query_count, 0), dtype=np.int64),
            counts=summary["counts"],
            fractions=summary["fractions"],
            total=summary["total"],
            reliable_count=summary["reliable_count"],
            reliable_fraction=summary["reliable_fraction"],
            unreliable_count=summary["unreliable_count"],
            unreliable_fraction=summary["unreliable_fraction"],
            thresholds=effective_thresholds,
            timings=timings,
            retrieval_ms=None,
            local_pca_ms=None,
        )

    bank = reference.bank
    assert bank is not None
    points = bank.points
    retrieval_s = 0.0
    local_pca_s = 0.0
    scale_entries: list[ScaleGeometryResult] = []
    try:
        for k in effective_k:
            retrieval_started = time.perf_counter()
            if exclude_self:
                neighborhoods = geometry.find_neighborhoods(
                    points,
                    query_array,
                    k,
                    library_ids=bank.ids,
                    query_ids=resolved_query_ids,
                    exclude_self=True,
                    index=bank.index,
                )
            else:
                neighborhoods = geometry.find_neighborhoods(
                    points, query_array, k, index=bank.index
                )
            retrieval_s += time.perf_counter() - retrieval_started
            means = np.empty((query_count, ambient_dim), dtype=np.float64)
            tangent_bases = np.empty(
                (query_count, ambient_dim, tangent_dim), dtype=np.float64
            )
            normal_bases = np.empty(
                (query_count, ambient_dim, normal_dim), dtype=np.float64
            )
            eigenvalues = np.empty((query_count, ambient_dim), dtype=np.float64)
            ranks = np.empty(query_count, dtype=np.int64)
            deficient = np.empty(query_count, dtype=bool)
            pca_started = time.perf_counter()
            for row in range(query_count):
                result = geometry.local_pca(
                    points[neighborhoods.indices[row]],
                    tangent_dim=tangent_dim,
                    relative_tolerance=tolerance,
                    kth_distance=float(neighborhoods.distances[row, -1]),
                )
                means[row] = result.mean
                tangent_bases[row] = result.tangent_basis
                normal_bases[row] = result.normal_basis
                eigenvalues[row] = result.eigenvalues
                ranks[row] = result.numerical_rank
                deficient[row] = result.rank_deficient
            local_pca_s += time.perf_counter() - pca_started
            scale_entries.append(
                ScaleGeometryResult(
                    k=int(k),
                    neighbor_indices=neighborhoods.indices,
                    neighbor_distances=neighborhoods.distances,
                    kth_distance=neighborhoods.distances[:, -1],
                    mean=means,
                    tangent_basis=tangent_bases,
                    normal_basis=normal_bases,
                    eigenvalues=eigenvalues,
                    numerical_rank=ranks,
                    rank_deficient=deficient,
                    tangent_dim=tangent_dim,
                    ambient_dim=ambient_dim,
                )
            )
    except DenoiseError:
        raise
    except Exception as exc:
        raise DenoiseError(
            f"local geometry estimation failed in {context} for geometry run "
            f"{reference.geometry_dir}: {type(exc).__name__}: {exc}"
        ) from exc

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
    direction_change = np.zeros(query_count, dtype=np.float64)
    for first in range(scale_count):
        for second in range(first + 1, scale_count):
            tangent_angles = geometry.principal_angles_degrees(
                scale_entries[first].tangent_basis,
                scale_entries[second].tangent_basis,
            )
            tangent_change = np.max(tangent_angles, axis=-1)
            tangent_cross[:, first, second] = tangent_change
            tangent_cross[:, second, first] = tangent_change
            direction_change = np.maximum(direction_change, tangent_change)
            if normal_dim > 0:
                normal_angles = geometry.principal_angles_degrees(
                    scale_entries[first].normal_basis,
                    scale_entries[second].normal_basis,
                )
                normal_change = np.max(normal_angles, axis=-1)
                normal_cross[:, first, second] = normal_change
                normal_cross[:, second, first] = normal_change
                direction_change = np.maximum(direction_change, normal_change)
    query_geometry = QueryGeometryResult(
        k_values=effective_k,
        tangent_dim=tangent_dim,
        ambient_dim=ambient_dim,
        query_count=query_count,
        scales=tuple(scale_entries),
        tangent_cross_scale_degrees=tangent_cross,
        normal_cross_scale_degrees=normal_cross,
        direction_change_degrees=direction_change,
        retrieval_ms=None,
        local_pca_ms=None,
        timing_query_count=0,
    )
    ref_scale = query_geometry.scale(effective_ref_k)
    report = geometry.assess_reliability(
        ref_scale.numerical_rank,
        ref_scale.kth_distance,
        ambient_dim=ambient_dim,
        tangent_dim=tangent_dim,
        direction_change_degrees=direction_change,
        rank_required=tangent_dim,
        max_kth_distance=effective_thresholds["max_kth_distance"],
        max_direction_change_degrees=effective_thresholds[
            "max_direction_change_degrees"
        ],
    )
    reliability = summarize_reliability(report)
    reasons = np.asarray(
        [str(item) if item else "" for item in report.reason.tolist()],
        dtype=object,
    )
    neighbor_ids = bank.ids[ref_scale.neighbor_indices]
    elapsed = time.perf_counter() - started
    retrieval_ms = float(retrieval_s * 1000.0 / query_count) if query_count else 0.0
    local_pca_ms = float(local_pca_s * 1000.0 / query_count) if query_count else 0.0
    timings = {
        "retrieval_s": float(retrieval_s),
        "local_pca_s": float(local_pca_s),
        "geometry_s": float(elapsed),
        "retrieval_ms_per_query": retrieval_ms,
        "local_pca_ms_per_query": local_pca_ms,
    }
    return GenerationGeometryResult(
        geometry_id=reference.geometry_id,
        geometry_dir=str(reference.geometry_dir),
        geometry_status=reference.status,
        geometry_reason=reference.reason,
        not_evaluable=bool(reference.not_evaluable),
        evaluable=True,
        neighborhood_id=neighborhood_id,
        tangent_dim=tangent_dim,
        ambient_dim=ambient_dim,
        normal_dim=normal_dim,
        reference_k=effective_ref_k,
        k_values=effective_k,
        relative_tolerance=tolerance,
        query_count=query_count,
        mean=np.ascontiguousarray(ref_scale.mean),
        tangent_basis=np.ascontiguousarray(ref_scale.tangent_basis),
        normal_basis=np.ascontiguousarray(ref_scale.normal_basis),
        kth_distance=np.ascontiguousarray(ref_scale.kth_distance),
        numerical_rank=np.ascontiguousarray(ref_scale.numerical_rank),
        direction_change_degrees=np.ascontiguousarray(direction_change),
        reliable=np.ascontiguousarray(report.reliable, dtype=bool),
        reason=reasons,
        neighbor_indices=np.ascontiguousarray(ref_scale.neighbor_indices),
        neighbor_distances=np.ascontiguousarray(ref_scale.neighbor_distances),
        neighbor_ids=np.ascontiguousarray(neighbor_ids, dtype=np.int64),
        counts={key: int(value) for key, value in reliability["counts"].items()},
        fractions={
            key: float(value) for key, value in reliability["fractions"].items()
        },
        total=int(reliability["total"]),
        reliable_count=int(reliability["reliable_count"]),
        reliable_fraction=float(reliability["reliable_fraction"]),
        unreliable_count=int(reliability["unreliable_count"]),
        unreliable_fraction=float(reliability["unreliable_fraction"]),
        thresholds=effective_thresholds,
        timings=timings,
        retrieval_ms=retrieval_ms,
        local_pca_ms=local_pca_ms,
    )


# ---------------------------------------------------------------------------
# Generic denoising updates
# ---------------------------------------------------------------------------


@dataclass
class DenoiseResult:
    """Output and fallback statistics of one generic denoising step."""

    method: str
    input_y: np.ndarray
    y: np.ndarray
    score: np.ndarray | None
    projected_score: np.ndarray | None
    update: np.ndarray
    alpha: float
    sigma2_dir: float | None
    reliable: np.ndarray
    reason: np.ndarray
    counts: dict[str, int]
    fractions: dict[str, float]
    total: int
    reliable_count: int
    reliable_fraction: float
    unreliable_count: int
    unreliable_fraction: float
    fallback_kept: bool
    formula: str
    timings: dict[str, float]

    @property
    def raw_y(self) -> np.ndarray:
        return self.input_y

    @property
    def fallback_count(self) -> int:
        return int(self.unreliable_count)

    @property
    def fallback_fraction(self) -> float:
        return float(self.unreliable_fraction)

    def summary(self) -> dict[str, Any]:
        """JSON-friendly statistics (arrays excluded)."""
        update64 = self.update.astype(np.float64)
        update_norms = np.linalg.norm(update64, axis=1)
        return {
            "method": self.method,
            "alpha": float(self.alpha),
            "sigma2_dir": None if self.sigma2_dir is None else float(self.sigma2_dir),
            "formula": self.formula,
            "total": int(self.total),
            "counts": {key: int(value) for key, value in self.counts.items()},
            "fractions": {key: float(value) for key, value in self.fractions.items()},
            "reliable_count": int(self.reliable_count),
            "reliable_fraction": float(self.reliable_fraction),
            "unreliable_count": int(self.unreliable_count),
            "unreliable_fraction": float(self.unreliable_fraction),
            "fallback_count": int(self.unreliable_count),
            "fallback_fraction": float(self.unreliable_fraction),
            "fallback_kept": bool(self.fallback_kept),
            "update_mean_norm": float(np.mean(update_norms)),
            "update_max_abs": float(np.max(np.abs(update64))),
            "reasons": [str(item) for item in self.reason.tolist()],
            "timings": {key: float(value) for key, value in self.timings.items()},
        }


def _validate_alpha(alpha: Any, *, context: str) -> float:
    if isinstance(alpha, bool):
        raise DenoiseError(f"alpha must be a finite non-negative number ({context})")
    value = float(alpha)
    if not np.isfinite(value) or value < 0.0:
        raise DenoiseError(
            f"alpha must be finite and non-negative, got {alpha!r} ({context})"
        )
    return value


def _validate_sigma2_dir(sigma2_dir: Any, *, context: str) -> float:
    if isinstance(sigma2_dir, bool):
        raise DenoiseError(f"sigma2_dir must be finite and non-negative ({context})")
    value = float(sigma2_dir)
    if not np.isfinite(value) or value < 0.0:
        raise DenoiseError(
            f"sigma2_dir must be finite and non-negative, got {sigma2_dir!r} "
            f"({context})"
        )
    return value


def _validate_batch(data: Any, *, name: str, dim: int, context: str) -> np.ndarray:
    try:
        array = np.asarray(data)
    except Exception as exc:
        raise DenoiseError(f"invalid {name} in {context}: {exc}") from exc
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != int(dim):
        raise DenoiseError(
            f"expected non-empty {name} with shape (N, {dim}) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
        array.dtype, np.bool_
    ):
        raise DenoiseError(f"{name} must be numeric in {context}")
    values = np.ascontiguousarray(array, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise DenoiseError(f"non-finite values in {name} ({context})")
    return array


def _validate_geometry_result(
    geometry_result: GenerationGeometryResult,
    *,
    count: int,
    dim: int,
    context: str,
) -> None:
    if not isinstance(geometry_result, GenerationGeometryResult):
        raise DenoiseError(
            f"geometry must be a GenerationGeometryResult in {context}, got "
            f"{type(geometry_result).__name__}"
        )
    if int(geometry_result.query_count) != int(count):
        raise DenoiseError(
            f"geometry query count {geometry_result.query_count} does not match "
            f"sample count {count} ({context})"
        )
    if int(geometry_result.ambient_dim) != int(dim):
        raise DenoiseError(
            f"geometry ambient dimension {geometry_result.ambient_dim} does not "
            f"match latent dimension {dim} ({context})"
        )
    checks: tuple[tuple[str, Any, tuple[int, ...]], ...] = (
        ("mean", geometry_result.mean, (count, dim)),
        (
            "tangent_basis",
            geometry_result.tangent_basis,
            (count, dim, int(geometry_result.tangent_basis.shape[-1]))
            if geometry_result.tangent_basis.ndim == 3
            else (count, dim, 0),
        ),
        (
            "normal_basis",
            geometry_result.normal_basis,
            (count, dim, int(geometry_result.normal_basis.shape[-1]))
            if geometry_result.normal_basis.ndim == 3
            else (count, dim, 0),
        ),
        ("kth_distance", geometry_result.kth_distance, (count,)),
        ("numerical_rank", geometry_result.numerical_rank, (count,)),
        (
            "direction_change_degrees",
            geometry_result.direction_change_degrees,
            (count,),
        ),
        ("reliable", geometry_result.reliable, (count,)),
        ("reason", geometry_result.reason, (count,)),
    )
    for name, array, shape in checks:
        values = np.asarray(array)
        if values.shape != shape:
            raise DenoiseError(
                f"geometry field {name} has shape {values.shape}, expected "
                f"{shape} ({context})"
            )
        if name in {"reliable", "reason"}:
            if name == "reliable" and values.dtype != bool:
                raise DenoiseError(
                    f"geometry field reliable must be boolean ({context})"
                )
            continue
        if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
            values.dtype, np.bool_
        ):
            raise DenoiseError(f"geometry field {name} must be numeric ({context})")
        if not np.all(np.isfinite(values.astype(np.float64))):
            raise DenoiseError(f"non-finite geometry field {name} ({context})")
    if int(geometry_result.tangent_dim) < 0 or int(geometry_result.tangent_dim) > dim:
        raise DenoiseError(f"invalid geometry tangent_dim ({context})")
    for name in ("neighbor_indices", "neighbor_distances", "neighbor_ids"):
        values = np.asarray(getattr(geometry_result, name))
        if values.ndim != 2 or values.shape[0] != count:
            raise DenoiseError(
                f"geometry field {name} has invalid shape {values.shape} ({context})"
            )
        if values.size and not np.all(np.isfinite(values.astype(np.float64))):
            raise DenoiseError(f"non-finite geometry field {name} ({context})")


def normal_score_denoise(
    y: Any,
    score: Any,
    geometry_result: GenerationGeometryResult,
    *,
    sigma2_dir: float,
    alpha: float = 1.0,
    context: str = "normal score denoise",
) -> DenoiseResult:
    """Apply ``y + alpha * sigma2_dir * P_N(y) g_theta(y)`` with fallback.

    ``score`` is the full log-density input gradient (including logdet).  Only
    reliable neighborhoods are updated; unreliable samples keep the input
    exactly and remain part of the total sample count.  With ``alpha == 0`` the
    output is exactly equal to the input.
    """
    if not isinstance(geometry_result, GenerationGeometryResult):
        raise DenoiseError(
            f"geometry must be a GenerationGeometryResult in {context}, got "
            f"{type(geometry_result).__name__}"
        )
    alpha_value = _validate_alpha(alpha, context=context)
    sigma2_value = _validate_sigma2_dir(sigma2_dir, context=context)
    input_array = _validate_batch(
        y, name="y", dim=int(geometry_result.ambient_dim), context=context
    )
    score_array = _validate_batch(
        score, name="score", dim=int(geometry_result.ambient_dim), context=context
    )
    if score_array.shape != input_array.shape:
        raise DenoiseError(
            f"score shape {tuple(score_array.shape)} does not match y shape "
            f"{tuple(input_array.shape)} ({context})"
        )
    _validate_geometry_result(
        geometry_result,
        count=len(input_array),
        dim=input_array.shape[1],
        context=context,
    )
    reliable = np.asarray(geometry_result.reliable, dtype=bool)
    reasons = np.asarray(
        [str(item) if item else "" for item in geometry_result.reason.tolist()],
        dtype=object,
    )
    summary = summarize_reasons(reasons.tolist())
    input64 = input_array.astype(np.float64)
    score64 = score_array.astype(np.float64)
    tangent_basis = np.asarray(geometry_result.tangent_basis, dtype=np.float64)
    update_started = time.perf_counter()
    output = np.array(input_array, copy=True)
    projected = np.zeros_like(score_array, dtype=np.float64)
    reliable_indices = np.flatnonzero(reliable)
    if reliable_indices.size:
        if tangent_basis.ndim == 3:
            selected_basis = tangent_basis[reliable_indices]
        else:  # pragma: no cover - geometry validation expects 3-D per-sample
            selected_basis = tangent_basis
        projected_rel = np.asarray(
            normal_project(score64[reliable_indices], selected_basis),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(projected_rel)):
            raise DenoiseError(f"non-finite projected score ({context})")
        projected[reliable_indices] = projected_rel
        if alpha_value != 0.0:
            updated_rel = np.asarray(
                normal_score_update(
                    input64[reliable_indices],
                    score64[reliable_indices],
                    selected_basis,
                    sigma2_value,
                    alpha_value,
                ),
                dtype=np.float64,
            )
            if not np.all(np.isfinite(updated_rel)):
                raise DenoiseError(f"non-finite normal-score update ({context})")
            output[reliable_indices] = updated_rel.astype(output.dtype, copy=False)
    if not np.all(np.isfinite(output.astype(np.float64))):
        raise DenoiseError(f"non-finite denoised output ({context})")
    update_s = float(time.perf_counter() - update_started)
    if alpha_value == 0.0 and not np.array_equal(output, input_array):
        raise DenoiseError(f"alpha=0 did not reproduce the input ({context})")
    fallback = ~reliable
    fallback_kept = bool(
        not np.any(fallback) or np.array_equal(output[fallback], input_array[fallback])
    )
    if not fallback_kept:  # pragma: no cover - defensive
        raise DenoiseError(f"fallback samples were modified ({context})")
    update = output.astype(np.float64) - input64
    formula = "y + alpha * sigma2_dir * P_N(y) * grad_y log q_theta(y)"
    return DenoiseResult(
        method="normal_score",
        input_y=np.array(input_array, copy=True),
        y=np.ascontiguousarray(output),
        score=np.array(score_array, copy=True, order="C"),
        projected_score=np.ascontiguousarray(
            projected.astype(score_array.dtype, copy=False)
        ),
        update=np.ascontiguousarray(update),
        alpha=alpha_value,
        sigma2_dir=sigma2_value,
        reliable=reliable.copy(),
        reason=reasons,
        counts=summary["counts"],
        fractions=summary["fractions"],
        total=summary["total"],
        reliable_count=summary["reliable_count"],
        reliable_fraction=summary["reliable_fraction"],
        unreliable_count=summary["unreliable_count"],
        unreliable_fraction=summary["unreliable_fraction"],
        fallback_kept=fallback_kept,
        formula=formula,
        timings={"update_s": update_s},
    )


def local_pca_projection_denoise(
    y: Any,
    geometry_result: GenerationGeometryResult,
    *,
    context: str = "local PCA projection",
) -> DenoiseResult:
    """Apply ``m + U U^T (y - m)`` to reliable samples and keep fallbacks."""
    if not isinstance(geometry_result, GenerationGeometryResult):
        raise DenoiseError(
            f"geometry must be a GenerationGeometryResult in {context}, got "
            f"{type(geometry_result).__name__}"
        )
    input_array = _validate_batch(
        y,
        name="y",
        dim=int(geometry_result.ambient_dim),
        context=context,
    )
    _validate_geometry_result(
        geometry_result,
        count=len(input_array),
        dim=input_array.shape[1],
        context=context,
    )
    reliable = np.asarray(geometry_result.reliable, dtype=bool)
    reasons = np.asarray(
        [str(item) if item else "" for item in geometry_result.reason.tolist()],
        dtype=object,
    )
    summary = summarize_reasons(reasons.tolist())
    input64 = input_array.astype(np.float64)
    means = np.asarray(geometry_result.mean, dtype=np.float64)
    tangent_basis = np.asarray(geometry_result.tangent_basis, dtype=np.float64)
    update_started = time.perf_counter()
    output = np.array(input_array, copy=True)
    reliable_indices = np.flatnonzero(reliable)
    if reliable_indices.size:
        selected_basis = (
            tangent_basis[reliable_indices]
            if tangent_basis.ndim == 3
            else tangent_basis
        )
        updated_rel = np.asarray(
            local_pca_projection(
                input64[reliable_indices],
                means[reliable_indices],
                selected_basis,
            ),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(updated_rel)):
            raise DenoiseError(f"non-finite local PCA projection ({context})")
        output[reliable_indices] = updated_rel.astype(output.dtype, copy=False)
    if not np.all(np.isfinite(output.astype(np.float64))):
        raise DenoiseError(f"non-finite local PCA output ({context})")
    update_s = float(time.perf_counter() - update_started)
    fallback = ~reliable
    fallback_kept = bool(
        not np.any(fallback) or np.array_equal(output[fallback], input_array[fallback])
    )
    if not fallback_kept:  # pragma: no cover - defensive
        raise DenoiseError(f"fallback samples were modified ({context})")
    update = output.astype(np.float64) - input64
    return DenoiseResult(
        method="local_pca_projection",
        input_y=np.array(input_array, copy=True),
        y=np.ascontiguousarray(output),
        score=None,
        projected_score=None,
        update=np.ascontiguousarray(update),
        alpha=1.0,
        sigma2_dir=None,
        reliable=reliable.copy(),
        reason=reasons,
        counts=summary["counts"],
        fractions=summary["fractions"],
        total=summary["total"],
        reliable_count=summary["reliable_count"],
        reliable_fraction=summary["reliable_fraction"],
        unreliable_count=summary["unreliable_count"],
        unreliable_fraction=summary["unreliable_fraction"],
        fallback_kept=fallback_kept,
        formula="m + U U^T (y - m)",
        timings={"update_s": update_s},
    )


# ---------------------------------------------------------------------------
# Numerical consistency checks
# ---------------------------------------------------------------------------


def _check_prepare(
    arrays: Mapping[str, Any],
    tangent_basis: Any,
    reliable: Any | None,
    context: str,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    prepared: dict[str, np.ndarray] = {}
    shape: tuple[int, ...] | None = None
    for name, value in arrays.items():
        try:
            array = np.asarray(value, dtype=np.float64)
        except Exception as exc:
            raise DenoiseError(f"invalid {name} in {context}: {exc}") from exc
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2:
            raise DenoiseError(
                f"{name} must be a 2-D array in {context}, got shape {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise DenoiseError(f"non-finite values in {name} ({context})")
        if shape is None:
            shape = array.shape
        elif array.shape != shape:
            raise DenoiseError(
                f"{name} shape {array.shape} does not match {shape} ({context})"
            )
        prepared[name] = array
    assert shape is not None
    count, dim = shape
    basis = np.asarray(tangent_basis, dtype=np.float64)
    if basis.ndim == 2:
        if basis.shape[0] != dim:
            raise DenoiseError(
                f"tangent_basis shape {basis.shape} does not match ambient {dim} "
                f"({context})"
            )
    elif basis.ndim == 3:
        if basis.shape[:2] != (count, dim):
            raise DenoiseError(
                f"tangent_basis shape {basis.shape} does not match ({count}, {dim}) "
                f"({context})"
            )
    else:
        raise DenoiseError(
            f"tangent_basis must be 2-D or 3-D in {context}, got {basis.shape}"
        )
    if not np.all(np.isfinite(basis)):
        raise DenoiseError(f"non-finite tangent_basis ({context})")
    if reliable is None:
        mask = np.ones(count, dtype=bool)
    else:
        mask = np.asarray(reliable)
        if mask.shape != (count,):
            raise DenoiseError(
                f"reliable mask shape {mask.shape} does not match ({count},) "
                f"({context})"
            )
        mask = mask.astype(bool, copy=False)
    return prepared, basis, mask, np.asarray(mask, dtype=bool)


def _select_basis(basis: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if basis.ndim == 3:
        return basis[mask]
    return basis


def check_normal_update_tangent(
    y_before: Any,
    y_after: Any,
    tangent_basis: Any,
    reliable: Any | None = None,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    context: str = "normal update tangent check",
) -> dict[str, Any]:
    """Verify the update delta has zero tangent component on reliable samples."""
    prepared, basis, mask, _ = _check_prepare(
        {"y_before": y_before, "y_after": y_after},
        tangent_basis,
        reliable,
        context,
    )
    total = len(mask)
    checked = int(np.sum(mask))
    skipped = int(total - checked)
    if checked == 0:
        return {
            "ok": True,
            "checked_count": 0,
            "skipped_count": skipped,
            "max_tangent_component": 0.0,
            "max_delta_norm": 0.0,
            "tolerance": float(atol),
            "atol": float(atol),
            "rtol": float(rtol),
            "worst_index": None,
            "finite": True,
        }
    delta = prepared["y_after"][mask] - prepared["y_before"][mask]
    selected_basis = _select_basis(basis, mask)
    tangent_component = np.asarray(
        tangent_project(delta, selected_basis), dtype=np.float64
    )
    tangent_norms = np.linalg.norm(tangent_component, axis=1)
    delta_norms = np.linalg.norm(delta, axis=1)
    tolerances = float(atol) + float(rtol) * delta_norms
    ok = bool(
        np.all(np.isfinite(tangent_norms)) and np.all(tangent_norms <= tolerances)
    )
    worst_local = int(np.argmax(tangent_norms - tolerances))
    original_indices = np.flatnonzero(mask)
    return {
        "ok": ok,
        "checked_count": checked,
        "skipped_count": skipped,
        "max_tangent_component": float(np.max(tangent_norms)),
        "max_delta_norm": float(np.max(delta_norms)),
        "tolerance": float(np.max(tolerances)),
        "atol": float(atol),
        "rtol": float(rtol),
        "worst_index": int(original_indices[worst_local]),
        "finite": bool(np.all(np.isfinite(tangent_norms))),
    }


def check_f_vs_c_normal_projection(
    y_raw: Any,
    y_c: Any,
    y_f: Any,
    tangent_basis: Any,
    reliable: Any | None = None,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    context: str = "F vs C normal projection check",
) -> dict[str, Any]:
    """Verify ``y_C - y_F`` equals the tangent component of the C update.

    On reliable samples, ``y_C = y + sigma^2 g`` and
    ``y_F = y + sigma^2 P_N g``; therefore ``y_C - y_F`` must equal
    ``U U^T (y_C - y_raw)`` within numerical tolerance.
    """
    prepared, basis, mask, _ = _check_prepare(
        {"y_raw": y_raw, "y_c": y_c, "y_f": y_f},
        tangent_basis,
        reliable,
        context,
    )
    total = len(mask)
    checked = int(np.sum(mask))
    skipped = int(total - checked)
    if checked == 0:
        return {
            "ok": True,
            "checked_count": 0,
            "skipped_count": skipped,
            "max_error_norm": 0.0,
            "max_abs_error": 0.0,
            "max_diff_norm": 0.0,
            "max_tangent_update_norm": 0.0,
            "tolerance": float(atol),
            "atol": float(atol),
            "rtol": float(rtol),
            "worst_index": None,
            "finite": True,
        }
    selected_basis = _select_basis(basis, mask)
    delta_c = prepared["y_c"][mask] - prepared["y_raw"][mask]
    diff = prepared["y_c"][mask] - prepared["y_f"][mask]
    expected_tangent = np.asarray(
        tangent_project(delta_c, selected_basis), dtype=np.float64
    )
    error = diff - expected_tangent
    error_norms = np.linalg.norm(error, axis=1)
    delta_norms = np.linalg.norm(delta_c, axis=1)
    diff_norms = np.linalg.norm(diff, axis=1)
    tangent_update_norms = np.linalg.norm(expected_tangent, axis=1)
    tolerances = float(atol) + float(rtol) * delta_norms
    ok = bool(np.all(np.isfinite(error_norms)) and np.all(error_norms <= tolerances))
    worst_local = int(np.argmax(error_norms - tolerances))
    original_indices = np.flatnonzero(mask)
    return {
        "ok": ok,
        "checked_count": checked,
        "skipped_count": skipped,
        "max_error_norm": float(np.max(error_norms)),
        "max_abs_error": float(np.max(np.abs(error))),
        "max_diff_norm": float(np.max(diff_norms)),
        "max_tangent_update_norm": float(np.max(tangent_update_norms)),
        "tolerance": float(np.max(tolerances)),
        "atol": float(atol),
        "rtol": float(rtol),
        "worst_index": int(original_indices[worst_local]),
        "finite": bool(np.all(np.isfinite(error_norms))),
    }


__all__ = [
    "RELIABILITY_KEYS",
    "DenoiseError",
    "DenoiseResult",
    "GenerationGeometryResult",
    "GeometryReference",
    "check_f_vs_c_normal_projection",
    "check_normal_update_tangent",
    "estimate_generation_geometry",
    "load_geometry_reference",
    "local_pca_projection_denoise",
    "make_neighborhood_id",
    "normal_score_denoise",
    "summarize_reasons",
]
