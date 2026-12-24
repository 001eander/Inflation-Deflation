"""Deterministic base sampling, flow inversion, decoding and sample images.

Group A (plain latent flow) starts from a seeded standard-Gaussian base batch
``epsilon``, maps it through ``flow.inverse`` to raw ``y``, restores the codec
train-only latent scale ``mu + s * y`` and decodes with the frozen codec.

The helpers are also the extension seam for later groups B-F:

* ``generate_base_epsilon`` / ``save_base_batch`` / ``load_base_batch`` create
  and reuse one shared base batch across groups.
* ``inverse_to_raw_y`` caches the raw flow inverse result.
* ``sample_images(..., raw_y=..., transform_y=...)`` reuses a cached ``raw_y``
  and accepts a latent-space update hook without changing the decode path.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .codec import CodecError, LoadedCodec, NormalizationStats
from .common import (
    atomic_save_npy,
    atomic_write_json,
    format_float,
    positive_int,
    sha256_bytes,
    sha256_file,
)
from .denoise import (
    DenoiseError,
    GenerationGeometryResult,
    local_pca_projection_denoise,
    normal_score_denoise,
)
from .flows import CodecArtifacts, FlowError, LoadedFlow, flow_score
from .realnvp import RealNVP
from .updates import tweedie_update


@dataclass
class SamplingResult:
    """Arrays and timings produced by one sampling pass."""

    epsilon: np.ndarray | None
    raw_y: np.ndarray
    y: np.ndarray
    restored_latents: np.ndarray
    images: np.ndarray
    timings: dict[str, float]
    score: np.ndarray | None = None
    denoise: Any = None
    geometry: Any = None
    alpha: float | None = None


@dataclass
class TweedieStepResult:
    """One Tweedie denoising step on normalized latents."""

    raw_y: np.ndarray
    score: np.ndarray
    y: np.ndarray
    timings: dict[str, float]


SHARED_Y_ARRAY_FILENAME = "raw_y.npy"
SHARED_Y_META_FILENAME = "y_batch.json"


# ---------------------------------------------------------------------------
# Shared identifiers
# ---------------------------------------------------------------------------


def make_base_batch_id(dim: int, n_samples: int, sample_seed: int) -> str:
    return f"base_D{int(dim)}_seed{int(sample_seed)}_n{int(n_samples)}"


def make_y_batch_id(flow_id: str, base_batch_id: str) -> str:
    return f"y_{flow_id}_{base_batch_id}"


def make_sample_artifact_id(
    group: str, split: str, *, alpha: float | None = None
) -> str:
    token = f"group_{group}_split_{split}"
    if alpha is not None:
        token += f"_alpha_{format_float(alpha)}"
    return token


def make_sample_run_id(
    group: str,
    dataset: str,
    latent_dim: int,
    seed: int,
    sample_seed: int,
    n_samples: int,
    split: str,
    *,
    alpha: float | None = None,
) -> str:
    token = (
        f"sample_{group}_{dataset}_D{int(latent_dim)}_seed{int(seed)}_"
        f"sample_seed{int(sample_seed)}_n{int(n_samples)}_{split}"
    )
    if alpha is not None:
        token += f"_alpha_{format_float(float(alpha))}"
    return token


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _as_numpy_finite(data: Any, *, name: str, context: str) -> np.ndarray:
    if isinstance(data, torch.Tensor):
        array = data.detach().to("cpu").numpy()
    else:
        array = np.asarray(data)
    if not np.all(np.isfinite(array)):
        raise FlowError(f"non-finite values in {name} ({context})")
    return array


def _resolve_flow_model(flow: RealNVP | LoadedFlow) -> RealNVP:
    if isinstance(flow, LoadedFlow):
        return flow.model
    if isinstance(flow, RealNVP):
        return flow
    raise FlowError(
        f"expected a RealNVP model or LoadedFlow, got {type(flow).__name__}"
    )


def _resolve_codec(codec: LoadedCodec | CodecArtifacts) -> LoadedCodec:
    if isinstance(codec, CodecArtifacts):
        return codec.codec
    if isinstance(codec, LoadedCodec):
        return codec
    raise FlowError(
        f"expected a LoadedCodec or CodecArtifacts, got {type(codec).__name__}"
    )


def _validate_batch(
    data: Any,
    dim: int,
    *,
    role: str,
    context: str,
) -> np.ndarray:
    array = _as_numpy_finite(data, name=role, context=context)
    if array.ndim != 2:
        raise FlowError(
            f"expected 2-D {role} with shape (N, {dim}) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if array.shape[0] == 0:
        raise FlowError(f"empty {role} in {context}")
    if array.shape[1] != int(dim):
        raise FlowError(
            f"latent dimension mismatch in {context}: expected D={dim}, "
            f"got {role} shape {tuple(array.shape)}"
        )
    return array


# ---------------------------------------------------------------------------
# Base batch and flow inversion
# ---------------------------------------------------------------------------


def generate_base_epsilon(
    n_samples: int,
    dim: int,
    *,
    sample_seed: int = 0,
) -> np.ndarray:
    """Draw a deterministic standard-Gaussian base batch on CPU."""
    n = positive_int(n_samples, "n_samples", error_cls=FlowError)
    dimension = positive_int(dim, "dim", error_cls=FlowError)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(sample_seed) & ((1 << 63) - 1))
    samples = torch.randn(
        (n, dimension),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )
    return np.ascontiguousarray(samples.numpy())


def inverse_to_raw_y(
    flow: RealNVP | LoadedFlow,
    epsilon: Any,
    *,
    batch_size: int = 256,
    context: str = "flow inverse",
) -> np.ndarray:
    """Map standard-Gaussian base vectors through ``flow.inverse`` to ``y``."""
    model = _resolve_flow_model(flow)
    batch_size = positive_int(batch_size, "batch_size", error_cls=FlowError)
    array = _validate_batch(epsilon, model.dim, role="epsilon", context=context)
    parameter = next(model.parameters())
    chunks: list[np.ndarray] = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(array), batch_size):
                stop = min(start + batch_size, len(array))
                batch = torch.as_tensor(
                    np.ascontiguousarray(array[start:stop]),
                    dtype=parameter.dtype,
                    device=parameter.device,
                )
                if not bool(torch.isfinite(batch).all().item()):
                    raise FlowError(
                        f"non-finite epsilon after dtype cast in {context} "
                        f"(samples {start}:{stop})"
                    )
                raw, logdet = model.inverse(batch)
                if not bool(torch.isfinite(raw).all().item()) or not bool(
                    torch.isfinite(logdet).all().item()
                ):
                    raise FlowError(
                        f"non-finite flow inverse output in {context} "
                        f"(samples {start}:{stop})"
                    )
                chunks.append(raw.detach().to("cpu").numpy())
    finally:
        if was_training:
            model.train()
    return np.ascontiguousarray(np.concatenate(chunks, axis=0))


def decode_normalized_latents(
    codec: LoadedCodec | CodecArtifacts,
    normalization: NormalizationStats,
    y: Any,
    *,
    batch_size: int = 256,
    context: str = "decode normalized latents",
) -> np.ndarray:
    """Restore codec scale from normalized latents and decode to images."""
    resolved_codec = _resolve_codec(codec)
    if normalization.latent_dim != resolved_codec.config.latent_dim:
        raise FlowError(
            f"normalization latent_dim={normalization.latent_dim} does not match "
            f"codec latent_dim={resolved_codec.config.latent_dim} ({context})"
        )
    array = _validate_batch(
        y,
        resolved_codec.config.latent_dim,
        role="normalized latents",
        context=context,
    )
    try:
        restored = normalization.denormalize(array, context=f"{context} denormalize")
    except CodecError as exc:
        raise FlowError(str(exc)) from exc
    if not np.all(np.isfinite(restored)):
        raise FlowError(f"non-finite restored latents in {context}")
    try:
        images = resolved_codec.decode(
            restored,
            batch_size=batch_size,
            context=f"{context} decode",
        )
    except CodecError as exc:
        raise FlowError(str(exc)) from exc
    expected_shape = (len(array), *resolved_codec.config.input_shape)
    if images.shape != expected_shape:
        raise FlowError(
            f"decoded image shape mismatch in {context}: expected "
            f"{expected_shape}, got {tuple(images.shape)}"
        )
    if not np.all(np.isfinite(images)):
        raise FlowError(f"non-finite decoded images in {context}")
    return images


def sample_images(
    flow: RealNVP | LoadedFlow,
    codec: LoadedCodec | CodecArtifacts,
    normalization: NormalizationStats,
    epsilon: Any | None = None,
    *,
    raw_y: Any | None = None,
    transform_y: Callable[[np.ndarray], Any] | None = None,
    batch_size: int = 256,
    context: str = "sampling",
) -> SamplingResult:
    """Run base -> (inverse) -> optional update -> decode for one batch.

    ``raw_y`` can be supplied to reuse a cached inverse result.  ``transform_y``
    is the extension point for later latent updates (groups C/E/F); for group
    A it is omitted and ``y == raw_y``.
    """
    model = _resolve_flow_model(flow)
    resolved_codec = _resolve_codec(codec)
    if normalization.latent_dim != model.dim:
        raise FlowError(
            f"normalization latent_dim={normalization.latent_dim} does not match "
            f"flow dim={model.dim} ({context})"
        )
    if normalization.latent_dim != resolved_codec.config.latent_dim:
        raise FlowError(
            f"normalization latent_dim={normalization.latent_dim} does not match "
            f"codec latent_dim={resolved_codec.config.latent_dim} ({context})"
        )
    if epsilon is None and raw_y is None:
        raise FlowError(f"either epsilon or raw_y must be provided ({context})")
    timings: dict[str, float] = {}
    epsilon_out: np.ndarray | None = None
    if epsilon is not None:
        validated_epsilon = _validate_batch(
            epsilon, model.dim, role="epsilon", context=context
        )
        epsilon_out = validated_epsilon
    if raw_y is None:
        if epsilon_out is None:  # pragma: no cover - guarded above
            raise FlowError(f"epsilon is required for inverse ({context})")
        started = time.perf_counter()
        raw = inverse_to_raw_y(
            model,
            epsilon_out,
            batch_size=batch_size,
            context=f"{context} inverse",
        )
        timings["inverse_s"] = float(time.perf_counter() - started)
    else:
        raw = _validate_batch(raw_y, model.dim, role="raw_y", context=context)
        if epsilon_out is not None and len(epsilon_out) != len(raw):
            raise FlowError(
                f"epsilon and raw_y batch sizes differ in {context}: "
                f"{len(epsilon_out)} vs {len(raw)}"
            )
        timings["inverse_s"] = 0.0
    if transform_y is None:
        y = np.array(raw, copy=True)
        timings["update_s"] = 0.0
    else:
        started = time.perf_counter()
        try:
            transformed = transform_y(np.array(raw, copy=True))
        except FlowError:
            raise
        except Exception as exc:
            raise FlowError(
                f"transform_y failed in {context}: {type(exc).__name__}: {exc}"
            ) from exc
        y = _validate_batch(
            transformed, model.dim, role="transform_y output", context=context
        )
        if y.shape != raw.shape:
            raise FlowError(
                f"transform_y output shape {tuple(y.shape)} does not match "
                f"raw_y shape {tuple(raw.shape)} ({context})"
            )
        timings["update_s"] = float(time.perf_counter() - started)

    started = time.perf_counter()
    try:
        restored = normalization.denormalize(y, context=f"{context} denormalize")
    except CodecError as exc:
        raise FlowError(str(exc)) from exc
    if not np.all(np.isfinite(restored)):
        raise FlowError(f"non-finite restored latents in {context}")
    timings["denormalize_s"] = float(time.perf_counter() - started)

    started = time.perf_counter()
    try:
        images = resolved_codec.decode(
            restored, batch_size=batch_size, context=f"{context} decode"
        )
    except CodecError as exc:
        raise FlowError(str(exc)) from exc
    timings["decode_s"] = float(time.perf_counter() - started)
    expected_shape = (len(y), *resolved_codec.config.input_shape)
    if images.shape != expected_shape:
        raise FlowError(
            f"decoded image shape mismatch in {context}: expected "
            f"{expected_shape}, got {tuple(images.shape)}"
        )
    if not np.all(np.isfinite(images)):
        raise FlowError(f"non-finite decoded images in {context}")
    return SamplingResult(
        epsilon=epsilon_out,
        raw_y=np.ascontiguousarray(raw),
        y=np.ascontiguousarray(y),
        restored_latents=np.ascontiguousarray(restored),
        images=np.ascontiguousarray(images),
        timings=timings,
    )


# ---------------------------------------------------------------------------
# Shared y batches and Tweedie one-step denoising
# ---------------------------------------------------------------------------


def _validate_any_latent_batch(data: Any, *, role: str, context: str) -> np.ndarray:
    array = _as_numpy_finite(data, name=role, context=context)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise FlowError(
            f"expected non-empty 2-D {role} with shape (N, D) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    values = np.ascontiguousarray(array, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise FlowError(f"non-finite values in {role} after float32 cast ({context})")
    return values


def latent_batch_sha256(
    batch: Any, *, role: str = "latents", context: str = "latent batch"
) -> str:
    """Stable sha256 of the canonical ``float32`` latent batch bytes."""
    values = _validate_any_latent_batch(batch, role=role, context=context)
    return sha256_bytes(values.tobytes())


def save_shared_y_batch(
    directory: Path | str,
    raw_y: Any,
    *,
    metadata: dict[str, Any] | None = None,
    context: str = "shared y batch",
) -> dict[str, Any]:
    """Persist a flow-independent ``raw_y`` batch and traceable metadata."""
    if metadata is not None and not isinstance(metadata, dict):
        raise FlowError(f"metadata must be a dict in {context}")
    values = _validate_any_latent_batch(raw_y, role="raw_y", context=context)
    target_dir = Path(directory)
    if target_dir.exists() and not target_dir.is_dir():
        raise FlowError(f"shared y batch path is not a directory: {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    raw_path = target_dir / SHARED_Y_ARRAY_FILENAME
    atomic_save_npy(raw_path, values)
    payload = dict(metadata or {})
    payload.update(
        {
            "format_version": 1,
            "raw_y_file": SHARED_Y_ARRAY_FILENAME,
            "raw_y_sha256": sha256_bytes(values.tobytes()),
            "raw_y_file_sha256": sha256_file(raw_path),
            "n_samples": int(values.shape[0]),
            "dim": int(values.shape[1]),
            "dtype": "float32",
            "finite": True,
        }
    )
    atomic_write_json(target_dir / SHARED_Y_META_FILENAME, payload)
    return payload


def load_shared_y_batch(
    directory: Path | str,
    *,
    expected_y_batch_id: str | None = None,
    expected_flow_id: str | None = None,
    expected_flow_weights_hash: str | None = None,
    expected_base_batch_id: str | None = None,
    expected_base_batch_sha256: str | None = None,
    expected_dim: int | None = None,
    expected_n_samples: int | None = None,
    context: str = "shared y batch",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load and validate a shared ``raw_y`` batch written by group B."""
    source = Path(directory)
    meta_path = source / SHARED_Y_META_FILENAME
    raw_path = source / SHARED_Y_ARRAY_FILENAME
    if not meta_path.is_file():
        raise FlowError(f"missing shared y batch metadata: {meta_path} ({context})")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FlowError(
            f"failed to read shared y batch metadata {meta_path}: {exc} ({context})"
        ) from exc
    if not isinstance(meta, dict):
        raise FlowError(f"invalid shared y batch metadata in {meta_path} ({context})")
    if not raw_path.is_file():
        raise FlowError(f"missing shared y batch array: {raw_path} ({context})")
    expected_sha = meta.get("raw_y_sha256")
    if not expected_sha:
        raise FlowError(
            f"shared y batch metadata missing raw_y_sha256 in {meta_path} ({context})"
        )
    expected_file_sha = meta.get("raw_y_file_sha256")
    actual_file_sha = sha256_file(raw_path)
    if expected_file_sha is not None and str(expected_file_sha) != actual_file_sha:
        raise FlowError(
            f"shared y sha256 mismatch in {raw_path}: expected "
            f"{expected_file_sha}, got {actual_file_sha} ({context})"
        )
    try:
        loaded = np.load(raw_path, allow_pickle=False)
    except Exception as exc:
        raise FlowError(
            f"failed to load shared y array {raw_path}: {exc} ({context})"
        ) from exc
    array = _as_numpy_finite(loaded, name=f"shared y ({raw_path})", context=context)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise FlowError(
            f"expected non-empty 2-D shared y array in {raw_path}, "
            f"got shape {tuple(array.shape)} ({context})"
        )
    values = np.ascontiguousarray(array, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise FlowError(f"non-finite shared y values in {raw_path} ({context})")
    actual_sha = sha256_bytes(values.tobytes())
    if str(expected_sha) != actual_sha:
        raise FlowError(
            f"shared y sha256 mismatch in {raw_path}: expected {expected_sha}, "
            f"got {actual_sha} ({context})"
        )

    def _check_text(label: str, key: str, expected: str | None) -> None:
        if expected is None:
            return
        recorded = meta.get(key)
        if recorded is None:
            raise FlowError(
                f"shared y batch metadata missing {label} in {meta_path} ({context})"
            )
        if str(recorded) != str(expected):
            raise FlowError(
                f"shared y {label} mismatch in {meta_path}: expected "
                f"{expected!r}, got {recorded!r} ({context})"
            )

    _check_text("y_batch_id", "y_batch_id", expected_y_batch_id)
    _check_text("flow_id", "flow_id", expected_flow_id)
    _check_text("flow_weights_hash", "flow_weights_hash", expected_flow_weights_hash)
    _check_text("base_batch_id", "base_batch_id", expected_base_batch_id)
    _check_text("base_batch_sha256", "base_batch_sha256", expected_base_batch_sha256)
    if meta.get("dim") is not None and int(meta["dim"]) != values.shape[1]:
        raise FlowError(
            f"shared y dim mismatch in {raw_path}: metadata={meta['dim']}, "
            f"array={values.shape[1]} ({context})"
        )
    if meta.get("n_samples") is not None and int(meta["n_samples"]) != values.shape[0]:
        raise FlowError(
            f"shared y n_samples mismatch in {raw_path}: "
            f"metadata={meta['n_samples']}, array={values.shape[0]} ({context})"
        )
    if expected_dim is not None:
        recorded_dim = meta.get("dim")
        if recorded_dim is None or int(recorded_dim) != int(expected_dim):
            raise FlowError(
                f"shared y dim mismatch in {meta_path}: expected {int(expected_dim)}, "
                f"got {recorded_dim!r} ({context})"
            )
    if expected_n_samples is not None:
        recorded_count = meta.get("n_samples")
        if recorded_count is None or int(recorded_count) != int(expected_n_samples):
            raise FlowError(
                f"shared y n_samples mismatch in {meta_path}: expected "
                f"{int(expected_n_samples)}, got {recorded_count!r} ({context})"
            )
    return values, meta


def tweedie_step(
    flow: RealNVP | LoadedFlow,
    raw_y: Any,
    sigma2: float,
    *,
    batch_size: int = 256,
    context: str = "tweedie step",
) -> TweedieStepResult:
    """One Tweedie update ``y = raw_y + sigma^2 * grad_y log q_theta(raw_y)``.

    The score is the full log-density input gradient including the RealNVP
    log-determinant term.  Non-finite scores or updates raise :class:`FlowError`.
    """
    model = _resolve_flow_model(flow)
    batch_size = positive_int(batch_size, "batch_size", error_cls=FlowError)
    if isinstance(sigma2, bool):
        raise FlowError(f"sigma2 must be finite and non-negative ({context})")
    sigma_value = float(sigma2)
    if not np.isfinite(sigma_value) or sigma_value < 0.0:
        raise FlowError(
            f"sigma2 must be finite and non-negative, got {sigma2!r} ({context})"
        )
    array = _validate_batch(raw_y, model.dim, role="raw_y", context=context)
    raw = np.ascontiguousarray(array, dtype=np.float32)
    if not np.all(np.isfinite(raw)):
        raise FlowError(f"non-finite values in raw_y ({context})")
    score_started = time.perf_counter()
    score = flow_score(model, raw, batch_size=batch_size, context=f"{context} score")
    score_s = float(time.perf_counter() - score_started)
    score_array = np.asarray(score)
    if score_array.shape != raw.shape:
        raise FlowError(
            f"score shape mismatch in {context}: expected {tuple(raw.shape)}, "
            f"got {tuple(score_array.shape)}"
        )
    if not np.all(np.isfinite(score_array)):
        raise FlowError(f"non-finite score output in {context}")
    score_array = np.ascontiguousarray(score_array, dtype=np.float32)
    if not np.all(np.isfinite(score_array)):
        raise FlowError(f"non-finite score output after float32 cast in {context}")
    update_started = time.perf_counter()
    updated = np.asarray(tweedie_update(raw.copy(), score_array, sigma_value))
    update_s = float(time.perf_counter() - update_started)
    if updated.shape != raw.shape:
        raise FlowError(
            f"Tweedie update shape mismatch in {context}: expected "
            f"{tuple(raw.shape)}, got {tuple(updated.shape)}"
        )
    if not np.all(np.isfinite(updated)):
        raise FlowError(f"non-finite Tweedie update in {context}")
    updated_array = np.ascontiguousarray(updated, dtype=np.float32)
    if not np.all(np.isfinite(updated_array)):
        raise FlowError(f"non-finite Tweedie update after float32 cast in {context}")
    return TweedieStepResult(
        raw_y=np.array(raw, copy=True),
        score=score_array,
        y=updated_array,
        timings={"score_s": score_s, "update_s": update_s},
    )


def sample_tweedie(
    flow: RealNVP | LoadedFlow,
    codec: LoadedCodec | CodecArtifacts,
    normalization: NormalizationStats,
    raw_y: Any,
    sigma2: float,
    *,
    batch_size: int = 256,
    context: str = "sample tweedie",
) -> SamplingResult:
    """Apply one Tweedie step to cached ``raw_y`` then restore scale and decode."""
    step = tweedie_step(
        flow,
        raw_y,
        sigma2,
        batch_size=batch_size,
        context=f"{context} tweedie",
    )
    result = sample_images(
        flow,
        codec,
        normalization,
        raw_y=step.raw_y,
        transform_y=lambda raw: step.y,
        batch_size=batch_size,
        context=context,
    )
    timings = dict(result.timings)
    timings["score_s"] = float(step.timings["score_s"])
    timings["gradient_s"] = float(step.timings["score_s"])
    timings["update_s"] = float(step.timings["update_s"])
    return SamplingResult(
        epsilon=result.epsilon,
        raw_y=result.raw_y,
        y=result.y,
        restored_latents=result.restored_latents,
        images=result.images,
        timings=timings,
        score=step.score,
    )


# ---------------------------------------------------------------------------
# Geometric denoising steps (groups E/F and local PCA projection baselines)
# ---------------------------------------------------------------------------


@dataclass
class NormalScoreStepResult:
    """One normal-score denoising step on normalized latents."""

    raw_y: np.ndarray
    score: np.ndarray
    y: np.ndarray
    projected_score: np.ndarray
    denoise: Any
    timings: dict[str, float]


@dataclass
class PcaProjectionStepResult:
    """One local PCA affine-projection step on normalized latents."""

    raw_y: np.ndarray
    y: np.ndarray
    denoise: Any
    timings: dict[str, float]


def _validate_geometry_dim(
    geometry: GenerationGeometryResult, dim: int, *, context: str
) -> None:
    if not isinstance(geometry, GenerationGeometryResult):
        raise FlowError(
            f"expected a GenerationGeometryResult in {context}, got "
            f"{type(geometry).__name__}"
        )
    if int(geometry.ambient_dim) != int(dim):
        raise FlowError(
            f"geometry ambient dimension {geometry.ambient_dim} does not match "
            f"flow dimension {dim} ({context})"
        )


def _geometry_timings(geometry: GenerationGeometryResult) -> dict[str, float]:
    result: dict[str, float] = {}
    for key in (
        "retrieval_s",
        "local_pca_s",
        "geometry_s",
        "retrieval_ms_per_query",
        "local_pca_ms_per_query",
    ):
        value = geometry.timings.get(key)
        if value is not None:
            result[key] = float(value)
    return result


def normal_score_step(
    flow: RealNVP | LoadedFlow,
    raw_y: Any,
    geometry: GenerationGeometryResult,
    sigma2_dir: float,
    *,
    alpha: float = 1.0,
    score: Any | None = None,
    batch_size: int = 256,
    context: str = "normal score step",
) -> NormalScoreStepResult:
    """One normal-score update ``y + alpha * sigma2_dir * P_N(y) g(raw_y)``.

    ``score`` is the full flow log-density input gradient including logdet; it
    can be supplied to reuse a cached gradient across alpha values.
    """
    model = _resolve_flow_model(flow)
    _validate_geometry_dim(geometry, model.dim, context=context)
    batch_size = positive_int(batch_size, "batch_size", error_cls=FlowError)
    if isinstance(sigma2_dir, bool):
        raise FlowError(f"sigma2_dir must be finite and non-negative ({context})")
    sigma2_value = float(sigma2_dir)
    if not np.isfinite(sigma2_value) or sigma2_value < 0.0:
        raise FlowError(
            f"sigma2_dir must be finite and non-negative, got {sigma2_dir!r} "
            f"({context})"
        )
    raw_array = _validate_batch(raw_y, model.dim, role="raw_y", context=context)
    raw = np.ascontiguousarray(raw_array, dtype=np.float32)
    if not np.all(np.isfinite(raw)):
        raise FlowError(f"non-finite values in raw_y ({context})")
    score_s = 0.0
    if score is None:
        score_started = time.perf_counter()
        score_array = flow_score(
            model, raw, batch_size=batch_size, context=f"{context} score"
        )
        score_s = float(time.perf_counter() - score_started)
    else:
        loaded_score = _as_numpy_finite(score, name="score", context=context)
        if loaded_score.ndim != 2 or loaded_score.shape[1] != model.dim:
            raise FlowError(
                f"score shape mismatch in {context}: expected "
                f"(N, {model.dim}), got {tuple(loaded_score.shape)}"
            )
        score_array = loaded_score
    score_values = np.ascontiguousarray(score_array, dtype=np.float32)
    if score_values.shape != raw.shape:
        raise FlowError(
            f"score shape mismatch in {context}: expected {tuple(raw.shape)}, "
            f"got {tuple(score_values.shape)}"
        )
    if not np.all(np.isfinite(score_values)):
        raise FlowError(f"non-finite score output in {context}")
    try:
        denoised = normal_score_denoise(
            raw,
            score_values,
            geometry,
            sigma2_dir=sigma2_value,
            alpha=alpha,
            context=context,
        )
    except DenoiseError as exc:
        raise FlowError(f"{context}: {exc}") from exc
    if denoised.y.shape != raw.shape:
        raise FlowError(
            f"normal-score update shape mismatch in {context}: expected "
            f"{tuple(raw.shape)}, got {tuple(denoised.y.shape)}"
        )
    if not np.all(np.isfinite(denoised.y)):
        raise FlowError(f"non-finite normal-score update in {context}")
    timings = {
        "score_s": float(score_s),
        "gradient_s": float(score_s),
        "update_s": float(denoised.timings.get("update_s", 0.0)),
        **_geometry_timings(geometry),
    }
    return NormalScoreStepResult(
        raw_y=np.array(raw, copy=True),
        score=np.ascontiguousarray(score_values),
        y=np.ascontiguousarray(denoised.y, dtype=np.float32),
        projected_score=np.ascontiguousarray(denoised.projected_score),
        denoise=denoised,
        timings=timings,
    )


def sample_normal_score(
    flow: RealNVP | LoadedFlow,
    codec: LoadedCodec | CodecArtifacts,
    normalization: NormalizationStats,
    raw_y: Any,
    geometry: GenerationGeometryResult,
    sigma2_dir: float,
    *,
    alpha: float = 1.0,
    score: Any | None = None,
    batch_size: int = 256,
    context: str = "sample normal score",
) -> SamplingResult:
    """Apply one normal-score update to cached ``raw_y`` then decode."""
    step = normal_score_step(
        flow,
        raw_y,
        geometry,
        sigma2_dir,
        alpha=alpha,
        score=score,
        batch_size=batch_size,
        context=f"{context} step",
    )
    result = sample_images(
        flow,
        codec,
        normalization,
        raw_y=step.raw_y,
        transform_y=lambda _raw: step.y,
        batch_size=batch_size,
        context=context,
    )
    timings = dict(result.timings)
    timings.update(step.timings)
    return SamplingResult(
        epsilon=result.epsilon,
        raw_y=result.raw_y,
        y=result.y,
        restored_latents=result.restored_latents,
        images=result.images,
        timings=timings,
        score=step.score,
        denoise=step.denoise,
        geometry=geometry,
        alpha=float(step.denoise.alpha),
    )


def pca_projection_step(
    raw_y: Any,
    geometry: GenerationGeometryResult,
    *,
    context: str = "local PCA projection step",
) -> PcaProjectionStepResult:
    """One local PCA affine-projection step ``m + U U^T (y - m)``."""
    if not isinstance(geometry, GenerationGeometryResult):
        raise FlowError(
            f"expected a GenerationGeometryResult in {context}, got "
            f"{type(geometry).__name__}"
        )
    raw_array = _validate_batch(
        raw_y,
        int(geometry.ambient_dim),
        role="raw_y",
        context=context,
    )
    raw = np.ascontiguousarray(raw_array, dtype=np.float32)
    if not np.all(np.isfinite(raw)):
        raise FlowError(f"non-finite values in raw_y ({context})")
    try:
        projected = local_pca_projection_denoise(raw, geometry, context=context)
    except DenoiseError as exc:
        raise FlowError(f"{context}: {exc}") from exc
    if projected.y.shape != raw.shape:
        raise FlowError(
            f"local PCA projection shape mismatch in {context}: expected "
            f"{tuple(raw.shape)}, got {tuple(projected.y.shape)}"
        )
    if not np.all(np.isfinite(projected.y)):
        raise FlowError(f"non-finite local PCA projection output in {context}")
    timings = {
        "score_s": 0.0,
        "gradient_s": 0.0,
        "update_s": float(projected.timings.get("update_s", 0.0)),
        **_geometry_timings(geometry),
    }
    return PcaProjectionStepResult(
        raw_y=np.array(raw, copy=True),
        y=np.ascontiguousarray(projected.y, dtype=np.float32),
        denoise=projected,
        timings=timings,
    )


def sample_pca_projection(
    flow: RealNVP | LoadedFlow,
    codec: LoadedCodec | CodecArtifacts,
    normalization: NormalizationStats,
    raw_y: Any,
    geometry: GenerationGeometryResult,
    *,
    batch_size: int = 256,
    context: str = "sample local PCA projection",
) -> SamplingResult:
    """Apply the local PCA affine projection to cached ``raw_y`` then decode."""
    model = _resolve_flow_model(flow)
    _validate_geometry_dim(geometry, model.dim, context=context)
    step = pca_projection_step(raw_y, geometry, context=f"{context} step")
    result = sample_images(
        flow,
        codec,
        normalization,
        raw_y=step.raw_y,
        transform_y=lambda _raw: step.y,
        batch_size=batch_size,
        context=context,
    )
    timings = dict(result.timings)
    timings.update(step.timings)
    return SamplingResult(
        epsilon=result.epsilon,
        raw_y=result.raw_y,
        y=result.y,
        restored_latents=result.restored_latents,
        images=result.images,
        timings=timings,
        score=None,
        denoise=step.denoise,
        geometry=geometry,
        alpha=1.0,
    )


# ---------------------------------------------------------------------------
# Array and image artifact helpers
# ---------------------------------------------------------------------------


def save_latent_batch(
    path: Path | str,
    array: Any,
    *,
    role: str = "latents",
    context: str = "latent batch",
) -> Path:
    values = _as_numpy_finite(array, name=role, context=context)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise FlowError(
            f"expected non-empty 2-D {role} in {context}, "
            f"got shape {tuple(values.shape)}"
        )
    return atomic_save_npy(path, np.ascontiguousarray(values, dtype=np.float32))


def load_latent_batch(
    path: Path | str,
    *,
    role: str = "latents",
    expected_dim: int | None = None,
    expected_n_samples: int | None = None,
    context: str = "latent batch",
) -> np.ndarray:
    source = Path(path)
    if not source.is_file():
        raise FlowError(f"missing {role} file: {source}")
    try:
        values = np.load(source, allow_pickle=False)
    except Exception as exc:
        raise FlowError(f"failed to load {role} from {source}: {exc}") from exc
    values = _as_numpy_finite(values, name=f"{role} ({source})", context=context)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise FlowError(
            f"expected non-empty 2-D {role} in {source}, "
            f"got shape {tuple(values.shape)}"
        )
    if expected_dim is not None and values.shape[1] != int(expected_dim):
        raise FlowError(
            f"{role} dimension mismatch in {source}: expected {expected_dim}, "
            f"got {values.shape[1]}"
        )
    if expected_n_samples is not None and values.shape[0] != int(expected_n_samples):
        raise FlowError(
            f"{role} sample count mismatch in {source}: expected "
            f"{expected_n_samples}, got {values.shape[0]}"
        )
    return np.ascontiguousarray(values, dtype=np.float32)


def save_base_batch(path: Path | str, epsilon: Any) -> Path:
    return save_latent_batch(
        path, epsilon, role="base_epsilon", context="save base batch"
    )


def load_base_batch(
    path: Path | str,
    *,
    expected_dim: int | None = None,
    expected_n_samples: int | None = None,
) -> np.ndarray:
    return load_latent_batch(
        path,
        role="base_epsilon",
        expected_dim=expected_dim,
        expected_n_samples=expected_n_samples,
        context="load base batch",
    )


def image_batch_statistics(
    images: Any, *, context: str = "image batch"
) -> dict[str, Any]:
    array = _as_numpy_finite(images, name="images", context=context)
    if array.ndim != 4:
        raise FlowError(
            f"expected 4-D images (N, C, H, W) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise FlowError(f"empty image batch in {context}")
    if array.shape[2] < 1 or array.shape[3] < 1:
        raise FlowError(f"invalid image spatial shape in {context}")
    values = array.astype(np.float64)
    return {
        "n_samples": int(array.shape[0]),
        "shape": [int(dim) for dim in array.shape],
        "dtype": str(array.dtype),
        "finite": True,
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
    }


def reconstruct_real_samples(
    artifacts: CodecArtifacts,
    split: str,
    *,
    n_samples: int | None = None,
    batch_size: int = 256,
    context: str = "real reconstruction",
) -> tuple[np.ndarray, np.ndarray]:
    """Decode real split latents through the frozen codec and return IDs."""
    if not isinstance(artifacts, CodecArtifacts):
        raise FlowError(
            f"reconstruct_real_samples expects CodecArtifacts, got "
            f"{type(artifacts).__name__}"
        )
    if split not in artifacts.raw_latents:
        raise FlowError(
            f"unknown split {split!r} in {context}; available: "
            f"{sorted(artifacts.raw_latents)}"
        )
    raw = np.asarray(artifacts.raw_latents[split])
    sample_ids = np.asarray(artifacts.ids[split])
    if len(raw) == 0:
        raise FlowError(f"empty {split} split in {context}")
    if n_samples is None:
        count = len(raw)
    else:
        count = min(positive_int(n_samples, "n_samples", error_cls=FlowError), len(raw))
    try:
        images = artifacts.codec.decode(
            raw[:count],
            batch_size=batch_size,
            context=f"{context} split={split}",
        )
    except CodecError as exc:
        raise FlowError(str(exc)) from exc
    expected_shape = (count, *artifacts.input_shape)
    if images.shape != expected_shape:
        raise FlowError(
            f"reconstruction shape mismatch in {context}: expected "
            f"{expected_shape}, got {tuple(images.shape)}"
        )
    if not np.all(np.isfinite(images)):
        raise FlowError(f"non-finite reconstruction images in {context}")
    return images, sample_ids[:count].astype(np.int64).copy()


def save_image_grid(
    images: Any,
    path: Path | str,
    *,
    max_images: int = 16,
    columns: int | None = None,
    pixel_scale: int = 2,
    gap: int = 2,
    context: str = "image grid",
) -> Path:
    """Save a deterministic PNG grid of (N, C, H, W) images in ``[0, 1]``."""
    from PIL import Image

    array = _as_numpy_finite(images, name="images", context=context)
    if array.ndim != 4:
        raise FlowError(
            f"expected (N, C, H, W) images in {context}, got shape {tuple(array.shape)}"
        )
    if array.shape[0] == 0:
        raise FlowError(f"empty image batch in {context}")
    channels = int(array.shape[1])
    if channels not in (1, 3):
        raise FlowError(
            f"unsupported channel count {channels} in {context} (expected 1 or 3)"
        )
    if int(array.shape[2]) < 1 or int(array.shape[3]) < 1:
        raise FlowError(f"invalid spatial shape in {context}")
    max_images = positive_int(max_images, "max_images", error_cls=FlowError)
    pixel_scale = positive_int(pixel_scale, "pixel_scale", error_cls=FlowError)
    if isinstance(gap, bool) or int(gap) < 0:
        raise FlowError(f"gap must be a non-negative integer, got {gap!r}")
    gap = int(gap)
    n_show = min(max_images, int(array.shape[0]))
    if columns is None:
        column_count = min(8, n_show)
    else:
        column_count = min(
            positive_int(columns, "columns", error_cls=FlowError), n_show
        )
    row_count = math.ceil(n_show / column_count)
    height = int(array.shape[2]) * pixel_scale
    width = int(array.shape[3]) * pixel_scale
    canvas_height = row_count * height + (row_count - 1) * gap
    canvas_width = column_count * width + (column_count - 1) * gap
    if channels == 1:
        canvas = np.full((canvas_height, canvas_width), 255, dtype=np.uint8)
    else:
        canvas = np.full((canvas_height, canvas_width, 3), 255, dtype=np.uint8)
    values = np.clip(
        np.rint(array[:n_show].astype(np.float64) * 255.0), 0.0, 255.0
    ).astype(np.uint8)
    for index in range(n_show):
        row = index // column_count
        column = index % column_count
        top = row * (height + gap)
        left = column * (width + gap)
        if channels == 1:
            tile = values[index, 0]
        else:
            tile = values[index].transpose(1, 2, 0)
        scaled = np.repeat(np.repeat(tile, pixel_scale, axis=0), pixel_scale, axis=1)
        canvas[top : top + height, left : left + width] = scaled
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".png", dir=str(target.parent)
    )
    os.close(fd)
    try:
        Image.fromarray(canvas).save(tmp_name, format="PNG")
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return target


def save_paired_image_grid(
    images_by_group: Mapping[str, Any],
    path: Path | str,
    *,
    max_images: int = 16,
    pixel_scale: int = 2,
    gap: int = 2,
    context: str = "paired image grid",
) -> Path:
    """Save rows of aligned sample grids, one row per group (e.g. A/B/C)."""
    from PIL import Image

    if not isinstance(images_by_group, Mapping) or not images_by_group:
        raise FlowError(f"images_by_group must be a non-empty mapping in {context}")
    if isinstance(max_images, bool) or int(max_images) < 1:
        raise FlowError(f"max_images must be positive in {context}")
    if isinstance(pixel_scale, bool) or int(pixel_scale) < 1:
        raise FlowError(f"pixel_scale must be >= 1 in {context}")
    if isinstance(gap, bool) or int(gap) < 0:
        raise FlowError(f"gap must be a non-negative integer in {context}")
    max_images = int(max_images)
    pixel_scale = int(pixel_scale)
    gap = int(gap)
    groups = sorted(str(key) for key in images_by_group)
    if len(groups) != len(images_by_group):
        raise FlowError(f"group names must be unique strings in {context}")
    key_by_group = {str(key): key for key in images_by_group}
    arrays: dict[str, np.ndarray] = {}
    reference_shape: tuple[int, ...] | None = None
    for group in groups:
        array = _as_numpy_finite(
            images_by_group[key_by_group[group]],
            name=f"images[{group}]",
            context=context,
        )
        if array.ndim != 4:
            raise FlowError(
                f"expected (N, C, H, W) images for group {group!r} in {context}, "
                f"got shape {tuple(array.shape)}"
            )
        if array.shape[0] == 0:
            raise FlowError(f"empty images for group {group!r} in {context}")
        channels = int(array.shape[1])
        if channels not in (1, 3):
            raise FlowError(
                f"unsupported channel count {channels} for group {group!r} in "
                f"{context} (expected 1 or 3)"
            )
        if int(array.shape[2]) < 1 or int(array.shape[3]) < 1:
            raise FlowError(f"invalid spatial shape for group {group!r} in {context}")
        if reference_shape is None:
            reference_shape = tuple(int(dim) for dim in array.shape)
        elif tuple(int(dim) for dim in array.shape) != reference_shape:
            raise FlowError(
                f"paired image shape mismatch in {context}: group {group!r} has "
                f"{tuple(array.shape)}, expected {reference_shape}"
            )
        arrays[group] = array
    assert reference_shape is not None
    n_samples, channels, height, width = reference_shape
    n_show = min(max_images, n_samples)
    scaled_height = height * pixel_scale
    scaled_width = width * pixel_scale
    canvas_height = len(groups) * scaled_height + (len(groups) - 1) * gap
    canvas_width = n_show * scaled_width + (n_show - 1) * gap
    if channels == 1:
        canvas = np.full((canvas_height, canvas_width), 255, dtype=np.uint8)
    else:
        canvas = np.full((canvas_height, canvas_width, 3), 255, dtype=np.uint8)
    for row_index, group in enumerate(groups):
        values = np.clip(
            np.rint(arrays[group][:n_show].astype(np.float64) * 255.0),
            0.0,
            255.0,
        ).astype(np.uint8)
        top = row_index * (scaled_height + gap)
        for column_index in range(n_show):
            left = column_index * (scaled_width + gap)
            if channels == 1:
                tile = values[column_index, 0]
            else:
                tile = values[column_index].transpose(1, 2, 0)
            scaled = np.repeat(
                np.repeat(tile, pixel_scale, axis=0), pixel_scale, axis=1
            )
            canvas[
                top : top + scaled_height,
                left : left + scaled_width,
            ] = scaled
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".png", dir=str(target.parent)
    )
    os.close(fd)
    try:
        Image.fromarray(canvas).save(tmp_name, format="PNG")
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return target


__all__ = [
    "SHARED_Y_ARRAY_FILENAME",
    "SHARED_Y_META_FILENAME",
    "NormalScoreStepResult",
    "PcaProjectionStepResult",
    "SamplingResult",
    "TweedieStepResult",
    "decode_normalized_latents",
    "generate_base_epsilon",
    "image_batch_statistics",
    "inverse_to_raw_y",
    "latent_batch_sha256",
    "load_base_batch",
    "load_latent_batch",
    "load_shared_y_batch",
    "make_base_batch_id",
    "make_sample_artifact_id",
    "make_sample_run_id",
    "make_y_batch_id",
    "normal_score_step",
    "pca_projection_step",
    "reconstruct_real_samples",
    "sample_images",
    "sample_normal_score",
    "sample_pca_projection",
    "sample_tweedie",
    "save_base_batch",
    "save_image_grid",
    "save_latent_batch",
    "save_paired_image_grid",
    "save_shared_y_batch",
    "tweedie_step",
]
