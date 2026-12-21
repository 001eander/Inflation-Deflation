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

import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .codec import CodecError, LoadedCodec, NormalizationStats
from .common import atomic_save_npy, format_float
from .flows import CodecArtifacts, FlowError, LoadedFlow
from .realnvp import RealNVP


@dataclass
class SamplingResult:
    """Arrays and timings produced by one sampling pass."""

    epsilon: np.ndarray | None
    raw_y: np.ndarray
    y: np.ndarray
    restored_latents: np.ndarray
    images: np.ndarray
    timings: dict[str, float]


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


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) < 1:
        raise FlowError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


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
    n = _positive_int(n_samples, "n_samples")
    dimension = _positive_int(dim, "dim")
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
    batch_size = _positive_int(batch_size, "batch_size")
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
        count = min(_positive_int(n_samples, "n_samples"), len(raw))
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
    max_images = _positive_int(max_images, "max_images")
    pixel_scale = _positive_int(pixel_scale, "pixel_scale")
    if isinstance(gap, bool) or int(gap) < 0:
        raise FlowError(f"gap must be a non-negative integer, got {gap!r}")
    gap = int(gap)
    n_show = min(max_images, int(array.shape[0]))
    if columns is None:
        column_count = min(8, n_show)
    else:
        column_count = min(_positive_int(columns, "columns"), n_show)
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


__all__ = [
    "SamplingResult",
    "decode_normalized_latents",
    "generate_base_epsilon",
    "image_batch_statistics",
    "inverse_to_raw_y",
    "load_base_batch",
    "load_latent_batch",
    "make_base_batch_id",
    "make_sample_artifact_id",
    "make_y_batch_id",
    "reconstruct_real_samples",
    "sample_images",
    "save_base_batch",
    "save_image_grid",
    "save_latent_batch",
]
