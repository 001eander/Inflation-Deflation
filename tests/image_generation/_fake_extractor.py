"""Test-only fake RGB extractor for fast CLI smoke tests.

This module lives under ``tests/`` so production code never exposes or loads
the synthetic random-projection extractor.  Tests inject it in-process with
:func:`fake_extractor_dispatch`.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from image_generation.common import atomic_write_json, sha256_file
from image_generation.features import (
    CIFAR10_INPUT_SHAPE,
    EXTRACTOR_FORMAT_VERSION,
    EXTRACTOR_VERSION,
    ExtractorError,
    _convert_float_to_uint8,
    _validate_float_images_for_uint8,
    cifar10_preprocessing_metadata,
    cifar10_reference_set_metadata,
)

FAKE_RGB_EXTRACTOR_ID = "fake_rgb_v1"
FAKE_RGB_EXTRACTOR_FORMAT = "image_generation.fake_rgb_extractor"


@dataclass
class LoadedFakeRGBExtractor:
    """Deterministic random-projection RGB extractor for fast CLI smoke tests."""

    projection: np.ndarray
    metadata: dict[str, Any]
    weights_path: Path
    weights_sha256: str

    @property
    def extractor_id(self) -> str:
        return str(self.metadata.get("extractor_id", ""))

    @property
    def extractor_type(self) -> str:
        return str(self.metadata.get("extractor_type", "fake_rgb_v1"))

    @property
    def version(self) -> str:
        return str(self.metadata.get("version", ""))

    @property
    def dataset(self) -> str:
        return str(self.metadata.get("dataset", ""))

    @property
    def feature_dim(self) -> int:
        return int(self.metadata["feature_dim"])

    @property
    def preprocessing(self) -> dict[str, Any]:
        return dict(self.metadata.get("preprocessing", {}))

    @property
    def weights_hash(self) -> str:
        return str(self.metadata.get("weights_hash", self.weights_sha256))

    def extract(
        self,
        images: Any,
        *,
        batch_size: int = 256,
        context: str = "extract features",
    ) -> np.ndarray:
        if isinstance(batch_size, bool) or int(batch_size) < 1:
            raise ExtractorError(
                f"batch_size must be a positive integer, got {batch_size!r}"
            )
        input_shape = tuple(
            int(dim) for dim in self.metadata.get("input_shape", CIFAR10_INPUT_SHAPE)
        )
        full_context = f"{context} [{self.weights_path}]"
        array = _validate_float_images_for_uint8(
            images, input_shape=input_shape, context=full_context
        )
        output = np.empty((len(array), self.feature_dim), dtype=np.float32)
        for start in range(0, len(array), int(batch_size)):
            stop = min(start + int(batch_size), len(array))
            uint8_batch = _convert_float_to_uint8(array[start:stop])
            values = uint8_batch.astype(np.float32) / 255.0 - 0.5
            features = values.reshape(len(values), -1) @ self.projection.T
            if not np.all(np.isfinite(features)):
                raise ExtractorError(
                    f"non-finite features in {context} "
                    f"(samples {start}:{stop}) [{self.weights_path}]"
                )
            output[start:stop] = features.astype(np.float32, copy=False)
        return output


def save_fake_rgb_extractor(
    directory: Path | str,
    *,
    extractor_id: str = FAKE_RGB_EXTRACTOR_ID,
    dataset: str = "cifar10",
    feature_dim: int = 16,
    seed: int = 0,
    input_shape: tuple[int, int, int] = CIFAR10_INPUT_SHAPE,
) -> dict[str, Any]:
    """Write a lightweight deterministic RGB fake extractor for CLI tests only."""
    if isinstance(feature_dim, bool) or int(feature_dim) < 1:
        raise ExtractorError(
            f"feature_dim must be a positive integer, got {feature_dim!r}"
        )
    shape = tuple(int(dim) for dim in input_shape)
    if len(shape) != 3 or any(dim < 1 for dim in shape):
        raise ExtractorError(f"invalid fake RGB input_shape: {input_shape!r}")
    feature_dim = int(feature_dim)
    input_dim = int(shape[0] * shape[1] * shape[2])
    rng = np.random.default_rng(int(seed))
    projection = (
        rng.normal(size=(feature_dim, input_dim)) / np.sqrt(float(input_dim))
    ).astype(np.float32)
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    weights_path = target_dir / "weights.pt"
    payload = {
        "format": FAKE_RGB_EXTRACTOR_FORMAT,
        "version": 1,
        "projection": torch.from_numpy(projection),
        "input_shape": list(shape),
        "feature_dim": feature_dim,
        "seed": int(seed),
    }
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{weights_path.name}.", suffix=".pt", dir=str(target_dir)
    )
    os.close(fd)
    try:
        with Path(tmp_name).open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, weights_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    weights_sha256 = sha256_file(weights_path)
    metadata = {
        "format_version": EXTRACTOR_FORMAT_VERSION,
        "extractor_id": str(extractor_id),
        "extractor_type": "fake_rgb_v1",
        "version": EXTRACTOR_VERSION,
        "dataset": str(dataset),
        "feature_dim": feature_dim,
        "input_shape": list(shape),
        "preprocessing": cifar10_preprocessing_metadata(shape),
        "reference_set": cifar10_reference_set_metadata(),
        "weights_path": str(weights_path),
        "weights_sha256": weights_sha256,
        "weights_hash": weights_sha256,
        "weights_file": weights_path.name,
        "seed": int(seed),
        "frozen": True,
        "eval_mode": True,
        "note": (
            "Deterministic random-projection RGB extractor for fast CLI smoke "
            "tests; never used as a fallback for CIFAR-10 Inception evaluation."
        ),
    }
    atomic_write_json(target_dir / "meta.json", metadata)
    return metadata


def _load_fake_rgb_extractor(
    directory: Path,
    metadata: dict[str, Any],
    meta_path: Path,
) -> LoadedFakeRGBExtractor:
    weights_name = str(metadata.get("weights_file", "weights.pt"))
    weights_path = directory / weights_name
    if not weights_path.is_file():
        raise ExtractorError(f"missing fake RGB extractor weights: {weights_path}")
    expected_sha = metadata.get("weights_sha256")
    if not expected_sha:
        raise ExtractorError(
            f"extractor metadata missing weights_sha256 in {meta_path}"
        )
    actual_sha = sha256_file(weights_path)
    if str(expected_sha) != actual_sha:
        raise ExtractorError(
            f"weights sha256 mismatch in {weights_path}: expected {expected_sha}, "
            f"got {actual_sha}"
        )
    try:
        payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ExtractorError(
            f"failed to load fake RGB extractor weights from {weights_path}: {exc}"
        ) from exc
    if (
        not isinstance(payload, dict)
        or payload.get("format") != FAKE_RGB_EXTRACTOR_FORMAT
    ):
        raise ExtractorError(f"invalid fake RGB extractor payload in {weights_path}")
    projection_tensor = payload.get("projection")
    if (
        not isinstance(projection_tensor, torch.Tensor)
        or not torch.isfinite(projection_tensor).all().item()
    ):
        raise ExtractorError(f"invalid projection tensor in {weights_path}")
    feature_dim = int(metadata.get("feature_dim", 0))
    input_shape = tuple(
        int(dim) for dim in metadata.get("input_shape", CIFAR10_INPUT_SHAPE)
    )
    input_dim = int(input_shape[0] * input_shape[1] * input_shape[2])
    if tuple(projection_tensor.shape) != (feature_dim, input_dim):
        raise ExtractorError(
            f"projection shape mismatch in {weights_path}: expected "
            f"{(feature_dim, input_dim)}, got {tuple(projection_tensor.shape)}"
        )
    if int(payload.get("feature_dim", feature_dim)) != feature_dim:
        raise ExtractorError(f"feature_dim mismatch in {weights_path}")
    metadata = dict(metadata)
    metadata["weights_hash"] = actual_sha
    return LoadedFakeRGBExtractor(
        projection=projection_tensor.detach().to("cpu").numpy().astype(np.float32),
        metadata=metadata,
        weights_path=weights_path,
        weights_sha256=actual_sha,
    )


def load_fake_extractor(
    source: Path | str,
    *,
    device: str | torch.device = "cpu",
    expected_extractor_id: str | None = None,
    expected_dataset: str | None = None,
) -> LoadedFakeRGBExtractor:
    """Validate and load a fake RGB extractor directory (tests only)."""
    del device
    directory = Path(source)
    if not directory.is_dir():
        raise ExtractorError(f"missing extractor directory: {directory}")
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        raise ExtractorError(f"missing extractor metadata: {meta_path}")
    try:
        meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ExtractorError(
            f"failed to read extractor metadata {meta_path}: {exc}"
        ) from exc
    if not isinstance(meta_payload, dict):
        raise ExtractorError(f"invalid extractor metadata in {meta_path}")
    metadata = dict(meta_payload)
    extractor_id = metadata.get("extractor_id")
    if not extractor_id:
        raise ExtractorError(f"extractor metadata missing extractor_id in {meta_path}")
    if expected_extractor_id is not None and str(extractor_id) != str(
        expected_extractor_id
    ):
        raise ExtractorError(
            f"extractor_id mismatch in {meta_path}: expected "
            f"{expected_extractor_id!r}, got {extractor_id!r}"
        )
    dataset = metadata.get("dataset")
    if expected_dataset is not None and str(dataset) != str(expected_dataset):
        raise ExtractorError(
            f"extractor dataset mismatch in {meta_path}: expected "
            f"{expected_dataset!r}, got {dataset!r}"
        )
    extractor_type = metadata.get("extractor_type")
    if extractor_type != "fake_rgb_v1":
        raise ExtractorError(
            f"extractor_type mismatch in {meta_path}: expected 'fake_rgb_v1', "
            f"got {extractor_type!r}"
        )
    return _load_fake_rgb_extractor(directory, metadata, meta_path)


@contextmanager
def fake_extractor_dispatch():
    """Patch production ``load_extractor`` entries for fake extractor tests."""
    from unittest import mock

    import image_generation.features as features_module
    from image_generation.commands import evaluate as evaluate_cmd
    from image_generation.commands import extractor as extractor_cmd
    from image_generation.commands import paired_eval as paired_eval_cmd

    real_load = features_module.load_extractor

    def dispatch(
        source: Path | str,
        *,
        device: str | torch.device = "cpu",
        expected_extractor_id: str | None = None,
        expected_dataset: str | None = None,
    ):
        meta_path = Path(source) / "meta.json"
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - fall through to real validation errors
            payload = None
        if isinstance(payload, dict) and payload.get("extractor_type") == "fake_rgb_v1":
            return load_fake_extractor(
                source,
                device=device,
                expected_extractor_id=expected_extractor_id,
                expected_dataset=expected_dataset,
            )
        return real_load(
            source,
            device=device,
            expected_extractor_id=expected_extractor_id,
            expected_dataset=expected_dataset,
        )

    targets = (features_module, evaluate_cmd, paired_eval_cmd, extractor_cmd)
    patches = [
        mock.patch.object(module, "load_extractor", dispatch)
        for module in targets
        if hasattr(module, "load_extractor")
    ]
    for patcher in patches:
        patcher.start()
    try:
        yield dispatch
    finally:
        for patcher in reversed(patches):
            patcher.stop()
