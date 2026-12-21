"""Disk cache for memory-check training features and held-out references.

Each evaluation compares generated images to a frozen training-feature
library and to held-out real-to-train nearest-neighbor distances.  Re-extracting
tens of thousands of training features for every evaluation is prohibitively
expensive, so the validated reference is cached under
``<output_root>/cache/memory/<dataset>/<extractor_id>/<sha256>/`` with explicit
metadata and per-file sha256 checksums.  Cache reads are strictly read-only;
corrupt or mismatched entries are either reported or atomically rebuilt.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .common import (
    atomic_save_npy,
    atomic_write_json,
    canonical_json,
    sanitize_token,
    sha256_bytes,
    sha256_file,
)
from .neighbors import (
    MemoryDistanceResult,
    NeighborError,
    build_neighbor_index,
    nearest_neighbor_distance_stats,
    query_neighbor_index,
)

CACHE_FORMAT = "image_generation.memory_reference_cache"
CACHE_SCHEMA_VERSION = 1
CACHE_SUBDIR = ("cache", "memory")

_ARRAY_SPECS: dict[str, tuple[str, np.dtype]] = {
    "train_features": ("train_features.npy", np.dtype(np.float32)),
    "train_ids": ("train_ids.npy", np.dtype(np.int64)),
    "heldout_features": ("heldout_features.npy", np.dtype(np.float32)),
    "heldout_ids": ("heldout_ids.npy", np.dtype(np.int64)),
    "heldout_distances": ("heldout_distances.npy", np.dtype(np.float64)),
    "heldout_neighbor_indices": (
        "heldout_neighbor_indices.npy",
        np.dtype(np.int64),
    ),
    "heldout_neighbor_ids": ("heldout_neighbor_ids.npy", np.dtype(np.int64)),
}


class MemoryCacheError(NeighborError):
    """Raised when a memory reference cache entry is missing or invalid."""


@dataclass(frozen=True)
class MemoryReference:
    """Validated training/held-out reference statistics for memory checks."""

    train_features: np.ndarray
    train_ids: np.ndarray
    heldout_features: np.ndarray
    heldout_ids: np.ndarray
    heldout_distances: np.ndarray
    heldout_neighbor_indices: np.ndarray
    heldout_neighbor_ids: np.ndarray
    metadata: dict[str, Any]
    cache_dir: Path
    cache_key_sha256: str
    cache_status: str
    cache_error: str | None = None

    @property
    def cache_hit(self) -> bool:
        return self.cache_status == "hit"

    def heldout_distance_result(self) -> MemoryDistanceResult:
        return MemoryDistanceResult(
            distances=self.heldout_distances,
            neighbor_indices=self.heldout_neighbor_indices,
            neighbor_ids=self.heldout_neighbor_ids,
        )

    def summary(self) -> dict[str, Any]:
        metadata = self.metadata
        return {
            "cache_dir": str(self.cache_dir),
            "metadata_path": str(self.cache_dir / "meta.json"),
            "cache_key_sha256": self.cache_key_sha256,
            "cache_status": self.cache_status,
            "cache_error": self.cache_error,
            "format": metadata.get("format"),
            "schema_version": metadata.get("schema_version"),
            "n_train": int(metadata.get("n_train", len(self.train_ids))),
            "n_heldout": int(metadata.get("n_heldout", len(self.heldout_ids))),
            "feature_dim": int(
                metadata.get("feature_dim", self.train_features.shape[1])
            ),
            "splits_metadata_sha256": metadata.get("splits_metadata_sha256"),
            "files": metadata.get("files", {}),
            "train_ids_sha256": metadata.get("train_ids_sha256"),
            "heldout_ids_sha256": metadata.get("heldout_ids_sha256"),
            "heldout_features_sha256": metadata.get("heldout_features_sha256"),
            "heldout_distances_sha256": metadata.get("heldout_distances_sha256"),
            "heldout_neighbor_ids_sha256": metadata.get("heldout_neighbor_ids_sha256"),
        }


def _normalize_split_metadata(splits: dict[str, Any]) -> dict[str, Any]:
    raw_max_samples = splits.get("max_samples")
    raw_max_samples = raw_max_samples if isinstance(raw_max_samples, dict) else {}
    max_samples = {
        str(key): (
            None if raw_max_samples.get(key) is None else int(raw_max_samples[key])
        )
        for key in ("train", "val", "test")
    }
    max_train_samples = splits.get("max_train_samples")
    return {
        "split_id": str(splits.get("split_id") or ""),
        "split_seed": int(splits.get("split_seed", 1224)),
        "val_fraction": float(splits.get("val_fraction", 0.1)),
        "max_samples": max_samples,
        "max_train_samples": (
            None if max_train_samples is None else int(max_train_samples)
        ),
        "train_subset_seed": int(splits.get("train_subset_seed", 0)),
        "data_root": str(splits.get("data_root") or ""),
        "n_train_loaded": int(splits.get("n_train_loaded", 0)),
        "n_train_selected": int(splits.get("n_train_selected", 0)),
        "n_heldout": int(splits.get("n_heldout", 0)),
    }


def memory_reference_key(
    *,
    dataset: str,
    split: str,
    extractor_info: dict[str, Any],
    splits: dict[str, Any],
    splits_metadata_sha256: str,
) -> dict[str, Any]:
    preprocessing = extractor_info.get("preprocessing")
    split_metadata = _normalize_split_metadata(splits)
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "dataset": str(dataset).lower(),
        "split": str(split),
        "extractor_id": str(extractor_info.get("extractor_id") or ""),
        "extractor_version": str(extractor_info.get("version") or ""),
        "extractor_feature_dim": int(extractor_info.get("feature_dim") or 0),
        "extractor_weights_hash": str(extractor_info.get("weights_hash") or ""),
        "extractor_weights_sha256": str(extractor_info.get("weights_sha256") or ""),
        "extractor_preprocessing_sha256": sha256_bytes(
            canonical_json(preprocessing).encode("utf-8")
        ),
        "splits_metadata_sha256": str(splits_metadata_sha256),
        **split_metadata,
    }


def memory_cache_dir(
    cache_root: Path | str,
    *,
    dataset: str,
    extractor_id: str,
    key_sha256: str,
) -> Path:
    return (
        Path(cache_root).joinpath(*CACHE_SUBDIR)
        / str(dataset).lower()
        / sanitize_token(str(extractor_id))
        / str(key_sha256)
    )


def _validate_feature_matrix(
    array: Any,
    *,
    name: str,
    expected_rows: int | None,
    expected_dim: int | None,
    context: str,
) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim != 2:
        raise MemoryCacheError(
            f"{name} must be 2-D in {context}, got shape {tuple(values.shape)}"
        )
    if values.shape[0] < 1 or values.shape[1] < 1:
        raise MemoryCacheError(f"{name} must be non-empty ({context})")
    if expected_rows is not None and values.shape[0] != int(expected_rows):
        raise MemoryCacheError(
            f"{name} rows {values.shape[0]} != expected {int(expected_rows)} "
            f"({context})"
        )
    if expected_dim is not None and values.shape[1] != int(expected_dim):
        raise MemoryCacheError(
            f"{name} feature dim {values.shape[1]} != expected {int(expected_dim)} "
            f"({context})"
        )
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
        values.dtype, np.bool_
    ):
        raise MemoryCacheError(f"{name} must be numeric ({context})")
    if not np.all(np.isfinite(values)):
        raise MemoryCacheError(f"non-finite values in {name} ({context})")
    return np.ascontiguousarray(values, dtype=np.float32)


def _validate_id_vector(
    array: Any,
    *,
    name: str,
    expected_len: int,
    context: str,
) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim != 1 or len(values) != int(expected_len):
        raise MemoryCacheError(
            f"{name} must be 1-D with length {int(expected_len)} in {context}, "
            f"got shape {tuple(values.shape)}"
        )
    if not np.issubdtype(values.dtype, np.integer):
        raise MemoryCacheError(f"{name} must be integer in {context}")
    return np.ascontiguousarray(values, dtype=np.int64)


def _validate_arrays(
    *,
    train_features: Any,
    train_ids: Any,
    heldout_features: Any,
    heldout_ids: Any,
    heldout_distances: Any,
    heldout_neighbor_indices: Any,
    heldout_neighbor_ids: Any,
    feature_dim: int | None,
    context: str,
) -> dict[str, np.ndarray]:
    train_ids_array = _validate_id_vector(
        train_ids,
        name="train_ids",
        expected_len=len(np.asarray(train_features)),
        context=context,
    )
    train_features_array = _validate_feature_matrix(
        train_features,
        name="train_features",
        expected_rows=len(train_ids_array),
        expected_dim=feature_dim,
        context=context,
    )
    heldout_ids_array = _validate_id_vector(
        heldout_ids,
        name="heldout_ids",
        expected_len=len(np.asarray(heldout_features)),
        context=context,
    )
    heldout_features_array = _validate_feature_matrix(
        heldout_features,
        name="heldout_features",
        expected_rows=len(heldout_ids_array),
        expected_dim=train_features_array.shape[1],
        context=context,
    )
    distances = np.asarray(heldout_distances)
    if distances.ndim != 1 or len(distances) != len(heldout_ids_array):
        raise MemoryCacheError(
            f"heldout_distances must be 1-D with length {len(heldout_ids_array)} "
            f"({context})"
        )
    if not np.issubdtype(distances.dtype, np.number) or np.issubdtype(
        distances.dtype, np.bool_
    ):
        raise MemoryCacheError(f"heldout_distances must be numeric ({context})")
    distances_array = np.ascontiguousarray(distances, dtype=np.float64)
    if not np.all(np.isfinite(distances_array)) or np.any(distances_array < 0.0):
        raise MemoryCacheError(
            f"heldout_distances must be finite and non-negative ({context})"
        )
    indices = np.asarray(heldout_neighbor_indices)
    if (
        indices.ndim != 1
        or len(indices) != len(heldout_ids_array)
        or not np.issubdtype(indices.dtype, np.integer)
    ):
        raise MemoryCacheError(
            f"heldout_neighbor_indices must be integer 1-D length "
            f"{len(heldout_ids_array)} ({context})"
        )
    indices_array = np.ascontiguousarray(indices, dtype=np.int64)
    if np.any(indices_array < 0) or np.any(indices_array >= len(train_ids_array)):
        raise MemoryCacheError(f"heldout_neighbor_indices out of range ({context})")
    neighbor_ids = _validate_id_vector(
        heldout_neighbor_ids,
        name="heldout_neighbor_ids",
        expected_len=len(heldout_ids_array),
        context=context,
    )
    if not np.array_equal(neighbor_ids, train_ids_array[indices_array]):
        raise MemoryCacheError(
            f"heldout_neighbor_ids do not match train_ids[indices] ({context})"
        )
    return {
        "train_features": train_features_array,
        "train_ids": train_ids_array,
        "heldout_features": heldout_features_array,
        "heldout_ids": heldout_ids_array,
        "heldout_distances": distances_array,
        "heldout_neighbor_indices": indices_array,
        "heldout_neighbor_ids": neighbor_ids,
    }


def _sha256_ids(array: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(array, dtype="<i8").tobytes())


def save_memory_reference_cache(
    cache_dir: Path | str,
    *,
    key_payload: dict[str, Any],
    key_sha256: str,
    arrays: dict[str, np.ndarray],
    split_info: dict[str, Any],
    extractor_info: dict[str, Any],
    context: str = "memory reference cache",
) -> dict[str, Any]:
    directory = Path(cache_dir)
    train_features = arrays["train_features"]
    feature_dim = int(train_features.shape[1])
    validated = _validate_arrays(
        train_features=train_features,
        train_ids=arrays["train_ids"],
        heldout_features=arrays["heldout_features"],
        heldout_ids=arrays["heldout_ids"],
        heldout_distances=arrays["heldout_distances"],
        heldout_neighbor_indices=arrays["heldout_neighbor_indices"],
        heldout_neighbor_ids=arrays["heldout_neighbor_ids"],
        feature_dim=feature_dim,
        context=context,
    )
    directory.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, Any]] = {}
    for name, (filename, dtype) in _ARRAY_SPECS.items():
        array = np.ascontiguousarray(validated[name], dtype=dtype)
        path = directory / filename
        atomic_save_npy(path, array)
        files_meta[name] = {
            "file": filename,
            "sha256": sha256_file(path),
            "size_bytes": int(path.stat().st_size),
            "dtype": str(array.dtype),
            "shape": [int(dim) for dim in array.shape],
        }
    stats = nearest_neighbor_distance_stats(validated["heldout_distances"])
    metadata: dict[str, Any] = {
        "format": CACHE_FORMAT,
        "schema_version": CACHE_SCHEMA_VERSION,
        "cache_key": key_payload,
        "cache_key_sha256": str(key_sha256),
        "dataset": key_payload.get("dataset"),
        "split": key_payload.get("split"),
        "extractor": {
            "extractor_id": extractor_info.get("extractor_id"),
            "version": extractor_info.get("version"),
            "feature_dim": int(extractor_info.get("feature_dim") or feature_dim),
            "weights_hash": extractor_info.get("weights_hash"),
            "weights_sha256": extractor_info.get("weights_sha256"),
            "preprocessing": extractor_info.get("preprocessing"),
        },
        "split_info": dict(split_info),
        "splits_metadata_sha256": str(key_payload.get("splits_metadata_sha256") or ""),
        "n_train": len(validated["train_ids"]),
        "n_heldout": len(validated["heldout_ids"]),
        "feature_dim": feature_dim,
        "train_ids_sha256": _sha256_ids(validated["train_ids"]),
        "heldout_ids_sha256": _sha256_ids(validated["heldout_ids"]),
        "heldout_features_sha256": files_meta["heldout_features"]["sha256"],
        "heldout_distances_sha256": files_meta["heldout_distances"]["sha256"],
        "heldout_neighbor_ids_sha256": files_meta["heldout_neighbor_ids"]["sha256"],
        "heldout_neighbor_indices_sha256": files_meta["heldout_neighbor_indices"][
            "sha256"
        ],
        "train_features_sha256": files_meta["train_features"]["sha256"],
        "heldout_distance_stats": stats,
        "distance_metric": "euclidean",
        "neighbor_k": 1,
        "files": files_meta,
    }
    atomic_write_json(directory / "meta.json", metadata)
    return metadata


def load_memory_reference_cache(
    cache_dir: Path | str,
    *,
    key_payload: dict[str, Any],
    key_sha256: str,
    context: str = "memory reference cache",
) -> MemoryReference:
    """Load and fully validate one cache entry strictly read-only."""
    directory = Path(cache_dir)
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        raise MemoryCacheError(
            f"missing memory reference cache metadata: {meta_path} ({context})"
        )
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise MemoryCacheError(
            f"failed to read memory reference cache metadata {meta_path}: "
            f"{exc} ({context})"
        ) from exc
    if not isinstance(metadata, dict):
        raise MemoryCacheError(
            f"invalid memory reference cache metadata in {meta_path} ({context})"
        )
    if metadata.get("format") != CACHE_FORMAT:
        raise MemoryCacheError(
            f"unexpected memory cache format {metadata.get('format')!r} in "
            f"{meta_path} ({context})"
        )
    if int(metadata.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
        raise MemoryCacheError(
            f"unsupported memory cache schema_version "
            f"{metadata.get('schema_version')!r} in {meta_path} ({context})"
        )
    if str(metadata.get("cache_key_sha256")) != str(key_sha256):
        raise MemoryCacheError(
            f"memory cache key sha256 mismatch in {meta_path}: expected "
            f"{key_sha256}, got {metadata.get('cache_key_sha256')!r} ({context})"
        )
    try:
        key_matches = canonical_json(metadata.get("cache_key")) == canonical_json(
            key_payload
        )
    except Exception:  # noqa: BLE001 - invalid key payload is corrupt metadata
        key_matches = False
    if not key_matches:
        raise MemoryCacheError(
            f"memory cache key payload mismatch in {meta_path} ({context})"
        )
    files_meta = metadata.get("files")
    if not isinstance(files_meta, dict):
        raise MemoryCacheError(
            f"memory cache metadata missing files mapping in {meta_path} ({context})"
        )
    loaded: dict[str, np.ndarray] = {}
    for name, (filename, dtype) in _ARRAY_SPECS.items():
        spec = files_meta.get(name)
        if not isinstance(spec, dict):
            raise MemoryCacheError(
                f"memory cache metadata missing file entry {name!r} in "
                f"{meta_path} ({context})"
            )
        expected_name = str(spec.get("file") or filename)
        if expected_name != filename:
            raise MemoryCacheError(
                f"unexpected cache filename {expected_name!r} for {name!r} in "
                f"{meta_path} ({context})"
            )
        path = directory / filename
        if not path.is_file():
            raise MemoryCacheError(f"missing memory cache file {path} ({context})")
        expected_sha = spec.get("sha256")
        if not expected_sha:
            raise MemoryCacheError(
                f"memory cache metadata missing sha256 for {name!r} in "
                f"{meta_path} ({context})"
            )
        try:
            actual_sha = sha256_file(path)
        except Exception as exc:
            raise MemoryCacheError(
                f"failed to hash memory cache file {path}: {exc} ({context})"
            ) from exc
        if str(expected_sha) != actual_sha:
            raise MemoryCacheError(
                f"memory cache sha256 mismatch for {path}: expected "
                f"{expected_sha}, got {actual_sha} ({context})"
            )
        if spec.get("size_bytes") is not None and int(spec["size_bytes"]) != int(
            path.stat().st_size
        ):
            raise MemoryCacheError(f"memory cache size mismatch for {path} ({context})")
        try:
            array = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise MemoryCacheError(
                f"failed to load memory cache array {path}: {exc} ({context})"
            ) from exc
        if not isinstance(array, np.ndarray) or array.dtype != dtype:
            raise MemoryCacheError(
                f"memory cache array {path} dtype mismatch: expected {dtype}, "
                f"got {getattr(array, 'dtype', type(array).__name__)} ({context})"
            )
        if spec.get("shape") is not None and [int(dim) for dim in spec["shape"]] != [
            int(dim) for dim in array.shape
        ]:
            raise MemoryCacheError(
                f"memory cache array shape mismatch for {path}: expected "
                f"{spec.get('shape')}, got {list(array.shape)} ({context})"
            )
        loaded[name] = np.ascontiguousarray(array, dtype=dtype)
    feature_dim = int(metadata.get("feature_dim", 0))
    validated = _validate_arrays(
        train_features=loaded["train_features"],
        train_ids=loaded["train_ids"],
        heldout_features=loaded["heldout_features"],
        heldout_ids=loaded["heldout_ids"],
        heldout_distances=loaded["heldout_distances"],
        heldout_neighbor_indices=loaded["heldout_neighbor_indices"],
        heldout_neighbor_ids=loaded["heldout_neighbor_ids"],
        feature_dim=feature_dim,
        context=f"cache {directory} ({context})",
    )
    if int(metadata.get("n_train", -1)) != len(validated["train_ids"]) or int(
        metadata.get("n_heldout", -1)
    ) != len(validated["heldout_ids"]):
        raise MemoryCacheError(
            f"memory cache counts mismatch in {meta_path} ({context})"
        )
    for key, name in (
        ("train_ids_sha256", "train_ids"),
        ("heldout_ids_sha256", "heldout_ids"),
        ("heldout_features_sha256", "heldout_features"),
    ):
        expected = metadata.get(key)
        if name.endswith("_ids"):
            actual = _sha256_ids(validated[name])
        else:
            actual = files_meta[name]["sha256"]
        if expected is not None and str(expected) != str(actual):
            raise MemoryCacheError(
                f"memory cache {key} mismatch in {meta_path} ({context})"
            )
    stats = nearest_neighbor_distance_stats(validated["heldout_distances"])
    recorded_stats = metadata.get("heldout_distance_stats")
    if not isinstance(recorded_stats, dict):
        raise MemoryCacheError(
            f"memory cache metadata missing heldout_distance_stats in "
            f"{meta_path} ({context})"
        )
    for key in ("count", "min", "median", "mean", "max"):
        recorded = recorded_stats.get(key)
        actual = stats.get(key)
        if recorded is None or actual is None:
            raise MemoryCacheError(
                f"memory cache distance stats missing {key!r} in {meta_path} "
                f"({context})"
            )
        if key == "count":
            if int(recorded) != int(actual):
                raise MemoryCacheError(
                    f"memory cache distance stats mismatch for {key!r} in "
                    f"{meta_path} ({context})"
                )
        elif not np.isclose(float(recorded), float(actual), rtol=1e-9, atol=1e-12):
            raise MemoryCacheError(
                f"memory cache distance stats mismatch for {key!r} in {meta_path}: "
                f"recorded={recorded}, actual={actual} ({context})"
            )
    return MemoryReference(
        train_features=validated["train_features"],
        train_ids=validated["train_ids"],
        heldout_features=validated["heldout_features"],
        heldout_ids=validated["heldout_ids"],
        heldout_distances=validated["heldout_distances"],
        heldout_neighbor_indices=validated["heldout_neighbor_indices"],
        heldout_neighbor_ids=validated["heldout_neighbor_ids"],
        metadata=metadata,
        cache_dir=directory,
        cache_key_sha256=str(key_sha256),
        cache_status="hit",
    )


def load_or_build_memory_reference(
    *,
    cache_root: Path | str,
    dataset: str,
    split: str,
    splits: dict[str, Any],
    splits_metadata_sha256: str,
    extractor: Any,
    extractor_info: dict[str, Any] | None = None,
    heldout_features: Any | None = None,
    batch_size: int = 256,
    chunk_size: int | None = 4096,
    rebuild_corrupt: bool = True,
    context: str = "memory reference",
) -> MemoryReference:
    """Load a validated reference cache or build and persist it."""
    if extractor_info is None:
        extractor_info = {
            "extractor_id": extractor.extractor_id,
            "version": getattr(extractor, "version", ""),
            "feature_dim": int(extractor.feature_dim),
            "weights_hash": str(extractor.weights_hash),
            "weights_sha256": str(extractor.weights_sha256),
            "preprocessing": extractor.preprocessing,
        }
    key_payload = memory_reference_key(
        dataset=dataset,
        split=split,
        extractor_info=extractor_info,
        splits=splits,
        splits_metadata_sha256=splits_metadata_sha256,
    )
    key_sha256 = sha256_bytes(canonical_json(key_payload).encode("utf-8"))
    cache_dir = memory_cache_dir(
        cache_root,
        dataset=dataset,
        extractor_id=str(extractor_info.get("extractor_id") or ""),
        key_sha256=key_sha256,
    )
    corrupt_error: str | None = None
    if cache_dir.exists():
        try:
            return load_memory_reference_cache(
                cache_dir,
                key_payload=key_payload,
                key_sha256=key_sha256,
                context=context,
            )
        except MemoryCacheError as exc:
            if not rebuild_corrupt:
                raise
            corrupt_error = str(exc)
    train_ids = _validate_id_vector(
        splits.get("train_ids"),
        name="train_ids",
        expected_len=len(np.asarray(splits.get("train_images"))),
        context=context,
    )
    heldout_ids = _validate_id_vector(
        splits.get("heldout_ids"),
        name="heldout_ids",
        expected_len=len(np.asarray(splits.get("heldout_images"))),
        context=context,
    )
    feature_dim = int(extractor_info.get("feature_dim") or int(extractor.feature_dim))
    try:
        train_features = extractor.extract(
            np.ascontiguousarray(splits["train_images"], dtype=np.float32),
            batch_size=int(batch_size),
            context=f"{context} train features",
        )
    except Exception as exc:
        raise NeighborError(
            f"memory train feature extraction failed ({context}): {exc}"
        ) from exc
    train_features = _validate_feature_matrix(
        train_features,
        name="train_features",
        expected_rows=len(train_ids),
        expected_dim=feature_dim,
        context=context,
    )
    if heldout_features is None:
        try:
            heldout_features = extractor.extract(
                np.ascontiguousarray(splits["heldout_images"], dtype=np.float32),
                batch_size=int(batch_size),
                context=f"{context} heldout features",
            )
        except Exception as exc:
            raise NeighborError(
                f"memory held-out feature extraction failed ({context}): {exc}"
            ) from exc
    heldout_features_array = _validate_feature_matrix(
        heldout_features,
        name="heldout_features",
        expected_rows=len(heldout_ids),
        expected_dim=feature_dim,
        context=context,
    )
    train_index = build_neighbor_index(train_features, context=context)
    nn = query_neighbor_index(
        train_index,
        heldout_features_array,
        k=1,
        chunk_size=chunk_size,
        context=f"{context} heldout",
    )
    heldout_distances = np.ascontiguousarray(nn["distances"][:, 0], dtype=np.float64)
    heldout_neighbor_indices = np.ascontiguousarray(nn["indices"][:, 0], dtype=np.int64)
    heldout_neighbor_ids = np.ascontiguousarray(
        train_ids[heldout_neighbor_indices], dtype=np.int64
    )
    metadata = save_memory_reference_cache(
        cache_dir,
        key_payload=key_payload,
        key_sha256=key_sha256,
        arrays={
            "train_features": train_features,
            "train_ids": train_ids,
            "heldout_features": heldout_features_array,
            "heldout_ids": heldout_ids,
            "heldout_distances": heldout_distances,
            "heldout_neighbor_indices": heldout_neighbor_indices,
            "heldout_neighbor_ids": heldout_neighbor_ids,
        },
        split_info=_normalize_split_metadata(splits),
        extractor_info=extractor_info,
        context=context,
    )
    return MemoryReference(
        train_features=train_features,
        train_ids=train_ids,
        heldout_features=heldout_features_array,
        heldout_ids=heldout_ids,
        heldout_distances=heldout_distances,
        heldout_neighbor_indices=heldout_neighbor_indices,
        heldout_neighbor_ids=heldout_neighbor_ids,
        metadata=metadata,
        cache_dir=cache_dir,
        cache_key_sha256=key_sha256,
        cache_status="rebuilt" if corrupt_error is not None else "created",
        cache_error=corrupt_error,
    )


__all__ = [
    "CACHE_FORMAT",
    "CACHE_SCHEMA_VERSION",
    "MemoryCacheError",
    "MemoryReference",
    "load_memory_reference_cache",
    "load_or_build_memory_reference",
    "memory_cache_dir",
    "memory_reference_key",
    "save_memory_reference_cache",
]
