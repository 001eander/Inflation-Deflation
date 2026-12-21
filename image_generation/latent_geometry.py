"""Latent-space geometry diagnostics built on :mod:`image_generation.geometry`.

This module implements the ticket #16 pieces on top of the reusable geometry
primitives from ticket #13:

* TwoNN global intrinsic-dimension estimation (re-exported from
  :mod:`image_generation.geometry`).
* Training-only normalized-latent banks with a persisted exact k-d tree index
  and sample-ID self exclusion.
* Multi-scale local-PCA query diagnostics with per-query timing separation
  between retrieval and PCA.
* Validation-calibrated reliability thresholds, constructed unreliable query
  cases and example query/neighbor payloads.
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from . import geometry
from .artifacts import verify_run
from .codec import load_codec, load_normalization
from .common import (
    atomic_save_npy,
    atomic_write_bytes,
    config_hash,
    sha256_bytes,
)
from .geometry import TwoNNResult, estimate_twonn

_CODEC_REQUIRED_FILES = (
    "codec.pt",
    "codec.json",
    "normalization.npz",
    "splits.json",
    "train_latents_normalized.npy",
    "train_ids.npy",
    "val_latents_normalized.npy",
    "val_ids.npy",
    "test_latents_normalized.npy",
    "test_ids.npy",
)

LATENT_BANK_FILENAME = "latent_bank.npy"
LATENT_IDS_FILENAME = "latent_ids.npy"
LATENT_INDEX_FILENAME = "latent_index.pkl"
_INDEX_PICKLE_PROTOCOL = 4


class LatentGeometryError(RuntimeError):
    """Raised for missing/corrupt codec artifacts or invalid latent geometry."""


# ---------------------------------------------------------------------------
# Deterministic subsetting
# ---------------------------------------------------------------------------


def _seed_sequence(seed: int, code: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([int(seed) % (2**32), int(code) % (2**32)])


def deterministic_subset_indices(
    count: int, limit: int | None, *, seed: int, code: int
) -> np.ndarray:
    """Return sorted deterministic row indices selecting at most ``limit`` rows."""
    if isinstance(count, bool) or int(count) < 0:
        raise ValueError(f"count must be a non-negative integer, got {count!r}")
    total = int(count)
    if limit is None:
        return np.arange(total, dtype=np.int64)
    if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)):
        raise TypeError(f"limit must be a positive integer or None, got {limit!r}")
    maximum = int(limit)
    if maximum < 1:
        raise ValueError(f"limit must be positive, got {maximum}")
    if maximum >= total:
        return np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(_seed_sequence(seed, code))
    selected = rng.choice(total, size=maximum, replace=False)
    return np.sort(selected).astype(np.int64)


# ---------------------------------------------------------------------------
# Codec latent artifacts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodecLatentArtifacts:
    """Validated train/val/test normalized latents and codec binding."""

    codec_dir: Path
    codec_id: str
    weights_hash: str
    dataset: str
    latent_dim: int
    normalization_id: str
    normalization_scale: float
    normalization_s2: float
    split_id: str
    split_seed: int | None
    counts: dict[str, int]
    max_samples: dict[str, int | None]
    train_latents: np.ndarray
    train_ids: np.ndarray
    val_latents: np.ndarray
    val_ids: np.ndarray
    test_latents: np.ndarray
    test_ids: np.ndarray

    def binding_dict(self) -> dict[str, Any]:
        return {
            "codec_dir": str(self.codec_dir),
            "codec_id": self.codec_id,
            "codec_weights_hash": self.weights_hash,
            "dataset": self.dataset,
            "latent_dim": int(self.latent_dim),
            "normalization_id": self.normalization_id,
            "normalization_scale": float(self.normalization_scale),
            "normalization_s2": float(self.normalization_s2),
            "split_id": self.split_id,
            "split_seed": self.split_seed,
        }


def _localize(source: Path, message: str) -> LatentGeometryError:
    return LatentGeometryError(f"{message} [{source}]")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise _localize(path, "missing codec artifact")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise _localize(path, f"corrupt JSON artifact: {exc}") from exc
    if not isinstance(payload, dict):
        raise _localize(path, "invalid JSON artifact: expected an object")
    return payload


def _load_split_arrays(
    source: Path, split_name: str, latent_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    latents_path = source / f"{split_name}_latents_normalized.npy"
    ids_path = source / f"{split_name}_ids.npy"
    for path in (latents_path, ids_path):
        if not path.is_file():
            raise _localize(path, "missing normalized latent artifact")
    try:
        latents = np.load(latents_path, allow_pickle=False)
        ids = np.load(ids_path, allow_pickle=False)
    except Exception as exc:
        raise LatentGeometryError(
            f"failed to load {split_name} latent arrays from {latents_path} / "
            f"{ids_path}: {exc}"
        ) from exc
    if latents.ndim != 2 or latents.shape[1] != int(latent_dim):
        raise _localize(
            latents_path,
            f"expected (N, {latent_dim}) normalized latents, got {latents.shape}",
        )
    if latents.shape[0] < 1:
        raise _localize(latents_path, f"empty {split_name} normalized latents")
    if not np.issubdtype(latents.dtype, np.floating) or not np.all(
        np.isfinite(latents)
    ):
        raise _localize(latents_path, f"non-finite or non-float {split_name} latents")
    if ids.ndim != 1 or len(ids) != latents.shape[0]:
        raise _localize(
            ids_path,
            f"sample IDs shape {ids.shape} does not match {len(latents)} latent rows",
        )
    if not np.issubdtype(ids.dtype, np.integer):
        raise _localize(ids_path, f"sample IDs must be integers, got {ids.dtype}")
    ids = ids.astype(np.int64, copy=False)
    if len(np.unique(ids)) != len(ids):
        raise _localize(ids_path, f"duplicate sample IDs in {split_name} split")
    return (
        np.ascontiguousarray(latents, dtype=np.float32),
        np.ascontiguousarray(ids, dtype=np.int64),
    )


def load_codec_latent_artifacts(
    codec_dir: Path | str,
    *,
    dataset: str | None = None,
    latent_dim: int | None = None,
    verify_weights: bool = True,
    verify_run_files: bool = True,
) -> CodecLatentArtifacts:
    """Load and validate codec artifacts needed for latent geometry.

    Reads only normalized train/val/test latents, sample IDs, normalization,
    split metadata and codec metadata; class labels are never read.  When a
    codec run manifest is present, :func:`verify_run` checks artifact hashes so
    corrupt or tampered files fail with the path localized.
    """
    source = Path(codec_dir)
    if not source.is_dir():
        raise LatentGeometryError(f"codec directory does not exist: {source}")
    for name in _CODEC_REQUIRED_FILES:
        path = source / name
        if not path.is_file():
            raise _localize(path, "missing codec artifact")
    if verify_run_files and (source / "manifest.json").is_file():
        report = verify_run(source)
        if not report["ok"]:
            problems = "; ".join(
                f"{item.get('kind')}:{item.get('path') or item.get('file') or item.get('artifact_id')}"
                for item in report.get("problems", [])
            )
            raise LatentGeometryError(
                f"codec run artifact verification failed for {source}: {problems}"
            )

    codec_doc = _load_json(source / "codec.json")
    codec_id = str(codec_doc.get("codec_id") or codec_doc.get("model_id") or "")
    if not codec_id:
        raise _localize(source / "codec.json", "missing codec_id/model_id")
    weights_hash = str(codec_doc.get("weights_hash") or "")
    dataset_name = str(codec_doc.get("dataset") or "").lower()
    try:
        doc_latent_dim = int(codec_doc["latent_dim"])
    except (KeyError, TypeError, ValueError) as exc:
        raise _localize(source / "codec.json", "invalid latent_dim") from exc
    if dataset is not None and dataset_name != str(dataset).lower():
        raise LatentGeometryError(
            f"codec dataset {dataset_name!r} in {source} does not match requested "
            f"dataset {str(dataset).lower()!r}"
        )
    if latent_dim is not None and doc_latent_dim != int(latent_dim):
        raise LatentGeometryError(
            f"codec latent_dim {doc_latent_dim} in {source} does not match "
            f"requested latent_dim {int(latent_dim)}"
        )
    if verify_weights:
        try:
            loaded = load_codec(source, device="cpu")
        except Exception as exc:
            raise LatentGeometryError(
                f"invalid codec weights in {source}: {exc}"
            ) from exc
        loaded_codec_id = str(
            loaded.metadata.get("codec_id") or loaded.metadata.get("model_id") or ""
        )
        loaded_hash = str(loaded.metadata.get("weights_hash") or "")
        if loaded_codec_id and loaded_codec_id != codec_id:
            raise LatentGeometryError(
                f"codec_id mismatch in {source}: codec.json={codec_id} "
                f"weights={loaded_codec_id}"
            )
        if weights_hash and loaded_hash and weights_hash != loaded_hash:
            raise LatentGeometryError(
                f"weights_hash mismatch in {source}: codec.json={weights_hash} "
                f"weights={loaded_hash}"
            )
        if loaded.config.dataset != dataset_name:
            raise LatentGeometryError(
                f"codec architecture dataset {loaded.config.dataset!r} in {source} "
                f"does not match codec.json {dataset_name!r}"
            )
        if int(loaded.config.latent_dim) != doc_latent_dim:
            raise LatentGeometryError(
                f"codec architecture latent_dim {loaded.config.latent_dim} in "
                f"{source} does not match codec.json {doc_latent_dim}"
            )
        weights_hash = loaded_hash or weights_hash

    try:
        stats = load_normalization(
            source / "normalization.npz", expected_dim=doc_latent_dim
        )
    except Exception as exc:
        raise LatentGeometryError(
            f"invalid normalization stats in {source}: {exc}"
        ) from exc

    splits_doc = _load_json(source / "splits.json")
    split_id = str(splits_doc.get("split_id") or "")
    if not split_id:
        raise _localize(source / "splits.json", "missing split_id")
    if stats.split_id and stats.split_id != split_id:
        raise LatentGeometryError(
            f"split_id mismatch in {source}: normalization={stats.split_id} "
            f"splits.json={split_id}"
        )
    split_seed = splits_doc.get("split_seed")
    if split_seed is not None:
        split_seed = int(split_seed)
    counts_raw = splits_doc.get("counts", {})
    counts = {str(key): int(value) for key, value in dict(counts_raw).items()}
    max_samples_raw = splits_doc.get("max_samples", {})
    max_samples: dict[str, int | None] = {}
    for key in ("train", "val", "test"):
        value = (
            dict(max_samples_raw).get(key)
            if isinstance(max_samples_raw, dict)
            else None
        )
        max_samples[key] = None if value is None else int(value)

    train_latents, train_ids = _load_split_arrays(source, "train", doc_latent_dim)
    val_latents, val_ids = _load_split_arrays(source, "val", doc_latent_dim)
    test_latents, test_ids = _load_split_arrays(source, "test", doc_latent_dim)

    split_ids_block = splits_doc.get("splits")
    if isinstance(split_ids_block, dict):
        for split_name, part_ids in (
            ("train", train_ids),
            ("val", val_ids),
            ("test", test_ids),
        ):
            entry = split_ids_block.get(split_name)
            if not isinstance(entry, dict):
                continue
            if "count" in entry and int(entry["count"]) != len(part_ids):
                raise LatentGeometryError(
                    f"splits.json count mismatch for {split_name} in {source}: "
                    f"metadata={entry['count']} array={len(part_ids)}"
                )
            stored_ids = entry.get("ids")
            if isinstance(stored_ids, list) and stored_ids != part_ids.tolist():
                raise LatentGeometryError(
                    f"splits.json sample IDs mismatch for {split_name} in {source}"
                )
    else:
        for split_name in ("train", "val", "test"):
            if counts and split_name in counts:
                expected = {
                    "train": len(train_ids),
                    "val": len(val_ids),
                    "test": len(test_ids),
                }[split_name]
                if counts[split_name] != expected:
                    raise LatentGeometryError(
                        f"splits.json count mismatch for {split_name} in {source}: "
                        f"metadata={counts[split_name]} arrays={expected}"
                    )

    for first_name, first_ids, second_name, second_ids in (
        ("train", train_ids, "val", val_ids),
        ("train", train_ids, "test", test_ids),
        ("val", val_ids, "test", test_ids),
    ):
        overlap = np.intersect1d(first_ids, second_ids, assume_unique=True)
        if overlap.size:
            raise LatentGeometryError(
                f"sample ID leakage in {source}: {first_name}/{second_name} share "
                f"{overlap.size} IDs (first={int(overlap[0])})"
            )

    return CodecLatentArtifacts(
        codec_dir=source.resolve(),
        codec_id=codec_id,
        weights_hash=weights_hash,
        dataset=dataset_name,
        latent_dim=doc_latent_dim,
        normalization_id=stats.normalization_id,
        normalization_scale=float(stats.scale),
        normalization_s2=float(stats.s2),
        split_id=split_id,
        split_seed=split_seed,
        counts={
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
            **{
                key: value
                for key, value in counts.items()
                if key not in {"train", "val", "test"}
            },
        },
        max_samples=max_samples,
        train_latents=train_latents,
        train_ids=train_ids,
        val_latents=val_latents,
        val_ids=val_ids,
        test_latents=test_latents,
        test_ids=test_ids,
    )


# ---------------------------------------------------------------------------
# Latent bank with persisted index
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BankStorage:
    """Paths and byte counts of a persisted latent bank and its index."""

    directory: Path
    latent_path: Path
    ids_path: Path
    index_path: Path
    bank_bytes: int
    bank_file_bytes: int
    index_bytes: int
    index_file_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "directory": str(self.directory),
            "latent_path": self.latent_path.name,
            "ids_path": self.ids_path.name,
            "index_path": self.index_path.name,
            "bank_bytes": int(self.bank_bytes),
            "bank_file_bytes": int(self.bank_file_bytes),
            "index_bytes": int(self.index_bytes),
            "index_file_bytes": int(self.index_file_bytes),
        }


class LatentBank:
    """Training latent library with exact k-d tree index and sample IDs.

    Coordinates are stored as ``float32`` (matching codec normalized latents)
    and converted to ``float64`` for exact distance/index computation.  Rows
    are never deduplicated by coordinate: only sample IDs identify library
    entries, so duplicate coordinates with different IDs remain distinct.
    """

    def __init__(
        self,
        latents: Any,
        ids: Any,
        *,
        index: cKDTree | None = None,
    ) -> None:
        raw_latents = np.asarray(latents)
        if (
            raw_latents.ndim != 2
            or raw_latents.shape[0] < 1
            or raw_latents.shape[1] < 1
        ):
            raise ValueError(
                f"latents must be a non-empty (N, D) array, got shape {raw_latents.shape}"
            )
        if not np.issubdtype(raw_latents.dtype, np.number):
            raise ValueError(f"latents must be numeric, got dtype {raw_latents.dtype}")
        stored = np.ascontiguousarray(raw_latents, dtype=np.float32)
        if not np.all(np.isfinite(stored)):
            raise ValueError("latents contain non-finite values")
        raw_ids = np.asarray(ids)
        if raw_ids.ndim != 1 or len(raw_ids) != stored.shape[0]:
            raise ValueError(
                f"ids must be 1-D with length {stored.shape[0]}, got shape {raw_ids.shape}"
            )
        if not np.issubdtype(raw_ids.dtype, np.integer):
            raise ValueError(f"ids must be integers, got dtype {raw_ids.dtype}")
        id_array = np.ascontiguousarray(raw_ids, dtype=np.int64)
        if len(np.unique(id_array)) != len(id_array):
            raise ValueError("latent bank sample IDs must be unique")
        points = stored.astype(np.float64)
        if index is None:
            tree = cKDTree(points)
        else:
            if not isinstance(index, cKDTree):
                raise ValueError("index must be a scipy.spatial.cKDTree")
            if int(index.n) != len(stored):
                raise ValueError(
                    f"index size {index.n} does not match {len(stored)} bank rows"
                )
            tree_data = np.asarray(index.data)
            if tree_data.shape != points.shape or not np.allclose(
                tree_data, points, rtol=0.0, atol=0.0
            ):
                raise ValueError("index data do not match bank latents")
            tree = index
        self.latents = stored
        self.ids = id_array
        self.points = points
        self.index = tree

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    @property
    def dim(self) -> int:
        return int(self.latents.shape[1])

    @property
    def bank_bytes(self) -> int:
        """Raw payload bytes of the persisted latent and ID arrays."""
        return int(self.latents.nbytes + self.ids.nbytes)

    def serialized_index(self) -> bytes:
        data = pickle.dumps(self.index, protocol=_INDEX_PICKLE_PROTOCOL)
        if not isinstance(data, (bytes, bytearray)):
            raise LatentGeometryError("index serialization did not return bytes")
        return bytes(data)

    def query(
        self,
        queries: Any,
        k: int,
        *,
        query_ids: Any | None = None,
        exclude_self: bool = False,
    ) -> geometry.Neighborhoods:
        if exclude_self and query_ids is None:
            raise ValueError(
                "exclude_self=True requires query_ids for identifier-based exclusion"
            )
        return geometry.find_neighborhoods(
            self.points,
            queries,
            k,
            library_ids=self.ids if exclude_self else None,
            query_ids=query_ids,
            exclude_self=exclude_self,
            index=self.index,
        )

    def save(self, directory: Path | str) -> BankStorage:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        latent_path = target / LATENT_BANK_FILENAME
        ids_path = target / LATENT_IDS_FILENAME
        index_path = target / LATENT_INDEX_FILENAME
        atomic_save_npy(latent_path, self.latents)
        atomic_save_npy(ids_path, self.ids)
        index_bytes = self.serialized_index()
        atomic_write_bytes(index_path, index_bytes)
        return BankStorage(
            directory=target,
            latent_path=latent_path,
            ids_path=ids_path,
            index_path=index_path,
            bank_bytes=self.bank_bytes,
            bank_file_bytes=int(latent_path.stat().st_size + ids_path.stat().st_size),
            index_bytes=len(index_bytes),
            index_file_bytes=int(index_path.stat().st_size),
        )

    @classmethod
    def load(cls, directory: Path | str, *, rebuild_index: bool = False) -> LatentBank:
        source = Path(directory)
        latent_path = source / LATENT_BANK_FILENAME
        ids_path = source / LATENT_IDS_FILENAME
        index_path = source / LATENT_INDEX_FILENAME
        for path in (latent_path, ids_path):
            if not path.is_file():
                raise _localize(path, "missing latent bank file")
        try:
            latents = np.load(latent_path, allow_pickle=False)
            ids = np.load(ids_path, allow_pickle=False)
        except Exception as exc:
            raise _localize(source, f"failed to load latent bank: {exc}") from exc
        tree: cKDTree | None = None
        if not rebuild_index:
            if not index_path.is_file():
                raise _localize(
                    index_path,
                    "missing latent index (use rebuild_index=True to rebuild)",
                )
            try:
                payload = pickle.loads(index_path.read_bytes())
            except Exception as exc:
                raise _localize(
                    index_path, f"corrupt latent index pickle: {exc}"
                ) from exc
            if not isinstance(payload, cKDTree):
                raise _localize(index_path, "latent index pickle is not a cKDTree")
            tree = payload
        try:
            return cls(latents, ids, index=tree)
        except LatentGeometryError:
            raise
        except Exception as exc:
            raise _localize(source, f"invalid latent bank: {exc}") from exc


def build_latent_bank_from_artifacts(
    artifacts: CodecLatentArtifacts,
    *,
    max_train_samples: int | None = None,
    seed: int = 0,
) -> LatentBank:
    """Build the bank exclusively from the codec's train normalized latents."""
    indices = deterministic_subset_indices(
        len(artifacts.train_ids),
        max_train_samples,
        seed=seed,
        code=101,
    )
    return LatentBank(
        artifacts.train_latents[indices],
        artifacts.train_ids[indices],
    )


def select_validation_queries(
    artifacts: CodecLatentArtifacts,
    *,
    max_val_samples: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Select deterministic validation query latents and IDs (never train/test)."""
    indices = deterministic_subset_indices(
        len(artifacts.val_ids),
        max_val_samples,
        seed=seed,
        code=102,
    )
    return (
        np.ascontiguousarray(artifacts.val_latents[indices], dtype=np.float64),
        np.ascontiguousarray(artifacts.val_ids[indices], dtype=np.int64),
    )


def validate_training_bank(
    bank: LatentBank, artifacts: CodecLatentArtifacts
) -> dict[str, Any]:
    """Assert the bank contains only train IDs and overlaps no val/test IDs."""
    bank_ids = set(bank.ids.tolist())
    train_ids = set(artifacts.train_ids.tolist())
    val_ids = set(artifacts.val_ids.tolist())
    test_ids = set(artifacts.test_ids.tolist())
    val_overlap = sorted(bank_ids & val_ids)
    test_overlap = sorted(bank_ids & test_ids)
    if val_overlap:
        raise LatentGeometryError(
            f"latent bank leaked {len(val_overlap)} validation sample IDs "
            f"(first={val_overlap[0]})"
        )
    if test_overlap:
        raise LatentGeometryError(
            f"latent bank leaked {len(test_overlap)} test sample IDs "
            f"(first={test_overlap[0]})"
        )
    extra = sorted(bank_ids - train_ids)
    if extra:
        raise LatentGeometryError(
            f"latent bank contains {len(extra)} IDs absent from train split "
            f"(first={extra[0]})"
        )
    bank_ids_sorted = np.asarray(sorted(bank_ids), dtype="<i8")
    train_ids_sorted = np.asarray(sorted(train_ids), dtype="<i8")
    val_ids_sorted = np.asarray(sorted(val_ids), dtype="<i8")
    test_ids_sorted = np.asarray(sorted(test_ids), dtype="<i8")
    return {
        "bank_ids_subset_of_train": True,
        "val_overlap": 0,
        "test_overlap": 0,
        "n_bank": len(bank),
        "n_train_codec": len(train_ids),
        "n_val_codec": len(val_ids),
        "n_test_codec": len(test_ids),
        "bank_ids_sha256": sha256_bytes(bank_ids_sorted.tobytes()),
        "train_ids_sha256": sha256_bytes(train_ids_sorted.tobytes()),
        "val_ids_sha256": sha256_bytes(val_ids_sorted.tobytes()),
        "test_ids_sha256": sha256_bytes(test_ids_sorted.tobytes()),
    }


# ---------------------------------------------------------------------------
# Multi-scale query geometry with separated retrieval/PCA timing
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


def _parse_k_values(k_values: Any) -> tuple[int, ...]:
    raw = list(k_values)
    if not raw:
        raise ValueError("k_values must contain at least one neighborhood size")
    parsed: list[int] = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"neighborhood sizes must be integers, got {value!r}")
        number = int(value)
        if number < 2:
            raise ValueError(
                f"neighborhood sizes must be >= 2 for local PCA, got {number}"
            )
        parsed.append(number)
    if len(set(parsed)) != len(parsed):
        raise ValueError("k_values must not contain duplicates")
    return tuple(sorted(parsed))


@dataclass(frozen=True)
class ScaleGeometryResult:
    """Local PCA results for one neighborhood size ``k`` over M queries."""

    k: int
    neighbor_indices: np.ndarray
    neighbor_distances: np.ndarray
    kth_distance: np.ndarray
    mean: np.ndarray
    tangent_basis: np.ndarray
    normal_basis: np.ndarray
    eigenvalues: np.ndarray
    numerical_rank: np.ndarray
    rank_deficient: np.ndarray
    tangent_dim: int
    ambient_dim: int

    @property
    def normal_dim(self) -> int:
        return int(self.ambient_dim - self.tangent_dim)


@dataclass(frozen=True)
class QueryGeometryResult:
    """Multi-scale local PCA diagnostics for a batch of queries."""

    k_values: tuple[int, ...]
    tangent_dim: int
    ambient_dim: int
    query_count: int
    scales: tuple[ScaleGeometryResult, ...]
    tangent_cross_scale_degrees: np.ndarray
    normal_cross_scale_degrees: np.ndarray
    direction_change_degrees: np.ndarray
    retrieval_ms: np.ndarray | None = None
    local_pca_ms: np.ndarray | None = None
    timing_query_count: int = 0

    @property
    def normal_dim(self) -> int:
        return int(self.ambient_dim - self.tangent_dim)

    def scale(self, k: int) -> ScaleGeometryResult:
        for scale in self.scales:
            if scale.k == int(k):
                return scale
        raise KeyError(
            f"unknown neighborhood scale k={k}; available scales: {self.k_values}"
        )


def evaluate_multiscale_query_geometry(
    library: Any,
    queries: Any,
    k_values: Any,
    *,
    tangent_dim: int,
    library_ids: Any | None = None,
    query_ids: Any | None = None,
    exclude_self: bool = False,
    relative_tolerance: float = 1e-6,
    index: Any | None = None,
    time_queries: bool = False,
    timing_max_queries: int = 64,
) -> QueryGeometryResult:
    """Evaluate local PCA across several neighborhood sizes for each query.

    Neighbor retrieval uses :func:`image_generation.geometry.find_neighborhoods`
    (reusing ``index`` when supplied) and local PCA uses
    :func:`image_generation.geometry.local_pca`.  Cross-scale direction
    stability is the maximum principal angle between tangent (and, when a
    nonzero normal space exists, normal) subspaces of all scale pairs.  When
    ``time_queries`` is true, per-query retrieval and PCA latencies are timed
    separately on the first ``timing_max_queries`` queries.
    """
    library_array = _as_matrix(library, "library")
    query_array = _as_matrix(queries, "queries", allow_1d=True)
    if library_array.shape[1] != query_array.shape[1]:
        raise ValueError(
            f"library dimension {library_array.shape[1]} does not match "
            f"queries dimension {query_array.shape[1]}"
        )
    ambient_dim = int(library_array.shape[1])
    query_count = int(query_array.shape[0])
    if isinstance(tangent_dim, bool) or not isinstance(tangent_dim, (int, np.integer)):
        raise TypeError("tangent_dim must be an integer")
    tangent = int(tangent_dim)
    if tangent < 1 or tangent > ambient_dim:
        raise ValueError(
            f"tangent_dim must satisfy 1 <= d <= {ambient_dim}, got {tangent}"
        )
    tolerance = float(relative_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            f"relative_tolerance must be finite and non-negative, got "
            f"{relative_tolerance!r}"
        )
    if isinstance(timing_max_queries, bool) or not isinstance(
        timing_max_queries, (int, np.integer)
    ):
        raise TypeError("timing_max_queries must be an integer")
    timing_limit = int(timing_max_queries)
    if timing_limit < 0:
        raise ValueError("timing_max_queries must be non-negative")
    sorted_k = _parse_k_values(k_values)
    normal_dim = ambient_dim - tangent
    query_id_list = list(query_ids) if query_ids is not None else None
    if query_id_list is not None and len(query_id_list) != query_count:
        raise ValueError(
            f"query_ids length {len(query_id_list)} does not match query count "
            f"{query_count}"
        )

    scale_entries: list[ScaleGeometryResult] = []
    for k in sorted_k:
        neighborhoods = geometry.find_neighborhoods(
            library_array,
            query_array,
            k,
            library_ids=library_ids,
            query_ids=query_id_list,
            exclude_self=exclude_self,
            index=index,
        )
        means = np.empty((query_count, ambient_dim), dtype=np.float64)
        tangent_bases = np.empty((query_count, ambient_dim, tangent), dtype=np.float64)
        normal_bases = np.empty(
            (query_count, ambient_dim, normal_dim), dtype=np.float64
        )
        eigenvalues = np.empty((query_count, ambient_dim), dtype=np.float64)
        ranks = np.empty(query_count, dtype=np.int64)
        deficient = np.empty(query_count, dtype=bool)
        for row in range(query_count):
            result = geometry.local_pca(
                library_array[neighborhoods.indices[row]],
                tangent_dim=tangent,
                relative_tolerance=tolerance,
                kth_distance=float(neighborhoods.distances[row, -1]),
            )
            means[row] = result.mean
            tangent_bases[row] = result.tangent_basis
            normal_bases[row] = result.normal_basis
            eigenvalues[row] = result.eigenvalues
            ranks[row] = result.numerical_rank
            deficient[row] = result.rank_deficient
        scale_entries.append(
            ScaleGeometryResult(
                k=k,
                neighbor_indices=neighborhoods.indices,
                neighbor_distances=neighborhoods.distances,
                kth_distance=neighborhoods.distances[:, -1],
                mean=means,
                tangent_basis=tangent_bases,
                normal_basis=normal_bases,
                eigenvalues=eigenvalues,
                numerical_rank=ranks,
                rank_deficient=deficient,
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

    retrieval_ms: np.ndarray | None = None
    pca_ms: np.ndarray | None = None
    timed_count = 0
    if time_queries:
        timed_count = min(timing_limit, query_count)
        retrieval_ms = np.zeros((scale_count, timed_count), dtype=np.float64)
        pca_ms = np.zeros((scale_count, timed_count), dtype=np.float64)
        for scale_index, k in enumerate(sorted_k):
            for row in range(timed_count):
                single_ids = [query_id_list[row]] if query_id_list is not None else None
                started = time.perf_counter()
                single = geometry.find_neighborhoods(
                    library_array,
                    query_array[row : row + 1],
                    k,
                    library_ids=library_ids,
                    query_ids=single_ids,
                    exclude_self=exclude_self,
                    index=index,
                )
                retrieved = time.perf_counter()
                geometry.local_pca(
                    library_array[single.indices[0]],
                    tangent_dim=tangent,
                    relative_tolerance=tolerance,
                    kth_distance=float(single.distances[0, -1]),
                )
                finished = time.perf_counter()
                retrieval_ms[scale_index, row] = (retrieved - started) * 1000.0
                pca_ms[scale_index, row] = (finished - retrieved) * 1000.0

    return QueryGeometryResult(
        k_values=sorted_k,
        tangent_dim=tangent,
        ambient_dim=ambient_dim,
        query_count=query_count,
        scales=tuple(scale_entries),
        tangent_cross_scale_degrees=tangent_cross,
        normal_cross_scale_degrees=normal_cross,
        direction_change_degrees=direction_change,
        retrieval_ms=retrieval_ms,
        local_pca_ms=pca_ms,
        timing_query_count=timed_count,
    )


def summarize_query_latency(result: QueryGeometryResult) -> dict[str, Any]:
    """Summarize per-query retrieval and local PCA timings in milliseconds."""
    if result.retrieval_ms is None or result.local_pca_ms is None:
        empty = {
            "per_query_scale_mean": None,
            "per_query_scale_median": None,
            "per_query_all_scales_mean": None,
            "per_query_all_scales_median": None,
            "total_s": 0.0,
        }
        return {
            "timed_query_count": 0,
            "scale_count": len(result.k_values),
            "retrieval_ms": dict(empty),
            "local_pca_ms": dict(empty),
        }

    def _summarize(matrix: np.ndarray) -> dict[str, Any]:
        if matrix.size == 0:
            return {
                "per_query_scale_mean": None,
                "per_query_scale_median": None,
                "per_query_all_scales_mean": None,
                "per_query_all_scales_median": None,
                "total_s": 0.0,
            }
        per_query_all = np.mean(matrix, axis=0)
        return {
            "per_query_scale_mean": float(np.mean(matrix)),
            "per_query_scale_median": float(np.median(matrix)),
            "per_query_all_scales_mean": float(np.mean(per_query_all)),
            "per_query_all_scales_median": float(np.median(per_query_all)),
            "total_s": float(np.sum(matrix) / 1000.0),
        }

    return {
        "timed_query_count": int(result.timing_query_count),
        "scale_count": len(result.k_values),
        "retrieval_ms": _summarize(result.retrieval_ms),
        "local_pca_ms": _summarize(result.local_pca_ms),
    }


# ---------------------------------------------------------------------------
# Reliability threshold calibration, classification and summaries
# ---------------------------------------------------------------------------


def calibrate_reliability_thresholds(
    query_geometry: QueryGeometryResult,
    *,
    reference_k: int,
    val_quantile: float = 0.95,
) -> dict[str, Any]:
    """Calibrate distance and direction-stability thresholds on validation."""
    quantile = float(val_quantile)
    if not np.isfinite(quantile) or quantile < 0.0 or quantile > 1.0:
        raise ValueError(
            f"val_quantile must be finite and in [0, 1], got {val_quantile!r}"
        )
    scale = query_geometry.scale(reference_k)
    kth = np.asarray(scale.kth_distance, dtype=np.float64)
    direction = np.asarray(query_geometry.direction_change_degrees, dtype=np.float64)
    if not np.all(np.isfinite(kth)):
        raise ValueError("validation kth distances contain non-finite values")
    if not np.all(np.isfinite(direction)):
        raise ValueError("validation direction changes contain non-finite values")
    max_kth = float(np.quantile(kth, quantile))
    max_direction = float(np.quantile(direction, quantile))

    per_scale: dict[str, Any] = {}
    for scale_index, entry in enumerate(query_geometry.scales):
        entry_kth = np.asarray(entry.kth_distance, dtype=np.float64)
        cross_values = query_geometry.tangent_cross_scale_degrees[:, scale_index, :]
        tangent_stability = np.max(cross_values, axis=-1)
        normal_summary: dict[str, Any] | None = None
        if query_geometry.normal_dim > 0:
            normal_values = query_geometry.normal_cross_scale_degrees[:, scale_index, :]
            if np.all(np.isfinite(normal_values)):
                normal_stability = np.max(normal_values, axis=-1)
                normal_summary = {
                    "median": float(np.median(normal_stability)),
                    "p90": float(np.quantile(normal_stability, 0.9)),
                    "max": float(np.max(normal_stability)),
                }
        per_scale[str(entry.k)] = {
            "k": int(entry.k),
            "kth_distance": {
                "min": float(np.min(entry_kth)),
                "median": float(np.median(entry_kth)),
                "p90": float(np.quantile(entry_kth, 0.9)),
                "max": float(np.max(entry_kth)),
                "quantile": (
                    max_kth
                    if int(entry.k) == int(reference_k)
                    else float(np.quantile(entry_kth, quantile))
                ),
            },
            "numerical_rank": {
                "min": int(np.min(entry.numerical_rank)),
                "median": float(np.median(entry.numerical_rank)),
                "max": int(np.max(entry.numerical_rank)),
            },
            "rank_deficient_fraction": float(np.mean(entry.rank_deficient)),
            "tangent_cross_scale_median": float(np.median(tangent_stability)),
            "tangent_cross_scale_p90": float(np.quantile(tangent_stability, 0.9)),
            "normal_cross_scale": normal_summary,
        }
    return {
        "split": "val",
        "n_queries": int(query_geometry.query_count),
        "val_quantile": quantile,
        "reference_k": int(reference_k),
        "max_kth_distance": max_kth,
        "max_direction_change_degrees": max_direction,
        "rank_required": int(query_geometry.tangent_dim),
        "ambient_dim": int(query_geometry.ambient_dim),
        "k_values": [int(k) for k in query_geometry.k_values],
        "calibration_source": "validation queries against train latent bank",
        "kth_distance_summary": {
            "min": float(np.min(kth)),
            "median": float(np.median(kth)),
            "p90": float(np.quantile(kth, 0.9)),
            "max": float(np.max(kth)),
            "quantile": max_kth,
        },
        "direction_change_summary": {
            "min": float(np.min(direction)),
            "median": float(np.median(direction)),
            "p90": float(np.quantile(direction, 0.9)),
            "max": float(np.max(direction)),
            "quantile": max_direction,
        },
        "per_scale": per_scale,
    }


def classify_queries(
    query_geometry: QueryGeometryResult,
    *,
    reference_k: int,
    tangent_dim: int,
    thresholds: dict[str, Any],
) -> geometry.ReliabilityReport:
    """Classify queries with the calibrated reliability thresholds."""
    scale = query_geometry.scale(reference_k)
    return geometry.assess_reliability(
        scale.numerical_rank,
        scale.kth_distance,
        ambient_dim=int(query_geometry.ambient_dim),
        tangent_dim=int(tangent_dim),
        direction_change_degrees=query_geometry.direction_change_degrees,
        rank_required=int(tangent_dim),
        max_kth_distance=float(thresholds["max_kth_distance"]),
        max_direction_change_degrees=float(thresholds["max_direction_change_degrees"]),
    )


def _empty_reason_counts() -> dict[str, int]:
    counts = {"ok": 0}
    for reason in geometry.RELIABILITY_REASONS[1:]:
        counts[reason] = 0
    return counts


def _summary_from_reasons(reasons: list[str]) -> dict[str, Any]:
    counts = _empty_reason_counts()
    for reason in reasons:
        key = str(reason) if reason else "ok"
        counts[key] = counts.get(key, 0) + 1
    total = len(reasons)
    if total:
        fractions = {key: float(value) / float(total) for key, value in counts.items()}
    else:
        fractions = {key: 0.0 for key in counts}
    reliable_count = counts.get("ok", 0)
    return {
        "count": int(total),
        "total": int(total),
        "reliable_count": int(reliable_count),
        "reliable_fraction": float(fractions.get("ok", 0.0)),
        "unreliable_count": int(total - reliable_count),
        "unreliable_fraction": float(1.0 - fractions.get("ok", 0.0)) if total else 0.0,
        "counts": counts,
        "fractions": fractions,
    }


def summarize_reliability(report: geometry.ReliabilityReport) -> dict[str, Any]:
    """JSON-friendly counts and proportions for a ReliabilityReport."""
    reasons = [str(reason) if reason else "" for reason in report.reason]
    summary = _summary_from_reasons(reasons)
    # Preserve the report's counts (identical by construction).
    summary["counts"] = {key: int(value) for key, value in report.counts.items()}
    total = summary["total"]
    summary["fractions"] = {
        key: (float(value) / float(total) if total else 0.0)
        for key, value in summary["counts"].items()
    }
    summary["reliable_count"] = int(np.sum(report.reliable))
    summary["reliable_fraction"] = summary["fractions"].get("ok", 0.0) if total else 0.0
    summary["unreliable_count"] = int(total - summary["reliable_count"])
    summary["unreliable_fraction"] = (
        float(summary["unreliable_count"]) / float(total) if total else 0.0
    )
    return summary


# ---------------------------------------------------------------------------
# Constructed unreliable query cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstructedCaseBatch:
    """A deterministic batch of constructed queries for one failure mode."""

    name: str
    target_reason: str
    scope: str
    library: np.ndarray | None
    queries: np.ndarray
    query_ids: np.ndarray
    construction: dict[str, Any]


def construct_case_queries(
    bank: LatentBank,
    val_latents: Any,
    val_ids: Any,
    *,
    k_values: Any,
    tangent_dim: int,
    max_kth_distance: float,
    seed: int = 0,
    n_far: int = 4,
) -> list[ConstructedCaseBatch]:
    """Construct deterministic far, rank-deficient and unstable query cases.

    ``far`` queries are shifted outside the training bank's bounding radius by
    more than the calibrated distance threshold and are evaluated against the
    real bank.  ``rank_deficient`` and ``unstable`` are explicit local synthetic
    probe libraries (centered on the same neighborhood scales and calibrated
    distance threshold) evaluated through the identical local-PCA and
    reliability pipeline.  No class labels are used anywhere.
    """
    if not isinstance(bank, LatentBank):
        raise TypeError("bank must be a LatentBank")
    sorted_k = _parse_k_values(k_values)
    ambient_dim = bank.dim
    if isinstance(tangent_dim, bool) or not isinstance(tangent_dim, (int, np.integer)):
        raise TypeError("tangent_dim must be an integer")
    tangent = int(tangent_dim)
    if tangent < 1 or tangent >= ambient_dim:
        raise ValueError(
            f"construct_case_queries requires 1 <= tangent_dim < {ambient_dim}, "
            f"got {tangent}"
        )
    threshold = float(max_kth_distance)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError(
            f"max_kth_distance must be finite and non-negative, got {max_kth_distance!r}"
        )
    if isinstance(n_far, bool) or not isinstance(n_far, (int, np.integer)):
        raise TypeError("n_far must be a non-negative integer")
    far_count = int(n_far)
    if far_count < 0:
        raise ValueError(f"n_far must be non-negative, got {n_far}")
    k_max = sorted_k[-1]
    k_min = sorted_k[0]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed) % (2**32), 201]))
    batches: list[ConstructedCaseBatch] = []

    if far_count > 0:
        mean = np.mean(bank.points, axis=0)
        radius = float(np.max(np.linalg.norm(bank.points - mean, axis=1)))
        shift = radius + threshold + 1.0
        directions = rng.normal(size=(far_count, ambient_dim))
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        directions = directions / norms
        far_queries = mean[None, :] + directions * shift
        far_ids = -1 - np.arange(far_count, dtype=np.int64)
        batches.append(
            ConstructedCaseBatch(
                name="far",
                target_reason="too_far",
                scope="real_bank",
                library=None,
                queries=np.ascontiguousarray(far_queries, dtype=np.float64),
                query_ids=far_ids,
                construction={
                    "description": (
                        "queries placed beyond bank centroid radius plus "
                        "calibrated distance threshold"
                    ),
                    "bank_radius": radius,
                    "shift": shift,
                    "max_kth_distance": threshold,
                    "query_count": far_count,
                },
            )
        )

    if tangent == 1:
        rank_library = np.zeros((k_max, ambient_dim), dtype=np.float64)
        rank_queries = np.zeros((2, ambient_dim), dtype=np.float64)
        rank_queries[1, 0] = 0.5
        rank_construction = {
            "description": "identical probe points (numerical rank 0 < 1)",
            "query_count": 2,
            "library_size": k_max,
        }
    else:
        direction = np.zeros(ambient_dim, dtype=np.float64)
        direction[0] = 1.0
        positions = np.linspace(0.5, 1.5, k_max)
        rank_library = positions[:, None] * direction[None, :]
        rank_queries = np.zeros((2, ambient_dim), dtype=np.float64)
        rank_queries[1] = 2.0 * direction
        rank_construction = {
            "description": (f"collinear probe points (numerical rank 1 < {tangent})"),
            "query_count": 2,
            "library_size": k_max,
        }
    batches.append(
        ConstructedCaseBatch(
            name="rank_deficient",
            target_reason="rank_deficient",
            scope="synthetic_probe",
            library=np.ascontiguousarray(rank_library, dtype=np.float64),
            queries=np.ascontiguousarray(rank_queries, dtype=np.float64),
            query_ids=-101 - np.arange(2, dtype=np.int64),
            construction=rank_construction,
        )
    )

    n2_min = max(tangent + 1, 2)
    n1_pref = max(k_min, tangent + 1)
    n1 = min(n1_pref, k_max - n2_min)
    if n1 < 1:
        n1 = max(1, k_max // 2)
    n2 = k_max - n1
    if n2 < 1:
        n1 = k_max - 1
        n2 = 1
    basis_one = np.eye(ambient_dim, dtype=np.float64)[:, :tangent]
    basis_two = np.eye(ambient_dim, dtype=np.float64)[:, ambient_dim - tangent :]
    offset = 0.5 * threshold if threshold > 0.0 else 1e-3
    r2 = offset
    r1 = 0.5 * r2
    coeff_one = rng.normal(size=(n1, tangent))
    coeff_one /= np.maximum(np.linalg.norm(coeff_one, axis=1, keepdims=True), 1e-12)
    coeff_two = rng.normal(size=(n2, tangent))
    coeff_two /= np.maximum(np.linalg.norm(coeff_two, axis=1, keepdims=True), 1e-12)
    probe_one = (coeff_one * r1) @ basis_one.T
    probe_two = (coeff_two * r2) @ basis_two.T
    unstable_library = np.concatenate([probe_one, probe_two], axis=0)
    unstable_queries = np.zeros((2, ambient_dim), dtype=np.float64)
    unit = np.zeros(ambient_dim, dtype=np.float64)
    unit[0] = 1.0
    unstable_queries[1] = 0.05 * r1 * unit
    batches.append(
        ConstructedCaseBatch(
            name="unstable",
            target_reason="unstable",
            scope="synthetic_probe",
            library=np.ascontiguousarray(unstable_library, dtype=np.float64),
            queries=np.ascontiguousarray(unstable_queries, dtype=np.float64),
            query_ids=-201 - np.arange(2, dtype=np.int64),
            construction={
                "description": (
                    "two rotated tangent planes at increasing radii so the "
                    "small-k and reference-k principal subspaces disagree"
                ),
                "query_count": 2,
                "library_size": int(k_max),
                "n_small_k": int(n1),
                "n_large_k": int(n2),
                "small_radius": float(r1),
                "large_radius": float(r2),
                "max_kth_distance": threshold,
            },
        )
    )
    return batches


# ---------------------------------------------------------------------------
# Full latent-geometry diagnosis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExampleQuery:
    """One example query point with its retrieved training neighbors."""

    name: str
    source: str
    target: str | None
    query_index: int
    query_id: int
    point: np.ndarray
    reason: str
    reliable: bool
    kth_distance: float
    direction_change_degrees: float
    numerical_rank: int
    neighbor_indices: np.ndarray
    neighbor_distances: np.ndarray
    neighbor_ids: np.ndarray
    neighbor_points: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "target": self.target,
            "query_index": int(self.query_index),
            "query_id": int(self.query_id),
            "point": [float(value) for value in self.point],
            "reason": self.reason,
            "reliable": bool(self.reliable),
            "kth_distance": float(self.kth_distance),
            "direction_change_degrees": float(self.direction_change_degrees),
            "numerical_rank": int(self.numerical_rank),
            "neighbor_indices": [int(v) for v in self.neighbor_indices],
            "neighbor_ids": [int(v) for v in self.neighbor_ids],
            "neighbor_distances": [float(v) for v in self.neighbor_distances],
            "neighbor_points": [
                [float(value) for value in row] for row in self.neighbor_points
            ],
        }


@dataclass(frozen=True)
class LatentGeometryResult:
    """Complete deterministic result of latent-geometry diagnostics."""

    status: str
    reason: str
    twonn: TwoNNResult
    ambient_dim: int
    d_est: float | None
    d_used: int | None
    rounding_rule: str
    relative_codimension: float | None
    relative_codimension_est: float | None
    evaluation_tangent_dim: int
    k_values: tuple[int, ...]
    reference_k: int
    relative_tolerance: float
    val_quantile: float
    thresholds: dict[str, Any]
    val_geometry: QueryGeometryResult
    val_reliability: geometry.ReliabilityReport
    val_rows: list[dict[str, Any]]
    constructed_cases: list[dict[str, Any]]
    constructed_rows: list[dict[str, Any]]
    reliability: dict[str, Any]
    examples: list[ExampleQuery]
    self_exclusion: dict[str, Any]
    timings: dict[str, Any]
    bank_bytes: int
    index_bytes: int
    multiscale_rows: list[dict[str, Any]]
    query_rows: list[dict[str, Any]]


def _quantile_stats(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(array)),
        "p25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.9)),
        "max": float(np.max(array)),
    }


def _select_example_indices(
    val_rows: list[dict[str, Any]], n_examples: int
) -> list[int]:
    priority = ["", "rank_deficient", "too_far", "unstable", "no_normal_space"]
    chosen: list[int] = []
    for reason in priority:
        for index, row in enumerate(val_rows):
            if row["reason"] == reason and index not in chosen:
                chosen.append(index)
                break
        if len(chosen) >= n_examples:
            break
    if len(chosen) < n_examples:
        remaining = [i for i in range(len(val_rows)) if i not in chosen]
        while remaining and len(chosen) < n_examples:
            positions = np.linspace(
                0, len(remaining) - 1, num=len(remaining), dtype=int
            )
            picked = False
            for position in positions:
                candidate = remaining[int(position)]
                if candidate not in chosen:
                    chosen.append(candidate)
                    picked = True
                    break
            if not picked:
                break
            remaining = [i for i in remaining if i not in chosen]
    return chosen[: min(n_examples, len(val_rows))]


def diagnose_latent_geometry(
    bank: LatentBank,
    val_latents: Any,
    val_ids: Any,
    *,
    k_values: Any,
    reference_k: int | None = None,
    rounding_rule: str = "round",
    val_quantile: float = 0.95,
    relative_tolerance: float = 1e-6,
    twonn_bootstrap: int = 200,
    seed: int = 0,
    n_example_neighbors: int = 5,
    n_examples: int = 4,
    timing_max_queries: int = 64,
    n_far_cases: int = 4,
    index_bytes: int | None = None,
) -> LatentGeometryResult:
    """Run TwoNN, multi-scale local PCA, calibration, cases and examples."""
    if not isinstance(bank, LatentBank):
        raise TypeError("bank must be a LatentBank")
    val_array = _as_matrix(val_latents, "val_latents")
    if val_array.shape[1] != bank.dim:
        raise ValueError(
            f"validation latent dimension {val_array.shape[1]} does not match "
            f"bank dimension {bank.dim}"
        )
    raw_val_ids = np.asarray(val_ids)
    if raw_val_ids.ndim != 1 or len(raw_val_ids) != val_array.shape[0]:
        raise ValueError(
            f"val_ids must be 1-D with length {val_array.shape[0]}, got "
            f"{raw_val_ids.shape}"
        )
    if not np.issubdtype(raw_val_ids.dtype, np.integer):
        raise ValueError(f"val_ids must be integers, got {raw_val_ids.dtype}")
    val_id_array = np.ascontiguousarray(raw_val_ids, dtype=np.int64)
    if len(np.unique(val_id_array)) != len(val_id_array):
        raise ValueError("validation query IDs must be unique")
    overlap = np.intersect1d(bank.ids, val_id_array, assume_unique=True)
    if overlap.size:
        raise ValueError(
            f"validation query IDs overlap the training bank ({overlap.size} IDs)"
        )

    sorted_k = _parse_k_values(k_values)
    if reference_k is None:
        reference = sorted_k[-1]
    else:
        if isinstance(reference_k, bool) or not isinstance(
            reference_k, (int, np.integer)
        ):
            raise TypeError("reference_k must be an integer")
        reference = int(reference_k)
    if reference not in sorted_k:
        raise ValueError(f"reference_k={reference} must be one of k_values={sorted_k}")
    if len(bank) < sorted_k[-1] + 1:
        raise ValueError(
            f"latent bank has {len(bank)} samples; need at least "
            f"max(k_values)+1={sorted_k[-1] + 1} for self-exclusion checks"
        )
    if isinstance(n_example_neighbors, bool) or not isinstance(
        n_example_neighbors, (int, np.integer)
    ):
        raise TypeError("n_example_neighbors must be an integer")
    example_neighbors = int(n_example_neighbors)
    if example_neighbors < 1 or example_neighbors > len(bank):
        raise ValueError(
            f"n_example_neighbors must be in [1, {len(bank)}], got "
            f"{n_example_neighbors}"
        )
    if isinstance(n_examples, bool) or not isinstance(n_examples, (int, np.integer)):
        raise TypeError("n_examples must be an integer")
    example_count = int(n_examples)
    if example_count < 1:
        raise ValueError(f"n_examples must be positive, got {n_examples}")
    if isinstance(timing_max_queries, bool) or not isinstance(
        timing_max_queries, (int, np.integer)
    ):
        raise TypeError("timing_max_queries must be an integer")
    if int(timing_max_queries) < 0:
        raise ValueError("timing_max_queries must be non-negative")

    started_total = time.perf_counter()
    twonn_started = time.perf_counter()
    twonn = estimate_twonn(
        bank.points,
        rounding_rule=rounding_rule,
        bootstrap=twonn_bootstrap,
        seed=seed,
    )
    twonn_s = time.perf_counter() - twonn_started
    status = twonn.status
    reason = twonn.reason
    ambient_dim = bank.dim
    evaluation_tangent_dim = (
        int(twonn.d_used)
        if status == "ok" and twonn.d_used is not None
        else ambient_dim
    )

    multiscale_started = time.perf_counter()
    val_geometry = evaluate_multiscale_query_geometry(
        bank.points,
        val_array,
        sorted_k,
        tangent_dim=evaluation_tangent_dim,
        library_ids=bank.ids,
        query_ids=val_id_array.tolist(),
        exclude_self=True,
        relative_tolerance=relative_tolerance,
        index=bank.index,
        time_queries=True,
        timing_max_queries=int(timing_max_queries),
    )
    multiscale_val_s = time.perf_counter() - multiscale_started

    calibration_started = time.perf_counter()
    thresholds = calibrate_reliability_thresholds(
        val_geometry,
        reference_k=reference,
        val_quantile=val_quantile,
    )
    calibration_s = time.perf_counter() - calibration_started

    val_report = classify_queries(
        val_geometry,
        reference_k=reference,
        tangent_dim=evaluation_tangent_dim,
        thresholds=thresholds,
    )
    ref_scale = val_geometry.scale(reference)
    max_kth = float(thresholds["max_kth_distance"])
    max_direction = float(thresholds["max_direction_change_degrees"])
    val_rows: list[dict[str, Any]] = []
    for row_index in range(val_geometry.query_count):
        val_rows.append(
            {
                "case_set": "validation",
                "target": "",
                "scope": "val",
                "query_index": int(row_index),
                "query_id": int(val_id_array[row_index]),
                "reliable": bool(val_report.reliable[row_index]),
                "reason": str(val_report.reason[row_index]),
                "kth_distance": float(ref_scale.kth_distance[row_index]),
                "max_kth_distance": max_kth,
                "direction_change_degrees": float(
                    val_geometry.direction_change_degrees[row_index]
                ),
                "max_direction_change_degrees": max_direction,
                "numerical_rank": int(ref_scale.numerical_rank[row_index]),
                "tangent_dim": int(evaluation_tangent_dim),
                "ambient_dim": int(ambient_dim),
            }
        )

    constructed_rows: list[dict[str, Any]] = []
    constructed_cases: list[dict[str, Any]] = []
    constructed_started = time.perf_counter()
    if status == "ok":
        batches = construct_case_queries(
            bank,
            val_array,
            val_id_array,
            k_values=sorted_k,
            tangent_dim=evaluation_tangent_dim,
            max_kth_distance=max_kth,
            seed=seed,
            n_far=int(n_far_cases),
        )
        for batch in batches:
            library = bank.points if batch.library is None else batch.library
            batch_index = bank.index if batch.library is None else None
            batch_geometry = evaluate_multiscale_query_geometry(
                library,
                batch.queries,
                sorted_k,
                tangent_dim=evaluation_tangent_dim,
                relative_tolerance=relative_tolerance,
                index=batch_index,
                time_queries=False,
            )
            batch_report = classify_queries(
                batch_geometry,
                reference_k=reference,
                tangent_dim=evaluation_tangent_dim,
                thresholds=thresholds,
            )
            batch_ref_scale = batch_geometry.scale(reference)
            for row_index in range(batch_geometry.query_count):
                constructed_rows.append(
                    {
                        "case_set": "constructed",
                        "target": batch.name,
                        "scope": batch.scope,
                        "query_index": int(row_index),
                        "query_id": int(batch.query_ids[row_index]),
                        "reliable": bool(batch_report.reliable[row_index]),
                        "reason": str(batch_report.reason[row_index]),
                        "kth_distance": float(batch_ref_scale.kth_distance[row_index]),
                        "max_kth_distance": max_kth,
                        "direction_change_degrees": float(
                            batch_geometry.direction_change_degrees[row_index]
                        ),
                        "max_direction_change_degrees": max_direction,
                        "numerical_rank": int(
                            batch_ref_scale.numerical_rank[row_index]
                        ),
                        "tangent_dim": int(evaluation_tangent_dim),
                        "ambient_dim": int(ambient_dim),
                    }
                )
            constructed_cases.append(
                {
                    "name": batch.name,
                    "target_reason": batch.target_reason,
                    "scope": batch.scope,
                    "query_count": int(batch_geometry.query_count),
                    "query_ids": [int(v) for v in batch.query_ids],
                    "reasons": [str(v) for v in batch_report.reason],
                    "reliable": [bool(v) for v in batch_report.reliable],
                    "counts": dict(batch_report.counts),
                    "construction": dict(batch.construction),
                }
            )
    constructed_s = time.perf_counter() - constructed_started

    validation_summary = summarize_reliability(val_report)
    if status == "ok":
        constructed_summary = _summary_from_reasons(
            [str(row["reason"]) for row in constructed_rows]
        )
        by_target: dict[str, Any] = {}
        for target in ("far", "rank_deficient", "unstable"):
            target_rows = [row for row in constructed_rows if row["target"] == target]
            if target_rows or any(case["name"] == target for case in constructed_cases):
                target_summary = _summary_from_reasons(
                    [str(row["reason"]) for row in target_rows]
                )
                target_summary["target_reason"] = {
                    "far": "too_far",
                    "rank_deficient": "rank_deficient",
                    "unstable": "unstable",
                }[target]
                by_target[target] = target_summary
        constructed_summary["by_target"] = by_target
        constructed_summary["not_evaluable"] = False
        constructed_summary["reason"] = ""
    else:
        constructed_summary = {
            **_summary_from_reasons([]),
            "by_target": {},
            "not_evaluable": True,
            "reason": reason,
        }
    reliability = {
        "geometry_status": status,
        "reason": reason,
        "not_evaluable": bool(status != "ok"),
        "not_evaluable_reason": reason if status != "ok" else "",
        "tangent_dim": int(evaluation_tangent_dim),
        "ambient_dim": int(ambient_dim),
        "thresholds": thresholds,
        "validation": validation_summary,
        "constructed": constructed_summary,
    }

    examples_started = time.perf_counter()
    example_indices = _select_example_indices(val_rows, example_count)
    examples: list[ExampleQuery] = []
    for index in example_indices:
        row = val_rows[index]
        point = val_array[index]
        neighborhood = bank.query(
            point[None, :],
            example_neighbors,
            query_ids=np.array([val_id_array[index]], dtype=np.int64),
            exclude_self=True,
        )
        neighbor_indices = neighborhood.indices[0].copy()
        examples.append(
            ExampleQuery(
                name=f"val_{index}",
                source="validation",
                target=None,
                query_index=int(index),
                query_id=int(val_id_array[index]),
                point=np.ascontiguousarray(point),
                reason=str(row["reason"]),
                reliable=bool(row["reliable"]),
                kth_distance=float(row["kth_distance"]),
                direction_change_degrees=float(row["direction_change_degrees"]),
                numerical_rank=int(row["numerical_rank"]),
                neighbor_indices=neighbor_indices,
                neighbor_distances=neighborhood.distances[0].copy(),
                neighbor_ids=bank.ids[neighbor_indices].copy(),
                neighbor_points=bank.points[neighbor_indices].copy(),
            )
        )
    examples_s = time.perf_counter() - examples_started

    self_started = time.perf_counter()
    check_count = min(3, len(bank))
    check_queries = bank.points[:check_count]
    check_ids = bank.ids[:check_count]
    check_neighborhoods = bank.query(
        check_queries,
        reference,
        query_ids=check_ids,
        exclude_self=True,
    )
    own_present = False
    for row_index in range(check_count):
        neighbor_ids = bank.ids[check_neighborhoods.indices[row_index]]
        if int(check_ids[row_index]) in neighbor_ids.tolist():
            own_present = True
    self_exclusion = {
        "ok": bool(not own_present),
        "checked_queries": int(check_count),
        "k": int(reference),
        "exclude_self_by_sample_id": True,
        "duplicate_coordinates_preserved": True,
    }
    self_exclusion_s = time.perf_counter() - self_started

    multiscale_rows: list[dict[str, Any]] = []
    for scale_index, scale in enumerate(val_geometry.scales):
        kth_stats = _quantile_stats(scale.kth_distance)
        ranks = np.asarray(scale.numerical_rank, dtype=np.float64)
        tangent_stability = np.max(
            val_geometry.tangent_cross_scale_degrees[:, scale_index, :], axis=-1
        )
        normal_median: float | None = None
        normal_p90: float | None = None
        if val_geometry.normal_dim > 0:
            normal_values = val_geometry.normal_cross_scale_degrees[:, scale_index, :]
            if np.all(np.isfinite(normal_values)):
                normal_stability = np.max(normal_values, axis=-1)
                normal_median = float(np.median(normal_stability))
                normal_p90 = float(np.quantile(normal_stability, 0.9))
        multiscale_rows.append(
            {
                "split": "val",
                "k": int(scale.k),
                "n_queries": int(val_geometry.query_count),
                "kth_distance_min": kth_stats["min"],
                "kth_distance_p25": kth_stats["p25"],
                "kth_distance_median": kth_stats["median"],
                "kth_distance_p90": kth_stats["p90"],
                "kth_distance_max": kth_stats["max"],
                "numerical_rank_min": int(np.min(ranks)),
                "numerical_rank_median": float(np.median(ranks)),
                "numerical_rank_max": int(np.max(ranks)),
                "rank_deficient_count": int(np.sum(scale.rank_deficient)),
                "rank_deficient_fraction": float(np.mean(scale.rank_deficient)),
                "tangent_cross_scale_median_degrees": float(
                    np.median(tangent_stability)
                ),
                "tangent_cross_scale_p90_degrees": float(
                    np.quantile(tangent_stability, 0.9)
                ),
                "normal_cross_scale_median_degrees": normal_median,
                "normal_cross_scale_p90_degrees": normal_p90,
                "is_reference_k": bool(int(scale.k) == reference),
                "tangent_dim": int(evaluation_tangent_dim),
                "ambient_dim": int(ambient_dim),
                "relative_tolerance": float(relative_tolerance),
            }
        )

    query_rows = val_rows + constructed_rows
    if index_bytes is None:
        resolved_index_bytes = len(bank.serialized_index())
    else:
        resolved_index_bytes = int(index_bytes)
    timings = {
        "twonn_s": float(twonn_s),
        "multiscale_val_s": float(multiscale_val_s),
        "calibration_s": float(calibration_s),
        "constructed_s": float(constructed_s),
        "examples_s": float(examples_s),
        "self_exclusion_s": float(self_exclusion_s),
        "query_latency": summarize_query_latency(val_geometry),
        "diagnose_total_s": float(time.perf_counter() - started_total),
    }
    return LatentGeometryResult(
        status=status,
        reason=reason,
        twonn=twonn,
        ambient_dim=int(ambient_dim),
        d_est=twonn.d_est,
        d_used=twonn.d_used,
        rounding_rule=rounding_rule,
        relative_codimension=twonn.relative_codimension,
        relative_codimension_est=twonn.relative_codimension_est,
        evaluation_tangent_dim=int(evaluation_tangent_dim),
        k_values=sorted_k,
        reference_k=int(reference),
        relative_tolerance=float(relative_tolerance),
        val_quantile=float(val_quantile),
        thresholds=thresholds,
        val_geometry=val_geometry,
        val_reliability=val_report,
        val_rows=val_rows,
        constructed_cases=constructed_cases,
        constructed_rows=constructed_rows,
        reliability=reliability,
        examples=examples,
        self_exclusion=self_exclusion,
        timings=timings,
        bank_bytes=int(bank.bank_bytes),
        index_bytes=int(resolved_index_bytes),
        multiscale_rows=multiscale_rows,
        query_rows=query_rows,
    )


# ---------------------------------------------------------------------------
# Geometry run IDs, lookup helpers and example rendering
# ---------------------------------------------------------------------------


def make_geometry_id(
    dataset: str, latent_dim: int, seed: int, config: dict[str, Any]
) -> str:
    """Stable geometry run ID bound to codec binding and geometry config.

    The directory name is ``geo_<dataset>_D<D>_seed<seed>_<hash12>``.  The hash
    covers the codec ID/weights hash, normalization ID, split ID and all
    geometry/neighborhood settings in ``config`` while omitting volatile paths
    (``codec_dir``) and the output tree location so reruns with the same codec
    and configuration reproduce the same ID.
    """
    payload = {
        str(key): value
        for key, value in dict(config).items()
        if key not in {"geometry_id", "codec_dir"}
    }
    payload["dataset"] = str(dataset).lower()
    payload["latent_dim"] = int(latent_dim)
    payload["seed"] = int(seed)
    digest = config_hash(payload, length=12)
    return f"geo_{str(dataset).lower()}_D{int(latent_dim)}_seed{int(seed)}_{digest}"


def find_geometry_runs(
    layout: Any,
    dataset: str,
    latent_dim: int,
    seed: int,
    *,
    codec_id: str | None = None,
    normalization_id: str | None = None,
    split_id: str | None = None,
    geometry_id: str | None = None,
    completed_only: bool = True,
) -> list[Path]:
    """Find completed geometry runs matching codec/split/ID filters.

    Successful and intentionally ``not_evaluable`` geometry runs are returned
    by default; failed or incomplete directories are skipped.
    """
    root = (
        Path(layout.root)
        / "geometry"
        / str(dataset).lower()
        / f"D_{int(latent_dim)}"
        / f"seed_{int(seed)}"
    )
    if geometry_id is not None:
        candidate = root / str(geometry_id)
        candidates = [candidate] if candidate.is_dir() else []
    elif root.is_dir():
        candidates = sorted(path for path in root.iterdir() if path.is_dir())
    else:
        candidates = []
    matches: list[Path] = []
    for candidate in candidates:
        manifest_path = candidate / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - corrupt manifests are skipped
            manifest = None
        if not isinstance(manifest, dict):
            continue
        status = manifest.get("status")
        if completed_only and status not in {"ok", "not_evaluable"}:
            continue
        if codec_id is not None and manifest.get("codec_id") != str(codec_id):
            continue
        if normalization_id is not None and manifest.get("normalization_id") != str(
            normalization_id
        ):
            continue
        if split_id is not None and manifest.get("split_id") != str(split_id):
            continue
        matches.append(candidate)
    return matches


def resolve_geometry_dir(
    layout: Any,
    dataset: str,
    latent_dim: int,
    seed: int,
    *,
    codec_id: str | None = None,
    normalization_id: str | None = None,
    split_id: str | None = None,
    geometry_id: str | None = None,
) -> Path:
    """Return the single geometry run directory matching the filters."""
    matches = find_geometry_runs(
        layout,
        dataset,
        latent_dim,
        seed,
        codec_id=codec_id,
        normalization_id=normalization_id,
        split_id=split_id,
        geometry_id=geometry_id,
    )
    if not matches:
        raise FileNotFoundError(
            "no completed geometry run found for "
            f"dataset={dataset!r}, D={latent_dim}, seed={seed}, "
            f"codec_id={codec_id!r}, normalization_id={normalization_id!r}, "
            f"split_id={split_id!r}, geometry_id={geometry_id!r}"
        )
    if len(matches) > 1:
        names = ", ".join(path.name for path in matches)
        raise ValueError(
            f"multiple geometry runs match the filters ({names}); pass geometry_id"
        )
    return matches[0]


def load_geometry_diagnostics(directory: Path | str) -> dict[str, Any]:
    """Load and verify a completed geometry run for downstream tickets."""
    run_dir = Path(directory)
    if not run_dir.is_dir():
        raise LatentGeometryError(f"geometry run directory does not exist: {run_dir}")
    report = verify_run(run_dir)
    if not report["ok"]:
        problems = "; ".join(
            f"{item.get('kind')}:{item.get('path') or item.get('file') or item.get('artifact_id')}"
            for item in report.get("problems", [])
        )
        raise LatentGeometryError(
            f"geometry run verification failed for {run_dir}: {problems}"
        )
    manifest_path = run_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise LatentGeometryError(
            f"corrupt geometry manifest in {run_dir}: {exc}"
        ) from exc
    status = manifest.get("status")
    if status not in {"ok", "not_evaluable"}:
        raise LatentGeometryError(
            f"geometry run {run_dir} has non-completed status {status!r}: "
            f"{manifest.get('reason', '')}"
        )
    config_doc = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    geometry_doc = json.loads((run_dir / "geometry.json").read_text(encoding="utf-8"))
    thresholds_doc = json.loads(
        (run_dir / "thresholds.json").read_text(encoding="utf-8")
    )
    reliability_doc = json.loads(
        (run_dir / "reliability.json").read_text(encoding="utf-8")
    )
    geometry_id = manifest.get("geometry_id")
    if geometry_id and geometry_id != run_dir.name:
        raise LatentGeometryError(
            f"geometry_id mismatch in {run_dir}: manifest={geometry_id} "
            f"directory={run_dir.name}"
        )
    return {
        "run_dir": str(run_dir),
        "geometry_id": geometry_id,
        "manifest": manifest,
        "config": config_doc,
        "geometry": geometry_doc,
        "thresholds": thresholds_doc,
        "reliability": reliability_doc,
    }


def render_examples_png(
    result: LatentGeometryResult,
    bank: LatentBank,
    path: Path | str,
    *,
    max_bank_points: int = 1500,
) -> Path:
    """Render example queries and their training neighbors to a PNG."""
    import os
    import tempfile

    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "image_generation_mplconfig"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    points = bank.points
    count = len(points)
    if count > int(max_bank_points):
        indices = np.linspace(0, count - 1, num=int(max_bank_points)).astype(int)
        subset = points[indices]
    else:
        subset = points
    mean = points.mean(axis=0)
    centered = subset - mean
    if bank.dim == 1:
        projection = np.stack(
            [centered[:, 0], np.zeros(centered.shape[0], dtype=np.float64)], axis=1
        )
        projecting = lambda array: np.stack(
            [(array - mean)[:, 0], np.zeros(len(array), dtype=np.float64)], axis=1
        )
    else:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        components = vt[: min(2, vt.shape[0])].T
        if components.shape[1] < 2:
            components = np.concatenate(
                [
                    components,
                    np.zeros((bank.dim, 2 - components.shape[1]), dtype=np.float64),
                ],
                axis=1,
            )
        projection = centered @ components
        projecting = lambda array: (
            (np.asarray(array, dtype=np.float64) - mean) @ components
        )

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    left, right = axes
    left.scatter(
        projection[:, 0],
        projection[:, 1],
        s=6,
        color="lightgray",
        label="train bank",
        zorder=1,
    )
    colors = plt.get_cmap("tab10")
    for index, example in enumerate(result.examples):
        color = colors(index % 10)
        neighbor_proj = projecting(example.neighbor_points)
        query_proj = projecting(example.point[None, :])[0]
        for neighbor_point in neighbor_proj:
            left.plot(
                [query_proj[0], neighbor_point[0]],
                [query_proj[1], neighbor_point[1]],
                color=color,
                linewidth=0.8,
                alpha=0.7,
                zorder=2,
            )
        left.scatter(
            neighbor_proj[:, 0],
            neighbor_proj[:, 1],
            s=28,
            marker="o",
            facecolors="none",
            edgecolors=color,
            zorder=3,
        )
        left.scatter(
            [query_proj[0]],
            [query_proj[1]],
            s=80,
            marker="*",
            color=color,
            edgecolors="black",
            linewidths=0.4,
            zorder=4,
            label=f"{example.name} ({example.reason or 'ok'})",
        )
        ranks = np.arange(1, len(example.neighbor_distances) + 1)
        right.plot(
            ranks,
            example.neighbor_distances,
            marker="o",
            color=color,
            label=example.name,
        )
    left.set_xlabel("latent principal component 1")
    left.set_ylabel("latent principal component 2")
    left.set_title("Example queries and retrieved training neighbors")
    left.grid(True, alpha=0.25)
    left.legend(fontsize=7, loc="best")
    right.set_xlabel("neighbor rank")
    right.set_ylabel("Euclidean distance")
    right.set_title("Neighbor distance profile")
    right.grid(True, alpha=0.25)
    if result.thresholds.get("max_kth_distance") is not None:
        right.axhline(
            float(result.thresholds["max_kth_distance"]),
            color="black",
            linestyle="--",
            linewidth=0.9,
            label="kth distance threshold",
        )
    right.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(target, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return target


__all__ = [
    "LATENT_BANK_FILENAME",
    "LATENT_IDS_FILENAME",
    "LATENT_INDEX_FILENAME",
    "BankStorage",
    "CodecLatentArtifacts",
    "ConstructedCaseBatch",
    "ExampleQuery",
    "LatentBank",
    "LatentGeometryError",
    "LatentGeometryResult",
    "QueryGeometryResult",
    "ScaleGeometryResult",
    "TwoNNResult",
    "build_latent_bank_from_artifacts",
    "calibrate_reliability_thresholds",
    "classify_queries",
    "construct_case_queries",
    "deterministic_subset_indices",
    "diagnose_latent_geometry",
    "estimate_twonn",
    "evaluate_multiscale_query_geometry",
    "find_geometry_runs",
    "load_codec_latent_artifacts",
    "load_geometry_diagnostics",
    "make_geometry_id",
    "render_examples_png",
    "resolve_geometry_dir",
    "select_validation_queries",
    "summarize_query_latency",
    "summarize_reliability",
    "validate_training_bank",
]
