"""Deterministic MNIST/CIFAR-10 loading and train/val/test splits.

Sample IDs use the original dataset index.  Train/val IDs are official train
indices (0..N_train-1); test IDs are offset by ``N_train`` because train/val
and test come from separate official files, so IDs are unique across all three
splits.  ``source_indices`` (or ``sample_id - id_offset``) recover the index
inside the corresponding official file.

Images are returned as ``float32`` arrays in ``[0, 1]`` with layout
``(N, C, H, W)``: ``(N, 1, 28, 28)`` for MNIST and ``(N, 3, 32, 32)`` for
CIFAR-10.  The official training split is deterministically divided 90/10 into
train/val with ``split_seed`` (default 1224); the official test split is kept
for final evaluation only.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import pickle
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .common import sha256_file

SPLIT_SEED = 1224
VAL_FRACTION = 0.1
DEFAULT_DATA_ROOT = Path(
    os.environ.get("IMAGE_GENERATION_DATA_ROOT", "/nfsshare/home/taotang/data")
)
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte",
    "train_labels": "train-labels-idx1-ubyte",
    "test_images": "t10k-images-idx3-ubyte",
    "test_labels": "t10k-labels-idx1-ubyte",
}


class DatasetError(ValueError):
    """Raised when a dataset file is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class RawDataset:
    """An official train/test dataset before the deterministic split."""

    dataset: str
    train_images: np.ndarray  # float32 (N_train, C, H, W) in [0, 1]
    train_labels: np.ndarray  # int64 (N_train,)
    test_images: np.ndarray  # float32 (N_test, C, H, W) in [0, 1]
    test_labels: np.ndarray  # int64 (N_test,)
    num_classes: int
    image_shape: tuple[int, int, int]
    source_info: dict[str, Any]


@dataclass(frozen=True)
class ImageSplit:
    """One split with traceable sample IDs and original-file indices."""

    name: str
    dataset: str
    images: np.ndarray  # float32 (N, C, H, W)
    labels: np.ndarray  # int64 (N,)
    sample_ids: np.ndarray  # int64 (N,)
    source_indices: np.ndarray  # int64 (N,)
    id_offset: int
    split_id: str


@dataclass(frozen=True)
class DatasetSplit:
    """Official train/val/test split with deterministic subsetting metadata."""

    dataset: str
    train: ImageSplit
    val: ImageSplit
    test: ImageSplit
    split_id: str
    split_seed: int
    val_fraction: float
    num_classes: int
    image_shape: tuple[int, int, int]
    max_samples: dict[str, int | None]
    source_info: dict[str, Any]

    def metadata(self) -> dict[str, Any]:
        """JSON-serializable split description including every sample ID."""
        splits: dict[str, Any] = {}
        for part in (self.train, self.val, self.test):
            ids = part.sample_ids.astype("<i8", copy=False)
            counts = np.bincount(part.labels, minlength=self.num_classes)
            splits[part.name] = {
                "count": len(part.sample_ids),
                "id_offset": int(part.id_offset),
                "ids": part.sample_ids.tolist(),
                "ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
                "label_counts": {
                    str(index): int(count) for index, count in enumerate(counts)
                },
            }
        return {
            "dataset": self.dataset,
            "split_id": self.split_id,
            "split_seed": int(self.split_seed),
            "val_fraction": float(self.val_fraction),
            "preprocessing": {
                "dtype": "float32",
                "shape": [int(dim) for dim in self.image_shape],
                "scale": "uint8 / 255 in [0, 1]",
            },
            "num_classes": int(self.num_classes),
            "max_samples": dict(self.max_samples),
            "counts": {
                "train": len(self.train.images),
                "val": len(self.val.images),
                "test": len(self.test.images),
            },
            "id_convention": {
                "train": "official train index",
                "val": "official train index",
                "test": (
                    f"official train size + official test index "
                    f"(offset={int(self.test.id_offset)})"
                ),
            },
            "splits": splits,
            "source": self.source_info,
        }


def _resolve_mnist_dir(data_root: Path | str) -> Path:
    root = Path(data_root)
    candidates = [
        root,
        root / "MNIST" / "raw",
        root / "mnist" / "raw",
        root / "raw",
        root / "mnist",
        root / "MNIST",
    ]

    def _has_pair(directory: Path) -> bool:
        train_ok = (directory / MNIST_FILES["train_images"]).is_file() or (
            directory / (MNIST_FILES["train_images"] + ".gz")
        ).is_file()
        test_ok = (directory / MNIST_FILES["test_images"]).is_file() or (
            directory / (MNIST_FILES["test_images"] + ".gz")
        ).is_file()
        return train_ok and test_ok

    for candidate in candidates:
        if candidate.is_dir() and _has_pair(candidate):
            return candidate
    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"MNIST IDX files not found under data root {root}; tried: {tried}"
    )


def _open_idx_bytes(path: Path) -> bytes:
    if path.is_file():
        return path.read_bytes()
    gz_path = Path(str(path) + ".gz")
    if gz_path.is_file():
        with gzip.open(gz_path, "rb") as handle:
            return handle.read()
    raise FileNotFoundError(f"missing IDX file: {path}")


def read_idx_images(path: Path | str) -> np.ndarray:
    """Read an IDX3 ubyte image file into an (N, H, W) uint8 array."""
    file_path = Path(path)
    payload = _open_idx_bytes(file_path)
    if len(payload) < 16:
        raise DatasetError(f"truncated IDX image header: {file_path}")
    magic, count, rows, cols = struct.unpack(">IIII", payload[:16])
    if magic != 0x00000803:
        raise DatasetError(f"unexpected IDX image magic {magic:#010x} in {file_path}")
    expected = int(count) * int(rows) * int(cols)
    data = np.frombuffer(payload, dtype=np.uint8, offset=16)
    if data.size != expected:
        raise DatasetError(
            f"IDX image payload size mismatch in {file_path}: "
            f"expected {expected}, got {data.size}"
        )
    return data.reshape(int(count), int(rows), int(cols)).copy()


def read_idx_labels(path: Path | str) -> np.ndarray:
    """Read an IDX1 ubyte label file into an int64 (N,) array."""
    file_path = Path(path)
    payload = _open_idx_bytes(file_path)
    if len(payload) < 8:
        raise DatasetError(f"truncated IDX label header: {file_path}")
    magic, count = struct.unpack(">II", payload[:8])
    if magic != 0x00000801:
        raise DatasetError(f"unexpected IDX label magic {magic:#010x} in {file_path}")
    data = np.frombuffer(payload, dtype=np.uint8, offset=8)
    if data.size != int(count):
        raise DatasetError(
            f"IDX label payload size mismatch in {file_path}: "
            f"expected {count}, got {data.size}"
        )
    return data.astype(np.int64).copy()


def _file_record(path: Path) -> dict[str, Any]:
    actual = path
    if not actual.is_file():
        gz_path = Path(str(path) + ".gz")
        if gz_path.is_file():
            actual = gz_path
    if not actual.is_file():
        return {"path": str(path), "exists": False}
    return {
        "path": str(actual),
        "size_bytes": int(actual.stat().st_size),
        "sha256": sha256_file(actual),
    }


def load_mnist(data_root: Path | str = DEFAULT_DATA_ROOT) -> RawDataset:
    """Load all ten MNIST classes from IDX files as float32 [0, 1] images."""
    mnist_dir = _resolve_mnist_dir(data_root)
    train_images = read_idx_images(mnist_dir / MNIST_FILES["train_images"])
    train_labels = read_idx_labels(mnist_dir / MNIST_FILES["train_labels"])
    test_images = read_idx_images(mnist_dir / MNIST_FILES["test_images"])
    test_labels = read_idx_labels(mnist_dir / MNIST_FILES["test_labels"])
    if len(train_images) != len(train_labels):
        raise DatasetError(
            f"MNIST train image/label count mismatch in {mnist_dir}: "
            f"{len(train_images)} != {len(train_labels)}"
        )
    if len(test_images) != len(test_labels):
        raise DatasetError(
            f"MNIST test image/label count mismatch in {mnist_dir}: "
            f"{len(test_images)} != {len(test_labels)}"
        )
    if train_images.ndim != 3 or test_images.ndim != 3:
        raise DatasetError(f"MNIST images must be 3-D in {mnist_dir}")
    height, width = int(train_images.shape[1]), int(train_images.shape[2])
    if test_images.shape[1:] != (height, width):
        raise DatasetError(
            f"MNIST train/test spatial shapes differ in {mnist_dir}: "
            f"{train_images.shape[1:]} vs {test_images.shape[1:]}"
        )
    source_info = {
        "data_root": str(Path(data_root)),
        "resolved_dir": str(mnist_dir),
        "files": {
            role: _file_record(mnist_dir / filename)
            for role, filename in MNIST_FILES.items()
        },
    }
    return RawDataset(
        dataset="mnist",
        train_images=(train_images.astype(np.float32) / 255.0)[:, None, :, :],
        train_labels=train_labels,
        test_images=(test_images.astype(np.float32) / 255.0)[:, None, :, :],
        test_labels=test_labels,
        num_classes=10,
        image_shape=(1, height, width),
        source_info=source_info,
    )


def _resolve_cifar_dir(data_root: Path | str) -> Path:
    root = Path(data_root)
    candidates = [
        root,
        root / "cifar-10-batches-py",
        root / "cifar10" / "cifar-10-batches-py",
        root / "cifar-10" / "cifar-10-batches-py",
        root / "cifar10-batches-py",
    ]
    for candidate in candidates:
        if (
            candidate.is_dir()
            and (candidate / "data_batch_1").is_file()
            and (candidate / "test_batch").is_file()
        ):
            return candidate
    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"CIFAR-10 pickle batches not found under data root {root}; tried: {tried}"
    )


def _load_cifar_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        with path.open("rb") as handle:
            batch = pickle.load(handle, encoding="bytes")
    except Exception as exc:
        raise DatasetError(f"failed to read CIFAR batch {path}: {exc}") from exc
    if not isinstance(batch, dict):
        raise DatasetError(f"invalid CIFAR batch payload in {path}: expected dict")
    try:
        raw = np.asarray(batch[b"data"], dtype=np.uint8)
        labels_raw = np.asarray(batch[b"labels"])
    except KeyError as exc:
        raise DatasetError(f"CIFAR batch missing key in {path}: {exc}") from exc
    if raw.ndim != 2 or raw.shape[1] != 3 * 32 * 32:
        raise DatasetError(
            f"unexpected CIFAR batch data shape in {path}: {tuple(raw.shape)}"
        )
    if labels_raw.ndim != 1 or len(labels_raw) != raw.shape[0]:
        raise DatasetError(
            f"CIFAR batch label count mismatch in {path}: "
            f"labels shape {tuple(labels_raw.shape)} vs images {raw.shape[0]}"
        )
    integer_labels = np.issubdtype(labels_raw.dtype, np.integer)
    float_integral_labels = (
        np.issubdtype(labels_raw.dtype, np.floating)
        and np.all(np.isfinite(labels_raw))
        and np.all(labels_raw == np.floor(labels_raw))
    )
    if not (integer_labels or float_integral_labels):
        raise DatasetError(
            f"invalid CIFAR batch labels in {path}: expected integer class ids"
        )
    labels = labels_raw.astype(np.int64)
    if labels.size and (int(labels.min()) < 0 or int(labels.max()) > 9):
        raise DatasetError(
            f"CIFAR batch labels outside 0..9 in {path}: "
            f"min={int(labels.min())}, max={int(labels.max())}"
        )
    images = raw.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    return images, labels


def load_cifar10(data_root: Path | str = DEFAULT_DATA_ROOT) -> RawDataset:
    """Load all ten CIFAR-10 classes from the Python pickle batches."""
    cifar_dir = _resolve_cifar_dir(data_root)
    train_images_parts = []
    train_labels_parts = []
    files: dict[str, dict[str, Any]] = {}
    for index in range(1, 6):
        path = cifar_dir / f"data_batch_{index}"
        images, labels = _load_cifar_batch(path)
        train_images_parts.append(images)
        train_labels_parts.append(labels)
        files[f"train_batch_{index}"] = _file_record(path)
    test_images, test_labels = _load_cifar_batch(cifar_dir / "test_batch")
    files["test_batch"] = _file_record(cifar_dir / "test_batch")
    source_info = {
        "data_root": str(Path(data_root)),
        "resolved_dir": str(cifar_dir),
        "files": files,
    }
    return RawDataset(
        dataset="cifar10",
        train_images=np.concatenate(train_images_parts, axis=0),
        train_labels=np.concatenate(train_labels_parts, axis=0),
        test_images=test_images,
        test_labels=test_labels,
        num_classes=10,
        image_shape=(3, 32, 32),
        source_info=source_info,
    )


def _validate_split_args(
    split_seed: int,
    val_fraction: float,
    max_samples: dict[str, int | None],
) -> None:
    if isinstance(split_seed, bool) or int(split_seed) < 0:
        raise ValueError(f"split_seed must be a non-negative integer, got {split_seed}")
    fraction = float(val_fraction)
    if not np.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    for name, limit in max_samples.items():
        if limit is None:
            continue
        if isinstance(limit, bool) or int(limit) <= 0:
            raise ValueError(
                f"max_{name}_samples must be a positive integer or None, got {limit}"
            )


def _split_id_for(
    dataset: str,
    split_seed: int,
    val_fraction: float,
    max_samples: dict[str, int | None],
) -> str:
    parts = [dataset, f"split_seed{int(split_seed)}", f"val{float(val_fraction):g}"]
    for name in ("train", "val", "test"):
        limit = max_samples[name]
        if limit is not None:
            parts.append(f"max_{name}_{int(limit)}")
    return "_".join(parts)


def _canonical_split_indices(
    n_train: int,
    n_test: int,
    split_seed: int,
    val_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_train < 2:
        raise ValueError(f"need at least 2 official training samples, got {n_train}")
    if n_test < 1:
        raise ValueError(f"need at least 1 official test sample, got {n_test}")
    rng = np.random.default_rng(int(split_seed))
    permutation = rng.permutation(n_train)
    n_val = int(float(val_fraction) * n_train)
    if n_val < 1:
        raise ValueError(
            f"val split is empty for n_train={n_train}, val_fraction={val_fraction}"
        )
    if n_val >= n_train:
        raise ValueError(
            f"train split is empty for n_train={n_train}, val_fraction={val_fraction}"
        )
    val_indices = np.sort(permutation[:n_val]).astype(np.int64)
    train_indices = np.sort(permutation[n_val:]).astype(np.int64)
    test_indices = np.arange(n_test, dtype=np.int64)
    return train_indices, val_indices, test_indices


def _deterministic_subset(
    indices: np.ndarray,
    limit: int | None,
    *,
    split_seed: int,
    split_code: int,
) -> np.ndarray:
    if limit is None or int(limit) >= len(indices):
        return indices.copy()
    rng = np.random.default_rng(np.random.SeedSequence([int(split_seed), split_code]))
    chosen = rng.choice(len(indices), size=int(limit), replace=False)
    return np.sort(indices[chosen]).astype(np.int64)


def split_raw_dataset(
    raw: RawDataset,
    *,
    split_seed: int = SPLIT_SEED,
    val_fraction: float = VAL_FRACTION,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
) -> DatasetSplit:
    """Deterministically split an official training set into train/val."""
    max_samples = {
        "train": max_train_samples,
        "val": max_val_samples,
        "test": max_test_samples,
    }
    _validate_split_args(split_seed, val_fraction, max_samples)
    if len(raw.train_images) != len(raw.train_labels):
        raise DatasetError(
            f"{raw.dataset}: official train image/label count mismatch "
            f"({len(raw.train_images)} != {len(raw.train_labels)})"
        )
    if len(raw.test_images) != len(raw.test_labels):
        raise DatasetError(
            f"{raw.dataset}: official test image/label count mismatch "
            f"({len(raw.test_images)} != {len(raw.test_labels)})"
        )
    n_train_official = len(raw.train_images)
    train_idx, val_idx, test_idx = _canonical_split_indices(
        n_train_official, len(raw.test_images), split_seed, val_fraction
    )
    split_id = _split_id_for(raw.dataset, split_seed, val_fraction, max_samples)
    selected = {
        "train": _deterministic_subset(
            train_idx, max_train_samples, split_seed=split_seed, split_code=0
        ),
        "val": _deterministic_subset(
            val_idx, max_val_samples, split_seed=split_seed, split_code=1
        ),
        "test": _deterministic_subset(
            test_idx, max_test_samples, split_seed=split_seed, split_code=2
        ),
    }
    ids_offsets = {"train": 0, "val": 0, "test": n_train_official}
    parts: dict[str, ImageSplit] = {}
    for name in ("train", "val", "test"):
        indices = selected[name]
        if name == "test":
            images = raw.test_images[indices]
            labels = raw.test_labels[indices]
        else:
            images = raw.train_images[indices]
            labels = raw.train_labels[indices]
        offset = ids_offsets[name]
        parts[name] = ImageSplit(
            name=name,
            dataset=raw.dataset,
            images=np.ascontiguousarray(images, dtype=np.float32),
            labels=np.ascontiguousarray(labels, dtype=np.int64),
            sample_ids=(indices + offset).astype(np.int64),
            source_indices=indices.astype(np.int64),
            id_offset=offset,
            split_id=split_id,
        )
    return DatasetSplit(
        dataset=raw.dataset,
        train=parts["train"],
        val=parts["val"],
        test=parts["test"],
        split_id=split_id,
        split_seed=int(split_seed),
        val_fraction=float(val_fraction),
        num_classes=int(raw.num_classes),
        image_shape=tuple(raw.image_shape),
        max_samples={
            name: (None if value is None else int(value))
            for name, value in max_samples.items()
        },
        source_info=dict(raw.source_info),
    )


def load_dataset(
    dataset: str,
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    split_seed: int = SPLIT_SEED,
    val_fraction: float = VAL_FRACTION,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
) -> DatasetSplit:
    """Load a supported dataset and return its deterministic train/val/test split."""
    key = str(dataset).lower()
    if key == "mnist":
        raw = load_mnist(data_root)
    elif key in {"cifar10", "cifar-10"}:
        raw = load_cifar10(data_root)
    else:
        raise ValueError(f"unsupported dataset: {dataset!r} (expected mnist|cifar10)")
    return split_raw_dataset(
        raw,
        split_seed=split_seed,
        val_fraction=val_fraction,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        max_test_samples=max_test_samples,
    )
