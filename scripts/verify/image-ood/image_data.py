"""Dataset loading for the CIFAR-10 automobile / SVHN digit-1 reproduction.

Only the target class (label 1) from each official training split is used for
training.  A fixed 10% validation subset of that class is held out with seed
1224.  Test images keep the full official test split and all ten classes.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

SPLIT_SEED = 1224
VAL_FRACTION = 0.1
POS_LABEL = 1

PIXEL_MEAN = 127.5
PIXEL_SCALE = 64.0
PIXEL_LOG_SCALE = float(np.log(PIXEL_SCALE))

DEFAULT_DATA_ROOT = Path(
    os.environ.get("IMAGE_OOD_DATA_ROOT", "/nfsshare/home/taotang/data")
)

# CIFAR-10 label 1 is automobile.  The archive orders the nine negatives as
# airplane, bird, cat, deer, dog, frog, horse, ship, truck.
CIFAR_NEG_LABELS = (0, 2, 3, 4, 5, 6, 7, 8, 9)
CIFAR_NEG_NAMES = (
    "airplane",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
# SVHN uses labels 1..10 in the MAT files, where 10 denotes digit 0.
SVHN_NEG_LABELS = (0, 2, 3, 4, 5, 6, 7, 8, 9)
SVHN_NEG_NAMES = tuple(str(label) for label in SVHN_NEG_LABELS)


@dataclass(frozen=True)
class DatasetSplit:
    name: str
    train: np.ndarray  # float32, (N, 3, 32, 32), raw 8-bit pixel values
    val: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray  # int64, 0..9 with digit 0 encoded as 0
    negative_labels: tuple[int, ...]
    negative_names: tuple[str, ...]
    positive_label: int = POS_LABEL

    @property
    def n_positive_test(self) -> int:
        return int(np.sum(self.test_labels == self.positive_label))


def _split_indices(
    n: int, split_seed: int = SPLIT_SEED, val_fraction: float = VAL_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n)
    n_val = int(val_fraction * n)
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def _load_cifar_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        batch = pickle.load(handle, encoding="bytes")
    data = batch[b"data"].reshape(-1, 3, 32, 32).astype(np.float32)
    labels = np.asarray(batch[b"labels"], dtype=np.int64)
    return data, labels


def load_cifar10(data_root: Path = DEFAULT_DATA_ROOT) -> DatasetSplit:
    folder = Path(data_root) / "cifar-10-batches-py"
    train_parts = []
    label_parts = []
    for i in range(1, 6):
        data, labels = _load_cifar_batch(folder / f"data_batch_{i}")
        train_parts.append(data)
        label_parts.append(labels)
    train_data = np.concatenate(train_parts, axis=0)
    train_labels = np.concatenate(label_parts, axis=0)
    test_data, test_labels = _load_cifar_batch(folder / "test_batch")

    target = train_data[train_labels == POS_LABEL]
    train_idx, val_idx = _split_indices(len(target))
    return DatasetSplit(
        name="cifar10",
        train=target[train_idx],
        val=target[val_idx],
        test=test_data,
        test_labels=test_labels,
        negative_labels=CIFAR_NEG_LABELS,
        negative_names=CIFAR_NEG_NAMES,
    )


def _load_svhn_mat(path: Path) -> tuple[np.ndarray, np.ndarray]:
    mat = loadmat(str(path))
    # X is (32, 32, 3, N) in the official Format 2 files.
    data = np.transpose(mat["X"], (3, 2, 0, 1)).astype(np.float32)
    labels = np.squeeze(mat["y"]).astype(np.int64)
    labels = np.where(labels == 10, 0, labels)
    return data, labels


def load_svhn(data_root: Path = DEFAULT_DATA_ROOT) -> DatasetSplit:
    folder = Path(data_root) / "svhn"
    train_data, train_labels = _load_svhn_mat(folder / "train_32x32.mat")
    test_data, test_labels = _load_svhn_mat(folder / "test_32x32.mat")

    target = train_data[train_labels == POS_LABEL]
    train_idx, val_idx = _split_indices(len(target))
    return DatasetSplit(
        name="svhn",
        train=target[train_idx],
        val=target[val_idx],
        test=test_data,
        test_labels=test_labels,
        negative_labels=SVHN_NEG_LABELS,
        negative_names=SVHN_NEG_NAMES,
    )


def load_dataset(
    dataset: str, data_root: Path | str = DEFAULT_DATA_ROOT
) -> DatasetSplit:
    root = Path(data_root)
    if dataset == "cifar10":
        return load_cifar10(root)
    if dataset == "svhn":
        return load_svhn(root)
    raise ValueError(f"unknown dataset: {dataset!r}")
