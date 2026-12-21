"""Frozen MNIST digit-classifier feature extractor.

The MNIST extractor is a small pure-PyTorch CNN
(Conv32 → Conv64 → Pool → Conv128 → Pool → FC128 → FC10).  It is trained
only on the train split, checkpointed by validation accuracy (then validation
loss), evaluated on the held-out test split only once at the end, and frozen
in ``eval()`` mode.  The 128-dimensional penultimate layer is exposed as the
fixed feature representation used by :mod:`image_generation.metrics`.

Preprocessing matches the codec image convention: inputs are ``float32``
NCHW images in ``[0, 1]`` (``uint8 / 255``), normalized per channel with the
fixed MNIST constants ``(x - 0.1307) / 0.3081`` recorded in ``meta.json``.

Frozen artifacts live in ``Layout.extractor_dir("mnist_cnn_v1")``:

* ``weights.pt`` — self-describing checkpoint (architecture, tensors, metadata)
* ``meta.json`` — extractor id/version, preprocessing, accuracies, hashes

Loading validates presence, JSON structure, file sha256, state-dict finiteness
and weights hash, raising :class:`ExtractorError` with the offending path.
The generic :class:`~typing.Protocol`-style seam is ``extract(images, ...)``;
future tickets (e.g. CIFAR-10 Inception) can provide another extractor object
with the same method and reuse :func:`extract_features` and
:mod:`image_generation.metrics`.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .codec import state_dict_weights_hash
from .common import (
    atomic_write_json,
    resolve_device,
    set_seed,
    sha256_file,
)

MNIST_EXTRACTOR_ID = "mnist_cnn_v1"
EXTRACTOR_VERSION = "1.0"
EXTRACTOR_FORMAT = "image_generation.feature_extractor"
EXTRACTOR_FORMAT_VERSION = 1
MNIST_INPUT_SHAPE = (1, 28, 28)
MNIST_NUM_CLASSES = 10
MNIST_FEATURE_DIM = 128
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class ExtractorError(RuntimeError):
    """Raised for invalid extractor inputs, weights or metadata."""


def _activation(name: str) -> nn.Module:
    key = str(name).lower()
    if key == "relu":
        return nn.ReLU()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    raise ExtractorError(f"unsupported activation: {name!r}")


@dataclass(frozen=True)
class MNISTCNNConfig:
    """Architecture specification for the frozen MNIST CNN."""

    feature_dim: int = MNIST_FEATURE_DIM
    conv_channels: tuple[int, ...] = (32, 64, 128)
    kernel_size: int = 3
    activation: str = "relu"
    num_classes: int = MNIST_NUM_CLASSES
    input_shape: tuple[int, int, int] = MNIST_INPUT_SHAPE
    architecture: str = MNIST_EXTRACTOR_ID

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_dim", int(self.feature_dim))
        object.__setattr__(
            self, "conv_channels", tuple(int(value) for value in self.conv_channels)
        )
        object.__setattr__(self, "kernel_size", int(self.kernel_size))
        object.__setattr__(self, "num_classes", int(self.num_classes))
        object.__setattr__(
            self, "input_shape", tuple(int(value) for value in self.input_shape)
        )
        if self.architecture != MNIST_EXTRACTOR_ID:
            raise ExtractorError(
                f"unsupported extractor architecture: {self.architecture!r}"
            )
        if self.feature_dim < 1:
            raise ExtractorError(
                f"feature_dim must be positive, got {self.feature_dim}"
            )
        if len(self.conv_channels) != 3 or any(
            channel < 1 for channel in self.conv_channels
        ):
            raise ExtractorError(
                f"conv_channels must contain 3 positive integers, got "
                f"{self.conv_channels}"
            )
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ExtractorError(
                f"kernel_size must be a positive odd integer, got {self.kernel_size}"
            )
        if self.num_classes < 1:
            raise ExtractorError(
                f"num_classes must be positive, got {self.num_classes}"
            )
        if len(self.input_shape) != 3 or any(dim < 1 for dim in self.input_shape):
            raise ExtractorError(f"invalid input_shape: {self.input_shape}")
        channels, height, width = self.input_shape
        if channels != 1:
            raise ExtractorError(
                f"MNIST CNN expects 1 input channel, got {self.input_shape}"
            )
        if height < 4 or width < 4:
            raise ExtractorError(f"input spatial size too small: {self.input_shape}")
        _activation(self.activation)

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "feature_dim": int(self.feature_dim),
            "conv_channels": [int(value) for value in self.conv_channels],
            "kernel_size": int(self.kernel_size),
            "activation": self.activation,
            "num_classes": int(self.num_classes),
            "input_shape": [int(value) for value in self.input_shape],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MNISTCNNConfig:
        if not isinstance(payload, dict):
            raise ExtractorError("extractor architecture payload must be a dict")
        try:
            return cls(
                feature_dim=payload["feature_dim"],
                conv_channels=tuple(payload.get("conv_channels", (32, 64, 128))),
                kernel_size=payload.get("kernel_size", 3),
                activation=payload.get("activation", "relu"),
                num_classes=payload.get("num_classes", MNIST_NUM_CLASSES),
                input_shape=tuple(payload.get("input_shape", MNIST_INPUT_SHAPE)),
                architecture=payload.get("architecture", MNIST_EXTRACTOR_ID),
            )
        except KeyError as exc:
            raise ExtractorError(f"extractor architecture missing key: {exc}") from exc


class MNISTCNN(nn.Module):
    """Small deterministic CNN with a 128-dimensional penultimate feature layer."""

    def __init__(self, config: MNISTCNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or MNISTCNNConfig()
        channels, height, width = self.config.input_shape
        c1, c2, c3 = self.config.conv_channels
        padding = self.config.kernel_size // 2
        self.conv1 = nn.Conv2d(
            channels, c1, kernel_size=self.config.kernel_size, padding=padding
        )
        self.conv2 = nn.Conv2d(
            c1, c2, kernel_size=self.config.kernel_size, padding=padding
        )
        self.conv3 = nn.Conv2d(
            c2, c3, kernel_size=self.config.kernel_size, padding=padding
        )
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.activation = _activation(self.config.activation)
        pooled_height = max(height // 4, 1)
        pooled_width = max(width // 4, 1)
        flattened = c3 * pooled_height * pooled_width
        self.fc1 = nn.Linear(flattened, self.config.feature_dim)
        self.fc2 = nn.Linear(self.config.feature_dim, self.config.num_classes)

    def features(self, images: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.conv1(images))
        hidden = self.activation(self.conv2(hidden))
        hidden = self.pool(hidden)
        hidden = self.activation(self.conv3(hidden))
        hidden = self.pool(hidden)
        hidden = hidden.reshape(hidden.shape[0], -1)
        hidden = self.activation(self.fc1(hidden))
        return hidden

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.features(images))


def preprocessing_metadata(
    input_shape: tuple[int, int, int] = MNIST_INPUT_SHAPE,
    *,
    mean: float = MNIST_MEAN,
    std: float = MNIST_STD,
) -> dict[str, Any]:
    """Serializable preprocessing contract shared by training and extraction."""
    channels = int(input_shape[0])
    return {
        "input_layout": "NCHW",
        "input_dtype": "float32",
        "input_range": "[0, 1]",
        "input_convention": (
            "same as codec images: uint8 / 255 converted to float32 in [0, 1]"
        ),
        "shape": [int(dim) for dim in input_shape],
        "normalization": {
            "mean": [float(mean)] * channels,
            "std": [float(std)] * channels,
        },
        "normalization_formula": "(x - mean) / std per channel",
    }


def _validate_image_batch(
    images: Any,
    *,
    input_shape: tuple[int, int, int],
    context: str,
    allow_empty: bool = False,
) -> np.ndarray:
    try:
        array = np.asarray(images)
    except Exception as exc:
        raise ExtractorError(f"invalid images in {context}: {exc}") from exc
    if array.ndim != 4:
        raise ExtractorError(
            f"expected 4-D images (N, C, H, W) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if array.shape[0] == 0 and not allow_empty:
        raise ExtractorError(f"empty image batch in {context}")
    if tuple(array.shape[1:]) != tuple(int(dim) for dim in input_shape):
        raise ExtractorError(
            f"image shape mismatch in {context}: expected (N, "
            f"{', '.join(str(dim) for dim in input_shape)}), "
            f"got {tuple(array.shape)}"
        )
    if not np.all(np.isfinite(array)):
        raise ExtractorError(f"non-finite image values in {context}")
    values = np.array(array, dtype=np.float32, copy=True)
    tolerance = 1e-6
    minimum = float(values.min()) if values.size else 0.0
    maximum = float(values.max()) if values.size else 0.0
    if minimum < -tolerance or maximum > 1.0 + tolerance:
        raise ExtractorError(
            f"image values outside [0, 1] in {context}: "
            f"min={minimum:.6g}, max={maximum:.6g}"
        )
    return np.ascontiguousarray(values)


def _validate_labels(
    labels: Any,
    *,
    expected_count: int,
    num_classes: int,
    context: str,
) -> np.ndarray:
    try:
        array = np.asarray(labels)
    except Exception as exc:
        raise ExtractorError(f"invalid labels in {context}: {exc}") from exc
    if array.ndim != 1:
        raise ExtractorError(
            f"expected 1-D labels in {context}, got shape {tuple(array.shape)}"
        )
    if len(array) != int(expected_count):
        raise ExtractorError(
            f"label/image count mismatch in {context}: {len(array)} labels vs "
            f"{int(expected_count)} images"
        )
    if not np.issubdtype(array.dtype, np.integer):
        raise ExtractorError(f"labels must have an integer dtype in {context}")
    values = array.astype(np.int64, copy=False)
    if values.size and (int(values.min()) < 0 or int(values.max()) >= int(num_classes)):
        raise ExtractorError(f"labels outside [0, {int(num_classes) - 1}] in {context}")
    return np.ascontiguousarray(values)


def _normalize_images(
    images: np.ndarray, *, mean: float, std: float, context: str
) -> np.ndarray:
    if not np.isfinite(mean) or not np.isfinite(std) or float(std) <= 0.0:
        raise ExtractorError(
            f"invalid normalization constants in {context}: mean={mean}, std={std}"
        )
    normalized = (images.astype(np.float32) - np.float32(mean)) / np.float32(std)
    if not np.all(np.isfinite(normalized)):
        raise ExtractorError(f"non-finite normalized images in {context}")
    return np.ascontiguousarray(normalized, dtype=np.float32)


def _extract_normalization(
    preprocessing: Any, *, channels: int, context: str
) -> tuple[float, float]:
    if not isinstance(preprocessing, dict):
        raise ExtractorError(f"invalid preprocessing metadata in {context}")
    normalization = preprocessing.get("normalization")
    if not isinstance(normalization, dict):
        raise ExtractorError(f"preprocessing missing normalization in {context}")
    means = normalization.get("mean")
    stds = normalization.get("std")
    if (
        not isinstance(means, (list, tuple))
        or not isinstance(stds, (list, tuple))
        or len(means) != channels
        or len(stds) != channels
    ):
        raise ExtractorError(
            f"preprocessing normalization must have {channels} channels in {context}"
        )
    mean_values = [float(value) for value in means]
    std_values = [float(value) for value in stds]
    if not all(np.isfinite(value) for value in (*mean_values, *std_values)):
        raise ExtractorError(f"non-finite preprocessing constants in {context}")
    if any(value <= 0.0 for value in std_values):
        raise ExtractorError(f"non-positive preprocessing std in {context}")
    if len(set(mean_values)) != 1 or len(set(std_values)) != 1:
        raise ExtractorError(
            f"per-channel differing mean/std are not supported by MNISTCNN in {context}"
        )
    return mean_values[0], std_values[0]


def _evaluate_classifier(
    model: MNISTCNN,
    images: np.ndarray,
    labels: np.ndarray,
    *,
    mean: float,
    std: float,
    batch_size: int,
    device: torch.device,
    context: str,
) -> tuple[float, float]:
    normalized = _normalize_images(images, mean=mean, std=std, context=context)
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    correct = 0
    seen = 0
    try:
        with torch.no_grad():
            for start in range(0, len(normalized), batch_size):
                stop = min(start + batch_size, len(normalized))
                batch = torch.from_numpy(normalized[start:stop]).to(device)
                targets = torch.from_numpy(labels[start:stop]).to(device)
                logits = model(batch)
                if not bool(torch.isfinite(logits).all().item()):
                    raise ExtractorError(
                        f"non-finite classifier logits in {context} "
                        f"(samples {start}:{stop})"
                    )
                losses = F.cross_entropy(logits, targets, reduction="sum")
                if not bool(torch.isfinite(losses).all().item()):
                    raise ExtractorError(f"non-finite classifier loss in {context}")
                loss_sum += float(losses.item())
                correct += int((logits.argmax(dim=1) == targets).sum().item())
                seen += stop - start
    finally:
        if was_training:
            model.train()
    loss = loss_sum / max(seen, 1)
    accuracy = correct / max(seen, 1)
    if not np.isfinite(loss) or not np.isfinite(accuracy):
        raise ExtractorError(f"non-finite classifier evaluation in {context}")
    return float(loss), float(accuracy)


@dataclass
class TrainedExtractor:
    """Result of deterministic MNIST-extractor training with validation selection."""

    model: MNISTCNN
    config: MNISTCNNConfig
    metadata: dict[str, Any]
    history: list[dict[str, Any]]
    best_epoch: int
    best_val_accuracy: float
    best_val_loss: float
    test_accuracy: float | None
    test_loss: float | None
    train_seconds: float


def train_mnist_extractor(
    train_images: Any,
    train_labels: Any,
    val_images: Any,
    val_labels: Any,
    *,
    test_images: Any | None = None,
    test_labels: Any | None = None,
    config: MNISTCNNConfig | None = None,
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    extractor_id: str = MNIST_EXTRACTOR_ID,
    split_id: str | None = None,
) -> TrainedExtractor:
    """Train on train images, select checkpoint on val, report test only at end."""
    if config is None:
        config = MNISTCNNConfig()
    if isinstance(epochs, bool) or int(epochs) < 1:
        raise ExtractorError(f"epochs must be a positive integer, got {epochs}")
    if isinstance(batch_size, bool) or int(batch_size) < 1:
        raise ExtractorError(f"batch_size must be a positive integer, got {batch_size}")
    if not np.isfinite(learning_rate) or float(learning_rate) <= 0.0:
        raise ExtractorError(f"learning_rate must be positive, got {learning_rate}")
    if not np.isfinite(weight_decay) or float(weight_decay) < 0.0:
        raise ExtractorError(f"weight_decay must be non-negative, got {weight_decay}")
    train_images_array = _validate_image_batch(
        train_images, input_shape=config.input_shape, context="train images"
    )
    val_images_array = _validate_image_batch(
        val_images, input_shape=config.input_shape, context="val images"
    )
    if len(train_images_array) == 0:
        raise ExtractorError("empty train split")
    if len(val_images_array) == 0:
        raise ExtractorError("empty val split")
    train_labels_array = _validate_labels(
        train_labels,
        expected_count=len(train_images_array),
        num_classes=config.num_classes,
        context="train labels",
    )
    val_labels_array = _validate_labels(
        val_labels,
        expected_count=len(val_images_array),
        num_classes=config.num_classes,
        context="val labels",
    )
    test_images_array: np.ndarray | None = None
    test_labels_array: np.ndarray | None = None
    if (test_images is None) != (test_labels is None):
        raise ExtractorError("test_images and test_labels must be provided together")
    if test_images is not None:
        test_images_array = _validate_image_batch(
            test_images, input_shape=config.input_shape, context="test images"
        )
        test_labels_array = _validate_labels(
            test_labels,
            expected_count=len(test_images_array),
            num_classes=config.num_classes,
            context="test labels",
        )
    mean = MNIST_MEAN
    std = MNIST_STD
    resolved_device = resolve_device(device)
    set_seed(int(seed))
    model = MNISTCNN(config).to(resolved_device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    shuffle_generator = torch.Generator(device="cpu")
    shuffle_generator.manual_seed(int(seed) & ((1 << 63) - 1))
    normalized_train = _normalize_images(
        train_images_array, mean=mean, std=std, context="train images"
    )

    history: list[dict[str, Any]] = []
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    started = time.perf_counter()

    for epoch in range(1, int(epochs) + 1):
        epoch_started = time.perf_counter()
        permutation = torch.randperm(
            len(normalized_train), generator=shuffle_generator
        ).numpy()
        model.train()
        loss_sum = 0.0
        correct = 0
        seen = 0
        for start in range(0, len(normalized_train), int(batch_size)):
            indices = permutation[start : start + int(batch_size)]
            batch = torch.from_numpy(
                np.ascontiguousarray(normalized_train[indices], dtype=np.float32)
            ).to(resolved_device)
            targets = torch.from_numpy(train_labels_array[indices]).to(resolved_device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            if not bool(torch.isfinite(logits).all().item()):
                raise ExtractorError(
                    f"non-finite classifier logits at epoch {epoch} "
                    f"batch {start // int(batch_size)}"
                )
            loss = F.cross_entropy(logits, targets)
            if not bool(torch.isfinite(loss).all().item()):
                raise ExtractorError(
                    f"non-finite training loss at epoch {epoch} "
                    f"batch {start // int(batch_size)}"
                )
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and not bool(
                    torch.isfinite(parameter.grad).all().item()
                ):
                    raise ExtractorError(
                        f"non-finite gradient for parameter {name!r} at epoch {epoch}"
                    )
            optimizer.step()
            for name, parameter in model.named_parameters():
                if not bool(torch.isfinite(parameter).all().item()):
                    raise ExtractorError(
                        f"non-finite parameter {name!r} after optimizer step "
                        f"at epoch {epoch}"
                    )
            loss_sum += float(loss.item()) * len(indices)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            seen += len(indices)
        train_loss = loss_sum / max(seen, 1)
        train_accuracy = correct / max(seen, 1)
        val_loss, val_accuracy = _evaluate_classifier(
            model,
            val_images_array,
            val_labels_array,
            mean=mean,
            std=std,
            batch_size=int(batch_size),
            device=resolved_device,
            context=f"validation epoch {epoch}",
        )
        if not np.isfinite(train_loss) or not np.isfinite(train_accuracy):
            raise ExtractorError(f"non-finite train metrics at epoch {epoch}")
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "train_accuracy": float(train_accuracy),
                "val_loss": float(val_loss),
                "val_accuracy": float(val_accuracy),
                "epoch_seconds": float(time.perf_counter() - epoch_started),
            }
        )
        better = val_accuracy > best_val_accuracy or (
            val_accuracy == best_val_accuracy and val_loss < best_val_loss
        )
        if better:
            best_val_accuracy = float(val_accuracy)
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_state = {
                key: value.detach().to("cpu").clone()
                for key, value in model.state_dict().items()
            }
        model.train()

    train_seconds = float(time.perf_counter() - started)
    if best_state is None:
        raise ExtractorError("extractor training produced no finite checkpoint")
    model.load_state_dict(best_state)
    model.to(resolved_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    test_accuracy: float | None = None
    test_loss: float | None = None
    if test_images_array is not None and test_labels_array is not None:
        test_loss, test_accuracy = _evaluate_classifier(
            model,
            test_images_array,
            test_labels_array,
            mean=mean,
            std=std,
            batch_size=int(batch_size),
            device=resolved_device,
            context="test evaluation (final report only)",
        )
    state_dict_cpu = {
        key: value.detach().to("cpu").clone() for key, value in best_state.items()
    }
    weights_hash = state_dict_weights_hash(state_dict_cpu)
    metadata: dict[str, Any] = {
        "format_version": EXTRACTOR_FORMAT_VERSION,
        "extractor_id": str(extractor_id),
        "version": EXTRACTOR_VERSION,
        "dataset": "mnist",
        "architecture": config.to_dict(),
        "config": config.to_dict(),
        "feature_dim": int(config.feature_dim),
        "num_classes": int(config.num_classes),
        "input_shape": [int(dim) for dim in config.input_shape],
        "preprocessing": preprocessing_metadata(config.input_shape, mean=mean, std=std),
        "weights_hash": weights_hash,
        "seed": int(seed),
        "split_id": split_id,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "best_epoch": int(best_epoch),
        "best_val_accuracy": float(best_val_accuracy),
        "best_val_loss": float(best_val_loss),
        "val_accuracy": float(history[-1]["val_accuracy"]),
        "val_loss": float(history[-1]["val_loss"]),
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "n_train": len(train_images_array),
        "n_val": len(val_images_array),
        "n_test": (len(test_images_array) if test_images_array is not None else None),
        "train_seconds": float(train_seconds),
        "validation_metric": "val_accuracy_then_val_loss",
        "frozen": True,
        "eval_mode": True,
    }
    return TrainedExtractor(
        model=model,
        config=config,
        metadata=metadata,
        history=history,
        best_epoch=int(best_epoch),
        best_val_accuracy=float(best_val_accuracy),
        best_val_loss=float(best_val_loss),
        test_accuracy=test_accuracy,
        test_loss=test_loss,
        train_seconds=float(train_seconds),
    )


def save_extractor(
    directory: Path | str,
    model: MNISTCNN,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save extractor weights and ``meta.json`` into ``directory``."""
    if not isinstance(model, MNISTCNN):
        raise ExtractorError(f"expected MNISTCNN to save, got {type(model).__name__}")
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    state_dict = {
        key: value.detach().to("cpu").clone()
        for key, value in model.state_dict().items()
    }
    for key, tensor in state_dict.items():
        if not bool(torch.isfinite(tensor).all().item()):
            raise ExtractorError(
                f"refusing to save non-finite extractor weights to {target_dir}: "
                f"tensor {key!r}"
            )
    weights_hash = state_dict_weights_hash(state_dict)
    payload_metadata = dict(metadata or {})
    existing_hash = payload_metadata.get("weights_hash")
    if existing_hash is not None and existing_hash != weights_hash:
        raise ExtractorError(
            f"extractor metadata weights_hash does not match model state for "
            f"{target_dir}: metadata={existing_hash} actual={weights_hash}"
        )
    architecture = model.config.to_dict()
    recorded_architecture = payload_metadata.get("architecture")
    if (
        recorded_architecture is not None
        and dict(recorded_architecture) != architecture
    ):
        raise ExtractorError(
            f"extractor metadata architecture does not match model for {target_dir}: "
            f"metadata={recorded_architecture} actual={architecture}"
        )
    payload_metadata["weights_hash"] = weights_hash
    payload_metadata["architecture"] = architecture
    payload_metadata.setdefault("config", architecture)
    payload_metadata["feature_dim"] = int(model.config.feature_dim)
    payload_metadata["num_classes"] = int(model.config.num_classes)
    payload_metadata["input_shape"] = [int(dim) for dim in model.config.input_shape]
    payload_metadata.setdefault("extractor_id", MNIST_EXTRACTOR_ID)
    payload_metadata.setdefault("version", EXTRACTOR_VERSION)
    payload_metadata.setdefault("dataset", "mnist")
    payload_metadata.setdefault(
        "preprocessing", preprocessing_metadata(model.config.input_shape)
    )
    weights_path = target_dir / "weights.pt"
    payload = {
        "format": EXTRACTOR_FORMAT,
        "version": EXTRACTOR_FORMAT_VERSION,
        "config": architecture,
        "state_dict": state_dict,
        "extractor_metadata": payload_metadata,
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
    payload_metadata["weights_sha256"] = sha256_file(weights_path)
    payload_metadata["sha256"] = payload_metadata["weights_sha256"]
    payload_metadata["weights_file"] = weights_path.name
    atomic_write_json(target_dir / "meta.json", payload_metadata)
    return payload_metadata


@dataclass
class LoadedExtractor:
    """A validated, frozen feature extractor loaded from disk."""

    model: MNISTCNN
    config: MNISTCNNConfig
    metadata: dict[str, Any]
    weights_path: Path
    weights_sha256: str
    device: torch.device

    @property
    def extractor_id(self) -> str:
        return str(self.metadata.get("extractor_id", ""))

    @property
    def version(self) -> str:
        return str(self.metadata.get("version", ""))

    @property
    def dataset(self) -> str:
        return str(self.metadata.get("dataset", ""))

    @property
    def feature_dim(self) -> int:
        return int(self.config.feature_dim)

    @property
    def preprocessing(self) -> dict[str, Any]:
        return dict(self.metadata.get("preprocessing", {}))

    @property
    def weights_hash(self) -> str:
        return str(self.metadata.get("weights_hash", ""))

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
        array = _validate_image_batch(
            images,
            input_shape=self.config.input_shape,
            context=f"{context} [{self.weights_path}]",
        )
        mean, std = _extract_normalization(
            self.metadata.get("preprocessing"),
            channels=int(self.config.input_shape[0]),
            context=f"{context} [{self.weights_path}]",
        )
        normalized = _normalize_images(
            array, mean=mean, std=std, context=f"{context} [{self.weights_path}]"
        )
        self.model.eval()
        output = np.empty((len(normalized), self.config.feature_dim), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(normalized), int(batch_size)):
                stop = min(start + int(batch_size), len(normalized))
                batch = torch.from_numpy(normalized[start:stop]).to(self.device)
                features = self.model.features(batch)
                if not bool(torch.isfinite(features).all().item()):
                    raise ExtractorError(
                        f"non-finite features in {context} "
                        f"(samples {start}:{stop}) [{self.weights_path}]"
                    )
                output[start:stop] = features.to(dtype=torch.float32).cpu().numpy()
        if not np.all(np.isfinite(output)):
            raise ExtractorError(
                f"non-finite features in {context} [{self.weights_path}]"
            )
        return output


def extract_features(
    extractor: Any,
    images: Any,
    *,
    batch_size: int = 256,
    context: str = "extract features",
) -> np.ndarray:
    """Extract features through any object exposing ``extract(...)``."""
    if isinstance(extractor, LoadedExtractor):
        return extractor.extract(images, batch_size=batch_size, context=context)
    method = getattr(extractor, "extract", None)
    if not callable(method):
        raise ExtractorError(
            f"extractor object of type {type(extractor).__name__} has no extract() method"
        )
    result = method(images, batch_size=batch_size, context=context)
    array = np.asarray(result, dtype=np.float32)
    if array.ndim != 2 or len(array) != len(images):
        raise ExtractorError(
            f"extractor returned invalid feature shape {tuple(array.shape)} in {context}"
        )
    if not np.all(np.isfinite(array)):
        raise ExtractorError(f"extractor returned non-finite features in {context}")
    return array


def load_extractor(
    source: Path | str,
    *,
    device: str | torch.device = "cpu",
    expected_extractor_id: str | None = None,
    expected_dataset: str | None = None,
) -> LoadedExtractor:
    """Load and validate a frozen extractor directory produced by ``save_extractor``."""
    directory = Path(source)
    if not directory.is_dir():
        raise ExtractorError(f"missing extractor directory: {directory}")
    meta_path = directory / "meta.json"
    weights_path = directory / "weights.pt"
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
    if not weights_path.is_file():
        raise ExtractorError(f"missing extractor weights: {weights_path}")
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
    except TypeError:  # pragma: no cover - older torch without weights_only
        payload = torch.load(weights_path, map_location="cpu")
    except Exception as exc:
        raise ExtractorError(
            f"failed to load extractor weights from {weights_path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ExtractorError(f"invalid extractor payload in {weights_path}")
    if payload.get("format") != EXTRACTOR_FORMAT:
        raise ExtractorError(
            f"unexpected extractor format {payload.get('format')!r} in {weights_path}"
        )
    if int(payload.get("version", -1)) != EXTRACTOR_FORMAT_VERSION:
        raise ExtractorError(
            f"unsupported extractor checkpoint version {payload.get('version')!r} "
            f"in {weights_path}"
        )
    try:
        config = MNISTCNNConfig.from_dict(payload.get("config") or {})
    except ExtractorError as exc:
        raise ExtractorError(
            f"invalid extractor architecture in {weights_path}: {exc}"
        ) from exc
    recorded_architecture = metadata.get("architecture")
    if (
        recorded_architecture is not None
        and dict(recorded_architecture) != config.to_dict()
    ):
        raise ExtractorError(
            f"extractor metadata architecture mismatch in {meta_path}: "
            f"meta={recorded_architecture} weights={config.to_dict()}"
        )
    if (
        metadata.get("feature_dim") is not None
        and int(metadata["feature_dim"]) != config.feature_dim
    ):
        raise ExtractorError(
            f"extractor feature_dim mismatch in {meta_path}: "
            f"meta={metadata['feature_dim']} weights={config.feature_dim}"
        )
    if metadata.get("input_shape") is not None and tuple(
        int(dim) for dim in metadata["input_shape"]
    ) != tuple(config.input_shape):
        raise ExtractorError(
            f"extractor input_shape mismatch in {meta_path}: "
            f"meta={metadata['input_shape']} weights={list(config.input_shape)}"
        )
    _extract_normalization(
        metadata.get("preprocessing"),
        channels=int(config.input_shape[0]),
        context=str(meta_path),
    )
    raw_state = payload.get("state_dict")
    if not isinstance(raw_state, dict) or not raw_state:
        raise ExtractorError(f"extractor checkpoint has no state_dict: {weights_path}")
    state_dict: dict[str, torch.Tensor] = {}
    for key, tensor in raw_state.items():
        if not isinstance(tensor, torch.Tensor):
            raise ExtractorError(
                f"invalid state_dict entry {key!r} in {weights_path}: "
                f"expected Tensor, got {type(tensor).__name__}"
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise ExtractorError(
                f"non-finite extractor weights in {weights_path}: tensor {key!r}"
            )
        state_dict[key] = tensor
    model = MNISTCNN(config)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise ExtractorError(
            f"extractor state_dict mismatch in {weights_path}: {exc}"
        ) from exc
    actual_hash = state_dict_weights_hash(model.state_dict())
    expected_hash = metadata.get("weights_hash")
    if expected_hash is not None and str(expected_hash) != actual_hash:
        raise ExtractorError(
            f"extractor weights hash mismatch in {weights_path}: "
            f"expected {expected_hash}, got {actual_hash}"
        )
    metadata["weights_hash"] = actual_hash
    resolved_device = resolve_device(device)
    model.to(resolved_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return LoadedExtractor(
        model=model,
        config=config,
        metadata=metadata,
        weights_path=weights_path,
        weights_sha256=actual_sha,
        device=resolved_device,
    )


__all__ = [
    "EXTRACTOR_FORMAT",
    "EXTRACTOR_FORMAT_VERSION",
    "EXTRACTOR_VERSION",
    "MNISTCNN",
    "MNIST_EXTRACTOR_ID",
    "MNIST_FEATURE_DIM",
    "MNIST_INPUT_SHAPE",
    "MNIST_MEAN",
    "MNIST_NUM_CLASSES",
    "MNIST_STD",
    "ExtractorError",
    "LoadedExtractor",
    "MNISTCNNConfig",
    "TrainedExtractor",
    "extract_features",
    "load_extractor",
    "preprocessing_metadata",
    "save_extractor",
    "train_mnist_extractor",
]
