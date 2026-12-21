"""Deterministic autoencoder, frozen codec artifacts and train-only scaling.

The codec is a deterministic MLP with smooth GELU activations and no dropout
or batch normalization.  Training uses only the train split for optimization
and the validation split for checkpoint selection; the test split stays
untouched until encoding/evaluation.  Normalization statistics are computed
from train latents only: ``mu = mean(z_train)`` and
``s2 = E_train ||z - mu||^2 / D`` with ``z_norm = (z - mu) / s`` where
``s = sqrt(s2)``.
"""

from __future__ import annotations

import hashlib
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

from .common import (
    atomic_save_npz,
    config_hash,
    resolve_device,
    set_seed,
)


class CodecError(RuntimeError):
    """Raised for missing/corrupt weights and invalid codec numerics."""


def _activation_module(name: str) -> nn.Module:
    key = str(name).lower()
    if key == "gelu":
        return nn.GELU()
    if key == "silu":
        return nn.SiLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "relu":
        return nn.ReLU()
    if key in {"none", "identity"}:
        return nn.Identity()
    raise CodecError(f"unsupported activation: {name!r}")


def _output_activation_module(name: str) -> nn.Module:
    key = str(name).lower()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key in {"none", "identity"}:
        return nn.Identity()
    raise CodecError(f"unsupported output activation: {name!r}")


@dataclass(frozen=True)
class AutoencoderConfig:
    """Architecture specification saved with every frozen codec."""

    dataset: str
    input_shape: tuple[int, int, int]
    latent_dim: int
    hidden_dims: tuple[int, ...] = (256, 128)
    architecture: str = "mlp_ae_v1"
    activation: str = "gelu"
    output_activation: str = "sigmoid"

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset", str(self.dataset).lower())
        object.__setattr__(
            self,
            "input_shape",
            tuple(int(dim) for dim in self.input_shape),
        )
        object.__setattr__(
            self,
            "hidden_dims",
            tuple(int(dim) for dim in self.hidden_dims),
        )
        if self.architecture != "mlp_ae_v1":
            raise CodecError(f"unsupported architecture: {self.architecture!r}")
        if len(self.input_shape) != 3:
            raise CodecError(
                f"input_shape must have 3 dims (C, H, W), got {self.input_shape}"
            )
        channels, height, width = self.input_shape
        if channels < 1 or height < 1 or width < 1:
            raise CodecError(f"invalid input_shape: {self.input_shape}")
        if int(self.latent_dim) < 1:
            raise CodecError(f"latent_dim must be positive, got {self.latent_dim}")
        if not self.hidden_dims or any(dim < 1 for dim in self.hidden_dims):
            raise CodecError(
                f"hidden_dims must be a non-empty list of positive ints, "
                f"got {self.hidden_dims}"
            )
        _activation_module(self.activation)
        _output_activation_module(self.output_activation)

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "dataset": self.dataset,
            "input_shape": list(self.input_shape),
            "latent_dim": int(self.latent_dim),
            "hidden_dims": list(self.hidden_dims),
            "activation": self.activation,
            "output_activation": self.output_activation,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AutoencoderConfig:
        if not isinstance(payload, dict):
            raise CodecError("codec architecture payload must be a dict")
        try:
            return cls(
                dataset=payload["dataset"],
                input_shape=tuple(payload["input_shape"]),
                latent_dim=int(payload["latent_dim"]),
                hidden_dims=tuple(payload.get("hidden_dims", (256, 128))),
                architecture=payload.get("architecture", "mlp_ae_v1"),
                activation=payload.get("activation", "gelu"),
                output_activation=payload.get("output_activation", "sigmoid"),
            )
        except KeyError as exc:
            raise CodecError(f"codec architecture missing key: {exc}") from exc

    @property
    def input_dim(self) -> int:
        channels, height, width = self.input_shape
        return int(channels * height * width)


class Autoencoder(nn.Module):
    """Deterministic MLP autoencoder with smooth activations and no dropout."""

    def __init__(self, config: AutoencoderConfig) -> None:
        super().__init__()
        self.config = config
        encoder_layers: list[nn.Module] = []
        previous = config.input_dim
        for hidden in config.hidden_dims:
            encoder_layers.append(nn.Linear(previous, hidden))
            encoder_layers.append(_activation_module(config.activation))
            previous = hidden
        encoder_layers.append(nn.Linear(previous, config.latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers: list[nn.Module] = []
        previous = config.latent_dim
        for hidden in reversed(config.hidden_dims):
            decoder_layers.append(nn.Linear(previous, hidden))
            decoder_layers.append(_activation_module(config.activation))
            previous = hidden
        decoder_layers.append(nn.Linear(previous, config.input_dim))
        decoder_layers.append(_output_activation_module(config.output_activation))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        flat = images.reshape(images.shape[0], -1)
        return self.encoder(flat)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        flat = self.decoder(latents)
        return flat.reshape(-1, *self.config.input_shape)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(images))


def state_dict_weights_hash(state_dict: dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over tensor names, dtypes, shapes and bytes."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key]
        cpu = tensor.detach().to("cpu").contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(cpu.dtype).encode("utf-8"))
        digest.update(str(tuple(cpu.shape)).encode("utf-8"))
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def _validate_image_batch(
    images: np.ndarray, config: AutoencoderConfig, *, context: str
) -> np.ndarray:
    array = np.asarray(images)
    if array.ndim != 4:
        raise CodecError(
            f"expected images with shape (N, C, H, W) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if tuple(array.shape[1:]) != tuple(config.input_shape):
        raise CodecError(
            f"image shape mismatch in {context}: expected (N, "
            f"{', '.join(str(d) for d in config.input_shape)}), "
            f"got {tuple(array.shape)}"
        )
    array = np.ascontiguousarray(array, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise CodecError(f"non-finite image values in {context}")
    return array


def _validate_latents(
    latents: np.ndarray, latent_dim: int, *, context: str
) -> np.ndarray:
    array = np.asarray(latents)
    if array.ndim != 2:
        raise CodecError(
            f"expected latents with shape (N, D) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if array.shape[1] != int(latent_dim):
        raise CodecError(
            f"latent dimension mismatch in {context}: expected D={latent_dim}, "
            f"got shape {tuple(array.shape)}"
        )
    array = np.ascontiguousarray(array, dtype=np.float32)
    if array.size and not np.all(np.isfinite(array)):
        raise CodecError(f"non-finite latent values in {context}")
    return array


def encode_images(
    model: Autoencoder,
    images: np.ndarray,
    *,
    device: str | torch.device | None = None,
    batch_size: int = 256,
    context: str = "encode",
) -> np.ndarray:
    """Encode (N, C, H, W) float32 images into (N, D) float32 latents."""
    if int(batch_size) < 1:
        raise CodecError(f"batch_size must be positive, got {batch_size}")
    config = model.config
    array = _validate_image_batch(images, config, context=context)
    if len(array) == 0:
        return np.zeros((0, config.latent_dim), dtype=np.float32)
    if device is None:
        parameter = next(model.parameters(), None)
        resolved = parameter.device if parameter is not None else torch.device("cpu")
    else:
        resolved = resolve_device(device)
    was_training = model.training
    model.eval()
    output = np.empty((len(array), config.latent_dim), dtype=np.float32)
    try:
        with torch.no_grad():
            for start in range(0, len(array), int(batch_size)):
                stop = min(start + int(batch_size), len(array))
                batch = torch.from_numpy(array[start:stop]).to(resolved)
                encoded = model.encode(batch)
                if not bool(torch.isfinite(encoded).all().item()):
                    raise CodecError(
                        f"non-finite latent values in {context} "
                        f"(samples {start}:{stop})"
                    )
                output[start:stop] = encoded.to(dtype=torch.float32).cpu().numpy()
    finally:
        if was_training:
            model.train()
    return output


def decode_latents(
    model: Autoencoder,
    latents: np.ndarray,
    *,
    device: str | torch.device | None = None,
    batch_size: int = 256,
    context: str = "decode",
) -> np.ndarray:
    """Decode (N, D) latents into (N, C, H, W) float32 reconstructions."""
    if int(batch_size) < 1:
        raise CodecError(f"batch_size must be positive, got {batch_size}")
    config = model.config
    array = _validate_latents(latents, config.latent_dim, context=context)
    if len(array) == 0:
        return np.zeros((0, *config.input_shape), dtype=np.float32)
    if device is None:
        parameter = next(model.parameters(), None)
        resolved = parameter.device if parameter is not None else torch.device("cpu")
    else:
        resolved = resolve_device(device)
    was_training = model.training
    model.eval()
    output = np.empty((len(array), *config.input_shape), dtype=np.float32)
    try:
        with torch.no_grad():
            for start in range(0, len(array), int(batch_size)):
                stop = min(start + int(batch_size), len(array))
                batch = torch.from_numpy(array[start:stop]).to(resolved)
                decoded = model.decode(batch)
                if not bool(torch.isfinite(decoded).all().item()):
                    raise CodecError(
                        f"non-finite reconstruction in {context} "
                        f"(samples {start}:{stop})"
                    )
                output[start:stop] = decoded.to(dtype=torch.float32).cpu().numpy()
    finally:
        if was_training:
            model.train()
    return output


def _build_metadata(
    config: AutoencoderConfig,
    weights_hash: str,
    *,
    seed: int,
    split_id: str | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    architecture = config.to_dict()
    architecture_hash = config_hash(architecture)
    model_id = (
        f"codec_{config.dataset}_D{config.latent_dim}_"
        f"{architecture_hash[:8]}_{weights_hash[:8]}"
    )
    metadata: dict[str, Any] = {
        "format_version": 1,
        "model_id": model_id,
        "codec_id": model_id,
        "architecture": architecture,
        "architecture_hash": architecture_hash,
        "weights_hash": weights_hash,
        "dataset": config.dataset,
        "latent_dim": int(config.latent_dim),
        "input_shape": list(config.input_shape),
        "seed": int(seed),
        "split_id": split_id,
    }
    if extra:
        metadata.update(extra)
    return metadata


@dataclass
class TrainedCodec:
    """Result of deterministic training with validation checkpoint selection."""

    model: Autoencoder
    config: AutoencoderConfig
    metadata: dict[str, Any]
    history: list[dict[str, Any]]
    best_epoch: int
    best_val_loss: float
    train_seconds: float


def train_autoencoder(
    train_images: np.ndarray,
    val_images: np.ndarray,
    config: AutoencoderConfig,
    *,
    device: str | torch.device = "cpu",
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
    split_id: str | None = None,
) -> TrainedCodec:
    """Train on train_images, select the best checkpoint by val MSE."""
    if isinstance(epochs, bool) or int(epochs) < 1:
        raise CodecError(f"epochs must be a positive integer, got {epochs}")
    if isinstance(batch_size, bool) or int(batch_size) < 1:
        raise CodecError(f"batch_size must be a positive integer, got {batch_size}")
    if not np.isfinite(learning_rate) or float(learning_rate) <= 0.0:
        raise CodecError(f"learning_rate must be positive, got {learning_rate}")
    if not np.isfinite(weight_decay) or float(weight_decay) < 0.0:
        raise CodecError(f"weight_decay must be non-negative, got {weight_decay}")
    context_suffix = f"split_id={split_id}" if split_id else "training"
    train = _validate_image_batch(
        train_images, config, context=f"train images ({context_suffix})"
    )
    val = _validate_image_batch(
        val_images, config, context=f"val images ({context_suffix})"
    )
    if len(train) == 0:
        raise CodecError(f"empty train split ({context_suffix})")
    if len(val) == 0:
        raise CodecError(f"empty val split ({context_suffix})")

    resolved_device = resolve_device(device)
    set_seed(int(seed))
    model = Autoencoder(config).to(resolved_device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    shuffle_generator = torch.Generator(device="cpu")
    shuffle_generator.manual_seed(int(seed) & ((1 << 63) - 1))

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    started = time.perf_counter()

    for epoch in range(1, int(epochs) + 1):
        epoch_started = time.perf_counter()
        permutation = torch.randperm(len(train), generator=shuffle_generator).numpy()
        model.train()
        loss_sum = 0.0
        seen = 0
        for start in range(0, len(train), int(batch_size)):
            indices = permutation[start : start + int(batch_size)]
            batch_np = np.ascontiguousarray(train[indices], dtype=np.float32)
            batch = torch.from_numpy(batch_np).to(resolved_device)
            optimizer.zero_grad(set_to_none=True)
            recon = model(batch)
            loss = F.mse_loss(recon, batch, reduction="mean")
            if not bool(torch.isfinite(loss).all().item()):
                raise CodecError(
                    f"non-finite training loss at epoch {epoch} "
                    f"batch {start // int(batch_size)} ({context_suffix})"
                )
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(indices)
            seen += len(indices)
        train_loss = loss_sum / max(seen, 1)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for start in range(0, len(val), int(batch_size)):
                stop = min(start + int(batch_size), len(val))
                batch = torch.from_numpy(
                    np.ascontiguousarray(val[start:stop], dtype=np.float32)
                ).to(resolved_device)
                recon = model(batch)
                loss = F.mse_loss(recon, batch, reduction="mean")
                if not bool(torch.isfinite(loss).all().item()):
                    raise CodecError(
                        f"non-finite validation loss at epoch {epoch} "
                        f"({context_suffix})"
                    )
                val_loss_sum += float(loss.item()) * (stop - start)
        val_loss = val_loss_sum / len(val)
        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise CodecError(
                f"non-finite epoch loss at epoch {epoch} ({context_suffix})"
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "epoch_seconds": float(time.perf_counter() - epoch_started),
            }
        )
        if val_loss < best_val_loss:
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_state = {
                key: value.detach().to("cpu").clone()
                for key, value in model.state_dict().items()
            }

    train_seconds = float(time.perf_counter() - started)
    if best_state is None:
        raise CodecError(f"training produced no finite checkpoint ({context_suffix})")
    model.load_state_dict(best_state)
    model.to(resolved_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    weights_hash = state_dict_weights_hash(
        {key: value.to("cpu") for key, value in best_state.items()}
    )
    metadata = _build_metadata(
        config,
        weights_hash,
        seed=int(seed),
        split_id=split_id,
        extra={
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "train_seconds": float(train_seconds),
            "validation_metric": "mse",
        },
    )
    return TrainedCodec(
        model=model,
        config=config,
        metadata=metadata,
        history=history,
        best_epoch=int(best_epoch),
        best_val_loss=float(best_val_loss),
        train_seconds=float(train_seconds),
    )


def save_codec(
    path: Path | str,
    model: Autoencoder,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically save frozen weights, architecture and metadata to ``path``."""
    target = Path(path)
    state_dict = {
        key: value.detach().to("cpu").clone()
        for key, value in model.state_dict().items()
    }
    for key, tensor in state_dict.items():
        if not bool(torch.isfinite(tensor).all().item()):
            raise CodecError(
                f"refusing to save non-finite codec weights to {target}: tensor {key!r}"
            )
    weights_hash = state_dict_weights_hash(state_dict)
    payload_metadata = dict(metadata or {})
    existing_hash = payload_metadata.get("weights_hash")
    if existing_hash is not None and existing_hash != weights_hash:
        raise CodecError(
            f"codec metadata weights_hash does not match model state for {target}: "
            f"metadata={existing_hash} actual={weights_hash}"
        )
    if existing_hash is None:
        payload_metadata = _build_metadata(
            model.config,
            weights_hash,
            seed=int(payload_metadata.get("seed", 0)),
            split_id=payload_metadata.get("split_id"),
            extra={
                key: value
                for key, value in payload_metadata.items()
                if key
                not in {
                    "format_version",
                    "model_id",
                    "codec_id",
                    "architecture",
                    "architecture_hash",
                    "weights_hash",
                    "dataset",
                    "latent_dim",
                    "input_shape",
                    "seed",
                    "split_id",
                }
            },
        )
    payload = {
        "format_version": 1,
        "architecture": model.config.to_dict(),
        "state_dict": state_dict,
        "metadata": payload_metadata,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".pt", dir=str(target.parent)
    )
    os.close(fd)
    try:
        with Path(tmp_name).open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return target


@dataclass
class LoadedCodec:
    """Frozen codec reloaded from ``codec.pt`` with inference helpers."""

    model: Autoencoder
    config: AutoencoderConfig
    metadata: dict[str, Any]
    weights_path: Path
    device: torch.device

    @property
    def model_id(self) -> str:
        return str(self.metadata.get("model_id", ""))

    @property
    def weights_hash(self) -> str:
        return str(self.metadata.get("weights_hash", ""))

    def encode(
        self,
        images: np.ndarray,
        *,
        batch_size: int = 256,
        context: str = "encode",
    ) -> np.ndarray:
        return encode_images(
            self.model,
            images,
            device=self.device,
            batch_size=batch_size,
            context=f"{context} [{self.weights_path}]",
        )

    def decode(
        self,
        latents: np.ndarray,
        *,
        batch_size: int = 256,
        context: str = "decode",
    ) -> np.ndarray:
        return decode_latents(
            self.model,
            latents,
            device=self.device,
            batch_size=batch_size,
            context=f"{context} [{self.weights_path}]",
        )


def load_codec(path: Path | str, *, device: str | torch.device = "cpu") -> LoadedCodec:
    """Load and validate frozen codec weights from a file or directory."""
    source = Path(path)
    weights_path = source / "codec.pt" if source.is_dir() else source
    if not weights_path.is_file():
        raise CodecError(f"missing codec weights: {weights_path}")
    try:
        payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CodecError(
            f"failed to load codec weights from {weights_path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise CodecError(f"invalid codec payload (not a dict) in {weights_path}")
    if "architecture" not in payload or "state_dict" not in payload:
        raise CodecError(
            f"invalid codec payload in {weights_path}: missing architecture/state_dict"
        )
    try:
        config = AutoencoderConfig.from_dict(payload["architecture"])
    except CodecError as exc:
        raise CodecError(
            f"invalid codec architecture in {weights_path}: {exc}"
        ) from exc
    raw_state = payload["state_dict"]
    if not isinstance(raw_state, dict):
        raise CodecError(f"invalid state_dict in {weights_path}")
    for key, tensor in raw_state.items():
        if not isinstance(tensor, torch.Tensor):
            raise CodecError(
                f"invalid state_dict entry {key!r} in {weights_path}: "
                f"expected Tensor, got {type(tensor).__name__}"
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise CodecError(
                f"non-finite codec weights in {weights_path}: tensor {key!r}"
            )
    metadata = payload.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    model = Autoencoder(config)
    try:
        model.load_state_dict(raw_state, strict=True)
    except Exception as exc:
        raise CodecError(f"codec state_dict mismatch in {weights_path}: {exc}") from exc
    actual_hash = state_dict_weights_hash(model.state_dict())
    expected_hash = metadata.get("weights_hash")
    if expected_hash is None:
        metadata = _build_metadata(
            config,
            actual_hash,
            seed=int(metadata.get("seed", 0)),
            split_id=metadata.get("split_id"),
            extra={
                key: value
                for key, value in metadata.items()
                if key
                not in {
                    "format_version",
                    "model_id",
                    "codec_id",
                    "architecture",
                    "architecture_hash",
                    "weights_hash",
                    "dataset",
                    "latent_dim",
                    "input_shape",
                    "seed",
                    "split_id",
                }
            },
        )
    elif expected_hash != actual_hash:
        raise CodecError(
            f"codec weights hash mismatch in {weights_path}: "
            f"expected {expected_hash}, got {actual_hash}"
        )
    resolved_device = resolve_device(device)
    model.to(resolved_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return LoadedCodec(
        model=model,
        config=config,
        metadata=metadata,
        weights_path=weights_path,
        device=resolved_device,
    )


@dataclass(frozen=True)
class NormalizationStats:
    """Train-only latent centering and global scalar scale."""

    mu: np.ndarray
    s2: float
    scale: float
    latent_dim: int
    n_train: int
    split_id: str | None = None

    def __post_init__(self) -> None:
        mu = np.asarray(self.mu, dtype=np.float64)
        if mu.ndim != 1 or len(mu) != int(self.latent_dim):
            raise CodecError(
                f"normalization mu shape {tuple(mu.shape)} does not match "
                f"latent_dim={self.latent_dim}"
            )
        if not np.all(np.isfinite(mu)):
            raise CodecError("non-finite normalization mean")
        s2 = float(self.s2)
        scale = float(self.scale)
        if not np.isfinite(s2) or s2 <= 0.0:
            raise CodecError(f"degenerate normalization scale s2={self.s2!r}")
        if not np.isfinite(scale) or scale <= 0.0:
            raise CodecError(f"degenerate normalization scale s={self.scale!r}")
        expected_scale = float(np.sqrt(s2))
        if not np.isclose(scale, expected_scale, rtol=1e-9, atol=1e-12):
            raise CodecError(
                f"inconsistent normalization scale: s={scale}, sqrt(s2)={expected_scale}"
            )
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "s2", s2)
        object.__setattr__(self, "scale", scale)

    def normalize(
        self, latents: np.ndarray, *, context: str = "normalize"
    ) -> np.ndarray:
        array = np.asarray(latents)
        if array.ndim < 1 or array.shape[-1] != self.latent_dim:
            raise CodecError(
                f"latent dimension mismatch in {context}: expected last dim "
                f"{self.latent_dim}, got shape {tuple(array.shape)}"
            )
        if not np.all(np.isfinite(array)):
            raise CodecError(f"non-finite latent values in {context}")
        return (array.astype(np.float64) - self.mu) / self.scale

    def denormalize(
        self, normalized: np.ndarray, *, context: str = "denormalize"
    ) -> np.ndarray:
        array = np.asarray(normalized)
        if array.ndim < 1 or array.shape[-1] != self.latent_dim:
            raise CodecError(
                f"latent dimension mismatch in {context}: expected last dim "
                f"{self.latent_dim}, got shape {tuple(array.shape)}"
            )
        if not np.all(np.isfinite(array)):
            raise CodecError(f"non-finite latent values in {context}")
        return self.mu + self.scale * array.astype(np.float64)

    def stats_hash(self) -> str:
        digest = hashlib.sha256()
        digest.update(np.asarray(self.mu, dtype="<f8").tobytes())
        digest.update(np.asarray(self.s2, dtype="<f8").tobytes())
        digest.update(str(int(self.latent_dim)).encode("utf-8"))
        return digest.hexdigest()

    @property
    def normalization_id(self) -> str:
        return f"norm_{self.stats_hash()[:16]}"


def compute_normalization(
    train_latents: np.ndarray,
    *,
    split_id: str | None = None,
    context: str = "train latents",
) -> NormalizationStats:
    """Compute train-only ``mu`` and ``s2 = E_train ||z - mu||^2 / D``."""
    array = np.asarray(train_latents)
    if array.ndim != 2:
        raise CodecError(
            f"expected 2-D train latents in {context}, got shape {tuple(array.shape)}"
        )
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise CodecError(
            f"empty train latents in {context}: shape {tuple(array.shape)}"
        )
    if not np.all(np.isfinite(array)):
        raise CodecError(
            f"non-finite train latents while computing normalization in {context}"
        )
    values = array.astype(np.float64)
    mu = values.mean(axis=0)
    centered = values - mu
    mean_squared_norm = float(np.mean(np.sum(centered**2, axis=1)))
    latent_dim = int(values.shape[1])
    s2 = mean_squared_norm / latent_dim
    if not np.isfinite(s2) or s2 <= 0.0:
        raise CodecError(
            f"degenerate normalization scale s2={s2!r} in {context} "
            f"(D={latent_dim}, N={len(values)})"
        )
    scale = float(np.sqrt(s2))
    if not np.isfinite(scale) or scale <= 0.0:
        raise CodecError(f"degenerate normalization scale s={scale!r} in {context}")
    return NormalizationStats(
        mu=mu,
        s2=float(s2),
        scale=scale,
        latent_dim=latent_dim,
        n_train=len(values),
        split_id=split_id,
    )


def save_normalization(path: Path | str, stats: NormalizationStats) -> Path:
    """Atomically save normalization statistics to ``normalization.npz``."""
    return atomic_save_npz(
        path,
        mu=np.asarray(stats.mu, dtype=np.float64),
        s2=np.float64(stats.s2),
        scale=np.float64(stats.scale),
        s=np.float64(stats.scale),
        D=np.int64(stats.latent_dim),
        n_train=np.int64(stats.n_train),
        split_id=np.array(stats.split_id or "", dtype="U"),
        normalization_id=np.array(stats.normalization_id, dtype="U"),
    )


def load_normalization(
    path: Path | str, *, expected_dim: int | None = None
) -> NormalizationStats:
    """Load and validate normalization statistics with path-localized errors."""
    source = Path(path)
    if not source.is_file():
        raise CodecError(f"missing normalization stats: {source}")
    try:
        with np.load(source, allow_pickle=False) as archive:
            keys = set(archive.files)
            if "mu" not in keys or "s2" not in keys:
                raise CodecError(
                    f"invalid normalization stats in {source}: missing mu/s2"
                )
            mu = np.asarray(archive["mu"], dtype=np.float64)
            s2_raw = np.asarray(archive["s2"], dtype=np.float64)
            scale_raw = (
                archive["scale"]
                if "scale" in keys
                else (archive["s"] if "s" in keys else None)
            )
            s_raw = archive["s"] if "s" in keys else None
            split_id = str(archive["split_id"].item()) if "split_id" in keys else None
            n_train = (
                int(np.asarray(archive["n_train"]).item()) if "n_train" in keys else 0
            )
            dim_raw = int(np.asarray(archive["D"]).item()) if "D" in keys else None
    except CodecError:
        raise
    except Exception as exc:
        raise CodecError(
            f"failed to load normalization stats from {source}: {exc}"
        ) from exc

    if mu.ndim != 1 or mu.size < 1:
        raise CodecError(
            f"invalid normalization mean shape {tuple(mu.shape)} in {source}"
        )
    if not np.all(np.isfinite(mu)):
        raise CodecError(f"non-finite normalization mean in {source}")
    if dim_raw is not None and dim_raw != mu.size:
        raise CodecError(
            f"inconsistent normalization dimension in {source}: "
            f"D={dim_raw} vs mu shape {tuple(mu.shape)}"
        )
    if expected_dim is not None and mu.size != int(expected_dim):
        raise CodecError(
            f"normalization dimension mismatch in {source}: expected "
            f"{expected_dim}, got {mu.size}"
        )
    if s2_raw.size != 1:
        raise CodecError(
            f"normalization s2 must be a scalar in {source}, got shape "
            f"{tuple(s2_raw.shape)}"
        )
    s2 = float(s2_raw.reshape(-1)[0])
    if not np.isfinite(s2) or s2 <= 0.0:
        raise CodecError(f"degenerate normalization scale s2={s2!r} in {source}")
    expected_scale = float(np.sqrt(s2))
    if scale_raw is not None:
        scale_arr = np.asarray(scale_raw, dtype=np.float64)
        if scale_arr.size != 1:
            raise CodecError(f"normalization scale must be a scalar in {source}")
        scale = float(scale_arr.reshape(-1)[0])
    else:
        scale = expected_scale
    if not np.isfinite(scale) or scale <= 0.0:
        raise CodecError(f"degenerate normalization scale s={scale!r} in {source}")
    if s_raw is not None:
        s_value = float(np.asarray(s_raw, dtype=np.float64).reshape(-1)[0])
        if not np.isfinite(s_value) or s_value <= 0.0:
            raise CodecError(
                f"degenerate normalization scale s={s_value!r} in {source}"
            )
        if not np.isclose(s_value, scale, rtol=1e-6, atol=1e-12):
            raise CodecError(
                f"inconsistent normalization scale in {source}: "
                f"s={s_value} vs scale={scale}"
            )
    if not np.isclose(scale, expected_scale, rtol=1e-6, atol=1e-12):
        raise CodecError(
            f"inconsistent normalization scale in {source}: "
            f"scale={scale} vs sqrt(s2)={expected_scale}"
        )
    try:
        return NormalizationStats(
            mu=mu,
            s2=s2,
            scale=scale,
            latent_dim=int(mu.size),
            n_train=n_train,
            split_id=split_id or None,
        )
    except CodecError as exc:
        raise CodecError(f"invalid normalization stats in {source}: {exc}") from exc


def check_normalization(
    train_latents: np.ndarray,
    stats: NormalizationStats,
    *,
    tolerance: float = 1e-4,
    context: str = "train latents",
) -> dict[str, Any]:
    """Check that normalized train latents have mean squared norm per dim ~ 1."""
    array = np.asarray(train_latents)
    if array.ndim != 2 or array.shape[1] != stats.latent_dim:
        raise CodecError(
            f"expected train latents with shape (N, {stats.latent_dim}) in "
            f"{context}, got {tuple(array.shape)}"
        )
    normalized = stats.normalize(array, context=context)
    mean_squared_per_dim = float(
        np.mean(np.sum(normalized.astype(np.float64) ** 2, axis=1)) / stats.latent_dim
    )
    if not np.isfinite(mean_squared_per_dim):
        raise CodecError(f"non-finite normalized mean squared length in {context}")
    abs_error = abs(mean_squared_per_dim - 1.0)
    return {
        "mean_squared_per_dim": mean_squared_per_dim,
        "expected": 1.0,
        "abs_error": float(abs_error),
        "tolerance": float(tolerance),
        "ok": bool(abs_error <= float(tolerance)),
        "n_train": len(array),
        "latent_dim": int(stats.latent_dim),
    }


def reconstruction_metrics(
    images: np.ndarray, reconstructions: np.ndarray, *, context: str = "reconstruction"
) -> dict[str, Any]:
    """Compute MSE/MAE/PSNR and finite/range checks for paired image arrays."""
    original = np.asarray(images)
    recon = np.asarray(reconstructions)
    if original.ndim != 4 or recon.ndim != 4:
        raise CodecError(
            f"expected (N, C, H, W) arrays in {context}, got "
            f"{tuple(original.shape)} and {tuple(recon.shape)}"
        )
    if original.shape != recon.shape:
        raise CodecError(
            f"reconstruction shape mismatch in {context}: "
            f"{tuple(original.shape)} vs {tuple(recon.shape)}"
        )
    if len(original) == 0:
        raise CodecError(f"empty image batch in {context}")
    original_f = original.astype(np.float64)
    recon_f = recon.astype(np.float64)
    if not np.all(np.isfinite(original_f)) or not np.all(np.isfinite(recon_f)):
        raise CodecError(f"non-finite values in reconstruction metrics ({context})")
    diff = recon_f - original_f
    mse = float(np.mean(diff**2))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(mse))
    max_abs = float(np.max(np.abs(diff)))
    psnr_db = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))
    if not all(np.isfinite(value) for value in (mse, mae, rmse, max_abs, psnr_db)):
        raise CodecError(f"non-finite reconstruction metrics ({context})")
    return {
        "n_samples": len(original),
        "shape": [int(dim) for dim in original.shape],
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "max_abs_error": max_abs,
        "psnr_db": psnr_db,
        "reconstruction_min": float(np.min(recon_f)),
        "reconstruction_max": float(np.max(recon_f)),
        "finite": True,
    }


def save_reconstruction_pairs(
    images: np.ndarray,
    reconstructions: np.ndarray,
    path: Path | str,
    *,
    max_pairs: int = 16,
    pixel_scale: int = 2,
    gap: int = 2,
    context: str = "reconstruction pairs",
) -> Path:
    """Save paired original (top row) and reconstruction (bottom row) PNG."""
    from PIL import Image

    original = np.asarray(images)
    recon = np.asarray(reconstructions)
    if original.ndim != 4 or recon.ndim != 4:
        raise CodecError(
            f"expected (N, C, H, W) arrays in {context}, got "
            f"{tuple(original.shape)} and {tuple(recon.shape)}"
        )
    if original.shape != recon.shape:
        raise CodecError(
            f"reconstruction shape mismatch in {context}: "
            f"{tuple(original.shape)} vs {tuple(recon.shape)}"
        )
    if len(original) == 0:
        raise CodecError(f"empty image batch in {context}")
    if not np.all(np.isfinite(original)) or not np.all(np.isfinite(recon)):
        raise CodecError(f"non-finite values in {context}")
    if int(max_pairs) < 1:
        raise CodecError(f"max_pairs must be positive in {context}")
    if int(pixel_scale) < 1 or int(gap) < 0:
        raise CodecError(
            f"pixel_scale must be >=1 and gap >=0 in {context}, got "
            f"pixel_scale={pixel_scale}, gap={gap}"
        )
    channels = int(original.shape[1])
    if channels not in (1, 3):
        raise CodecError(
            f"unsupported channel count {channels} in {context} (expected 1 or 3)"
        )
    n_pairs = min(int(max_pairs), len(original))
    scale = int(pixel_scale)
    spacing = int(gap)

    def _to_uint8(array: np.ndarray) -> np.ndarray:
        values = np.clip(
            np.rint(array[:n_pairs].astype(np.float64) * 255.0), 0.0, 255.0
        )
        return values.astype(np.uint8)

    originals_u8 = _to_uint8(original)
    recon_u8 = _to_uint8(recon)
    height = int(original.shape[2]) * scale
    width = int(original.shape[3]) * scale
    canvas_height = 2 * height + spacing
    canvas_width = n_pairs * width + (n_pairs - 1) * spacing
    if channels == 1:
        canvas = np.full((canvas_height, canvas_width), 255, dtype=np.uint8)
    else:
        canvas = np.full((canvas_height, canvas_width, 3), 255, dtype=np.uint8)

    for index in range(n_pairs):
        column = index * (width + spacing)
        if channels == 1:
            top = originals_u8[index, 0]
            bottom = recon_u8[index, 0]
        else:
            top = originals_u8[index].transpose(1, 2, 0)
            bottom = recon_u8[index].transpose(1, 2, 0)
        top_scaled = np.repeat(np.repeat(top, scale, axis=0), scale, axis=1)
        bottom_scaled = np.repeat(np.repeat(bottom, scale, axis=0), scale, axis=1)
        canvas[0:height, column : column + width] = top_scaled
        canvas[height + spacing : 2 * height + spacing, column : column + width] = (
            bottom_scaled
        )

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
