"""Latent normalizing-flow training, evaluation and frozen-codec loading.

This module owns the stable flow surface shared by later experiment tickets:

* ``load_codec_artifacts`` loads a frozen codec directory written by
  ``train-codec`` (weights, train-only normalization, split metadata, latents
  and sample IDs) and validates that every piece agrees.
* ``train_flow`` fits a :class:`image_generation.realnvp.RealNVP` on caller
  supplied target arrays (normalized latents for group A; later tickets can
  supply inflated target arrays for groups B/D) and selects the checkpoint by
  validation NLL per dimension.
* ``flow_nll_per_dim`` and ``flow_score`` evaluate and differentiate a flow on
  arbitrary batches of latents.
* ``save_flow_checkpoint`` / ``load_flow`` persist a self-describing
  ``checkpoint_best.pt`` containing the RealNVP weights plus metadata and a
  deterministic weights hash.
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

from .codec import (
    AutoencoderConfig,
    CodecError,
    LoadedCodec,
    NormalizationStats,
    load_codec,
    load_normalization,
    state_dict_weights_hash,
)
from .common import resolve_device
from .realnvp import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    RealNVP,
)

FLOW_CHECKPOINT_FILENAME = "checkpoint_best.pt"


class FlowError(RuntimeError):
    """Raised for invalid flow data, bad checkpoints or non-finite numerics."""


@dataclass
class TrainedFlow:
    """Result of deterministic flow training with validation selection."""

    model: RealNVP
    metadata: dict[str, Any]
    history: list[dict[str, Any]]
    best_epoch: int
    best_val_nll_per_dim: float
    train_seconds: float
    steps: int

    @property
    def weights_hash(self) -> str:
        return str(self.metadata["weights_hash"])

    @property
    def n_params(self) -> int:
        return int(self.metadata["n_params"])


@dataclass
class LoadedFlow:
    """A reloaded RealNVP checkpoint with validated metadata."""

    model: RealNVP
    metadata: dict[str, Any]
    weights_path: Path
    device: torch.device

    @property
    def config(self) -> dict[str, Any]:
        return self.model.config

    @property
    def flow_id(self) -> str:
        return str(self.metadata.get("flow_id", ""))

    @property
    def weights_hash(self) -> str:
        return str(self.metadata.get("weights_hash", ""))

    @property
    def n_params(self) -> int:
        return int(sum(parameter.numel() for parameter in self.model.parameters()))

    def forward(self, x: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward(x)

    def inverse(self, z: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.inverse(z)

    def log_prob(self, x: Any) -> torch.Tensor:
        return self.model.log_prob(x)

    def score(self, x: Any, *, create_graph: bool = False) -> torch.Tensor:
        return self.model.score(x, create_graph=create_graph)

    def sample(
        self,
        n_samples: int,
        *,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        return self.model.sample(
            n_samples, seed=seed, generator=generator, device=device
        )


@dataclass
class CodecArtifacts:
    """Frozen codec directory contents validated for downstream training."""

    codec_dir: Path
    codec: LoadedCodec
    config: AutoencoderConfig
    metadata: dict[str, Any]
    codec_json: dict[str, Any]
    normalization: NormalizationStats
    splits: dict[str, Any]
    raw_latents: dict[str, np.ndarray]
    normalized_latents: dict[str, np.ndarray]
    ids: dict[str, np.ndarray]

    @property
    def codec_id(self) -> str:
        return str(self.metadata.get("model_id", self.metadata.get("codec_id", "")))

    @property
    def dataset(self) -> str:
        return self.config.dataset

    @property
    def latent_dim(self) -> int:
        return int(self.config.latent_dim)

    @property
    def input_shape(self) -> tuple[int, int, int]:
        return tuple(self.config.input_shape)

    @property
    def split_id(self) -> str:
        return str(self.splits.get("split_id", ""))

    @property
    def split_seed(self) -> int:
        return int(self.splits.get("split_seed", 0))

    @property
    def ae_seed(self) -> int:
        value = self.codec_json.get("seed", self.metadata.get("seed", 0))
        return int(value)

    @property
    def normalization_id(self) -> str:
        return self.normalization.normalization_id

    @property
    def weights_hash(self) -> str:
        return self.codec.weights_hash


def normalize_dataset_name(dataset: str) -> str:
    key = str(dataset).lower()
    if key == "cifar-10":
        return "cifar10"
    return key


def default_flow_id(
    dataset: str,
    latent_dim: int,
    seed: int,
    *,
    inflation: str = "none",
) -> str:
    """Readable, stable identifier for the flow configuration."""
    if str(inflation) != "none":
        raise FlowError(
            f"inflation={inflation!r} is not implemented in this ticket; "
            "only inflation='none' (group A) is supported"
        )
    return (
        f"flow_A_{normalize_dataset_name(dataset)}_D{int(latent_dim)}_seed{int(seed)}"
    )


# ---------------------------------------------------------------------------
# Array / validation helpers
# ---------------------------------------------------------------------------


def _as_numpy(data: Any, *, name: str, context: str) -> np.ndarray:
    if isinstance(data, torch.Tensor):
        array = data.detach().to("cpu").numpy()
    else:
        array = np.asarray(data)
    if not np.all(np.isfinite(array)):
        raise FlowError(f"non-finite values in {name} ({context})")
    return array


def _validate_latent_batch(
    data: Any,
    dim: int | None,
    *,
    role: str,
    context: str,
) -> np.ndarray:
    array = _as_numpy(data, name=role, context=context)
    if array.ndim != 2:
        raise FlowError(
            f"expected 2-D {role} with shape (N, D) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if array.shape[0] == 0:
        raise FlowError(f"empty {role} in {context}")
    if dim is not None and array.shape[1] != int(dim):
        raise FlowError(
            f"latent dimension mismatch in {context}: expected D={dim}, "
            f"got {role} shape {tuple(array.shape)}"
        )
    array = np.ascontiguousarray(array, dtype=np.float32)
    if array.size and not np.all(np.isfinite(array)):
        raise FlowError(f"non-finite values in {role} after float32 cast ({context})")
    return array


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) < 1:
        raise FlowError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _finite_float(
    value: Any, name: str, *, minimum: float | None = None, strict: bool = False
) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise FlowError(f"{name} must be finite, got {value!r}")
    if minimum is not None:
        if strict and number <= minimum:
            raise FlowError(f"{name} must be > {minimum}, got {value!r}")
        if not strict and number < minimum:
            raise FlowError(f"{name} must be >= {minimum}, got {value!r}")
    return number


def _resolve_flow_model(flow: RealNVP | LoadedFlow) -> RealNVP:
    if isinstance(flow, LoadedFlow):
        return flow.model
    if isinstance(flow, RealNVP):
        return flow
    raise FlowError(
        f"expected a RealNVP model or LoadedFlow, got {type(flow).__name__}"
    )


def _model_dtype(model: RealNVP) -> torch.dtype:
    return next(model.parameters()).dtype


def _model_device(model: RealNVP) -> torch.device:
    return next(model.parameters()).device


def _evaluate_nll(
    model: RealNVP,
    data: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    context: str,
) -> float:
    was_training = model.training
    model.eval()
    log_prob_sum = 0.0
    total = 0
    try:
        with torch.no_grad():
            for start in range(0, len(data), batch_size):
                stop = min(start + batch_size, len(data))
                batch = torch.from_numpy(
                    np.ascontiguousarray(data[start:stop], dtype=np.float32)
                ).to(device=device, dtype=_model_dtype(model))
                log_prob = model.log_prob(batch)
                if not bool(torch.isfinite(log_prob).all().item()):
                    raise FlowError(
                        f"non-finite log probability in {context} "
                        f"(samples {start}:{stop})"
                    )
                log_prob_sum += float(log_prob.sum().item())
                total += stop - start
    finally:
        if was_training:
            model.train()
    nll = -log_prob_sum / max(total, 1) / model.dim
    if not np.isfinite(nll):
        raise FlowError(f"non-finite NLL in {context}")
    return float(nll)


# ---------------------------------------------------------------------------
# Training / evaluation API
# ---------------------------------------------------------------------------


def train_flow(
    train_data: Any,
    val_data: Any,
    *,
    dim: int | None = None,
    epochs: int = 10,
    max_steps: int | None = None,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    n_layers: int = 4,
    hidden_dim: int = 64,
    activation: str = "silu",
    scale_limit: float = 2.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    grad_clip: float | None = None,
    inflation: str = "none",
    flow_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> TrainedFlow:
    """Train a RealNVP on ``train_data`` and select by validation NLL.

    ``train_data`` / ``val_data`` are normalized latent targets shaped
    ``(N, D)``.  Passing arbitrary target arrays is the extension point for
    later inflation-trained groups; this ticket only implements
    ``inflation="none"``.
    """
    if str(inflation) != "none":
        raise FlowError(
            f"inflation={inflation!r} is not implemented in this ticket; "
            "only inflation='none' (group A) is supported"
        )
    epochs = _positive_int(epochs, "epochs")
    batch_size = _positive_int(batch_size, "batch_size")
    if max_steps is not None:
        max_steps = _positive_int(max_steps, "max_steps")
    learning_rate = _finite_float(
        learning_rate, "learning_rate", minimum=0.0, strict=True
    )
    weight_decay = _finite_float(weight_decay, "weight_decay", minimum=0.0)
    scale_limit = _finite_float(scale_limit, "scale_limit", minimum=0.0, strict=True)
    if grad_clip is not None:
        grad_clip = _finite_float(grad_clip, "grad_clip", minimum=0.0, strict=True)

    context = f"train_flow seed={seed}"
    train_target = _validate_latent_batch(
        train_data, dim, role="train_data", context=context
    )
    inferred_dim = int(train_target.shape[1])
    if inferred_dim < 2:
        raise FlowError(f"RealNVP requires dim >= 2, got {inferred_dim}")
    val_target = _validate_latent_batch(
        val_data, inferred_dim, role="val_data", context=context
    )

    resolved_device = resolve_device(device)
    model = RealNVP(
        dim=inferred_dim,
        n_layers=int(n_layers),
        hidden_dim=int(hidden_dim),
        activation=activation,
        scale_limit=scale_limit,
        seed=int(seed),
        dtype=dtype,
        device=resolved_device,
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    shuffle_generator = torch.Generator(device="cpu")
    shuffle_generator.manual_seed(int(seed) & ((1 << 63) - 1))

    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    global_steps = 0
    started = time.perf_counter()
    stop = False

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        permutation = torch.randperm(
            len(train_target), generator=shuffle_generator
        ).numpy()
        model.train()
        loss_sum = 0.0
        seen = 0
        epoch_steps = 0
        for start in range(0, len(train_target), batch_size):
            if max_steps is not None and global_steps >= max_steps:
                stop = True
                break
            indices = permutation[start : start + batch_size]
            batch = torch.from_numpy(
                np.ascontiguousarray(train_target[indices], dtype=np.float32)
            ).to(device=resolved_device, dtype=_model_dtype(model))
            optimizer.zero_grad(set_to_none=True)
            log_prob = model.log_prob(batch)
            if not bool(torch.isfinite(log_prob).all().item()):
                raise FlowError(
                    f"non-finite training log probability at epoch {epoch} "
                    f"step {global_steps + 1} ({context})"
                )
            loss = -log_prob.mean() / model.dim
            if not bool(torch.isfinite(loss).all().item()):
                raise FlowError(
                    f"non-finite training loss at epoch {epoch} "
                    f"step {global_steps + 1} ({context})"
                )
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and not bool(
                    torch.isfinite(parameter.grad).all().item()
                ):
                    raise FlowError(
                        f"non-finite gradient for parameter {name!r} at epoch "
                        f"{epoch} step {global_steps + 1} ({context})"
                    )
            optimizer.step()
            for name, parameter in model.named_parameters():
                if not bool(torch.isfinite(parameter).all().item()):
                    raise FlowError(
                        f"non-finite parameter {name!r} after optimizer step at "
                        f"epoch {epoch} step {global_steps + 1} ({context})"
                    )
            loss_sum += float(loss.item()) * len(indices)
            seen += len(indices)
            epoch_steps += 1
            global_steps += 1
            if max_steps is not None and global_steps >= max_steps:
                stop = True
                break
        if seen == 0:
            break
        train_nll = loss_sum / seen
        if not np.isfinite(train_nll):
            raise FlowError(f"non-finite epoch train NLL at epoch {epoch} ({context})")
        val_nll = _evaluate_nll(
            model,
            val_target,
            batch_size=batch_size,
            device=resolved_device,
            context=f"{context} epoch {epoch} validation",
        )
        model.train()
        epoch_seconds = float(time.perf_counter() - epoch_started)
        history.append(
            {
                "epoch": epoch,
                "steps": epoch_steps,
                "global_step": global_steps,
                "train_nll_per_dim": float(train_nll),
                "val_nll_per_dim": float(val_nll),
                "epoch_seconds": epoch_seconds,
            }
        )
        if val_nll < best_val:
            best_val = float(val_nll)
            best_epoch = epoch
            best_state = {
                key: value.detach().to("cpu").clone()
                for key, value in model.state_dict().items()
            }
        if stop:
            break

    train_seconds = float(time.perf_counter() - started)
    if best_state is None:
        raise FlowError(f"flow training produced no finite checkpoint ({context})")
    model.load_state_dict(best_state)
    model.to(resolved_device)
    model.eval()
    weights_hash = state_dict_weights_hash(
        {key: value.to("cpu") for key, value in best_state.items()}
    )
    n_params = int(sum(parameter.numel() for parameter in model.parameters()))
    extra = dict(metadata or {})
    if flow_id is not None:
        extra["flow_id"] = str(flow_id)
    training_fields: dict[str, Any] = {
        "format_version": 1,
        "weights_hash": weights_hash,
        "architecture": model.config,
        "dim": inferred_dim,
        "n_params": n_params,
        "best_epoch": int(best_epoch),
        "best_val_nll_per_dim": float(best_val),
        "epochs": epochs,
        "max_steps": max_steps,
        "steps": int(global_steps),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "seed": int(seed),
        "inflation": str(inflation),
        "validation_metric": "val_nll_per_dim",
        "train_seconds": train_seconds,
        "dtype": str(_model_dtype(model)).replace("torch.", ""),
        "final_epoch_train_nll_per_dim": float(history[-1]["train_nll_per_dim"]),
        "final_epoch_val_nll_per_dim": float(history[-1]["val_nll_per_dim"]),
    }
    if extra.get("flow_id"):
        training_fields["flow_id"] = str(extra["flow_id"])
    merged_metadata: dict[str, Any] = {**extra, **training_fields}
    return TrainedFlow(
        model=model,
        metadata=merged_metadata,
        history=history,
        best_epoch=int(best_epoch),
        best_val_nll_per_dim=float(best_val),
        train_seconds=train_seconds,
        steps=int(global_steps),
    )


def flow_nll_per_dim(
    flow: RealNVP | LoadedFlow,
    data: Any,
    *,
    batch_size: int = 256,
    context: str = "flow nll",
) -> float:
    """Full change-of-variables NLL per dimension for a batch of latents."""
    model = _resolve_flow_model(flow)
    batch_size = _positive_int(batch_size, "batch_size")
    array = _as_numpy(data, name="data", context=context)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise FlowError(
            f"expected input with shape (N, {model.dim}) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    if array.shape[1] != model.dim:
        raise FlowError(
            f"latent dimension mismatch in {context}: expected D={model.dim}, "
            f"got shape {tuple(array.shape)}"
        )
    if len(array) == 0:
        raise FlowError(f"empty input in {context}")
    target = np.ascontiguousarray(array, dtype=np.float32)
    if not np.all(np.isfinite(target)):
        raise FlowError(f"non-finite input in {context}")
    return _evaluate_nll(
        model,
        target,
        batch_size=batch_size,
        device=_model_device(model),
        context=context,
    )


def flow_score(
    flow: RealNVP | LoadedFlow,
    data: Any,
    *,
    batch_size: int = 256,
    context: str = "flow score",
) -> np.ndarray:
    """Input gradient ``grad_x log q_theta(x)`` including the logdet term."""
    model = _resolve_flow_model(flow)
    batch_size = _positive_int(batch_size, "batch_size")
    array = _as_numpy(data, name="data", context=context)
    if array.ndim == 1:
        if array.shape[0] != model.dim:
            raise FlowError(
                f"expected input with trailing dimension {model.dim} in {context}, "
                f"got shape {tuple(array.shape)}"
            )
        tensor = torch.as_tensor(
            array, dtype=_model_dtype(model), device=_model_device(model)
        )
        gradient = model.score(tensor)
        if not bool(torch.isfinite(gradient).all().item()):
            raise FlowError(f"non-finite score output in {context}")
        return gradient.detach().to("cpu").numpy()
    if array.ndim != 2 or array.shape[1] != model.dim or len(array) == 0:
        raise FlowError(
            f"expected non-empty input with shape (N, {model.dim}) in {context}, "
            f"got shape {tuple(array.shape)}"
        )
    chunks: list[np.ndarray] = []
    for start in range(0, len(array), batch_size):
        stop = min(start + batch_size, len(array))
        batch = torch.as_tensor(
            np.ascontiguousarray(array[start:stop], dtype=np.float32),
            dtype=_model_dtype(model),
            device=_model_device(model),
        )
        gradient = model.score(batch)
        if not bool(torch.isfinite(gradient).all().item()):
            raise FlowError(
                f"non-finite score output in {context} (samples {start}:{stop})"
            )
        chunks.append(gradient.detach().to("cpu").numpy())
    return np.concatenate(chunks, axis=0)


# ---------------------------------------------------------------------------
# Checkpoint save / load
# ---------------------------------------------------------------------------


def save_flow_checkpoint(
    path: Path | str,
    model: RealNVP,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a self-describing RealNVP checkpoint and metadata."""
    if not isinstance(model, RealNVP):
        raise FlowError(f"expected a RealNVP model to save, got {type(model).__name__}")
    target = Path(path)
    state_dict = {
        key: value.detach().to("cpu").clone()
        for key, value in model.state_dict().items()
    }
    for key, tensor in state_dict.items():
        if not bool(torch.isfinite(tensor).all().item()):
            raise FlowError(
                f"refusing to save non-finite flow weights to {target}: tensor {key!r}"
            )
    weights_hash = state_dict_weights_hash(state_dict)
    payload_metadata = dict(metadata or {})
    existing_hash = payload_metadata.get("weights_hash")
    if existing_hash is not None and existing_hash != weights_hash:
        raise FlowError(
            f"flow metadata weights_hash does not match model state for {target}: "
            f"metadata={existing_hash} actual={weights_hash}"
        )
    architecture = payload_metadata.get("architecture")
    if architecture is not None and dict(architecture) != model.config:
        raise FlowError(
            f"flow metadata architecture does not match model for {target}: "
            f"metadata={architecture} actual={model.config}"
        )
    payload_metadata["weights_hash"] = weights_hash
    payload_metadata["architecture"] = model.config
    payload_metadata["dim"] = model.dim
    payload_metadata["n_params"] = int(
        sum(parameter.numel() for parameter in model.parameters())
    )
    payload = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "config": model.config,
        "state_dict": state_dict,
        "flow_metadata": payload_metadata,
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


def load_flow(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> LoadedFlow:
    """Load and validate a flow checkpoint produced by ``save_flow_checkpoint``."""
    source = Path(path)
    weights_path = source / FLOW_CHECKPOINT_FILENAME if source.is_dir() else source
    if not weights_path.is_file():
        raise FlowError(f"missing flow checkpoint: {weights_path}")
    try:
        payload = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover - older torch without weights_only
        payload = torch.load(weights_path, map_location="cpu")
    except Exception as exc:
        raise FlowError(
            f"failed to load flow checkpoint from {weights_path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise FlowError(f"invalid flow checkpoint payload in {weights_path}")
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise FlowError(
            f"unexpected checkpoint format {payload.get('format')!r} in {weights_path}"
        )
    if int(payload.get("version", -1)) != CHECKPOINT_VERSION:
        raise FlowError(
            f"unsupported flow checkpoint version {payload.get('version')!r} "
            f"in {weights_path}"
        )
    config = dict(payload.get("config") or {})
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        raise FlowError(f"checkpoint has no state_dict: {weights_path}")
    for key, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            raise FlowError(
                f"invalid state_dict entry {key!r} in {weights_path}: "
                f"expected Tensor, got {type(tensor).__name__}"
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise FlowError(
                f"non-finite flow weights in {weights_path}: tensor {key!r}"
            )
    first_tensor = next(
        (value for value in state_dict.values() if isinstance(value, torch.Tensor)),
        None,
    )
    dtype = first_tensor.dtype if first_tensor is not None else None
    try:
        model = RealNVP(**config, dtype=dtype, device=torch.device("cpu"))
    except Exception as exc:
        raise FlowError(f"invalid flow architecture in {weights_path}: {exc}") from exc
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise FlowError(f"flow state_dict mismatch in {weights_path}: {exc}") from exc
    actual_hash = state_dict_weights_hash(model.state_dict())
    metadata = payload.get("flow_metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    expected_hash = metadata.get("weights_hash")
    if expected_hash is not None and expected_hash != actual_hash:
        raise FlowError(
            f"flow weights hash mismatch in {weights_path}: "
            f"expected {expected_hash}, got {actual_hash}"
        )
    architecture = metadata.get("architecture")
    if architecture is not None and dict(architecture) != model.config:
        raise FlowError(
            f"flow metadata architecture mismatch in {weights_path}: "
            f"metadata={architecture} actual={model.config}"
        )
    metadata["weights_hash"] = actual_hash
    metadata["architecture"] = model.config
    metadata["n_params"] = int(
        sum(parameter.numel() for parameter in model.parameters())
    )
    resolved_device = resolve_device(device)
    model.to(resolved_device)
    model.eval()
    return LoadedFlow(
        model=model,
        metadata=metadata,
        weights_path=weights_path,
        device=resolved_device,
    )


# ---------------------------------------------------------------------------
# Frozen codec artifacts
# ---------------------------------------------------------------------------

_LATENT_SPLITS = ("train", "val", "test")


def _load_npy(path: Path, *, context: str) -> np.ndarray:
    if not path.is_file():
        raise FlowError(f"missing codec artifact {path} ({context})")
    try:
        array = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise FlowError(f"failed to load codec array {path}: {exc}") from exc
    return np.asarray(array)


def load_codec_artifacts(
    codec_dir: Path | str,
    *,
    device: str | torch.device = "cpu",
    expected_dim: int | None = None,
    expected_dataset: str | None = None,
) -> CodecArtifacts:
    """Load and cross-check every frozen artifact written by ``train-codec``."""
    directory = Path(codec_dir)
    if not directory.is_dir():
        raise FlowError(f"missing codec directory: {directory}")
    required = [
        "codec.pt",
        "normalization.npz",
        "splits.json",
    ]
    for split_name in _LATENT_SPLITS:
        required.extend(
            [
                f"{split_name}_latents.npy",
                f"{split_name}_latents_normalized.npy",
                f"{split_name}_ids.npy",
            ]
        )
    for name in required:
        if not (directory / name).is_file():
            raise FlowError(f"missing codec artifact: {directory / name}")
    try:
        codec = load_codec(directory, device=device)
    except CodecError as exc:
        raise FlowError(
            f"failed to load codec weights from {directory}: {exc}"
        ) from exc
    try:
        normalization = load_normalization(
            directory / "normalization.npz",
            expected_dim=codec.config.latent_dim,
        )
    except CodecError as exc:
        raise FlowError(
            f"failed to load normalization from {directory}: {exc}"
        ) from exc
    expected_dim_value = (
        int(expected_dim) if expected_dim is not None else codec.config.latent_dim
    )
    if codec.config.latent_dim != expected_dim_value:
        raise FlowError(
            f"codec latent_dim mismatch in {directory}: expected D={expected_dim_value}, "
            f"got D={codec.config.latent_dim}"
        )
    if expected_dataset is not None:
        expected_name = normalize_dataset_name(expected_dataset)
        if codec.config.dataset != expected_name:
            raise FlowError(
                f"codec dataset mismatch in {directory}: expected "
                f"{expected_name!r}, got {codec.config.dataset!r}"
            )
    codec_json_path = directory / "codec.json"
    codec_json: dict[str, Any] = {}
    if codec_json_path.is_file():
        try:
            loaded_json = json.loads(codec_json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise FlowError(
                f"failed to read codec metadata {codec_json_path}: {exc}"
            ) from exc
        if not isinstance(loaded_json, dict):
            raise FlowError(f"invalid codec metadata in {codec_json_path}")
        codec_json = loaded_json
        json_id = codec_json.get("model_id", codec_json.get("codec_id"))
        if json_id is not None and str(json_id) != codec.model_id:
            raise FlowError(
                f"codec metadata id mismatch in {codec_json_path}: "
                f"json={json_id!r} weights={codec.model_id!r}"
            )
    splits_path = directory / "splits.json"
    try:
        splits_doc = json.loads(splits_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FlowError(f"failed to read splits metadata {splits_path}: {exc}") from exc
    if not isinstance(splits_doc, dict):
        raise FlowError(f"invalid splits metadata in {splits_path}")
    splits_dataset = splits_doc.get("dataset")
    if splits_dataset is not None and str(splits_dataset) != codec.config.dataset:
        raise FlowError(
            f"splits dataset mismatch in {splits_path}: "
            f"metadata={splits_dataset!r} codec={codec.config.dataset!r}"
        )
    raw_latents: dict[str, np.ndarray] = {}
    normalized_latents: dict[str, np.ndarray] = {}
    ids: dict[str, np.ndarray] = {}
    split_records = splits_doc.get("splits")
    for split_name in _LATENT_SPLITS:
        raw_path = directory / f"{split_name}_latents.npy"
        normalized_path = directory / f"{split_name}_latents_normalized.npy"
        ids_path = directory / f"{split_name}_ids.npy"
        raw = _load_npy(raw_path, context=f"{split_name} raw latents")
        normalized = _load_npy(
            normalized_path, context=f"{split_name} normalized latents"
        )
        split_ids = _load_npy(ids_path, context=f"{split_name} sample ids")
        for label, array, array_path in (
            ("raw latents", raw, raw_path),
            ("normalized latents", normalized, normalized_path),
        ):
            if array.ndim != 2 or array.shape[1] != codec.config.latent_dim:
                raise FlowError(
                    f"invalid {split_name} {label} shape "
                    f"{tuple(array.shape)} in {array_path}; expected (N, "
                    f"{codec.config.latent_dim})"
                )
            if not np.all(np.isfinite(array)):
                raise FlowError(
                    f"non-finite {split_name} {label} values in {array_path}"
                )
        if split_ids.ndim != 1 or len(split_ids) != len(raw):
            raise FlowError(
                f"invalid {split_name} sample ids shape {tuple(split_ids.shape)} "
                f"in {ids_path}; expected ({len(raw)},)"
            )
        if len(raw) != len(normalized):
            raise FlowError(
                f"split size mismatch in {directory}: {split_name} raw has "
                f"{len(raw)} samples, normalized has {len(normalized)}"
            )
        if isinstance(split_records, dict) and split_name in split_records:
            expected_count = split_records[split_name].get("count")
            if expected_count is not None and int(expected_count) != len(raw):
                raise FlowError(
                    f"split count mismatch in {splits_path}: {split_name} "
                    f"metadata count={expected_count}, latents={len(raw)}"
                )
        raw_latents[split_name] = np.ascontiguousarray(raw, dtype=np.float32)
        normalized_latents[split_name] = np.ascontiguousarray(
            normalized, dtype=np.float32
        )
        ids[split_name] = np.ascontiguousarray(split_ids, dtype=np.int64)
    for split_name in ("train", "val"):
        if len(normalized_latents[split_name]) == 0:
            raise FlowError(f"empty {split_name} split in codec {directory}")
    return CodecArtifacts(
        codec_dir=directory,
        codec=codec,
        config=codec.config,
        metadata=dict(codec.metadata),
        codec_json=codec_json,
        normalization=normalization,
        splits=splits_doc,
        raw_latents=raw_latents,
        normalized_latents=normalized_latents,
        ids=ids,
    )


__all__ = [
    "FLOW_CHECKPOINT_FILENAME",
    "CodecArtifacts",
    "FlowError",
    "LoadedFlow",
    "TrainedFlow",
    "default_flow_id",
    "flow_nll_per_dim",
    "flow_score",
    "load_codec_artifacts",
    "load_flow",
    "normalize_dataset_name",
    "save_flow_checkpoint",
    "train_flow",
]
