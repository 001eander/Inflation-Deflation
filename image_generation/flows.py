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
from .common import config_hash, format_float, resolve_device
from .realnvp import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    RealNVP,
)
from .updates import (
    empirical_mean_squared_perturbation,
    expected_mean_squared_perturbation,
    isotropic_inflation,
    matched_energy_variance,
    normal_inflation,
    tangent_project,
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


_NOISE_SEED_MASK = (1 << 63) - 1


def iid_val_noise_seed(noise_seed: int) -> int:
    """Derive the deterministic validation-noise stream seed from the train seed."""
    if isinstance(noise_seed, bool):
        raise FlowError(f"noise_seed must be an integer, got {noise_seed!r}")
    return (int(noise_seed) + 1) & _NOISE_SEED_MASK


def make_iid_noise(n_samples: int, dim: int, *, noise_seed: int) -> np.ndarray:
    """Draw deterministic standard-Gaussian IID noise on CPU (``float32``)."""
    n = _positive_int(n_samples, "n_samples")
    d = _positive_int(dim, "dim")
    if isinstance(noise_seed, bool) or int(noise_seed) < 0:
        raise FlowError(
            f"noise_seed must be a non-negative integer, got {noise_seed!r}"
        )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(noise_seed) & _NOISE_SEED_MASK)
    samples = torch.randn(
        (n, d), generator=generator, dtype=torch.float32, device="cpu"
    )
    array = np.ascontiguousarray(samples.numpy(), dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise FlowError("non-finite IID noise drawn from torch generator")
    return array


def inflate_iid_latents(
    latents: Any,
    *,
    sig2: float,
    noise_seed: int,
    context: str = "iid inflation",
) -> np.ndarray:
    """Return ``latents + sqrt(sig2) * epsilon`` with deterministic noise."""
    variance = _finite_float(sig2, "sig2", minimum=0.0, strict=True)
    array = _validate_latent_batch(latents, None, role="latents", context=context)
    noise = make_iid_noise(len(array), array.shape[1], noise_seed=noise_seed)
    inflated = np.asarray(isotropic_inflation(array, noise, variance))
    if inflated.shape != array.shape:
        raise FlowError(
            f"inflated target shape mismatch in {context}: "
            f"{tuple(inflated.shape)} vs {tuple(array.shape)}"
        )
    if not np.all(np.isfinite(inflated)):
        raise FlowError(f"non-finite inflated latents in {context}")
    return np.ascontiguousarray(inflated, dtype=np.float32)


MATCH_MODES: tuple[str, ...] = ("matched_energy", "matched_variance")
_MATCH_MODE_ALIASES = {
    "matched_energy": "matched_energy",
    "matched-energy": "matched_energy",
    "matched_variance": "matched_variance",
    "matched-variance": "matched_variance",
    "matched_var": "matched_variance",
}


def normalize_match_mode(match_mode: Any | None) -> str:
    """Normalize unmatched CLI/API spellings to a canonical NID match mode."""
    if match_mode is None:
        return "matched_energy"
    token = str(match_mode).strip().lower()
    if token not in _MATCH_MODE_ALIASES:
        raise FlowError(
            f"unknown match_mode={match_mode!r}; expected one of {MATCH_MODES}"
        )
    return _MATCH_MODE_ALIASES[token]


def resolve_nid_variance(
    sig2_ref: float,
    dim: int,
    d_used: int,
    match_mode: str | None = "matched_energy",
) -> float:
    """Resolve the NID directional variance from a reference IID variance.

    ``matched_energy`` sets ``sigma2_nid = D * sigma2_ref / (D - d_used)`` so
    the expected squared perturbation matches IID inflation; ``matched_variance``
    keeps ``sigma2_nid = sigma2_ref``.  Both require ``0 <= d_used < D``.
    """
    reference = _finite_float(sig2_ref, "sig2_ref", minimum=0.0)
    if isinstance(dim, bool) or int(dim) < 2:
        raise FlowError(f"dim must be an integer >= 2, got {dim!r}")
    dimension = int(dim)
    if isinstance(d_used, bool) or not isinstance(d_used, (int, np.integer)):
        raise FlowError(f"d_used must be an integer, got {d_used!r}")
    intrinsic = int(d_used)
    if intrinsic < 0 or intrinsic >= dimension:
        raise FlowError(
            f"NID variance matching requires 0 <= d_used < D, got "
            f"D={dimension}, d_used={intrinsic}"
        )
    mode = normalize_match_mode(match_mode)
    if mode == "matched_energy":
        try:
            return matched_energy_variance(reference, dimension, intrinsic)
        except ValueError as exc:
            raise FlowError(str(exc)) from exc
    return float(reference)


def _validate_tangent_basis(
    tangent_basis: Any,
    *,
    n_samples: int,
    dim: int,
    context: str,
) -> np.ndarray:
    """Validate per-sample (N, D, r) or shared (D, r) orthonormal-format basis."""
    try:
        array = np.asarray(tangent_basis, dtype=np.float64)
    except Exception as exc:
        raise FlowError(f"invalid tangent_basis in {context}: {exc}") from exc
    if array.ndim == 2:
        if array.shape[0] != int(dim):
            raise FlowError(
                f"tangent_basis shape {array.shape} does not match ambient D={dim} "
                f"({context})"
            )
        array = np.broadcast_to(
            array[None, :, :], (int(n_samples), int(dim), array.shape[1])
        )
    elif array.ndim == 3:
        if array.shape[0] != int(n_samples) or array.shape[1] != int(dim):
            raise FlowError(
                f"tangent_basis shape {array.shape} does not match "
                f"({n_samples}, {dim}, r) ({context})"
            )
    else:
        raise FlowError(
            f"tangent_basis must be 2-D or 3-D with shape (N, D, r), got "
            f"{array.shape} ({context})"
        )
    tangent_dim = int(array.shape[2])
    if tangent_dim < 1 or tangent_dim >= int(dim):
        raise FlowError(
            f"NID requires a non-zero normal space with 1 <= tangent_dim < D, got "
            f"tangent_dim={tangent_dim}, D={dim} ({context})"
        )
    if not np.all(np.isfinite(array)):
        raise FlowError(f"non-finite tangent_basis values ({context})")
    return np.ascontiguousarray(array, dtype=np.float64)


def describe_nid_geometry(reference: Any) -> dict[str, Any]:
    """Summarize a validated geometry reference for NID training and sampling."""
    diagnostics = getattr(reference, "diagnostics", {}) or {}
    geometry_doc = diagnostics.get("geometry")
    if not isinstance(geometry_doc, dict):
        geometry_doc = {}
    manifest = diagnostics.get("manifest")
    if not isinstance(manifest, dict):
        manifest = {}
    config_doc = diagnostics.get("config")
    config_inner: dict[str, Any] = {}
    if isinstance(config_doc, dict) and isinstance(config_doc.get("config"), dict):
        config_inner = config_doc["config"]
    ambient_dim = int(
        getattr(reference, "ambient_dim", geometry_doc.get("latent_dim", 0))
    )
    tangent_dim = int(
        getattr(reference, "tangent_dim", geometry_doc.get("tangent_dim", 0))
    )
    d_est_raw = geometry_doc.get("d_est", manifest.get("d_est"))
    d_est_value = None if d_est_raw is None else float(d_est_raw)
    rounding_rule = str(
        geometry_doc.get(
            "rounding_rule",
            config_inner.get("rounding_rule", manifest.get("rounding_rule", "")),
        )
        or ""
    )
    d_used_raw = geometry_doc.get("d_used", manifest.get("d_used"))
    if d_used_raw is None:
        if d_est_value is not None and rounding_rule in ("round", "floor", "ceil"):
            if rounding_rule == "round":
                d_used = int(np.floor(d_est_value + 0.5))
            elif rounding_rule == "floor":
                d_used = int(np.floor(d_est_value))
            else:
                d_used = int(np.ceil(d_est_value))
        else:
            d_used = tangent_dim
    else:
        d_used = int(d_used_raw)
    d_est = float(d_used) if d_est_value is None else d_est_value
    not_evaluable = bool(getattr(reference, "not_evaluable", False))
    status = (
        "not_evaluable" if not_evaluable else str(getattr(reference, "status", "ok"))
    )
    reason = str(getattr(reference, "reason", "") or "")
    raw_k_values = [
        int(value) for value in list(getattr(reference, "k_values", ()) or ())
    ]
    required_neighbors = min(raw_k_values) if raw_k_values else 0
    bank = getattr(reference, "bank", None)
    bank_ready = bank is not None and (
        required_neighbors <= 0 or len(bank) >= required_neighbors
    )
    evaluable = bool(
        getattr(reference, "evaluable", False)
        and 1 <= tangent_dim < ambient_dim
        and 0 <= d_used < ambient_dim
        and d_used == tangent_dim
        and bank_ready
    )
    if not evaluable:
        if not reason:
            if d_used >= ambient_dim or tangent_dim >= ambient_dim:
                reason = "d_used_ge_D_no_normal_space"
            elif bank is not None and not bank_ready:
                reason = "insufficient_neighbors"
            else:
                reason = "no_normal_space"
        elif (
            (d_used >= ambient_dim or tangent_dim >= ambient_dim)
            and "norm" not in reason.lower()
            and "d_used" not in reason.lower()
        ):
            reason = f"{reason} (d_used_ge_D_no_normal_space)"
    relative_codim_raw = geometry_doc.get(
        "relative_codimension",
        geometry_doc.get("relative_codim", manifest.get("relative_codim")),
    )
    if relative_codim_raw is None:
        relative_codim = (
            float(ambient_dim - d_used) / float(ambient_dim) if ambient_dim > 0 else 0.0
        )
    else:
        relative_codim = float(relative_codim_raw)
    relative_codim_est = geometry_doc.get(
        "relative_codimension_est", manifest.get("relative_codimension_est")
    )
    k_values = list(raw_k_values)
    return {
        "geometry_id": str(getattr(reference, "geometry_id", "")),
        "geometry_dir": str(getattr(reference, "geometry_dir", "")),
        "geometry_status": status,
        "geometry_reason": reason,
        "geometry_not_evaluable": not evaluable,
        "geometry_comparison_evaluable": evaluable,
        "ambient_dim": ambient_dim,
        "tangent_dim": tangent_dim,
        "normal_dim": max(ambient_dim - d_used, 0),
        "d_est": d_est,
        "d_used": int(d_used),
        "rounding_rule": rounding_rule or None,
        "relative_codim": float(relative_codim),
        "relative_codimension": float(relative_codim),
        "relative_codim_est": (
            None if relative_codim_est is None else float(relative_codim_est)
        ),
        "reference_k": int(getattr(reference, "reference_k", 0)),
        "k_values": k_values,
        "relative_tolerance": float(getattr(reference, "relative_tolerance", 0.0)),
    }


def inflate_nid_latents(
    latents: Any,
    tangent_basis: Any,
    *,
    sig2: float,
    noise_seed: int,
    context: str = "nid inflation",
) -> np.ndarray:
    """Return ``latents + sqrt(sig2) * P_N(z) * epsilon`` deterministically.

    ``tangent_basis`` holds the local tangent space in orthonormal columns,
    either per sample ``(N, D, r)`` or shared ``(D, r)``.  Noise is drawn from
    the same deterministic CPU Gaussian stream as IID inflation and projected
    onto the normal space at each clean point; the shared normal component is
    zero at reliability boundaries.  The output is ``float32`` and finite.
    """
    variance = _finite_float(sig2, "sig2", minimum=0.0)
    array = _validate_latent_batch(latents, None, role="latents", context=context)
    basis = _validate_tangent_basis(
        tangent_basis,
        n_samples=len(array),
        dim=array.shape[1],
        context=context,
    )
    noise = make_iid_noise(len(array), array.shape[1], noise_seed=noise_seed)
    inflated = np.asarray(
        normal_inflation(
            array.astype(np.float64),
            noise.astype(np.float64),
            basis,
            variance,
        ),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(inflated)):
        raise FlowError(f"non-finite inflated latents in {context}")
    result = np.ascontiguousarray(inflated.astype(np.float32))
    if not np.all(np.isfinite(result)):
        raise FlowError(f"non-finite inflated latents after float32 cast ({context})")
    return result


def default_flow_id(
    dataset: str,
    latent_dim: int,
    seed: int,
    *,
    inflation: str = "none",
    sig2: float | None = None,
    variance: float | None = None,
) -> str:
    """Readable, stable identifier for the flow configuration.

    Group A (``inflation='none'``) keeps the original ``flow_A_*`` id.
    Positive-variance IID inflation (group B) produces ``flow_B_*_iid_sig2_*``.
    Positive-variance NID inflation (group D) produces ``flow_D_*_nid_sig2_*``
    using the actual directional variance so one flow is trained per actual
    variance.  Zero variance for either inflation maps to the group-A id so
    ``sigma2=0`` reuses A.  ``variance`` is an optional alias for ``sig2``.
    """
    if sig2 is not None and variance is not None and float(sig2) != float(variance):
        raise FlowError(f"conflicting sig2={sig2!r} and variance={variance!r}")
    if sig2 is None and variance is not None:
        sig2 = variance
    key = str(inflation)
    dataset_token = normalize_dataset_name(dataset)
    if key == "none":
        if sig2 is not None:
            value = _finite_float(sig2, "sig2", minimum=0.0)
            if value != 0.0:
                raise FlowError(
                    "inflation='none' requires sig2=0 or None; use "
                    "inflation='iid' or 'nid' for positive variance"
                )
        return f"flow_A_{dataset_token}_D{int(latent_dim)}_seed{int(seed)}"
    if key == "iid":
        if sig2 is None:
            raise FlowError("inflation='iid' requires a positive sig2")
        value = _finite_float(sig2, "sig2", minimum=0.0)
        if value == 0.0:
            return f"flow_A_{dataset_token}_D{int(latent_dim)}_seed{int(seed)}"
        return (
            f"flow_B_{dataset_token}_D{int(latent_dim)}_seed{int(seed)}"
            f"_iid_sig2_{format_float(value)}"
        )
    if key in ("nid", "normal"):
        if sig2 is None:
            raise FlowError(
                "inflation='nid' requires a positive sig2 (actual directional variance)"
            )
        value = _finite_float(sig2, "sig2", minimum=0.0)
        if value == 0.0:
            return f"flow_A_{dataset_token}_D{int(latent_dim)}_seed{int(seed)}"
        return (
            f"flow_D_{dataset_token}_D{int(latent_dim)}_seed{int(seed)}"
            f"_nid_sig2_{format_float(value)}"
        )
    raise FlowError(
        f"unsupported inflation={inflation!r}; "
        "only inflation='none' (A), 'iid' (B) and 'nid' (D) are supported"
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
    sig2: float | None = None,
    variance: float | None = None,
    noise_seed: int | None = None,
    flow_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    match_mode: str | None = None,
    intrinsic_dim: int | None = None,
    d_used: int | None = None,
    train_ids: Any | None = None,
    val_ids: Any | None = None,
    train_tangent_basis: Any | None = None,
    tangent_basis: Any | None = None,
    val_tangent_basis: Any | None = None,
    geometry_id: str | None = None,
) -> TrainedFlow:
    """Train a RealNVP on clean (A), IID-inflated (B) or NID-inflated (D) latents.

    For ``inflation='iid'`` the training target is ``z + sigma_iid * epsilon``
    using deterministic CPU Gaussian noise drawn from ``noise_seed``.  For
    ``inflation='nid'`` the target is
    ``z + sqrt(sigma2_nid) * P_N(z) * epsilon`` where ``P_N`` is the local
    normal projector from ``train_tangent_basis`` and ``sigma2_nid`` is
    resolved from ``sig2`` (the reference isotropic variance) with
    ``match_mode`` and ``intrinsic_dim``.  Validation NLL selects the
    checkpoint on an independently seeded inflated validation set.  Measured
    noise energy/variance, seeds, target distribution, training config hash
    and model id are recorded in the returned metadata.
    """
    inflation_name = str(inflation)
    if tangent_basis is not None:
        if train_tangent_basis is not None:
            raise FlowError(
                "provide either train_tangent_basis or tangent_basis, not both"
            )
        train_tangent_basis = tangent_basis
    if d_used is not None:
        if intrinsic_dim is not None and int(intrinsic_dim) != int(d_used):
            raise FlowError(
                f"conflicting intrinsic_dim={intrinsic_dim} and d_used={d_used}"
            )
        intrinsic_dim = d_used
    if inflation_name not in ("none", "iid", "nid"):
        raise FlowError(
            f"unsupported inflation={inflation!r}; "
            "only inflation='none' (A), 'iid' (B) and 'nid' (D) are supported"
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
    if noise_seed is None:
        noise_seed_value = int(seed)
    else:
        if isinstance(noise_seed, bool) or int(noise_seed) < 0:
            raise FlowError(
                f"noise_seed must be a non-negative integer, got {noise_seed!r}"
            )
        noise_seed_value = int(noise_seed)
    noise_train_seed: int | None = None
    noise_val_seed: int | None = None
    if sig2 is not None and variance is not None and float(sig2) != float(variance):
        raise FlowError(f"conflicting sig2={sig2!r} and variance={variance!r}")
    if sig2 is None and variance is not None:
        sig2 = variance
    sig2_ref = 0.0
    resolved_match_mode: str | None = None
    resolved_intrinsic_dim: int | None = None
    if inflation_name == "iid":
        if sig2 is None:
            raise FlowError("inflation='iid' requires a positive sig2")
        sig2_ref = _finite_float(sig2, "sig2", minimum=0.0, strict=True)
        noise_train_seed = noise_seed_value
        noise_val_seed = iid_val_noise_seed(noise_seed_value)
    elif inflation_name == "nid":
        if sig2 is None:
            raise FlowError("inflation='nid' requires a positive sig2")
        sig2_ref = _finite_float(sig2, "sig2", minimum=0.0, strict=True)
        resolved_match_mode = normalize_match_mode(match_mode)
        noise_train_seed = noise_seed_value
        noise_val_seed = iid_val_noise_seed(noise_seed_value)
    elif sig2 is not None:
        value = _finite_float(sig2, "sig2", minimum=0.0)
        if value != 0.0:
            raise FlowError(
                "inflation='none' requires sig2=0 or None; use inflation='iid' "
                "or 'nid' for positive variance"
            )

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

    sig2_actual = 0.0
    actual_directional_variance = 0.0
    empirical_variance_per_dim = 0.0
    empirical_energy = 0.0
    expected_energy = 0.0
    val_empirical_energy = 0.0
    val_expected_energy = 0.0
    noise_applied = False
    target_distribution = "normalized_train_latents"
    val_target_distribution = "normalized_val_latents"
    fit_train = train_target
    fit_val = val_target
    nid_metadata: dict[str, Any] = {}
    if inflation_name == "nid":
        if train_tangent_basis is None or val_tangent_basis is None:
            raise FlowError(
                "inflation='nid' requires train_tangent_basis and val_tangent_basis"
            )
        train_basis = _validate_tangent_basis(
            train_tangent_basis,
            n_samples=len(train_target),
            dim=inferred_dim,
            context=f"{context} train_tangent_basis",
        )
        val_basis = _validate_tangent_basis(
            val_tangent_basis,
            n_samples=len(val_target),
            dim=inferred_dim,
            context=f"{context} val_tangent_basis",
        )
        basis_dim = int(train_basis.shape[2])
        if int(val_basis.shape[2]) != basis_dim:
            raise FlowError(
                f"train/val tangent basis dimension mismatch in {context}: "
                f"{basis_dim} vs {int(val_basis.shape[2])}"
            )
        if intrinsic_dim is None:
            resolved_intrinsic_dim = basis_dim
        else:
            if isinstance(intrinsic_dim, bool) or not isinstance(
                intrinsic_dim, (int, np.integer)
            ):
                raise FlowError(
                    f"intrinsic_dim must be an integer, got {intrinsic_dim!r}"
                )
            resolved_intrinsic_dim = int(intrinsic_dim)
            if resolved_intrinsic_dim != basis_dim:
                raise FlowError(
                    f"intrinsic_dim={resolved_intrinsic_dim} does not match "
                    f"tangent basis dimension {basis_dim} ({context})"
                )
        if train_ids is not None:
            resolved_train_ids = np.asarray(train_ids)
            if resolved_train_ids.shape != (len(train_target),):
                raise FlowError(
                    f"train_ids shape {resolved_train_ids.shape} does not match "
                    f"train_data count {len(train_target)} ({context})"
                )
        if val_ids is not None:
            resolved_val_ids = np.asarray(val_ids)
            if resolved_val_ids.shape != (len(val_target),):
                raise FlowError(
                    f"val_ids shape {resolved_val_ids.shape} does not match "
                    f"val_data count {len(val_target)} ({context})"
                )
        assert resolved_match_mode is not None
        assert resolved_intrinsic_dim is not None
        sig2_actual = resolve_nid_variance(
            sig2_ref, inferred_dim, resolved_intrinsic_dim, resolved_match_mode
        )
        assert noise_train_seed is not None and noise_val_seed is not None
        fit_train = inflate_nid_latents(
            train_target,
            train_basis,
            sig2=sig2_actual,
            noise_seed=noise_train_seed,
            context=f"{context} train NID target",
        )
        fit_val = inflate_nid_latents(
            val_target,
            val_basis,
            sig2=sig2_actual,
            noise_seed=noise_val_seed,
            context=f"{context} val NID target",
        )
        train_perturbation = fit_train.astype(np.float64) - train_target.astype(
            np.float64
        )
        val_perturbation = fit_val.astype(np.float64) - val_target.astype(np.float64)
        actual_directional_variance = float(sig2_actual)
        normal_dim = int(inferred_dim - resolved_intrinsic_dim)
        empirical_variance_per_dim = float(np.mean(train_perturbation**2))
        empirical_energy = float(
            empirical_mean_squared_perturbation(train_perturbation)
        )
        expected_energy = float(
            expected_mean_squared_perturbation(
                inferred_dim, resolved_intrinsic_dim, sig2_actual, "nid"
            )
        )
        val_empirical_energy = float(
            empirical_mean_squared_perturbation(val_perturbation)
        )
        val_expected_energy = float(
            expected_mean_squared_perturbation(
                inferred_dim, resolved_intrinsic_dim, sig2_actual, "nid"
            )
        )
        empirical_directional_variance = float(empirical_energy / max(normal_dim, 1))
        tangent_component = np.asarray(
            tangent_project(train_perturbation, train_basis), dtype=np.float64
        )
        tangent_component_max_abs = float(np.max(np.abs(tangent_component)))
        tangent_mean_squared = float(np.mean(np.sum(tangent_component**2, axis=1)))
        val_tangent_component = np.asarray(
            tangent_project(val_perturbation, val_basis), dtype=np.float64
        )
        val_tangent_component_max_abs = float(np.max(np.abs(val_tangent_component)))
        for label, value in (
            ("empirical_variance_per_dim", empirical_variance_per_dim),
            ("empirical_mean_squared_perturbation", empirical_energy),
            ("expected_mean_squared_perturbation", expected_energy),
            ("empirical_directional_variance", empirical_directional_variance),
            ("val_empirical_mean_squared_perturbation", val_empirical_energy),
            ("val_expected_mean_squared_perturbation", val_expected_energy),
            ("tangent_component_max_abs", tangent_component_max_abs),
            ("tangent_mean_squared_perturbation", tangent_mean_squared),
            ("val_tangent_component_max_abs", val_tangent_component_max_abs),
        ):
            if not np.isfinite(value):
                raise FlowError(f"non-finite {label} in NID inflation ({context})")
        if tangent_component_max_abs > 1e-4:
            raise FlowError(
                f"NID perturbation has non-zero tangent component "
                f"{tangent_component_max_abs:.3g} ({context})"
            )
        noise_applied = True
        target_distribution = (
            f"nid_inflated_normalized_train_latents_sig2_ref_"
            f"{format_float(sig2_ref)}_sig2_actual_{format_float(sig2_actual)}"
            f"_d_{resolved_intrinsic_dim}_match_{resolved_match_mode}"
        )
        val_target_distribution = target_distribution
        nid_metadata = {
            "match_mode": resolved_match_mode,
            "intrinsic_dim": int(resolved_intrinsic_dim),
            "d_used": int(resolved_intrinsic_dim),
            "tangent_dim": int(resolved_intrinsic_dim),
            "normal_dim": normal_dim,
            "direction_variance": float(sig2_actual),
            "empirical_directional_variance": empirical_directional_variance,
            "tangent_component_max_abs": tangent_component_max_abs,
            "tangent_mean_squared_perturbation": tangent_mean_squared,
            "val_tangent_component_max_abs": val_tangent_component_max_abs,
        }
        if geometry_id is not None:
            nid_metadata["geometry_id"] = str(geometry_id)
    if inflation_name == "iid":
        assert noise_train_seed is not None and noise_val_seed is not None
        train_noise = make_iid_noise(
            len(train_target), inferred_dim, noise_seed=noise_train_seed
        )
        val_noise = make_iid_noise(
            len(val_target), inferred_dim, noise_seed=noise_val_seed
        )
        inflated_train = np.asarray(
            isotropic_inflation(train_target, train_noise, sig2_ref)
        )
        inflated_val = np.asarray(isotropic_inflation(val_target, val_noise, sig2_ref))
        if not np.all(np.isfinite(inflated_train)):
            raise FlowError(f"non-finite IID-inflated train_data ({context})")
        if not np.all(np.isfinite(inflated_val)):
            raise FlowError(f"non-finite IID-inflated val_data ({context})")
        fit_train = np.ascontiguousarray(inflated_train, dtype=np.float32)
        fit_val = np.ascontiguousarray(inflated_val, dtype=np.float32)
        if not np.all(np.isfinite(fit_train)) or not np.all(np.isfinite(fit_val)):
            raise FlowError(
                f"non-finite inflated targets after float32 cast ({context})"
            )
        train_perturbation = fit_train.astype(np.float64) - train_target.astype(
            np.float64
        )
        val_perturbation = fit_val.astype(np.float64) - val_target.astype(np.float64)
        sig2_actual = float(sig2_ref)
        actual_directional_variance = float(sig2_ref)
        empirical_variance_per_dim = float(np.mean(train_perturbation**2))
        empirical_energy = float(
            empirical_mean_squared_perturbation(train_perturbation)
        )
        expected_energy = float(
            expected_mean_squared_perturbation(inferred_dim, 0, sig2_ref, "iid")
        )
        val_empirical_energy = float(
            empirical_mean_squared_perturbation(val_perturbation)
        )
        val_expected_energy = float(
            expected_mean_squared_perturbation(inferred_dim, 0, sig2_ref, "iid")
        )
        for label, value in (
            ("empirical_variance_per_dim", empirical_variance_per_dim),
            ("empirical_mean_squared_perturbation", empirical_energy),
            ("expected_mean_squared_perturbation", expected_energy),
            ("val_empirical_mean_squared_perturbation", val_empirical_energy),
            ("val_expected_mean_squared_perturbation", val_expected_energy),
        ):
            if not np.isfinite(value):
                raise FlowError(f"non-finite {label} in IID inflation ({context})")
        noise_applied = True
        target_distribution = (
            f"iid_inflated_normalized_train_latents_sig2_{format_float(sig2_ref)}"
        )
        val_target_distribution = target_distribution

    training_config: dict[str, Any] = {
        "dim": inferred_dim,
        "n_layers": int(n_layers),
        "hidden_dim": int(hidden_dim),
        "activation": str(activation),
        "scale_limit": float(scale_limit),
        "epochs": int(epochs),
        "max_steps": None if max_steps is None else int(max_steps),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "grad_clip": None if grad_clip is None else float(grad_clip),
        "seed": int(seed),
        "inflation": inflation_name,
        "sig2_ref": float(sig2_ref),
        "sig2_actual": float(sig2_actual),
        "noise_seed": int(noise_seed_value),
        "noise_train_seed": noise_train_seed,
        "noise_val_seed": noise_val_seed,
        "target_distribution": target_distribution,
    }
    if inflation_name == "nid":
        training_config.update(
            {
                "match_mode": resolved_match_mode,
                "intrinsic_dim": int(resolved_intrinsic_dim),
                "normal_dim": int(inferred_dim - int(resolved_intrinsic_dim)),
            }
        )
        if geometry_id is not None:
            training_config["geometry_id"] = str(geometry_id)
    training_config_hash = config_hash(training_config)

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
            len(fit_train), generator=shuffle_generator
        ).numpy()
        model.train()
        loss_sum = 0.0
        seen = 0
        epoch_steps = 0
        for start in range(0, len(fit_train), batch_size):
            if max_steps is not None and global_steps >= max_steps:
                stop = True
                break
            indices = permutation[start : start + batch_size]
            batch = torch.from_numpy(
                np.ascontiguousarray(fit_train[indices], dtype=np.float32)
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
            fit_val,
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
    default_group = {"none": "A", "iid": "B", "nid": "D"}[inflation_name]
    group = str(extra.get("group") or default_group)
    flow_id_value = extra.get("flow_id")
    model_id = (
        f"{flow_id_value}_{training_config_hash[:8]}_{weights_hash[:8]}"
        if flow_id_value
        else f"flow_{training_config_hash[:8]}_{weights_hash[:8]}"
    )
    training_fields: dict[str, Any] = {
        "format_version": 1,
        "weights_hash": weights_hash,
        "architecture": model.config,
        "dim": inferred_dim,
        "n_params": n_params,
        "group": group,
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
        "inflation": inflation_name,
        "sig2_ref": float(sig2_ref),
        "sig2_actual": float(sig2_actual),
        "actual_directional_variance": float(actual_directional_variance),
        "empirical_variance_per_dim": float(empirical_variance_per_dim),
        "empirical_mean_squared_perturbation": float(empirical_energy),
        "expected_mean_squared_perturbation": float(expected_energy),
        "val_empirical_mean_squared_perturbation": float(val_empirical_energy),
        "val_expected_mean_squared_perturbation": float(val_expected_energy),
        "noise_applied": bool(noise_applied),
        "noise_seed": int(noise_seed_value),
        "noise_train_seed": noise_train_seed,
        "noise_val_seed": noise_val_seed,
        "target_distribution": target_distribution,
        "val_target_distribution": val_target_distribution,
        "training_config": training_config,
        "training_config_hash": training_config_hash,
        "config_hash": training_config_hash,
        "model_id": model_id,
        "validation_metric": "val_nll_per_dim",
        "train_seconds": train_seconds,
        "dtype": str(_model_dtype(model)).replace("torch.", ""),
        "final_epoch_train_nll_per_dim": float(history[-1]["train_nll_per_dim"]),
        "final_epoch_val_nll_per_dim": float(history[-1]["val_nll_per_dim"]),
    }
    if inflation_name == "nid":
        training_fields.update(nid_metadata)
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
    "MATCH_MODES",
    "CodecArtifacts",
    "FlowError",
    "LoadedFlow",
    "TrainedFlow",
    "default_flow_id",
    "describe_nid_geometry",
    "flow_nll_per_dim",
    "flow_score",
    "iid_val_noise_seed",
    "inflate_iid_latents",
    "inflate_nid_latents",
    "load_codec_artifacts",
    "load_flow",
    "make_iid_noise",
    "normalize_dataset_name",
    "normalize_match_mode",
    "resolve_nid_variance",
    "save_flow_checkpoint",
    "train_flow",
]
