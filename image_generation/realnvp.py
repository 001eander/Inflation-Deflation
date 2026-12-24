"""Generic D-dimensional RealNVP normalizing flow.

The flow maps data ``y in R^D`` to a standard-Gaussian latent ``z``:

    z, logdet = model.forward(y)      # logdet = log |det dz/dy|
    log q_theta(y) = log N(z; 0, I) + logdet

The public surface below is the stable API used by later experiment tickets
(training wrappers, sampling, and geometry-aware denoising):

* ``RealNVP(dim, n_layers=4, hidden_dim=64, activation="silu",
  scale_limit=2.0, seed=None, dtype=None, device=None)`` constructs a flow
  with smooth affine coupling layers.  ``activation`` accepts ``"silu"`` or
  ``"gelu"``.  Passing ``seed`` makes parameter initialization deterministic
  without disturbing the global torch RNG state.
* ``forward(x) -> (z, logdet)`` maps data to the base Gaussian.
* ``inverse(z) -> (x, inverse_logdet)`` maps base samples back to data;
  ``inverse_logdet = -logdet``.
* ``log_prob(x)`` returns the full change-of-variables log density
  ``log q_theta(x)`` including the logdet term.
* ``score(x, create_graph=False)`` returns ``grad_x log q_theta(x)``,
  including the input gradient of the logdet term.
* ``sample(n_samples, seed=None, generator=None, device=None)`` draws standard
  Gaussian base vectors and passes them through ``inverse``.
* ``save(path)`` and ``RealNVP.load(path)`` persist the full configuration and
  parameters as a self-describing ``torch.save`` checkpoint.
* ``config`` is a plain dict describing the architecture; checkpoints store
  the same payload.

All tensor methods accept NumPy arrays or torch tensors in any shape ending in
``D`` and convert them to the model's dtype and device.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import torch
from torch import nn

CHECKPOINT_FORMAT = "image_generation.realnvp"
CHECKPOINT_VERSION = 1

_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "silu": nn.SiLU,
    "gelu": nn.GELU,
}


class _AffineCouplingLayer(nn.Module):
    """One affine coupling layer with a parity transform mask."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        transform_mask: torch.Tensor,
        activation: str,
        scale_limit: float,
    ) -> None:
        super().__init__()
        activation_factory = _ACTIVATIONS[activation]
        self.dim = dim
        self.scale_limit = float(scale_limit)
        self.register_buffer("transform_mask", transform_mask.to(torch.float64))
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            activation_factory(),
            nn.Linear(hidden_dim, hidden_dim),
            activation_factory(),
            nn.Linear(hidden_dim, 2 * dim),
        )

    def _scale_translation(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = self.transform_mask.to(dtype=x.dtype, device=x.device)
        conditioned = x * (1.0 - mask)
        raw = self.net(conditioned)
        scale_raw, translation = raw.chunk(2, dim=-1)
        scale = torch.tanh(scale_raw) * self.scale_limit * mask
        translation = translation * mask
        return scale, translation

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale, translation = self._scale_translation(x)
        z = x * torch.exp(scale) + translation
        logdet = scale.sum(dim=-1)
        return z, logdet

    def inverse(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale, translation = self._scale_translation(z)
        x = (z - translation) * torch.exp(-scale)
        logdet = -scale.sum(dim=-1)
        return x, logdet


class RealNVP(nn.Module):
    """D-dimensional RealNVP with smooth affine coupling layers."""

    def __init__(
        self,
        dim: int,
        n_layers: int = 4,
        hidden_dim: int = 64,
        activation: str = "silu",
        scale_limit: float = 2.0,
        seed: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        dim = int(dim)
        n_layers = int(n_layers)
        hidden_dim = int(hidden_dim)
        if dim < 2:
            raise ValueError(f"RealNVP requires dim >= 2, got {dim}")
        if n_layers < 1:
            raise ValueError(f"RealNVP requires n_layers >= 1, got {n_layers}")
        if hidden_dim < 1:
            raise ValueError(f"RealNVP requires hidden_dim >= 1, got {hidden_dim}")
        if activation not in _ACTIVATIONS:
            allowed = ", ".join(sorted(_ACTIVATIONS))
            raise ValueError(
                f"unknown activation {activation!r}; expected one of {allowed}"
            )
        if not (float(scale_limit) > 0.0):
            raise ValueError(f"scale_limit must be positive, got {scale_limit}")

        self.dim = dim
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.activation = activation
        self.scale_limit = float(scale_limit)

        def build_layers() -> nn.ModuleList:
            base_mask = (torch.arange(dim) % 2).to(torch.float64)
            layers = nn.ModuleList(
                _AffineCouplingLayer(
                    dim=dim,
                    hidden_dim=hidden_dim,
                    transform_mask=(
                        base_mask if layer_index % 2 == 0 else 1.0 - base_mask
                    ),
                    activation=activation,
                    scale_limit=self.scale_limit,
                )
                for layer_index in range(n_layers)
            )
            return layers

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                self.layers = build_layers()
        else:
            self.layers = build_layers()

        target_dtype = torch.get_default_dtype() if dtype is None else dtype
        self.to(device=device, dtype=target_dtype)

    @property
    def config(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "n_layers": self.n_layers,
            "hidden_dim": self.hidden_dim,
            "activation": self.activation,
            "scale_limit": self.scale_limit,
        }

    def _prepare(self, value: Any) -> torch.Tensor:
        parameter = next(self.parameters())
        if isinstance(value, torch.Tensor):
            if value.dtype != parameter.dtype or value.device != parameter.device:
                return value.to(dtype=parameter.dtype, device=parameter.device)
            return value
        return torch.as_tensor(value, dtype=parameter.dtype, device=parameter.device)

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim < 1 or x.shape[-1] != self.dim:
            raise ValueError(
                f"expected input with trailing dimension {self.dim}, got shape "
                f"{tuple(x.shape)}"
            )

    def forward(self, x: Any) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        x_tensor = self._prepare(x)
        self._validate_input(x_tensor)
        z = x_tensor
        logdet = torch.zeros(
            x_tensor.shape[:-1], dtype=x_tensor.dtype, device=x_tensor.device
        )
        for layer in self.layers:
            z, layer_logdet = layer(z)
            logdet = logdet + layer_logdet
        return z, logdet

    def inverse(self, z: Any) -> tuple[torch.Tensor, torch.Tensor]:
        z_tensor = self._prepare(z)
        self._validate_input(z_tensor)
        x = z_tensor
        logdet = torch.zeros(
            z_tensor.shape[:-1], dtype=z_tensor.dtype, device=z_tensor.device
        )
        for layer in reversed(self.layers):
            x, layer_logdet = layer.inverse(x)
            logdet = logdet + layer_logdet
        return x, logdet

    def log_prob(self, x: Any) -> torch.Tensor:
        x_tensor = self._prepare(x)
        z, logdet = self.forward(x_tensor)
        base = -0.5 * (z**2).sum(dim=-1) - 0.5 * self.dim * math.log(2.0 * math.pi)
        return base + logdet

    def score(self, x: Any, *, create_graph: bool = False) -> torch.Tensor:
        """Input gradient ``grad_x log q_theta(x)`` including the logdet term."""
        x_tensor = self._prepare(x)
        self._validate_input(x_tensor)
        with torch.enable_grad():
            if x_tensor.requires_grad:
                x_grad = x_tensor
            else:
                x_grad = x_tensor.detach().clone().requires_grad_(True)
            log_prob = self.log_prob(x_grad)
            (gradient,) = torch.autograd.grad(
                log_prob.sum(),
                x_grad,
                create_graph=create_graph,
                retain_graph=create_graph,
            )
        if not create_graph:
            gradient = gradient.detach()
        return gradient

    def sample(
        self,
        n_samples: int,
        *,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Sample from the model by inverting standard Gaussian base vectors."""
        n_samples = int(n_samples)
        if n_samples < 0:
            raise ValueError(f"n_samples must be non-negative, got {n_samples}")
        parameter = next(self.parameters())
        model_device = parameter.device
        if generator is None and seed is not None:
            generator = torch.Generator(device=model_device)
            generator.manual_seed(int(seed))
        eps = torch.randn(
            (n_samples, self.dim),
            generator=generator,
            dtype=parameter.dtype,
            device=model_device,
        )
        samples, _ = self.inverse(eps)
        if device is not None:
            target_device = torch.device(device)
            if target_device != model_device:
                samples = samples.to(target_device)
        return samples

    def save(self, path: Path | str) -> Path:
        """Atomically save a self-describing checkpoint to ``path``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "config": self.config,
            "state_dict": {
                key: value.detach().cpu() for key, value in self.state_dict().items()
            },
        }
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".pt", dir=str(target.parent)
        )
        os.close(fd)
        try:
            torch.save(payload, temporary_name)
            os.replace(temporary_name, target)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        return target

    @classmethod
    def load(cls, path: Path | str, *, map_location: Any = "cpu") -> Self:
        """Load a checkpoint created by :meth:`save`."""
        checkpoint_path = Path(path)
        try:
            payload = torch.load(
                checkpoint_path, map_location=map_location, weights_only=True
            )
        except TypeError:  # pragma: no cover - older torch without weights_only
            payload = torch.load(checkpoint_path, map_location=map_location)
        if not isinstance(payload, dict):
            raise TypeError(f"invalid RealNVP checkpoint at {checkpoint_path}")
        if payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(
                f"unexpected checkpoint format {payload.get('format')!r} in "
                f"{checkpoint_path}"
            )
        if int(payload.get("version", -1)) != CHECKPOINT_VERSION:
            raise ValueError(
                f"unsupported RealNVP checkpoint version {payload.get('version')!r}"
            )
        config = dict(payload.get("config") or {})
        state_dict = payload.get("state_dict")
        if not isinstance(state_dict, dict) or not state_dict:
            raise ValueError(f"checkpoint has no state_dict: {checkpoint_path}")
        first_tensor = next(
            (value for value in state_dict.values() if isinstance(value, torch.Tensor)),
            None,
        )
        dtype = first_tensor.dtype if first_tensor is not None else None
        device = (
            first_tensor.device if first_tensor is not None else torch.device("cpu")
        )
        model = cls(**config, dtype=dtype, device=device)
        model.load_state_dict(state_dict)
        return model


def _precision_label(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def _max_abs(tensor: torch.Tensor) -> float:
    if tensor.numel() == 0:
        return 0.0
    return float(tensor.detach().abs().max().item())


def _mean_abs(tensor: torch.Tensor) -> float:
    if tensor.numel() == 0:
        return 0.0
    return float(tensor.detach().abs().mean().item())


def _non_finite_count(tensors: list[torch.Tensor]) -> int:
    return sum(int((~torch.isfinite(tensor)).sum().item()) for tensor in tensors)


def check_roundtrip(
    model: RealNVP,
    x: Any,
    *,
    tolerance: float | None = None,
) -> dict[str, Any]:
    """Measure forward/inverse roundtrip error and logdet cancellation.

    Reports ``max_roundtrip_error`` (data -> base -> data),
    ``max_inverse_roundtrip_error`` (base -> data -> base), and
    ``max_abs_logdet_sum`` (forward logdet + inverse logdet).  ``ok`` requires
    finite values and, when ``tolerance`` is given, all three errors within it.
    """
    x_tensor = model._prepare(x)
    model._validate_input(x_tensor)
    with torch.no_grad():
        z, forward_logdet = model.forward(x_tensor)
        x_recovered, inverse_logdet = model.inverse(z)
        z_recovered, _ = model.forward(x_recovered)
        roundtrip = x_recovered - x_tensor
        inverse_roundtrip = z_recovered - z
        logdet_sum = forward_logdet + inverse_logdet
        checked = [
            x_tensor,
            z,
            x_recovered,
            z_recovered,
            forward_logdet,
            inverse_logdet,
            roundtrip,
            inverse_roundtrip,
            logdet_sum,
        ]
        all_finite = all(bool(torch.isfinite(t).all().item()) for t in checked)
        non_finite_count = _non_finite_count(checked)

        if all_finite:
            max_roundtrip_error = _max_abs(roundtrip)
            mean_roundtrip_error = _mean_abs(roundtrip)
            max_inverse_roundtrip_error = _max_abs(inverse_roundtrip)
            max_abs_logdet_sum = _max_abs(logdet_sum)
            mean_abs_logdet_sum = _mean_abs(logdet_sum)
            max_abs_forward_logdet = _max_abs(forward_logdet)
            max_abs_inverse_logdet = _max_abs(inverse_logdet)
        else:
            max_roundtrip_error = None
            mean_roundtrip_error = None
            max_inverse_roundtrip_error = None
            max_abs_logdet_sum = None
            mean_abs_logdet_sum = None
            max_abs_forward_logdet = None
            max_abs_inverse_logdet = None

    reason = ""
    if not all_finite:
        reason = "non_finite"
    elif tolerance is not None and (
        max_roundtrip_error > float(tolerance)
        or max_inverse_roundtrip_error > float(tolerance)
        or max_abs_logdet_sum > float(tolerance)
    ):
        reason = "tolerance_exceeded"
    return {
        "n_samples": int(math.prod(x_tensor.shape[:-1])),
        "dim": model.dim,
        "precision": _precision_label(x_tensor.dtype),
        "max_roundtrip_error": max_roundtrip_error,
        "mean_roundtrip_error": mean_roundtrip_error,
        "max_inverse_roundtrip_error": max_inverse_roundtrip_error,
        "max_abs_logdet_sum": max_abs_logdet_sum,
        "mean_abs_logdet_sum": mean_abs_logdet_sum,
        "max_abs_forward_logdet": max_abs_forward_logdet,
        "max_abs_inverse_logdet": max_abs_inverse_logdet,
        "all_finite": all_finite,
        "non_finite_count": non_finite_count,
        "tolerance": None if tolerance is None else float(tolerance),
        "ok": reason == "",
        "reason": reason,
    }


def check_score_directional_derivative(
    model: RealNVP,
    x: Any,
    directions: Any | None = None,
    *,
    step: float = 1e-5,
    tolerance: float = 1e-5,
    seed: int = 0,
) -> dict[str, Any]:
    """Check ``score(x) @ v`` against a central difference of ``log_prob``.

    ``score(x, v) = grad_x log q(x) . v`` is compared with
    ``(log q(x + h v) - log q(x - h v)) / (2 h)`` for unit directions ``v``.
    Non-finite intermediates fail with ``reason="non_finite"``; finite errors
    above ``tolerance`` fail with ``reason="tolerance_exceeded"``.
    """
    x_tensor = model._prepare(x)
    model._validate_input(x_tensor)
    was_vector = x_tensor.ndim == 1
    x_batch = x_tensor.unsqueeze(0) if was_vector else x_tensor
    parameter = next(model.parameters())

    direction_seed: int | None
    if directions is None:
        generator = torch.Generator(device=parameter.device)
        generator.manual_seed(int(seed))
        direction_tensor = torch.randn(
            x_batch.shape,
            generator=generator,
            dtype=parameter.dtype,
            device=parameter.device,
        )
        direction_seed = int(seed)
    else:
        direction_tensor = model._prepare(directions)
        if was_vector and direction_tensor.ndim == 1:
            direction_tensor = direction_tensor.unsqueeze(0)
        if tuple(direction_tensor.shape) != tuple(x_batch.shape):
            raise ValueError(
                f"directions shape {tuple(direction_tensor.shape)} does not match "
                f"input shape {tuple(x_batch.shape)}"
            )
        direction_seed = None

    direction_tensor = direction_tensor / direction_tensor.norm(dim=-1, keepdim=True)
    score = model.score(x_batch)
    with torch.no_grad():
        plus = model.log_prob(x_batch + float(step) * direction_tensor)
        minus = model.log_prob(x_batch - float(step) * direction_tensor)
        if not math.isfinite(float(step)) or float(step) == 0.0:
            numeric = torch.full_like(plus, float("nan"))
        else:
            numeric = (plus - minus) / (2.0 * float(step))
    analytic = (score * direction_tensor).sum(dim=-1)
    error = (numeric - analytic).abs()

    checked = [score, plus, minus, numeric, analytic, error]
    all_finite = all(bool(torch.isfinite(t).all().item()) for t in checked)
    non_finite_count = _non_finite_count(checked)
    if all_finite:
        max_abs_error = _max_abs(error)
        mean_abs_error = _mean_abs(error)
        max_rel_error = _max_abs(error / analytic.abs().clamp_min(1e-12))
    else:
        max_abs_error = None
        mean_abs_error = None
        max_rel_error = None

    reason = ""
    if not all_finite:
        reason = "non_finite"
    elif max_abs_error > float(tolerance):
        reason = "tolerance_exceeded"
    return {
        "n_samples": int(math.prod(x_batch.shape[:-1])),
        "dim": model.dim,
        "precision": _precision_label(x_batch.dtype),
        "step": float(step),
        "tolerance": float(tolerance),
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "max_rel_error": max_rel_error,
        "all_finite": all_finite,
        "non_finite_count": non_finite_count,
        "ok": reason == "",
        "reason": reason,
        "direction_seed": direction_seed,
    }


__all__ = [
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_VERSION",
    "RealNVP",
    "check_roundtrip",
    "check_score_directional_derivative",
]
