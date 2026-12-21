"""Analytic affine-plane validation for normal-score denoising.

An affine plane ``m + U t`` with orthonormal tangent basis ``U`` in ``R^D``
(``d < D``) gives closed-form targets for the experiments:

* ``true_normal_score(y) = -P_N(y - m) / sigma_dir^2`` when the normal noise is
  independent Gaussian with directional variance ``sigma_dir^2``.
* At update strength ``alpha=0`` the normal-score update returns the input
  unchanged; at ``alpha=1`` it removes the normal residual exactly and leaves
  the tangent component untouched, matching the local PCA projection
  ``m + U U^T (y - m)``.
* Matching expected noise energy uses
  ``sigma_NID^2 = D * sigma_IID^2 / (D - d)`` (``updates.matched_energy_variance``).

All sampling is deterministic from explicit seeds, and all inflation / update
steps go through :mod:`image_generation.updates`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .common import resolve_device
from .realnvp import (
    RealNVP,
    check_roundtrip,
    check_score_directional_derivative,
)
from .updates import (
    empirical_mean_squared_perturbation,
    expected_mean_squared_perturbation,
    isotropic_inflation,
    local_pca_projection,
    matched_energy_variance,
    normal_inflation,
    normal_project,
    normal_projector_from_basis,
    normal_score_update,
    tangent_project,
)

_SEED_MODULUS = 2**32

DEFAULT_PLANE_CONFIG: dict[str, Any] = {
    "dim": 4,
    "intrinsic_dim": 2,
    "seed": 0,
    "tangent_std": 1.0,
    "sigma2_iid": 1e-2,
    "energy_samples": 20000,
    "energy_tolerance_sigmas": 5.0,
    "train_samples": 512,
    "test_samples": 256,
    "flow_steps": 200,
    "flow_layers": 2,
    "flow_hidden_dim": 32,
    "flow_learning_rate": 5e-3,
    "flow_batch_size": None,
    "flow_activation": "silu",
    "flow_scale_limit": 2.0,
    "flow_grad_clip": 10.0,
    "base_samples": 128,
    "dtype": "float64",
    "fd_step": 1e-5,
    "fd_tolerance": 1e-5,
    "analytic_tolerance": 1e-8,
    "roundtrip_tolerance": 1e-6,
}


def _seed_value(seed: int, offset: int = 0) -> int:
    return (int(seed) + int(offset)) % _SEED_MODULUS


def _max_abs_np(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return 0.0
    return float(np.max(np.abs(array)))


@dataclass(frozen=True)
class AffinePlane:
    """An affine plane ``mean + tangent_basis @ t`` in ``R^dim``."""

    mean: np.ndarray
    tangent_basis: np.ndarray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float64)
        basis = np.asarray(self.tangent_basis, dtype=np.float64)
        if mean.ndim != 1:
            raise ValueError(f"plane mean must be 1-D, got shape {mean.shape}")
        if basis.ndim != 2 or basis.shape[0] != mean.shape[0]:
            raise ValueError(
                f"tangent_basis must have shape (D, d) with D={mean.shape[0]}, "
                f"got {basis.shape}"
            )
        if not (1 <= basis.shape[1] < mean.shape[0]):
            raise ValueError(
                f"plane requires 1 <= d < D, got D={mean.shape[0]}, d={basis.shape[1]}"
            )
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(basis)):
            raise ValueError("plane geometry must be finite")
        gram = basis.T @ basis
        if not np.allclose(gram, np.eye(basis.shape[1]), atol=1e-8):
            raise ValueError("tangent_basis columns must be orthonormal")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "tangent_basis", basis)

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    @property
    def intrinsic_dim(self) -> int:
        return int(self.tangent_basis.shape[1])

    @property
    def normal_dim(self) -> int:
        return self.dim - self.intrinsic_dim

    @property
    def normal_projector(self) -> np.ndarray:
        return np.asarray(normal_projector_from_basis(self.tangent_basis))

    def project_normal(self, values: Any) -> np.ndarray:
        return np.asarray(normal_project(values, self.tangent_basis))

    def project_tangent(self, values: Any) -> np.ndarray:
        return np.asarray(tangent_project(values, self.tangent_basis))


def make_affine_plane(
    dim: int,
    intrinsic_dim: int,
    seed: int,
    *,
    mean: Any | None = None,
) -> AffinePlane:
    """Create a deterministic affine plane with an orthonormal tangent basis."""
    dim = int(dim)
    intrinsic_dim = int(intrinsic_dim)
    if not (1 <= intrinsic_dim < dim):
        raise ValueError(
            f"make_affine_plane requires 1 <= intrinsic_dim < dim, got "
            f"dim={dim}, intrinsic_dim={intrinsic_dim}"
        )
    rng = np.random.default_rng(_seed_value(seed))
    raw = rng.normal(size=(dim, intrinsic_dim))
    basis, triangular = np.linalg.qr(raw)
    diagonal = np.diag(triangular)
    signs = np.where(diagonal < 0.0, -1.0, 1.0)
    basis = basis * signs
    if mean is None:
        mean_array = rng.normal(size=dim) * 0.5
    else:
        mean_array = np.asarray(mean, dtype=np.float64)
        if mean_array.shape != (dim,):
            raise ValueError(f"mean must have shape ({dim},), got {mean_array.shape}")
    return AffinePlane(mean=mean_array, tangent_basis=basis)


def sample_plane_points(
    plane: AffinePlane,
    n_samples: int,
    *,
    seed: int,
    tangent_std: float = 1.0,
) -> np.ndarray:
    """Draw Gaussian tangent coordinates and embed them on the plane."""
    n_samples = int(n_samples)
    if n_samples < 0:
        raise ValueError(f"n_samples must be non-negative, got {n_samples}")
    tangent_std = float(tangent_std)
    if tangent_std < 0.0:
        raise ValueError(f"tangent_std must be non-negative, got {tangent_std}")
    rng = np.random.default_rng(_seed_value(seed))
    coordinates = rng.normal(0.0, tangent_std, size=(n_samples, plane.intrinsic_dim))
    return plane.mean + coordinates @ plane.tangent_basis.T


def sample_inflated_plane_points(
    plane: AffinePlane,
    n_samples: int,
    *,
    mode: str,
    sigma2_dir: float,
    seed: int,
    tangent_std: float = 1.0,
) -> np.ndarray:
    """Sample clean plane points and inflate them with IID or NID noise."""
    mode_key = str(mode).lower()
    if mode_key not in ("iid", "isotropic", "nid", "normal"):
        raise ValueError(f"unknown inflation mode: {mode!r}")
    n_samples = int(n_samples)
    if n_samples < 0:
        raise ValueError(f"n_samples must be non-negative, got {n_samples}")
    tangent_std = float(tangent_std)
    if tangent_std < 0.0:
        raise ValueError(f"tangent_std must be non-negative, got {tangent_std}")
    rng = np.random.default_rng(_seed_value(seed))
    coordinates = rng.normal(0.0, tangent_std, size=(n_samples, plane.intrinsic_dim))
    clean = plane.mean + coordinates @ plane.tangent_basis.T
    epsilon = rng.normal(size=(n_samples, plane.dim))
    if mode_key in ("iid", "isotropic"):
        return np.asarray(isotropic_inflation(clean, epsilon, float(sigma2_dir)))
    return np.asarray(
        normal_inflation(clean, epsilon, plane.tangent_basis, float(sigma2_dir))
    )


def plane_noise_statistics(
    plane: AffinePlane,
    *,
    n_samples: int = 20000,
    sigma2_iid: float = 1e-2,
    seed: int = 0,
    tangent_std: float = 1.0,
    tolerance_sigmas: float = 5.0,
) -> dict[str, Any]:
    """Compare empirical IID and matched-energy NID noise energies.

    The directional NID variance is fixed to ``D * sigma2_iid / (D - d)`` so
    both noises have the same expected mean squared perturbation.  The report
    records both expected and empirical per-direction variances and energies,
    and checks that the empirical energy difference lies within the reported
    sampling error.
    """
    n_samples = int(n_samples)
    if n_samples < 1:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    sigma2_iid = float(sigma2_iid)
    if sigma2_iid < 0.0:
        raise ValueError(f"sigma2_iid must be non-negative, got {sigma2_iid}")
    tolerance_sigmas = float(tolerance_sigmas)
    if tolerance_sigmas < 0.0:
        raise ValueError(
            f"tolerance_sigmas must be non-negative, got {tolerance_sigmas}"
        )

    clean_rng = np.random.default_rng(_seed_value(seed))
    coordinates = clean_rng.normal(
        0.0, float(tangent_std), size=(n_samples, plane.intrinsic_dim)
    )
    clean = plane.mean + coordinates @ plane.tangent_basis.T
    epsilon_iid = np.random.default_rng(_seed_value(seed, 1)).normal(
        size=(n_samples, plane.dim)
    )
    epsilon_nid = np.random.default_rng(_seed_value(seed, 2)).normal(
        size=(n_samples, plane.dim)
    )
    sigma2_nid = matched_energy_variance(sigma2_iid, plane.dim, plane.intrinsic_dim)
    inflated_iid = np.asarray(isotropic_inflation(clean, epsilon_iid, sigma2_iid))
    inflated_nid = np.asarray(
        normal_inflation(clean, epsilon_nid, plane.tangent_basis, sigma2_nid)
    )
    noise_iid = inflated_iid - clean
    noise_nid = inflated_nid - clean

    empirical_iid = empirical_mean_squared_perturbation(noise_iid)
    empirical_nid = empirical_mean_squared_perturbation(noise_nid)
    expected_iid = expected_mean_squared_perturbation(
        plane.dim, plane.intrinsic_dim, sigma2_iid, "iid"
    )
    expected_nid = expected_mean_squared_perturbation(
        plane.dim, plane.intrinsic_dim, sigma2_nid, "nid"
    )

    iid_tangent = np.asarray(tangent_project(noise_iid, plane.tangent_basis))
    iid_normal = np.asarray(normal_project(noise_iid, plane.tangent_basis))
    nid_tangent = np.asarray(tangent_project(noise_nid, plane.tangent_basis))
    nid_normal = np.asarray(normal_project(noise_nid, plane.tangent_basis))

    def directional_variance(residual: np.ndarray, count: int) -> float:
        if count <= 0:
            return 0.0
        return float(np.sum(residual**2) / (n_samples * count))

    direction_variance = {
        "iid_expected": sigma2_iid,
        "nid_normal_expected": sigma2_nid,
        "nid_tangent_expected": 0.0,
        "iid_tangent_empirical": directional_variance(iid_tangent, plane.intrinsic_dim),
        "iid_normal_empirical": directional_variance(iid_normal, plane.normal_dim),
        "nid_tangent_empirical": directional_variance(nid_tangent, plane.intrinsic_dim),
        "nid_normal_empirical": directional_variance(nid_normal, plane.normal_dim),
    }

    se_iid = sigma2_iid * math.sqrt(2.0 * plane.dim / n_samples)
    se_nid = sigma2_nid * math.sqrt(2.0 * plane.normal_dim / n_samples)
    combined_se = math.hypot(se_iid, se_nid)
    tolerance = tolerance_sigmas * combined_se
    difference = float(empirical_iid - empirical_nid)
    within_tolerance = abs(difference) <= tolerance

    return {
        "dim": plane.dim,
        "intrinsic_dim": plane.intrinsic_dim,
        "normal_dim": plane.normal_dim,
        "n_samples": n_samples,
        "seed": int(seed),
        "tangent_std": float(tangent_std),
        "sigma2_iid": sigma2_iid,
        "sigma2_nid_matched": sigma2_nid,
        "expected_energy": {"iid": expected_iid, "nid": expected_nid},
        "empirical_energy": {"iid": empirical_iid, "nid": empirical_nid},
        "direction_variance": direction_variance,
        "energy_difference": difference,
        "sampling_se": {
            "iid": se_iid,
            "nid": se_nid,
            "combined": combined_se,
        },
        "tolerance_sigmas": tolerance_sigmas,
        "tolerance": tolerance,
        "within_tolerance": bool(within_tolerance),
    }


def true_gaussian_score(
    y: Any,
    plane: AffinePlane,
    *,
    tangent_variance: float,
    normal_variance: float,
) -> np.ndarray:
    """Exact Gaussian score for a plane Gaussian covariance.

    The distribution has variance ``tangent_variance`` along the plane and
    ``normal_variance`` along every normal direction.
    """
    tangent_variance = float(tangent_variance)
    normal_variance = float(normal_variance)
    if tangent_variance <= 0.0:
        raise ValueError("tangent_variance must be positive")
    if normal_variance <= 0.0:
        raise ValueError("normal_variance must be positive")
    centered = np.asarray(y, dtype=np.float64) - plane.mean
    tangent = np.asarray(tangent_project(centered, plane.tangent_basis))
    normal = np.asarray(normal_project(centered, plane.tangent_basis))
    return -tangent / tangent_variance - normal / normal_variance


def true_normal_score(
    y: Any,
    plane: AffinePlane,
    *,
    normal_variance: float,
) -> np.ndarray:
    """Exact projected Gaussian normal score ``-P_N(y - m) / normal_variance``."""
    normal_variance = float(normal_variance)
    if normal_variance <= 0.0:
        raise ValueError("normal_variance must be positive")
    centered = np.asarray(y, dtype=np.float64) - plane.mean
    return np.asarray(normal_project(-centered / normal_variance, plane.tangent_basis))


def verify_true_normal_score_update(
    plane: AffinePlane,
    y: Any,
    *,
    sigma2_dir: float,
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Verify strength 0 preserves the input and strength 1 removes P_N(y-m)."""
    y_array = np.asarray(y, dtype=np.float64)
    sigma2_dir = float(sigma2_dir)
    tolerance = float(tolerance)
    score = true_normal_score(y_array, plane, normal_variance=sigma2_dir)
    alpha_zero = np.asarray(
        normal_score_update(y_array, score, plane.tangent_basis, sigma2_dir, alpha=0.0)
    )
    alpha_one = np.asarray(
        normal_score_update(y_array, score, plane.tangent_basis, sigma2_dir, alpha=1.0)
    )

    alpha_zero_diff = _max_abs_np(alpha_zero - y_array)
    alpha_zero_exact = bool(np.array_equal(alpha_zero, y_array))
    alpha_zero_ok = alpha_zero_diff <= tolerance

    normal_before = plane.project_normal(y_array - plane.mean)
    normal_after = plane.project_normal(alpha_one - plane.mean)
    tangent_change = np.asarray(
        tangent_project(alpha_one - y_array, plane.tangent_basis)
    )
    pca_projection = np.asarray(
        local_pca_projection(y_array, plane.mean, plane.tangent_basis)
    )
    normal_before_max = _max_abs_np(normal_before)
    normal_after_max = _max_abs_np(normal_after)
    tangent_change_max = _max_abs_np(tangent_change)
    pca_diff_max = _max_abs_np(alpha_one - pca_projection)
    alpha_one_ok = (
        normal_after_max <= tolerance
        and tangent_change_max <= tolerance
        and pca_diff_max <= tolerance
    )
    return {
        "tolerance": tolerance,
        "sigma2_dir": sigma2_dir,
        "alpha_zero": {
            "max_abs_diff": alpha_zero_diff,
            "exact_equal": alpha_zero_exact,
            "ok": bool(alpha_zero_ok),
        },
        "alpha_one": {
            "normal_residual_before_max_abs": normal_before_max,
            "normal_residual_after_max_abs": normal_after_max,
            "tangent_component_change_max_abs": tangent_change_max,
            "pca_projection_max_abs_diff": pca_diff_max,
            "ok": bool(alpha_one_ok),
        },
        "ok": bool(alpha_zero_ok and alpha_one_ok),
    }


def _resolve_dtype(dtype: Any) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "float64": torch.float64,
        "double": torch.float64,
        "float32": torch.float32,
        "float": torch.float32,
    }
    key = str(dtype).lower()
    if key not in mapping:
        raise ValueError(f"unknown dtype {dtype!r}; expected float64 or float32")
    return mapping[key]


def _resolve_torch_device(device: Any) -> torch.device:
    if device is None:
        return torch.device("cpu")
    if isinstance(device, torch.device):
        return device
    text = str(device)
    if text in ("auto", "cpu", "cuda") or text.startswith("cuda:"):
        return resolve_device(text)
    return torch.device(text)


def learned_score_error(
    model: RealNVP,
    y: Any,
    true_score: Any,
    plane: AffinePlane,
) -> dict[str, Any]:
    """Report the error of a learned score against an analytic target."""
    y_array = np.asarray(y, dtype=np.float64)
    learned_tensor = model.score(y_array)
    learned = learned_tensor.detach().cpu().to(torch.float64).numpy()
    true = np.asarray(true_score, dtype=np.float64)
    if true.shape != learned.shape:
        raise ValueError(
            f"true_score shape {true.shape} does not match learned score "
            f"shape {learned.shape}"
        )
    error = learned - true
    all_finite = bool(
        np.all(np.isfinite(learned))
        and np.all(np.isfinite(true))
        and np.all(np.isfinite(error))
    )
    if not all_finite:
        return {
            "n_samples": int(math.prod(y_array.shape[:-1])) if y_array.ndim > 1 else 1,
            "full_score_rmse": None,
            "full_score_max_abs_error": None,
            "normal_score_rmse": None,
            "normal_score_max_abs_error": None,
            "tangent_score_rmse": None,
            "relative_error": None,
            "normal_relative_error": None,
            "all_finite": False,
        }

    def rmse(values: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum(values**2, axis=-1))))

    full_rmse = rmse(error)
    normal_error = np.asarray(normal_project(error, plane.tangent_basis))
    tangent_error = np.asarray(tangent_project(error, plane.tangent_basis))
    normal_rmse = rmse(normal_error)
    tangent_rmse = rmse(tangent_error)
    full_max = _max_abs_np(error)
    normal_max = _max_abs_np(normal_error)
    true_norm = rmse(true)
    true_normal = np.asarray(normal_project(true, plane.tangent_basis))
    true_normal_norm = rmse(true_normal)
    denominator = max(true_norm, 1e-12)
    normal_denominator = max(true_normal_norm, 1e-12)
    return {
        "n_samples": int(math.prod(y_array.shape[:-1])) if y_array.ndim > 1 else 1,
        "full_score_rmse": full_rmse,
        "full_score_max_abs_error": full_max,
        "normal_score_rmse": normal_rmse,
        "normal_score_max_abs_error": normal_max,
        "tangent_score_rmse": tangent_rmse,
        "relative_error": full_rmse / denominator,
        "normal_relative_error": normal_rmse / normal_denominator,
        "all_finite": True,
    }


def verify_zero_alpha_reproduction(
    model_d: RealNVP,
    model_b: RealNVP,
    plane: AffinePlane,
    *,
    base_eps: Any,
    sigma2_nid: float,
    sigma2_iid: float,
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Verify E/F at ``alpha=0`` reproduce the paired D/B inverse samples."""
    eps_d = model_d._prepare(base_eps)
    eps_b = model_b._prepare(base_eps)
    with torch.no_grad():
        y_d, _ = model_d.inverse(eps_d)
        y_b, _ = model_b.inverse(eps_b)
    score_d = model_d.score(y_d)
    score_b = model_b.score(y_b)
    tangent_d = torch.as_tensor(plane.tangent_basis, dtype=y_d.dtype, device=y_d.device)
    tangent_b = torch.as_tensor(plane.tangent_basis, dtype=y_b.dtype, device=y_b.device)
    e_updated = normal_score_update(
        y_d, score_d, tangent_d, float(sigma2_nid), alpha=0.0
    )
    f_updated = normal_score_update(
        y_b, score_b, tangent_b, float(sigma2_iid), alpha=0.0
    )
    checked = [y_d, y_b, score_d, score_b, e_updated, f_updated]
    all_finite = all(bool(torch.isfinite(t).all().item()) for t in checked)
    if all_finite:
        e_diff = float((e_updated - y_d).abs().max().item()) if y_d.numel() else 0.0
        f_diff = float((f_updated - y_b).abs().max().item()) if y_b.numel() else 0.0
        e_exact = bool(torch.equal(e_updated, y_d))
        f_exact = bool(torch.equal(f_updated, y_b))
    else:
        e_diff = None
        f_diff = None
        e_exact = False
        f_exact = False
    ok = bool(
        all_finite
        and e_diff is not None
        and f_diff is not None
        and e_diff <= float(tolerance)
        and f_diff <= float(tolerance)
    )
    return {
        "alpha": 0.0,
        "n_samples": int(math.prod(y_d.shape[:-1])) if y_d.ndim > 1 else 1,
        "sigma2_nid": float(sigma2_nid),
        "sigma2_iid": float(sigma2_iid),
        "tolerance": float(tolerance),
        "e_versus_d_max_abs_diff": e_diff,
        "f_versus_b_max_abs_diff": f_diff,
        "e_exactly_equals_d": e_exact,
        "f_exactly_equals_b": f_exact,
        "all_finite": all_finite,
        "ok": ok,
    }


def train_plane_flow(
    samples: Any,
    *,
    seed: int,
    n_layers: int = 2,
    hidden_dim: int = 32,
    max_steps: int = 200,
    learning_rate: float = 5e-3,
    batch_size: int | None = None,
    activation: str = "silu",
    scale_limit: float = 2.0,
    grad_clip: float | None = 10.0,
    device: Any = "cpu",
    dtype: Any = torch.float64,
) -> tuple[RealNVP, dict[str, Any]]:
    """Fit a small RealNVP to plane samples by deterministic maximum likelihood."""
    samples_array = np.asarray(samples, dtype=np.float64)
    if samples_array.ndim != 2:
        raise ValueError(
            f"samples must be a 2-D array, got shape {samples_array.shape}"
        )
    n_samples, dim = samples_array.shape
    if n_samples < 1:
        raise ValueError("train_plane_flow requires at least one sample")
    max_steps = int(max_steps)
    if max_steps < 1:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    learning_rate = float(learning_rate)
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    resolved_dtype = _resolve_dtype(dtype)
    resolved_device = _resolve_torch_device(device)
    model_seed = _seed_value(seed)
    model = RealNVP(
        dim=dim,
        n_layers=n_layers,
        hidden_dim=hidden_dim,
        activation=activation,
        scale_limit=scale_limit,
        seed=model_seed,
        dtype=resolved_dtype,
        device=resolved_device,
    )
    data = torch.as_tensor(samples_array, dtype=resolved_dtype, device=resolved_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    requested_batch = None if batch_size is None else int(batch_size)
    if requested_batch is None or requested_batch <= 0 or requested_batch >= n_samples:
        effective_batch = n_samples
    else:
        effective_batch = requested_batch
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_seed_value(seed, 1))
    permutation = torch.randperm(n_samples, generator=generator)
    position = 0
    losses: list[float] = []
    for step in range(max_steps):
        if effective_batch == n_samples:
            batch = data
        else:
            if position + effective_batch > n_samples:
                permutation = torch.randperm(n_samples, generator=generator)
                position = 0
            indices = permutation[position : position + effective_batch].to(
                resolved_device
            )
            position += effective_batch
            batch = data[indices]
        optimizer.zero_grad(set_to_none=True)
        loss = -model.log_prob(batch).mean()
        loss_value = float(loss.detach().item())
        if not math.isfinite(loss_value):
            raise FloatingPointError(
                f"non-finite training loss at step {step}: {loss_value}"
            )
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        optimizer.step()
        losses.append(float(loss.detach().item()))
    history = {
        "n_samples": n_samples,
        "dim": dim,
        "max_steps": max_steps,
        "completed_steps": max_steps,
        "batch_size": effective_batch,
        "learning_rate": learning_rate,
        "grad_clip": None if grad_clip is None else float(grad_clip),
        "model_seed": model_seed,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "finite": bool(all(math.isfinite(value) for value in losses)),
        "loss_history": losses,
    }
    return model, history


def _plane_model_summary(
    plane: AffinePlane,
    *,
    mode: str,
    train_sigma2: float,
    true_tangent_variance: float,
    true_normal_variance: float,
    train_seed: int,
    test_seed: int,
    model_seed: int,
    fd_seed: int,
    base_sample_seed: int,
    config: dict[str, Any],
    resolved_device: torch.device,
    resolved_dtype: torch.dtype,
) -> tuple[dict[str, Any], RealNVP]:
    tangent_std = float(config["tangent_std"])
    train_samples = sample_inflated_plane_points(
        plane,
        int(config["train_samples"]),
        mode=mode,
        sigma2_dir=train_sigma2,
        seed=train_seed,
        tangent_std=tangent_std,
    )
    model, history = train_plane_flow(
        train_samples,
        seed=model_seed,
        n_layers=int(config["flow_layers"]),
        hidden_dim=int(config["flow_hidden_dim"]),
        max_steps=int(config["flow_steps"]),
        learning_rate=float(config["flow_learning_rate"]),
        batch_size=config["flow_batch_size"],
        activation=str(config["flow_activation"]),
        scale_limit=float(config["flow_scale_limit"]),
        grad_clip=config["flow_grad_clip"],
        device=resolved_device,
        dtype=resolved_dtype,
    )
    test_samples = sample_inflated_plane_points(
        plane,
        int(config["test_samples"]),
        mode=mode,
        sigma2_dir=train_sigma2,
        seed=test_seed,
        tangent_std=tangent_std,
    )
    true_score = true_gaussian_score(
        test_samples,
        plane,
        tangent_variance=true_tangent_variance,
        normal_variance=true_normal_variance,
    )
    score_error = learned_score_error(model, test_samples, true_score, plane)
    test_tensor = torch.as_tensor(
        test_samples, dtype=resolved_dtype, device=resolved_device
    )
    roundtrip = check_roundtrip(
        model,
        test_tensor,
        tolerance=float(config["roundtrip_tolerance"]),
    )
    finite_difference = check_score_directional_derivative(
        model,
        test_tensor,
        step=float(config["fd_step"]),
        tolerance=float(config["fd_tolerance"]),
        seed=fd_seed,
    )
    sampled = model.sample(int(config["base_samples"]), seed=base_sample_seed)
    sampling_finite = bool(torch.isfinite(sampled).all().item())
    sampling = {
        "seed": int(base_sample_seed),
        "n_samples": int(sampled.shape[0]),
        "shape": list(sampled.shape),
        "finite": sampling_finite,
        "max_abs_value": (
            float(sampled.abs().max().item())
            if sampling_finite and sampled.numel() > 0
            else None
        ),
        "mean_norm": (
            float(sampled.mean(dim=0).norm().item())
            if sampling_finite and sampled.numel() > 0
            else None
        ),
    }
    summary = {
        "mode": mode,
        "training_sigma2": float(train_sigma2),
        "training": history,
        "roundtrip": roundtrip,
        "finite_difference": finite_difference,
        "learned_score_error": score_error,
        "sampling": sampling,
    }
    return summary, model


def run_plane_diagnostics(
    config: dict[str, Any] | None = None,
    *,
    device: Any = None,
) -> dict[str, Any]:
    """Run the full analytic affine-plane validation suite."""
    merged = dict(DEFAULT_PLANE_CONFIG)
    if config:
        merged.update(config)
    if device is not None:
        merged["device"] = device
    dim = int(merged["dim"])
    intrinsic_dim = int(merged["intrinsic_dim"])
    seed = int(merged["seed"])
    tangent_std = float(merged["tangent_std"])
    if tangent_std <= 0.0:
        raise ValueError(f"tangent_std must be positive, got {tangent_std}")
    sigma2_iid = float(merged["sigma2_iid"])
    resolved_device = _resolve_torch_device(merged.get("device", "cpu"))
    resolved_dtype = _resolve_dtype(merged.get("dtype", "float64"))

    seeds = {
        "geometry": _seed_value(seed, 0),
        "noise_energy": _seed_value(seed, 1000),
        "analytic_nid": _seed_value(seed, 2000),
        "train_nid": _seed_value(seed, 3000),
        "test_nid": _seed_value(seed, 4000),
        "train_iid": _seed_value(seed, 5000),
        "test_iid": _seed_value(seed, 6000),
        "model_d": _seed_value(seed, 7000),
        "model_b": _seed_value(seed, 8000),
        "base_eps": _seed_value(seed, 9000),
        "fd_d": _seed_value(seed, 10000),
        "fd_b": _seed_value(seed, 11000),
    }

    plane = make_affine_plane(dim, intrinsic_dim, seed=seeds["geometry"])
    orthonormality_error = float(
        np.max(
            np.abs(
                plane.tangent_basis.T @ plane.tangent_basis
                - np.eye(plane.intrinsic_dim)
            )
        )
    )
    geometry = {
        "dim": plane.dim,
        "intrinsic_dim": plane.intrinsic_dim,
        "normal_dim": plane.normal_dim,
        "mean": plane.mean.tolist(),
        "tangent_basis": plane.tangent_basis.tolist(),
        "orthonormality_max_abs_error": orthonormality_error,
        "seed": seeds["geometry"],
    }

    noise_energy = plane_noise_statistics(
        plane,
        n_samples=int(merged["energy_samples"]),
        sigma2_iid=sigma2_iid,
        seed=seeds["noise_energy"],
        tangent_std=tangent_std,
        tolerance_sigmas=float(merged["energy_tolerance_sigmas"]),
    )
    sigma2_nid = matched_energy_variance(sigma2_iid, plane.dim, plane.intrinsic_dim)

    analytic_tolerance = float(merged["analytic_tolerance"])
    analytic_samples = sample_inflated_plane_points(
        plane,
        int(merged["test_samples"]),
        mode="nid",
        sigma2_dir=sigma2_nid,
        seed=seeds["analytic_nid"],
        tangent_std=tangent_std,
    )
    normal_update = verify_true_normal_score_update(
        plane,
        analytic_samples,
        sigma2_dir=sigma2_nid,
        tolerance=analytic_tolerance,
    )
    full_true_score = true_gaussian_score(
        analytic_samples,
        plane,
        tangent_variance=tangent_std**2,
        normal_variance=sigma2_nid,
    )
    normal_true_score = true_normal_score(
        analytic_samples, plane, normal_variance=sigma2_nid
    )
    projected_full = np.asarray(normal_project(full_true_score, plane.tangent_basis))
    consistency_error = _max_abs_np(projected_full - normal_true_score)
    analytic_section = {
        "sigma2_nid": sigma2_nid,
        "n_samples": len(analytic_samples),
        "true_normal_score_vs_projected_full_max_abs_diff": consistency_error,
        "update": normal_update,
        "ok": bool(normal_update["ok"] and consistency_error <= analytic_tolerance),
    }

    d_summary, model_d = _plane_model_summary(
        plane,
        mode="nid",
        train_sigma2=sigma2_nid,
        true_tangent_variance=tangent_std**2,
        true_normal_variance=sigma2_nid,
        train_seed=seeds["train_nid"],
        test_seed=seeds["test_nid"],
        model_seed=seeds["model_d"],
        fd_seed=seeds["fd_d"],
        base_sample_seed=seeds["base_eps"],
        config=merged,
        resolved_device=resolved_device,
        resolved_dtype=resolved_dtype,
    )
    b_summary, model_b = _plane_model_summary(
        plane,
        mode="iid",
        train_sigma2=sigma2_iid,
        true_tangent_variance=tangent_std**2 + sigma2_iid,
        true_normal_variance=sigma2_iid,
        train_seed=seeds["train_iid"],
        test_seed=seeds["test_iid"],
        model_seed=seeds["model_b"],
        fd_seed=seeds["fd_b"],
        base_sample_seed=seeds["base_eps"],
        config=merged,
        resolved_device=resolved_device,
        resolved_dtype=resolved_dtype,
    )

    base_generator = torch.Generator(device="cpu")
    base_generator.manual_seed(_seed_value(seeds["base_eps"], 1))
    base_eps = torch.randn(
        (int(merged["base_samples"]), plane.dim),
        generator=base_generator,
        dtype=resolved_dtype,
    ).to(resolved_device)
    zero_alpha = verify_zero_alpha_reproduction(
        model_d,
        model_b,
        plane,
        base_eps=base_eps,
        sigma2_nid=sigma2_nid,
        sigma2_iid=sigma2_iid,
        tolerance=0.0,
    )

    failures: list[str] = []
    if not noise_energy["within_tolerance"]:
        failures.append("noise_energy_outside_sampling_error")
    if not analytic_section["ok"]:
        failures.append("analytic_normal_score_update_failed")
    for label, model_summary in (("d_nid", d_summary), ("b_iid", b_summary)):
        if not model_summary["training"]["finite"]:
            failures.append(f"{label}_training_non_finite")
        if not model_summary["roundtrip"]["ok"]:
            reason = model_summary["roundtrip"]["reason"] or "failed"
            failures.append(f"{label}_roundtrip_{reason}")
        if not model_summary["finite_difference"]["ok"]:
            reason = model_summary["finite_difference"]["reason"] or "failed"
            failures.append(f"{label}_finite_difference_{reason}")
        if not model_summary["learned_score_error"]["all_finite"]:
            failures.append(f"{label}_score_non_finite")
        if not model_summary["sampling"]["finite"]:
            failures.append(f"{label}_sampling_non_finite")
    if not zero_alpha["ok"]:
        failures.append("zero_alpha_reproduction_failed")

    merged["device"] = str(resolved_device)
    return {
        "suite": "plane",
        "ok": not failures,
        "failures": failures,
        "seed": seed,
        "config": merged,
        "derived_seeds": seeds,
        "geometry": geometry,
        "noise_energy": noise_energy,
        "analytic_normal_score": analytic_section,
        "models": {"d_nid": d_summary, "b_iid": b_summary},
        "zero_alpha_reproduction": zero_alpha,
    }


__all__ = [
    "DEFAULT_PLANE_CONFIG",
    "AffinePlane",
    "learned_score_error",
    "make_affine_plane",
    "plane_noise_statistics",
    "run_plane_diagnostics",
    "sample_inflated_plane_points",
    "sample_plane_points",
    "train_plane_flow",
    "true_gaussian_score",
    "true_normal_score",
    "verify_true_normal_score_update",
    "verify_zero_alpha_reproduction",
]
