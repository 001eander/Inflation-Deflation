"""Pure numerical building blocks for inflation and denoising updates.

These helpers implement the equations defined in ``docs/image-generation.md``
and work with both NumPy arrays and PyTorch tensors.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:  # torch is a project dependency, but keep modules importable without it
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _is_torch(value: Any) -> bool:
    return torch is not None and isinstance(value, torch.Tensor)


def _matmul(a: Any, b: Any) -> Any:
    return a @ b


def _sqrt(value: float) -> float:
    if value < 0 and not math.isclose(value, 0.0, abs_tol=1e-15):
        raise ValueError(f"variance must be non-negative, got {value}")
    return math.sqrt(max(float(value), 0.0))


def _broadcast_basis(value: Any, tangent_basis: Any) -> Any:
    """Validate vector/basis shape combinations.

    Accepted combinations:
      * ``(D,)`` with ``(D, r)``
      * ``(N, D)`` with a single ``(D, r)`` basis
      * ``(N, D)`` with per-sample ``(N, D, r)`` bases
    """
    vectors_ndim = value.ndim
    basis_ndim = tangent_basis.ndim
    if vectors_ndim == 1:
        if basis_ndim == 2:
            return value, tangent_basis
        raise ValueError("1-D vector requires a (D, r) tangent basis")
    if vectors_ndim == 2:
        if basis_ndim == 2:
            if value.shape[-1] != tangent_basis.shape[0]:
                raise ValueError(
                    f"dimension mismatch: {tuple(value.shape)} vs "
                    f"{tuple(tangent_basis.shape)}"
                )
            return value, tangent_basis
        if basis_ndim == 3:
            if value.shape != tangent_basis.shape[:2]:
                raise ValueError(
                    f"dimension mismatch: {tuple(value.shape)} vs "
                    f"{tuple(tangent_basis.shape)}"
                )
            return value, tangent_basis
    raise ValueError(
        f"incompatible vector shape {tuple(value.shape)} and tangent basis shape "
        f"{tuple(tangent_basis.shape)}"
    )


def _coeffs(value: Any, basis: Any) -> Any:
    """Tangent coefficients ``v U`` for single or per-sample bases."""
    if basis.ndim == 2:
        return value @ basis
    if _is_torch(value):
        return (value.unsqueeze(-1) * basis).sum(dim=1)
    return np.einsum("nd,ndr->nr", value, basis)


def _combine(coeffs: Any, basis: Any) -> Any:
    """Map tangent coefficients back to ambient space ``coeffs U^T``."""
    if basis.ndim == 2:
        return coeffs @ basis.T
    if _is_torch(coeffs):
        return (coeffs.unsqueeze(1) * basis).sum(dim=-1)
    return np.einsum("nr,ndr->nd", coeffs, basis)


def normal_project(vectors: Any, tangent_basis: Any) -> Any:
    """Project vectors onto the normal space: ``v - U U^T v``.

    ``tangent_basis`` contains an orthonormal tangent basis in its columns.
    It may be a single ``(D, r)`` matrix or per-sample ``(N, D, r)`` stack.
    """
    value, basis = _broadcast_basis(vectors, tangent_basis)
    return value - _combine(_coeffs(value, basis), basis)


def tangent_project(vectors: Any, tangent_basis: Any) -> Any:
    """Project vectors onto the tangent space: ``U U^T v``."""
    value, basis = _broadcast_basis(vectors, tangent_basis)
    return _combine(_coeffs(value, basis), basis)


def normal_projector_from_basis(tangent_basis: Any) -> Any:
    """Build the explicit ``P_N = I - U U^T`` projector for a single basis."""
    if tangent_basis.ndim != 2:
        raise ValueError("normal_projector_from_basis expects a single (D, r) basis")
    if _is_torch(tangent_basis):
        identity = torch.eye(
            tangent_basis.shape[0],
            dtype=tangent_basis.dtype,
            device=tangent_basis.device,
        )
    else:
        identity = np.eye(tangent_basis.shape[0], dtype=tangent_basis.dtype)
    return identity - tangent_basis @ tangent_basis.T


def matched_energy_variance(sigma2_iid: float, dim: int, intrinsic_dim: int) -> float:
    """Return ``D * sigma_iid^2 / (D - d)`` for matched expected noise energy."""
    dim = int(dim)
    intrinsic_dim = int(intrinsic_dim)
    if intrinsic_dim < 0 or intrinsic_dim >= dim:
        raise ValueError(
            f"matched-energy scaling requires 0 <= d < D, got D={dim}, d={intrinsic_dim}"
        )
    return float(dim) * float(sigma2_iid) / float(dim - intrinsic_dim)


def expected_mean_squared_perturbation(
    dim: int, intrinsic_dim: int, sigma2: float, mode: str
) -> float:
    """Expected per-sample mean squared perturbation (energy)."""
    if mode in ("iid", "isotropic"):
        return float(dim) * float(sigma2)
    if mode in ("nid", "normal"):
        return float(int(dim) - int(intrinsic_dim)) * float(sigma2)
    raise ValueError(f"unknown noise mode: {mode!r}")


def empirical_mean_squared_perturbation(noise: Any) -> float:
    """Measured mean over samples of ``||noise||^2``."""
    if _is_torch(noise):
        return float((noise**2).sum(dim=-1).mean().item())
    array = np.asarray(noise, dtype=np.float64)
    return float(np.mean(np.sum(array**2, axis=-1)))


def isotropic_inflation(z: Any, epsilon: Any, sigma2: float) -> Any:
    """Add isotropic Gaussian noise scaled by ``sqrt(sigma2)``."""
    return z + _sqrt(sigma2) * epsilon


def normal_inflation(
    z: Any, epsilon: Any, tangent_basis: Any, sigma2_dir: float
) -> Any:
    """Add Gaussian noise only in the normal space at each clean point."""
    return z + _sqrt(sigma2_dir) * normal_project(epsilon, tangent_basis)


def tweedie_update(y: Any, score: Any, sigma2_iid: float) -> Any:
    """One-step Tweedie update using the full log-density input gradient."""
    return y + float(sigma2_iid) * score


def normal_score_update(
    y: Any,
    score: Any,
    tangent_basis: Any,
    sigma2_dir: float,
    alpha: float = 1.0,
) -> Any:
    """Normal-score update ``y + alpha * sigma^2 * P_N(y) g(y)``."""
    return y + (float(alpha) * float(sigma2_dir)) * normal_project(score, tangent_basis)


def local_pca_projection(y: Any, neighborhood_mean: Any, tangent_basis: Any) -> Any:
    """Project onto the local affine tangent plane ``m + U U^T (y - m)``."""
    centered = y - neighborhood_mean
    return neighborhood_mean + tangent_project(centered, tangent_basis)


__all__ = [
    "empirical_mean_squared_perturbation",
    "expected_mean_squared_perturbation",
    "isotropic_inflation",
    "local_pca_projection",
    "matched_energy_variance",
    "normal_inflation",
    "normal_project",
    "normal_projector_from_basis",
    "normal_score_update",
    "tangent_project",
    "tweedie_update",
]
