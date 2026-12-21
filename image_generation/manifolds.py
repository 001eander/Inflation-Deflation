"""Analytic Sphere and Swiss Roll geometry and manifold diagnostics.

The analytic parameterizations follow ``docs/image-generation.md``:

* Unit sphere: ``x(theta, phi) = (sin(theta) cos(phi), sin(theta) sin(phi),
  cos(theta))`` with unit outward normal ``n = x`` and tangent directions
  ``e_theta`` and ``e_phi`` (the raw ``d x / d phi`` has length ``sin(theta)``
  and vanishes at the poles; :meth:`Sphere.tangent_basis` uses the smooth unit
  azimuthal direction instead).
* Swiss Roll: ``x(u, v) = (t cos t, 21 u, t sin t)`` with
  ``t = 1.5 pi (1 + 2 v)``, tangent derivatives ``dx/du``, ``dx/dv`` and the
  analytic unit normal
  ``n(t) = (-sin t - t cos t, 0, cos t - t sin t) / sqrt(1 + t^2)``.

The legacy simulators in :mod:`datasets` are imported read-only for auditing;
in particular ``SwissRollSimulator._transform_x_to_normal`` mutates its input
array in place, so every audit call passes a copy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from . import geometry
from .common import positive_int, resolve_device, seed_value
from .updates import (
    empirical_mean_squared_perturbation,
    expected_mean_squared_perturbation,
    isotropic_inflation,
    local_pca_projection,
    matched_energy_variance,
    normal_inflation,
    normal_project,
    tangent_project,
)


def _finite_float(value: Any, name: str, *, non_negative: bool = False) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if non_negative and number < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return number


def _as_points(points: Any, name: str = "points") -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _broadcast_params(
    first: Any, second: Any, names: tuple[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    a = np.atleast_1d(np.asarray(first, dtype=np.float64))
    b = np.atleast_1d(np.asarray(second, dtype=np.float64))
    try:
        a_b, b_b = np.broadcast_arrays(a, b)
    except ValueError as exc:
        raise ValueError(
            f"{names[0]} shape {a.shape} and {names[1]} shape {b.shape} "
            "are not broadcastable"
        ) from exc
    a_flat = np.asarray(a_b, dtype=np.float64).ravel()
    b_flat = np.asarray(b_b, dtype=np.float64).ravel()
    if not np.all(np.isfinite(a_flat)) or not np.all(np.isfinite(b_flat)):
        raise ValueError(f"{names[0]}/{names[1]} contain non-finite values")
    return a_flat, b_flat


@dataclass(frozen=True)
class ManifoldSamples:
    """Clean manifold samples with analytic parameters and geometry."""

    points: np.ndarray
    """``(N, 3)`` coordinates on the manifold."""

    params: np.ndarray
    """``(N, 2)`` manifold coordinates: ``(theta, phi)`` or ``(u, v)``."""

    normals: np.ndarray
    """``(N, 3)`` analytic unit normals."""

    tangent_basis: np.ndarray
    """``(N, 3, 2)`` orthonormal analytic tangent bases in columns."""


class Sphere:
    """Unit sphere in ``R^3`` with the simulator's ``(theta, phi)`` chart."""

    name = "sphere"
    ambient_dim = 3
    intrinsic_dim = 2

    def points(self, theta: Any, phi: Any) -> np.ndarray:
        theta_flat, phi_flat = _broadcast_params(theta, phi, ("theta", "phi"))
        sin_theta = np.sin(theta_flat)
        return np.stack(
            [
                sin_theta * np.cos(phi_flat),
                sin_theta * np.sin(phi_flat),
                np.cos(theta_flat),
            ],
            axis=1,
        )

    def tangent_derivatives(
        self, theta: Any, phi: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(d x / d theta, d x / d phi)`` (raw derivatives)."""
        theta_flat, phi_flat = _broadcast_params(theta, phi, ("theta", "phi"))
        sin_theta = np.sin(theta_flat)
        cos_theta = np.cos(theta_flat)
        cos_phi = np.cos(phi_flat)
        sin_phi = np.sin(phi_flat)
        d_theta = np.stack(
            [
                cos_theta * cos_phi,
                cos_theta * sin_phi,
                -sin_theta,
            ],
            axis=1,
        )
        d_phi = np.stack(
            [
                -sin_theta * sin_phi,
                sin_theta * cos_phi,
                np.zeros_like(sin_theta),
            ],
            axis=1,
        )
        return d_theta, d_phi

    def tangent_basis(self, theta: Any, phi: Any) -> np.ndarray:
        """Orthonormal tangent basis ``[e_theta, e_phi_unit]``, valid at poles.

        ``e_theta`` equals ``d x / d theta`` and ``e_phi_unit = (-sin phi,
        cos phi, 0)`` is the smooth unit azimuthal direction; it extends
        ``(d x / d phi) / sin(theta)`` continuously to the poles where the
        coordinate derivative vanishes.
        """
        theta_flat, phi_flat = _broadcast_params(theta, phi, ("theta", "phi"))
        d_theta, _ = self.tangent_derivatives(theta_flat, phi_flat)
        e_phi_unit = np.stack(
            [
                -np.sin(phi_flat),
                np.cos(phi_flat),
                np.zeros_like(theta_flat),
            ],
            axis=1,
        )
        return np.stack([d_theta, e_phi_unit], axis=-1)

    def normals(self, theta: Any, phi: Any) -> np.ndarray:
        """Unit radial normal ``n = x``."""
        return self.points(theta, phi)

    def parameters_from_points(self, points: Any) -> tuple[np.ndarray, np.ndarray]:
        array = _as_points(points)
        radius = np.linalg.norm(array, axis=1)
        if np.any(radius == 0.0):
            raise ValueError("cannot recover spherical angles for the origin")
        cos_theta = np.clip(array[:, 2] / radius, -1.0, 1.0)
        theta = np.arccos(cos_theta)
        phi = np.arctan2(array[:, 1], array[:, 0])
        phi = np.where(phi < 0.0, phi + 2.0 * np.pi, phi)
        return theta, phi

    def distance_to_manifold(self, points: Any) -> np.ndarray:
        """Unsigned distance ``| ||x|| - 1 |``."""
        array = _as_points(points)
        return np.abs(np.linalg.norm(array, axis=1) - 1.0)

    def sample(
        self,
        n_samples: int,
        *,
        seed: int = 0,
        distribution: str = "uniform",
    ) -> ManifoldSamples:
        n = positive_int(n_samples, "n_samples", allow_zero=True, require_int_type=True)
        if distribution != "uniform":
            raise ValueError(
                f"unknown sphere sampling distribution {distribution!r}; "
                "expected 'uniform'"
            )
        rng = np.random.default_rng(seed_value(seed))
        cos_theta = rng.uniform(-1.0, 1.0, n)
        theta = np.arccos(cos_theta)
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        return ManifoldSamples(
            points=self.points(theta, phi),
            params=np.stack([theta, phi], axis=1),
            normals=self.normals(theta, phi),
            tangent_basis=self.tangent_basis(theta, phi),
        )


class SwissRoll:
    """Swiss Roll ``x(u, v) = (t cos t, 21 u, t sin t)`` in ``R^3``."""

    name = "swiss_roll"
    ambient_dim = 3
    intrinsic_dim = 2
    t_min = 1.5 * np.pi
    t_max = 4.5 * np.pi
    width = 21.0
    dt_dv = 3.0 * np.pi

    def t_from_v(self, v: Any) -> np.ndarray:
        values = np.asarray(v, dtype=np.float64)
        return 1.5 * np.pi * (1.0 + 2.0 * values)

    def points(self, u: Any, v: Any) -> np.ndarray:
        u_flat, v_flat = _broadcast_params(u, v, ("u", "v"))
        t = self.t_from_v(v_flat)
        return np.stack([t * np.cos(t), self.width * u_flat, t * np.sin(t)], axis=1)

    def tangent_derivatives(self, u: Any, v: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(d x / d u, d x / d v)``."""
        u_flat, v_flat = _broadcast_params(u, v, ("u", "v"))
        t = self.t_from_v(v_flat)
        d_u = np.zeros((u_flat.shape[0], 3), dtype=np.float64)
        d_u[:, 1] = self.width
        a = np.cos(t) - t * np.sin(t)
        b = np.sin(t) + t * np.cos(t)
        d_v = self.dt_dv * np.stack([a, np.zeros_like(t), b], axis=1)
        return d_u, d_v

    def tangent_basis(self, u: Any, v: Any) -> np.ndarray:
        """Orthonormal tangent basis ``[e_u, e_t]`` in columns."""
        u_flat, v_flat = _broadcast_params(u, v, ("u", "v"))
        t = self.t_from_v(v_flat)
        a = np.cos(t) - t * np.sin(t)
        b = np.sin(t) + t * np.cos(t)
        scale = np.sqrt(1.0 + t * t)
        e_u = np.zeros((u_flat.shape[0], 3), dtype=np.float64)
        e_u[:, 1] = 1.0
        e_t = np.stack([a / scale, np.zeros_like(t), b / scale], axis=1)
        return np.stack([e_u, e_t], axis=-1)

    def normals(self, u: Any, v: Any) -> np.ndarray:
        """Analytic unit normal ``n(t)`` (independent of ``u``)."""
        _, v_flat = _broadcast_params(u, v, ("u", "v"))
        t = self.t_from_v(v_flat)
        a = np.cos(t) - t * np.sin(t)
        b = np.sin(t) + t * np.cos(t)
        scale = np.sqrt(1.0 + t * t)
        return np.stack([-b / scale, np.zeros_like(t), a / scale], axis=1)

    def parameters_from_points(self, points: Any) -> tuple[np.ndarray, np.ndarray]:
        array = _as_points(points)
        u = array[:, 1] / self.width
        t = np.linalg.norm(array[:, [0, 2]], axis=1)
        v = (t - self.t_min) / (self.t_max - self.t_min)
        return u, v

    def distance_to_manifold(self, points: Any, *, grid_size: int = 2048) -> np.ndarray:
        """Approximate unsigned distance to the Swiss Roll surface.

        The nearest point on the spiral curve is found by a dense grid search
        followed by a vectorized ternary refinement; the width coordinate is
        projected onto ``[0, 21]`` exactly.
        """
        array = _as_points(points)
        grid = positive_int(grid_size, "grid_size", require_int_type=True)
        if grid < 8:
            raise ValueError(f"grid_size must be at least 8, got {grid}")
        t_grid = np.linspace(self.t_min, self.t_max, grid)
        step = float(t_grid[1] - t_grid[0])
        curve = np.stack([t_grid * np.cos(t_grid), t_grid * np.sin(t_grid)], axis=1)
        tree = cKDTree(curve)
        _, nearest = tree.query(array[:, [0, 2]], k=1)
        nearest = np.asarray(nearest, dtype=np.int64)
        xz = array[:, [0, 2]]
        low = np.maximum(self.t_min, t_grid[nearest] - step)
        high = np.minimum(self.t_max, t_grid[nearest] + step)

        def objective(parameter: np.ndarray) -> np.ndarray:
            cx = parameter * np.cos(parameter)
            cz = parameter * np.sin(parameter)
            return (cx - xz[:, 0]) ** 2 + (cz - xz[:, 1]) ** 2

        for _ in range(60):
            first = low + (high - low) / 3.0
            second = high - (high - low) / 3.0
            first_value = objective(first)
            second_value = objective(second)
            keep_left = first_value <= second_value
            high = np.where(keep_left, second, high)
            low = np.where(keep_left, low, first)
        best_t = 0.5 * (low + high)
        curve_distance = np.sqrt(objective(best_t))
        u_raw = array[:, 1] / self.width
        u_clipped = np.clip(u_raw, 0.0, 1.0)
        width_distance = np.abs(array[:, 1] - self.width * u_clipped)
        return np.sqrt(curve_distance**2 + width_distance**2)

    def sample(
        self,
        n_samples: int,
        *,
        seed: int = 0,
        distribution: str = "uniform",
    ) -> ManifoldSamples:
        n = positive_int(n_samples, "n_samples", allow_zero=True, require_int_type=True)
        rng = np.random.default_rng(seed_value(seed))
        u = rng.uniform(0.0, 1.0, n)
        if distribution == "uniform":
            v = rng.uniform(0.0, 1.0, n)
        elif distribution == "correlated":
            kappa = 5.0
            angle = rng.vonmises(0.0, kappa, n)
            v = (u + angle / (2.0 * np.pi)) % 1.0
        else:
            raise ValueError(
                f"unknown Swiss Roll sampling distribution {distribution!r}; "
                "expected 'uniform' or 'correlated'"
            )
        return ManifoldSamples(
            points=self.points(u, v),
            params=np.stack([u, v], axis=1),
            normals=self.normals(u, v),
            tangent_basis=self.tangent_basis(u, v),
        )


def verify_manifold_geometry(
    manifold: Sphere | SwissRoll | str, *, tolerance: float = 1e-8
) -> dict[str, Any]:
    """Independently check unit normals, tangents and orthogonality."""
    if isinstance(manifold, str):
        if manifold == "sphere":
            manifold = Sphere()
        elif manifold == "swiss_roll":
            manifold = SwissRoll()
        else:
            raise ValueError(f"unknown manifold: {manifold!r}")
    tol = _finite_float(tolerance, "tolerance", non_negative=True)
    if isinstance(manifold, Sphere):
        theta_grid, phi_grid = np.meshgrid(
            np.linspace(0.0, np.pi, 7),
            np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False),
            indexing="ij",
        )
        theta = theta_grid.ravel()
        phi = phi_grid.ravel()
        points = manifold.points(theta, phi)
        normals = manifold.normals(theta, phi)
        basis = manifold.tangent_basis(theta, phi)
        d_theta, d_phi = manifold.tangent_derivatives(theta, phi)
        point_unit_error = float(np.max(np.abs(np.linalg.norm(points, axis=1) - 1.0)))
        derivative_norm_error = float(
            np.max(np.abs(np.linalg.norm(d_phi, axis=1) - np.abs(np.sin(theta))))
        )
        derivative_orthogonality = float(
            max(
                np.max(np.abs(np.sum(normals * d_theta, axis=1))),
                np.max(np.abs(np.sum(normals * d_phi, axis=1))),
            )
        )
    elif isinstance(manifold, SwissRoll):
        u_grid, v_grid = np.meshgrid(
            np.linspace(0.0, 1.0, 4),
            np.linspace(0.0, 1.0, 5),
            indexing="ij",
        )
        u = u_grid.ravel()
        v = v_grid.ravel()
        points = manifold.points(u, v)
        normals = manifold.normals(u, v)
        basis = manifold.tangent_basis(u, v)
        d_u, d_v = manifold.tangent_derivatives(u, v)
        point_unit_error = None
        derivative_norm_error = None
        derivative_orthogonality = float(
            max(
                np.max(np.abs(np.sum(normals * d_u, axis=1))),
                np.max(np.abs(np.sum(normals * d_v, axis=1))),
            )
        )
    else:
        raise TypeError(f"unsupported manifold object: {type(manifold).__name__}")

    normal_unit_error = float(np.max(np.abs(np.linalg.norm(normals, axis=1) - 1.0)))
    basis_norms = np.linalg.norm(basis, axis=1)
    basis_unit_error = float(np.max(np.abs(basis_norms - 1.0)))
    basis_orthogonality = float(
        np.max(np.abs(np.sum(basis[:, :, 0] * basis[:, :, 1], axis=1)))
    )
    basis_normal_orthogonality = float(
        np.max(np.abs(np.einsum("nd,ndk->nk", normals, basis)))
    )
    normal_tangent_orthogonality = max(
        derivative_orthogonality, basis_normal_orthogonality
    )
    report: dict[str, Any] = {
        "manifold": manifold.name,
        "ambient_dim": 3,
        "intrinsic_dim": 2,
        "n_points": int(points.shape[0]),
        "tolerance": tol,
        "normal_unit_max_abs_error": normal_unit_error,
        "tangent_basis_unit_max_abs_error": basis_unit_error,
        "tangent_basis_orthogonality_max_abs_dot": basis_orthogonality,
        "normal_tangent_orthogonality_max_abs_dot": normal_tangent_orthogonality,
    }
    if isinstance(manifold, Sphere):
        report["point_unit_norm_max_abs_error"] = point_unit_error
        report["tangent_derivative_norm_vs_sin_theta_max_abs_error"] = (
            derivative_norm_error
        )
    else:
        cross = np.cross(d_u, d_v)
        cross_norm = np.linalg.norm(cross, axis=1)
        if np.any(cross_norm == 0.0):
            raise ValueError("degenerate Swiss Roll tangent derivative cross product")
        cross_unit = cross / cross_norm[:, None]
        abs_cos = np.clip(np.abs(np.sum(cross_unit * normals, axis=1)), 0.0, 1.0)
        report["cross_product_normal_abs_cos_min"] = float(np.min(abs_cos))
        report["cross_product_normal_abs_cos_max"] = float(np.max(abs_cos))
    report["ok"] = bool(
        normal_unit_error <= tol
        and basis_unit_error <= tol
        and basis_orthogonality <= tol
        and normal_tangent_orthogonality <= tol
        and (point_unit_error is None or point_unit_error <= tol)
        and (derivative_norm_error is None or derivative_norm_error <= tol)
        and (
            "cross_product_normal_abs_cos_min" not in report
            or abs(report["cross_product_normal_abs_cos_min"] - 1.0) <= tol
        )
    )
    return report


def audit_legacy_swiss_roll(
    v_values: Sequence[float] | None = None, *, u: float = 0.5
) -> dict[str, Any]:
    """Audit the legacy simulator normal against the analytic normal/tangent.

    Imports :class:`datasets.swiss_roll_simulator.SwissRollSimulator` without
    modifying it and passes a copy to ``_transform_x_to_normal`` because that
    method zeroes the y column in place.  The default five points reproduce
    the documented ``|old_normal . e_t|`` range of about ``0.094-0.276``.
    """
    from datasets.swiss_roll_simulator import SwissRollSimulator

    if v_values is None:
        values = np.array([0.0, 1.0 / 6.0, 0.5, 5.0 / 6.0, 1.0], dtype=np.float64)
    else:
        values = np.asarray(list(v_values), dtype=np.float64)
        if values.ndim != 1 or values.size < 1:
            raise ValueError("v_values must be a non-empty 1-D sequence")
        if not np.all(np.isfinite(values)):
            raise ValueError("v_values contains non-finite values")
    n = values.shape[0]
    u_array = np.full(n, float(u), dtype=np.float64)
    if not np.isfinite(float(u)):
        raise ValueError("u must be finite")
    simulator = SwissRollSimulator(
        latent_dim=2,
        data_dim=3,
        latent_distribution="correlated",
        noise_type="normal",
    )
    points = np.asarray(
        simulator._transform_z_to_x(u_array, values, mode="numpy"),
        dtype=np.float64,
    )
    caller_before = points.copy()
    probe = points.copy()
    old_normals = np.asarray(simulator._transform_x_to_normal(probe), dtype=np.float64)
    if old_normals.shape != points.shape:
        raise ValueError(
            f"legacy simulator returned normals with shape {old_normals.shape}, "
            f"expected {points.shape}"
        )
    if not np.all(np.isfinite(old_normals)):
        raise ValueError("legacy simulator returned non-finite normals")
    norms = np.linalg.norm(old_normals, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("legacy simulator returned a zero normal")
    old_unit = old_normals / norms

    roll = SwissRoll()
    analytic_points = roll.points(u_array, values)
    analytic_normals = roll.normals(u_array, values)
    e_t = roll.tangent_basis(u_array, values)[:, :, 1]
    tangent_dots = np.abs(np.sum(old_unit * e_t, axis=1))
    analytic_dots = np.abs(np.sum(old_unit * analytic_normals, axis=1))
    mutated = bool(
        np.allclose(probe[:, 1], 0.0) and not np.allclose(caller_before[:, 1], 0.0)
    )
    preserved = bool(np.array_equal(points, caller_before))
    return {
        "latent_distribution": "correlated",
        "noise_type": "normal",
        "u": float(u),
        "v_values": values.tolist(),
        "abs_dot_tangent": tangent_dots.tolist(),
        "abs_dot_analytic_normal": analytic_dots.tolist(),
        "abs_dot_tangent_min": float(np.min(tangent_dots)),
        "abs_dot_tangent_max": float(np.max(tangent_dots)),
        "abs_dot_analytic_normal_min": float(np.min(analytic_dots)),
        "abs_dot_analytic_normal_max": float(np.max(analytic_dots)),
        "spec_approx_range": [0.094, 0.276],
        "mutates_input_in_place_detected": mutated,
        "caller_array_preserved": preserved,
        "legacy_point_max_abs_error_vs_analytic": float(
            np.max(np.abs(points - analytic_points))
        ),
    }


def audit_legacy_sphere(*, seed: int = 0, sig2: float = 1e-2) -> dict[str, Any]:
    """Audit the legacy sphere simulator's radial normal noise direction."""
    from datasets.sphere_simulator import SphereSimulator

    variance = _finite_float(sig2, "sig2", non_negative=True)
    simulator = SphereSimulator(
        latent_dim=2,
        data_dim=3,
        latent_distribution="correlated",
        noise_type="normal",
    )
    theta_grid, phi_grid = np.meshgrid(
        np.linspace(0.2, np.pi - 0.2, 4),
        np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False),
        indexing="ij",
    )
    theta = theta_grid.ravel()
    phi = phi_grid.ravel()
    legacy_points = np.asarray(
        simulator._transform_z_to_x(theta, phi, mode="numpy"),
        dtype=np.float64,
    )
    analytic_points = Sphere().points(theta, phi)
    state = np.random.get_state()
    try:
        np.random.seed(int(seed) % (2**32))
        noise = np.asarray(
            simulator.create_noise(legacy_points, theta, phi, variance),
            dtype=np.float64,
        )
    finally:
        np.random.set_state(state)
    norms = np.linalg.norm(noise, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        tangent_leak = np.zeros(len(theta), dtype=np.float64)
    else:
        noise_unit = noise / norms
        radial = np.sum(noise_unit * legacy_points, axis=1)
        leak = noise_unit - radial[:, None] * legacy_points
        tangent_leak = np.linalg.norm(leak, axis=1)
    return {
        "latent_distribution": "correlated",
        "noise_type": "normal",
        "n_points": len(theta),
        "max_abs_point_error_vs_analytic": float(
            np.max(np.abs(legacy_points - analytic_points))
        ),
        "max_abs_unit_norm_error": float(
            np.max(np.abs(np.linalg.norm(legacy_points, axis=1) - 1.0))
        ),
        "noise_radial_tangent_leak_max_abs": float(np.max(tangent_leak)),
    }


# ---------------------------------------------------------------------------
# Swiss Roll cross-layer detection
# ---------------------------------------------------------------------------


def swiss_roll_t_from_points(points: Any) -> np.ndarray:
    """Recover the spiral parameter ``t = sqrt(x^2 + z^2)`` from points."""
    array = _as_points(points)
    return np.linalg.norm(array[:, [0, 2]], axis=1)


def cross_layer_mask(
    query_t: Any,
    neighbor_t: Any,
    *,
    threshold_t: float = float(np.pi),
) -> np.ndarray:
    """Flag neighbors belonging to a different spiral layer.

    ``query_t`` may be ``(M,)`` and ``neighbor_t`` ``(M, k)`` or both arrays may
    have identical shapes.  A neighbor is cross-layer when
    ``|t_neighbor - t_query| > threshold_t``.  The default threshold ``pi``
    separates adjacent windings (same-angle layers differ by about ``2 pi``).
    """
    threshold = _finite_float(threshold_t, "threshold_t")
    if threshold <= 0.0:
        raise ValueError(f"threshold_t must be positive, got {threshold_t!r}")
    query = np.asarray(query_t, dtype=np.float64)
    neighbors = np.asarray(neighbor_t, dtype=np.float64)
    if not np.all(np.isfinite(query)) or not np.all(np.isfinite(neighbors)):
        raise ValueError("t values must be finite")
    if query.ndim == 1 and neighbors.ndim == 2 and neighbors.shape[0] == query.shape[0]:
        difference = np.abs(neighbors - query[:, None])
    elif query.shape == neighbors.shape or (query.ndim == 0 and neighbors.ndim >= 1):
        difference = np.abs(neighbors - query)
    else:
        raise ValueError(
            f"query_t shape {query.shape} is incompatible with neighbor_t shape "
            f"{neighbors.shape}"
        )
    return difference > threshold


# ---------------------------------------------------------------------------
# Inflation comparisons
# ---------------------------------------------------------------------------


def compare_inflation_modes(
    manifold: Sphere | SwissRoll,
    samples: ManifoldSamples,
    *,
    sigma2_iid: float,
    seed: int,
    tolerance_sigmas: float = 5.0,
) -> dict[str, Any]:
    """Compare matched-energy and matched-variance IID/NID inflation.

    The IID noise is isotropic ``N(0, sigma2_iid I_D)``; NID noise is projected
    onto the analytic normal space at each clean sample with directional
    variance ``sigma2_nid``.  For the matched-energy comparison
    ``sigma2_nid = D * sigma2_iid / (D - d)``
    (:func:`image_generation.updates.matched_energy_variance`); for the
    matched-variance comparison ``sigma2_nid = sigma2_iid``.  Both expected and
    empirical energies, directional variances, tangent/normal decomposition
    and the sampling-error tolerance for the energy difference are recorded.
    """
    if not isinstance(manifold, (Sphere, SwissRoll)):
        raise TypeError("manifold must be a Sphere or SwissRoll instance")
    points = _as_points(samples.points, "samples.points")
    n_samples = points.shape[0]
    if n_samples < 1:
        raise ValueError("samples must contain at least one point")
    tangent_basis = np.asarray(samples.tangent_basis, dtype=np.float64)
    if tangent_basis.ndim != 3 or tangent_basis.shape[0] != n_samples:
        raise ValueError(
            "samples.tangent_basis must have shape (N, D, d), got "
            f"{tangent_basis.shape}"
        )
    dim = int(points.shape[1])
    intrinsic = int(tangent_basis.shape[2])
    normal_dim = dim - intrinsic
    if intrinsic < 1 or normal_dim < 1:
        raise ValueError(
            "compare_inflation_modes requires a nonzero tangent and normal "
            f"space, got D={dim}, d={intrinsic}"
        )
    if tangent_basis.shape[1] != dim:
        raise ValueError(
            f"tangent basis ambient dimension {tangent_basis.shape[1]} does not "
            f"match points dimension {dim}"
        )
    if not np.all(np.isfinite(tangent_basis)):
        raise ValueError("samples.tangent_basis contains non-finite values")
    sigma2_iid = _finite_float(sigma2_iid, "sigma2_iid", non_negative=True)
    tolerance_sigmas = _finite_float(
        tolerance_sigmas, "tolerance_sigmas", non_negative=True
    )
    sigma2_matched = matched_energy_variance(sigma2_iid, dim, intrinsic)

    def noise_block(
        noise: np.ndarray,
        sigma2_dir: float,
        *,
        expected_iid_total: float | None = None,
        expected_nid_total: float | None = None,
    ) -> dict[str, Any]:
        total_energy = empirical_mean_squared_perturbation(noise)
        tangent_component = np.asarray(tangent_project(noise, tangent_basis))
        normal_component = np.asarray(normal_project(noise, tangent_basis))
        tangent_energy = float(np.mean(np.sum(tangent_component**2, axis=1)))
        normal_energy = float(np.mean(np.sum(normal_component**2, axis=1)))
        reconstruction_error = float(
            np.max(np.abs(tangent_component + normal_component - noise))
        )
        if not all(
            math.isfinite(value)
            for value in (
                total_energy,
                tangent_energy,
                normal_energy,
                reconstruction_error,
            )
        ):
            raise FloatingPointError("non-finite inflation statistics")
        tangent_fraction = tangent_energy / total_energy if total_energy > 0.0 else 0.0
        normal_fraction = normal_energy / total_energy if total_energy > 0.0 else 0.0
        return {
            "expected_total_energy": expected_iid_total,
            "empirical_total_energy": total_energy,
            "empirical_tangent_energy": tangent_energy,
            "empirical_normal_energy": normal_energy,
            "empirical_tangent_fraction": tangent_fraction,
            "empirical_normal_fraction": normal_fraction,
            "tangent_directional_variance": tangent_energy / intrinsic,
            "normal_directional_variance": normal_energy / normal_dim,
            "sigma2_dir": float(sigma2_dir),
            "decomposition_max_abs_error": reconstruction_error,
        }

    def comparison(name: str, sigma2_nid: float, offset: int) -> dict[str, Any]:
        epsilon_iid = np.random.default_rng(seed_value(seed, offset)).normal(
            size=(n_samples, dim)
        )
        epsilon_nid = np.random.default_rng(seed_value(seed, offset + 1)).normal(
            size=(n_samples, dim)
        )
        inflated_iid = isotropic_inflation(points, epsilon_iid, sigma2_iid)
        inflated_nid = normal_inflation(points, epsilon_nid, tangent_basis, sigma2_nid)
        noise_iid = np.asarray(inflated_iid, dtype=np.float64) - points
        noise_nid = np.asarray(inflated_nid, dtype=np.float64) - points
        expected_iid = expected_mean_squared_perturbation(
            dim, intrinsic, sigma2_iid, "iid"
        )
        expected_nid = expected_mean_squared_perturbation(
            dim, intrinsic, sigma2_nid, "nid"
        )
        iid_stats = noise_block(noise_iid, sigma2_iid, expected_iid_total=expected_iid)
        nid_stats = noise_block(noise_nid, sigma2_nid, expected_nid_total=expected_nid)
        empirical_iid = iid_stats["empirical_total_energy"]
        empirical_nid = nid_stats["empirical_total_energy"]
        empirical_difference = float(empirical_iid - empirical_nid)
        expected_difference = float(expected_iid - expected_nid)
        se_iid = (
            sigma2_iid * math.sqrt(2.0 * dim / n_samples) if sigma2_iid > 0.0 else 0.0
        )
        se_nid = (
            sigma2_nid * math.sqrt(2.0 * normal_dim / n_samples)
            if sigma2_nid > 0.0
            else 0.0
        )
        combined_se = math.hypot(se_iid, se_nid)
        tolerance = tolerance_sigmas * combined_se
        within = abs(empirical_difference - expected_difference) <= tolerance
        return {
            "mode": name,
            "sigma2_iid": sigma2_iid,
            "sigma2_nid": float(sigma2_nid),
            "expected_energy": {"iid": float(expected_iid), "nid": float(expected_nid)},
            "empirical_energy": {
                "iid": float(empirical_iid),
                "nid": float(empirical_nid),
            },
            "empirical_tangent_energy": {
                "iid": float(iid_stats["empirical_tangent_energy"]),
                "nid": float(nid_stats["empirical_tangent_energy"]),
            },
            "empirical_normal_energy": {
                "iid": float(iid_stats["empirical_normal_energy"]),
                "nid": float(nid_stats["empirical_normal_energy"]),
            },
            "empirical_tangent_fraction": {
                "iid": float(iid_stats["empirical_tangent_fraction"]),
                "nid": float(nid_stats["empirical_tangent_fraction"]),
            },
            "empirical_normal_fraction": {
                "iid": float(iid_stats["empirical_normal_fraction"]),
                "nid": float(nid_stats["empirical_normal_fraction"]),
            },
            "directional_variance": {
                "iid_tangent_expected": float(sigma2_iid),
                "iid_normal_expected": float(sigma2_iid),
                "nid_tangent_expected": 0.0,
                "nid_normal_expected": float(sigma2_nid),
                "iid_tangent_empirical": float(
                    iid_stats["tangent_directional_variance"]
                ),
                "iid_normal_empirical": float(iid_stats["normal_directional_variance"]),
                "nid_tangent_empirical": float(
                    nid_stats["tangent_directional_variance"]
                ),
                "nid_normal_empirical": float(nid_stats["normal_directional_variance"]),
            },
            "decomposition_max_abs_error": {
                "iid": float(iid_stats["decomposition_max_abs_error"]),
                "nid": float(nid_stats["decomposition_max_abs_error"]),
            },
            "expected_energy_difference": expected_difference,
            "empirical_energy_difference": empirical_difference,
            "sampling_se": {
                "iid": float(se_iid),
                "nid": float(se_nid),
                "combined": float(combined_se),
            },
            "tolerance_sigmas": float(tolerance_sigmas),
            "tolerance": float(tolerance),
            "within_expected_tolerance": bool(within),
        }

    return {
        "manifold": manifold.name,
        "dim": dim,
        "intrinsic_dim": intrinsic,
        "normal_dim": normal_dim,
        "n_samples": int(n_samples),
        "sigma2_iid": float(sigma2_iid),
        "tolerance_sigmas": float(tolerance_sigmas),
        "seed": int(seed),
        "same_energy": comparison(
            "matched_energy", sigma2_matched, seed_value(seed, 1000)
        ),
        "same_variance": comparison(
            "matched_variance", sigma2_iid, seed_value(seed, 2000)
        ),
    }


# ---------------------------------------------------------------------------
# Distribution bias (independent of paired recovery)
# ---------------------------------------------------------------------------


def sphere_distribution_bias(
    points: Any, *, n_theta: int = 6, n_phi: int = 12
) -> dict[str, Any]:
    """Angular grid total variation against the uniform sphere density."""
    array = _as_points(points)
    if array.shape[0] < 1:
        raise ValueError("points must contain at least one sample")
    theta_bins = positive_int(n_theta, "n_theta", require_int_type=True)
    phi_bins = positive_int(n_phi, "n_phi", require_int_type=True)
    theta, phi = Sphere().parameters_from_points(array)
    theta_edges = np.linspace(0.0, np.pi, theta_bins + 1)
    phi_edges = np.linspace(0.0, 2.0 * np.pi, phi_bins + 1)
    theta_index = np.clip(
        np.searchsorted(theta_edges, theta, side="right") - 1, 0, theta_bins - 1
    )
    phi_index = np.clip(
        np.searchsorted(phi_edges, phi, side="right") - 1, 0, phi_bins - 1
    )
    counts = np.zeros((theta_bins, phi_bins), dtype=np.float64)
    np.add.at(counts, (theta_index, phi_index), 1.0)
    empirical = counts / float(array.shape[0])
    theta_mass = 0.5 * (np.cos(theta_edges[:-1]) - np.cos(theta_edges[1:]))
    analytic = np.outer(theta_mass, np.full(phi_bins, 1.0 / phi_bins))
    total_variation = 0.5 * float(np.sum(np.abs(empirical - analytic)))
    return {
        "metric": "angular_grid_total_variation_vs_uniform_sphere",
        "n_samples": int(array.shape[0]),
        "n_theta": theta_bins,
        "n_phi": phi_bins,
        "grid_total_variation": total_variation,
        "max_abs_cell_probability_error": float(np.max(np.abs(empirical - analytic))),
    }


def swiss_roll_distribution_bias(
    points: Any, *, n_u: int = 6, n_v: int = 12
) -> dict[str, Any]:
    """Uniform-``(u, v)`` grid total variation of projected points."""
    array = _as_points(points)
    if array.shape[0] < 1:
        raise ValueError("points must contain at least one sample")
    u_bins = positive_int(n_u, "n_u", require_int_type=True)
    v_bins = positive_int(n_v, "n_v", require_int_type=True)
    roll = SwissRoll()
    u = array[:, 1] / roll.width
    t = swiss_roll_t_from_points(array)
    v = (t - roll.t_min) / (roll.t_max - roll.t_min)
    out_of_bounds = (u < 0.0) | (u > 1.0) | (v < 0.0) | (v > 1.0)
    clipped_u = np.clip(u, 0.0, 1.0)
    clipped_v = np.clip(v, 0.0, 1.0)
    u_edges = np.linspace(0.0, 1.0, u_bins + 1)
    v_edges = np.linspace(0.0, 1.0, v_bins + 1)
    u_index = np.clip(
        np.searchsorted(u_edges, clipped_u, side="right") - 1, 0, u_bins - 1
    )
    v_index = np.clip(
        np.searchsorted(v_edges, clipped_v, side="right") - 1, 0, v_bins - 1
    )
    counts = np.zeros((u_bins, v_bins), dtype=np.float64)
    np.add.at(counts, (u_index, v_index), 1.0)
    empirical = counts / float(array.shape[0])
    analytic = np.full((u_bins, v_bins), 1.0 / float(u_bins * v_bins))
    total_variation = 0.5 * float(np.sum(np.abs(empirical - analytic)))
    return {
        "metric": "parameter_grid_total_variation_vs_uniform_square",
        "n_samples": int(array.shape[0]),
        "n_u": u_bins,
        "n_v": v_bins,
        "grid_total_variation": total_variation,
        "out_of_bounds_fraction": float(np.mean(out_of_bounds)),
        "parameter_mean": {"u": float(np.mean(u)), "v": float(np.mean(v))},
        "parameter_std": {
            "u": float(np.std(u)),
            "v": float(np.std(v)),
        },
    }


# ---------------------------------------------------------------------------
# Flow training and manifold diagnostics
# ---------------------------------------------------------------------------


DEFAULT_MANIFOLD_CONFIG: dict[str, Any] = {
    "seed": 0,
    "library_samples": 300,
    "query_samples": 64,
    "k_values": [8, 16, 32],
    "recovery_k": None,
    "relative_tolerance": 1e-6,
    "sigma2_iid": 1e-2,
    "energy_samples": 4096,
    "energy_tolerance_sigmas": 5.0,
    "max_direction_change_degrees": 30.0,
    "distance_threshold_factor": 2.0,
    "cross_layer_threshold_t": float(np.pi),
    "flow_enabled": True,
    "flow_train_samples": 256,
    "flow_steps": 25,
    "flow_layers": 2,
    "flow_hidden_dim": 16,
    "flow_learning_rate": 5e-3,
    "flow_batch_size": None,
    "flow_activation": "silu",
    "flow_scale_limit": 2.0,
    "flow_grad_clip": 10.0,
    "flow_samples": 64,
    "dtype": "float64",
    "analytic_tolerance": 1e-8,
}


def _stats(values: Any) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("statistics input contains non-finite values")
    flat = array.ravel()
    if flat.size == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p90": None,
            "min": None,
            "max": None,
            "std": None,
            "rmse": None,
        }
    return {
        "count": int(flat.size),
        "mean": float(np.mean(flat)),
        "median": float(np.median(flat)),
        "p90": float(np.quantile(flat, 0.9)),
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "std": float(np.std(flat)),
        "rmse": float(np.sqrt(np.mean(flat**2))),
    }


def _rank_summary(values: Any) -> dict[str, Any]:
    ranks = np.asarray(values, dtype=np.int64).ravel()
    if ranks.size == 0:
        raise ValueError("numerical ranks must not be empty")
    unique = sorted({int(value) for value in ranks.tolist()})
    return {
        "min": int(np.min(ranks)),
        "max": int(np.max(ranks)),
        "mean": float(np.mean(ranks)),
        "counts": {str(rank): int(np.sum(ranks == rank)) for rank in unique},
    }


def _resolve_manifold_device(device: Any) -> Any:
    import torch

    if isinstance(device, torch.device):
        return device
    if device is None:
        return resolve_device("auto")
    return resolve_device(str(device))


def _resolve_manifold_dtype(dtype: Any) -> Any:
    import torch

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


def train_manifold_flow(
    samples: Any,
    *,
    seed: int,
    n_layers: int = 2,
    hidden_dim: int = 16,
    max_steps: int = 25,
    learning_rate: float = 5e-3,
    batch_size: int | None = None,
    activation: str = "silu",
    scale_limit: float = 2.0,
    grad_clip: float | None = 10.0,
    device: Any = "cpu",
    dtype: Any = "float64",
) -> tuple[Any, dict[str, Any]]:
    """Lightly train a :class:`RealNVP` flow on ambient manifold samples."""
    import torch

    from .realnvp import RealNVP

    array = np.asarray(samples, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"samples must be a 2-D array, got shape {array.shape}")
    if array.shape[0] < 1 or array.shape[1] < 2:
        raise ValueError(
            f"samples must have shape (N, D) with N >= 1, D >= 2, got {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("samples contains non-finite values")
    n_samples, dim = array.shape
    steps = positive_int(max_steps, "max_steps", require_int_type=True)
    layers = positive_int(n_layers, "n_layers", require_int_type=True)
    hidden = positive_int(hidden_dim, "hidden_dim", require_int_type=True)
    learning_rate = _finite_float(learning_rate, "learning_rate")
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    scale_limit = _finite_float(scale_limit, "scale_limit")
    if scale_limit <= 0.0:
        raise ValueError(f"scale_limit must be positive, got {scale_limit}")
    if grad_clip is not None:
        grad_clip = _finite_float(grad_clip, "grad_clip", non_negative=True)
    resolved_dtype = _resolve_manifold_dtype(dtype)
    resolved_device = _resolve_manifold_device(device)
    model_seed = seed_value(seed)
    model = RealNVP(
        dim=dim,
        n_layers=layers,
        hidden_dim=hidden,
        activation=activation,
        scale_limit=scale_limit,
        seed=model_seed,
        dtype=resolved_dtype,
        device=resolved_device,
    )
    data = torch.as_tensor(array, dtype=resolved_dtype, device=resolved_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    requested_batch = None if batch_size is None else int(batch_size)
    if requested_batch is None or requested_batch <= 0 or requested_batch >= n_samples:
        effective_batch = n_samples
    else:
        effective_batch = requested_batch
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed_value(seed, 1))
    permutation = torch.randperm(n_samples, generator=generator)
    position = 0
    losses: list[float] = []
    for step in range(steps):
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(float(loss.detach().item()))
    history = {
        "n_samples": int(n_samples),
        "dim": int(dim),
        "max_steps": int(steps),
        "completed_steps": int(steps),
        "batch_size": int(effective_batch),
        "learning_rate": float(learning_rate),
        "grad_clip": None if grad_clip is None else float(grad_clip),
        "model_seed": int(model_seed),
        "initial_loss": float(losses[0]),
        "final_loss": float(losses[-1]),
        "min_loss": float(min(losses)),
        "finite": bool(all(math.isfinite(value) for value in losses)),
        "loss_history": losses,
    }
    return model, history


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_or_none(item) for item in value]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _paired_recovery_setting(
    manifold: Sphere | SwissRoll,
    *,
    clean_points: np.ndarray,
    clean_tangent_basis: np.ndarray,
    clean_normals: np.ndarray,
    library_points: np.ndarray,
    library_ids: np.ndarray,
    query_ids: np.ndarray,
    noisy: np.ndarray,
    recovery_k: int,
    relative_tolerance: float,
    distance_factor: float,
    thresholds: dict[int, float],
    cross_layer_threshold_t: float,
    noise_mode: str,
    sigma2_dir: float,
) -> dict[str, Any]:
    dim = int(clean_points.shape[1])
    intrinsic = int(clean_tangent_basis.shape[2])
    noise = noisy - clean_points
    total_noise = np.linalg.norm(noise, axis=1)
    tangent_component = np.asarray(tangent_project(noise, clean_tangent_basis))
    normal_component = np.asarray(normal_project(noise, clean_tangent_basis))
    tangent_norm = np.linalg.norm(tangent_component, axis=1)
    normal_norm = np.linalg.norm(normal_component, axis=1)
    noisy_stats: dict[str, Any] = {
        "recovery_error": _stats(total_noise),
        "tangent_offset": _stats(tangent_norm),
        "normal_residual_abs": _stats(normal_norm),
    }
    is_sphere = isinstance(manifold, Sphere)
    if is_sphere:
        noisy_radial = np.linalg.norm(noisy, axis=1) - 1.0
        noisy_stats["radial_error_signed"] = _stats(noisy_radial)
        noisy_stats["radial_error_abs"] = _stats(np.abs(noisy_radial))

    analytic_hat = clean_points + tangent_component
    analytic_residual = analytic_hat - clean_points
    analytic_tangent = np.asarray(
        tangent_project(analytic_residual, clean_tangent_basis)
    )
    analytic_normal = np.asarray(normal_project(analytic_residual, clean_tangent_basis))
    analytic_stats: dict[str, Any] = {
        "recovery_error": _stats(np.linalg.norm(analytic_residual, axis=1)),
        "tangent_offset": _stats(np.linalg.norm(analytic_tangent, axis=1)),
        "normal_residual_abs": _stats(np.linalg.norm(analytic_normal, axis=1)),
    }
    if is_sphere:
        analytic_radial = np.linalg.norm(analytic_hat, axis=1) - 1.0
        analytic_stats["radial_error_signed"] = _stats(analytic_radial)
        analytic_stats["radial_error_abs"] = _stats(np.abs(analytic_radial))

    neighborhoods = geometry.find_neighborhoods(
        library_points,
        noisy,
        recovery_k,
        library_ids=library_ids,
        query_ids=query_ids,
        exclude_self=True,
    )
    query_count = noisy.shape[0]
    estimated_hat = np.empty((query_count, dim), dtype=np.float64)
    normal_angles = np.empty(query_count, dtype=np.float64)
    ranks = np.empty(query_count, dtype=np.int64)
    kth_distances = neighborhoods.distances[:, -1].copy()
    for query_index in range(query_count):
        pca = geometry.local_pca(
            library_points[neighborhoods.indices[query_index]],
            tangent_dim=intrinsic,
            relative_tolerance=relative_tolerance,
            kth_distance=float(kth_distances[query_index]),
        )
        estimated_hat[query_index] = np.asarray(
            local_pca_projection(noisy[query_index], pca.mean, pca.tangent_basis),
            dtype=np.float64,
        )
        angle = geometry.normal_space_angle_degrees(
            pca.normal_basis, clean_normals[query_index]
        )
        normal_angles[query_index] = float(np.asarray(angle))
        ranks[query_index] = pca.numerical_rank
    estimated_residual = estimated_hat - clean_points
    estimated_tangent = np.empty((query_count, dim), dtype=np.float64)
    estimated_normal = np.empty((query_count, dim), dtype=np.float64)
    for query_index in range(query_count):
        estimated_tangent[query_index] = np.asarray(
            tangent_project(
                estimated_residual[query_index],
                clean_tangent_basis[query_index],
            )
        )
        estimated_normal[query_index] = np.asarray(
            normal_project(
                estimated_residual[query_index],
                clean_tangent_basis[query_index],
            )
        )
    estimated_stats: dict[str, Any] = {
        "recovery_error": _stats(np.linalg.norm(estimated_residual, axis=1)),
        "tangent_offset": _stats(np.linalg.norm(estimated_tangent, axis=1)),
        "normal_residual_abs": _stats(np.linalg.norm(estimated_normal, axis=1)),
        "normal_angle_degrees": _stats(normal_angles),
        "kth_distance": _stats(kth_distances),
    }
    if is_sphere:
        estimated_radial = np.linalg.norm(estimated_hat, axis=1) - 1.0
        estimated_stats["radial_error_signed"] = _stats(estimated_radial)
        estimated_stats["radial_error_abs"] = _stats(np.abs(estimated_radial))

    if recovery_k in thresholds:
        reliability_threshold = float(thresholds[recovery_k])
    else:
        clean_neighborhoods = geometry.find_neighborhoods(
            library_points,
            clean_points,
            recovery_k,
            library_ids=library_ids,
            query_ids=query_ids,
            exclude_self=True,
        )
        reliability_threshold = float(
            distance_factor * np.median(clean_neighborhoods.kth_distance)
        )
    reliability = geometry.assess_reliability(
        ranks,
        kth_distances,
        ambient_dim=dim,
        tangent_dim=intrinsic,
        max_kth_distance=reliability_threshold,
    )
    estimated_stats["reliability"] = {
        "kth_distance_threshold": reliability_threshold,
        "reliable_count": int(np.sum(reliability.reliable)),
        "reliable_fraction": float(np.mean(reliability.reliable)),
        "reason_counts": dict(reliability.counts),
    }

    if isinstance(manifold, SwissRoll):
        t_query = swiss_roll_t_from_points(clean_points)
        neighbor_points = library_points[neighborhoods.indices]
        flat_neighbors = neighbor_points.reshape(-1, dim)
        t_neighbors = swiss_roll_t_from_points(flat_neighbors).reshape(
            query_count, recovery_k
        )
        mask = cross_layer_mask(
            t_query,
            t_neighbors,
            threshold_t=cross_layer_threshold_t,
        )
        affected = np.any(mask, axis=1)
        nearest_cross = mask[:, 0]
        projected_t = swiss_roll_t_from_points(estimated_hat)
        projected_cross = np.abs(projected_t - t_query) > cross_layer_threshold_t
        recovery_error_values = np.linalg.norm(estimated_residual, axis=1)
        tangent_offset_values = np.linalg.norm(estimated_tangent, axis=1)
        affected_indices = np.flatnonzero(affected)
        examples: list[dict[str, Any]] = []
        for query_index in affected_indices[:5].tolist():
            nearest_index = int(neighborhoods.indices[query_index, 0])
            examples.append(
                {
                    "query_index": int(query_index),
                    "query_sample_id": int(query_ids[query_index]),
                    "t_query": float(t_query[query_index]),
                    "nearest_neighbor_index": nearest_index,
                    "nearest_neighbor_sample_id": int(library_ids[nearest_index]),
                    "t_nearest": float(t_neighbors[query_index, 0]),
                    "nearest_distance": float(neighborhoods.distances[query_index, 0]),
                    "cross_layer_neighbor_count": int(np.sum(mask[query_index])),
                    "normal_angle_degrees": float(normal_angles[query_index]),
                    "recovery_error": float(recovery_error_values[query_index]),
                    "tangent_offset": float(tangent_offset_values[query_index]),
                    "projected_t": float(projected_t[query_index]),
                    "projected_cross_layer": bool(projected_cross[query_index]),
                }
            )
        estimated_stats["cross_layer"] = {
            "threshold_t": float(cross_layer_threshold_t),
            "query_count": int(query_count),
            "affected_query_count": int(np.sum(affected)),
            "affected_query_fraction": float(np.mean(affected)),
            "nearest_cross_layer_count": int(np.sum(nearest_cross)),
            "neighbor_cross_layer_fraction": float(np.mean(mask)),
            "projected_cross_layer_count": int(np.sum(projected_cross)),
            "recovery_error_affected": _stats(recovery_error_values[affected]),
            "recovery_error_unaffected": _stats(recovery_error_values[~affected]),
            "tangent_offset_affected": _stats(tangent_offset_values[affected]),
            "tangent_offset_unaffected": _stats(tangent_offset_values[~affected]),
            "examples": examples,
        }

    return {
        "noise_mode": noise_mode,
        "sigma2_dir": float(sigma2_dir),
        "noisy": noisy_stats,
        "methods": {
            "analytic": analytic_stats,
            "estimated_pca": estimated_stats,
        },
    }


def run_manifold_diagnostics(
    config: dict[str, Any] | None = None,
    *,
    manifold: str | Sphere | SwissRoll = "sphere",
    device: Any = None,
) -> dict[str, Any]:
    """Run the analytic manifold diagnostics for Sphere or Swiss Roll."""
    if isinstance(manifold, str):
        if manifold == "sphere":
            manifold_obj: Sphere | SwissRoll = Sphere()
        elif manifold == "swiss_roll":
            manifold_obj = SwissRoll()
        else:
            raise ValueError(f"unknown manifold: {manifold!r}")
    elif isinstance(manifold, (Sphere, SwissRoll)):
        manifold_obj = manifold
    else:
        raise TypeError("manifold must be 'sphere', 'swiss_roll', Sphere or SwissRoll")
    merged = dict(DEFAULT_MANIFOLD_CONFIG)
    if config:
        merged.update(config)
    if device is not None:
        merged["device"] = device
    name = manifold_obj.name
    merged["manifold"] = name
    dim = int(manifold_obj.ambient_dim)
    intrinsic = int(manifold_obj.intrinsic_dim)
    normal_dim = dim - intrinsic

    seed = int(merged["seed"])
    library_samples = positive_int(
        merged["library_samples"], "library_samples", require_int_type=True
    )
    query_samples = positive_int(
        merged["query_samples"], "query_samples", require_int_type=True
    )
    if query_samples > library_samples:
        raise ValueError(
            f"query_samples={query_samples} exceeds library_samples={library_samples}"
        )
    raw_k = list(merged["k_values"])
    if not raw_k:
        raise ValueError("k_values must contain at least one neighborhood size")
    parsed_k: list[int] = []
    for value in raw_k:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"k_values entries must be integers, got {value!r}")
        parsed_k.append(int(value))
    if any(value < 1 for value in parsed_k):
        raise ValueError("k_values entries must be positive")
    if len(set(parsed_k)) != len(parsed_k):
        raise ValueError("k_values must not contain duplicates")
    sorted_k = tuple(sorted(parsed_k))
    if max(sorted_k) > library_samples - 1:
        raise ValueError(
            f"largest k={max(sorted_k)} requires library_samples >= "
            f"{max(sorted_k) + 1} when excluding self"
        )
    recovery_raw = merged.get("recovery_k")
    if recovery_raw is None:
        recovery_k = sorted_k[len(sorted_k) // 2]
    else:
        recovery_k = positive_int(recovery_raw, "recovery_k", require_int_type=True)
        if recovery_k > library_samples - 1:
            raise ValueError(
                f"recovery_k={recovery_k} requires library_samples >= "
                f"{recovery_k + 1} when excluding self"
            )
    merged["k_values"] = list(sorted_k)
    merged["recovery_k"] = int(recovery_k)

    relative_tolerance = _finite_float(
        merged["relative_tolerance"], "relative_tolerance", non_negative=True
    )
    sigma2_iid = _finite_float(merged["sigma2_iid"], "sigma2_iid", non_negative=True)
    energy_samples = positive_int(
        merged["energy_samples"], "energy_samples", require_int_type=True
    )
    if energy_samples < 2:
        raise ValueError("energy_samples must be at least 2")
    energy_tolerance_sigmas = _finite_float(
        merged["energy_tolerance_sigmas"],
        "energy_tolerance_sigmas",
        non_negative=True,
    )
    max_direction_change = _finite_float(
        merged["max_direction_change_degrees"],
        "max_direction_change_degrees",
        non_negative=True,
    )
    distance_factor = _finite_float(
        merged["distance_threshold_factor"], "distance_threshold_factor"
    )
    if distance_factor <= 0.0:
        raise ValueError(
            f"distance_threshold_factor must be positive, got {distance_factor}"
        )
    cross_layer_threshold_t = _finite_float(
        merged["cross_layer_threshold_t"], "cross_layer_threshold_t"
    )
    if cross_layer_threshold_t <= 0.0:
        raise ValueError(
            f"cross_layer_threshold_t must be positive, got {cross_layer_threshold_t}"
        )
    analytic_tolerance = _finite_float(
        merged["analytic_tolerance"], "analytic_tolerance", non_negative=True
    )
    flow_enabled = bool(merged["flow_enabled"])
    if flow_enabled:
        flow_train_samples = positive_int(
            merged["flow_train_samples"],
            "flow_train_samples",
            require_int_type=True,
        )
        flow_steps = positive_int(
            merged["flow_steps"], "flow_steps", require_int_type=True
        )
        flow_layers = positive_int(
            merged["flow_layers"], "flow_layers", require_int_type=True
        )
        flow_hidden_dim = positive_int(
            merged["flow_hidden_dim"], "flow_hidden_dim", require_int_type=True
        )
        flow_learning_rate = _finite_float(
            merged["flow_learning_rate"], "flow_learning_rate"
        )
        if flow_learning_rate <= 0.0:
            raise ValueError("flow_learning_rate must be positive")
        flow_samples = positive_int(
            merged["flow_samples"], "flow_samples", require_int_type=True
        )
        flow_scale_limit = _finite_float(merged["flow_scale_limit"], "flow_scale_limit")
        if flow_scale_limit <= 0.0:
            raise ValueError("flow_scale_limit must be positive")
        if merged.get("flow_grad_clip") is not None:
            _finite_float(merged["flow_grad_clip"], "flow_grad_clip", non_negative=True)
        if str(merged["flow_activation"]) not in ("silu", "gelu"):
            raise ValueError(f"unknown flow_activation: {merged['flow_activation']!r}")
        batch_size = merged.get("flow_batch_size")
        if batch_size is not None:
            positive_int(batch_size, "flow_batch_size", require_int_type=True)
    resolved_dtype = _resolve_manifold_dtype(merged.get("dtype", "float64"))
    resolved_device = _resolve_manifold_device(merged.get("device", "cpu"))
    merged["dtype"] = str(resolved_dtype).replace("torch.", "")
    merged["device"] = str(resolved_device)

    seeds = {
        "library": seed_value(seed, 0),
        "noisy_iid": seed_value(seed, 100),
        "noisy_nid_same_variance": seed_value(seed, 200),
        "noisy_nid_same_energy": seed_value(seed, 300),
        "inflation": seed_value(seed, 400),
        "flow_data": seed_value(seed, 500),
        "flow_model": seed_value(seed, 501),
        "flow_base": seed_value(seed, 502),
    }

    library_data = manifold_obj.sample(library_samples, seed=seeds["library"])
    library_points = library_data.points
    library_ids = np.arange(library_samples, dtype=np.int64)
    query_indices = np.arange(query_samples, dtype=np.int64)
    query_ids = query_indices.copy()
    clean_queries = library_points[query_indices]
    clean_tangent = library_data.tangent_basis[query_indices]
    clean_normals = library_data.normals[query_indices]

    analytic_geometry = verify_manifold_geometry(
        manifold_obj, tolerance=analytic_tolerance
    )
    if isinstance(manifold_obj, SwissRoll):
        legacy_audit: dict[str, Any] = audit_legacy_swiss_roll()
    else:
        legacy_audit = audit_legacy_sphere(seed=seed)

    epsilon_iid = np.random.default_rng(seeds["noisy_iid"]).normal(
        size=(query_samples, dim)
    )
    noisy_iid = np.asarray(
        isotropic_inflation(clean_queries, epsilon_iid, sigma2_iid),
        dtype=np.float64,
    )

    multiscale_conditions: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    thresholds: dict[int, float] = {}
    for condition, query_points in (
        ("clean", clean_queries),
        ("noisy", noisy_iid),
    ):
        multi = geometry.estimate_multiscale_geometry(
            library_points,
            query_points,
            sorted_k,
            tangent_dim=intrinsic,
            library_ids=library_ids,
            query_ids=query_ids,
            exclude_self=True,
            relative_tolerance=relative_tolerance,
            true_normals=clean_normals,
        )
        if condition == "clean":
            for scale in multi.scales:
                median_distance = float(np.median(scale.kth_distance))
                thresholds[scale.k] = distance_factor * median_distance
        tangent_change = multi.tangent_max_change_degrees()
        normal_change = multi.normal_max_change_degrees()
        by_scale: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        for scale_index, scale in enumerate(multi.scales):
            threshold = float(thresholds[scale.k])
            direction_change = tangent_change[:, scale_index]
            report = geometry.assess_reliability(
                scale.numerical_rank,
                scale.kth_distance,
                ambient_dim=dim,
                tangent_dim=intrinsic,
                direction_change_degrees=direction_change,
                rank_required=intrinsic,
                max_kth_distance=threshold,
                max_direction_change_degrees=max_direction_change,
            )
            if scale.normal_angle_degrees is None:
                raise ValueError("normal angles unavailable for manifold diagnostics")
            for query_index in range(query_samples):
                reason = str(report.reason[query_index]) or "ok"
                row = {
                    "condition": condition,
                    "query_index": int(query_index),
                    "query_sample_id": int(query_ids[query_index]),
                    "k": int(scale.k),
                    "kth_distance": float(scale.kth_distance[query_index]),
                    "kth_distance_threshold": threshold,
                    "numerical_rank": int(scale.numerical_rank[query_index]),
                    "rank_deficient": bool(scale.rank_deficient[query_index]),
                    "normal_angle_degrees": float(
                        scale.normal_angle_degrees[query_index]
                    ),
                    "tangent_cross_scale_max_degrees": float(
                        tangent_change[query_index, scale_index]
                    ),
                    "normal_cross_scale_max_degrees": float(
                        normal_change[query_index, scale_index]
                    ),
                    "reliable": bool(report.reliable[query_index]),
                    "reason": reason,
                }
                rows.append(row)
                all_rows.append(row)
            by_scale.append(
                {
                    "k": int(scale.k),
                    "kth_distance_threshold": threshold,
                    "normal_angle_degrees": _stats(scale.normal_angle_degrees),
                    "kth_distance": _stats(scale.kth_distance),
                    "numerical_rank": _rank_summary(scale.numerical_rank),
                    "rank_deficient_fraction": float(np.mean(scale.rank_deficient)),
                    "tangent_cross_scale_max_degrees": _stats(
                        tangent_change[:, scale_index]
                    ),
                    "normal_cross_scale_max_degrees": _stats(
                        normal_change[:, scale_index]
                    ),
                    "reliability": {
                        "reliable_count": int(np.sum(report.reliable)),
                        "reliable_fraction": float(np.mean(report.reliable)),
                        "reason_counts": dict(report.counts),
                    },
                }
            )
            if not np.all(np.isfinite(scale.normal_angle_degrees)):
                raise FloatingPointError(
                    f"non-finite normal angle for {name} {condition} k={scale.k}"
                )
        multiscale_conditions[condition] = {
            "by_scale": by_scale,
            "rows": rows,
            "tangent_cross_scale_degrees": multi.tangent_cross_scale_degrees.tolist(),
            "normal_cross_scale_degrees": multi.normal_cross_scale_degrees.tolist(),
        }
    multiscale_summary = {
        "ambient_dim": dim,
        "tangent_dim": intrinsic,
        "normal_dim": normal_dim,
        "k_values": list(sorted_k),
        "relative_tolerance": relative_tolerance,
        "criteria": {
            "max_direction_change_degrees": max_direction_change,
            "distance_threshold_factor": distance_factor,
            "rank_required": intrinsic,
            "distance_thresholds": {
                str(k): float(value) for k, value in thresholds.items()
            },
        },
        "clean": multiscale_conditions["clean"],
        "noisy": multiscale_conditions["noisy"],
        "rows": all_rows,
    }

    inflation_data = manifold_obj.sample(energy_samples, seed=seeds["inflation"])
    inflation = compare_inflation_modes(
        manifold_obj,
        inflation_data,
        sigma2_iid=sigma2_iid,
        seed=seed,
        tolerance_sigmas=energy_tolerance_sigmas,
    )

    sigma2_nid_matched = matched_energy_variance(sigma2_iid, dim, intrinsic)
    epsilon_nid_variance = np.random.default_rng(
        seeds["noisy_nid_same_variance"]
    ).normal(size=(query_samples, dim))
    noisy_nid_same_variance = np.asarray(
        normal_inflation(
            clean_queries, epsilon_nid_variance, clean_tangent, sigma2_iid
        ),
        dtype=np.float64,
    )
    epsilon_nid_energy = np.random.default_rng(seeds["noisy_nid_same_energy"]).normal(
        size=(query_samples, dim)
    )
    noisy_nid_same_energy = np.asarray(
        normal_inflation(
            clean_queries,
            epsilon_nid_energy,
            clean_tangent,
            sigma2_nid_matched,
        ),
        dtype=np.float64,
    )
    noise_specs = (
        ("iid", "iid", sigma2_iid, noisy_iid),
        ("nid_same_variance", "nid", sigma2_iid, noisy_nid_same_variance),
        (
            "nid_same_energy",
            "nid",
            sigma2_nid_matched,
            noisy_nid_same_energy,
        ),
    )
    paired_settings: dict[str, Any] = {}
    for setting_name, noise_mode, sigma2_dir, noisy in noise_specs:
        paired_settings[setting_name] = _paired_recovery_setting(
            manifold_obj,
            clean_points=clean_queries,
            clean_tangent_basis=clean_tangent,
            clean_normals=clean_normals,
            library_points=library_points,
            library_ids=library_ids,
            query_ids=query_ids,
            noisy=noisy,
            recovery_k=recovery_k,
            relative_tolerance=relative_tolerance,
            distance_factor=distance_factor,
            thresholds=thresholds,
            cross_layer_threshold_t=cross_layer_threshold_t,
            noise_mode=noise_mode,
            sigma2_dir=sigma2_dir,
        )
    paired_summary: dict[str, Any] = {
        "recovery_k": int(recovery_k),
        "relative_tolerance": relative_tolerance,
        "noise_settings": paired_settings,
        "noise_setting_order": [spec[0] for spec in noise_specs],
        "matched_energy_sigma2_nid": float(sigma2_nid_matched),
    }
    if isinstance(manifold_obj, SwissRoll):
        paired_summary["swiss_roll_cross_layer"] = {
            setting_name: {
                "threshold_t": setting["methods"]["estimated_pca"]["cross_layer"][
                    "threshold_t"
                ],
                "affected_query_count": setting["methods"]["estimated_pca"][
                    "cross_layer"
                ]["affected_query_count"],
                "neighbor_cross_layer_fraction": setting["methods"]["estimated_pca"][
                    "cross_layer"
                ]["neighbor_cross_layer_fraction"],
                "projected_cross_layer_count": setting["methods"]["estimated_pca"][
                    "cross_layer"
                ]["projected_cross_layer_count"],
                "example_count": len(
                    setting["methods"]["estimated_pca"]["cross_layer"]["examples"]
                ),
            }
            for setting_name, setting in paired_settings.items()
        }

    if flow_enabled:
        import torch

        flow_data = manifold_obj.sample(
            flow_train_samples, seed=seeds["flow_data"]
        ).points
        model, history = train_manifold_flow(
            flow_data,
            seed=seeds["flow_model"],
            n_layers=flow_layers,
            hidden_dim=flow_hidden_dim,
            max_steps=flow_steps,
            learning_rate=flow_learning_rate,
            batch_size=merged.get("flow_batch_size"),
            activation=str(merged["flow_activation"]),
            scale_limit=flow_scale_limit,
            grad_clip=merged.get("flow_grad_clip"),
            device=resolved_device,
            dtype=resolved_dtype,
        )
        generated_tensor = model.sample(flow_samples, seed=seeds["flow_base"])
        generated = (
            generated_tensor.detach()
            .cpu()
            .to(torch.float64)
            .numpy()
            .astype(np.float64, copy=False)
        )
        free_finite = bool(np.all(np.isfinite(generated)))
        if isinstance(manifold_obj, Sphere):
            signed_radial = np.linalg.norm(generated, axis=1) - 1.0
            geometry_bias = {
                "distance_to_manifold": _stats(np.abs(signed_radial)),
                "signed_radial_error": _stats(signed_radial),
            }
            distribution_bias = sphere_distribution_bias(generated)
        else:
            geometry_bias = {
                "distance_to_manifold": _stats(
                    manifold_obj.distance_to_manifold(generated)
                )
            }
            distribution_bias = swiss_roll_distribution_bias(generated)
        free_generation: dict[str, Any] = {
            "enabled": True,
            "n_samples": int(generated.shape[0]),
            "training_seed": int(seeds["flow_data"]),
            "model_seed": int(seeds["flow_model"]),
            "sampling_seed": int(seeds["flow_base"]),
            "flow_config": dict(model.config),
            "flow_training": _finite_or_none(history),
            "geometry_bias": _finite_or_none(geometry_bias),
            "distribution_bias": _finite_or_none(distribution_bias),
            "all_finite": free_finite,
        }
    else:
        free_finite = True
        free_generation = {"enabled": False}

    failures: list[str] = []
    if not analytic_geometry["ok"]:
        failures.append("analytic_geometry_check_failed")
    if not inflation["same_energy"]["within_expected_tolerance"]:
        failures.append("matched_energy_outside_tolerance")
    if not inflation["same_variance"]["within_expected_tolerance"]:
        failures.append("matched_variance_outside_tolerance")
    if not free_finite:
        failures.append("flow_samples_non_finite")

    return _finite_or_none(
        {
            "suite": name,
            "manifold": name,
            "ok": not failures,
            "failures": failures,
            "seed": seed,
            "config": merged,
            "derived_seeds": seeds,
            "analytic_geometry": analytic_geometry,
            "legacy_simulator_audit": legacy_audit,
            "multiscale_normals": multiscale_summary,
            "inflation_comparison": inflation,
            "paired_recovery": paired_summary,
            "free_generation": free_generation,
        }
    )


__all__ = [
    "DEFAULT_MANIFOLD_CONFIG",
    "ManifoldSamples",
    "Sphere",
    "SwissRoll",
    "audit_legacy_sphere",
    "audit_legacy_swiss_roll",
    "compare_inflation_modes",
    "cross_layer_mask",
    "run_manifold_diagnostics",
    "sphere_distribution_bias",
    "swiss_roll_distribution_bias",
    "swiss_roll_t_from_points",
    "train_manifold_flow",
    "verify_manifold_geometry",
]
