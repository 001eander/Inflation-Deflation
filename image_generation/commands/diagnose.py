"""Unified numerical diagnostics for the RealNVP flow and affine plane.

Usage::

    python -m image_generation diagnose \
        --suite realnvp|plane|sphere|swiss_roll|manifolds|all \
        --output-root ... --logs-root ... --job-tag ... --seed 0 --force \
        --device auto

Each suite runs in its own ``Layout.diagnostics_dir(suite, run_id)`` directory
through :class:`RunContext`, writing ``config.json``, ``manifest.json``,
``artifacts.json``, ``walltime.txt``, ``diagnostics.json`` and any suite
artifacts (a RealNVP checkpoint, the plane geometry ``.npz``, or manifold
diagnostic CSV/JSON/PNG tables).  A failed numerical check records
``status="failed"`` in the manifest and returns a non-zero exit code.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..artifacts import (
    DEFAULT_LOGS_ROOT,
    DEFAULT_OUTPUT_ROOT,
    STATUS_FAILED,
    STATUS_OK,
    Layout,
    RunContext,
    load_manifest,
    rows_to_csv,
)
from ..common import (
    Timer,
    atomic_save_npz,
    config_hash,
    resolve_device,
)
from ..manifolds import DEFAULT_MANIFOLD_CONFIG, run_manifold_diagnostics
from ..plane import DEFAULT_PLANE_CONFIG, run_plane_diagnostics
from ..realnvp import (
    RealNVP,
    check_roundtrip,
    check_score_directional_derivative,
)

_SEED_MODULUS = 2**32


def _seed_value(seed: int, offset: int = 0) -> int:
    return (int(seed) + int(offset)) % _SEED_MODULUS


def _resolve_tolerance(
    value: float | None,
    dtype_name: str,
    float64_default: float,
    float32_default: float,
) -> float:
    if value is not None:
        return float(value)
    return float(float64_default if dtype_name == "float64" else float32_default)


def _torch_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "float64":
        return torch.float64
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"unsupported dtype: {dtype_name!r}")


def _max_abs_diff(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.numel() == 0:
        return 0.0
    return float((left - right).detach().abs().max().item())


def _build_realnvp_config(
    args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    return {
        "dim": int(args.realnvp_dim),
        "n_layers": int(args.realnvp_layers),
        "hidden_dim": int(args.realnvp_hidden_dim),
        "activation": str(args.realnvp_activation),
        "scale_limit": float(args.realnvp_scale_limit),
        "n_samples": int(args.realnvp_samples),
        "sample_count": int(args.realnvp_sample_count),
        "fd_step": float(args.fd_step),
        "fd_tolerance": _resolve_tolerance(args.fd_tolerance, args.dtype, 1e-5, 1e-2),
        "roundtrip_tolerance": _resolve_tolerance(
            args.roundtrip_tolerance, args.dtype, 1e-8, 1e-4
        ),
        "dtype": str(args.dtype),
        "seed": int(args.seed),
        "device": str(device),
    }


def _build_plane_config(
    args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    return {
        "dim": int(args.plane_dim),
        "intrinsic_dim": int(args.plane_intrinsic_dim),
        "seed": int(args.seed),
        "tangent_std": float(args.plane_tangent_std),
        "sigma2_iid": float(args.plane_sigma2_iid),
        "energy_samples": int(args.plane_energy_samples),
        "energy_tolerance_sigmas": float(args.plane_energy_tolerance_sigmas),
        "train_samples": int(args.plane_train_samples),
        "test_samples": int(args.plane_test_samples),
        "flow_steps": int(args.plane_flow_steps),
        "flow_layers": int(args.plane_flow_layers),
        "flow_hidden_dim": int(args.plane_flow_hidden_dim),
        "flow_learning_rate": float(args.plane_flow_learning_rate),
        "flow_batch_size": args.plane_flow_batch_size,
        "flow_activation": str(args.plane_flow_activation),
        "flow_scale_limit": float(args.plane_flow_scale_limit),
        "flow_grad_clip": float(args.plane_flow_grad_clip),
        "base_samples": int(args.plane_base_samples),
        "dtype": str(args.dtype),
        "device": str(device),
        "fd_step": float(args.fd_step),
        "fd_tolerance": _resolve_tolerance(args.fd_tolerance, args.dtype, 1e-5, 1e-2),
        "analytic_tolerance": _resolve_tolerance(
            args.plane_analytic_tolerance, args.dtype, 1e-8, 1e-4
        ),
        "roundtrip_tolerance": _resolve_tolerance(
            args.roundtrip_tolerance, args.dtype, 1e-8, 1e-4
        ),
    }


def _run_realnvp_suite(
    config: dict[str, Any],
    run_dir: Path,
    device: torch.device,
    ctx: RunContext,
) -> dict[str, Any]:
    seed = int(config["seed"])
    derived_seeds = {
        "model": _seed_value(seed, 0),
        "input": _seed_value(seed, 1),
        "finite_difference": _seed_value(seed, 2),
        "sample": _seed_value(seed, 3),
    }
    dtype = _torch_dtype(str(config["dtype"]))
    n_samples = int(config["n_samples"])
    sample_count = int(config["sample_count"])
    if n_samples < 1:
        raise ValueError("--realnvp-samples must be positive")
    if sample_count < 1:
        raise ValueError("--realnvp-sample-count must be positive")

    model = RealNVP(
        dim=int(config["dim"]),
        n_layers=int(config["n_layers"]),
        hidden_dim=int(config["hidden_dim"]),
        activation=str(config["activation"]),
        scale_limit=float(config["scale_limit"]),
        seed=derived_seeds["model"],
        dtype=dtype,
        device=device,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(derived_seeds["input"])
    inputs = torch.randn(
        (n_samples, int(config["dim"])), generator=generator, dtype=dtype
    ).to(device)

    roundtrip = check_roundtrip(
        model,
        inputs,
        tolerance=float(config["roundtrip_tolerance"]),
    )
    finite_difference = check_score_directional_derivative(
        model,
        inputs,
        step=float(config["fd_step"]),
        tolerance=float(config["fd_tolerance"]),
        seed=derived_seeds["finite_difference"],
    )

    checkpoint_path = run_dir / "realnvp_checkpoint.pt"
    model.save(checkpoint_path)
    ctx.record("realnvp_checkpoint", checkpoint_path)
    loaded = RealNVP.load(checkpoint_path).to(device=device, dtype=dtype)

    with torch.no_grad():
        z_model, logdet_model = model.forward(inputs)
        z_loaded, logdet_loaded = loaded.forward(inputs)
        log_prob_model = model.log_prob(inputs)
        log_prob_loaded = loaded.log_prob(inputs)
    score_model = model.score(inputs)
    score_loaded = loaded.score(inputs)
    sample_model = model.sample(sample_count, seed=derived_seeds["sample"])
    sample_loaded = loaded.sample(sample_count, seed=derived_seeds["sample"])
    checked = [
        z_model,
        z_loaded,
        logdet_model,
        logdet_loaded,
        log_prob_model,
        log_prob_loaded,
        score_model,
        score_loaded,
        sample_model,
        sample_loaded,
    ]
    all_finite = all(bool(torch.isfinite(t).all().item()) for t in checked)
    sample_finite = bool(
        torch.isfinite(sample_model).all().item()
        and torch.isfinite(sample_loaded).all().item()
    )
    diff_keys = (
        "forward_max_abs_diff",
        "logdet_max_abs_diff",
        "log_prob_max_abs_diff",
        "score_max_abs_diff",
        "sample_max_abs_diff",
    )
    if all_finite:
        diffs = {
            "forward_max_abs_diff": _max_abs_diff(z_model, z_loaded),
            "logdet_max_abs_diff": _max_abs_diff(logdet_model, logdet_loaded),
            "log_prob_max_abs_diff": _max_abs_diff(log_prob_model, log_prob_loaded),
            "score_max_abs_diff": _max_abs_diff(score_model, score_loaded),
            "sample_max_abs_diff": _max_abs_diff(sample_model, sample_loaded),
        }
        max_abs_diff = max(diffs.values())
    else:
        diffs = {key: None for key in diff_keys}
        max_abs_diff = None

    config_matches = loaded.config == model.config
    reload_tolerance = float(config["roundtrip_tolerance"])
    if not all_finite:
        reload_reason = "non_finite"
    elif not config_matches:
        reload_reason = "config_mismatch"
    elif max_abs_diff > reload_tolerance:
        reload_reason = "tolerance_exceeded"
    else:
        reload_reason = ""
    reload_summary = {
        "checkpoint": checkpoint_path.name,
        "sample_seed": derived_seeds["sample"],
        "sample_count": sample_count,
        "sample_shape": list(sample_model.shape),
        "sample_finite": sample_finite,
        "loaded_config_matches": bool(config_matches),
        "diffs": diffs,
        "max_abs_diff": max_abs_diff,
        "all_finite": all_finite,
        "tolerance": reload_tolerance,
        "ok": reload_reason == "",
        "reason": reload_reason,
    }

    failures: list[str] = []
    if not roundtrip["ok"]:
        failures.append("roundtrip_" + (roundtrip["reason"] or "failed"))
    if not finite_difference["ok"]:
        failures.append(
            "finite_difference_" + (finite_difference["reason"] or "failed")
        )
    if not reload_summary["ok"]:
        failures.append("checkpoint_reload_" + (reload_summary["reason"] or "failed"))
    return {
        "suite": "realnvp",
        "ok": not failures,
        "failures": failures,
        "seed": seed,
        "config": config,
        "derived_seeds": derived_seeds,
        "model_config": model.config,
        "roundtrip": roundtrip,
        "finite_difference": finite_difference,
        "checkpoint_reload": reload_summary,
    }


def _run_plane_suite(
    config: dict[str, Any],
    run_dir: Path,
    device: torch.device,
    ctx: RunContext,
) -> dict[str, Any]:
    summary = run_plane_diagnostics(config, device=device)
    geometry = summary["geometry"]
    geometry_path = run_dir / "plane_geometry.npz"
    atomic_save_npz(
        geometry_path,
        mean=np.asarray(geometry["mean"], dtype=np.float64),
        tangent_basis=np.asarray(geometry["tangent_basis"], dtype=np.float64),
    )
    ctx.record("plane_geometry", geometry_path)
    return summary


def _build_manifold_config(
    args: argparse.Namespace, device: torch.device, manifold: str
) -> dict[str, Any]:
    raw_k = [int(value) for value in args.manifold_k]
    k_values = sorted(raw_k)
    recovery_k = args.manifold_recovery_k
    if recovery_k is None and k_values:
        recovery_k = k_values[len(k_values) // 2]
    return {
        "manifold": str(manifold),
        "seed": int(args.seed),
        "library_samples": int(args.manifold_library_samples),
        "query_samples": int(args.manifold_query_samples),
        "k_values": k_values,
        "recovery_k": None if recovery_k is None else int(recovery_k),
        "relative_tolerance": float(args.manifold_relative_tolerance),
        "sigma2_iid": float(args.manifold_sigma2_iid),
        "energy_samples": int(args.manifold_energy_samples),
        "energy_tolerance_sigmas": float(args.manifold_energy_tolerance_sigmas),
        "max_direction_change_degrees": float(
            args.manifold_max_direction_change_degrees
        ),
        "distance_threshold_factor": float(args.manifold_distance_threshold_factor),
        "cross_layer_threshold_t": float(args.manifold_cross_layer_threshold_t),
        "flow_enabled": not bool(args.manifold_no_flow),
        "flow_train_samples": int(args.manifold_flow_train_samples),
        "flow_steps": int(args.manifold_flow_steps),
        "flow_layers": int(args.manifold_flow_layers),
        "flow_hidden_dim": int(args.manifold_flow_hidden_dim),
        "flow_learning_rate": float(args.manifold_flow_learning_rate),
        "flow_batch_size": (
            None
            if args.manifold_flow_batch_size is None
            else int(args.manifold_flow_batch_size)
        ),
        "flow_activation": str(args.manifold_flow_activation),
        "flow_scale_limit": float(args.manifold_flow_scale_limit),
        "flow_grad_clip": float(args.manifold_flow_grad_clip),
        "flow_samples": int(args.manifold_flow_samples),
        "dtype": str(args.dtype),
        "device": str(device),
        "analytic_tolerance": _resolve_tolerance(
            args.manifold_analytic_tolerance, args.dtype, 1e-8, 1e-4
        ),
    }


_MULTISCALE_COLUMNS = [
    "condition",
    "query_index",
    "query_sample_id",
    "k",
    "kth_distance",
    "kth_distance_threshold",
    "numerical_rank",
    "rank_deficient",
    "normal_angle_degrees",
    "tangent_cross_scale_max_degrees",
    "normal_cross_scale_max_degrees",
    "reliable",
    "reason",
]

_INFLATION_COLUMNS = [
    "comparison",
    "mode",
    "sigma2_iid",
    "sigma2_nid",
    "expected_energy_iid",
    "expected_energy_nid",
    "empirical_energy_iid",
    "empirical_energy_nid",
    "empirical_tangent_energy_iid",
    "empirical_tangent_energy_nid",
    "empirical_normal_energy_iid",
    "empirical_normal_energy_nid",
    "empirical_tangent_fraction_iid",
    "empirical_tangent_fraction_nid",
    "iid_tangent_expected_variance",
    "iid_normal_expected_variance",
    "nid_tangent_expected_variance",
    "nid_normal_expected_variance",
    "iid_tangent_empirical_variance",
    "iid_normal_empirical_variance",
    "nid_tangent_empirical_variance",
    "nid_normal_empirical_variance",
    "expected_energy_difference",
    "empirical_energy_difference",
    "sampling_se_combined",
    "tolerance",
    "within_expected_tolerance",
]

_PAIRED_COLUMNS = [
    "noise_setting",
    "noise_mode",
    "sigma2_dir",
    "method",
    "recovery_error_mean",
    "recovery_error_median",
    "recovery_error_p90",
    "recovery_error_max",
    "tangent_offset_mean",
    "tangent_offset_median",
    "tangent_offset_p90",
    "tangent_offset_max",
    "normal_residual_abs_mean",
    "normal_angle_degrees_mean",
    "normal_angle_degrees_median",
    "normal_angle_degrees_p90",
    "radial_error_signed_mean",
    "radial_error_abs_mean",
    "kth_distance_mean",
    "reliable_fraction",
    "kth_distance_threshold",
    "cross_layer_affected_query_count",
    "cross_layer_projected_count",
    "cross_layer_affected_recovery_error_mean",
]

_CROSS_LAYER_COLUMNS = [
    "noise_setting",
    "sigma2_dir",
    "query_index",
    "query_sample_id",
    "t_query",
    "nearest_neighbor_index",
    "nearest_neighbor_sample_id",
    "t_nearest",
    "nearest_distance",
    "cross_layer_neighbor_count",
    "normal_angle_degrees",
    "recovery_error",
    "tangent_offset",
    "projected_t",
    "projected_cross_layer",
]

_FREE_GENERATION_COLUMNS = [
    "enabled",
    "n_samples",
    "distance_mean",
    "distance_median",
    "distance_p90",
    "distance_max",
    "signed_radial_mean",
    "grid_total_variation",
    "out_of_bounds_fraction",
    "all_finite",
]


def _inflation_rows(inflation: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comparison in ("same_energy", "same_variance"):
        block = inflation[comparison]
        directional = block["directional_variance"]
        rows.append(
            {
                "comparison": comparison,
                "mode": block["mode"],
                "sigma2_iid": block["sigma2_iid"],
                "sigma2_nid": block["sigma2_nid"],
                "expected_energy_iid": block["expected_energy"]["iid"],
                "expected_energy_nid": block["expected_energy"]["nid"],
                "empirical_energy_iid": block["empirical_energy"]["iid"],
                "empirical_energy_nid": block["empirical_energy"]["nid"],
                "empirical_tangent_energy_iid": block["empirical_tangent_energy"][
                    "iid"
                ],
                "empirical_tangent_energy_nid": block["empirical_tangent_energy"][
                    "nid"
                ],
                "empirical_normal_energy_iid": block["empirical_normal_energy"]["iid"],
                "empirical_normal_energy_nid": block["empirical_normal_energy"]["nid"],
                "empirical_tangent_fraction_iid": block["empirical_tangent_fraction"][
                    "iid"
                ],
                "empirical_tangent_fraction_nid": block["empirical_tangent_fraction"][
                    "nid"
                ],
                "iid_tangent_expected_variance": directional["iid_tangent_expected"],
                "iid_normal_expected_variance": directional["iid_normal_expected"],
                "nid_tangent_expected_variance": directional["nid_tangent_expected"],
                "nid_normal_expected_variance": directional["nid_normal_expected"],
                "iid_tangent_empirical_variance": directional["iid_tangent_empirical"],
                "iid_normal_empirical_variance": directional["iid_normal_empirical"],
                "nid_tangent_empirical_variance": directional["nid_tangent_empirical"],
                "nid_normal_empirical_variance": directional["nid_normal_empirical"],
                "expected_energy_difference": block["expected_energy_difference"],
                "empirical_energy_difference": block["empirical_energy_difference"],
                "sampling_se_combined": block["sampling_se"]["combined"],
                "tolerance": block["tolerance"],
                "within_expected_tolerance": block["within_expected_tolerance"],
            }
        )
    return rows


def _paired_recovery_rows(
    paired: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    cross_layer_rows: list[dict[str, Any]] = []
    for setting_name in paired["noise_setting_order"]:
        setting = paired["noise_settings"][setting_name]
        for method_name in ("noisy", "analytic", "estimated_pca"):
            stats_source = (
                setting["noisy"]
                if method_name == "noisy"
                else setting["methods"][method_name]
            )
            row: dict[str, Any] = {
                "noise_setting": setting_name,
                "noise_mode": setting["noise_mode"],
                "sigma2_dir": setting["sigma2_dir"],
                "method": method_name,
            }
            for field in (
                "recovery_error",
                "tangent_offset",
                "normal_residual_abs",
                "normal_angle_degrees",
                "radial_error_signed",
                "radial_error_abs",
                "kth_distance",
            ):
                stats = stats_source.get(field)
                if isinstance(stats, dict):
                    for suffix in ("mean", "median", "p90", "max"):
                        row[f"{field}_{suffix}"] = stats.get(suffix)
            reliability = stats_source.get("reliability")
            if isinstance(reliability, dict):
                row["reliable_fraction"] = reliability.get("reliable_fraction")
                row["kth_distance_threshold"] = reliability.get(
                    "kth_distance_threshold"
                )
            cross_layer = stats_source.get("cross_layer")
            if isinstance(cross_layer, dict):
                row["cross_layer_affected_query_count"] = cross_layer[
                    "affected_query_count"
                ]
                row["cross_layer_projected_count"] = cross_layer[
                    "projected_cross_layer_count"
                ]
                row["cross_layer_affected_recovery_error_mean"] = cross_layer[
                    "recovery_error_affected"
                ]["mean"]
                for example in cross_layer["examples"]:
                    cross_layer_rows.append(
                        {
                            "noise_setting": setting_name,
                            "sigma2_dir": setting["sigma2_dir"],
                            **example,
                        }
                    )
            rows.append(row)
    return rows, cross_layer_rows


def _pyplot():
    import os
    import tempfile

    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "image_generation_mplconfig"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _write_manifold_plots(
    summary: dict[str, Any], run_dir: Path, ctx: RunContext
) -> None:
    plt = _pyplot()
    manifold = summary["manifold"]

    def save(fig, filename: str, role: str) -> None:
        path = run_dir / filename
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        ctx.record(role, path)

    # 1. Normal angle vs neighborhood size for clean/noisy queries.
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for condition, marker in (("clean", "o"), ("noisy", "s")):
        entries = summary["multiscale_normals"][condition]["by_scale"]
        ks = [entry["k"] for entry in entries]
        medians = [entry["normal_angle_degrees"]["median"] for entry in entries]
        p90s = [entry["normal_angle_degrees"]["p90"] for entry in entries]
        ax.plot(ks, medians, marker=marker, label=f"{condition} median")
        ax.plot(
            ks,
            p90s,
            marker=marker,
            linestyle="--",
            label=f"{condition} p90",
        )
    ax.set_xlabel("neighborhood size k")
    ax.set_ylabel("normal angle error (degrees)")
    ax.set_title(f"{manifold}: local PCA normal accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, "normal_angle_vs_k.png", "normal_angle_plot")

    # 2. Empirical inflation energy and tangent/normal components.
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), sharey=True)
    positions = np.arange(2)
    bar_width = 0.25
    for axis, comparison, title in zip(
        axes,
        ("same_energy", "same_variance"),
        ("matched energy", "matched variance"),
    ):
        block = summary["inflation_comparison"][comparison]
        total = [
            block["empirical_energy"]["iid"],
            block["empirical_energy"]["nid"],
        ]
        tangent = [
            block["empirical_tangent_energy"]["iid"],
            block["empirical_tangent_energy"]["nid"],
        ]
        normal = [
            block["empirical_normal_energy"]["iid"],
            block["empirical_normal_energy"]["nid"],
        ]
        axis.bar(positions - bar_width, total, bar_width, label="total")
        axis.bar(positions, tangent, bar_width, label="tangent")
        axis.bar(positions + bar_width, normal, bar_width, label="normal")
        axis.set_xticks(positions)
        axis.set_xticklabels(["IID", "NID"])
        axis.set_title(f"{manifold}: {title}")
        axis.grid(True, axis="y", alpha=0.3)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("empirical squared perturbation")
    save(fig, "inflation_energy.png", "inflation_energy_plot")

    # 3. Paired recovery error and tangent offset: analytic vs estimated PCA.
    paired = summary["paired_recovery"]
    setting_names = list(paired["noise_setting_order"])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    positions = np.arange(len(setting_names))
    bar_width = 0.35
    for axis, field, title in (
        (axes[0], "recovery_error", "paired recovery error (mean)"),
        (axes[1], "tangent_offset", "tangential offset (mean)"),
    ):
        analytic = [
            paired["noise_settings"][name]["methods"]["analytic"][field]["mean"] or 0.0
            for name in setting_names
        ]
        estimated = [
            paired["noise_settings"][name]["methods"]["estimated_pca"][field]["mean"]
            or 0.0
            for name in setting_names
        ]
        axis.bar(
            positions - bar_width / 2,
            analytic,
            bar_width,
            label="analytic",
        )
        axis.bar(
            positions + bar_width / 2,
            estimated,
            bar_width,
            label="estimated PCA",
        )
        axis.set_xticks(positions)
        axis.set_xticklabels(setting_names, rotation=15)
        axis.set_title(f"{manifold}: {title}")
        axis.grid(True, axis="y", alpha=0.3)
        axis.legend(fontsize=8)
    save(fig, "paired_recovery.png", "paired_recovery_plot")

    # 4. Free generation geometry/distribution bias (kept separate).
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    free = summary["free_generation"]
    if free.get("enabled"):
        distance = free["geometry_bias"]["distance_to_manifold"]
        labels = ["mean", "median", "p90", "max"]
        axes[0].bar(
            labels,
            [distance[label] or 0.0 for label in labels],
        )
        axes[0].set_title(f"{manifold}: free generation distance to manifold")
        distribution = free["distribution_bias"]
        if "out_of_bounds_fraction" in distribution:
            labels = ["grid TV", "out of bounds"]
            values = [
                distribution["grid_total_variation"],
                distribution["out_of_bounds_fraction"],
            ]
        else:
            labels = ["grid TV"]
            values = [distribution["grid_total_variation"]]
        axes[1].bar(labels, values)
        axes[1].set_title(f"{manifold}: free generation distribution bias")
        axes[1].set_ylim(bottom=0.0)
    else:
        for axis in axes:
            axis.text(0.5, 0.5, "flow disabled", ha="center", va="center")
            axis.set_axis_off()
    save(fig, "free_generation.png", "free_generation_plot")


def _run_manifold_suite(
    config: dict[str, Any],
    run_dir: Path,
    device: torch.device,
    ctx: RunContext,
) -> dict[str, Any]:
    summary = run_manifold_diagnostics(
        config, manifold=str(config["manifold"]), device=device
    )
    multiscale_path = rows_to_csv(
        run_dir / "multiscale_normals.csv",
        summary["multiscale_normals"]["rows"],
        columns=_MULTISCALE_COLUMNS,
    )
    ctx.record("multiscale_normals_csv", multiscale_path)

    inflation_path = rows_to_csv(
        run_dir / "inflation_comparison.csv",
        _inflation_rows(summary["inflation_comparison"]),
        columns=_INFLATION_COLUMNS,
    )
    ctx.record("inflation_comparison_csv", inflation_path)

    paired_rows, cross_layer_rows = _paired_recovery_rows(summary["paired_recovery"])
    paired_path = rows_to_csv(
        run_dir / "paired_recovery.csv",
        paired_rows,
        columns=_PAIRED_COLUMNS,
    )
    ctx.record("paired_recovery_csv", paired_path)

    if summary["manifold"] == "swiss_roll":
        cross_layer_path = rows_to_csv(
            run_dir / "cross_layer_cases.csv",
            cross_layer_rows,
            columns=_CROSS_LAYER_COLUMNS,
        )
        ctx.record("cross_layer_cases_csv", cross_layer_path)

    audit = summary["legacy_simulator_audit"]
    if "v_values" in audit:
        audit_rows = [
            {
                "v": v,
                "abs_dot_tangent": audit["abs_dot_tangent"][index],
                "abs_dot_analytic_normal": audit["abs_dot_analytic_normal"][index],
            }
            for index, v in enumerate(audit["v_values"])
        ]
        audit_columns = ["v", "abs_dot_tangent", "abs_dot_analytic_normal"]
    else:
        audit_rows = [
            {
                key: value
                for key, value in audit.items()
                if isinstance(value, (int, float, str, bool))
            }
        ]
        audit_columns = list(audit_rows[0])
    audit_path = rows_to_csv(
        run_dir / "legacy_audit.csv", audit_rows, columns=audit_columns
    )
    ctx.record("legacy_audit_csv", audit_path)

    free = summary["free_generation"]
    if free.get("enabled"):
        distance = free["geometry_bias"]["distance_to_manifold"]
        distribution = free["distribution_bias"]
        free_rows = [
            {
                "enabled": True,
                "n_samples": free["n_samples"],
                "distance_mean": distance["mean"],
                "distance_median": distance["median"],
                "distance_p90": distance["p90"],
                "distance_max": distance["max"],
                "signed_radial_mean": (
                    free["geometry_bias"].get("signed_radial_error", {}).get("mean")
                ),
                "grid_total_variation": distribution["grid_total_variation"],
                "out_of_bounds_fraction": distribution.get("out_of_bounds_fraction"),
                "all_finite": free["all_finite"],
            }
        ]
    else:
        free_rows = [{"enabled": False}]
    free_path = rows_to_csv(
        run_dir / "free_generation.csv",
        free_rows,
        columns=_FREE_GENERATION_COLUMNS,
    )
    ctx.record("free_generation_csv", free_path)

    _write_manifold_plots(summary, run_dir, ctx)
    return summary


def _run_single_suite(
    suite: str,
    args: argparse.Namespace,
    layout: Layout,
    device: torch.device,
) -> int:
    if suite == "realnvp":
        config = _build_realnvp_config(args, device)
    elif suite == "plane":
        config = _build_plane_config(args, device)
    elif suite in ("sphere", "swiss_roll"):
        config = _build_manifold_config(args, device, suite)
    else:
        raise ValueError(f"unknown diagnose suite: {suite!r}")
    run_id = f"{suite}_seed{int(args.seed)}_{config_hash(config)[:8]}"
    run_dir = layout.diagnostics_dir(suite, run_id)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file() and not args.force:
        try:
            existing = load_manifest(run_dir)
        except Exception:  # noqa: BLE001 - corrupt manifest is overwritten
            existing = {}
        if existing.get("status") == STATUS_OK:
            print(f"[diagnose] skipping completed run: {run_dir}")
            return 0

    with RunContext(
        run_dir,
        stage="diagnose",
        run_id=run_id,
        config=config,
        logs_root=args.logs_root,
        job_tag=args.job_tag,
        device=device,
        force=args.force,
    ) as ctx:
        timer = Timer()
        with timer:
            if suite == "realnvp":
                summary = _run_realnvp_suite(config, run_dir, device, ctx)
            elif suite == "plane":
                summary = _run_plane_suite(config, run_dir, device, ctx)
            else:
                summary = _run_manifold_suite(config, run_dir, device, ctx)
        ctx.add_timing("diagnose_s", timer.seconds or 0.0)
        manifest_dim = 3 if suite in ("sphere", "swiss_roll") else int(config["dim"])
        ctx.update_manifest(dataset="synthetic", D=manifest_dim, seed=int(args.seed))
        ctx.write_json_artifact("diagnostics", "diagnostics.json", summary)
        if not summary["ok"]:
            failures = summary.get("failures", [])
            ctx.set_status(
                STATUS_FAILED,
                reason="diagnostic check failed: " + ", ".join(failures),
                exit_code=1,
            )
            return 1
        ctx.set_status(STATUS_OK, exit_code=0)
    return 0


def run_diagnose(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    layout = Layout(args.output_root)
    if args.suite == "all":
        suites = ["realnvp", "plane", "sphere", "swiss_roll"]
    elif args.suite == "manifolds":
        suites = ["sphere", "swiss_roll"]
    else:
        suites = [args.suite]
    exit_code = 0
    for suite in suites:
        code = _run_single_suite(suite, args, layout, device)
        if code != 0:
            exit_code = 1
    return exit_code


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "diagnose",
        help="Run RealNVP, affine-plane and analytic-manifold diagnostics",
    )
    parser.add_argument(
        "--suite",
        choices=(
            "realnvp",
            "plane",
            "sphere",
            "swiss_roll",
            "manifolds",
            "all",
        ),
        default="all",
        help=(
            "diagnostic suite to run: realnvp, plane, sphere, swiss_roll, "
            "manifolds (= sphere + swiss_roll) or all (default: all)"
        ),
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--logs-root", type=Path, default=DEFAULT_LOGS_ROOT)
    parser.add_argument("--job-tag", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument(
        "--fd-step",
        type=float,
        default=1e-5,
        help="central-difference step for input-gradient checks",
    )
    parser.add_argument(
        "--fd-tolerance",
        type=float,
        default=None,
        help="maximum allowed central-difference error (dtype default if omitted)",
    )
    parser.add_argument(
        "--roundtrip-tolerance",
        type=float,
        default=None,
        help="maximum allowed roundtrip/logdet error (dtype default if omitted)",
    )

    realnvp_defaults = {
        "dim": 4,
        "n_layers": 4,
        "hidden_dim": 32,
        "samples": 64,
        "sample_count": 16,
    }
    parser.add_argument("--realnvp-dim", type=int, default=realnvp_defaults["dim"])
    parser.add_argument(
        "--realnvp-layers", type=int, default=realnvp_defaults["n_layers"]
    )
    parser.add_argument(
        "--realnvp-hidden-dim",
        type=int,
        default=realnvp_defaults["hidden_dim"],
    )
    parser.add_argument(
        "--realnvp-activation", choices=("silu", "gelu"), default="silu"
    )
    parser.add_argument("--realnvp-scale-limit", type=float, default=2.0)
    parser.add_argument(
        "--realnvp-samples",
        type=int,
        default=realnvp_defaults["samples"],
    )
    parser.add_argument(
        "--realnvp-sample-count",
        type=int,
        default=realnvp_defaults["sample_count"],
    )

    parser.add_argument("--plane-dim", type=int, default=DEFAULT_PLANE_CONFIG["dim"])
    parser.add_argument(
        "--plane-intrinsic-dim",
        type=int,
        default=DEFAULT_PLANE_CONFIG["intrinsic_dim"],
    )
    parser.add_argument(
        "--plane-tangent-std",
        type=float,
        default=DEFAULT_PLANE_CONFIG["tangent_std"],
    )
    parser.add_argument(
        "--plane-sigma2-iid",
        type=float,
        default=DEFAULT_PLANE_CONFIG["sigma2_iid"],
    )
    parser.add_argument(
        "--plane-energy-samples",
        type=int,
        default=DEFAULT_PLANE_CONFIG["energy_samples"],
    )
    parser.add_argument(
        "--plane-energy-tolerance-sigmas",
        type=float,
        default=DEFAULT_PLANE_CONFIG["energy_tolerance_sigmas"],
    )
    parser.add_argument(
        "--plane-train-samples",
        type=int,
        default=DEFAULT_PLANE_CONFIG["train_samples"],
    )
    parser.add_argument(
        "--plane-test-samples",
        type=int,
        default=DEFAULT_PLANE_CONFIG["test_samples"],
    )
    parser.add_argument(
        "--plane-flow-steps",
        type=int,
        default=DEFAULT_PLANE_CONFIG["flow_steps"],
    )
    parser.add_argument(
        "--plane-flow-layers",
        type=int,
        default=DEFAULT_PLANE_CONFIG["flow_layers"],
    )
    parser.add_argument(
        "--plane-flow-hidden-dim",
        type=int,
        default=DEFAULT_PLANE_CONFIG["flow_hidden_dim"],
    )
    parser.add_argument(
        "--plane-flow-learning-rate",
        type=float,
        default=DEFAULT_PLANE_CONFIG["flow_learning_rate"],
    )
    parser.add_argument(
        "--plane-flow-batch-size",
        type=int,
        default=DEFAULT_PLANE_CONFIG["flow_batch_size"],
    )
    parser.add_argument(
        "--plane-flow-activation",
        choices=("silu", "gelu"),
        default=DEFAULT_PLANE_CONFIG["flow_activation"],
    )
    parser.add_argument(
        "--plane-flow-scale-limit",
        type=float,
        default=DEFAULT_PLANE_CONFIG["flow_scale_limit"],
    )
    parser.add_argument(
        "--plane-flow-grad-clip",
        type=float,
        default=DEFAULT_PLANE_CONFIG["flow_grad_clip"],
    )
    parser.add_argument(
        "--plane-base-samples",
        type=int,
        default=DEFAULT_PLANE_CONFIG["base_samples"],
    )
    parser.add_argument(
        "--plane-analytic-tolerance",
        type=float,
        default=None,
        help="tolerance for analytic plane checks (dtype default if omitted)",
    )
    parser.add_argument(
        "--manifold-library-samples",
        type=int,
        default=DEFAULT_MANIFOLD_CONFIG["library_samples"],
    )
    parser.add_argument(
        "--manifold-query-samples",
        type=int,
        default=DEFAULT_MANIFOLD_CONFIG["query_samples"],
    )
    parser.add_argument(
        "--manifold-k",
        type=int,
        nargs="+",
        default=list(DEFAULT_MANIFOLD_CONFIG["k_values"]),
        help="neighborhood sizes for multi-scale local PCA",
    )
    parser.add_argument(
        "--manifold-recovery-k",
        type=int,
        default=None,
        help="neighborhood size for paired recovery (default: middle k)",
    )
    parser.add_argument(
        "--manifold-relative-tolerance",
        type=float,
        default=DEFAULT_MANIFOLD_CONFIG["relative_tolerance"],
    )
    parser.add_argument(
        "--manifold-sigma2-iid",
        type=float,
        default=DEFAULT_MANIFOLD_CONFIG["sigma2_iid"],
    )
    parser.add_argument(
        "--manifold-energy-samples",
        type=int,
        default=DEFAULT_MANIFOLD_CONFIG["energy_samples"],
    )
    parser.add_argument(
        "--manifold-energy-tolerance-sigmas",
        type=float,
        default=DEFAULT_MANIFOLD_CONFIG["energy_tolerance_sigmas"],
    )
    parser.add_argument(
        "--manifold-max-direction-change-degrees",
        type=float,
        default=DEFAULT_MANIFOLD_CONFIG["max_direction_change_degrees"],
    )
    parser.add_argument(
        "--manifold-distance-threshold-factor",
        type=float,
        default=DEFAULT_MANIFOLD_CONFIG["distance_threshold_factor"],
    )
    parser.add_argument(
        "--manifold-cross-layer-threshold-t",
        type=float,
        default=DEFAULT_MANIFOLD_CONFIG["cross_layer_threshold_t"],
    )
    parser.add_argument(
        "--manifold-no-flow",
        action="store_true",
        help="skip free-generation RealNVP sampling diagnostics",
    )
    parser.add_argument(
        "--manifold-flow-train-samples",
        type=int,
        default=DEFAULT_MANIFOLD_CONFIG["flow_train_samples"],
    )
    parser.add_argument(
        "--manifold-flow-steps",
        type=int,
        default=DEFAULT_MANIFOLD_CONFIG["flow_steps"],
    )
    parser.add_argument(
        "--manifold-flow-layers",
        type=int,
        default=DEFAULT_MANIFOLD_CONFIG["flow_layers"],
    )
    parser.add_argument(
        "--manifold-flow-hidden-dim",
        type=int,
        default=DEFAULT_MANIFOLD_CONFIG["flow_hidden_dim"],
    )
    parser.add_argument(
        "--manifold-flow-learning-rate",
        type=float,
        default=DEFAULT_MANIFOLD_CONFIG["flow_learning_rate"],
    )
    parser.add_argument(
        "--manifold-flow-batch-size",
        type=int,
        default=DEFAULT_MANIFOLD_CONFIG["flow_batch_size"],
    )
    parser.add_argument(
        "--manifold-flow-activation",
        choices=("silu", "gelu"),
        default=DEFAULT_MANIFOLD_CONFIG["flow_activation"],
    )
    parser.add_argument(
        "--manifold-flow-scale-limit",
        type=float,
        default=DEFAULT_MANIFOLD_CONFIG["flow_scale_limit"],
    )
    parser.add_argument(
        "--manifold-flow-grad-clip",
        type=float,
        default=DEFAULT_MANIFOLD_CONFIG["flow_grad_clip"],
    )
    parser.add_argument(
        "--manifold-flow-samples",
        type=int,
        default=DEFAULT_MANIFOLD_CONFIG["flow_samples"],
    )
    parser.add_argument(
        "--manifold-analytic-tolerance",
        type=float,
        default=None,
        help="tolerance for analytic manifold checks (dtype default if omitted)",
    )
    parser.set_defaults(handler=run_diagnose)


__all__ = ["register", "run_diagnose"]
