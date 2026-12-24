"""Tests for the strictly read-only research report and H1-H4 evaluation."""

from __future__ import annotations

import base64
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from image_generation.artifacts import Layout
from image_generation.common import sha256_file
from image_generation.full_summary import collect_full_summary
from image_generation.protocol import (
    PROTOCOL_NAME,
    PROTOCOL_NAME_CIFAR10_FULL,
    build_cifar10_protocol,
    build_full_plan,
    build_mnist_protocol,
    make_full_eval_id,
    write_protocol,
)
from image_generation.report import (
    PRIMARY_PAIRS,
    collect_image_dataset_report,
    compute_report_paired_differences,
    evaluate_dataset_hypotheses,
)
from tests.image_generation._helpers import run_main

# Small valid 1x1 transparent PNG used as a stand-in studio artifact.
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/"
    "Wl8AAAAASUVORK5CYII="
)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    snapshot: dict[str, tuple[int, str]] = {}
    if not root.exists():
        return snapshot
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(root))
            snapshot[rel] = (path.stat().st_mtime_ns, sha256_file(path))
    return snapshot


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_run_dir(
    run_dir: Path,
    *,
    run_id: str,
    stage: str,
    status: str = "ok",
    reason: str = "",
    config: dict[str, Any] | None = None,
    manifest_extra: dict[str, Any] | None = None,
    timings: dict[str, float] | None = None,
    artifacts_outputs: list[dict[str, Any]] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        run_dir / "config.json",
        {
            "schema_version": 1,
            "run_id": run_id,
            "stage": stage,
            "config_hash": "fixture",
            "config": {
                "stage": stage,
                "run_id": run_id,
                **(config or {}),
            },
            "inputs": {},
            "job_tag": "fixture_job",
            "git_commit": "fixture",
        },
    )
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "stage": stage,
        "status": status,
        "reason": reason,
        "exit_code": 0 if status == "ok" else 1,
        "config_hash": "fixture",
        "git_commit": "fixture",
        "job_tag": "fixture_job",
        "worker": "fixture",
        "start_time": "2026-01-01T00:00:00Z",
        "end_time": "2026-01-01T00:00:01Z",
        "wall_seconds": 1.0,
        "timings": dict(timings or {}),
        "host": "fixture_host",
        "gpu": "cpu",
        "device": "cpu",
        "run_dir": str(run_dir),
        "artifacts": [],
        **(manifest_extra or {}),
    }
    _write_json(run_dir / "manifest.json", manifest)
    _write_json(
        run_dir / "artifacts.json",
        {
            "schema_version": 1,
            "run_id": run_id,
            "stage": stage,
            "outputs": list(artifacts_outputs or []),
        },
    )
    (run_dir / "walltime.txt").write_text(
        f"run_id={run_id}\nstage={stage}\nstatus={status}\n"
        f"reason={reason}\nexit_code={manifest['exit_code']}\n"
        "wall_seconds=1.0\nhost=fixture_host\ngpu=cpu\njob_tag=fixture_job\n",
        encoding="utf-8",
    )


def _write_synthetic_run(
    output_root: Path,
    suite: str,
    *,
    run_id: str,
    diagnostics: dict[str, Any],
    figure_names: tuple[str, ...] = (),
    csv_files: dict[str, str] | None = None,
    status: str = "ok",
    reason: str = "",
) -> Path:
    layout = Layout(output_root)
    run_dir = layout.diagnostics_dir(suite, run_id)
    _write_run_dir(
        run_dir,
        run_id=run_id,
        stage="diagnostics",
        status=status,
        reason=reason,
        config={"suite": suite, **(diagnostics.get("config") or {})},
        manifest_extra={"suite": suite, "seed": diagnostics.get("seed", 0)},
    )
    _write_json(run_dir / "diagnostics.json", diagnostics)
    for name in figure_names:
        (run_dir / name).write_bytes(TINY_PNG)
    for name, text in (csv_files or {}).items():
        (run_dir / name).write_text(text, encoding="utf-8")
    return run_dir


def _manifold_diagnostics(suite: str, *, seed: int = 0) -> dict[str, Any]:
    legacy = {
        "latent_distribution": "correlated",
        "noise_type": "normal",
        "n_points": 20,
        "max_abs_point_error_vs_analytic": 0.0,
        "max_abs_unit_norm_error": 1e-16,
        "noise_radial_tangent_leak_max_abs": 0.0,
    }
    if suite == "swiss_roll":
        legacy = {
            "latent_distribution": "correlated",
            "noise_type": "normal",
            "u": 0.5,
            "v_values": [0.0, 1.0],
            "abs_dot_tangent": [0.276, 0.094],
            "abs_dot_analytic_normal": [0.961, 0.996],
            "abs_dot_tangent_min": 0.094,
            "abs_dot_tangent_max": 0.276,
            "abs_dot_analytic_normal_min": 0.961,
            "abs_dot_analytic_normal_max": 0.996,
            "spec_approx_range": [0.094, 0.276],
            "mutates_input_in_place_detected": True,
            "caller_array_preserved": True,
            "legacy_point_max_abs_error_vs_analytic": 0.0,
        }
    inflation = {
        "manifold": suite,
        "dim": 3,
        "intrinsic_dim": 2,
        "normal_dim": 1,
        "n_samples": 512,
        "sigma2_iid": 0.01,
        "tolerance_sigmas": 5.0,
        "seed": seed,
        "same_energy": {
            "mode": "matched_energy",
            "sigma2_iid": 0.01,
            "sigma2_nid": 0.03,
            "expected_energy": {"iid": 0.03, "nid": 0.03},
            "empirical_energy": {"iid": 0.0300, "nid": 0.0301},
            "empirical_tangent_energy": {"iid": 0.0199, "nid": 1e-30},
            "empirical_normal_energy": {"iid": 0.0101, "nid": 0.0301},
            "empirical_tangent_fraction": {"iid": 0.663, "nid": 1e-29},
            "empirical_normal_fraction": {"iid": 0.337, "nid": 1.0},
            "directional_variance": {
                "iid_tangent_expected": 0.01,
                "iid_normal_expected": 0.01,
                "nid_tangent_expected": 0.0,
                "nid_normal_expected": 0.03,
                "iid_tangent_empirical": 0.0099,
                "iid_normal_empirical": 0.0101,
                "nid_tangent_empirical": 1e-30,
                "nid_normal_empirical": 0.0301,
            },
            "expected_energy_difference": 0.0,
            "empirical_energy_difference": -0.0001,
            "sampling_se": {"combined": 0.0007},
            "tolerance": 0.0035,
            "within_expected_tolerance": True,
        },
        "same_variance": {
            "mode": "matched_variance",
            "sigma2_iid": 0.01,
            "sigma2_nid": 0.01,
            "expected_energy": {"iid": 0.03, "nid": 0.01},
            "empirical_energy": {"iid": 0.0300, "nid": 0.0101},
            "empirical_tangent_energy": {"iid": 0.0199, "nid": 1e-30},
            "empirical_normal_energy": {"iid": 0.0101, "nid": 0.0101},
            "empirical_tangent_fraction": {"iid": 0.663, "nid": 1e-29},
            "empirical_normal_fraction": {"iid": 0.337, "nid": 1.0},
            "directional_variance": {
                "iid_tangent_expected": 0.01,
                "iid_normal_expected": 0.01,
                "nid_tangent_expected": 0.0,
                "nid_normal_expected": 0.01,
                "iid_tangent_empirical": 0.0099,
                "iid_normal_empirical": 0.0101,
                "nid_tangent_empirical": 1e-30,
                "nid_normal_empirical": 0.0101,
            },
            "expected_energy_difference": 0.02,
            "empirical_energy_difference": 0.0199,
            "sampling_se": {"combined": 0.0004},
            "tolerance": 0.002,
            "within_expected_tolerance": True,
        },
    }

    def _stats(center: float) -> dict[str, float]:
        return {
            "count": 64,
            "mean": center,
            "median": center,
            "p90": center * 1.5,
            "max": center * 2,
            "min": 0.0,
            "std": center * 0.1,
            "rmse": center,
        }

    paired_recovery = {
        "recovery_k": 16,
        "relative_tolerance": 1e-6,
        "noise_settings": {
            "iid": {
                "noise_mode": "iid",
                "sigma2_dir": 0.01,
                "noisy": {
                    "recovery_error": _stats(0.16),
                    "tangent_offset": _stats(0.13),
                    "normal_residual_abs": _stats(0.07),
                },
                "methods": {
                    "analytic": {
                        "recovery_error": _stats(0.13),
                        "tangent_offset": _stats(0.13),
                        "normal_residual_abs": _stats(0.0),
                    },
                    "estimated_pca": {
                        "recovery_error": _stats(0.14),
                        "tangent_offset": _stats(0.12),
                        "normal_residual_abs": _stats(0.06),
                        "normal_angle_degrees": _stats(8.0),
                        "reliability": {
                            "reliable_count": 64,
                            "reliable_fraction": 1.0,
                            "reason_counts": {"ok": 64},
                        },
                    },
                },
            },
            "nid_same_variance": {
                "noise_mode": "nid",
                "sigma2_dir": 0.01,
                "noisy": {
                    "recovery_error": _stats(0.08),
                    "tangent_offset": _stats(0.0),
                    "normal_residual_abs": _stats(0.08),
                },
                "methods": {
                    "analytic": {
                        "recovery_error": _stats(0.0),
                        "tangent_offset": _stats(0.0),
                        "normal_residual_abs": _stats(0.0),
                    },
                    "estimated_pca": {
                        "recovery_error": _stats(0.05),
                        "tangent_offset": _stats(0.005),
                        "normal_residual_abs": _stats(0.05),
                        "normal_angle_degrees": _stats(3.0),
                        "reliability": {
                            "reliable_count": 64,
                            "reliable_fraction": 1.0,
                            "reason_counts": {"ok": 64},
                        },
                    },
                },
            },
            "nid_same_energy": {
                "noise_mode": "nid",
                "sigma2_dir": 0.03,
                "noisy": {
                    "recovery_error": _stats(0.11),
                    "tangent_offset": _stats(0.0),
                    "normal_residual_abs": _stats(0.11),
                },
                "methods": {
                    "analytic": {
                        "recovery_error": _stats(0.0),
                        "tangent_offset": _stats(0.0),
                        "normal_residual_abs": _stats(0.0),
                    },
                    "estimated_pca": {
                        "recovery_error": _stats(0.06),
                        "tangent_offset": _stats(0.007),
                        "normal_residual_abs": _stats(0.06),
                        "normal_angle_degrees": _stats(3.0),
                        "reliability": {
                            "reliable_count": 64,
                            "reliable_fraction": 1.0,
                            "reason_counts": {"ok": 64},
                        },
                    },
                },
            },
        },
        "noise_setting_order": ["iid", "nid_same_variance", "nid_same_energy"],
        "matched_energy_sigma2_nid": 0.03,
    }
    if suite == "swiss_roll":
        paired_recovery["swiss_roll_cross_layer"] = {
            "iid": {
                "threshold_t": 3.141592653589793,
                "affected_query_count": 21,
                "affected_query_fraction": 0.328,
                "neighbor_cross_layer_fraction": 0.05,
                "projected_cross_layer_count": 0,
                "example_count": 5,
            }
        }
    free_generation = {
        "enabled": True,
        "n_samples": 64,
        "training_seed": 500,
        "model_seed": 501,
        "sampling_seed": 502,
        "flow_config": {"dim": 3},
        "flow_training": {"finite": True, "final_loss": 2.5},
        "geometry_bias": {
            "distance_to_manifold": _stats(0.32 if suite == "sphere" else 4.2)
        },
        "distribution_bias": {
            "metric": "grid_tv",
            "n_samples": 64,
            "grid_total_variation": 0.37,
            "out_of_bounds_fraction": 0.0 if suite == "sphere" else 0.9,
        },
        "all_finite": True,
    }
    diagnostics: dict[str, Any] = {
        "suite": suite,
        "manifold": suite,
        "ok": True,
        "failures": [],
        "seed": seed,
        "config": {"seed": seed, "sigma2_iid": 0.01, "device": "cpu"},
        "analytic_geometry": {
            "manifold": suite,
            "ambient_dim": 3,
            "intrinsic_dim": 2,
            "n_points": 20,
            "normal_unit_max_abs_error": 1e-16,
            "tangent_basis_unit_max_abs_error": 1e-16,
            "tangent_basis_orthogonality_max_abs_dot": 0.0,
            "normal_tangent_orthogonality_max_abs_dot": 1e-15,
            "ok": True,
        },
        "legacy_simulator_audit": legacy,
        "inflation_comparison": inflation,
        "paired_recovery": paired_recovery,
        "free_generation": free_generation,
    }
    if suite == "sphere":
        diagnostics["legacy_simulator_audit"]["n_points"] = 20
        diagnostics["paired_recovery"]["noise_settings"]["iid"]["methods"][
            "estimated_pca"
        ]["radial_error_abs"] = _stats(0.05)
    return diagnostics


def _write_synthetic_fixture(
    output_root: Path,
    *,
    include: tuple[str, ...] = ("sphere", "swiss_roll", "realnvp", "plane"),
    corrupt_diagnostics: bool = False,
) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    if "sphere" in include:
        runs["sphere"] = _write_synthetic_run(
            output_root,
            "sphere",
            run_id="sphere_seed0_fixture",
            diagnostics=_manifold_diagnostics("sphere"),
            figure_names=(
                "normal_angle_vs_k.png",
                "inflation_energy.png",
                "paired_recovery.png",
                "free_generation.png",
            ),
            csv_files={
                "legacy_audit.csv": "latent_distribution,noise_type,n_points\ncorrelated,normal,20\n"
            },
        )
    if "swiss_roll" in include:
        runs["swiss_roll"] = _write_synthetic_run(
            output_root,
            "swiss_roll",
            run_id="swiss_roll_seed0_fixture",
            diagnostics=_manifold_diagnostics("swiss_roll"),
            figure_names=(
                "normal_angle_vs_k.png",
                "inflation_energy.png",
                "paired_recovery.png",
                "free_generation.png",
            ),
            csv_files={
                "legacy_audit.csv": "v,abs_dot_tangent,abs_dot_analytic_normal\n0.0,0.276,0.961\n"
            },
        )
    if "realnvp" in include:
        runs["realnvp"] = _write_synthetic_run(
            output_root,
            "realnvp",
            run_id="realnvp_seed0_fixture",
            diagnostics={
                "suite": "realnvp",
                "ok": True,
                "failures": [],
                "seed": 0,
                "config": {"dim": 4, "seed": 0},
                "roundtrip": {
                    "max_roundtrip_error": 1e-15,
                    "max_abs_logdet_sum": 1e-15,
                    "all_finite": True,
                    "ok": True,
                },
                "finite_difference": {
                    "max_abs_error": 1e-10,
                    "all_finite": True,
                    "ok": True,
                },
                "checkpoint_reload": {"max_abs_diff": 0.0, "ok": True},
            },
        )
    if "plane" in include:
        runs["plane"] = _write_synthetic_run(
            output_root,
            "plane",
            run_id="plane_seed0_fixture",
            diagnostics={
                "suite": "plane",
                "ok": True,
                "failures": [],
                "seed": 0,
                "config": {"dim": 4, "seed": 0},
                "noise_energy": {
                    "dim": 4,
                    "intrinsic_dim": 2,
                    "normal_dim": 2,
                    "expected_energy": {"iid": 0.04, "nid": 0.04},
                    "empirical_energy": {"iid": 0.0400, "nid": 0.0401},
                    "energy_difference": -1e-4,
                    "tolerance": 0.002,
                    "within_tolerance": True,
                },
                "analytic_normal_score": {
                    "ok": True,
                    "true_normal_score_vs_projected_full_max_abs_diff": 1e-13,
                    "update": {
                        "ok": True,
                        "alpha_zero": {"max_abs_diff": 0.0, "ok": True},
                        "alpha_one": {
                            "normal_residual_before_max_abs": 0.38,
                            "normal_residual_after_max_abs": 1e-15,
                            "pca_projection_max_abs_diff": 1e-15,
                            "ok": True,
                        },
                    },
                },
                "models": {
                    "d_nid": {
                        "mode": "nid",
                        "training": {"finite": True, "final_loss": 1.6},
                        "roundtrip": {"ok": True},
                        "finite_difference": {"ok": True},
                    },
                    "b_iid": {
                        "mode": "iid",
                        "training": {"finite": True, "final_loss": 1.1},
                        "roundtrip": {"ok": True},
                        "finite_difference": {"ok": True},
                    },
                },
                "zero_alpha_reproduction": {
                    "ok": True,
                    "e_versus_d_max_abs_diff": 0.0,
                    "f_versus_b_max_abs_diff": 0.0,
                    "e_exactly_equals_d": True,
                    "f_exactly_equals_b": True,
                },
            },
        )
    if corrupt_diagnostics and "sphere" in runs:
        (runs["sphere"] / "diagnostics.json").write_text("{not json", encoding="utf-8")
    return runs


def _metric_values(
    *,
    dataset: str,
    dim: int,
    seed: int,
    variance: float,
    group: str,
    alpha: float | None,
    match_mode: str | None,
    d_used: int = 2,
    invert: bool = False,
) -> dict[str, float]:
    """Deterministic synthetic image metrics for report hypothesis tests."""
    rel = (dim - d_used) / float(dim)
    seed_term = 0.05 * float(seed)
    fid_a = 100.0 + seed_term
    fid_b = fid_a - 1.0 - 0.02 * float(seed)
    improvement = 10.0 + 20.0 * rel
    fid_c = fid_a - improvement - 0.05 * float(seed)
    fid_d = fid_b - 5.0 - 0.03 * float(seed)
    if group in ("F", "E") and alpha is not None and float(alpha) > 0.0:
        fid_f = fid_b - 2.0 * float(alpha) - 0.01 * float(seed)
        fid_e = fid_d - 1.5 * float(alpha) - 0.01 * float(seed)
    else:
        fid_f = fid_b
        fid_e = fid_d
    fid_pca_b = fid_b - 1.5
    fid_pca_d = fid_d - 1.0
    recall_a = 0.50 + 0.001 * float(seed)
    recall_b = recall_a + 0.02
    recall_c = recall_b + 0.02
    recall_d = recall_b + 0.01
    recall_f = recall_b + (0.08 * float(alpha) if (alpha or 0.0) > 0.0 else 0.0)
    recall_e = recall_d + (0.08 * float(alpha) if (alpha or 0.0) > 0.0 else 0.0)
    recall_pca_b = recall_b - 0.01
    recall_pca_d = recall_d - 0.01
    precision_a = 0.700
    precision_b = 0.720
    precision_c = 0.740
    precision_d = 0.730
    precision_f = (
        0.720 + 0.015 * float(alpha)
        if alpha is not None and float(alpha) > 0
        else 0.720
    )
    precision_e = (
        0.730 + 0.010 * float(alpha)
        if alpha is not None and float(alpha) > 0
        else 0.730
    )
    precision_pca_b = 0.737
    precision_pca_d = 0.738
    group_map = {
        "A": (fid_a, precision_a, recall_a),
        "B": (fid_b, precision_b, recall_b),
        "C": (fid_c, precision_c, recall_c),
        "D": (fid_d, precision_d, recall_d),
        "E": (fid_e, precision_e, recall_e),
        "F": (fid_f, precision_f, recall_f),
        "pca_B": (fid_pca_b, precision_pca_b, recall_pca_b),
        "pca_D": (fid_pca_d, precision_pca_d, recall_pca_d),
    }
    fid, precision, recall = group_map[group]
    if invert:
        fid = 200.0 - fid
        precision = 1.0 - precision
        recall = 0.9 - recall
    recon_fid = 40.0 + 2.0 * rel + 0.01 * float(seed)
    if invert:
        recon_fid = 80.0 - recon_fid
    return {
        "frechet_distance": float(fid),
        "precision": float(precision),
        "recall": float(recall),
        "coverage": float(recall),
        "reconstruction_frechet_distance": float(recon_fid),
    }


def _entry_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(entry["D"]),
        int(entry["seed"]),
        str(entry["group"]),
        round(float(entry["variance"]), 12),
        str(entry.get("match_mode") or ""),
        None if entry.get("alpha") is None else round(float(entry["alpha"]), 12),
    )


def _write_geometry_fixture(
    output_root: Path,
    *,
    dataset: str,
    dim: int,
    seed: int,
    d_used: int = 2,
    status: str = "ok",
    reason: str = "",
) -> tuple[str, str, dict[str, Any]]:
    layout = Layout(output_root)
    geometry_id = f"geo_{dataset}_D{dim}_seed{seed}"
    run_dir = layout.geometry_dir(dataset, dim, seed, geometry_id)
    d_est = float(d_used) + 0.05 * float(seed)
    rel = (float(dim) - float(d_used)) / float(dim)
    rel_est = (float(dim) - d_est) / float(dim)
    bank_bytes = dim * 100 * 4
    index_bytes = dim * 100 * 8
    geometry_doc = {
        "geometry_id": geometry_id,
        "status": status,
        "reason": reason,
        "not_evaluable": status != "ok",
        "dataset": dataset,
        "latent_dim": dim,
        "D": dim,
        "seed": seed,
        "d_est": d_est,
        "d_used": d_used if status == "ok" else None,
        "rounding_rule": "round",
        "relative_codimension": rel if status == "ok" else None,
        "relative_codimension_est": rel_est,
        "evaluation_tangent_dim": d_used if status == "ok" else None,
        "tangent_dim": d_used if status == "ok" else None,
        "reference_k": 12,
        "k_values": [6, 12],
        "relative_tolerance": 1e-6,
        "val_quantile": 0.95,
        "binding": {
            "dataset": dataset,
            "latent_dim": dim,
            "codec_id": f"codec_{dataset}_D{dim}_seed{seed}",
            "codec_weights_hash": f"codecsha_{dataset}_{dim}_{seed}",
            "normalization_id": f"norm_{dataset}_{dim}_{seed}",
            "split_id": f"{dataset}_split_seed1224_val0.1",
            "split_validation": {
                "bank_ids_subset_of_train": True,
                "val_overlap": 0,
                "test_overlap": 0,
                "n_bank": 100,
            },
        },
        "neighborhood_config": {
            "k_values": [6, 12],
            "reference_k": 12,
            "relative_tolerance": 1e-6,
            "exclude_self_by_sample_id": True,
        },
        "bank": {
            "n_samples": 100,
            "latent_dim": dim,
            "latent_dtype": "float32",
            "bank_bytes": bank_bytes,
            "bank_file_bytes": bank_bytes + 128,
            "index_bytes": index_bytes,
            "index_file_bytes": index_bytes,
            "index_format": "scipy.spatial.cKDTree (pickle protocol 4)",
            "index_persisted": True,
            "files": {
                "latent_bank": "latent_bank.npy",
                "latent_ids": "latent_ids.npy",
                "latent_index": "latent_index.pkl",
            },
            "training_only_validation": {
                "bank_ids_subset_of_train": True,
                "val_overlap": 0,
                "test_overlap": 0,
                "n_bank": 100,
            },
        },
        "thresholds": {},
    }
    twonn_doc = {
        "estimator": "twonn",
        "ambient_dim": dim,
        "n_samples": 100,
        "rounding_rule": "round",
        "d_est": d_est,
        "d_used": d_used if status == "ok" else None,
        "bootstrap_std": 0.2,
        "bootstrap_ci_low": d_est - 0.4,
        "bootstrap_ci_high": d_est + 0.4,
        "bootstrap_replicates": 200,
        "bootstrap_seed": 0,
        "relative_codimension": rel if status == "ok" else None,
        "relative_codimension_est": rel_est,
        "status": status,
        "reason": reason,
        "has_normal_space": status == "ok",
    }
    manifest_extra = {
        "dataset": dataset,
        "D": dim,
        "seed": seed,
        "geometry_id": geometry_id,
        "codec_id": f"codec_{dataset}_D{dim}_seed{seed}",
        "codec_weights_hash": f"codecsha_{dataset}_{dim}_{seed}",
        "normalization_id": f"norm_{dataset}_{dim}_{seed}",
        "split_id": f"{dataset}_split_seed1224_val0.1",
        "geometry_status": status,
        "geometry_reason": reason,
        "d_est": d_est,
        "d_used": d_used if status == "ok" else None,
        "rounding_rule": "round",
        "relative_codim": rel if status == "ok" else None,
        "tangent_dim": d_used if status == "ok" else None,
        "reference_k": 12,
        "k_values": [6, 12],
        "n_bank": 100,
        "bank_bytes": bank_bytes,
        "bank_file_bytes": bank_bytes + 128,
        "index_bytes": index_bytes,
        "index_file_bytes": index_bytes,
        "latent_bank_path": str(run_dir / "latent_bank.npy"),
        "latent_index_path": str(run_dir / "latent_index.pkl"),
    }
    _write_run_dir(
        run_dir,
        run_id=geometry_id,
        stage="geometry",
        status=status,
        reason=reason,
        config={
            "stage": "geometry",
            "dataset": dataset,
            "latent_dim": dim,
            "seed": seed,
            "rounding_rule": "round",
            "geometry_id": geometry_id,
        },
        manifest_extra=manifest_extra,
        timings={
            "geometry_total_s": 1.0,
            "twonn_s": 0.5,
            "retrieval_ms_per_query_mean": 0.02,
            "local_pca_ms_per_query_mean": 0.01,
        },
    )
    _write_json(run_dir / "geometry.json", geometry_doc)
    _write_json(run_dir / "twonn.json", twonn_doc)
    _write_json(
        run_dir / "thresholds.json",
        {
            "split": "val",
            "reference_k": 12,
            "rank_required": d_used,
            "ambient_dim": dim,
            "k_values": [6, 12],
        },
    )
    _write_json(
        run_dir / "reliability.json",
        {
            "geometry_status": status,
            "reason": reason,
            "not_evaluable": status != "ok",
            "tangent_dim": d_used if status == "ok" else None,
            "ambient_dim": dim,
            "validation": {
                "total": 100,
                "counts": {"ok": 90, "too_far": 5, "unstable": 5},
                "fractions": {"ok": 0.9, "too_far": 0.05, "unstable": 0.05},
            },
        },
    )
    # Files referenced by geometry.json (not listed in artifacts.json hashes).
    (run_dir / "latent_bank.npy").write_bytes(b"fixture-bank")
    (run_dir / "latent_ids.npy").write_bytes(b"fixture-ids")
    (run_dir / "latent_index.pkl").write_bytes(b"fixture-index")
    (run_dir / "examples.png").write_bytes(TINY_PNG)
    geometry_summary = {
        "geometry_id": geometry_id,
        "geometry_dir": str(run_dir),
        "status": status,
        "reason": reason,
        "d_est": d_est,
        "d_used": d_used if status == "ok" else None,
        "relative_codim": rel if status == "ok" else None,
        "rounding_rule": "round",
        "k_values": [6, 12],
        "reference_k": 12,
        "tangent_dim": d_used if status == "ok" else None,
        "codec_id": f"codec_{dataset}_D{dim}_seed{seed}",
        "normalization_id": f"norm_{dataset}_{dim}_{seed}",
        "split_id": f"{dataset}_split_seed1224_val0.1",
        "n_bank": 100,
        "bank_bytes": bank_bytes,
        "bank_file_bytes": bank_bytes + 128,
        "index_bytes": index_bytes,
        "index_file_bytes": index_bytes,
        "latent_bank_path": str(run_dir / "latent_bank.npy"),
        "latent_index_path": str(run_dir / "latent_index.pkl"),
        "evaluable": status == "ok" and d_used < dim,
        "problems": [],
    }
    return geometry_id, str(run_dir), geometry_summary


def _write_image_fixture(
    output_root: Path,
    *,
    dataset: str = "mnist",
    dims: tuple[int, ...] = (4, 8, 16),
    seeds: tuple[int, ...] = (0, 1, 2),
    variances: tuple[float, ...] = (0.0, 0.001),
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0),
    match_modes: tuple[str, ...] = ("matched_energy", "matched_variance"),
    invert: bool = False,
    n_samples: int = 8,
    geometry_status: str = "ok",
    geometry_reason: str = "",
    omit: set[tuple[Any, ...]] | None = None,
    fail: set[tuple[Any, ...]] | None = None,
    corrupt_eval: set[tuple[Any, ...]] | None = None,
    write_pngs: bool = True,
    memory_fixture: bool = True,
    write_seeds: tuple[int, ...] | None = None,
    precision_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    layout = Layout(output_root)
    omit = omit or set()
    fail = fail or set()
    corrupt_eval = corrupt_eval or set()
    if dataset == "cifar10":
        protocol = build_cifar10_protocol(
            dims=list(dims),
            seeds=list(seeds),
            variances=list(variances),
            match_modes=list(match_modes),
            alphas=list(alphas),
            n_samples=n_samples,
        )
        protocol_name = PROTOCOL_NAME_CIFAR10_FULL
    else:
        protocol = build_mnist_protocol(
            dims=list(dims),
            seeds=list(seeds),
            variances=list(variances),
            match_modes=list(match_modes),
            alphas=list(alphas),
            n_samples=n_samples,
        )
        protocol_name = PROTOCOL_NAME
    write_protocol(layout.protocol_path(protocol_name), protocol)
    extractor_id = str(protocol["extractor"]["id"])
    _write_run_dir(
        layout.extractor_dir(extractor_id),
        run_id=extractor_id,
        stage="extractor",
        config={"extractor_id": extractor_id, "dataset": dataset},
        manifest_extra={"extractor_id": extractor_id, "dataset": dataset},
    )
    geometry_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    geometry_summaries: list[dict[str, Any]] = []
    for dim in dims:
        for seed in seeds:
            codec_dir = layout.codec_dir(dataset, dim, seed)
            codec_id = f"codec_{dataset}_D{dim}_seed{seed}"
            weights_hash = f"codecsha_{dataset}_{dim}_{seed}"
            _write_run_dir(
                codec_dir,
                run_id=f"codec_{dataset}_D{dim}_seed{seed}",
                stage="codec",
                config={
                    "dataset": dataset,
                    "latent_dim": dim,
                    "seed": seed,
                    "codec_id": codec_id,
                    "weights_hash": weights_hash,
                    "normalization_id": f"norm_{dataset}_{dim}_{seed}",
                    "split_id": f"{dataset}_split_seed1224_val0.1",
                },
                manifest_extra={
                    "dataset": dataset,
                    "D": dim,
                    "seed": seed,
                    "codec_id": codec_id,
                    "codec_weights_hash": weights_hash,
                    "normalization_id": f"norm_{dataset}_{dim}_{seed}",
                    "split_id": f"{dataset}_split_seed1224_val0.1",
                },
                timings={"train_s": 1.0, "encode_s": 0.1, "decode_s": 0.1},
            )
            _write_json(
                codec_dir / "reconstruction_metrics.json",
                {
                    "model_id": codec_id,
                    "codec_id": codec_id,
                    "weights_hash": weights_hash,
                    "trained": True,
                    "reconstruction": {
                        "val": {
                            "n_samples": n_samples,
                            "mse": 0.01 / float(dim) ** 0.5,
                            "rmse": 0.1 / float(dim) ** 0.25,
                            "mae": 0.05,
                            "max_abs_error": 1.0,
                            "psnr_db": 20.0 + 0.5 * math.log2(float(dim)),
                            "finite": True,
                        },
                        "test": {
                            "n_samples": n_samples,
                            "mse": 0.012 / float(dim) ** 0.5,
                            "rmse": 0.11 / float(dim) ** 0.25,
                            "mae": 0.055,
                            "max_abs_error": 1.0,
                            "psnr_db": 19.8 + 0.5 * math.log2(float(dim)),
                            "finite": True,
                        },
                    },
                    "timings": {"train_s": 1.0},
                },
            )
            _geometry_id, _geometry_dir, geometry_summary = _write_geometry_fixture(
                output_root,
                dataset=dataset,
                dim=dim,
                seed=seed,
                d_used=2,
                status=geometry_status,
                reason=geometry_reason,
            )
            geometry_by_pair[(dim, seed)] = geometry_summary
            geometry_summaries.append(
                {
                    **geometry_summary,
                    "dataset": dataset,
                    "D": dim,
                    "seed": seed,
                }
            )
    plan = build_full_plan(
        protocol,
        geometry_by_pair=geometry_by_pair,
        split="val",
        output_root=output_root,
    )
    flow_hashes: dict[str, str] = {}
    flow_model_ids: dict[str, str] = {}
    flow_targets: dict[str, str] = {}
    for flow in plan["flow_runs"]:
        if flow.get("status") != "planned":
            continue
        flow_id = str(flow["flow_id"])
        dim = int(flow["D"])
        seed = int(flow["seed"])
        group = str(
            flow.get("group") or ("A" if flow.get("inflation") == "none" else "B")
        )
        inflation = str(flow.get("inflation") or "none")
        match_mode = flow.get("match_mode")
        variance = float(flow.get("sig2_ref") or 0.0)
        sig2_actual = float(flow.get("sig2_actual") or 0.0)
        if inflation == "none":
            target = "normalized_train_latents"
        elif inflation == "iid":
            target = f"iid_inflated_normalized_train_latents_sig2_{variance:g}"
        else:
            target = (
                f"nid_inflated_normalized_train_latents_"
                f"{match_mode}_sig2_{sig2_actual:g}"
            )
        flow_hashes[flow_id] = f"flowsha_{flow_id}"
        flow_model_ids[flow_id] = f"model_{flow_id}"
        flow_targets[flow_id] = target
        flow_dir = Path(str(flow["flow_dir"]))
        flow_manifest = {
            "dataset": dataset,
            "D": dim,
            "seed": seed,
            "flow_id": flow_id,
            "group": group,
            "inflation": inflation,
            "match_mode": match_mode,
            "sig2_ref": variance,
            "sig2_actual": sig2_actual,
            "actual_directional_variance": sig2_actual,
            "model_id": flow_model_ids[flow_id],
            "flow_weights_hash": flow_hashes[flow_id],
            "training_config_hash": f"traincfg_{flow_id}",
            "geometry_id": flow.get("geometry_id"),
            "geometry_dir": flow.get("geometry_dir"),
            "geometry_status": "ok",
            "d_est": 2.0 + 0.05 * float(seed),
            "d_used": 2,
            "relative_codim": (dim - 2) / float(dim),
            "rounding_rule": "round",
            "codec_id": f"codec_{dataset}_D{dim}_seed{seed}",
            "codec_weights_hash": f"codecsha_{dataset}_{dim}_{seed}",
            "normalization_id": f"norm_{dataset}_{dim}_{seed}",
            "split_id": f"{dataset}_split_seed1224_val0.1",
            "target_distribution": target,
            "best_val_nll_per_dim": 0.5
            + 0.01 * float(seed)
            + 0.1 * len(flow_id) / 100.0,
            "train_seconds": 2.0,
            "timings": {"train_s": 2.0, "e2e_s": 2.5},
        }
        _write_run_dir(
            flow_dir,
            run_id=flow_id,
            stage="flow",
            config={
                "stage": "flow",
                "dataset": dataset,
                "latent_dim": dim,
                "seed": seed,
                "flow_id": flow_id,
                "group": group,
                "inflation": inflation,
                "match_mode": match_mode,
                "sig2_ref": variance,
                "target_distribution": target,
            },
            manifest_extra=flow_manifest,
            timings={"train_s": 2.0, "e2e_s": 2.5},
        )
        _write_json(flow_dir / "flow_metrics.json", flow_manifest)
        _write_json(flow_dir / "flow_metadata.json", flow_manifest)

    eval_entries: dict[tuple[Any, ...], dict[str, Any]] = {}
    base_shas: dict[tuple[int, int], str] = {}
    memory_required = bool(
        (protocol.get("evaluation") or {}).get("memory_check", False)
    )
    for entry in plan["sample_runs"]:
        if entry.get("status") != "planned" or not entry.get("sample_run_dir"):
            continue
        key = _entry_key(entry)
        if key in omit:
            continue
        if write_seeds is not None and int(entry["seed"]) not in write_seeds:
            continue
        dim = int(entry["D"])
        seed = int(entry["seed"])
        group = str(entry["group"])
        variance = float(entry["variance"])
        match_mode = entry.get("match_mode")
        alpha = None if entry.get("alpha") is None else float(entry["alpha"])
        flow_id = str(entry["flow_id"])
        sample_dir = Path(str(entry["sample_run_dir"]))
        sample_run_id = str(entry["sample_run_id"])
        sample_seed = int(entry["sample_seed"])
        n = int(entry["n_samples"])
        base_id = str(entry["base_batch_id"])
        base_sha = base_shas.setdefault((dim, seed), f"basesha_{dim}_{seed}_{n}")
        y_batch_id = str(entry["y_batch_id"])
        shared_y_sha = f"ysha_{flow_id}"
        geometry_summary = geometry_by_pair[(dim, seed)]
        rel = (dim - 2) / float(dim)
        is_geometry_group = group in ("F", "E", "pca_B", "pca_D")
        fallback_count = 1 if (is_geometry_group and n > 1) else 0
        fallback_fraction = float(fallback_count) / float(n)
        fallback_counts = {
            "too_far": fallback_count,
            "rank_deficient": 0,
            "unstable": 0,
            "no_normal_space": 0,
        }
        fallback_fractions = {
            name: float(count) / float(n) for name, count in fallback_counts.items()
        }
        sample_timings = {
            "sample_s": 0.01,
            "inverse_s": 0.01,
            "score_s": 0.02 if group in ("E", "F") else 0.0,
            "gradient_s": 0.02 if group in ("E", "F") else 0.0,
            "update_s": 0.01 if group in ("C", "E", "F") else 0.0,
            "decode_s": 0.02,
            "retrieval_s": 0.03 if is_geometry_group else 0.0,
            "local_pca_s": 0.015 if is_geometry_group else 0.0,
            "sampling_pipeline_s": 0.05,
            "e2e_s": 0.1,
        }
        sample_status = "failed" if key in fail else "ok"
        sample_reason = "fixture sample failure" if key in fail else ""
        sample_manifest_extra = {
            "dataset": dataset,
            "D": dim,
            "seed": seed,
            "group": group,
            "inflation": entry.get("inflation"),
            "requested_inflation": entry.get("inflation"),
            "match_mode": match_mode,
            "sig2_ref": variance,
            "sig2_actual": entry.get("sig2_actual"),
            "variance": variance,
            "alpha": alpha,
            "flow_id": flow_id,
            "flow_model_id": flow_model_ids[flow_id],
            "model_id": flow_model_ids[flow_id],
            "flow_weights_hash": flow_hashes[flow_id],
            "shared_y_sha256": shared_y_sha,
            "codec_id": f"codec_{dataset}_D{dim}_seed{seed}",
            "codec_weights_hash": f"codecsha_{dataset}_{dim}_{seed}",
            "normalization_id": f"norm_{dataset}_{dim}_{seed}",
            "split_id": f"{dataset}_split_seed1224_val0.1",
            "base_batch_id": base_id,
            "base_batch_sha256": base_sha,
            "y_batch_id": y_batch_id,
            "split": "val",
            "sample_seed": sample_seed,
            "n_samples": n,
            "n_reconstruction_samples": n,
            "geometry_id": geometry_summary["geometry_id"],
            "geometry_dir": geometry_summary["geometry_dir"],
            "neighborhood_id": f"nb_{geometry_summary['geometry_id']}_k12",
            "geometry_comparison_evaluable": geometry_status == "ok",
            "fallback_count": fallback_count,
            "fallback_fraction": fallback_fraction,
            "fallback_counts": fallback_counts,
            "fallback_fractions": fallback_fractions,
            "reliable_count": n - fallback_count,
            "reliable_fraction": 1.0 - fallback_fraction,
            "total": n,
            "extractor_id": extractor_id,
            "n_bank": 100,
            "bank_bytes": geometry_summary["bank_bytes"],
            "bank_file_bytes": geometry_summary["bank_file_bytes"],
            "index_bytes": geometry_summary["index_bytes"],
            "index_file_bytes": geometry_summary["index_file_bytes"],
            "latent_bank_path": geometry_summary["latent_bank_path"],
            "latent_index_path": geometry_summary["latent_index_path"],
            "timings": sample_timings,
        }
        sample_config = {
            "stage": "sample",
            "dataset": dataset,
            "latent_dim": dim,
            "seed": seed,
            "split_seed": 1224,
            "ae_seed": seed,
            "flow_seed": seed,
            "sample_seed": sample_seed,
            "group": group,
            "inflation": entry.get("inflation"),
            "sig2_ref": variance,
            "sig2_actual": entry.get("sig2_actual"),
            "variance": variance,
            "match_mode": match_mode,
            "alpha": alpha,
            "flow_id": flow_id,
            "flow_dir": str(Path(str(flow.get("flow_dir", ""))))
            if (
                flow := next(
                    (f for f in plan["flow_runs"] if f.get("flow_id") == flow_id),
                    {},
                )
            )
            else None,
            "flow_model_id": flow_model_ids[flow_id],
            "codec_id": f"codec_{dataset}_D{dim}_seed{seed}",
            "codec_weights_hash": f"codecsha_{dataset}_{dim}_{seed}",
            "flow_weights_hash": flow_hashes[flow_id],
            "normalization_id": f"norm_{dataset}_{dim}_{seed}",
            "split_id": f"{dataset}_split_seed1224_val0.1",
            "base_batch_id": base_id,
            "base_batch_sha256": base_sha,
            "y_batch_id": y_batch_id,
            "shared_y_sha256": shared_y_sha,
            "n_samples": n,
            "n_reconstruction_samples": n,
            "split": "val",
            "geometry_id": geometry_summary["geometry_id"],
            "geometry_dir": geometry_summary["geometry_dir"],
            "d_est": geometry_summary["d_est"],
            "d_used": geometry_summary["d_used"],
            "relative_codim": rel,
            "rounding_rule": "round",
            "geometry_status": geometry_status,
            "geometry_reason": geometry_reason,
            "geometry_comparison_evaluable": geometry_status == "ok",
            "neighborhood_id": f"nb_{geometry_summary['geometry_id']}_k12",
            "fallback_count": fallback_count,
            "fallback_fraction": fallback_fraction,
            "fallback_counts": fallback_counts,
            "fallback_fractions": fallback_fractions,
            "reliable_count": n - fallback_count,
            "reliable_fraction": 1.0 - fallback_fraction,
            "total": n,
            "extractor_id": extractor_id,
            "latent_update": "fixture",
        }
        _write_run_dir(
            sample_dir,
            run_id=sample_run_id,
            stage="sample",
            status=sample_status,
            reason=sample_reason,
            config=sample_config,
            manifest_extra=sample_manifest_extra,
            timings=sample_timings,
        )
        if write_pngs and dim == dims[0] and seed == seeds[0]:
            (sample_dir / "generated_samples.png").write_bytes(TINY_PNG)
            if group == "A":
                (sample_dir / "reconstruction_samples.png").write_bytes(TINY_PNG)
            if group in ("B", "C", "F", "E", "pca_B", "pca_D"):
                (sample_dir / "paired_samples.png").write_bytes(TINY_PNG)
        metrics = _metric_values(
            dataset=dataset,
            dim=dim,
            seed=seed,
            variance=variance,
            group=group,
            alpha=alpha,
            match_mode=match_mode,
            invert=invert,
        )
        if precision_override and group in precision_override:
            metrics["precision"] = float(precision_override[group])
        eval_id = make_full_eval_id(
            dataset=dataset,
            dim=dim,
            seed=seed,
            flow_id=flow_id,
            group=group,
            alpha=alpha if group in ("F", "E") else None,
            sample_seed=sample_seed,
            n_samples=n,
            split="val",
        )
        eval_dir = layout.evaluation_dir(dataset, dim, seed, eval_id)
        eval_manifest_extra = {
            "dataset": dataset,
            "D": dim,
            "seed": seed,
            "group": group,
            "inflation": entry.get("inflation"),
            "match_mode": match_mode,
            "sig2_ref": variance,
            "alpha": alpha,
            "split": "val",
            "flow_id": flow_id,
            "sample_run_id": sample_run_id,
            "sample_run_dir": str(sample_dir),
            "y_batch_id": y_batch_id,
            "base_batch_id": base_id,
            "base_batch_sha256": base_sha,
            "sample_seed": sample_seed,
            "n_samples": n,
            "extractor_id": extractor_id,
            "extractor_version": "1.0",
            "timings": {
                "feature_extraction_s": 0.05,
                "metrics_s": 0.02,
                "memory_s": 0.01,
                "e2e_s": 0.1,
            },
        }
        embedded_memory: dict[str, Any] | None = None
        embedded_library: dict[str, Any] | None = None
        embedded_memory_files: dict[str, str] = {}
        if memory_required:
            embedded_memory = {
                "feature_space": "frozen_extractor_penultimate_features",
                "distance_metric": "euclidean",
                "neighbor_k": 1,
                "n_train_library": 100,
                "n_heldout": 16,
                "feature_dim": 16,
                "thresholds": {
                    "quantile": 0.05,
                    "heldout_quantile_distance": 0.75,
                    "heldout_min_distance": 0.25,
                },
                "heldout": {
                    "n_samples": 16,
                    "distance_stats": {
                        "count": 16,
                        "min": 0.25,
                        "median": 1.5,
                        "mean": 1.6,
                        "max": 3.0,
                        "finite": True,
                    },
                },
                "groups": {
                    group: {
                        "n_samples": n,
                        "distance_stats": {
                            "count": n,
                            "min": 0.8,
                            "median": 2.0,
                            "mean": 2.1,
                            "max": 3.2,
                            "finite": True,
                        },
                        "memory": {
                            "threshold": 0.75,
                            "extreme_threshold": 0.25,
                            "flagged_count": 0,
                            "flagged_fraction": 0.0,
                            "case_ids": [],
                            "cases_total": 0,
                            "cases": [],
                            "total": n,
                        },
                        "ks_statistic": 0.4,
                        "median_ratio": 1.33,
                        "flagged_fraction": 0.0,
                    }
                },
                "finite": True,
                "split": "val",
                "heldout_split": "val",
                "sample_group": group,
                "files": {
                    "json": "memory.json",
                    "distances_npz": "memory_distances.npz",
                    "distance_plot": "memory_distances.png",
                    "examples_plot": "memory_examples.png",
                },
            }
            embedded_library = {
                "ok": True,
                "feature_library": {
                    "library": "feature_retrieval_library",
                    "ok": True,
                    "n_ids": 100,
                    "n_unique_ids": 100,
                    "subset_of_train": True,
                    "val_overlap": 0,
                    "test_overlap": 0,
                    "extra_ids": 0,
                    "ids_sha256": "libsha",
                    "train_ids_sha256": "libsha",
                },
                "geometry_library": {
                    "library": "geometry_latent_bank",
                    "ok": True,
                    "applicable": geometry_status == "ok",
                    "verified": geometry_status == "ok",
                    "subset_of_train": True,
                    "val_overlap": 0,
                    "test_overlap": 0,
                    "n_ids": 100,
                    "ids_sha256": "libsha",
                },
            }
            embedded_memory_files = {
                "json": str(eval_dir / "memory.json"),
                "distances_npz": str(eval_dir / "memory_distances.npz"),
                "distance_plot": str(eval_dir / "memory_distances.png"),
                "examples_plot": str(eval_dir / "memory_examples.png"),
            }
            _write_json(eval_dir / "memory.json", embedded_memory)
            _write_json(eval_dir / "library_verification.json", embedded_library)
            (eval_dir / "memory_distances.npz").write_bytes(b"fixture-npz")
            (eval_dir / "memory_distances.png").write_bytes(TINY_PNG)
            (eval_dir / "memory_examples.png").write_bytes(TINY_PNG)
        eval_metrics = {
            "stage": "evaluate",
            "dataset": dataset,
            "D": dim,
            "seed": seed,
            "group": group,
            "inflation": entry.get("inflation"),
            "match_mode": match_mode,
            "sig2_ref": variance,
            "sig2_actual": entry.get("sig2_actual"),
            "alpha": alpha,
            "split": "val",
            "sample_run_id": sample_run_id,
            "sample_run_dir": str(sample_dir),
            "flow_id": flow_id,
            "base_batch_id": base_id,
            "base_batch_sha256": base_sha,
            "y_batch_id": y_batch_id,
            "sample_seed": sample_seed,
            "n_samples": n,
            "n_reference_samples": n * 2,
            "extractor_id": extractor_id,
            "extractor_version": "1.0",
            "extractor_weights_sha256": "extractor-sha",
            "extractor_preprocessing": {"input_layout": "NCHW"},
            **metrics,
            "finite": True,
            "timings": {
                "feature_extraction_s": 0.05,
                "metrics_s": 0.02,
                "memory_s": 0.01,
                "e2e_s": 0.1,
            },
        }
        if embedded_memory is not None:
            eval_metrics["memory"] = embedded_memory
            eval_metrics["library_verification"] = embedded_library
            eval_metrics["memory_files"] = embedded_memory_files
        if key in corrupt_eval:
            eval_dir.mkdir(parents=True, exist_ok=True)
            _write_run_dir(
                eval_dir,
                run_id=eval_id,
                stage="evaluate",
                config={
                    "stage": "evaluate",
                    "dataset": dataset,
                    "latent_dim": dim,
                    "seed": seed,
                },
                manifest_extra=eval_manifest_extra,
            )
            (eval_dir / "metrics.json").write_text("{corrupt", encoding="utf-8")
        else:
            eval_status = "failed" if key in fail else "ok"
            _write_run_dir(
                eval_dir,
                run_id=eval_id,
                stage="evaluate",
                status=eval_status,
                reason="fixture evaluation failure" if eval_status == "failed" else "",
                config={
                    "stage": "evaluate",
                    "dataset": dataset,
                    "latent_dim": dim,
                    "seed": seed,
                    "group": group,
                    "split": "val",
                    "sample_run_dir": str(sample_dir),
                    "sample_run_id": sample_run_id,
                },
                manifest_extra=eval_manifest_extra,
            )
            _write_json(eval_dir / "metrics.json", eval_metrics)
        eval_entries[key] = {
            "eval_dir": eval_dir,
            "eval_id": eval_id,
            "sample_dir": sample_dir,
            "entry": entry,
            "metrics": metrics,
        }
        if (
            memory_fixture
            and dim == dims[0]
            and seed == seeds[0]
            and group == "A"
            and variance == 0.0
            and key not in corrupt_eval
        ):
            sample_id = 628
            case = {
                "sample_id": sample_id,
                "distance": 0.5,
                "nearest_train_id": 48956,
                "severity": "near",
                "threshold": 0.75,
                "extreme_threshold": 0.25,
            }
            memory_doc = {
                "feature_space": "frozen_extractor_penultimate_features",
                "distance_metric": "euclidean",
                "neighbor_k": 1,
                "n_train_library": 100,
                "n_heldout": 16,
                "feature_dim": 16,
                "thresholds": {
                    "quantile": 0.05,
                    "heldout_quantile_distance": 0.75,
                    "heldout_min_distance": 0.25,
                },
                "heldout": {
                    "n_samples": 16,
                    "distance_stats": {
                        "count": 16,
                        "min": 0.25,
                        "median": 1.5,
                        "mean": 1.6,
                        "max": 3.0,
                        "finite": True,
                    },
                },
                "groups": {
                    "A": {
                        "n_samples": n,
                        "distance_stats": {
                            "count": n,
                            "min": 0.5,
                            "median": 2.0,
                            "mean": 2.1,
                            "max": 3.2,
                            "finite": True,
                        },
                        "memory": {
                            "threshold": 0.75,
                            "extreme_threshold": 0.25,
                            "flagged_count": 1,
                            "flagged_fraction": 1.0 / float(n),
                            "case_ids": [sample_id],
                            "cases_total": 1,
                            "cases": [case],
                            "total": n,
                        },
                        "ks_statistic": 0.4,
                        "median_ratio": 1.33,
                        "flagged_fraction": 1.0 / float(n),
                    }
                },
                "finite": True,
                "split": "val",
                "heldout_split": "val",
                "sample_group": "A",
                "files": {
                    "json": "memory.json",
                    "distances_npz": "memory_distances.npz",
                    "distance_plot": "memory_distances.png",
                    "examples_plot": "memory_examples.png",
                },
            }
            _write_json(eval_dir / "memory.json", memory_doc)
            (eval_dir / "memory_examples.png").write_bytes(TINY_PNG)
            (eval_dir / "memory_distances.png").write_bytes(TINY_PNG)
            _write_json(
                eval_dir / "library_verification.json",
                {
                    "ok": True,
                    "feature_library": {
                        "library": "feature_retrieval_library",
                        "ok": True,
                        "n_ids": 100,
                        "n_unique_ids": 100,
                        "subset_of_train": True,
                        "val_overlap": 0,
                        "test_overlap": 0,
                        "extra_ids": 0,
                        "ids_sha256": "libsha",
                        "train_ids_sha256": "libsha",
                    },
                    "geometry_library": {
                        "library": "geometry_latent_bank",
                        "ok": True,
                        "applicable": geometry_status == "ok",
                        "verified": geometry_status == "ok",
                        "subset_of_train": True,
                        "val_overlap": 0,
                        "test_overlap": 0,
                        "n_ids": 100,
                        "ids_sha256": "libsha",
                    },
                },
            )
    return {
        "protocol": protocol,
        "layout": layout,
        "dims": dims,
        "seeds": seeds,
        "variances": variances,
        "alphas": alphas,
        "match_modes": match_modes,
        "geometry_summaries": geometry_summaries,
        "eval_entries": eval_entries,
    }


def _add_pilot_extra(
    output_root: Path,
    *,
    dataset: str = "mnist",
    dim: int = 4,
    seed: int = 0,
    variance: float = 0.002,
    group: str = "B",
) -> Path:
    """Write a pilot-only sample/eval pair outside the full protocol plan."""
    layout = Layout(output_root)
    flow_id = f"flow_B_{dataset}_D{dim}_seed{seed}_iid_sig2_{variance:g}"
    base_id = f"base_D{dim}_seed{seed}_n8"
    y_id = f"y_{flow_id}_{base_id}"
    artifact_id = f"group_{group}_split_val"
    sample_dir = layout.sample_dir(dataset, dim, seed, flow_id, y_id, artifact_id)
    sample_run_id = (
        f"sample_{group}_{dataset}_D{dim}_seed{seed}_sample_seed{seed}_n8_val"
    )
    sample_config = {
        "stage": "sample",
        "dataset": dataset,
        "latent_dim": dim,
        "seed": seed,
        "group": group,
        "inflation": "iid",
        "sig2_ref": variance,
        "sig2_actual": variance,
        "variance": variance,
        "match_mode": None,
        "alpha": None,
        "flow_id": flow_id,
        "flow_model_id": f"model_{flow_id}",
        "flow_weights_hash": f"flowsha_{flow_id}",
        "codec_id": f"codec_{dataset}_D{dim}_seed{seed}",
        "codec_weights_hash": f"codecsha_{dataset}_{dim}_{seed}",
        "normalization_id": f"norm_{dataset}_{dim}_{seed}",
        "split_id": f"{dataset}_split_seed1224_val0.1",
        "base_batch_id": base_id,
        "base_batch_sha256": f"basesha_{dim}_{seed}_8",
        "y_batch_id": y_id,
        "shared_y_sha256": f"ysha_{flow_id}",
        "n_samples": 8,
        "split": "val",
        "sample_seed": seed,
        "target_distribution": "iid_inflated_pilot",
    }
    sample_timings = {
        "inverse_s": 0.01,
        "score_s": 0.0,
        "update_s": 0.0,
        "decode_s": 0.01,
        "retrieval_s": 0.0,
        "local_pca_s": 0.0,
        "gradient_s": 0.0,
        "sampling_pipeline_s": 0.03,
        "e2e_s": 0.05,
    }
    _write_run_dir(
        sample_dir,
        run_id=sample_run_id,
        stage="sample",
        config=sample_config,
        manifest_extra={
            "dataset": dataset,
            "D": dim,
            "seed": seed,
            "group": group,
            "inflation": "iid",
            "match_mode": None,
            "sig2_ref": variance,
            "sig2_actual": variance,
            "alpha": None,
            "flow_id": flow_id,
            "flow_model_id": f"model_{flow_id}",
            "flow_weights_hash": f"flowsha_{flow_id}",
            "codec_id": f"codec_{dataset}_D{dim}_seed{seed}",
            "codec_weights_hash": f"codecsha_{dataset}_{dim}_{seed}",
            "normalization_id": f"norm_{dataset}_{dim}_{seed}",
            "split_id": f"{dataset}_split_seed1224_val0.1",
            "base_batch_id": base_id,
            "base_batch_sha256": f"basesha_{dim}_{seed}_8",
            "y_batch_id": y_id,
            "shared_y_sha256": f"ysha_{flow_id}",
            "split": "val",
            "sample_seed": seed,
            "n_samples": 8,
            "timings": sample_timings,
            "target_distribution": "iid_inflated_pilot",
            "best_val_nll_per_dim": 0.65,
        },
        timings=sample_timings,
    )
    eval_id = f"eval_pilot_{group}_{dataset}_D{dim}_seed{seed}_v{variance:g}_val"
    eval_dir = layout.evaluation_dir(dataset, dim, seed, eval_id)
    metrics = _metric_values(
        dataset=dataset,
        dim=dim,
        seed=seed,
        variance=variance,
        group=group,
        alpha=None,
        match_mode=None,
    )
    eval_metrics = {
        "stage": "evaluate",
        "dataset": dataset,
        "D": dim,
        "seed": seed,
        "group": group,
        "inflation": "iid",
        "match_mode": None,
        "sig2_ref": variance,
        "alpha": None,
        "split": "val",
        "sample_run_id": sample_run_id,
        "sample_run_dir": str(sample_dir),
        "flow_id": flow_id,
        "base_batch_id": base_id,
        "base_batch_sha256": f"basesha_{dim}_{seed}_8",
        "y_batch_id": y_id,
        "sample_seed": seed,
        "n_samples": 8,
        "n_reference_samples": 16,
        "extractor_id": "mnist_cnn_v1",
        "extractor_version": "1.0",
        "extractor_weights_sha256": "extractor-sha",
        "extractor_preprocessing": {"input_layout": "NCHW"},
        **metrics,
        "finite": True,
        "timings": {"feature_extraction_s": 0.01, "metrics_s": 0.01, "e2e_s": 0.05},
    }
    _write_run_dir(
        eval_dir,
        run_id=eval_id,
        stage="evaluate",
        config={
            "stage": "evaluate",
            "dataset": dataset,
            "latent_dim": dim,
            "seed": seed,
            "group": group,
            "split": "val",
            "sample_run_dir": str(sample_dir),
            "sample_run_id": sample_run_id,
        },
        manifest_extra={
            "dataset": dataset,
            "D": dim,
            "seed": seed,
            "group": group,
            "inflation": "iid",
            "match_mode": None,
            "sig2_ref": variance,
            "alpha": None,
            "split": "val",
            "flow_id": flow_id,
            "sample_run_id": sample_run_id,
            "sample_run_dir": str(sample_dir),
            "y_batch_id": y_id,
            "base_batch_id": base_id,
            "base_batch_sha256": f"basesha_{dim}_{seed}_8",
            "sample_seed": seed,
            "n_samples": 8,
            "extractor_id": "mnist_cnn_v1",
            "timings": {"feature_extraction_s": 0.01, "metrics_s": 0.01, "e2e_s": 0.05},
        },
        timings={"feature_extraction_s": 0.01, "metrics_s": 0.01, "e2e_s": 0.05},
    )
    _write_json(eval_dir / "metrics.json", eval_metrics)
    return sample_dir


class SyntheticReportTest(unittest.TestCase):
    def test_synthetic_report_tables_figures_read_only_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            output_root = base / "outputs"
            analysis_root = base / "analysis"
            sphere_dir = base / "sphere_correlated"
            sphere_dir.mkdir()
            (sphere_dir / "sentinel.txt").write_text("baseline", encoding="utf-8")
            runs = _write_synthetic_fixture(output_root)
            before = _snapshot_tree(output_root)
            before_sphere = _snapshot_tree(sphere_dir)

            from image_generation.report import generate_report

            report = generate_report(
                output_root,
                analysis_root,
                report_tag="synthetic_tag",
                datasets=["synthetic"],
                png_max_images=4,
                render_figures=False,
            )
            report_dir = analysis_root / "synthetic_tag"
            self.assertEqual(_snapshot_tree(output_root), before)
            self.assertEqual(_snapshot_tree(sphere_dir), before_sphere)
            self.assertEqual(report["report_tag"], "synthetic_tag")
            self.assertTrue((report_dir / "report.md").is_file())
            self.assertTrue((report_dir / "report.json").is_file())
            self.assertTrue((report_dir / "figures").is_dir())
            self.assertFalse((analysis_root / "sphere_correlated").exists())
            # Synthetic tables exist and preserve run traceability.
            tables = report_dir / "tables"
            for name in (
                "synthetic_runs.csv",
                "synthetic_inflation_comparison.csv",
                "synthetic_paired_recovery.csv",
                "synthetic_free_generation.csv",
                "synthetic_legacy_audit.csv",
            ):
                path = tables / name
                self.assertTrue(path.is_file(), msg=name)
                self.assertGreater(path.stat().st_size, 0, msg=name)
            with (tables / "synthetic_inflation_comparison.csv").open(
                encoding="utf-8"
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(
                {(row["suite"], row["comparison"]) for row in rows},
                {
                    ("sphere", "same_energy"),
                    ("sphere", "same_variance"),
                    ("swiss_roll", "same_energy"),
                    ("swiss_roll", "same_variance"),
                },
            )
            same_energy = next(
                row
                for row in rows
                if row["suite"] == "sphere" and row["comparison"] == "same_energy"
            )
            self.assertEqual(same_energy["run_id"], "sphere_seed0_fixture")
            self.assertEqual(same_energy["run_dir"], str(runs["sphere"]))
            self.assertAlmostEqual(
                float(same_energy["empirical_tangent_fraction_iid"]), 0.663
            )
            self.assertLess(float(same_energy["empirical_tangent_fraction_nid"]), 1e-20)
            # Figures copied deterministically and reported with source paths.
            copied = sorted(
                p.relative_to(report_dir).as_posix()
                for p in (report_dir / "figures").rglob("*.png")
            )
            self.assertTrue(any(p.endswith("inflation_energy.png") for p in copied))
            self.assertTrue(any("sphere_seed0_fixture" in p for p in copied))
            images = report["synthetic"]["images"]
            self.assertTrue(images)
            self.assertTrue(all(item["source_path"] for item in images))
            # Legacy bias and paired recovery values in markdown.
            markdown = (report_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("Swiss Roll", markdown)
            self.assertIn("0.276", markdown)
            self.assertIn("sphere_seed0_fixture", markdown)
            self.assertIn("same_energy", markdown)
            self.assertIn("same_variance", markdown)

            # Two runs produce identical numeric tables and reports.
            first = {
                path.relative_to(report_dir).as_posix(): path.read_bytes()
                for path in sorted(report_dir.rglob("*"))
                if path.is_file()
            }
            generate_report(
                output_root,
                analysis_root,
                report_tag="synthetic_tag",
                datasets=["synthetic"],
                png_max_images=4,
                render_figures=False,
            )
            second = {
                path.relative_to(report_dir).as_posix(): path.read_bytes()
                for path in sorted(report_dir.rglob("*"))
                if path.is_file()
            }
            self.assertEqual(set(first), set(second))
            for key, content in first.items():
                self.assertEqual(second[key], content, msg=key)

    def test_synthetic_csv_fallback_and_unreadable_diag_localized(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            output_root = base / "outputs"
            analysis_root = base / "analysis"
            layout = Layout(output_root)
            run_dir = layout.diagnostics_dir("sphere", "sphere_csv_fixture")
            _write_run_dir(
                run_dir,
                run_id="sphere_csv_fixture",
                stage="diagnostics",
                config={"suite": "sphere"},
                manifest_extra={"suite": "sphere", "seed": 0},
            )
            # No diagnostics.json; provide CSV fallback files instead.
            (run_dir / "inflation_comparison.csv").write_text(
                "comparison,mode,sigma2_iid,sigma2_nid,expected_energy_iid,"
                "expected_energy_nid,empirical_energy_iid,empirical_energy_nid,"
                "empirical_tangent_energy_iid,empirical_tangent_energy_nid,"
                "empirical_normal_energy_iid,empirical_normal_energy_nid,"
                "empirical_tangent_fraction_iid,empirical_tangent_fraction_nid,"
                "empirical_normal_fraction_iid,empirical_normal_fraction_nid,"
                "expected_energy_difference,empirical_energy_difference,"
                "sampling_se_combined,tolerance,within_expected_tolerance\n"
                "same_energy,matched_energy,0.01,0.03,0.03,0.03,0.03,0.03,"
                "0.02,1e-30,0.01,0.03,0.66,1e-29,0.34,1.0,0.0,0.0,0.0007,0.0035,True\n",
                encoding="utf-8",
            )
            (run_dir / "paired_recovery.csv").write_text(
                "noise_setting,noise_mode,sigma2_dir,method,recovery_error_mean,"
                "recovery_error_median,recovery_error_p90,recovery_error_max,"
                "tangent_offset_mean,tangent_offset_median,tangent_offset_p90,"
                "tangent_offset_max,normal_residual_abs_mean,normal_angle_degrees_mean,"
                "radial_error_signed_mean,radial_error_abs_mean,kth_distance_mean,"
                "reliable_fraction,kth_distance_threshold,cross_layer_affected_query_count,"
                "cross_layer_projected_count,cross_layer_affected_recovery_error_mean\n"
                "iid,iid,0.01,noisy,0.16,0.15,0.23,0.34,0.13,0.12,0.21,0.31,"
                "0.07,,,,,,,,\n",
                encoding="utf-8",
            )
            (run_dir / "free_generation.csv").write_text(
                "enabled,n_samples,distance_mean,distance_median,distance_p90,"
                "distance_max,signed_radial_mean,grid_total_variation,"
                "out_of_bounds_fraction,all_finite\n"
                "True,64,0.32,0.30,0.62,1.0,-0.09,0.37,,True\n",
                encoding="utf-8",
            )
            (run_dir / "legacy_audit.csv").write_text(
                "latent_distribution,noise_type,n_points,max_abs_point_error_vs_analytic,"
                "max_abs_unit_norm_error,noise_radial_tangent_leak_max_abs\n"
                "correlated,normal,20,0.0,1e-16,0.0\n",
                encoding="utf-8",
            )
            from image_generation.report import generate_report

            report = generate_report(
                output_root,
                analysis_root,
                report_tag="csv_tag",
                datasets=["synthetic"],
                render_figures=False,
            )
            report_dir = analysis_root / "csv_tag"
            self.assertTrue(
                any(
                    item.get("kind") == "missing_diagnostics"
                    and item.get("run_id") == "sphere_csv_fixture"
                    for item in report["failures"]
                )
            )
            synthetic = report["synthetic"]
            self.assertTrue(
                any(
                    row["suite"] == "sphere"
                    and row["comparison"] == "same_energy"
                    and row["source"] == "csv"
                    for row in synthetic["inflation_comparison"]
                )
            )
            self.assertTrue(
                any(
                    row["suite"] == "sphere"
                    and row["method"] == "noisy"
                    and row["source"] == "csv"
                    for row in synthetic["paired_recovery"]
                )
            )
            self.assertTrue(
                any(
                    row["suite"] == "sphere" and row["source"] == "csv"
                    for row in synthetic["free_generation"]
                )
            )
            self.assertTrue(
                any(
                    row["suite"] == "sphere" and row["source"] == "csv"
                    for row in synthetic["legacy_audit"]
                )
            )
            with (report_dir / "tables" / "synthetic_inflation_comparison.csv").open(
                encoding="utf-8"
            ) as handle:
                table_rows = list(csv.DictReader(handle))
            self.assertTrue(any(row["source"] == "csv" for row in table_rows))
            self.assertIn(
                "source", (report_dir / "report.md").read_text(encoding="utf-8")
            )

    def test_synthetic_missing_and_corrupt_are_localized(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            output_root = base / "outputs"
            analysis_root = base / "analysis"
            _write_synthetic_fixture(output_root, corrupt_diagnostics=True)
            from image_generation.report import generate_report

            report = generate_report(
                output_root,
                analysis_root,
                report_tag="corrupt_tag",
                datasets=["synthetic"],
                render_figures=False,
            )
            failures = report["failures"]
            self.assertTrue(failures)
            localized = [
                item
                for item in failures
                if item.get("run_id")
                in ("sphere_seed0_fixture", "sphere_seed0_fixture")
                or "sphere_seed0_fixture" in str(item.get("run_dir", ""))
            ]
            self.assertTrue(localized, msg=failures)
            self.assertTrue(
                any(
                    "diagnostics.json" in str(item.get("path", ""))
                    or "JSON" in str(item.get("reason", ""))
                    for item in localized
                ),
                msg=localized,
            )
            self.assertTrue((analysis_root / "corrupt_tag" / "report.md").is_file())


class ImageReportTablesTest(unittest.TestCase):
    def _build(
        self, **kwargs: Any
    ) -> tuple[tempfile.TemporaryDirectory, Path, Path, dict[str, Any]]:
        tmp = tempfile.TemporaryDirectory()
        base = Path(tmp.name)
        output_root = base / "outputs"
        analysis_root = base / "analysis"
        meta = _write_image_fixture(output_root, **kwargs)
        return tmp, output_root, analysis_root, meta

    def test_paired_differences_aggregates_variance_alpha_pca_and_nll_policy(self):
        tmp, output_root, analysis_root, meta = self._build()
        try:
            from image_generation.report import generate_report

            before = _snapshot_tree(output_root)
            report = generate_report(
                output_root,
                analysis_root,
                report_tag="mnist_tag",
                datasets=["mnist"],
                png_max_images=4,
                render_figures=False,
            )
            self.assertEqual(_snapshot_tree(output_root), before)
            report_dir = analysis_root / "mnist_tag"
            mnist = report["dataset_reports"]["mnist"]
            self.assertEqual(mnist["dataset"], "mnist")
            self.assertEqual(sorted(mnist["splits"]), ["val"])
            rows = mnist["rows"]
            self.assertTrue(rows)
            # All planned dimensions/seeds are present in per-seed rows.
            self.assertEqual(
                {(row["D"], row["seed"]) for row in rows},
                {(d, s) for d in meta["dims"] for s in meta["seeds"]},
            )
            self.assertTrue(any(row["source"] == "full" for row in rows))
            # Paired differences include all eight required pair names and formulas.
            paired = mnist["paired_differences"]
            self.assertEqual(
                {entry["pair"] for entry in paired},
                {"B-A", "C-B", "C-A", "D-B", "E-F", "E-D", "F-C", "F-B"},
            )
            lookup = {
                (
                    row["D"],
                    row["seed"],
                    round(float(row["variance"]), 12),
                    str(row.get("match_mode") or ""),
                    row["group"],
                    None
                    if row["group"] not in ("E", "F") or row.get("alpha") is None
                    else round(float(row["alpha"]), 12),
                ): row
                for row in rows
            }
            checked = 0
            for entry in paired:
                self.assertIn(entry["status"], ("ok",))
                row_key_left = (
                    entry["D"],
                    entry["seed"],
                    round(0.0 if entry["group_left"] == "A" else entry["variance"], 12),
                    str(entry.get("match_mode") or "")
                    if entry["group_left"] in ("D", "E", "pca_D")
                    else "",
                    entry["group_left"],
                    None
                    if entry["group_left"] not in ("E", "F")
                    or entry.get("alpha") is None
                    else round(float(entry["alpha"]), 12),
                )
                row_key_right = (
                    entry["D"],
                    entry["seed"],
                    round(
                        0.0 if entry["group_right"] == "A" else entry["variance"], 12
                    ),
                    str(entry.get("match_mode") or "")
                    if entry["group_right"] in ("D", "E", "pca_D")
                    else "",
                    entry["group_right"],
                    None
                    if entry["group_right"] not in ("E", "F")
                    or entry.get("alpha") is None
                    else round(float(entry["alpha"]), 12),
                )
                left = lookup[row_key_left]
                right = lookup[row_key_right]
                for metric in (
                    "frechet_distance",
                    "precision",
                    "recall",
                    "coverage",
                    "reconstruction_frechet_distance",
                ):
                    self.assertAlmostEqual(
                        float(entry[f"diff_{metric}"]),
                        float(left[metric]) - float(right[metric]),
                        places=9,
                        msg=f"{entry['pair']}:{metric}",
                    )
                checked += 1
            self.assertGreater(checked, 0)
            aggs = mnist["paired_aggregates"]
            b_a = next(
                entry
                for entry in aggs
                if entry["pair"] == "B-A"
                and entry["D"] == meta["dims"][0]
                and entry["variance"] == 0.001
            )
            expected_diffs = [
                float(entry["diff_frechet_distance"])
                for entry in paired
                if entry["pair"] == "B-A"
                and entry["D"] == meta["dims"][0]
                and entry["variance"] == 0.001
            ]
            self.assertEqual(b_a["n_seeds"], len(meta["seeds"]))
            self.assertAlmostEqual(
                b_a["metrics"]["frechet_distance"]["mean"],
                float(np.mean(expected_diffs)),
                places=9,
            )
            self.assertAlmostEqual(
                b_a["metrics"]["frechet_distance"]["sd"],
                float(np.std(expected_diffs, ddof=1)),
                places=9,
            )
            # Per-seed results and variance scan contain all variances.
            self.assertEqual(
                {round(float(row["variance"]), 12) for row in mnist["variance_scan"]},
                {0.0, 0.001},
            )
            self.assertTrue(
                any(
                    row["variance"] == 0.001 and row["group"] == "B"
                    for row in mnist["variance_scan"]
                )
            )
            # Alpha curves include all alphas and local PCA baselines.
            alpha_rows = mnist["alpha_curves"]
            for group in ("E", "F"):
                values = {
                    round(float(row["alpha"]), 12)
                    for row in alpha_rows
                    if row["group"] == group and row.get("alpha") is not None
                }
                self.assertEqual(values, {0.0, 0.25, 0.5, 1.0})
            groups = {row["group"] for row in alpha_rows}
            self.assertIn("pca_B", groups)
            self.assertIn("pca_D", groups)
            # PCA paired baselines include F-pca_B and E-pca_D.
            pca_pairs = {entry["pair"] for entry in mnist["pca_paired_differences"]}
            self.assertTrue({"F-pca_B", "E-pca_D"} <= pca_pairs)
            # NLL policy: target_distribution is present and cross-target ranking off.
            self.assertFalse(report["nll_policy"]["cross_target_ranking"])
            self.assertTrue(
                report["nll_policy"]["comparable_only_within_same_target_distribution"]
            )
            self.assertTrue(
                any(
                    row.get("target_distribution")
                    for row in rows
                    if row.get("source") == "full"
                )
            )
            markdown = (report_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("target_distribution", markdown)
            self.assertIn("不跨目标分布", markdown)
            # Deterministic tables exist.
            for name in (
                "image_runs.csv",
                "image_aggregates.csv",
                "paired_differences.csv",
                "paired_aggregates.csv",
                "pca_paired_differences.csv",
                "pca_paired_aggregates.csv",
                "variance_scan.csv",
                "alpha_curves.csv",
                "codec_reconstruction.csv",
                "geometry_dimensions.csv",
                "fallback_summary.csv",
                "resources.csv",
                "resource_summary.csv",
                "memory_summary.csv",
                "memory_cases.csv",
                "library_verification.csv",
            ):
                path = report_dir / "tables" / name
                self.assertTrue(path.is_file(), msg=name)
                self.assertGreater(path.stat().st_size, 0, msg=name)
        finally:
            tmp.cleanup()


class HypothesisEvaluationTest(unittest.TestCase):
    def _build_and_report(
        self,
        *,
        dataset: str = "mnist",
        synthetic_include: tuple[str, ...] = (
            "sphere",
            "swiss_roll",
            "realnvp",
            "plane",
        ),
        synthetic: bool = True,
        datasets: list[str] | None = None,
        fixture_kwargs: dict[str, Any] | None = None,
        report_tag: str = "hyp_tag",
    ) -> tuple[tempfile.TemporaryDirectory, Path, dict[str, Any], Path]:
        tmp = tempfile.TemporaryDirectory()
        base = Path(tmp.name)
        output_root = base / "outputs"
        analysis_root = base / "analysis"
        if synthetic:
            _write_synthetic_fixture(output_root, include=synthetic_include)
        _write_image_fixture(output_root, dataset=dataset, **(fixture_kwargs or {}))
        from image_generation.report import generate_report

        selected = datasets or ([dataset] + (["synthetic"] if synthetic else []))
        report = generate_report(
            output_root,
            analysis_root,
            report_tag=report_tag,
            datasets=selected,
            png_max_images=4,
            render_figures=False,
        )
        return tmp, output_root, report, analysis_root / report_tag

    def test_complete_fixture_supports_H1_to_H4_with_criteria(self):
        tmp, _root, report, report_dir = self._build_and_report()
        try:
            mnist = report["dataset_reports"]["mnist"]
            by_split = mnist["hypotheses_by_split"]
            self.assertEqual(set(by_split), {"val"})
            verdicts = {
                name: by_split["val"][name]["verdict"]
                for name in ("H1", "H2", "H3", "H4")
            }
            self.assertEqual(
                verdicts, {"H1": "支持", "H2": "支持", "H3": "支持", "H4": "支持"}
            )
            # Criteria and run evidence are present and traceable.
            for name in ("H1", "H2", "H3", "H4"):
                entry = by_split["val"][name]
                self.assertTrue(entry["criterion"])
                self.assertTrue(entry["basis"])
                self.assertTrue(entry["run_ids"])
                self.assertTrue(entry["details"])
            self.assertIn("matched_variance", by_split["val"]["H3"]["details"]["modes"])
            self.assertEqual(
                by_split["val"]["H3"]["details"]["primary_mode"], "matched_energy"
            )
            # H2 discloses three-dimension limitation, rounding, and uncertainty.
            h2 = by_split["val"]["H2"]
            self.assertIn("rounding_rule", h2["details"])
            self.assertTrue(any("ThreeNN" not in key and key for key in h2["details"]))
            self.assertIn("仅", h2["basis"])
            self.assertIn("探索", h2["basis"])
            self.assertTrue(h2["details"]["reconstruction"])
            self.assertTrue(h2["details"]["d_uncertainty"])
            # H4 reports precision matching and PCA baselines.
            h4 = by_split["val"]["H4"]
            self.assertIn("F-pca_B", h4["details"]["contrasts"])
            self.assertIn("E-pca_D", h4["details"]["contrasts"])
            self.assertIn("matched_pairs", h4["details"]["contrasts"]["F-C"])
            # Top-level hypotheses list and CSV rows exist.
            self.assertEqual(len(report["hypotheses"]), 4)
            self.assertTrue((report_dir / "tables" / "hypotheses.csv").is_file())
            markdown = (report_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("H1", markdown)
            self.assertIn("支持", markdown)
            self.assertIn("证据", markdown)
        finally:
            tmp.cleanup()

    def test_negative_fixture_marks_unsupported_not_insufficient(self):
        tmp, _root, report, _dir = self._build_and_report(
            fixture_kwargs={"invert": True},
            report_tag="neg_tag",
        )
        try:
            by_split = report["dataset_reports"]["mnist"]["hypotheses_by_split"]
            verdicts = {
                name: by_split["val"][name]["verdict"]
                for name in ("H1", "H2", "H3", "H4")
            }
            self.assertEqual(
                verdicts,
                {"H1": "不支持", "H2": "不支持", "H3": "不支持", "H4": "不支持"},
            )
            # Negative results still contain criteria and evidence.
            for entry in by_split["val"].values():
                self.assertEqual(entry["verdict"], "不支持")
                self.assertTrue(entry["basis"])
        finally:
            tmp.cleanup()

    def test_partial_seeds_and_missing_geometry_are_insufficient(self):
        tmp, _root, report, _report_dir = self._build_and_report(
            fixture_kwargs={"write_seeds": (0, 1)},
            report_tag="partial_tag",
        )
        try:
            mnist = report["dataset_reports"]["mnist"]
            self.assertEqual(mnist["splits"], ["val"])
            by_split = mnist["hypotheses_by_split"]["val"]
            for name in ("H1", "H2", "H3", "H4"):
                self.assertEqual(by_split[name]["verdict"], "证据不足", msg=name)
            self.assertTrue(report["missing"])
            self.assertTrue(
                any(
                    item.get("run_id")
                    and "seed" in str(item.get("run_id", "")).lower()
                    or "seed2" in str(item.get("run_id", ""))
                    for item in report["missing"]
                ),
                msg=str(report["missing"][:5]),
            )
            self.assertTrue(report["missing"])
        finally:
            tmp.cleanup()

        # Not-evaluable geometry keeps A-C observable but makes geometry
        # hypotheses insufficient and localizes the reason.
        tmp2, _root2, report2, _dir2 = self._build_and_report(
            fixture_kwargs={
                "geometry_status": "not_evaluable",
                "geometry_reason": "intrinsic dimension equals ambient dimension",
            },
            report_tag="noteval_tag",
        )
        try:
            mnist2 = report2["dataset_reports"]["mnist"]
            by_split2 = mnist2["hypotheses_by_split"]["val"]
            self.assertEqual(by_split2["H2"]["verdict"], "证据不足")
            self.assertEqual(by_split2["H3"]["verdict"], "证据不足")
            self.assertEqual(by_split2["H4"]["verdict"], "证据不足")
            self.assertTrue(by_split2["H1"]["verdict"] in ("支持", "不支持"))
            self.assertTrue(mnist2["not_evaluable"])
            self.assertTrue(
                any(
                    "intrinsic dimension equals ambient dimension"
                    in str(item.get("reason"))
                    for item in mnist2["not_evaluable"]
                )
            )
            self.assertTrue(
                all(
                    item.get("run_dir") or item.get("path")
                    for item in mnist2["not_evaluable"]
                )
            )
        finally:
            tmp2.cleanup()

    def test_H3_requires_both_synthetic_manifolds_and_H4_requires_near_precision(self):
        tmp, _root, report, _dir = self._build_and_report(
            synthetic_include=("sphere", "realnvp", "plane"),
            report_tag="missing_swiss_tag",
        )
        try:
            h3 = report["dataset_reports"]["mnist"]["hypotheses_by_split"]["val"]["H3"]
            self.assertEqual(h3["verdict"], "证据不足")
            self.assertTrue(report["synthetic"]["missing"] or report["missing"])
            self.assertTrue(
                any(
                    "swiss_roll" in str(item.get("run_id", ""))
                    or "swiss_roll" in str(item.get("path", ""))
                    for item in report["failures"]
                )
            )
        finally:
            tmp.cleanup()

        tmp2, _root2, report2, _dir2 = self._build_and_report(
            fixture_kwargs={"precision_override": {"F": 0.80, "E": 0.80}},
            report_tag="precision_tag",
        )
        try:
            h4 = report2["dataset_reports"]["mnist"]["hypotheses_by_split"]["val"]["H4"]
            self.assertEqual(h4["verdict"], "不支持")
            self.assertIn("precision", h4["basis"].lower())
        finally:
            tmp2.cleanup()


class ReportDisclosureAndFailureTest(unittest.TestCase):
    def test_failures_memory_library_resources_images_pilot_and_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            output_root = base / "outputs"
            analysis_root = base / "analysis"
            sphere_dir = base / "sphere_correlated"
            sphere_dir.mkdir()
            (sphere_dir / "sentinel.txt").write_text("baseline", encoding="utf-8")
            _write_synthetic_fixture(output_root)
            corrupt_key = (4, 0, "C", 0.001, "", None)
            fail_key = (4, 0, "B", 0.001, "", None)
            omit_key = (4, 1, "B", 0.001, "", None)
            meta = _write_image_fixture(
                output_root,
                corrupt_eval={corrupt_key},
                fail={fail_key},
                omit={omit_key},
                memory_fixture=True,
            )
            _add_pilot_extra(output_root)
            corrupt_eval_id = meta["eval_entries"][corrupt_key]["eval_id"]
            corrupt_eval_dir = meta["eval_entries"][corrupt_key]["eval_dir"]
            fail_eval_id = meta["eval_entries"][fail_key]["eval_id"]
            before = _snapshot_tree(output_root)
            before_sphere = _snapshot_tree(sphere_dir)
            from image_generation.report import generate_report

            report = generate_report(
                output_root,
                analysis_root,
                report_tag="disclosure_tag",
                datasets=["mnist", "synthetic"],
                png_max_images=4,
            )
            self.assertEqual(_snapshot_tree(output_root), before)
            self.assertEqual(_snapshot_tree(sphere_dir), before_sphere)
            report_dir = analysis_root / "disclosure_tag"
            failures = report["failures"]
            self.assertTrue(failures)
            # Corrupt eval metrics localized with run_id/path/reason.
            corrupt = [
                item
                for item in failures
                if item.get("kind") == "corrupt_metrics"
                and item.get("run_id") == corrupt_eval_id
            ]
            self.assertTrue(corrupt, msg=str(failures[:10]))
            self.assertEqual(corrupt[0]["path"], str(corrupt_eval_dir / "metrics.json"))
            self.assertIn("corrupt", corrupt[0]["reason"].lower())
            # Failed sample localized.
            failed = [
                item
                for item in failures
                if item.get("kind") == "failed_sample"
                and item.get("run_id") == "sample_B_mnist_D4_seed0_sample_seed0_n8_val"
            ]
            self.assertTrue(failed, msg=str(failures[:10]))
            self.assertTrue(failed[0].get("run_dir"))
            # Omitted sample localized as missing.
            missing = [
                item
                for item in report["missing"]
                if item.get("kind") == "missing_sample"
                and int(item.get("D") or 0) == 4
                and int(item.get("seed") or -1) == 1
                and item.get("group") == "B"
            ]
            self.assertTrue(missing, msg=str(report["missing"][:10]))
            self.assertTrue(missing[0].get("run_id"))
            # Failed/corrupt rows are not counted as finite successes.
            mnist = report["dataset_reports"]["mnist"]
            rows = mnist["rows"]
            corrupt_row = next(
                row for row in rows if row.get("evaluation_run_id") == corrupt_eval_id
            )
            self.assertFalse(corrupt_row["finite"])
            failed_row = next(
                row for row in rows if row.get("evaluation_run_id") == fail_eval_id
            )
            self.assertFalse(failed_row["finite"])
            self.assertEqual(failed_row["sample_status"], "failed")
            # Pilot-only outputs are included with traceable source.
            pilot_rows = [row for row in rows if row.get("source") == "pilot"]
            self.assertTrue(pilot_rows)
            pilot_row = next(
                row for row in pilot_rows if abs(float(row["variance"]) - 0.002) < 1e-12
            )
            self.assertEqual(pilot_row["dataset"], "mnist")
            self.assertEqual(pilot_row["group"], "B")
            self.assertTrue(pilot_row["finite"])
            self.assertTrue(
                any(
                    abs(float(row["variance"]) - 0.002) < 1e-12
                    for row in mnist["variance_scan"]
                )
            )
            # Memory cases and library/index verification disclosed.
            self.assertTrue(mnist["memory_summary"])
            self.assertTrue(mnist["memory_cases"])
            self.assertEqual(mnist["memory_cases"][0]["sample_id"], 628)
            self.assertEqual(mnist["memory_cases"][0]["nearest_train_id"], 48956)
            library_stages = {row.get("stage") for row in mnist["library_verification"]}
            self.assertIn("geometry", library_stages)
            self.assertIn("evaluate", library_stages)
            self.assertTrue(
                any(
                    row.get("ok")
                    for row in mnist["library_verification"]
                    if row.get("stage") == "evaluate"
                )
            )
            # Resources, retrieval timings, storage and fallback ratios disclosed.
            self.assertTrue(
                any(
                    (row.get("retrieval_s") or 0.0) > 0
                    for row in mnist["resources"]
                    if row.get("stage") == "sample"
                )
            )
            self.assertTrue(
                any(
                    (row.get("local_pca_s") or 0.0) > 0
                    for row in mnist["resources"]
                    if row.get("stage") == "sample"
                )
            )
            self.assertTrue(mnist["retrieval_storage_summary"])
            storage = mnist["retrieval_storage_summary"][0]
            self.assertGreater(float(storage["bank_bytes"]), 0.0)
            self.assertGreater(float(storage["index_bytes"]), 0.0)
            self.assertIsNotNone(storage["sample_pipeline_s_mean"])
            fallback_e = [
                row
                for row in mnist["fallback_summary"]
                if row.get("group") == "E"
                and row.get("match_mode") == "matched_energy"
                and row.get("alpha") == 1.0
            ]
            self.assertTrue(fallback_e)
            self.assertGreater(float(fallback_e[0]["fallback_fraction_mean"]), 0.0)
            self.assertGreater(float(fallback_e[0]["too_far_fraction"]), 0.0)
            self.assertGreater(int(fallback_e[0]["total_samples"]), 0)
            # Representative PNGs copied and locatable in report.md/json.
            copied = [
                image
                for image in report["images"]
                if image.get("dataset") == "mnist" and image.get("report_path")
            ]
            self.assertTrue(copied)
            self.assertTrue(
                any(image["role"] == "reconstruction_samples" for image in copied)
            )
            self.assertTrue(
                any(image["role"] == "generated_samples" for image in copied)
            )
            self.assertTrue(
                any(image["role"] == "memory_examples" for image in report["images"])
            )
            for image in copied:
                self.assertTrue((report_dir / image["report_path"]).is_file())
            markdown = (report_dir / "report.md").read_text(encoding="utf-8")
            for needle in (
                "628",
                "48956",
                "too_far",
                "bank_bytes",
                "retrieval_s_mean",
                "source",
                "library",
                "missing_sample",
                "corrupt_metrics",
            ):
                self.assertIn(needle, markdown)
            self.assertTrue(list((report_dir / "figures" / "generated").glob("*.png")))
            # Failures CSV contains the localized issue rows.
            with (report_dir / "tables" / "failures_missing.csv").open(
                encoding="utf-8"
            ) as handle:
                failure_rows = list(csv.DictReader(handle))
            self.assertTrue(
                any(
                    row["run_id"] == corrupt_eval_id
                    and row["kind"] == "corrupt_metrics"
                    and row["path"] == str(corrupt_eval_dir / "metrics.json")
                    for row in failure_rows
                )
            )


class ReportCliTest(unittest.TestCase):
    def _write_combined(self, root: Path) -> None:
        _write_synthetic_fixture(root)
        _write_image_fixture(
            root,
            dataset="mnist",
            dims=(4,),
            seeds=(0,),
            variances=(0.0, 0.001),
            alphas=(0.0, 1.0),
            match_modes=("matched_energy",),
            memory_fixture=True,
        )
        _write_image_fixture(
            root,
            dataset="cifar10",
            dims=(4,),
            seeds=(0,),
            variances=(0.0, 0.001),
            alphas=(0.0, 1.0),
            match_modes=("matched_energy",),
            memory_fixture=False,
        )
        _add_pilot_extra(root, dataset="mnist")

    def test_cli_end_to_end_outputs_determinism_and_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            output_root = base / "outputs"
            analysis_root = base / "analysis"
            sphere_dir = base / "sphere_correlated"
            sphere_dir.mkdir()
            (sphere_dir / "sentinel.txt").write_text("baseline", encoding="utf-8")
            self._write_combined(output_root)
            before = _snapshot_tree(output_root)
            before_sphere = _snapshot_tree(sphere_dir)
            args = [
                "report",
                "--output-root",
                str(output_root),
                "--analysis-root",
                str(analysis_root),
                "--datasets",
                "mnist,cifar10,synthetic",
                "--png-max-images",
                "4",
                "--report-tag",
                "cli_tag",
                "--force",
            ]
            code, stdout, stderr = run_main(args)
            self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
            self.assertIn("report cli_tag", stdout)
            self.assertIn("hypothesis", stdout)
            self.assertEqual(_snapshot_tree(output_root), before)
            self.assertEqual(_snapshot_tree(sphere_dir), before_sphere)
            report_dir = analysis_root / "cli_tag"
            for name in ("report.md", "report.json"):
                self.assertTrue((report_dir / name).is_file(), msg=name)
            report = json.loads(
                (report_dir / "report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["report_tag"], "cli_tag")
            self.assertEqual(
                report["dataset_selection"], ["mnist", "cifar10", "synthetic"]
            )
            self.assertEqual(set(report["dataset_reports"]), {"mnist", "cifar10"})
            self.assertTrue(report["synthetic"]["runs"])
            self.assertEqual(report["status"], "ok")
            markdown = (report_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("MNIST", markdown)
            self.assertIn("CIFAR10", markdown)
            self.assertIn("合成流形", markdown)
            self.assertIn("H1", markdown)
            self.assertIn("target_distribution", markdown)
            # CSV tables and PNG figures exist and are non-empty.
            tables = sorted((report_dir / "tables").glob("*.csv"))
            self.assertTrue(tables)
            for table in tables:
                self.assertGreater(table.stat().st_size, 0, msg=table.name)
            figures = sorted((report_dir / "figures").rglob("*.png"))
            self.assertTrue(figures)
            self.assertTrue(
                all(path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for path in figures)
            )
            self.assertTrue(list((report_dir / "figures" / "generated").glob("*.png")))
            # Row tables include mnist/cifar10 and explicit target distributions.
            with (report_dir / "tables" / "image_runs.csv").open(
                encoding="utf-8"
            ) as handle:
                row_table = list(csv.DictReader(handle))
            self.assertEqual(
                {row["dataset"] for row in row_table}, {"mnist", "cifar10"}
            )
            self.assertTrue(
                all(
                    row["target_distribution"]
                    for row in row_table
                    if row["finite"] == "True"
                )
            )
            self.assertFalse(report["nll_policy"]["cross_target_ranking"])
            # Two read-only runs produce identical numeric tables and files.
            first_tables = {
                path.name: path.read_bytes()
                for path in sorted((report_dir / "tables").glob("*.csv"))
            }
            first_json = (report_dir / "report.json").read_bytes()
            first_md = (report_dir / "report.md").read_bytes()
            code2, stdout2, stderr2 = run_main(args)
            self.assertEqual(code2, 0, msg=f"{stdout2}\n{stderr2}")
            self.assertEqual(_snapshot_tree(output_root), before)
            self.assertEqual(_snapshot_tree(sphere_dir), before_sphere)
            second_tables = {
                path.name: path.read_bytes()
                for path in sorted((report_dir / "tables").glob("*.csv"))
            }
            self.assertEqual(first_tables, second_tables)
            self.assertEqual((report_dir / "report.json").read_bytes(), first_json)
            self.assertEqual((report_dir / "report.md").read_bytes(), first_md)

    def test_cli_empty_root_missing_report_and_invalid_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            empty_root = base / "does_not_exist"
            analysis_root = base / "analysis"
            code, stdout, stderr = run_main(
                [
                    "report",
                    "--output-root",
                    str(empty_root),
                    "--analysis-root",
                    str(analysis_root),
                    "--report-tag",
                    "empty_tag",
                    "--datasets",
                    "mnist,cifar10,synthetic",
                ]
            )
            self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
            self.assertIn("status=missing", stdout)
            report_dir = analysis_root / "empty_tag"
            report = json.loads(
                (report_dir / "report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["status"], "missing")
            self.assertTrue(report["missing"])
            self.assertFalse(
                any(
                    report["dataset_reports"].get(name, {}).get("rows")
                    for name in ("mnist", "cifar10")
                )
            )
            markdown = (report_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("缺失", markdown)
            self.assertIn("missing", markdown)
            self.assertTrue((report_dir / "tables" / "failures_missing.csv").is_file())
            self.assertFalse(empty_root.exists())

            bad_code, _bad_out, bad_err = run_main(
                [
                    "report",
                    "--output-root",
                    str(empty_root),
                    "--analysis-root",
                    str(analysis_root),
                    "--datasets",
                    "bogus",
                ]
            )
            self.assertNotEqual(bad_code, 0)
            self.assertIn("unsupported dataset", bad_err)

    def test_cli_force_removes_stale_report_files_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            output_root = base / "outputs"
            analysis_root = base / "analysis"
            _write_synthetic_fixture(output_root)
            report_dir = analysis_root / "force_tag"
            report_dir.mkdir(parents=True)
            stale = report_dir / "stale.txt"
            stale.write_text("old", encoding="utf-8")
            other = analysis_root / "other_tag"
            other.mkdir()
            (other / "keep.txt").write_text("keep", encoding="utf-8")
            code, stdout, stderr = run_main(
                [
                    "report",
                    "--output-root",
                    str(output_root),
                    "--analysis-root",
                    str(analysis_root),
                    "--report-tag",
                    "force_tag",
                    "--datasets",
                    "synthetic",
                    "--force",
                ]
            )
            self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
            self.assertFalse(stale.exists())
            self.assertTrue((report_dir / "report.md").is_file())
            self.assertTrue((other / "keep.txt").is_file())


class ReportSpecReviewRegressionTest(unittest.TestCase):
    def _h2_paired_entries(
        self, split: str, improvements: dict[int, float]
    ) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for dim, improvement in improvements.items():
            for seed in (0, 1, 2):
                entries.append(
                    {
                        "dataset": "mnist",
                        "D": int(dim),
                        "seed": int(seed),
                        "split": split,
                        "variance": 0.001,
                        "match_mode": None,
                        "pair": "C-A",
                        "group_left": "C",
                        "group_right": "A",
                        "alpha": None,
                        "diff_frechet_distance": -float(improvement),
                        "diff_recall": 0.0,
                        "status": "ok",
                        "primary": True,
                    }
                )
        return entries

    def _h2_dataset_report(
        self,
        *,
        splits: tuple[str, ...],
        codec_reconstruction: list[dict[str, Any]],
    ) -> dict[str, Any]:
        dims = (4, 8, 16)
        seeds = (0, 1, 2)
        improvements = {4: 0.1, 8: 0.2, 16: 0.3}
        protocol = build_mnist_protocol(
            dims="4,8,16",
            seeds="0,1,2",
            variances="0,0.001",
            match_modes="matched_energy",
            alphas="0,1",
            n_samples=8,
        )
        paired: list[dict[str, Any]] = []
        for split in splits:
            paired.extend(self._h2_paired_entries(split, improvements))
        geometry_rows = [
            {
                "D": dim,
                "seed": seed,
                "status": "ok",
                "d_used": 2,
                "d_est": 2.0,
                "geometry_id": f"geo_mnist_D{dim}_seed{seed}",
                "selected": True,
                "rounding_rule": "round",
                "run_dir": f"/tmp/geo_mnist_D{dim}_seed{seed}",
            }
            for dim in dims
            for seed in seeds
        ]
        return {
            "dataset": "mnist",
            "protocol": protocol,
            "splits": list(splits),
            "paired_differences": paired,
            "pca_paired_differences": [],
            "geometry_dimensions": geometry_rows,
            "codec_reconstruction": codec_reconstruction,
        }

    def test_h2_reconstruction_rows_are_strictly_split_isolated(self) -> None:
        val_rows = [
            {
                "D": dim,
                "seed": seed,
                "split": "val",
                "psnr_db": 10.0,
                "rmse": 1.0,
                "finite": True,
            }
            for dim in (4, 8, 16)
            for seed in (0, 1, 2)
        ]
        report = self._h2_dataset_report(
            splits=("val", "test"), codec_reconstruction=val_rows
        )
        _entries, by_split = evaluate_dataset_hypotheses(report, None)
        self.assertEqual(by_split["val"]["H2"]["verdict"], "支持")
        self.assertEqual(by_split["test"]["H2"]["verdict"], "证据不足")
        test_h2 = by_split["test"]["H2"]["details"]
        self.assertEqual(test_h2["reconstruction_rows"], [])
        self.assertTrue(
            all(
                item["n"] == 0 and item["psnr_db_mean"] is None
                for item in test_h2["reconstruction"]
            )
        )

        mixed_rows = list(val_rows) + [
            {
                "D": dim,
                "seed": seed,
                "split": "test",
                "psnr_db": 30.0,
                "rmse": 0.5,
                "finite": True,
            }
            for dim in (4, 8, 16)
            for seed in (0, 1, 2)
        ]
        report_mixed = self._h2_dataset_report(
            splits=("val", "test"), codec_reconstruction=mixed_rows
        )
        _entries_mixed, by_split_mixed = evaluate_dataset_hypotheses(report_mixed, None)
        test_details = by_split_mixed["test"]["H2"]["details"]
        self.assertEqual(len(test_details["reconstruction_rows"]), 9)
        for item in test_details["reconstruction"]:
            self.assertEqual(item["n"], 3)
            self.assertAlmostEqual(item["psnr_db_mean"], 30.0)
            self.assertAlmostEqual(item["rmse_mean"], 0.5)

    def test_paired_lookup_and_not_evaluable_are_isolated_by_split(self) -> None:
        def row(split: str, group: str, variance: float) -> dict[str, Any]:
            metrics = _metric_values(
                dataset="mnist",
                dim=4,
                seed=0,
                variance=variance,
                group=group,
                alpha=None,
                match_mode=None,
            )
            return {
                "dataset": "mnist",
                "split": split,
                "D": 4,
                "seed": 0,
                "variance": variance,
                "match_mode": None,
                "group": group,
                "alpha": None,
                "source": "full",
                "finite": True,
                "sample_status": "ok",
                "evaluation_status": "ok",
                "sample_run_id": f"sample_{group}_{split}",
                "sample_run_dir": f"/tmp/{split}/{group}",
                "evaluation_run_id": f"eval_{group}_{split}",
                "evaluation_run_dir": f"/tmp/eval/{split}/{group}",
                **metrics,
            }

        mixed_rows = [
            row("val", "A", 0.0),
            row("val", "B", 0.001),
            row("val", "C", 0.001),
            row("test", "A", 0.0),
            row("test", "B", 0.001),
            row("test", "C", 0.001),
        ]
        val_skip = {
            "dataset": "mnist",
            "split": "val",
            "D": 4,
            "seed": 0,
            "variance": 0.001,
            "match_mode": None,
            "group": "B",
            "alpha": None,
            "run_id": "val_B_skip",
            "path": "/tmp/val_B",
            "reason": "val geometry not evaluable",
        }
        test_skip = {
            **val_skip,
            "split": "test",
            "group": "C",
            "run_id": "test_C_skip",
            "path": "/tmp/test_C",
            "reason": "test geometry not evaluable",
        }
        test_pairs = compute_report_paired_differences(
            mixed_rows,
            dims=[4],
            seeds=[0],
            variances=[0.0, 0.001],
            match_modes=["matched_energy"],
            alphas=[0.0],
            split="test",
            pairs=PRIMARY_PAIRS,
            not_evaluable=[val_skip],
            dataset="mnist",
        )
        by_pair = {entry["pair"]: entry for entry in test_pairs}
        self.assertEqual(by_pair["B-A"]["status"], "ok")
        self.assertEqual(by_pair["B-A"]["left"]["sample_run_id"], "sample_B_test")
        self.assertEqual(by_pair["C-B"]["status"], "ok")
        self.assertEqual(by_pair["C-A"]["status"], "ok")

        test_pairs_with_skip = compute_report_paired_differences(
            mixed_rows,
            dims=[4],
            seeds=[0],
            variances=[0.0, 0.001],
            match_modes=["matched_energy"],
            alphas=[0.0],
            split="test",
            pairs=PRIMARY_PAIRS,
            not_evaluable=[val_skip, test_skip],
            dataset="mnist",
        )
        by_pair_skip = {entry["pair"]: entry for entry in test_pairs_with_skip}
        self.assertEqual(by_pair_skip["B-A"]["status"], "ok")
        self.assertEqual(by_pair_skip["C-B"]["status"], "not_evaluable")
        self.assertIn("test geometry not evaluable", by_pair_skip["C-B"]["reason"])
        self.assertNotIn("val geometry", str(by_pair_skip["C-B"]))

    def test_report_and_summary_select_referenced_geometry_run(self) -> None:
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp) / "outputs"
            _write_image_fixture(
                output_root,
                dataset="mnist",
                dims=(4,),
                seeds=(0,),
                variances=(0.0, 0.001),
                match_modes=("matched_energy",),
                alphas=(0.0, 1.0),
                memory_fixture=False,
            )
            layout = Layout(output_root)
            referenced_id = "geo_mnist_D4_seed0"
            original_dir = layout.geometry_dir("mnist", 4, 0, referenced_id)
            unused_id = "aaa_unused_geometry"
            unused_dir = layout.geometry_dir("mnist", 4, 0, unused_id)
            shutil.copytree(original_dir, unused_dir)
            for name in ("geometry.json", "manifest.json", "config.json", "twonn.json"):
                path = unused_dir / name
                data = json.loads(path.read_text(encoding="utf-8"))
                data["geometry_id"] = unused_id
                if name == "config.json" and isinstance(data.get("config"), dict):
                    data["config"]["geometry_id"] = unused_id
                if name in ("geometry.json", "manifest.json", "twonn.json"):
                    data["d_used"] = 3
                    data["tangent_dim"] = 3
                    if name == "geometry.json":
                        data["evaluation_tangent_dim"] = 3
                path.write_text(json.dumps(data), encoding="utf-8")

            report = collect_image_dataset_report(output_root, "mnist")
            rows = [
                row
                for row in report["geometry_dimensions"]
                if row["D"] == 4 and row["seed"] == 0
            ]
            selected = [row for row in rows if row.get("selected")]
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0]["geometry_id"], referenced_id)
            self.assertEqual(selected[0]["d_used"], 2)
            self.assertEqual(selected[0]["selection_reason"], "referenced_by_runs")
            self.assertGreater(selected[0]["referenced_run_count"], 0)
            self.assertIn(referenced_id, selected[0]["referenced_geometry_ids"])
            self.assertFalse(
                any(
                    row["geometry_id"] == unused_id and row.get("selected")
                    for row in rows
                )
            )
            self.assertEqual(
                report["geometry_selection"][0]["geometry_id"], referenced_id
            )
            self.assertEqual(
                report["geometry_selection"][0]["selection_reason"],
                "referenced_by_runs",
            )

            summary = collect_full_summary(output_root, dataset="mnist", split="val")
            self.assertEqual(
                summary["geometry_selection"][0]["geometry_id"], referenced_id
            )
            self.assertEqual(
                summary["geometry_selection"][0]["selection_reason"],
                "referenced_by_runs",
            )
            selected_geometry_records = [
                record for record in summary["geometry"] if record.get("selected")
            ]
            self.assertEqual(selected_geometry_records[0]["geometry_id"], referenced_id)

    def test_report_cli_leaves_existing_cache_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            output_root = base / "outputs"
            analysis_root = base / "analysis"
            _write_synthetic_fixture(output_root)
            cache_file = output_root / "cache" / "memory" / "sentinel.json"
            cache_file.parent.mkdir(parents=True)
            cache_file.write_text('{"sentinel": true}\n', encoding="utf-8")
            before = _snapshot_tree(output_root)
            code, stdout, stderr = run_main(
                [
                    "report",
                    "--output-root",
                    str(output_root),
                    "--analysis-root",
                    str(analysis_root),
                    "--report-tag",
                    "cache_readonly_tag",
                    "--datasets",
                    "synthetic",
                ]
            )
            self.assertEqual(code, 0, msg=stdout + stderr)
            self.assertEqual(_snapshot_tree(output_root), before)
            self.assertTrue(cache_file.is_file())


if __name__ == "__main__":
    unittest.main()
