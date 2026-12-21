"""Unified numerical diagnostics for the RealNVP flow and affine plane.

Usage::

    python -m image_generation diagnose --suite realnvp|plane|all \
        --output-root ... --logs-root ... --job-tag ... --seed 0 --force \
        --device auto

Each suite runs in its own ``Layout.diagnostics_dir(suite, run_id)`` directory
through :class:`RunContext`, writing ``config.json``, ``manifest.json``,
``artifacts.json``, ``walltime.txt``, ``diagnostics.json`` and any suite
artifacts (a RealNVP checkpoint or the plane geometry ``.npz``).  A failed
numerical check records ``status="failed"`` in the manifest and returns a
non-zero exit code.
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
)
from ..common import (
    Timer,
    atomic_save_npz,
    config_hash,
    resolve_device,
)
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
            else:
                summary = _run_plane_suite(config, run_dir, device, ctx)
        ctx.add_timing("diagnose_s", timer.seconds or 0.0)
        ctx.update_manifest(
            dataset="synthetic", D=int(config["dim"]), seed=int(args.seed)
        )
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
    suites = ["realnvp", "plane"] if args.suite == "all" else [args.suite]
    exit_code = 0
    for suite in suites:
        code = _run_single_suite(suite, args, layout, device)
        if code != 0:
            exit_code = 1
    return exit_code


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "diagnose",
        help="Run RealNVP and analytic affine-plane numerical diagnostics",
    )
    parser.add_argument(
        "--suite",
        choices=("realnvp", "plane", "all"),
        default="all",
        help="diagnostic suite to run (default: all)",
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
    parser.set_defaults(handler=run_diagnose)


__all__ = ["register", "run_diagnose"]
