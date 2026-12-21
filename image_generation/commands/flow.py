"""CLI command: train a group-A latent RealNVP on frozen codec latents."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from image_generation.artifacts import (
    DEFAULT_LOGS_ROOT,
    DEFAULT_OUTPUT_ROOT,
    Layout,
    RunContext,
    verify_run,
)
from image_generation.common import format_float, resolve_device
from image_generation.flows import (
    FLOW_CHECKPOINT_FILENAME,
    FlowError,
    default_flow_id,
    flow_nll_per_dim,
    iid_val_noise_seed,
    inflate_iid_latents,
    load_codec_artifacts,
    load_flow,
    normalize_dataset_name,
    save_flow_checkpoint,
    train_flow,
)


def _is_completed_run(run_dir: Path) -> bool:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - corrupt manifest is not a completed run
        return False
    return manifest.get("status") == "ok"


def _format_problems(problems: list[dict[str, Any]]) -> str:
    rendered = []
    for problem in problems:
        kind = problem.get("kind", "problem")
        detail = (
            problem.get("path")
            or problem.get("file")
            or problem.get("artifact_id")
            or ""
        )
        rendered.append(f"{kind}:{detail}" if detail else str(kind))
    return "; ".join(rendered) if rendered else "unknown"  # pragma: no cover


def _validate_flow_id(flow_id: str) -> str:
    token = str(flow_id)
    if not token or token in {".", ".."} or "/" in token or "\\" in token:
        raise FlowError(f"invalid flow_id: {flow_id!r}")
    return token


def _resolve_inflation_request(
    inflation_value: Any, sig2_value: Any
) -> tuple[str, str, float, bool]:
    """Normalize CLI inflation/sig2 into (inflation, group, sig2, zero_alias)."""
    requested_inflation = str(inflation_value)
    if requested_inflation not in ("none", "iid"):
        raise FlowError(
            f"inflation={requested_inflation!r} is not implemented in this ticket; "
            "only inflation='none' (A) and 'iid' (B) are supported"
        )
    if requested_inflation == "none":
        if sig2_value is not None:
            value = float(sig2_value)
            if not np.isfinite(value) or value < 0.0:
                raise FlowError(
                    f"--variance/--sig2 must be finite and non-negative, got {sig2_value!r}"
                )
            if value != 0.0:
                raise FlowError(
                    "inflation='none' requires --variance/--sig2 0 or omitted; "
                    "use --inflation iid for positive variance"
                )
        return "none", "A", 0.0, False
    if sig2_value is None:
        raise FlowError("inflation='iid' requires --variance/--sig2")
    value = float(sig2_value)
    if not np.isfinite(value) or value < 0.0:
        raise FlowError(
            f"--variance/--sig2 must be finite and non-negative, got {sig2_value!r}"
        )
    if value == 0.0:
        return "none", "A", 0.0, True
    return "iid", "B", float(value), False


def _handle_train_flow(args: argparse.Namespace) -> int:
    dataset = normalize_dataset_name(args.dataset)
    latent_dim = int(args.latent_dim)
    seed = int(args.seed)
    requested_inflation = str(args.inflation)
    requested_sig2 = getattr(args, "sig2", None)
    inflation, group, sig2_ref, zero_variance_alias = _resolve_inflation_request(
        requested_inflation, requested_sig2
    )
    noise_seed_arg = getattr(args, "noise_seed", None)
    if noise_seed_arg is None:
        noise_seed_base = int(seed)
    else:
        if int(noise_seed_arg) < 0:
            raise FlowError(
                f"--noise-seed must be non-negative, got {noise_seed_arg!r}"
            )
        noise_seed_base = int(noise_seed_arg)
    noise_train_seed = noise_seed_base if inflation == "iid" else None
    noise_val_seed = iid_val_noise_seed(noise_seed_base) if inflation == "iid" else None
    output_root = Path(args.output_root)
    logs_root = Path(args.logs_root)
    layout = Layout(output_root)
    flow_id = _validate_flow_id(
        args.flow_id
        if args.flow_id is not None
        else default_flow_id(
            dataset, latent_dim, seed, inflation=inflation, sig2=sig2_ref
        )
    )
    run_dir = layout.flow_dir(dataset, latent_dim, seed, flow_id)
    run_id = flow_id
    codec_dir = (
        Path(args.codec_dir)
        if args.codec_dir is not None
        else layout.codec_dir(dataset, latent_dim, seed)
    )

    reuse_existing = zero_variance_alias or (args.skip_existing and not args.force)
    if reuse_existing and _is_completed_run(run_dir):
        report = verify_run(run_dir)
        if not report["ok"]:
            raise FlowError(
                f"existing flow run {run_dir} has invalid artifacts: "
                f"{_format_problems(report['problems'])}"
            )
        suffix = " (variance 0 reuses group A)" if zero_variance_alias else ""
        print(f"skipping existing completed flow run: {run_dir}{suffix}")
        return 0

    resolved_device = None
    codec_artifacts = None
    preload_error: Exception | None = None
    try:
        resolved_device = resolve_device(args.device)
        codec_artifacts = load_codec_artifacts(
            codec_dir,
            device=resolved_device,
            expected_dim=latent_dim,
            expected_dataset=dataset,
        )
    except Exception as exc:  # noqa: BLE001 - recorded as failed run below
        preload_error = exc

    if codec_artifacts is not None:
        seeds = {
            "split_seed": codec_artifacts.split_seed,
            "ae_seed": codec_artifacts.ae_seed,
            "flow_seed": seed,
            "val_seed": seed,
            "validation_seed": seed,
            "noise_seed": noise_seed_base,
            "noise_train_seed": noise_train_seed,
            "noise_val_seed": noise_val_seed,
            "sample_seed": seed,
            "eval_seed": seed,
        }
        lineage: dict[str, Any] = {
            "codec_id": codec_artifacts.codec_id,
            "normalization_id": codec_artifacts.normalization_id,
            "split_id": codec_artifacts.split_id,
            "codec_weights_hash": codec_artifacts.weights_hash,
        }
    else:
        seeds = {
            "split_seed": None,
            "ae_seed": None,
            "flow_seed": seed,
            "val_seed": seed,
            "validation_seed": seed,
            "noise_seed": noise_seed_base,
            "noise_train_seed": noise_train_seed,
            "noise_val_seed": noise_val_seed,
            "sample_seed": seed,
            "eval_seed": seed,
        }
        lineage = {
            "codec_id": None,
            "normalization_id": None,
            "split_id": None,
            "codec_weights_hash": None,
        }
    config: dict[str, Any] = {
        "stage": "flow",
        "dataset": dataset,
        "latent_dim": latent_dim,
        "seed": seed,
        **seeds,
        "seeds": seeds,
        "flow_id": flow_id,
        "inflation": inflation,
        "group": group,
        "requested_inflation": requested_inflation,
        "requested_sig2": requested_sig2,
        "zero_variance_alias": bool(zero_variance_alias),
        "sig2_ref": float(sig2_ref),
        "sig2_actual": float(sig2_ref) if inflation == "iid" else 0.0,
        "noise_seed": noise_seed_base,
        "noise_train_seed": noise_train_seed,
        "noise_val_seed": noise_val_seed,
        "codec_dir": str(codec_dir),
        **lineage,
        "max_steps": args.max_steps,
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "hidden_dim": int(args.hidden_dim),
        "n_layers": int(args.n_layers),
        "activation": str(args.activation),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "scale_limit": float(args.scale_limit),
        "grad_clip": args.grad_clip,
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "device": str(args.device),
        "target_distribution": (
            "normalized_train_latents"
            if inflation == "none"
            else f"iid_inflated_normalized_train_latents_sig2_{format_float(sig2_ref)}"
        ),
        "validation_metric": "val_nll_per_dim",
    }
    inputs: dict[str, Any] = {
        "codec_dir": str(codec_dir),
        "codec_weights": str(codec_dir / "codec.pt"),
        "normalization": str(codec_dir / "normalization.npz"),
        "splits": str(codec_dir / "splits.json"),
        "train_latents_normalized": str(codec_dir / "train_latents_normalized.npy"),
        "val_latents_normalized": str(codec_dir / "val_latents_normalized.npy"),
    }

    with RunContext(
        run_dir,
        stage="flow",
        run_id=run_id,
        config=config,
        inputs=inputs,
        logs_root=logs_root,
        job_tag=args.job_tag,
        worker=args.worker,
        device=resolved_device if resolved_device is not None else args.device,
        force=args.force,
    ) as ctx:
        try:
            if preload_error is not None:
                raise FlowError(
                    f"failed to load codec artifacts from {codec_dir}: "
                    f"{type(preload_error).__name__}: {preload_error}"
                ) from preload_error
            assert codec_artifacts is not None
            assert resolved_device is not None
            ctx.device = resolved_device

            train_data = codec_artifacts.normalized_latents["train"]
            val_data = codec_artifacts.normalized_latents["val"]
            if args.max_train_samples is not None:
                if int(args.max_train_samples) < 1:
                    raise FlowError(
                        f"--max-train-samples must be positive, got "
                        f"{args.max_train_samples}"
                    )
                train_data = train_data[: int(args.max_train_samples)]
            if args.max_val_samples is not None:
                if int(args.max_val_samples) < 1:
                    raise FlowError(
                        f"--max-val-samples must be positive, got "
                        f"{args.max_val_samples}"
                    )
                val_data = val_data[: int(args.max_val_samples)]

            flow_metadata: dict[str, Any] = {
                "flow_id": flow_id,
                "dataset": dataset,
                "D": latent_dim,
                "group": group,
                "inflation": inflation,
                "requested_inflation": requested_inflation,
                "requested_sig2": requested_sig2,
                "zero_variance_alias": bool(zero_variance_alias),
                "sig2_ref": float(sig2_ref),
                "sig2_actual": float(sig2_ref) if inflation == "iid" else 0.0,
                "noise_seed": noise_seed_base,
                "noise_train_seed": noise_train_seed,
                "noise_val_seed": noise_val_seed,
                "codec_id": codec_artifacts.codec_id,
                "codec_weights_hash": codec_artifacts.weights_hash,
                "normalization_id": codec_artifacts.normalization_id,
                "split_id": codec_artifacts.split_id,
                "split_seed": codec_artifacts.split_seed,
                "ae_seed": codec_artifacts.ae_seed,
                "seeds": seeds,
                "codec_dir": str(codec_dir),
                "input_shape": list(codec_artifacts.input_shape),
                "n_train": len(train_data),
                "n_val": len(val_data),
            }
            started = time.perf_counter()
            result = train_flow(
                train_data,
                val_data,
                dim=latent_dim,
                epochs=int(args.epochs),
                max_steps=args.max_steps,
                batch_size=int(args.batch_size),
                learning_rate=float(args.learning_rate),
                weight_decay=float(args.weight_decay),
                n_layers=int(args.n_layers),
                hidden_dim=int(args.hidden_dim),
                activation=str(args.activation),
                scale_limit=float(args.scale_limit),
                seed=seed,
                device=resolved_device,
                grad_clip=args.grad_clip,
                inflation=inflation,
                sig2=sig2_ref if inflation == "iid" else None,
                noise_seed=noise_seed_base,
                flow_id=flow_id,
                metadata=flow_metadata,
            )
            ctx.add_timing("train_s", result.train_seconds)

            save_started = time.perf_counter()
            checkpoint_path = save_flow_checkpoint(
                run_dir / FLOW_CHECKPOINT_FILENAME,
                result.model,
                result.metadata,
            )
            ctx.record("flow_checkpoint", checkpoint_path)
            save_seconds = float(time.perf_counter() - save_started)
            ctx.add_timing("save_s", save_seconds)

            reload_started = time.perf_counter()
            reloaded = load_flow(checkpoint_path)
            val_check_data = val_data
            if inflation == "iid":
                assert noise_val_seed is not None
                val_check_data = inflate_iid_latents(
                    val_data,
                    sig2=float(sig2_ref),
                    noise_seed=int(noise_val_seed),
                    context=f"checkpoint reload validation target {run_id}",
                )
            reloaded_val_nll = flow_nll_per_dim(
                reloaded,
                val_check_data,
                context=f"checkpoint reload verification {run_id}",
            )
            nll_diff = abs(reloaded_val_nll - result.best_val_nll_per_dim)
            weights_match = reloaded.weights_hash == result.weights_hash
            reload_ok = bool(
                weights_match and np.isfinite(nll_diff) and nll_diff <= 1e-6
            )
            reload_report = {
                "weights_hash_match": weights_match,
                "best_val_nll_per_dim": result.best_val_nll_per_dim,
                "reloaded_val_nll_per_dim": float(reloaded_val_nll),
                "abs_nll_diff": float(nll_diff),
                "tolerance": 1e-6,
                "ok": reload_ok,
            }
            if not reload_ok:
                raise FlowError(
                    f"checkpoint reload verification failed in {run_dir}: "
                    f"{reload_report}"
                )
            reload_seconds = float(time.perf_counter() - reload_started)
            ctx.add_timing("reload_check_s", reload_seconds)

            ctx.write_json_artifact(
                "flow_metadata", "flow_metadata.json", result.metadata
            )
            history_doc = {
                "flow_id": flow_id,
                "group": group,
                "inflation": inflation,
                "sig2_ref": float(sig2_ref),
                "sig2_actual": result.metadata["sig2_actual"],
                "model_id": result.metadata["model_id"],
                "history": result.history,
                "best_epoch": result.best_epoch,
                "best_val_nll_per_dim": result.best_val_nll_per_dim,
                "train_seconds": result.train_seconds,
                "steps": result.steps,
                "epochs": int(args.epochs),
                "max_steps": args.max_steps,
                "seed": seed,
                "weights_hash": result.weights_hash,
                "n_params": result.metadata["n_params"],
                "architecture": result.model.config,
            }
            ctx.write_json_artifact(
                "training_history", "training_history.json", history_doc
            )
            e2e_seconds = float(time.perf_counter() - started)
            ctx.add_timing("e2e_s", e2e_seconds)
            metrics_doc = {
                "flow_id": flow_id,
                "dataset": dataset,
                "D": latent_dim,
                "seed": seed,
                "group": group,
                "inflation": inflation,
                "requested_inflation": requested_inflation,
                "requested_sig2": requested_sig2,
                "zero_variance_alias": bool(zero_variance_alias),
                "sig2_ref": result.metadata["sig2_ref"],
                "sig2_actual": result.metadata["sig2_actual"],
                "actual_directional_variance": result.metadata[
                    "actual_directional_variance"
                ],
                "empirical_variance_per_dim": result.metadata[
                    "empirical_variance_per_dim"
                ],
                "empirical_mean_squared_perturbation": result.metadata[
                    "empirical_mean_squared_perturbation"
                ],
                "expected_mean_squared_perturbation": result.metadata[
                    "expected_mean_squared_perturbation"
                ],
                "val_empirical_mean_squared_perturbation": result.metadata[
                    "val_empirical_mean_squared_perturbation"
                ],
                "val_expected_mean_squared_perturbation": result.metadata[
                    "val_expected_mean_squared_perturbation"
                ],
                "noise_seed": result.metadata["noise_seed"],
                "noise_train_seed": result.metadata["noise_train_seed"],
                "noise_val_seed": result.metadata["noise_val_seed"],
                "noise_applied": result.metadata["noise_applied"],
                "target_distribution": result.metadata["target_distribution"],
                "val_target_distribution": result.metadata["val_target_distribution"],
                "model_id": result.metadata["model_id"],
                "training_config_hash": result.metadata["training_config_hash"],
                "codec_id": codec_artifacts.codec_id,
                "normalization_id": codec_artifacts.normalization_id,
                "split_id": codec_artifacts.split_id,
                "weights_hash": result.weights_hash,
                "n_params": result.metadata["n_params"],
                "best_epoch": result.best_epoch,
                "best_val_nll_per_dim": result.best_val_nll_per_dim,
                "final_epoch_train_nll_per_dim": result.history[-1][
                    "train_nll_per_dim"
                ],
                "final_epoch_val_nll_per_dim": result.history[-1]["val_nll_per_dim"],
                "steps": result.steps,
                "finite": True,
                "checkpoint_reload": reload_report,
                "timings": {
                    "train_s": result.train_seconds,
                    "save_s": save_seconds,
                    "reload_check_s": reload_seconds,
                    "e2e_s": e2e_seconds,
                },
                "config_hash": ctx.config_hash,
            }
            ctx.write_json_artifact("flow_metrics", "flow_metrics.json", metrics_doc)
            ctx.update_manifest(
                dataset=dataset,
                D=latent_dim,
                seed=seed,
                group=group,
                inflation=inflation,
                requested_inflation=requested_inflation,
                requested_sig2=requested_sig2,
                zero_variance_alias=bool(zero_variance_alias),
                sig2_ref=result.metadata["sig2_ref"],
                sig2_actual=result.metadata["sig2_actual"],
                actual_directional_variance=result.metadata[
                    "actual_directional_variance"
                ],
                empirical_variance_per_dim=result.metadata[
                    "empirical_variance_per_dim"
                ],
                empirical_mean_squared_perturbation=result.metadata[
                    "empirical_mean_squared_perturbation"
                ],
                expected_mean_squared_perturbation=result.metadata[
                    "expected_mean_squared_perturbation"
                ],
                noise_seed=result.metadata["noise_seed"],
                noise_train_seed=result.metadata["noise_train_seed"],
                noise_val_seed=result.metadata["noise_val_seed"],
                target_distribution=result.metadata["target_distribution"],
                model_id=result.metadata["model_id"],
                training_config_hash=result.metadata["training_config_hash"],
                checkpoint_reload=reload_report,
                flow_id=flow_id,
                codec_id=codec_artifacts.codec_id,
                normalization_id=codec_artifacts.normalization_id,
                split_id=codec_artifacts.split_id,
                codec_weights_hash=codec_artifacts.weights_hash,
                flow_weights_hash=result.weights_hash,
                weights_hash=result.weights_hash,
                n_params=result.metadata["n_params"],
                best_epoch=result.best_epoch,
                best_val_nll_per_dim=result.best_val_nll_per_dim,
                steps=result.steps,
                train_seconds=result.train_seconds,
                n_train=len(train_data),
                n_val=len(val_data),
                max_steps=args.max_steps,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                hidden_dim=int(args.hidden_dim),
                n_layers=int(args.n_layers),
                learning_rate=float(args.learning_rate),
                codec_dir=str(codec_dir),
                seeds=seeds,
            )
        except Exception as exc:
            raise RuntimeError(
                f"flow run {run_id} at {run_dir} failed: {type(exc).__name__}: {exc}"
            ) from exc

        print(
            f"flow {run_id} status=ok "
            f"weights_hash={result.weights_hash} run_dir={run_dir}"
        )
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "train-flow",
        help="Train a latent RealNVP flow on frozen normalized codec latents",
    )
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inflation", default="none")
    parser.add_argument(
        "--variance",
        "--sig2",
        dest="sig2",
        type=float,
        default=None,
        help="IID training variance sigma^2 (positive; 0 reuses group A)",
    )
    parser.add_argument("--noise-seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--activation", choices=("silu", "gelu"), default="silu")
    parser.add_argument(
        "--learning-rate", "--lr", dest="learning_rate", type=float, default=1e-3
    )
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--scale-limit", type=float, default=2.0)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--codec-dir",
        default=None,
        help="Frozen codec directory (default: Layout.codec_dir)",
    )
    parser.add_argument("--flow-id", default=None)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--logs-root", default=str(DEFAULT_LOGS_ROOT))
    parser.add_argument("--job-tag", default=None)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--device", default="auto")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--force", action="store_true")
    existing.add_argument("--skip-existing", action="store_true")
    parser.set_defaults(handler=_handle_train_flow)
