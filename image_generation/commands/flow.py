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
    STATUS_FAILED,
    STATUS_NOT_EVALUABLE,
    Layout,
    RunContext,
    verify_run,
)
from image_generation.common import format_float, resolve_device
from image_generation.denoise import (
    DenoiseError,
    estimate_generation_geometry,
    load_geometry_reference,
)
from image_generation.flows import (
    FLOW_CHECKPOINT_FILENAME,
    FlowError,
    default_flow_id,
    describe_nid_geometry,
    flow_nll_per_dim,
    iid_val_noise_seed,
    inflate_iid_latents,
    inflate_nid_latents,
    load_codec_artifacts,
    load_flow,
    normalize_dataset_name,
    normalize_match_mode,
    resolve_nid_variance,
    save_flow_checkpoint,
    train_flow,
)
from image_generation.latent_geometry import resolve_geometry_dir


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
    if requested_inflation not in ("none", "iid", "nid"):
        raise FlowError(
            f"unsupported inflation={requested_inflation!r}; "
            "only inflation='none' (A), 'iid' (B) and 'nid' (D) are supported"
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
                    "use --inflation iid or nid for positive variance"
                )
        return "none", "A", 0.0, False
    if sig2_value is None:
        raise FlowError(f"inflation={requested_inflation!r} requires --variance/--sig2")
    value = float(sig2_value)
    if not np.isfinite(value) or value < 0.0:
        raise FlowError(
            f"--variance/--sig2 must be finite and non-negative, got {sig2_value!r}"
        )
    if requested_inflation == "nid":
        if value == 0.0:
            return "none", "A", 0.0, True
        return "nid", "D", float(value), False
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
    output_root = Path(args.output_root)
    logs_root = Path(args.logs_root)
    layout = Layout(output_root)
    codec_dir = (
        Path(args.codec_dir)
        if args.codec_dir is not None
        else layout.codec_dir(dataset, latent_dim, seed)
    )
    if inflation == "nid":
        return _handle_train_nid_flow(
            args,
            dataset=dataset,
            latent_dim=latent_dim,
            seed=seed,
            sig2_ref=sig2_ref,
            requested_inflation=requested_inflation,
            requested_sig2=requested_sig2,
            noise_seed_base=noise_seed_base,
            layout=layout,
            codec_dir=codec_dir,
            output_root=output_root,
            logs_root=logs_root,
        )
    noise_train_seed = noise_seed_base if inflation == "iid" else None
    noise_val_seed = iid_val_noise_seed(noise_seed_base) if inflation == "iid" else None
    flow_id = _validate_flow_id(
        args.flow_id
        if args.flow_id is not None
        else default_flow_id(
            dataset, latent_dim, seed, inflation=inflation, sig2=sig2_ref
        )
    )
    run_dir = layout.flow_dir(dataset, latent_dim, seed, flow_id)
    run_id = flow_id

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
        "D": latent_dim,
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
                "direction_variance": result.metadata["sig2_actual"],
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
                direction_variance=result.metadata["sig2_actual"],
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


def _nid_seeds(
    codec_artifacts: Any | None,
    seed: int,
    noise_seed_base: int,
    noise_train_seed: int,
    noise_val_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if codec_artifacts is not None:
        split_seed = codec_artifacts.split_seed
        ae_seed = codec_artifacts.ae_seed
        lineage = {
            "codec_id": codec_artifacts.codec_id,
            "normalization_id": codec_artifacts.normalization_id,
            "split_id": codec_artifacts.split_id,
            "codec_weights_hash": codec_artifacts.weights_hash,
        }
    else:
        split_seed = None
        ae_seed = None
        lineage = {
            "codec_id": None,
            "normalization_id": None,
            "split_id": None,
            "codec_weights_hash": None,
        }
    seeds = {
        "split_seed": split_seed,
        "ae_seed": ae_seed,
        "flow_seed": int(seed),
        "val_seed": int(seed),
        "validation_seed": int(seed),
        "noise_seed": int(noise_seed_base),
        "noise_train_seed": int(noise_train_seed),
        "noise_val_seed": int(noise_val_seed),
        "sample_seed": int(seed),
        "eval_seed": int(seed),
    }
    return seeds, lineage


def _compact_geometry_estimate_summary(result: Any) -> dict[str, Any]:
    return {
        "geometry_id": result.geometry_id,
        "geometry_status": result.geometry_status,
        "geometry_reason": result.geometry_reason,
        "not_evaluable": bool(result.not_evaluable),
        "evaluable": bool(result.evaluable),
        "query_count": int(result.query_count),
        "tangent_dim": int(result.tangent_dim),
        "ambient_dim": int(result.ambient_dim),
        "normal_dim": int(result.normal_dim),
        "reference_k": int(result.reference_k),
        "k_values": [int(value) for value in result.k_values],
        "total": int(result.total),
        "counts": {key: int(value) for key, value in result.counts.items()},
        "fractions": {key: float(value) for key, value in result.fractions.items()},
        "reliable_count": int(result.reliable_count),
        "reliable_fraction": float(result.reliable_fraction),
        "unreliable_count": int(result.unreliable_count),
        "unreliable_fraction": float(result.unreliable_fraction),
        "timings": {key: float(value) for key, value in result.timings.items()},
    }


def _record_failed_nid_flow(
    args: argparse.Namespace,
    *,
    message: str,
    dataset: str,
    latent_dim: int,
    seed: int,
    flow_id: str,
    flow_dir: Path,
    match_mode: str,
    sig2_ref: float,
    requested_sig2: Any,
    noise_seed_base: int,
    noise_train_seed: int,
    noise_val_seed: int,
    codec_dir: Path,
    geometry_dir: Path | None,
    geometry_info: dict[str, Any] | None,
    layout: Layout,
    logs_root: Path,
) -> None:
    seeds, lineage = _nid_seeds(
        None, seed, noise_seed_base, noise_train_seed, noise_val_seed
    )
    config: dict[str, Any] = {
        "stage": "flow",
        "dataset": dataset,
        "D": latent_dim,
        "latent_dim": latent_dim,
        "seed": seed,
        **seeds,
        "seeds": seeds,
        "flow_id": flow_id,
        "inflation": "nid",
        "group": "D",
        "requested_inflation": "nid",
        "requested_sig2": requested_sig2,
        "zero_variance_alias": False,
        "match_mode": match_mode,
        "sig2_ref": float(sig2_ref),
        "sig2_actual": None,
        "noise_seed": int(noise_seed_base),
        "noise_train_seed": int(noise_train_seed),
        "noise_val_seed": int(noise_val_seed),
        "codec_dir": str(codec_dir),
        **lineage,
        "geometry_dir": None if geometry_dir is None else str(geometry_dir),
        "device": str(args.device),
        "validation_metric": "val_nll_per_dim",
    }
    if geometry_info is not None:
        config.update(geometry_info)
    with RunContext(
        flow_dir,
        stage="flow",
        run_id=flow_id,
        config=config,
        inputs={
            "codec_dir": str(codec_dir),
            "geometry_dir": "" if geometry_dir is None else str(geometry_dir),
            "failed_stage": "nid_flow_preload",
        },
        logs_root=logs_root,
        job_tag=args.job_tag,
        worker=args.worker,
        device=args.device,
        force=bool(args.force),
    ) as ctx:
        manifest_fields: dict[str, Any] = {
            "dataset": dataset,
            "D": latent_dim,
            "seed": seed,
            "group": "D",
            "inflation": "nid",
            "match_mode": match_mode,
            "sig2_ref": float(sig2_ref),
            "flow_id": flow_id,
            "codec_dir": str(codec_dir),
            "geometry_dir": "" if geometry_dir is None else str(geometry_dir),
            "seeds": seeds,
        }
        if geometry_info is not None:
            manifest_fields.update(geometry_info)
        ctx.update_manifest(**manifest_fields)
        ctx.set_status(STATUS_FAILED, reason=message, exit_code=1)
    raise RuntimeError(message)


def _handle_train_nid_flow(
    args: argparse.Namespace,
    *,
    dataset: str,
    latent_dim: int,
    seed: int,
    sig2_ref: float,
    requested_inflation: str,
    requested_sig2: Any,
    noise_seed_base: int,
    layout: Layout,
    codec_dir: Path,
    output_root: Path,
    logs_root: Path,
) -> int:
    match_mode = normalize_match_mode(getattr(args, "match_mode", None))
    noise_train_seed = int(noise_seed_base)
    noise_val_seed = int(iid_val_noise_seed(noise_seed_base))
    requested_flow_id = (
        _validate_flow_id(args.flow_id) if args.flow_id is not None else None
    )
    flow_id: str | None = requested_flow_id
    geometry_dir: Path | None = None
    reference = None
    geometry_info: dict[str, Any] | None = None
    codec_artifacts = None
    resolved_device = None
    preload_error: Exception | None = None
    try:
        resolved_device = resolve_device(args.device)
        codec_artifacts = load_codec_artifacts(
            codec_dir,
            device=resolved_device,
            expected_dim=latent_dim,
            expected_dataset=dataset,
        )
        geometry_dir_arg = getattr(args, "geometry_dir", None)
        geometry_id_arg = getattr(args, "geometry_id", None)
        if geometry_dir_arg is not None:
            geometry_dir = Path(geometry_dir_arg)
            if (
                geometry_id_arg is not None
                and str(geometry_id_arg) != geometry_dir.name
            ):
                raise FlowError(
                    f"--geometry-id={geometry_id_arg!r} does not match "
                    f"--geometry-dir={geometry_dir} (checkpoint id "
                    f"{geometry_dir.name!r})"
                )
        else:
            try:
                geometry_dir = resolve_geometry_dir(
                    layout,
                    dataset,
                    latent_dim,
                    seed,
                    codec_id=codec_artifacts.codec_id,
                    normalization_id=codec_artifacts.normalization_id,
                    split_id=codec_artifacts.split_id,
                    geometry_id=(
                        None if geometry_id_arg is None else str(geometry_id_arg)
                    ),
                )
            except (FileNotFoundError, ValueError) as exc:
                raise FlowError(
                    f"failed to resolve geometry run for NID flow "
                    f"dataset={dataset!r}, D={latent_dim}, seed={seed}, "
                    f"geometry_id={geometry_id_arg!r}: {exc}"
                ) from exc
        try:
            reference = load_geometry_reference(
                geometry_dir,
                codec_dir=codec_dir,
                dataset=dataset,
                latent_dim=latent_dim,
                expected_codec_id=codec_artifacts.codec_id,
                expected_codec_weights_hash=codec_artifacts.weights_hash,
                expected_normalization_id=codec_artifacts.normalization_id,
                expected_split_id=codec_artifacts.split_id,
            )
        except DenoiseError as exc:
            raise FlowError(
                f"failed to load geometry run {geometry_dir}: {exc}"
            ) from exc
        geometry_info = describe_nid_geometry(reference)
        if geometry_info["geometry_comparison_evaluable"]:
            sigma2_actual = resolve_nid_variance(
                sig2_ref, latent_dim, geometry_info["d_used"], match_mode
            )
            if flow_id is None:
                flow_id = default_flow_id(
                    dataset,
                    latent_dim,
                    seed,
                    inflation="nid",
                    sig2=sigma2_actual,
                )
        else:
            sigma2_actual = None
            if flow_id is None:
                token_dataset = normalize_dataset_name(dataset)
                flow_id = (
                    f"flow_D_{token_dataset}_D{latent_dim}_seed{seed}"
                    f"_nid_ref_sig2_{format_float(sig2_ref)}_{match_mode}"
                    f"_not_evaluable"
                )
    except Exception as exc:  # noqa: BLE001 - recorded as failed run below
        preload_error = exc
        sigma2_actual = None
        if flow_id is None:
            token_dataset = normalize_dataset_name(dataset)
            flow_id = (
                f"flow_D_{token_dataset}_D{latent_dim}_seed{seed}"
                f"_nid_ref_sig2_{format_float(sig2_ref)}_{match_mode}_failed"
            )
    assert flow_id is not None
    flow_id = _validate_flow_id(flow_id)
    if getattr(args, "flow_id", None) is not None and flow_id != _validate_flow_id(
        args.flow_id
    ):
        flow_id = _validate_flow_id(args.flow_id)
    flow_dir = layout.flow_dir(dataset, latent_dim, seed, flow_id)
    run_id = flow_id

    if preload_error is not None:
        message = (
            f"flow run {run_id} at {flow_dir} failed: "
            f"{type(preload_error).__name__}: {preload_error}"
        )
        _record_failed_nid_flow(
            args,
            message=message,
            dataset=dataset,
            latent_dim=latent_dim,
            seed=seed,
            flow_id=flow_id,
            flow_dir=flow_dir,
            match_mode=match_mode,
            sig2_ref=sig2_ref,
            requested_sig2=requested_sig2,
            noise_seed_base=noise_seed_base,
            noise_train_seed=noise_train_seed,
            noise_val_seed=noise_val_seed,
            codec_dir=codec_dir,
            geometry_dir=geometry_dir,
            geometry_info=geometry_info,
            layout=layout,
            logs_root=logs_root,
        )

    assert codec_artifacts is not None
    assert resolved_device is not None
    assert reference is not None
    assert geometry_info is not None
    assert geometry_dir is not None
    seeds, lineage = _nid_seeds(
        codec_artifacts,
        seed,
        noise_seed_base,
        noise_train_seed,
        noise_val_seed,
    )
    host_device = resolved_device

    if not geometry_info["geometry_comparison_evaluable"]:
        reason_text = geometry_info["geometry_reason"] or "geometry not evaluable"
        full_reason = f"geometry not evaluable: {reason_text}"
        target_distribution = (
            f"nid_not_evaluable_ref_sig2_{format_float(sig2_ref)}_match_{match_mode}"
        )
        config: dict[str, Any] = {
            "stage": "flow",
            "dataset": dataset,
            "D": latent_dim,
            "latent_dim": latent_dim,
            "seed": seed,
            **seeds,
            "seeds": seeds,
            "flow_id": flow_id,
            "inflation": "nid",
            "group": "D",
            "requested_inflation": requested_inflation,
            "requested_sig2": requested_sig2,
            "zero_variance_alias": False,
            "match_mode": match_mode,
            "sig2_ref": float(sig2_ref),
            "sig2_actual": None,
            "actual_directional_variance": None,
            "direction_variance": None,
            "noise_seed": int(noise_seed_base),
            "noise_train_seed": int(noise_train_seed),
            "noise_val_seed": int(noise_val_seed),
            "codec_dir": str(codec_dir),
            **lineage,
            "geometry_id": reference.geometry_id,
            "geometry_dir": str(geometry_dir),
            **{
                key: geometry_info[key]
                for key in (
                    "geometry_status",
                    "geometry_reason",
                    "geometry_not_evaluable",
                    "geometry_comparison_evaluable",
                    "d_est",
                    "d_used",
                    "intrinsic_dim_unused",
                    "relative_codim",
                    "tangent_dim",
                    "normal_dim",
                    "rounding_rule",
                    "reference_k",
                    "k_values",
                    "relative_tolerance",
                )
                if key in geometry_info
            },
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
            "target_distribution": target_distribution,
            "validation_metric": "val_nll_per_dim",
        }
        config.pop("intrinsic_dim_unused", None)
        config["intrinsic_dim"] = geometry_info["d_used"]
        config["d_est"] = geometry_info["d_est"]
        config["d_used"] = geometry_info["d_used"]
        inputs = {
            "codec_dir": str(codec_dir),
            "codec_weights": str(codec_dir / "codec.pt"),
            "normalization": str(codec_dir / "normalization.npz"),
            "splits": str(codec_dir / "splits.json"),
            "geometry_dir": str(geometry_dir),
            "geometry_manifest": str(geometry_dir / "manifest.json"),
            "geometry_config": str(geometry_dir / "config.json"),
            "geometry_json": str(geometry_dir / "geometry.json"),
            "geometry_thresholds": str(geometry_dir / "thresholds.json"),
            "latent_bank": str(geometry_dir / "latent_bank.npy"),
            "latent_ids": str(geometry_dir / "latent_ids.npy"),
            "latent_index": str(geometry_dir / "latent_index.pkl"),
        }
        with RunContext(
            flow_dir,
            stage="flow",
            run_id=run_id,
            config=config,
            inputs=inputs,
            logs_root=logs_root,
            job_tag=args.job_tag,
            worker=args.worker,
            device=host_device,
            force=bool(args.force),
        ) as ctx:
            ctx.device = resolved_device
            for role, path in (
                ("geometry_manifest", geometry_dir / "manifest.json"),
                ("geometry_config", geometry_dir / "config.json"),
                ("geometry_json", geometry_dir / "geometry.json"),
                ("geometry_thresholds", geometry_dir / "thresholds.json"),
                ("geometry_reliability", geometry_dir / "reliability.json"),
                ("latent_bank", geometry_dir / "latent_bank.npy"),
                ("latent_ids", geometry_dir / "latent_ids.npy"),
                ("latent_index", geometry_dir / "latent_index.pkl"),
            ):
                if path.is_file():
                    ctx.add_input(role, path=path)
            manifest_fields = {
                "dataset": dataset,
                "D": latent_dim,
                "seed": seed,
                "group": "D",
                "inflation": "nid",
                "requested_inflation": requested_inflation,
                "requested_sig2": requested_sig2,
                "zero_variance_alias": False,
                "match_mode": match_mode,
                "sig2_ref": float(sig2_ref),
                "sig2_actual": None,
                "flow_id": flow_id,
                "codec_id": codec_artifacts.codec_id,
                "normalization_id": codec_artifacts.normalization_id,
                "split_id": codec_artifacts.split_id,
                "codec_weights_hash": codec_artifacts.weights_hash,
                "codec_dir": str(codec_dir),
                "geometry_id": reference.geometry_id,
                "geometry_dir": str(geometry_dir),
                "geometry_status": geometry_info["geometry_status"],
                "geometry_reason": geometry_info["geometry_reason"],
                "geometry_comparison_evaluable": False,
                "geometry_not_evaluable": True,
                "d_est": geometry_info["d_est"],
                "d_used": geometry_info["d_used"],
                "intrinsic_dim": geometry_info["d_used"],
                "relative_codim": geometry_info["relative_codim"],
                "tangent_dim": geometry_info["tangent_dim"],
                "normal_dim": geometry_info["normal_dim"],
                "rounding_rule": geometry_info["rounding_rule"],
                "reference_k": geometry_info["reference_k"],
                "k_values": geometry_info["k_values"],
                "target_distribution": target_distribution,
                "noise_seed": int(noise_seed_base),
                "noise_train_seed": int(noise_train_seed),
                "noise_val_seed": int(noise_val_seed),
                "seeds": seeds,
                "not_evaluable": True,
            }
            ctx.write_json_artifact(
                "flow_metrics",
                "flow_metrics.json",
                {
                    "stage": "flow",
                    "dataset": dataset,
                    "D": latent_dim,
                    "seed": seed,
                    "group": "D",
                    "inflation": "nid",
                    "match_mode": match_mode,
                    "sig2_ref": float(sig2_ref),
                    "sig2_actual": None,
                    "flow_id": flow_id,
                    "status": STATUS_NOT_EVALUABLE,
                    "reason": full_reason,
                    **geometry_info,
                    "finite": True,
                    "config_hash": ctx.config_hash,
                },
            )
            ctx.update_manifest(**manifest_fields)
            ctx.set_status(STATUS_NOT_EVALUABLE, reason=full_reason, exit_code=0)
        print(
            f"flow {flow_id} status=not_evaluable reason={full_reason} "
            f"run_dir={flow_dir}"
        )
        return 0

    assert sigma2_actual is not None
    if _is_completed_run(flow_dir) and not args.force:
        report = verify_run(flow_dir)
        if not report["ok"]:
            raise FlowError(
                f"existing flow run {flow_dir} has invalid artifacts: "
                f"{_format_problems(report['problems'])}"
            )
        existing_manifest_path = flow_dir / "manifest.json"
        existing_geometry_id = None
        existing_sig2_actual = None
        try:
            existing_manifest = json.loads(
                existing_manifest_path.read_text(encoding="utf-8")
            )
            existing_geometry_id = existing_manifest.get("geometry_id")
            existing_sig2_actual = existing_manifest.get("sig2_actual")
        except Exception:  # noqa: BLE001
            existing_geometry_id = None
            existing_sig2_actual = None
        if existing_geometry_id is not None and str(existing_geometry_id) != str(
            reference.geometry_id
        ):
            raise FlowError(
                f"flow run {flow_dir} already exists for actual variance "
                f"{sigma2_actual} with geometry_id={existing_geometry_id!r}, "
                f"current geometry_id={reference.geometry_id!r}; use --force or "
                "a distinct --flow-id"
            )
        if existing_sig2_actual is not None and not np.isclose(
            float(existing_sig2_actual), float(sigma2_actual), rtol=1e-9, atol=0.0
        ):
            raise FlowError(
                f"flow run {flow_dir} already exists with sig2_actual="
                f"{existing_sig2_actual!r}, requested actual variance is "
                f"{sigma2_actual}; use --force or a distinct --flow-id"
            )
        print(
            f"skipping existing completed NID flow run (same actual variance "
            f"{format_float(sigma2_actual)}): {flow_dir}"
        )
        return 0

    target_distribution = (
        f"nid_inflated_normalized_train_latents_sig2_ref_"
        f"{format_float(sig2_ref)}_sig2_actual_{format_float(sigma2_actual)}"
        f"_d_{geometry_info['d_used']}_match_{match_mode}"
    )
    config = {
        "stage": "flow",
        "dataset": dataset,
        "D": latent_dim,
        "latent_dim": latent_dim,
        "seed": seed,
        **seeds,
        "seeds": seeds,
        "flow_id": flow_id,
        "inflation": "nid",
        "group": "D",
        "requested_inflation": requested_inflation,
        "requested_sig2": requested_sig2,
        "zero_variance_alias": False,
        "match_mode": match_mode,
        "sig2_ref": float(sig2_ref),
        "sig2_actual": float(sigma2_actual),
        "actual_directional_variance": float(sigma2_actual),
        "direction_variance": float(sigma2_actual),
        "variance": float(sig2_ref),
        "noise_seed": int(noise_seed_base),
        "noise_train_seed": int(noise_train_seed),
        "noise_val_seed": int(noise_val_seed),
        "codec_dir": str(codec_dir),
        **lineage,
        "geometry_id": reference.geometry_id,
        "geometry_dir": str(geometry_dir),
        **geometry_info,
        "intrinsic_dim": geometry_info["d_used"],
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
        "target_distribution": target_distribution,
        "validation_metric": "val_nll_per_dim",
    }
    inputs = {
        "codec_dir": str(codec_dir),
        "codec_weights": str(codec_dir / "codec.pt"),
        "normalization": str(codec_dir / "normalization.npz"),
        "splits": str(codec_dir / "splits.json"),
        "train_latents_normalized": str(codec_dir / "train_latents_normalized.npy"),
        "train_ids": str(codec_dir / "train_ids.npy"),
        "val_latents_normalized": str(codec_dir / "val_latents_normalized.npy"),
        "val_ids": str(codec_dir / "val_ids.npy"),
        "geometry_dir": str(geometry_dir),
        "geometry_manifest": str(geometry_dir / "manifest.json"),
        "geometry_config": str(geometry_dir / "config.json"),
        "geometry_json": str(geometry_dir / "geometry.json"),
        "geometry_thresholds": str(geometry_dir / "thresholds.json"),
        "geometry_reliability": str(geometry_dir / "reliability.json"),
        "latent_bank": str(geometry_dir / "latent_bank.npy"),
        "latent_ids": str(geometry_dir / "latent_ids.npy"),
        "latent_index": str(geometry_dir / "latent_index.pkl"),
    }

    with RunContext(
        flow_dir,
        stage="flow",
        run_id=run_id,
        config=config,
        inputs=inputs,
        logs_root=logs_root,
        job_tag=args.job_tag,
        worker=args.worker,
        device=resolved_device,
        force=bool(args.force),
    ) as ctx:
        try:
            ctx.device = resolved_device
            for role, path in (
                ("geometry_manifest", geometry_dir / "manifest.json"),
                ("geometry_config", geometry_dir / "config.json"),
                ("geometry_json", geometry_dir / "geometry.json"),
                ("geometry_thresholds", geometry_dir / "thresholds.json"),
                ("geometry_reliability", geometry_dir / "reliability.json"),
                ("latent_bank", geometry_dir / "latent_bank.npy"),
                ("latent_ids", geometry_dir / "latent_ids.npy"),
                ("latent_index", geometry_dir / "latent_index.pkl"),
            ):
                if path.is_file():
                    ctx.add_input(role, path=path)
            train_data = codec_artifacts.normalized_latents["train"]
            val_data = codec_artifacts.normalized_latents["val"]
            train_ids = codec_artifacts.ids["train"]
            val_ids = codec_artifacts.ids["val"]
            if args.max_train_samples is not None:
                count = int(args.max_train_samples)
                if count < 1:
                    raise FlowError(
                        f"--max-train-samples must be positive, got "
                        f"{args.max_train_samples}"
                    )
                train_data = train_data[:count]
                train_ids = train_ids[:count]
            if args.max_val_samples is not None:
                count = int(args.max_val_samples)
                if count < 1:
                    raise FlowError(
                        f"--max-val-samples must be positive, got "
                        f"{args.max_val_samples}"
                    )
                val_data = val_data[:count]
                val_ids = val_ids[:count]
            geometry_started = time.perf_counter()
            try:
                train_geometry = estimate_generation_geometry(
                    train_data,
                    reference,
                    query_ids=train_ids,
                    exclude_self=True,
                    context=f"NID train geometry {run_id}",
                )
                val_geometry = estimate_generation_geometry(
                    val_data,
                    reference,
                    context=f"NID val geometry {run_id}",
                )
            except DenoiseError as exc:
                raise FlowError(
                    f"geometry estimation failed for NID flow {run_id} using "
                    f"geometry run {geometry_dir}: {exc}"
                ) from exc
            geometry_estimate_s = float(time.perf_counter() - geometry_started)
            if not train_geometry.evaluable or not val_geometry.evaluable:
                raise FlowError(
                    f"NID training geometry not evaluable for flow {run_id}: "
                    f"{train_geometry.geometry_reason or val_geometry.geometry_reason}"
                )
            train_basis = np.ascontiguousarray(
                train_geometry.tangent_basis, dtype=np.float32
            )
            val_basis = np.ascontiguousarray(
                val_geometry.tangent_basis, dtype=np.float32
            )
            if train_basis.shape[-1] != geometry_info["d_used"]:
                raise FlowError(
                    f"training tangent basis dimension {train_basis.shape[-1]} "
                    f"does not match geometry d_used={geometry_info['d_used']} "
                    f"in flow {run_id}"
                )
            if val_basis.shape[-1] != geometry_info["d_used"]:
                raise FlowError(
                    f"validation tangent basis dimension {val_basis.shape[-1]} "
                    f"does not match geometry d_used={geometry_info['d_used']} "
                    f"in flow {run_id}"
                )
            flow_metadata: dict[str, Any] = {
                "flow_id": flow_id,
                "dataset": dataset,
                "D": latent_dim,
                "group": "D",
                "inflation": "nid",
                "requested_inflation": requested_inflation,
                "requested_sig2": requested_sig2,
                "zero_variance_alias": False,
                "match_mode": match_mode,
                "sig2_ref": float(sig2_ref),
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
                "geometry_id": reference.geometry_id,
                "geometry_dir": str(geometry_dir),
                "geometry_status": geometry_info["geometry_status"],
                "geometry_reason": geometry_info["geometry_reason"],
                "geometry_comparison_evaluable": True,
                "geometry_not_evaluable": False,
                "d_est": geometry_info["d_est"],
                "d_used": geometry_info["d_used"],
                "relative_codim": geometry_info["relative_codim"],
                "relative_codimension": geometry_info["relative_codimension"],
                "tangent_dim": geometry_info["tangent_dim"],
                "normal_dim": geometry_info["normal_dim"],
                "rounding_rule": geometry_info["rounding_rule"],
                "reference_k": geometry_info["reference_k"],
                "k_values": geometry_info["k_values"],
                "relative_tolerance": geometry_info["relative_tolerance"],
                "training_geometry": _compact_geometry_estimate_summary(train_geometry),
                "validation_geometry": _compact_geometry_estimate_summary(val_geometry),
                "train_ids_sha256": __import__(
                    "image_generation.common", fromlist=["sha256_bytes"]
                ).sha256_bytes(np.ascontiguousarray(train_ids, dtype="<i8").tobytes()),
                "val_ids_sha256": __import__(
                    "image_generation.common", fromlist=["sha256_bytes"]
                ).sha256_bytes(np.ascontiguousarray(val_ids, dtype="<i8").tobytes()),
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
                inflation="nid",
                sig2=float(sig2_ref),
                match_mode=match_mode,
                intrinsic_dim=geometry_info["d_used"],
                train_ids=train_ids,
                val_ids=val_ids,
                train_tangent_basis=train_basis,
                val_tangent_basis=val_basis,
                geometry_id=reference.geometry_id,
                noise_seed=noise_seed_base,
                flow_id=flow_id,
                metadata=flow_metadata,
            )
            ctx.add_timing("geometry_estimate_s", geometry_estimate_s)
            ctx.add_timing("train_s", result.train_seconds)
            save_started = time.perf_counter()
            checkpoint_path = save_flow_checkpoint(
                flow_dir / FLOW_CHECKPOINT_FILENAME,
                result.model,
                result.metadata,
            )
            ctx.record("flow_checkpoint", checkpoint_path)
            save_seconds = float(time.perf_counter() - save_started)
            ctx.add_timing("save_s", save_seconds)
            reload_started = time.perf_counter()
            reloaded = load_flow(checkpoint_path)
            val_check_data = inflate_nid_latents(
                val_data,
                val_basis,
                sig2=float(result.metadata["sig2_actual"]),
                noise_seed=noise_val_seed,
                context=f"NID checkpoint reload validation target {run_id}",
            )
            reloaded_val_nll = flow_nll_per_dim(
                reloaded,
                val_check_data,
                context=f"NID checkpoint reload verification {run_id}",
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
                    f"NID checkpoint reload verification failed in {flow_dir}: "
                    f"{reload_report}"
                )
            reload_seconds = float(time.perf_counter() - reload_started)
            ctx.add_timing("reload_check_s", reload_seconds)
            ctx.write_json_artifact(
                "flow_metadata", "flow_metadata.json", result.metadata
            )
            history_doc = {
                "flow_id": flow_id,
                "group": "D",
                "inflation": "nid",
                "match_mode": match_mode,
                "sig2_ref": float(sig2_ref),
                "sig2_actual": result.metadata["sig2_actual"],
                "d_est": geometry_info["d_est"],
                "d_used": geometry_info["d_used"],
                "relative_codim": geometry_info["relative_codim"],
                "geometry_id": reference.geometry_id,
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
                "group": "D",
                "inflation": "nid",
                "requested_inflation": requested_inflation,
                "requested_sig2": requested_sig2,
                "zero_variance_alias": False,
                "match_mode": match_mode,
                "sig2_ref": result.metadata["sig2_ref"],
                "sig2_actual": result.metadata["sig2_actual"],
                "actual_directional_variance": result.metadata[
                    "actual_directional_variance"
                ],
                "direction_variance": result.metadata["sig2_actual"],
                "empirical_variance_per_dim": result.metadata[
                    "empirical_variance_per_dim"
                ],
                "empirical_directional_variance": result.metadata[
                    "empirical_directional_variance"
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
                "tangent_component_max_abs": result.metadata[
                    "tangent_component_max_abs"
                ],
                "tangent_mean_squared_perturbation": result.metadata[
                    "tangent_mean_squared_perturbation"
                ],
                "val_tangent_component_max_abs": result.metadata[
                    "val_tangent_component_max_abs"
                ],
                "d_est": geometry_info["d_est"],
                "d_used": geometry_info["d_used"],
                "intrinsic_dim": geometry_info["d_used"],
                "normal_dim": geometry_info["normal_dim"],
                "relative_codim": geometry_info["relative_codim"],
                "relative_codimension": geometry_info["relative_codimension"],
                "rounding_rule": geometry_info["rounding_rule"],
                "geometry_id": reference.geometry_id,
                "geometry_dir": str(geometry_dir),
                "geometry_status": geometry_info["geometry_status"],
                "geometry_reason": geometry_info["geometry_reason"],
                "geometry_comparison_evaluable": True,
                "geometry_not_evaluable": False,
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
                    "geometry_estimate_s": geometry_estimate_s,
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
                group="D",
                inflation="nid",
                requested_inflation=requested_inflation,
                requested_sig2=requested_sig2,
                zero_variance_alias=False,
                match_mode=match_mode,
                sig2_ref=result.metadata["sig2_ref"],
                sig2_actual=result.metadata["sig2_actual"],
                actual_directional_variance=result.metadata[
                    "actual_directional_variance"
                ],
                direction_variance=result.metadata["sig2_actual"],
                empirical_variance_per_dim=result.metadata[
                    "empirical_variance_per_dim"
                ],
                empirical_directional_variance=result.metadata[
                    "empirical_directional_variance"
                ],
                empirical_mean_squared_perturbation=result.metadata[
                    "empirical_mean_squared_perturbation"
                ],
                expected_mean_squared_perturbation=result.metadata[
                    "expected_mean_squared_perturbation"
                ],
                val_empirical_mean_squared_perturbation=result.metadata[
                    "val_empirical_mean_squared_perturbation"
                ],
                val_expected_mean_squared_perturbation=result.metadata[
                    "val_expected_mean_squared_perturbation"
                ],
                tangent_component_max_abs=result.metadata["tangent_component_max_abs"],
                tangent_mean_squared_perturbation=result.metadata[
                    "tangent_mean_squared_perturbation"
                ],
                d_est=geometry_info["d_est"],
                d_used=geometry_info["d_used"],
                intrinsic_dim=geometry_info["d_used"],
                normal_dim=geometry_info["normal_dim"],
                relative_codim=geometry_info["relative_codim"],
                relative_codimension=geometry_info["relative_codimension"],
                rounding_rule=geometry_info["rounding_rule"],
                geometry_id=reference.geometry_id,
                geometry_dir=str(geometry_dir),
                geometry_status=geometry_info["geometry_status"],
                geometry_reason=geometry_info["geometry_reason"],
                geometry_comparison_evaluable=True,
                geometry_not_evaluable=False,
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
                timings={
                    "geometry_estimate_s": geometry_estimate_s,
                    "train_s": result.train_seconds,
                    "save_s": save_seconds,
                    "reload_check_s": reload_seconds,
                    "e2e_s": e2e_seconds,
                },
                training_geometry=flow_metadata["training_geometry"],
                validation_geometry=flow_metadata["validation_geometry"],
            )
        except Exception as exc:
            raise RuntimeError(
                f"flow run {run_id} at {flow_dir} failed: {type(exc).__name__}: {exc}"
            ) from exc
        print(
            f"flow {flow_id} status=ok weights_hash={result.weights_hash} "
            f"run_dir={flow_dir}"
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
        help=(
            "reference training variance sigma^2 (IID sigma^2 for B, reference "
            "isotropic sigma^2 for NID D; 0 reuses group A)"
        ),
    )
    parser.add_argument(
        "--match-mode",
        default=None,
        help=(
            "NID variance matching: matched_energy (D*sigma2_ref/(D-d_used)) "
            "or matched_variance (sigma2_ref); default matched_energy"
        ),
    )
    parser.add_argument(
        "--geometry-dir",
        default=None,
        help="Frozen geometry run directory for NID (default auto resolve)",
    )
    parser.add_argument(
        "--geometry-id",
        default=None,
        help="Geometry run id under Layout geometry root for NID",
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
