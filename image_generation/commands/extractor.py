"""CLI command: prepare the fixed MNIST/CIFAR-10 feature extractors."""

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
from image_generation.common import resolve_device
from image_generation.data import (
    DEFAULT_DATA_ROOT,
    SPLIT_SEED,
    VAL_FRACTION,
    load_dataset,
)
from image_generation.features import (
    CIFAR10_INCEPTION_EXTRACTOR_ID,
    CIFAR10_INPUT_SHAPE,
    EXTRACTOR_VERSION,
    INCEPTION_FEATURE_DIM,
    INCEPTION_FEATURES_LIST,
    INCEPTION_MODEL_NAME,
    INCEPTION_WEIGHTS_ENV,
    INCEPTION_WEIGHTS_SHA256,
    MNIST_EXTRACTOR_ID,
    MNIST_INPUT_SHAPE,
    ExtractorError,
    MNISTCNNConfig,
    cifar10_preprocessing_metadata,
    cifar10_reference_set_metadata,
    default_inception_weights_path,
    load_extractor,
    prepare_inception_extractor,
    preprocessing_metadata,
    save_extractor,
    train_mnist_extractor,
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


def _validate_extractor_id(extractor_id: str) -> str:
    token = str(extractor_id)
    if not token or token in {".", ".."} or "/" in token or "\\" in token:
        raise ExtractorError(f"invalid extractor id: {extractor_id!r}")
    return token


def _handle_prepare_cifar10_extractor(args: argparse.Namespace) -> int:
    dataset = "cifar10"
    extractor_id = _validate_extractor_id(
        args.name if args.name is not None else CIFAR10_INCEPTION_EXTRACTOR_ID
    )
    output_root = Path(args.output_root)
    logs_root = Path(args.logs_root)
    layout = Layout(output_root)
    run_dir = layout.extractor_dir(extractor_id)
    run_id = extractor_id

    if args.skip_existing and not args.force and _is_completed_run(run_dir):
        report = verify_run(run_dir)
        if not report["ok"]:
            raise ExtractorError(
                f"existing extractor run {run_dir} has invalid artifacts: "
                f"{_format_problems(report['problems'])}"
            )
        print(f"skipping existing completed extractor run: {run_dir}")
        return 0

    requested_weights = (
        str(Path(args.inception_weights).expanduser())
        if args.inception_weights is not None
        else str(default_inception_weights_path())
    )
    preprocessing = cifar10_preprocessing_metadata(CIFAR10_INPUT_SHAPE)
    reference_set = cifar10_reference_set_metadata()
    config: dict[str, Any] = {
        "stage": "extractor",
        "dataset": dataset,
        "extractor_id": extractor_id,
        "extractor_type": "inception_v3",
        "version": EXTRACTOR_VERSION,
        "model_name": INCEPTION_MODEL_NAME,
        "features_list": list(INCEPTION_FEATURES_LIST),
        "feature_dim": INCEPTION_FEATURE_DIM,
        "weights_path": requested_weights,
        "expected_weights_sha256": INCEPTION_WEIGHTS_SHA256,
        "preprocessing": preprocessing,
        "reference_set": reference_set,
        "device": str(args.device),
        "freeze_after_validation": True,
    }
    inputs: dict[str, Any] = {"weights_path": requested_weights}

    with RunContext(
        run_dir,
        stage="extractor",
        run_id=run_id,
        config=config,
        inputs=inputs,
        logs_root=logs_root,
        job_tag=args.job_tag,
        worker=args.worker,
        device=args.device,
        force=args.force,
    ) as ctx:
        try:
            started = time.perf_counter()
            resolved_device = resolve_device(args.device)
            ctx.device = resolved_device
            metadata, check = prepare_inception_extractor(
                run_dir,
                weights_path=requested_weights,
                extractor_id=extractor_id,
                device=resolved_device,
                verify_features=True,
                context=f"prepare-extractor {run_id}",
            )
            prep_seconds = float(time.perf_counter() - started)
            ctx.add_timing("prepare_s", prep_seconds)
            meta_path = run_dir / "meta.json"
            ctx.record("extractor_meta", meta_path)
            ctx.add_input(
                "inception_weights",
                path=metadata["weights_path"],
                sha256=metadata["weights_sha256"],
            )
            metrics_doc = {
                "stage": "extractor",
                "extractor_id": extractor_id,
                "extractor_type": metadata["extractor_type"],
                "version": EXTRACTOR_VERSION,
                "dataset": dataset,
                "model_name": metadata["model_name"],
                "features_list": metadata["features_list"],
                "feature_dim": int(metadata["feature_dim"]),
                "input_shape": metadata["input_shape"],
                "weights_path": metadata["weights_path"],
                "weights_sha256": metadata["weights_sha256"],
                "library": metadata["library"],
                "preprocessing": metadata["preprocessing"],
                "reference_set": metadata["reference_set"],
                "check": check,
                "finite": True,
                "frozen": True,
                "eval_mode": True,
                "timings": {"prepare_s": prep_seconds},
                "config_hash": ctx.config_hash,
            }
            ctx.write_json_artifact("extractor_metrics", "metrics.json", metrics_doc)
            ctx.update_manifest(
                dataset=dataset,
                extractor_id=extractor_id,
                extractor_type="inception_v3",
                version=EXTRACTOR_VERSION,
                weights_path=metadata["weights_path"],
                weights_sha256=metadata["weights_sha256"],
                feature_dim=int(metadata["feature_dim"]),
                finite=True,
                frozen=True,
                check_ok=bool(check["ok"]),
            )
        except Exception as exc:
            raise RuntimeError(
                f"extractor run {run_id} at {run_dir} failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        print(
            f"extractor {run_id} status=ok "
            f"feature_dim={metrics_doc['feature_dim']} run_dir={run_dir}"
        )
    return 0


def _handle_prepare_extractor(args: argparse.Namespace) -> int:
    dataset = str(args.dataset).lower()
    if dataset in {"cifar10", "cifar-10"}:
        return _handle_prepare_cifar10_extractor(args)
    if dataset != "mnist":
        raise ExtractorError(f"unsupported dataset for extractor: {args.dataset!r}")
    extractor_id = _validate_extractor_id(
        args.name if args.name is not None else MNIST_EXTRACTOR_ID
    )
    output_root = Path(args.output_root)
    logs_root = Path(args.logs_root)
    layout = Layout(output_root)
    run_dir = layout.extractor_dir(extractor_id)
    run_id = extractor_id

    if args.skip_existing and not args.force and _is_completed_run(run_dir):
        report = verify_run(run_dir)
        if not report["ok"]:
            raise ExtractorError(
                f"existing extractor run {run_dir} has invalid artifacts: "
                f"{_format_problems(report['problems'])}"
            )
        print(f"skipping existing completed extractor run: {run_dir}")
        return 0

    preprocessing = preprocessing_metadata(MNIST_INPUT_SHAPE)
    config: dict[str, Any] = {
        "stage": "extractor",
        "dataset": dataset,
        "extractor_id": extractor_id,
        "version": EXTRACTOR_VERSION,
        "seed": int(args.seed),
        "split_seed": int(args.split_seed),
        "val_fraction": float(args.val_fraction),
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "max_test_samples": args.max_test_samples,
        "data_root": str(args.data_root),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "device": str(args.device),
        "preprocessing": preprocessing,
        "validation_metric": "val_accuracy_then_val_loss",
        "freeze_after_training": True,
    }
    inputs: dict[str, Any] = {
        "data_root": str(args.data_root),
        "split_seed": int(args.split_seed),
    }

    with RunContext(
        run_dir,
        stage="extractor",
        run_id=run_id,
        config=config,
        inputs=inputs,
        logs_root=logs_root,
        job_tag=args.job_tag,
        worker=args.worker,
        device=args.device,
        force=args.force,
    ) as ctx:
        try:
            handler_started = time.perf_counter()
            resolved_device = resolve_device(args.device)
            ctx.device = resolved_device
            splits = load_dataset(
                dataset,
                data_root=args.data_root,
                split_seed=args.split_seed,
                val_fraction=args.val_fraction,
                max_train_samples=args.max_train_samples,
                max_val_samples=args.max_val_samples,
                max_test_samples=args.max_test_samples,
            )
            result = train_mnist_extractor(
                splits.train.images,
                splits.train.labels,
                splits.val.images,
                splits.val.labels,
                test_images=splits.test.images,
                test_labels=splits.test.labels,
                config=MNISTCNNConfig(),
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                learning_rate=float(args.learning_rate),
                weight_decay=float(args.weight_decay),
                seed=int(args.seed),
                device=resolved_device,
                extractor_id=extractor_id,
                split_id=splits.split_id,
            )
            ctx.add_timing("train_s", result.train_seconds)

            save_started = time.perf_counter()
            metadata = save_extractor(run_dir, result.model, result.metadata)
            weights_path = run_dir / "weights.pt"
            meta_path = run_dir / "meta.json"
            ctx.record("extractor_weights", weights_path)
            ctx.record("extractor_meta", meta_path)
            save_seconds = float(time.perf_counter() - save_started)
            ctx.add_timing("save_s", save_seconds)

            reload_started = time.perf_counter()
            loaded = load_extractor(
                run_dir,
                device=resolved_device,
                expected_extractor_id=extractor_id,
                expected_dataset=dataset,
            )
            check_images = splits.val.images[: min(8, len(splits.val.images))]
            checked_features = loaded.extract(
                check_images,
                batch_size=int(args.batch_size),
                context=f"reload check {run_id}",
            )
            features_finite = bool(np.all(np.isfinite(checked_features)))
            weights_hash_match = (
                loaded.weights_hash == metadata["weights_hash"]
                and loaded.weights_hash == result.metadata["weights_hash"]
            )
            sha_match = loaded.weights_sha256 == metadata["weights_sha256"]
            reload_ok = bool(
                weights_hash_match
                and sha_match
                and features_finite
                and checked_features.shape
                == (len(check_images), loaded.config.feature_dim)
            )
            reload_report = {
                "weights_hash_match": bool(weights_hash_match),
                "weights_sha256_match": bool(sha_match),
                "features_finite": features_finite,
                "n_check_samples": len(check_images),
                "feature_shape": [int(dim) for dim in checked_features.shape],
                "ok": reload_ok,
            }
            if not reload_ok:
                raise ExtractorError(
                    f"extractor reload verification failed in {run_dir}: {reload_report}"
                )
            reload_seconds = float(time.perf_counter() - reload_started)
            ctx.add_timing("reload_check_s", reload_seconds)

            history_doc = {
                "extractor_id": extractor_id,
                "version": EXTRACTOR_VERSION,
                "history": result.history,
                "best_epoch": int(result.best_epoch),
                "best_val_accuracy": float(result.best_val_accuracy),
                "best_val_loss": float(result.best_val_loss),
                "test_accuracy": result.test_accuracy,
                "test_loss": result.test_loss,
                "train_seconds": float(result.train_seconds),
                "weights_hash": metadata["weights_hash"],
                "architecture": metadata["architecture"],
                "split_id": splits.split_id,
                "epochs": int(args.epochs),
                "seed": int(args.seed),
            }
            ctx.write_json_artifact(
                "training_history", "training_history.json", history_doc
            )
            e2e_seconds = float(time.perf_counter() - handler_started)
            ctx.add_timing("e2e_s", e2e_seconds)
            metrics_doc = {
                "extractor_id": extractor_id,
                "version": EXTRACTOR_VERSION,
                "dataset": dataset,
                "split_id": splits.split_id,
                "weights_hash": metadata["weights_hash"],
                "weights_sha256": metadata["weights_sha256"],
                "architecture": metadata["architecture"],
                "preprocessing": metadata["preprocessing"],
                "best_epoch": int(result.best_epoch),
                "best_val_accuracy": float(result.best_val_accuracy),
                "best_val_loss": float(result.best_val_loss),
                "val_accuracy": float(result.metadata["val_accuracy"]),
                "val_loss": float(result.metadata["val_loss"]),
                "test_accuracy": result.test_accuracy,
                "test_loss": result.test_loss,
                "n_train": len(splits.train.images),
                "n_val": len(splits.val.images),
                "n_test": len(splits.test.images),
                "finite": True,
                "frozen": True,
                "eval_mode": not result.model.training,
                "checkpoint_reload": reload_report,
                "timings": {
                    "train_s": float(result.train_seconds),
                    "save_s": save_seconds,
                    "reload_check_s": reload_seconds,
                    "e2e_s": e2e_seconds,
                },
                "config_hash": ctx.config_hash,
            }
            ctx.write_json_artifact("extractor_metrics", "metrics.json", metrics_doc)
            ctx.update_manifest(
                dataset=dataset,
                seed=int(args.seed),
                extractor_id=extractor_id,
                split_id=splits.split_id,
                model_id=extractor_id,
                weights_hash=metadata["weights_hash"],
                weights_sha256=metadata["weights_sha256"],
                feature_dim=int(metadata["feature_dim"]),
                version=EXTRACTOR_VERSION,
                best_epoch=int(result.best_epoch),
                best_val_accuracy=float(result.best_val_accuracy),
                best_val_loss=float(result.best_val_loss),
                val_accuracy=float(result.metadata["val_accuracy"]),
                test_accuracy=result.test_accuracy,
                test_loss=result.test_loss,
                n_train=len(splits.train.images),
                n_val=len(splits.val.images),
                n_test=len(splits.test.images),
                finite=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"extractor run {run_id} at {run_dir} failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        print(
            f"extractor {run_id} status=ok "
            f"val_accuracy={metrics_doc['val_accuracy']:.4f} run_dir={run_dir}"
        )
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "prepare-extractor",
        help=(
            "Train/freeze the MNIST CNN extractor or validate/write CIFAR-10 "
            "Inception extractor metadata"
        ),
    )
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument(
        "--name",
        "--extractor-id",
        dest="name",
        default=None,
        help=(
            f"extractor id (default: {MNIST_EXTRACTOR_ID} for mnist, "
            f"{CIFAR10_INCEPTION_EXTRACTOR_ID} for cifar10)"
        ),
    )
    parser.add_argument(
        "--inception-weights",
        default=None,
        help=(
            "Local torch-fidelity InceptionV3 weights path for cifar10 "
            f"(default: env {INCEPTION_WEIGHTS_ENV or 'IMAGE_GENERATION_INCEPTION_WEIGHTS'} "
            "or local cache path)"
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--logs-root", default=str(DEFAULT_LOGS_ROOT))
    parser.add_argument("--job-tag", default=None)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--device", default="auto")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--force", action="store_true")
    existing.add_argument("--skip-existing", action="store_true")
    parser.set_defaults(handler=_handle_prepare_extractor)
