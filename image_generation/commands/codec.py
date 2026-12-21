"""CLI command: train (or reuse) a frozen deterministic image-autoencoder codec."""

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
from image_generation.codec import (
    AutoencoderConfig,
    CodecError,
    check_normalization,
    compute_normalization,
    decode_latents,
    encode_images,
    load_codec,
    load_normalization,
    reconstruction_metrics,
    save_codec,
    save_normalization,
    save_reconstruction_pairs,
    train_autoencoder,
)
from image_generation.common import (
    atomic_save_npy,
    atomic_write_bytes,
    resolve_device,
)
from image_generation.data import (
    DEFAULT_DATA_ROOT,
    SPLIT_SEED,
    VAL_FRACTION,
    load_dataset,
)

SPLIT_NAMES = ("train", "val", "test")


def _parse_hidden_dims(text: str) -> tuple[int, ...]:
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    if not parts:
        raise CodecError("--hidden-dims must contain at least one positive integer")
    dims: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise CodecError(
                f"invalid --hidden-dims entry {part!r}; expected comma-separated ints"
            ) from exc
        if value < 1:
            raise CodecError(f"--hidden-dims entries must be positive, got {value}")
        dims.append(value)
    return tuple(dims)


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


def _handle_train_codec(args: argparse.Namespace) -> int:
    hidden_dims = _parse_hidden_dims(args.hidden_dims)
    dataset_name = str(args.dataset).lower()
    if dataset_name == "cifar-10":
        dataset_name = "cifar10"
    output_root = Path(args.output_root)
    logs_root = Path(args.logs_root)
    layout = Layout(output_root)
    run_dir = layout.codec_dir(dataset_name, args.latent_dim, args.seed)
    run_id = f"codec_{dataset_name}_D{args.latent_dim}_seed{args.seed}"
    load_path_text = str(args.load_codec) if args.load_codec else None

    if args.skip_existing and not args.force and _is_completed_run(run_dir):
        report = verify_run(run_dir)
        if not report["ok"]:
            raise CodecError(
                f"existing codec run {run_dir} has invalid artifacts: "
                f"{_format_problems(report['problems'])}"
            )
        print(f"skipping existing completed codec run: {run_dir}")
        return 0

    if load_path_text is not None:
        source = Path(load_path_text)
        source_dir = source if source.is_dir() else source.parent
        if source_dir.resolve() == run_dir.resolve():
            raise CodecError(
                f"--load-codec source {source} resolves to output run directory "
                f"{run_dir}; choose a different --output-root"
            )

    config: dict[str, Any] = {
        "stage": "codec",
        "dataset": dataset_name,
        "latent_dim": int(args.latent_dim),
        "seed": int(args.seed),
        "split_seed": int(args.split_seed),
        "ae_seed": int(args.seed),
        "flow_seed": int(args.seed),
        "noise_seed": int(args.seed),
        "sample_seed": int(args.seed),
        "eval_seed": int(args.seed),
        "val_fraction": float(args.val_fraction),
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "max_test_samples": args.max_test_samples,
        "data_root": str(args.data_root),
        "hidden_dims": [int(dim) for dim in hidden_dims],
        "activation": str(args.activation),
        "output_activation": str(args.output_activation),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "device": str(args.device),
        "load_codec": load_path_text,
        "reconstruction_pairs": 16,
        "preprocessing": "uint8 / 255 -> float32 in [0, 1], NCHW",
    }
    inputs: dict[str, Any] = {
        "data_root": str(args.data_root),
        "split_seed": int(args.split_seed),
    }

    with RunContext(
        run_dir,
        stage="codec",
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
            resolved_device = resolve_device(args.device)
            ctx.device = resolved_device

            splits = load_dataset(
                dataset_name,
                data_root=args.data_root,
                split_seed=args.split_seed,
                val_fraction=args.val_fraction,
                max_train_samples=args.max_train_samples,
                max_val_samples=args.max_val_samples,
                max_test_samples=args.max_test_samples,
            )

            loaded_normalization = None
            source_weights = None
            if load_path_text is not None:
                source = Path(load_path_text)
                source_weights = source / "codec.pt" if source.is_dir() else source
                source_dir = source_weights.parent
                ctx.add_input("source_codec", path=source_weights)
                loaded = load_codec(source_weights, device=resolved_device)
                if loaded.config.latent_dim != int(args.latent_dim):
                    raise CodecError(
                        f"loaded codec latent_dim={loaded.config.latent_dim} "
                        f"from {source_weights} does not match "
                        f"--latent-dim={args.latent_dim}"
                    )
                if loaded.config.dataset != dataset_name:
                    raise CodecError(
                        f"loaded codec dataset={loaded.config.dataset!r} from "
                        f"{source_weights} does not match --dataset={dataset_name!r}"
                    )
                if tuple(loaded.config.input_shape) != tuple(splits.image_shape):
                    raise CodecError(
                        f"loaded codec input_shape={loaded.config.input_shape} "
                        f"from {source_weights} does not match dataset "
                        f"{dataset_name} shape {splits.image_shape}"
                    )
                model = loaded.model
                arch_config = loaded.config
                metadata = dict(loaded.metadata)
                trained = False
                train_seconds = 0.0
                training_history: dict[str, Any] = {
                    "trained": False,
                    "history": [],
                    "model_id": metadata.get("model_id"),
                    "weights_hash": metadata.get("weights_hash"),
                    "source_weights": str(source_weights),
                    "source_model_id": metadata.get("model_id"),
                    "best_epoch": metadata.get("best_epoch"),
                    "best_val_loss": metadata.get("best_val_loss"),
                    "train_seconds": 0.0,
                }
                normalization_source = source_dir / "normalization.npz"
                if normalization_source.is_file():
                    ctx.add_input("source_normalization", path=normalization_source)
                    loaded_normalization = load_normalization(
                        normalization_source, expected_dim=int(args.latent_dim)
                    )
                ctx.add_timing("train_s", 0.0)
            else:
                arch_config = AutoencoderConfig(
                    dataset=dataset_name,
                    input_shape=tuple(splits.image_shape),
                    latent_dim=int(args.latent_dim),
                    hidden_dims=hidden_dims,
                    activation=args.activation,
                    output_activation=args.output_activation,
                )
                result = train_autoencoder(
                    splits.train.images,
                    splits.val.images,
                    arch_config,
                    device=resolved_device,
                    epochs=int(args.epochs),
                    batch_size=int(args.batch_size),
                    learning_rate=float(args.learning_rate),
                    weight_decay=float(args.weight_decay),
                    seed=int(args.seed),
                    split_id=splits.split_id,
                )
                model = result.model
                metadata = dict(result.metadata)
                trained = True
                train_seconds = float(result.train_seconds)
                training_history = {
                    "trained": True,
                    "history": result.history,
                    "model_id": metadata.get("model_id"),
                    "weights_hash": metadata.get("weights_hash"),
                    "best_epoch": int(result.best_epoch),
                    "best_val_loss": float(result.best_val_loss),
                    "train_seconds": train_seconds,
                    "seed": int(args.seed),
                    "epochs": int(args.epochs),
                    "batch_size": int(args.batch_size),
                    "learning_rate": float(args.learning_rate),
                    "weight_decay": float(args.weight_decay),
                }
                ctx.add_timing("train_s", train_seconds)

            latents_by_split: dict[str, np.ndarray] = {}
            encode_started = time.perf_counter()
            for split_name in SPLIT_NAMES:
                part = getattr(splits, split_name)
                latents_by_split[split_name] = encode_images(
                    model,
                    part.images,
                    device=resolved_device,
                    context=(
                        f"{split_name} split of {splits.split_id} "
                        f"(data_root={args.data_root}, run_dir={run_dir})"
                    ),
                )
            encode_seconds = float(time.perf_counter() - encode_started)
            ctx.add_timing("encode_s", encode_seconds)

            normalize_started = time.perf_counter()
            train_latents = latents_by_split["train"]
            if loaded_normalization is not None:
                stats = loaded_normalization
            else:
                stats = compute_normalization(
                    train_latents,
                    split_id=splits.split_id,
                    context=(f"train latents of {splits.split_id} (run_dir={run_dir})"),
                )
            normalization_check = check_normalization(
                train_latents,
                stats,
                tolerance=1e-4,
                context=(f"train latents of {splits.split_id} (run_dir={run_dir})"),
            )
            if not normalization_check["ok"]:
                raise CodecError(
                    f"normalization check failed in {run_dir}: "
                    f"mean_squared_per_dim="
                    f"{normalization_check['mean_squared_per_dim']!r}, "
                    f"tolerance={normalization_check['tolerance']!r}"
                )
            normalized_by_split: dict[str, np.ndarray] = {}
            for split_name in SPLIT_NAMES:
                normalized = stats.normalize(
                    latents_by_split[split_name],
                    context=(
                        f"{split_name} latents of {splits.split_id} (run_dir={run_dir})"
                    ),
                ).astype(np.float32)
                if not np.all(np.isfinite(normalized)):
                    raise CodecError(
                        f"non-finite normalized latents for {split_name} split "
                        f"in {run_dir}"
                    )
                normalized_by_split[split_name] = normalized
            normalize_seconds = float(time.perf_counter() - normalize_started)

            # Persist frozen codec, split metadata, latents and normalization.
            weights_target = run_dir / "codec.pt"
            if source_weights is not None:
                atomic_write_bytes(weights_target, source_weights.read_bytes())
            else:
                save_codec(weights_target, model, metadata)
            ctx.record("codec_weights", weights_target)

            ctx.write_json_artifact("codec_metadata", "codec.json", metadata)

            ctx.write_json_artifact(
                "training_history", "training_history.json", training_history
            )
            splits_path = ctx.write_json_artifact(
                "splits", "splits.json", splits.metadata()
            )
            ctx.add_input("splits", path=splits_path)

            normalization_path = run_dir / "normalization.npz"
            save_normalization(normalization_path, stats)
            ctx.record("normalization", normalization_path)

            for split_name in SPLIT_NAMES:
                part = getattr(splits, split_name)
                latents_path = run_dir / f"{split_name}_latents.npy"
                atomic_save_npy(latents_path, latents_by_split[split_name])
                ctx.record(f"{split_name}_latents", latents_path)
                normalized_path = run_dir / f"{split_name}_latents_normalized.npy"
                atomic_save_npy(normalized_path, normalized_by_split[split_name])
                ctx.record(f"{split_name}_latents_normalized", normalized_path)
                ids_path = run_dir / f"{split_name}_ids.npy"
                atomic_save_npy(ids_path, part.sample_ids)
                ctx.record(f"{split_name}_ids", ids_path)

            decode_started = time.perf_counter()
            reconstructions_by_split: dict[str, np.ndarray] = {}
            reconstruction_report: dict[str, Any] = {}
            for split_name in SPLIT_NAMES:
                part = getattr(splits, split_name)
                reconstruction = decode_latents(
                    model,
                    latents_by_split[split_name],
                    device=resolved_device,
                    context=(
                        f"{split_name} reconstruction of {splits.split_id} "
                        f"(run_dir={run_dir})"
                    ),
                )
                reconstructions_by_split[split_name] = reconstruction
                reconstruction_report[split_name] = reconstruction_metrics(
                    part.images,
                    reconstruction,
                    context=(
                        f"{split_name} reconstruction of {splits.split_id} "
                        f"(run_dir={run_dir})"
                    ),
                )
            decode_seconds = float(time.perf_counter() - decode_started)
            ctx.add_timing("decode_s", decode_seconds)

            eval_started = time.perf_counter()
            png_path = run_dir / "reconstruction.png"
            save_reconstruction_pairs(
                splits.test.images,
                reconstructions_by_split["test"],
                png_path,
                max_pairs=16,
                context=(
                    f"test reconstruction pairs of {splits.split_id} "
                    f"(run_dir={run_dir})"
                ),
            )
            ctx.record("reconstruction_image", png_path)

            roundtrip_tolerance = 1e-4
            z_subset = latents_by_split["val"][: min(256, len(splits.val.images))]
            normalized_subset = stats.normalize(
                z_subset,
                context=f"roundtrip normalization in {run_dir}",
            )
            restored_subset = stats.denormalize(
                normalized_subset,
                context=f"roundtrip denormalization in {run_dir}",
            )
            if len(z_subset):
                max_abs_latent_error = float(
                    np.max(
                        np.abs(
                            restored_subset.astype(np.float64)
                            - z_subset.astype(np.float64)
                        )
                    )
                )
                direct_decode = decode_latents(
                    model,
                    z_subset,
                    device=resolved_device,
                    context=f"direct roundtrip decode in {run_dir}",
                )
                restored_decode = decode_latents(
                    model,
                    restored_subset,
                    device=resolved_device,
                    context=f"restored roundtrip decode in {run_dir}",
                )
                max_abs_decoded_error = float(
                    np.max(
                        np.abs(
                            direct_decode.astype(np.float64)
                            - restored_decode.astype(np.float64)
                        )
                    )
                )
            else:  # pragma: no cover - splits are validated non-empty
                max_abs_latent_error = 0.0
                max_abs_decoded_error = 0.0
            roundtrip_ok = bool(
                np.isfinite(max_abs_latent_error)
                and np.isfinite(max_abs_decoded_error)
                and max_abs_latent_error <= roundtrip_tolerance
                and max_abs_decoded_error <= roundtrip_tolerance
            )
            if not roundtrip_ok:
                raise CodecError(
                    f"normalized round-trip decode mismatch in {run_dir}: "
                    f"latent_error={max_abs_latent_error!r}, "
                    f"decoded_error={max_abs_decoded_error!r}, "
                    f"tolerance={roundtrip_tolerance}"
                )
            eval_seconds = float(time.perf_counter() - eval_started)
            ctx.add_timing("eval_s", eval_seconds)

            metrics_doc = {
                "model_id": metadata.get("model_id"),
                "codec_id": metadata.get("codec_id", metadata.get("model_id")),
                "weights_hash": metadata.get("weights_hash"),
                "split_id": splits.split_id,
                "normalization_id": stats.normalization_id,
                "trained": trained,
                "normalization_check": normalization_check,
                "normalized_roundtrip": {
                    "split": "val",
                    "n_samples": len(z_subset),
                    "tolerance": float(roundtrip_tolerance),
                    "max_abs_latent_error": max_abs_latent_error,
                    "max_abs_decoded_error": max_abs_decoded_error,
                    "ok": roundtrip_ok,
                },
                "reconstruction": reconstruction_report,
                "timings": {
                    "train_s": train_seconds,
                    "encode_s": encode_seconds,
                    "decode_s": decode_seconds,
                    "eval_s": eval_seconds,
                    "normalize_s": normalize_seconds,
                },
                "config_hash": ctx.config_hash,
            }
            ctx.write_json_artifact(
                "reconstruction_metrics",
                "reconstruction_metrics.json",
                metrics_doc,
            )

            ctx.update_manifest(
                dataset=dataset_name,
                D=int(args.latent_dim),
                seed=int(args.seed),
                split_id=splits.split_id,
                codec_id=metadata.get("model_id"),
                model_id=metadata.get("model_id"),
                codec_weights_hash=metadata.get("weights_hash"),
                normalization_id=stats.normalization_id,
                n_train=len(splits.train.images),
                n_val=len(splits.val.images),
                n_test=len(splits.test.images),
                best_epoch=metadata.get("best_epoch"),
                best_val_loss=metadata.get("best_val_loss"),
                trained=bool(trained),
                load_codec=load_path_text,
            )
        except Exception as exc:
            raise RuntimeError(
                f"codec run {run_id} at {run_dir} failed: {type(exc).__name__}: {exc}"
            ) from exc

        model_id = metadata.get("model_id")
        print(f"codec {run_id} status=ok model_id={model_id} run_dir={run_dir}")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "train-codec",
        help="Train and freeze a deterministic autoencoder, latents and normalization",
    )
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--logs-root", default=str(DEFAULT_LOGS_ROOT))
    parser.add_argument("--job-tag", default=None)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--hidden-dims",
        default="256,128",
        help="Comma-separated hidden layer widths (default: 256,128)",
    )
    parser.add_argument("--activation", default="gelu")
    parser.add_argument("--output-activation", default="sigmoid")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--load-codec",
        default=None,
        help=(
            "Reuse a frozen codec directory (or codec.pt file) instead of "
            "training; weights and normalization are validated and re-encoded."
        ),
    )
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--force", action="store_true")
    existing.add_argument("--skip-existing", action="store_true")
    parser.set_defaults(handler=_handle_train_codec)
