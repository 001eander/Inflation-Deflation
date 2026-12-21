"""CLI command: evaluate a sample run with the frozen feature extractor."""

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
from image_generation.codec import CodecError, load_codec
from image_generation.commands.sample import (
    _resolve_sampling_request,
    resolve_nid_flow_binding,
)
from image_generation.common import (
    atomic_save_npy,
    atomic_save_npz,
    format_float,
    format_problems,
    is_completed_run,
    resolve_device,
    sha256_bytes,
    sha256_file,
)
from image_generation.data import load_dataset
from image_generation.features import (
    CIFAR10_INCEPTION_EXTRACTOR_ID,
    MNIST_EXTRACTOR_ID,
    ExtractorError,
    load_extractor,
)
from image_generation.flows import (
    FlowError,
    default_flow_id,
    load_flow,
    normalize_dataset_name,
)
from image_generation.memory_cache import load_or_build_memory_reference
from image_generation.metrics import (
    MetricError,
    distribution_metrics,
    validate_metric_values,
)
from image_generation.neighbors import (
    NeighborError,
    analyze_memory,
    load_memory_image_splits,
    render_memory_distance_plot,
    render_memory_examples_png,
    verify_codec_banks,
)
from image_generation.sampling import (
    make_base_batch_id,
    make_sample_artifact_id,
    make_sample_run_id,
    make_y_batch_id,
)


def default_eval_id(
    *,
    group: str,
    dataset: str,
    latent_dim: int,
    seed: int,
    flow_id: str,
    sample_seed: int,
    n_samples: int,
    split: str,
) -> str:
    """Stable evaluation run id for a sample configuration."""
    return (
        f"eval_{group}_{dataset}_D{int(latent_dim)}_seed{int(seed)}_{flow_id}"
        f"_sample_seed{int(sample_seed)}_n{int(n_samples)}_{split}"
    )


def _validate_token(token: str, name: str) -> str:
    text = str(token)
    if not text or text in {".", ".."} or "/" in text or "\\" in text:
        raise FlowError(f"invalid {name}: {token!r}")
    return text


def _load_sample_metadata(
    sample_run_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = sample_run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FlowError(f"missing sample run manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FlowError(
            f"failed to read sample run manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise FlowError(f"invalid sample run manifest in {manifest_path}")
    config_path = sample_run_dir / "config.json"
    if not config_path.is_file():
        raise FlowError(f"missing sample run config: {config_path}")
    try:
        config_doc = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FlowError(
            f"failed to read sample run config {config_path}: {exc}"
        ) from exc
    if not isinstance(config_doc, dict) or not isinstance(
        config_doc.get("config"), dict
    ):
        raise FlowError(f"invalid sample run config in {config_path}")
    return manifest, dict(config_doc["config"])


def _resolve_coordinates(args: argparse.Namespace, layout: Layout) -> dict[str, Any]:
    if getattr(args, "run_dir", None) is not None:
        sample_run_dir = Path(args.run_dir)
        manifest, config = _load_sample_metadata(sample_run_dir)
        dataset = normalize_dataset_name(
            config.get("dataset", manifest.get("dataset", ""))
        )
        try:
            latent_dim = int(config.get("latent_dim", manifest.get("D")))
            seed = int(config.get("seed", manifest.get("seed")))
        except (TypeError, ValueError) as exc:
            raise FlowError(
                f"sample run {sample_run_dir} is missing dataset/D/seed lineage: {exc}"
            ) from exc
        group = str(config.get("group", manifest.get("group", "A")))
        inflation = str(config.get("inflation", manifest.get("inflation", "none")))
        sig2_ref = float(config.get("sig2_ref", manifest.get("sig2_ref", 0.0)) or 0.0)
        flow_id = str(config.get("flow_id", manifest.get("flow_id", "")))
        if not flow_id:
            raise FlowError(f"sample run {sample_run_dir} is missing flow_id lineage")
        sample_seed_raw = config.get("sample_seed", manifest.get("sample_seed"))
        sample_seed = seed if sample_seed_raw is None else int(sample_seed_raw)
        n_samples_raw = config.get("n_samples", manifest.get("n_samples"))
        if n_samples_raw is None:
            raise FlowError(f"sample run {sample_run_dir} is missing n_samples lineage")
        n_samples = int(n_samples_raw)
        split = str(config.get("split", manifest.get("split", "val")))
        sample_run_id = str(manifest.get("run_id", sample_run_dir.name))
        raw_alpha = config.get("alpha", manifest.get("alpha"))
        alpha = None if raw_alpha is None else float(raw_alpha)
    else:
        dataset = normalize_dataset_name(args.dataset)
        latent_dim = int(args.latent_dim)
        seed = int(args.seed)
        group, inflation, sig2_ref, _ = _resolve_sampling_request(
            args.group, args.inflation, args.sig2
        )
        request_alpha = getattr(args, "alpha", None)
        alpha: float | None = None
        if group in ("F", "E"):
            alpha = 1.0 if request_alpha is None else float(request_alpha)
            if not np.isfinite(alpha) or alpha < 0.0:
                raise FlowError(
                    f"--alpha must be finite and non-negative, got {alpha!r}"
                )
        elif group in ("pca_B", "pca_D"):
            if request_alpha is not None and not np.isclose(
                float(request_alpha), 1.0, rtol=0.0, atol=0.0
            ):
                raise FlowError(
                    f"alpha does not apply to group {group}; group {group} "
                    "records alpha=1.0"
                )
            alpha = 1.0
        elif group == "D":
            if request_alpha is not None:
                raise FlowError("--alpha does not apply to group 'D' in evaluate")
            alpha = None
        elif request_alpha is not None:
            raise FlowError(f"--alpha does not apply to group {group!r} in evaluate")
        sample_seed = seed if args.sample_seed is None else int(args.sample_seed)
        n_samples = int(args.n_samples)
        if n_samples < 1:
            raise FlowError(f"--n-samples must be positive, got {n_samples}")
        split = str(args.split)
        if split not in ("val", "test"):
            raise FlowError(f"--split must be 'val' or 'test', got {split!r}")
        if args.flow_id is not None:
            flow_id = _validate_token(args.flow_id, "flow_id")
        elif inflation == "nid":
            binding = resolve_nid_flow_binding(
                layout,
                dataset=dataset,
                latent_dim=latent_dim,
                seed=seed,
                sig2_ref=float(sig2_ref),
                match_mode=getattr(args, "match_mode", None),
                geometry_dir=(
                    Path(args.geometry_dir)
                    if getattr(args, "geometry_dir", None) is not None
                    else None
                ),
                geometry_id=getattr(args, "geometry_id", None),
                codec_dir=Path(args.codec_dir)
                if getattr(args, "codec_dir", None) is not None
                else layout.codec_dir(dataset, latent_dim, seed),
            )
            flow_id = _validate_token(str(binding["flow_id"]), "flow_id")
        else:
            flow_id = default_flow_id(
                dataset, latent_dim, seed, inflation=inflation, sig2=sig2_ref
            )
        base_batch_id = make_base_batch_id(latent_dim, n_samples, sample_seed)
        y_batch_id = make_y_batch_id(flow_id, base_batch_id)
        if group in ("F", "E"):
            artifact_id = make_sample_artifact_id(group, split, alpha=alpha)
            sample_run_id = make_sample_run_id(
                group,
                dataset,
                latent_dim,
                seed,
                sample_seed,
                n_samples,
                split,
                alpha=alpha,
            )
        elif group in ("pca_B", "pca_D"):
            artifact_id = make_sample_artifact_id(group, split)
            sample_run_id = make_sample_run_id(
                group, dataset, latent_dim, seed, sample_seed, n_samples, split
            )
        else:
            artifact_id = make_sample_artifact_id(group, split)
            sample_run_id = make_sample_run_id(
                group, dataset, latent_dim, seed, sample_seed, n_samples, split
            )
        sample_run_dir = layout.sample_dir(
            dataset, latent_dim, seed, flow_id, y_batch_id, artifact_id
        )
    return {
        "dataset": dataset,
        "latent_dim": latent_dim,
        "seed": seed,
        "group": group,
        "inflation": inflation,
        "sig2_ref": float(sig2_ref),
        "alpha": alpha,
        "flow_id": flow_id,
        "sample_seed": sample_seed,
        "n_samples": n_samples,
        "split": split,
        "sample_run_dir": sample_run_dir,
        "sample_run_id": sample_run_id,
    }


def _load_finite_array(path: Path, *, name: str, context: str) -> np.ndarray:
    if not path.is_file():
        raise FlowError(f"missing {name}: {path} ({context})")
    try:
        array = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise FlowError(
            f"failed to load {name} from {path}: {exc} ({context})"
        ) from exc
    if not np.all(np.isfinite(array)):
        raise FlowError(f"non-finite values in {name} at {path} ({context})")
    return np.asarray(array)


def _load_reference_split(
    *,
    codec_dir: Path,
    dataset: str,
    split: str,
    data_root_override: str | None,
    context: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    splits_path = codec_dir / "splits.json"
    if not splits_path.is_file():
        raise FlowError(f"missing codec splits metadata: {splits_path} ({context})")
    try:
        splits_doc = json.loads(splits_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FlowError(
            f"failed to read codec splits metadata {splits_path}: {exc} ({context})"
        ) from exc
    if not isinstance(splits_doc, dict):
        raise FlowError(f"invalid codec splits metadata in {splits_path} ({context})")
    if str(splits_doc.get("dataset")) != dataset:
        raise FlowError(
            f"codec splits dataset mismatch in {splits_path}: expected {dataset!r}, "
            f"got {splits_doc.get('dataset')!r} ({context})"
        )
    split_id = splits_doc.get("split_id")
    split_seed = int(splits_doc.get("split_seed", 1224))
    val_fraction = float(splits_doc.get("val_fraction", 0.1))
    max_samples = splits_doc.get("max_samples")
    if not isinstance(max_samples, dict):
        max_samples = {}
    source = splits_doc.get("source")
    data_root = data_root_override
    if data_root is None and isinstance(source, dict):
        data_root = source.get("data_root")
    if data_root is None:
        raise FlowError(
            f"cannot determine data_root from {splits_path}; pass --data-root ({context})"
        )
    try:
        splits = load_dataset(
            dataset,
            data_root=data_root,
            split_seed=split_seed,
            val_fraction=val_fraction,
            max_train_samples=max_samples.get("train"),
            max_val_samples=max_samples.get("val"),
            max_test_samples=max_samples.get("test"),
        )
    except Exception as exc:
        raise FlowError(
            f"failed to load reference split {split!r} from {data_root}: {exc} ({context})"
        ) from exc
    if split_id is not None and str(split_id) != splits.split_id:
        raise FlowError(
            f"split_id mismatch in {splits_path}: metadata={split_id!r}, "
            f"loaded={splits.split_id!r} ({context})"
        )
    if split not in ("val", "test"):
        raise FlowError(f"unsupported evaluation split {split!r} ({context})")
    part = getattr(splits, split)
    recorded = splits_doc.get("splits", {}).get(split, {})
    recorded_ids = recorded.get("ids") if isinstance(recorded, dict) else None
    if (
        recorded_ids is not None
        and list(map(int, recorded_ids)) != part.sample_ids.tolist()
    ):
        raise FlowError(
            f"reference split {split!r} sample ids in {splits_path} do not match "
            f"loaded dataset ({context})"
        )
    info = {
        "split": split,
        "split_id": splits.split_id,
        "split_seed": int(split_seed),
        "val_fraction": float(val_fraction),
        "max_samples": {
            name: (None if max_samples.get(name) is None else int(max_samples[name]))
            for name in ("train", "val", "test")
        },
        "data_root": str(data_root),
        "source": "real held-out split images",
    }
    return (
        np.ascontiguousarray(part.images, dtype=np.float32),
        np.ascontiguousarray(part.sample_ids, dtype=np.int64),
        info,
    )


def _default_extractor_id(dataset: str) -> str:
    if dataset == "mnist":
        return MNIST_EXTRACTOR_ID
    if dataset == "cifar10":
        return CIFAR10_INCEPTION_EXTRACTOR_ID
    raise FlowError(
        f"no default feature extractor for dataset {dataset!r}; "
        "pass --extractor-dir with a compatible frozen extractor"
    )


def _handle_evaluate(args: argparse.Namespace) -> int:
    output_root = Path(args.output_root)
    logs_root = Path(args.logs_root)
    layout = Layout(output_root)
    coords = _resolve_coordinates(args, layout)
    dataset = coords["dataset"]
    latent_dim = coords["latent_dim"]
    seed = coords["seed"]
    group = coords["group"]
    inflation = coords["inflation"]
    sig2_ref = coords["sig2_ref"]
    flow_id = coords["flow_id"]
    sample_seed = coords["sample_seed"]
    n_samples = coords["n_samples"]
    split = coords["split"]
    sample_run_dir: Path = coords["sample_run_dir"]
    sample_run_id: str = coords["sample_run_id"]
    sample_alpha = coords.get("alpha")

    eval_id = (
        _validate_token(args.eval_id, "eval_id")
        if args.eval_id is not None
        else default_eval_id(
            group=group,
            dataset=dataset,
            latent_dim=latent_dim,
            seed=seed,
            flow_id=flow_id,
            sample_seed=sample_seed,
            n_samples=n_samples,
            split=split,
        )
    )
    run_dir = layout.evaluation_dir(dataset, latent_dim, seed, eval_id)
    run_id = eval_id

    if args.skip_existing and not args.force and is_completed_run(run_dir):
        report = verify_run(run_dir)
        if not report["ok"]:
            raise FlowError(
                f"existing evaluation run {run_dir} has invalid artifacts: "
                f"{format_problems(report['problems'])}"
            )
        print(f"skipping existing completed evaluation run: {run_dir}")
        return 0

    k = int(args.k)
    if k < 1:
        raise FlowError(f"--pr-k must be a positive integer, got {k}")
    chunk_size = int(args.chunk_size)
    if chunk_size < 1:
        raise FlowError(f"--chunk-size must be a positive integer, got {chunk_size}")
    batch_size = int(args.batch_size)
    if batch_size < 1:
        raise FlowError(f"--batch-size must be a positive integer, got {batch_size}")
    memory_check_enabled = bool(getattr(args, "memory_check", True))
    memory_quantile = float(getattr(args, "memory_quantile", 0.05))
    if (
        not np.isfinite(memory_quantile)
        or memory_quantile < 0.0
        or memory_quantile > 1.0
    ):
        raise FlowError(
            f"--memory-quantile must be in [0, 1], got {args.memory_quantile!r}"
        )
    memory_train_samples = getattr(args, "memory_train_samples", None)
    if memory_train_samples is not None and int(memory_train_samples) < 1:
        raise FlowError("--memory-train-samples must be positive or omitted")
    memory_max_cases = int(getattr(args, "memory_max_cases", 10))
    if memory_max_cases < 0:
        raise FlowError("--memory-max-cases must be non-negative")
    png_max_images = int(getattr(args, "png_max_images", 16))
    if png_max_images < 1:
        raise FlowError("--png-max-images must be positive")

    config: dict[str, Any] = {
        "stage": "evaluate",
        "dataset": dataset,
        "latent_dim": latent_dim,
        "seed": seed,
        "group": group,
        "inflation": inflation,
        "sig2_ref": float(sig2_ref),
        "alpha": sample_alpha,
        "stream_group": group,
        "flow_id": flow_id,
        "sample_run_id": sample_run_id,
        "sample_run_dir": str(sample_run_dir),
        "sample_seed": sample_seed,
        "n_samples": n_samples,
        "split": split,
        "eval_id": eval_id,
        "extractor_id": (
            args.extractor_id
            if args.extractor_id is not None
            else (
                _default_extractor_id(dataset) if args.extractor_dir is None else None
            )
        ),
        "extractor_dir": (
            str(Path(args.extractor_dir)) if args.extractor_dir is not None else None
        ),
        "pr_k": k,
        "chunk_size": chunk_size,
        "batch_size": batch_size,
        "data_root": args.data_root,
        "device": str(args.device),
        "memory_check": memory_check_enabled,
        "memory_quantile": memory_quantile,
        "memory_train_samples": (
            None if memory_train_samples is None else int(memory_train_samples)
        ),
        "memory_max_cases": memory_max_cases,
        "png_max_images": png_max_images,
        "metric_fields": [
            "frechet_distance",
            "fid",
            "precision",
            "recall",
            "coverage",
            "reconstruction_frechet_distance",
            "reconstruction_fid",
        ],
    }
    inputs: dict[str, Any] = {
        "sample_run_dir": str(sample_run_dir),
        "sample_manifest": str(sample_run_dir / "manifest.json"),
        "sample_config": str(sample_run_dir / "config.json"),
        "sample_generated_images": str(sample_run_dir / "generated_images.npy"),
        "sample_reconstructed_images": str(sample_run_dir / "reconstructed_images.npy"),
    }

    with RunContext(
        run_dir,
        stage="evaluate",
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

            manifest, sample_config = _load_sample_metadata(sample_run_dir)
            if str(manifest.get("run_id", sample_run_dir.name)) != sample_run_id:
                raise FlowError(
                    f"sample run id mismatch in {sample_run_dir}: expected "
                    f"{sample_run_id!r}, manifest has {manifest.get('run_id')!r}"
                )
            report = verify_run(sample_run_dir)
            if not report["ok"]:
                raise FlowError(
                    f"sample run {sample_run_id} at {sample_run_dir} has invalid "
                    f"artifacts: {format_problems(report['problems'])}"
                )
            sample_status = str(manifest.get("status"))
            if sample_status not in ("ok", "not_evaluable"):
                raise FlowError(
                    f"sample run {sample_run_id} at {sample_run_dir} has status="
                    f"{manifest.get('status')!r}: {manifest.get('reason', '')}"
                )
            expected_coords = {
                "dataset": normalize_dataset_name(
                    sample_config.get("dataset", manifest.get("dataset", ""))
                ),
                "D": int(sample_config.get("latent_dim", manifest.get("D"))),
                "seed": int(sample_config.get("seed", manifest.get("seed"))),
                "group": str(sample_config.get("group", manifest.get("group"))),
                "flow_id": str(sample_config.get("flow_id", manifest.get("flow_id"))),
                "split": str(sample_config.get("split", manifest.get("split"))),
                "n_samples": int(
                    sample_config.get("n_samples", manifest.get("n_samples"))
                ),
                "sample_seed": int(
                    sample_config.get("sample_seed", manifest.get("sample_seed"))
                ),
            }
            actual_coords = {
                "dataset": dataset,
                "D": latent_dim,
                "seed": seed,
                "group": group,
                "flow_id": flow_id,
                "split": split,
                "n_samples": n_samples,
                "sample_seed": sample_seed,
            }
            if expected_coords != actual_coords:
                raise FlowError(
                    f"sample run {sample_run_id} at {sample_run_dir} coordinates "
                    f"{expected_coords} do not match evaluation request "
                    f"{actual_coords}"
                )

            generated_images = _load_finite_array(
                sample_run_dir / "generated_images.npy",
                name="generated_images",
                context=f"evaluate {run_id}",
            )
            reconstructed_images = _load_finite_array(
                sample_run_dir / "reconstructed_images.npy",
                name="reconstructed_images",
                context=f"evaluate {run_id}",
            )
            sample_ids = _load_finite_array(
                sample_run_dir / "sample_ids.npy",
                name="sample_ids",
                context=f"evaluate {run_id}",
            )
            recon_ids = _load_finite_array(
                sample_run_dir / "reconstruction_sample_ids.npy",
                name="reconstruction_sample_ids",
                context=f"evaluate {run_id}",
            )
            for label, array in (
                ("generated_images", generated_images),
                ("reconstructed_images", reconstructed_images),
            ):
                if array.ndim != 4 or len(array) == 0:
                    raise FlowError(
                        f"invalid {label} shape {tuple(array.shape)} in "
                        f"sample run {sample_run_id} ({sample_run_dir})"
                    )
            if generated_images.shape[1:] != reconstructed_images.shape[1:]:
                raise FlowError(
                    f"generated/reconstruction image shapes differ in sample run "
                    f"{sample_run_id}: {tuple(generated_images.shape)} vs "
                    f"{tuple(reconstructed_images.shape)}"
                )
            if sample_ids.ndim != 1 or len(sample_ids) != len(generated_images):
                raise FlowError(
                    f"sample_ids shape {tuple(sample_ids.shape)} does not match "
                    f"generated_images count {len(generated_images)}"
                )
            if recon_ids.ndim != 1 or len(recon_ids) != len(reconstructed_images):
                raise FlowError(
                    f"reconstruction_sample_ids shape {tuple(recon_ids.shape)} "
                    f"does not match reconstructed_images count "
                    f"{len(reconstructed_images)}"
                )
            generated_images = np.ascontiguousarray(generated_images, dtype=np.float32)
            reconstructed_images = np.ascontiguousarray(
                reconstructed_images, dtype=np.float32
            )
            sample_ids = np.ascontiguousarray(sample_ids, dtype=np.int64)
            recon_ids = np.ascontiguousarray(recon_ids, dtype=np.int64)

            flow_dir = Path(
                str(sample_config.get("flow_dir") or manifest.get("flow_dir") or "")
            )
            if not str(flow_dir) or str(flow_dir) == ".":
                raise FlowError(
                    f"sample run {sample_run_id} at {sample_run_dir} has no flow_dir "
                    f"lineage for flow_id={flow_id}"
                )
            try:
                loaded_flow = load_flow(flow_dir, device="cpu")
            except Exception as exc:
                raise FlowError(
                    f"sample run {sample_run_id} at {sample_run_dir} references "
                    f"missing/corrupt model flow_id={flow_id} at {flow_dir}: {exc}"
                ) from exc
            recorded_flow_hash = manifest.get("flow_weights_hash") or sample_config.get(
                "flow_weights_hash"
            )
            if (
                recorded_flow_hash
                and str(recorded_flow_hash) != loaded_flow.weights_hash
            ):
                raise FlowError(
                    f"sample run {sample_run_id} at {sample_run_dir} model "
                    f"flow_weights_hash mismatch for flow_id={flow_id} in {flow_dir}: "
                    f"sample records {recorded_flow_hash}, checkpoint has "
                    f"{loaded_flow.weights_hash}"
                )
            if loaded_flow.flow_id and str(loaded_flow.flow_id) != flow_id:
                raise FlowError(
                    f"sample run {sample_run_id} at {sample_run_dir} references "
                    f"flow_id={flow_id}, but checkpoint {flow_dir} records "
                    f"{loaded_flow.flow_id!r}"
                )

            codec_dir = Path(
                str(
                    sample_config.get("codec_dir")
                    or manifest.get("codec_dir")
                    or layout.codec_dir(dataset, latent_dim, seed)
                )
            )
            try:
                loaded_codec = load_codec(codec_dir, device="cpu")
            except CodecError as exc:
                raise FlowError(
                    f"sample run {sample_run_id} at {sample_run_dir} references "
                    f"missing/corrupt codec at {codec_dir}: {exc}"
                ) from exc
            recorded_codec_hash = manifest.get(
                "codec_weights_hash"
            ) or sample_config.get("codec_weights_hash")
            if (
                recorded_codec_hash
                and str(recorded_codec_hash) != loaded_codec.weights_hash
            ):
                raise FlowError(
                    f"sample run {sample_run_id} at {sample_run_dir} codec "
                    f"weights_hash mismatch in {codec_dir}: sample records "
                    f"{recorded_codec_hash}, codec has {loaded_codec.weights_hash}"
                )

            reference_images, reference_ids, reference_info = _load_reference_split(
                codec_dir=codec_dir,
                dataset=dataset,
                split=split,
                data_root_override=args.data_root,
                context=f"evaluate {run_id} sample_run={sample_run_id}",
            )
            id_to_index = {
                int(sample_id): index for index, sample_id in enumerate(reference_ids)
            }
            missing_recon_ids = [
                int(sample_id)
                for sample_id in recon_ids
                if int(sample_id) not in id_to_index
            ]
            if missing_recon_ids:
                raise FlowError(
                    f"reconstruction ids {missing_recon_ids[:5]} are not present in "
                    f"reference split {split!r} for sample run {sample_run_id}"
                )
            reconstruction_reference_images = np.ascontiguousarray(
                reference_images[
                    [id_to_index[int(sample_id)] for sample_id in recon_ids]
                ],
                dtype=np.float32,
            )

            if args.extractor_dir is not None:
                extractor_dir = Path(args.extractor_dir)
                expected_extractor_id = args.extractor_id
            else:
                extractor_id = (
                    args.extractor_id
                    if args.extractor_id is not None
                    else _default_extractor_id(dataset)
                )
                extractor_dir = layout.extractor_dir(extractor_id)
                expected_extractor_id = extractor_id
            try:
                extractor = load_extractor(
                    extractor_dir,
                    device=resolved_device,
                    expected_extractor_id=expected_extractor_id,
                    expected_dataset=dataset,
                )
            except ExtractorError as exc:
                raise FlowError(
                    f"failed to load frozen extractor from {extractor_dir} for "
                    f"sample run {sample_run_id} ({sample_run_dir}): {exc}"
                ) from exc

            feature_started = time.perf_counter()
            try:
                generated_features = extractor.extract(
                    generated_images,
                    batch_size=batch_size,
                    context=f"evaluate {run_id} generated features",
                )
                reference_features = extractor.extract(
                    reference_images,
                    batch_size=batch_size,
                    context=f"evaluate {run_id} reference features",
                )
                reconstruction_features = extractor.extract(
                    reconstructed_images,
                    batch_size=batch_size,
                    context=f"evaluate {run_id} reconstruction features",
                )
                reconstruction_reference_features = extractor.extract(
                    reconstruction_reference_images,
                    batch_size=batch_size,
                    context=f"evaluate {run_id} reconstruction reference features",
                )
            except ExtractorError as exc:
                raise FlowError(
                    f"feature extraction failed for sample run {sample_run_id} "
                    f"({sample_run_dir}): {exc}"
                ) from exc
            feature_seconds = float(time.perf_counter() - feature_started)

            metrics_started = time.perf_counter()
            try:
                computed = distribution_metrics(
                    generated_features,
                    reference_features,
                    reconstruction_features=reconstruction_features,
                    reconstruction_reference_features=reconstruction_reference_features,
                    k=k,
                    chunk_size=chunk_size,
                    context=f"evaluate {run_id} sample_run={sample_run_id}",
                )
                validate_metric_values(
                    computed, context=f"evaluate {run_id} sample_run={sample_run_id}"
                )
            except MetricError as exc:
                raise FlowError(
                    f"metric computation failed for sample run {sample_run_id} "
                    f"({sample_run_dir}): {exc}"
                ) from exc
            metrics_seconds = float(time.perf_counter() - metrics_started)

            memory_doc: dict[str, Any] | None = None
            memory_library_doc: dict[str, Any] | None = None
            memory_timing_s = 0.0
            memory_files: dict[str, str] = {}
            if memory_check_enabled:
                memory_started = time.perf_counter()
                try:
                    memory_splits = load_memory_image_splits(
                        codec_dir,
                        dataset,
                        split,
                        data_root_override=args.data_root,
                        max_train_samples=(
                            None
                            if memory_train_samples is None
                            else int(memory_train_samples)
                        ),
                        seed=seed,
                        context=f"evaluate {run_id} sample_run={sample_run_id}",
                    )
                except NeighborError as exc:
                    raise FlowError(
                        f"memory split loading failed for sample run {sample_run_id} "
                        f"at {sample_run_dir}: {exc}"
                    ) from exc
                if not np.array_equal(memory_splits["heldout_ids"], reference_ids):
                    raise FlowError(
                        f"memory held-out IDs do not match reference split IDs in "
                        f"evaluate {run_id} sample_run={sample_run_id} at "
                        f"{sample_run_dir}"
                    )
                group_label = (
                    f"{group}_alpha_{format_float(sample_alpha)}"
                    if group in ("F", "E") and sample_alpha is not None
                    else group
                )
                extractor_info = {
                    "extractor_id": extractor.extractor_id,
                    "version": extractor.version,
                    "feature_dim": int(extractor.feature_dim),
                    "weights_hash": extractor.weights_hash,
                    "weights_sha256": extractor.weights_sha256,
                    "preprocessing": extractor.preprocessing,
                }
                try:
                    memory_reference = load_or_build_memory_reference(
                        cache_root=layout.root,
                        dataset=dataset,
                        split=split,
                        splits=memory_splits,
                        splits_metadata_sha256=sha256_file(codec_dir / "splits.json"),
                        extractor=extractor,
                        extractor_info=extractor_info,
                        heldout_features=reference_features,
                        batch_size=batch_size,
                        context=(f"evaluate {run_id} sample_run={sample_run_id}"),
                    )
                except (NeighborError, ExtractorError) as exc:
                    raise FlowError(
                        f"memory reference cache loading failed for sample run "
                        f"{sample_run_id} at {sample_run_dir}: {exc}"
                    ) from exc
                if not np.array_equal(
                    memory_reference.train_ids, memory_splits["train_ids"]
                ):
                    raise FlowError(
                        f"memory cache training IDs do not match split IDs for "
                        f"evaluate {run_id} sample_run={sample_run_id} at "
                        f"{sample_run_dir}"
                    )
                if not np.array_equal(memory_reference.heldout_ids, reference_ids):
                    raise FlowError(
                        f"memory cache held-out IDs do not match reference split IDs "
                        f"for evaluate {run_id} sample_run={sample_run_id} at "
                        f"{sample_run_dir}"
                    )
                try:
                    memory_analysis = analyze_memory(
                        {group_label: generated_features},
                        memory_reference.heldout_features,
                        memory_reference.train_features,
                        train_ids=memory_reference.train_ids,
                        heldout_ids=memory_reference.heldout_ids,
                        generated_sample_ids={group_label: sample_ids},
                        memory_quantile=memory_quantile,
                        max_cases=memory_max_cases,
                        extractor_info=extractor_info,
                        heldout_result=memory_reference.heldout_distance_result(),
                        context=(f"evaluate {run_id} sample_run={sample_run_id}"),
                    )
                except NeighborError as exc:
                    raise FlowError(
                        f"memory analysis failed for sample run {sample_run_id} at "
                        f"{sample_run_dir}: {exc}"
                    ) from exc
                geometry_dir_mem: Path | None = None
                geometry_dir_raw = sample_config.get(
                    "geometry_dir", manifest.get("geometry_dir")
                )
                if geometry_dir_raw is not None and str(geometry_dir_raw) not in {
                    "",
                    "None",
                }:
                    geometry_dir_mem = Path(str(geometry_dir_raw))
                geometry_id_mem = sample_config.get(
                    "geometry_id", manifest.get("geometry_id")
                )
                if geometry_dir_mem is None and geometry_id_mem is not None:
                    candidate = layout.geometry_dir(
                        dataset, latent_dim, seed, str(geometry_id_mem)
                    )
                    if candidate.is_dir():
                        geometry_dir_mem = candidate
                try:
                    memory_library_doc = verify_codec_banks(
                        feature_train_ids=memory_reference.train_ids,
                        codec_dir=codec_dir,
                        geometry_dir=geometry_dir_mem,
                        context=(f"evaluate {run_id} sample_run={sample_run_id}"),
                    )
                except NeighborError as exc:
                    raise FlowError(
                        f"library verification failed for sample run {sample_run_id} "
                        f"at {sample_run_dir}: {exc}"
                    ) from exc
                group_result = memory_analysis.groups[group_label]
                memory_arrays_path = run_dir / "memory_distances.npz"
                atomic_save_npz(
                    memory_arrays_path,
                    heldout_distances=memory_analysis.heldout.distances.astype(
                        np.float32
                    ),
                    heldout_neighbor_ids=memory_analysis.heldout.neighbor_ids.astype(
                        np.int64
                    ),
                    generated_distances=group_result.distances.astype(np.float32),
                    generated_neighbor_ids=group_result.neighbor_ids.astype(np.int64),
                    generated_sample_ids=memory_analysis.group_sample_ids[
                        group_label
                    ].astype(np.int64),
                )
                ctx.record("memory_distances", memory_arrays_path)
                distance_plot_path = render_memory_distance_plot(
                    memory_analysis, run_dir / "memory_distances.png"
                )
                ctx.record("memory_distance_plot", distance_plot_path)
                examples_plot_path = render_memory_examples_png(
                    memory_analysis,
                    generated_images_by_group={group_label: generated_images},
                    heldout_images=memory_splits["heldout_images"],
                    train_images=memory_splits["train_images"],
                    path=run_dir / "memory_examples.png",
                    group=group_label,
                    max_examples=min(8, png_max_images),
                    context=f"evaluate {run_id} memory examples",
                )
                ctx.record("memory_examples_plot", examples_plot_path)
                memory_doc = dict(memory_analysis.report)
                memory_doc.update(
                    {
                        "split": split,
                        "heldout_split": split,
                        "sample_group": group_label,
                        "geometry_id": geometry_id_mem,
                        "geometry_dir": (
                            None if geometry_dir_mem is None else str(geometry_dir_mem)
                        ),
                        "memory_train_samples": (
                            None
                            if memory_train_samples is None
                            else int(memory_train_samples)
                        ),
                        "memory_split_info": {
                            key: memory_splits[key]
                            for key in (
                                "split_id",
                                "split_seed",
                                "val_fraction",
                                "max_samples",
                                "max_train_samples",
                                "train_subset_seed",
                                "n_train_loaded",
                                "n_train_selected",
                                "n_heldout",
                                "data_root",
                            )
                        },
                        "reference_cache": memory_reference.summary(),
                        "files": {
                            "json": "memory.json",
                            "distances_npz": "memory_distances.npz",
                            "distance_plot": "memory_distances.png",
                            "examples_plot": "memory_examples.png",
                        },
                    }
                )
                validate_metric_values(memory_doc, context=f"evaluate {run_id} memory")
                memory_json_path = ctx.write_json_artifact(
                    "memory_json", "memory.json", memory_doc
                )
                ctx.write_json_artifact(
                    "library_verification",
                    "library_verification.json",
                    memory_library_doc,
                )
                memory_files = {
                    "json": str(memory_json_path),
                    "distances_npz": str(memory_arrays_path),
                    "distance_plot": str(distance_plot_path),
                    "examples_plot": str(examples_plot_path),
                }
                memory_timing_s = float(time.perf_counter() - memory_started)

            for role, filename, array in (
                ("generated_features", "generated_features.npy", generated_features),
                ("reference_features", "reference_features.npy", reference_features),
                (
                    "reconstruction_features",
                    "reconstruction_features.npy",
                    reconstruction_features,
                ),
                (
                    "reconstruction_reference_features",
                    "reconstruction_reference_features.npy",
                    reconstruction_reference_features,
                ),
            ):
                path = run_dir / filename
                atomic_save_npy(path, np.ascontiguousarray(array, dtype=np.float32))
                ctx.record(role, path)

            e2e_seconds = float(time.perf_counter() - handler_started)
            timings = {
                "feature_extraction_s": feature_seconds,
                "metrics_s": metrics_seconds,
                "memory_s": memory_timing_s,
                "e2e_s": e2e_seconds,
            }
            for name, seconds in timings.items():
                if not np.isfinite(seconds) or seconds < 0.0:
                    raise FlowError(
                        f"invalid timing {name}={seconds!r} in evaluate {run_id}"
                    )
                ctx.add_timing(name, seconds)
            sample_timings = manifest.get("timings")
            if not isinstance(sample_timings, dict):
                sample_timings = {}

            sig2_actual = sample_config.get(
                "sig2_actual", manifest.get("sig2_actual", 0.0)
            )
            match_mode_value = sample_config.get(
                "match_mode", manifest.get("match_mode")
            )
            metrics_doc: dict[str, Any] = {
                "stage": "evaluate",
                "dataset": dataset,
                "D": latent_dim,
                "seed": seed,
                "group": group,
                "inflation": inflation,
                "match_mode": match_mode_value,
                "sig2_ref": float(sig2_ref),
                "sig2_actual": float(sig2_actual or 0.0),
                "direction_variance": sample_config.get(
                    "direction_variance", manifest.get("direction_variance")
                ),
                "d_est": sample_config.get("d_est", manifest.get("d_est")),
                "d_used": sample_config.get("d_used", manifest.get("d_used")),
                "relative_codim": sample_config.get(
                    "relative_codim", manifest.get("relative_codim")
                ),
                "alpha": sample_alpha,
                "sample_status": sample_status,
                "sample_not_evaluable": bool(sample_status != "ok"),
                "geometry_id": sample_config.get(
                    "geometry_id", manifest.get("geometry_id")
                ),
                "geometry_dir": sample_config.get(
                    "geometry_dir", manifest.get("geometry_dir")
                ),
                "neighborhood_id": sample_config.get(
                    "neighborhood_id", manifest.get("neighborhood_id")
                ),
                "geometry_comparison_evaluable": sample_config.get(
                    "geometry_comparison_evaluable",
                    manifest.get("geometry_comparison_evaluable"),
                ),
                "fallback": manifest.get("fallback", sample_config.get("fallback")),
                "fallback_count": manifest.get(
                    "fallback_count", sample_config.get("fallback_count")
                ),
                "fallback_fraction": manifest.get(
                    "fallback_fraction", sample_config.get("fallback_fraction")
                ),
                "fallback_counts": manifest.get(
                    "fallback_counts", sample_config.get("fallback_counts")
                ),
                "fallback_fractions": manifest.get(
                    "fallback_fractions", sample_config.get("fallback_fractions")
                ),
                "split": split,
                "sample_run_id": sample_run_id,
                "sample_run_dir": str(sample_run_dir),
                "flow_id": flow_id,
                "flow_dir": str(flow_dir),
                "flow_weights_hash": loaded_flow.weights_hash,
                "codec_id": loaded_codec.model_id,
                "codec_dir": str(codec_dir),
                "codec_weights_hash": loaded_codec.weights_hash,
                "base_batch_id": sample_config.get(
                    "base_batch_id", manifest.get("base_batch_id")
                ),
                "base_batch_sha256": sample_config.get(
                    "base_batch_sha256", manifest.get("base_batch_sha256")
                ),
                "y_batch_id": sample_config.get(
                    "y_batch_id", manifest.get("y_batch_id")
                ),
                "sample_seed": sample_seed,
                "n_samples": len(generated_images),
                "n_reference_samples": len(reference_images),
                "n_reconstruction_samples": len(reconstructed_images),
                "n_reconstruction_reference_samples": len(
                    reconstruction_reference_images
                ),
                "extractor_id": extractor.extractor_id,
                "extractor_type": getattr(
                    extractor, "extractor_type", type(extractor).__name__
                ),
                "extractor_version": extractor.version,
                "extractor_dir": str(extractor_dir),
                "extractor_weights_path": str(getattr(extractor, "weights_path", "")),
                "extractor_weights_sha256": extractor.weights_sha256,
                "extractor_weights_hash": extractor.weights_hash,
                "extractor_preprocessing": extractor.preprocessing,
                "preprocessing": extractor.preprocessing,
                "reference_set_convention": (
                    extractor.metadata.get("reference_set")
                    if isinstance(getattr(extractor, "metadata", None), dict)
                    else None
                ),
                "reference": {
                    **reference_info,
                    "n_samples": len(reference_images),
                    "sample_ids": [int(sample_id) for sample_id in reference_ids],
                    "sample_ids_sha256": sha256_bytes(
                        np.ascontiguousarray(reference_ids, dtype="<i8").tobytes()
                    ),
                },
                "reconstruction_reference": {
                    "split": split,
                    "n_samples": len(reconstruction_reference_images),
                    "sample_ids": [int(sample_id) for sample_id in recon_ids],
                },
                "generated_shape": [int(dim) for dim in generated_images.shape],
                "reconstruction_shape": [
                    int(dim) for dim in reconstructed_images.shape
                ],
                "image_shape": [int(dim) for dim in generated_images.shape[1:]],
                "frechet_distance": computed["frechet_distance"],
                "fid": computed["frechet_distance"],
                "precision": computed["precision"],
                "recall": computed["recall"],
                "coverage": computed["coverage"],
                "reconstruction_frechet_distance": computed[
                    "reconstruction_frechet_distance"
                ],
                "reconstruction_fid": computed["reconstruction_frechet_distance"],
                "pr_k": computed["k"],
                "k": computed["k"],
                "chunk_size": computed["chunk_size"],
                "feature_dim": computed["feature_dim"],
                "covered_generated": computed["covered_generated"],
                "covered_reference": computed["covered_reference"],
                "metrics_finite": True,
                "finite": True,
                "sample_timings": sample_timings,
                "timings": timings,
                "memory": memory_doc,
                "library_verification": memory_library_doc,
                "memory_files": memory_files,
                "config_hash": ctx.config_hash,
            }
            validate_metric_values(
                metrics_doc, context=f"evaluate {run_id} final metrics"
            )
            ctx.write_json_artifact("metrics", "metrics.json", metrics_doc)
            ctx.update_manifest(
                dataset=dataset,
                D=latent_dim,
                seed=seed,
                group=group,
                inflation=inflation,
                match_mode=match_mode_value,
                sig2_ref=float(sig2_ref),
                sig2_actual=float(sig2_actual or 0.0),
                direction_variance=sample_config.get(
                    "direction_variance", manifest.get("direction_variance")
                ),
                d_est=sample_config.get("d_est", manifest.get("d_est")),
                d_used=sample_config.get("d_used", manifest.get("d_used")),
                relative_codim=sample_config.get(
                    "relative_codim", manifest.get("relative_codim")
                ),
                alpha=sample_alpha,
                sample_status=sample_status,
                sample_not_evaluable=bool(sample_status != "ok"),
                geometry_id=sample_config.get(
                    "geometry_id", manifest.get("geometry_id")
                ),
                neighborhood_id=sample_config.get(
                    "neighborhood_id", manifest.get("neighborhood_id")
                ),
                fallback_count=manifest.get("fallback_count"),
                fallback_fraction=manifest.get("fallback_fraction"),
                memory_flagged_count=(
                    None
                    if memory_doc is None
                    else sum(
                        int(group_doc["memory"]["flagged_count"])
                        for group_doc in memory_doc["groups"].values()
                    )
                ),
                memory_quantile=memory_quantile if memory_check_enabled else None,
                library_verification_ok=(
                    None if memory_library_doc is None else memory_library_doc["ok"]
                ),
                split=split,
                codec_id=loaded_codec.model_id,
                flow_id=flow_id,
                sample_run_id=sample_run_id,
                sample_run_dir=str(sample_run_dir),
                extractor_id=extractor.extractor_id,
                extractor_version=extractor.version,
                extractor_weights_sha256=extractor.weights_sha256,
                base_batch_id=sample_config.get(
                    "base_batch_id", manifest.get("base_batch_id")
                ),
                y_batch_id=sample_config.get("y_batch_id", manifest.get("y_batch_id")),
                n_samples=len(generated_images),
                n_reference_samples=len(reference_images),
                n_reconstruction_samples=len(reconstructed_images),
                frechet_distance=computed["frechet_distance"],
                fid=computed["frechet_distance"],
                precision=computed["precision"],
                recall=computed["recall"],
                coverage=computed["coverage"],
                reconstruction_frechet_distance=computed[
                    "reconstruction_frechet_distance"
                ],
                reconstruction_fid=computed["reconstruction_frechet_distance"],
                pr_k=computed["k"],
                finite=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"evaluation run {run_id} at {run_dir} failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        print(
            f"evaluate {run_id} status=ok "
            f"frechet_distance={metrics_doc['frechet_distance']:.6g} run_dir={run_dir}"
        )
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a sampled run with the frozen feature extractor",
    )
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--group", default="A")
    parser.add_argument("--inflation", default=None)
    parser.add_argument(
        "--variance",
        "--sig2",
        dest="sig2",
        type=float,
        default=None,
    )
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--sample-seed", type=int, default=None)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--flow-id", default=None)
    parser.add_argument("--match-mode", default=None)
    parser.add_argument("--geometry-dir", default=None)
    parser.add_argument("--geometry-id", default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument(
        "--memory-check",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute train nearest-neighbor memory diagnostics (default: on)",
    )
    parser.add_argument("--memory-quantile", type=float, default=0.05)
    parser.add_argument("--memory-train-samples", type=int, default=None)
    parser.add_argument("--memory-max-cases", type=int, default=10)
    parser.add_argument("--eval-id", default=None)
    parser.add_argument("--extractor-id", default=None)
    parser.add_argument("--extractor-dir", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--pr-k", dest="k", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--png-max-images", type=int, default=16)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--logs-root", default=str(DEFAULT_LOGS_ROOT))
    parser.add_argument("--job-tag", default=None)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--device", default="auto")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--force", action="store_true")
    existing.add_argument("--skip-existing", action="store_true")
    parser.set_defaults(handler=_handle_evaluate)
