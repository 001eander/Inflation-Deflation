"""CLI command: run separated group-A latent flow sampling and decoding."""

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
from image_generation.common import atomic_save_npy, resolve_device
from image_generation.flows import (
    FlowError,
    default_flow_id,
    load_codec_artifacts,
    load_flow,
    normalize_dataset_name,
)
from image_generation.sampling import (
    generate_base_epsilon,
    image_batch_statistics,
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
    reconstruct_real_samples,
    sample_images,
    save_image_grid,
    save_latent_batch,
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


def _validate_lineage(
    *,
    flow_metadata: dict[str, Any],
    codec_artifacts: Any,
    dataset: str,
    latent_dim: int,
    flow_id: str,
    flow_dim: int,
    codec_dir: Path,
    flow_dir: Path,
) -> None:
    if flow_dim != latent_dim:
        raise FlowError(
            f"flow latent dimension mismatch in {flow_dir}: expected "
            f"D={latent_dim}, got D={flow_dim}"
        )
    if codec_artifacts.latent_dim != latent_dim:
        raise FlowError(
            f"codec latent dimension mismatch in {codec_dir}: expected "
            f"D={latent_dim}, got D={codec_artifacts.latent_dim}"
        )
    if codec_artifacts.dataset != dataset:
        raise FlowError(
            f"codec dataset mismatch in {codec_dir}: expected {dataset!r}, "
            f"got {codec_artifacts.dataset!r}"
        )
    recorded_flow_id = flow_metadata.get("flow_id")
    if recorded_flow_id is not None and str(recorded_flow_id) != flow_id:
        raise FlowError(
            f"flow_id mismatch in {flow_dir}: requested {flow_id!r}, "
            f"checkpoint records {recorded_flow_id!r}"
        )
    recorded_dataset = flow_metadata.get("dataset")
    if recorded_dataset is not None and str(recorded_dataset) != dataset:
        raise FlowError(
            f"flow dataset mismatch in {flow_dir}: requested {dataset!r}, "
            f"checkpoint records {recorded_dataset!r}"
        )
    recorded_codec_id = flow_metadata.get("codec_id")
    if (
        recorded_codec_id is not None
        and str(recorded_codec_id) != codec_artifacts.codec_id
    ):
        raise FlowError(
            f"flow codec_id mismatch in {flow_dir}: checkpoint records "
            f"{recorded_codec_id!r}, codec dir has {codec_artifacts.codec_id!r}"
        )
    recorded_normalization = flow_metadata.get("normalization_id")
    if (
        recorded_normalization is not None
        and str(recorded_normalization) != codec_artifacts.normalization_id
    ):
        raise FlowError(
            f"flow normalization_id mismatch in {flow_dir}: checkpoint records "
            f"{recorded_normalization!r}, codec dir has "
            f"{codec_artifacts.normalization_id!r}"
        )
    recorded_split = flow_metadata.get("split_id")
    if recorded_split is not None and str(recorded_split) != codec_artifacts.split_id:
        raise FlowError(
            f"flow split_id mismatch in {flow_dir}: checkpoint records "
            f"{recorded_split!r}, codec dir has {codec_artifacts.split_id!r}"
        )


def _handle_sample(args: argparse.Namespace) -> int:
    dataset = normalize_dataset_name(args.dataset)
    latent_dim = int(args.latent_dim)
    seed = int(args.seed)
    group = str(args.group)
    if group != "A":
        raise FlowError(
            f"group={group!r} is not implemented in this ticket; "
            "only group 'A' is supported"
        )
    sample_seed = seed if args.sample_seed is None else int(args.sample_seed)
    n_samples = int(args.n_samples)
    if n_samples < 1:
        raise FlowError(f"--n-samples must be positive, got {n_samples}")
    split = str(args.split)
    if split not in ("val", "test"):
        raise FlowError(f"--split must be 'val' or 'test', got {split!r}")
    output_root = Path(args.output_root)
    logs_root = Path(args.logs_root)
    layout = Layout(output_root)
    flow_id = _validate_flow_id(
        args.flow_id
        if args.flow_id is not None
        else default_flow_id(dataset, latent_dim, seed, inflation="none")
    )
    codec_dir = (
        Path(args.codec_dir)
        if args.codec_dir is not None
        else layout.codec_dir(dataset, latent_dim, seed)
    )
    flow_dir = (
        Path(args.flow_dir)
        if args.flow_dir is not None
        else layout.flow_dir(dataset, latent_dim, seed, flow_id)
    )
    base_batch_id = make_base_batch_id(latent_dim, n_samples, sample_seed)
    y_batch_id = make_y_batch_id(flow_id, base_batch_id)
    artifact_id = make_sample_artifact_id(group, split)
    run_dir = layout.sample_dir(
        dataset, latent_dim, seed, flow_id, y_batch_id, artifact_id
    )
    run_id = (
        f"sample_{group}_{dataset}_D{latent_dim}_seed{seed}_"
        f"sample_seed{sample_seed}_n{n_samples}_{split}"
    )

    if args.skip_existing and not args.force and _is_completed_run(run_dir):
        report = verify_run(run_dir)
        if not report["ok"]:
            raise FlowError(
                f"existing sample run {run_dir} has invalid artifacts: "
                f"{_format_problems(report['problems'])}"
            )
        print(f"skipping existing completed sample run: {run_dir}")
        return 0

    handler_started = time.perf_counter()
    resolved_device = None
    loaded_flow = None
    codec_artifacts = None
    preload_error: Exception | None = None
    try:
        resolved_device = resolve_device(args.device)
        loaded_flow = load_flow(flow_dir, device=resolved_device)
        codec_artifacts = load_codec_artifacts(
            codec_dir,
            device=resolved_device,
            expected_dim=latent_dim,
            expected_dataset=dataset,
        )
        _validate_lineage(
            flow_metadata=loaded_flow.metadata,
            codec_artifacts=codec_artifacts,
            dataset=dataset,
            latent_dim=latent_dim,
            flow_id=flow_id,
            flow_dim=loaded_flow.model.dim,
            codec_dir=codec_dir,
            flow_dir=flow_dir,
        )
    except Exception as exc:  # noqa: BLE001 - recorded as failed run below
        preload_error = exc

    split_seed = codec_artifacts.split_seed if codec_artifacts is not None else None
    ae_seed = codec_artifacts.ae_seed if codec_artifacts is not None else None
    flow_seed = (
        int(loaded_flow.metadata.get("seed", seed)) if loaded_flow is not None else seed
    )
    seeds = {
        "split_seed": split_seed,
        "ae_seed": ae_seed,
        "flow_seed": flow_seed,
        "noise_seed": seed,
        "sample_seed": sample_seed,
        "eval_seed": seed,
    }
    config: dict[str, Any] = {
        "stage": "sample",
        "dataset": dataset,
        "latent_dim": latent_dim,
        "seed": seed,
        **seeds,
        "seeds": seeds,
        "group": group,
        "inflation": "none",
        "flow_id": flow_id,
        "flow_dir": str(flow_dir),
        "codec_dir": str(codec_dir),
        "codec_id": (codec_artifacts.codec_id if codec_artifacts is not None else None),
        "normalization_id": (
            codec_artifacts.normalization_id if codec_artifacts is not None else None
        ),
        "split_id": (codec_artifacts.split_id if codec_artifacts is not None else None),
        "codec_weights_hash": (
            codec_artifacts.weights_hash if codec_artifacts is not None else None
        ),
        "flow_weights_hash": (
            loaded_flow.weights_hash if loaded_flow is not None else None
        ),
        "n_samples": n_samples,
        "sample_seed": sample_seed,
        "split": split,
        "base_batch_id": base_batch_id,
        "y_batch_id": y_batch_id,
        "artifact_id": artifact_id,
        "batch_size": int(args.batch_size),
        "png_max_images": int(args.png_max_images),
        "device": str(args.device),
        "flow_input": "standard_gaussian base epsilon",
        "latent_update": "identity (group A)",
        "reconstruction_source": (
            f"{split} split real latents decoded by frozen codec"
        ),
    }
    inputs: dict[str, Any] = {
        "flow_checkpoint": str(flow_dir / "checkpoint_best.pt"),
        "flow_dir": str(flow_dir),
        "codec_dir": str(codec_dir),
        "codec_weights": str(codec_dir / "codec.pt"),
        "normalization": str(codec_dir / "normalization.npz"),
        "splits": str(codec_dir / "splits.json"),
        "reconstruction_latents": str(codec_dir / f"{split}_latents.npy"),
        "reconstruction_ids": str(codec_dir / f"{split}_ids.npy"),
    }

    with RunContext(
        run_dir,
        stage="sample",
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
                    f"failed to load sampling inputs (flow_dir={flow_dir}, "
                    f"codec_dir={codec_dir}): "
                    f"{type(preload_error).__name__}: {preload_error}"
                ) from preload_error
            assert loaded_flow is not None
            assert codec_artifacts is not None
            assert resolved_device is not None
            ctx.device = resolved_device
            timings: dict[str, float] = {}

            base_started = time.perf_counter()
            epsilon = generate_base_epsilon(
                n_samples, latent_dim, sample_seed=sample_seed
            )
            timings["sample_s"] = float(time.perf_counter() - base_started)

            sample_started = time.perf_counter()
            result = sample_images(
                loaded_flow,
                codec_artifacts.codec,
                codec_artifacts.normalization,
                epsilon,
                batch_size=int(args.batch_size),
                context=f"sample {run_id}",
            )
            timings["inverse_s"] = float(result.timings["inverse_s"])
            timings["denormalize_s"] = float(result.timings["denormalize_s"])
            timings["decode_s"] = float(result.timings["decode_s"])
            timings["update_s"] = float(result.timings["update_s"])
            timings["sampling_pipeline_s"] = float(time.perf_counter() - sample_started)

            base_path = save_latent_batch(
                run_dir / "base_epsilon.npy",
                epsilon,
                role="base_epsilon",
                context=f"save base batch {run_id}",
            )
            ctx.record("base_batch", base_path, artifact_id=base_batch_id)
            raw_y_path = save_latent_batch(
                run_dir / "raw_y.npy",
                result.raw_y,
                role="raw_y",
                context=f"save raw_y {run_id}",
            )
            ctx.record("raw_y", raw_y_path, artifact_id=y_batch_id)
            restored_path = save_latent_batch(
                run_dir / "restored_latents.npy",
                result.restored_latents,
                role="restored_latents",
                context=f"save restored latents {run_id}",
            )
            ctx.record("restored_latents", restored_path)

            generated_ids = np.arange(n_samples, dtype=np.int64)
            sample_ids_path = run_dir / "sample_ids.npy"
            atomic_save_npy(sample_ids_path, generated_ids)
            ctx.record("sample_ids", sample_ids_path)

            generated_stats = image_batch_statistics(
                result.images, context=f"generated images {run_id}"
            )
            if generated_stats["n_samples"] != n_samples:
                raise FlowError(
                    f"generated sample count mismatch in {run_id}: expected "
                    f"{n_samples}, got {generated_stats['n_samples']}"
                )
            expected_shape = [
                n_samples,
                *codec_artifacts.input_shape,
            ]
            if generated_stats["shape"] != expected_shape:
                raise FlowError(
                    f"generated image shape mismatch in {run_id}: expected "
                    f"{expected_shape}, got {generated_stats['shape']}"
                )
            generated_images_path = run_dir / "generated_images.npy"
            atomic_save_npy(
                generated_images_path,
                np.ascontiguousarray(result.images, dtype=np.float32),
            )
            ctx.record("generated_images", generated_images_path)

            render_started = time.perf_counter()
            generated_png_path = save_image_grid(
                result.images,
                run_dir / "generated_samples.png",
                max_images=int(args.png_max_images),
                context=f"generated samples {run_id}",
            )
            ctx.record("generated_image", generated_png_path)
            timings["render_generated_s"] = float(time.perf_counter() - render_started)

            recon_started = time.perf_counter()
            recon_images, recon_ids = reconstruct_real_samples(
                codec_artifacts,
                split,
                n_samples=n_samples,
                batch_size=int(args.batch_size),
                context=f"reconstruct real {run_id}",
            )
            timings["reconstruction_s"] = float(time.perf_counter() - recon_started)
            recon_stats = image_batch_statistics(
                recon_images, context=f"reconstruction images {run_id}"
            )
            recon_path = run_dir / "reconstructed_images.npy"
            atomic_save_npy(
                recon_path, np.ascontiguousarray(recon_images, dtype=np.float32)
            )
            ctx.record("reconstructed_images", recon_path)
            recon_ids_path = run_dir / "reconstruction_sample_ids.npy"
            atomic_save_npy(
                recon_ids_path, np.ascontiguousarray(recon_ids, dtype=np.int64)
            )
            ctx.record("reconstruction_sample_ids", recon_ids_path)

            render_recon_started = time.perf_counter()
            recon_png_path = save_image_grid(
                recon_images,
                run_dir / "reconstruction_samples.png",
                max_images=int(args.png_max_images),
                context=f"reconstruction samples {run_id}",
            )
            ctx.record("reconstruction_image", recon_png_path)
            timings["render_reconstruction_s"] = float(
                time.perf_counter() - render_recon_started
            )
            e2e_seconds = float(time.perf_counter() - handler_started)
            timings["e2e_s"] = e2e_seconds
            for name, seconds in timings.items():
                ctx.add_timing(name, seconds)

            metrics_doc = {
                "dataset": dataset,
                "D": latent_dim,
                "seed": seed,
                "group": group,
                "inflation": "none",
                "split": split,
                "sample_seed": sample_seed,
                "n_samples": n_samples,
                "n_reconstruction_samples": len(recon_ids),
                "codec_id": codec_artifacts.codec_id,
                "normalization_id": codec_artifacts.normalization_id,
                "split_id": codec_artifacts.split_id,
                "flow_id": flow_id,
                "flow_weights_hash": loaded_flow.weights_hash,
                "codec_weights_hash": codec_artifacts.weights_hash,
                "base_batch_id": base_batch_id,
                "y_batch_id": y_batch_id,
                "artifact_id": artifact_id,
                "sample_ids": generated_ids.tolist(),
                "reconstruction_sample_ids": recon_ids.tolist(),
                "generated": generated_stats,
                "reconstruction": recon_stats,
                "finite": True,
                "timings": timings,
                "config_hash": ctx.config_hash,
            }
            ctx.write_json_artifact(
                "sample_metrics", "sample_metrics.json", metrics_doc
            )
            ctx.update_manifest(
                dataset=dataset,
                D=latent_dim,
                seed=seed,
                group=group,
                inflation="none",
                flow_id=flow_id,
                codec_id=codec_artifacts.codec_id,
                normalization_id=codec_artifacts.normalization_id,
                split_id=codec_artifacts.split_id,
                base_batch_id=base_batch_id,
                y_batch_id=y_batch_id,
                split=split,
                sample_seed=sample_seed,
                n_samples=n_samples,
                n_reconstruction_samples=len(recon_ids),
                sample_ids=generated_ids.tolist(),
                reconstruction_sample_ids=recon_ids.tolist(),
                codec_weights_hash=codec_artifacts.weights_hash,
                flow_weights_hash=loaded_flow.weights_hash,
                codec_dir=str(codec_dir),
                flow_dir=str(flow_dir),
                artifact_id=artifact_id,
                seeds=seeds,
                e2e_s=e2e_seconds,
            )
        except Exception as exc:
            raise RuntimeError(
                f"sample run {run_id} at {run_dir} failed: {type(exc).__name__}: {exc}"
            ) from exc

        print(f"sample {run_id} status=ok run_dir={run_dir}")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "sample",
        help="Sample a trained latent flow and decode with the frozen codec",
    )
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--group", default="A")
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--sample-seed", type=int, default=None)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--png-max-images", type=int, default=16)
    parser.add_argument(
        "--codec-dir",
        default=None,
        help="Frozen codec directory (default: Layout.codec_dir)",
    )
    parser.add_argument(
        "--flow-dir",
        default=None,
        help="Trained flow directory (default: Layout.flow_dir)",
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
    parser.set_defaults(handler=_handle_sample)
