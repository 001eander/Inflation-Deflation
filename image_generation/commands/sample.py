"""CLI command: sample groups A/B/C from frozen flows and paired base batches."""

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
    find_run_dirs,
    load_manifest,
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
    SHARED_Y_ARRAY_FILENAME,
    SHARED_Y_META_FILENAME,
    generate_base_epsilon,
    image_batch_statistics,
    latent_batch_sha256,
    load_shared_y_batch,
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
    reconstruct_real_samples,
    sample_images,
    sample_tweedie,
    save_image_grid,
    save_latent_batch,
    save_paired_image_grid,
    save_shared_y_batch,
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


def _resolve_sampling_request(
    group_value: Any, inflation_value: Any, sig2_value: Any
) -> tuple[str, str, float, str | None]:
    group = str(group_value)
    if group not in ("A", "B", "C"):
        raise FlowError(
            f"group={group!r} is not implemented in this ticket; "
            "only groups A, B and C are supported"
        )
    requested_inflation = None if inflation_value is None else str(inflation_value)
    if group == "A":
        if requested_inflation not in (None, "none"):
            raise FlowError(
                f"group A requires inflation='none' or omitted, got "
                f"{requested_inflation!r}"
            )
        if sig2_value is not None:
            value = float(sig2_value)
            if not np.isfinite(value) or value < 0.0:
                raise FlowError(
                    f"--variance/--sig2 must be finite and non-negative, got "
                    f"{sig2_value!r}"
                )
            if value != 0.0:
                raise FlowError(
                    "group A uses variance 0 (no inflation); omit "
                    "--variance/--sig2 or pass 0"
                )
        return "A", "none", 0.0, requested_inflation
    inflation = "iid" if requested_inflation is None else requested_inflation
    if inflation != "iid":
        raise FlowError(
            f"group {group} only supports inflation='iid' in this ticket, got "
            f"{inflation!r}"
        )
    if sig2_value is None:
        raise FlowError(
            f"group {group} requires --variance/--sig2 (positive training variance)"
        )
    value = float(sig2_value)
    if not np.isfinite(value) or value < 0.0:
        raise FlowError(
            f"--variance/--sig2 must be finite and non-negative, got {sig2_value!r}"
        )
    if value == 0.0:
        raise FlowError(
            f"group {group} requires a positive variance; variance 0 corresponds "
            "to the group A baseline"
        )
    return group, "iid", float(value), requested_inflation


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


def _validate_flow_inflation(
    flow_metadata: dict[str, Any],
    flow_dir: Path,
    *,
    expected_inflation: str,
    expected_sig2: float | None,
) -> float | None:
    recorded = flow_metadata.get("inflation")
    if expected_inflation == "none":
        if recorded not in (None, "none"):
            raise FlowError(
                f"flow checkpoint at {flow_dir} has inflation={recorded!r}, "
                "expected group A (inflation='none')"
            )
        return None
    if str(recorded) != "iid":
        raise FlowError(
            f"flow checkpoint at {flow_dir} is not an iid-inflated flow "
            f"(inflation={recorded!r})"
        )
    recorded_sig2 = flow_metadata.get("sig2_actual", flow_metadata.get("sig2_ref"))
    if recorded_sig2 is None:
        raise FlowError(
            f"flow checkpoint at {flow_dir} is missing sig2_ref/sig2_actual metadata"
        )
    try:
        value = float(recorded_sig2)
    except (TypeError, ValueError) as exc:
        raise FlowError(
            f"invalid training variance sig2_actual={recorded_sig2!r} in {flow_dir}"
        ) from exc
    if not np.isfinite(value) or value <= 0.0:
        raise FlowError(
            f"invalid training variance sig2_actual={recorded_sig2!r} in {flow_dir}"
        )
    if expected_sig2 is not None and not np.isclose(
        value, float(expected_sig2), rtol=1e-9, atol=0.0
    ):
        raise FlowError(
            f"flow training variance mismatch in {flow_dir}: requested "
            f"sig2={expected_sig2}, checkpoint records sig2_actual={value}"
        )
    return value


def _collect_paired_group_images(
    layout: Layout,
    *,
    dataset: str,
    latent_dim: int,
    seed: int,
    group: str,
    flow_id: str,
    base_batch_id: str,
    base_batch_sha256: str,
    current_run_dir: Path,
    current_images: np.ndarray,
) -> dict[str, np.ndarray]:
    """Find sibling A/B/C sample runs sharing this base batch for pairing."""
    root = (
        layout.root / "samples" / dataset / f"D_{int(latent_dim)}" / f"seed_{int(seed)}"
    )
    selected: dict[str, np.ndarray] = {}
    if root.is_dir():
        current_resolved = str(current_run_dir.resolve())
        candidates: list[tuple[str, str, Path]] = []
        for sibling_dir in find_run_dirs(root):
            if str(sibling_dir.resolve()) == current_resolved:
                continue
            try:
                manifest = load_manifest(sibling_dir)
            except Exception:  # noqa: BLE001, S112 - ignore incomplete siblings
                continue
            if manifest.get("stage") not in (None, "sample"):
                continue
            if manifest.get("status") != "ok":
                continue
            config_path = sibling_dir / "config.json"
            config: dict[str, Any] = {}
            if config_path.is_file():
                try:
                    loaded = json.loads(config_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and isinstance(
                        loaded.get("config"), dict
                    ):
                        config = loaded["config"]
                except Exception:  # noqa: BLE001
                    config = {}
            sibling_group = str(config.get("group", manifest.get("group", "")))
            if sibling_group not in ("A", "B", "C"):
                continue
            sibling_base = config.get("base_batch_id", manifest.get("base_batch_id"))
            if str(sibling_base) != str(base_batch_id):
                continue
            sibling_sha = config.get(
                "base_batch_sha256", manifest.get("base_batch_sha256")
            )
            if sibling_sha and str(sibling_sha) != str(base_batch_sha256):
                continue
            sibling_flow = str(config.get("flow_id", manifest.get("flow_id", "")))
            try:
                sibling_sig2 = float(
                    config.get("sig2_ref", manifest.get("sig2_ref", 0.0)) or 0.0
                )
            except (TypeError, ValueError):
                continue
            if sibling_group == "A":
                if sibling_sig2 != 0.0:
                    continue
            elif sibling_flow != flow_id:
                continue
            candidates.append(
                (
                    sibling_group,
                    str(sibling_dir),
                    sibling_dir / "generated_images.npy",
                )
            )
        for sibling_group, _, image_path in sorted(candidates):
            if sibling_group in selected or not image_path.is_file():
                continue
            try:
                images = np.load(image_path, allow_pickle=False)
            except Exception:  # noqa: BLE001, S112
                continue
            if not np.all(np.isfinite(images)):
                continue
            selected[sibling_group] = np.asarray(images, dtype=np.float32)
    selected[group] = np.asarray(current_images, dtype=np.float32)
    if len(selected) < 2:
        return {}
    return {key: selected[key] for key in sorted(selected)}


def _handle_sample(args: argparse.Namespace) -> int:
    dataset = normalize_dataset_name(args.dataset)
    latent_dim = int(args.latent_dim)
    seed = int(args.seed)
    group, inflation, sig2_ref, requested_inflation = _resolve_sampling_request(
        args.group, getattr(args, "inflation", None), getattr(args, "sig2", None)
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
        else default_flow_id(
            dataset, latent_dim, seed, inflation=inflation, sig2=sig2_ref
        )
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
    shared_y_dir = layout.y_batch_dir(dataset, latent_dim, seed, flow_id, y_batch_id)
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
    base_started = time.perf_counter()
    epsilon = generate_base_epsilon(n_samples, latent_dim, sample_seed=sample_seed)
    base_generation_s = float(time.perf_counter() - base_started)
    base_batch_sha256 = latent_batch_sha256(
        epsilon, role="base_epsilon", context=f"base batch {base_batch_id}"
    )

    resolved_device = None
    loaded_flow = None
    codec_artifacts = None
    flow_sig2_actual: float | None = None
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
        flow_sig2_actual = _validate_flow_inflation(
            loaded_flow.metadata,
            flow_dir,
            expected_inflation=inflation,
            expected_sig2=sig2_ref if inflation == "iid" else None,
        )
    except Exception as exc:  # noqa: BLE001 - recorded as failed run below
        preload_error = exc

    split_seed = codec_artifacts.split_seed if codec_artifacts is not None else None
    ae_seed = codec_artifacts.ae_seed if codec_artifacts is not None else None
    flow_metadata = loaded_flow.metadata if loaded_flow is not None else {}
    flow_seeds = (
        dict(flow_metadata.get("seeds", {}))
        if isinstance(flow_metadata.get("seeds"), dict)
        else {}
    )
    flow_seed = (
        int(flow_seeds.get("flow_seed", flow_metadata.get("seed", seed)))
        if loaded_flow is not None
        else seed
    )
    val_seed_raw = flow_seeds.get(
        "val_seed",
        flow_seeds.get(
            "validation_seed",
            flow_metadata.get("seed", seed) if loaded_flow is not None else seed,
        ),
    )
    noise_seed_raw = flow_seeds.get(
        "noise_seed",
        flow_metadata.get("noise_seed", seed) if loaded_flow is not None else seed,
    )
    noise_train_seed = flow_seeds.get(
        "noise_train_seed",
        flow_metadata.get("noise_train_seed") if loaded_flow is not None else None,
    )
    noise_val_seed = flow_seeds.get(
        "noise_val_seed",
        flow_metadata.get("noise_val_seed") if loaded_flow is not None else None,
    )
    seeds = {
        "split_seed": split_seed,
        "ae_seed": ae_seed,
        "flow_seed": flow_seed,
        "val_seed": None if val_seed_raw is None else int(val_seed_raw),
        "validation_seed": None if val_seed_raw is None else int(val_seed_raw),
        "noise_seed": None if noise_seed_raw is None else int(noise_seed_raw),
        "noise_train_seed": (
            None if noise_train_seed is None else int(noise_train_seed)
        ),
        "noise_val_seed": None if noise_val_seed is None else int(noise_val_seed),
        "sample_seed": sample_seed,
        "eval_seed": seed,
    }
    sig2_actual = (
        float(flow_sig2_actual)
        if flow_sig2_actual is not None
        else (float(sig2_ref) if inflation == "iid" else 0.0)
    )
    latent_update = (
        "identity (group A)"
        if group == "A"
        else (
            "identity (group B)"
            if group == "B"
            else "tweedie_one_step: y_C = y_B + sigma_iid^2 * grad_y log q_theta(y_B)"
        )
    )
    config: dict[str, Any] = {
        "stage": "sample",
        "dataset": dataset,
        "latent_dim": latent_dim,
        "seed": seed,
        **seeds,
        "seeds": seeds,
        "group": group,
        "inflation": inflation,
        "requested_inflation": requested_inflation,
        "sig2_ref": float(sig2_ref),
        "sig2_actual": float(sig2_actual),
        "variance": float(sig2_ref),
        "flow_id": flow_id,
        "flow_dir": str(flow_dir),
        "flow_model_id": (
            loaded_flow.metadata.get("model_id") if loaded_flow is not None else None
        ),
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
        "base_batch_sha256": base_batch_sha256,
        "y_batch_id": y_batch_id,
        "shared_y_dir": str(shared_y_dir) if group in ("B", "C") else None,
        "artifact_id": artifact_id,
        "batch_size": int(args.batch_size),
        "png_max_images": int(args.png_max_images),
        "device": str(args.device),
        "flow_input": "standard_gaussian base epsilon",
        "latent_update": latent_update,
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
            timings: dict[str, float] = {"sample_s": base_generation_s}
            flow_train_s = float(flow_metadata.get("train_seconds", 0.0) or 0.0)
            if not np.isfinite(flow_train_s) or flow_train_s < 0.0:
                raise FlowError(
                    f"invalid flow training time in {flow_dir}: {flow_train_s!r}"
                )

            shared_meta: dict[str, Any] | None = None
            shared_raw_y: np.ndarray | None = None
            if group == "C":
                load_started = time.perf_counter()
                shared_raw_y, shared_meta = load_shared_y_batch(
                    shared_y_dir,
                    expected_y_batch_id=y_batch_id,
                    expected_flow_id=flow_id,
                    expected_flow_weights_hash=loaded_flow.weights_hash,
                    expected_base_batch_id=base_batch_id,
                    expected_base_batch_sha256=base_batch_sha256,
                    expected_dim=latent_dim,
                    expected_n_samples=n_samples,
                    context=f"sample C {run_id}",
                )
                recorded_shared_sig2 = shared_meta.get(
                    "sig2_actual", shared_meta.get("sig2_ref")
                )
                if recorded_shared_sig2 is None or not np.isclose(
                    float(recorded_shared_sig2),
                    float(
                        flow_sig2_actual
                        if flow_sig2_actual is not None
                        else sig2_actual
                    ),
                    rtol=1e-9,
                    atol=0.0,
                ):
                    raise FlowError(
                        f"shared y training variance mismatch in {shared_y_dir}: "
                        f"shared={recorded_shared_sig2!r}, flow={flow_sig2_actual!r}"
                    )
                timings["load_shared_y_s"] = float(time.perf_counter() - load_started)
                ctx.add_input(
                    "shared_y_batch",
                    path=shared_y_dir / SHARED_Y_META_FILENAME,
                )
                ctx.add_input(
                    "shared_y_array",
                    path=shared_y_dir / SHARED_Y_ARRAY_FILENAME,
                )

            sample_started = time.perf_counter()
            if group == "A" or group == "B":
                result = sample_images(
                    loaded_flow,
                    codec_artifacts.codec,
                    codec_artifacts.normalization,
                    epsilon,
                    batch_size=int(args.batch_size),
                    context=f"sample {run_id}",
                )
            else:
                assert shared_raw_y is not None
                result = sample_tweedie(
                    loaded_flow,
                    codec_artifacts.codec,
                    codec_artifacts.normalization,
                    shared_raw_y,
                    float(
                        flow_sig2_actual
                        if flow_sig2_actual is not None
                        else sig2_actual
                    ),
                    batch_size=int(args.batch_size),
                    context=f"sample {run_id}",
                )
            timings["inverse_s"] = float(result.timings["inverse_s"])
            timings["score_s"] = float(result.timings.get("score_s", 0.0))
            timings["gradient_s"] = float(result.timings.get("gradient_s", 0.0))
            timings["update_s"] = float(result.timings["update_s"])
            timings["denormalize_s"] = float(result.timings["denormalize_s"])
            timings["decode_s"] = float(result.timings["decode_s"])
            timings["sampling_pipeline_s"] = float(time.perf_counter() - sample_started)
            timings["train_s"] = flow_train_s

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
            y_latents_path = save_latent_batch(
                run_dir / "y_latents.npy",
                result.y,
                role="y_latents",
                context=f"save y_latents {run_id}",
            )
            ctx.record("y_latents", y_latents_path)
            restored_path = save_latent_batch(
                run_dir / "restored_latents.npy",
                result.restored_latents,
                role="restored_latents",
                context=f"save restored latents {run_id}",
            )
            ctx.record("restored_latents", restored_path)

            tweedie_doc: dict[str, Any] | None = None
            if group == "C":
                if result.score is None:
                    raise FlowError(f"missing score array for group C in {run_id}")
                if not np.all(np.isfinite(result.score)):
                    raise FlowError(f"non-finite score array for group C in {run_id}")
                score_path = save_latent_batch(
                    run_dir / "score.npy",
                    result.score,
                    role="score",
                    context=f"save score {run_id}",
                )
                ctx.record("score", score_path)
                score_values = result.score.astype(np.float64)
                update_values = result.y.astype(np.float64) - result.raw_y.astype(
                    np.float64
                )
                score_norms = np.linalg.norm(score_values, axis=1)
                update_norms = np.linalg.norm(update_values, axis=1)
                tweedie_doc = {
                    "sigma2": float(
                        flow_sig2_actual
                        if flow_sig2_actual is not None
                        else sig2_actual
                    ),
                    "formula": "y_C = y_B + sigma_iid^2 * g_theta(y_B)",
                    "gradient_includes_logdet": True,
                    "score_finite": True,
                    "score_mean_norm": float(score_norms.mean()),
                    "score_max_abs": float(np.max(np.abs(score_values))),
                    "update_mean_norm": float(update_norms.mean()),
                }
                for key, value in tweedie_doc.items():
                    if isinstance(value, float) and not np.isfinite(value):
                        raise FlowError(f"non-finite Tweedie summary {key} in {run_id}")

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
            expected_shape = [n_samples, *codec_artifacts.input_shape]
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

            render_paired_started = time.perf_counter()
            paired_groups: list[str] = []
            paired_images = _collect_paired_group_images(
                layout,
                dataset=dataset,
                latent_dim=latent_dim,
                seed=seed,
                group=group,
                flow_id=flow_id,
                base_batch_id=base_batch_id,
                base_batch_sha256=base_batch_sha256,
                current_run_dir=run_dir,
                current_images=result.images,
            )
            if paired_images:
                paired_png_path = save_paired_image_grid(
                    paired_images,
                    run_dir / "paired_samples.png",
                    max_images=int(args.png_max_images),
                    context=f"paired samples {run_id}",
                )
                ctx.record("paired_image", paired_png_path)
                paired_groups = sorted(paired_images)
            timings["render_paired_s"] = float(
                time.perf_counter() - render_paired_started
            )

            if group == "B":
                save_shared_started = time.perf_counter()
                shared_payload = {
                    "flow_id": flow_id,
                    "y_batch_id": y_batch_id,
                    "base_batch_id": base_batch_id,
                    "base_batch_sha256": base_batch_sha256,
                    "flow_weights_hash": loaded_flow.weights_hash,
                    "model_id": loaded_flow.metadata.get("model_id"),
                    "sample_seed": sample_seed,
                    "dim": latent_dim,
                    "flow_group": "B",
                    "inflation": "iid",
                    "sig2_ref": float(sig2_ref),
                    "sig2_actual": float(
                        flow_sig2_actual
                        if flow_sig2_actual is not None
                        else sig2_actual
                    ),
                    "created_by_run_id": run_id,
                }
                shared_meta = save_shared_y_batch(
                    shared_y_dir,
                    result.raw_y,
                    metadata=shared_payload,
                    context=f"save shared y {run_id}",
                )
                timings["save_shared_y_s"] = float(
                    time.perf_counter() - save_shared_started
                )
                ctx.add_input(
                    "shared_y_batch", path=shared_y_dir / SHARED_Y_META_FILENAME
                )
                ctx.add_input(
                    "shared_y_array", path=shared_y_dir / SHARED_Y_ARRAY_FILENAME
                )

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
            for name, seconds in timings.items():
                if not np.isfinite(seconds) or seconds < 0.0:
                    raise FlowError(f"invalid timing {name}={seconds!r} in {run_id}")

            metrics_doc = {
                "dataset": dataset,
                "D": latent_dim,
                "seed": seed,
                "group": group,
                "inflation": inflation,
                "sig2_ref": float(sig2_ref),
                "sig2_actual": float(sig2_actual),
                "split": split,
                "sample_seed": sample_seed,
                "seeds": seeds,
                "n_samples": n_samples,
                "n_reconstruction_samples": len(recon_ids),
                "codec_id": codec_artifacts.codec_id,
                "normalization_id": codec_artifacts.normalization_id,
                "split_id": codec_artifacts.split_id,
                "flow_id": flow_id,
                "flow_model_id": loaded_flow.metadata.get("model_id"),
                "model_id": loaded_flow.metadata.get("model_id"),
                "flow_weights_hash": loaded_flow.weights_hash,
                "codec_weights_hash": codec_artifacts.weights_hash,
                "base_batch_id": base_batch_id,
                "base_batch_sha256": base_batch_sha256,
                "y_batch_id": y_batch_id,
                "shared_y_dir": (str(shared_y_dir) if group in ("B", "C") else None),
                "shared_y_sha256": (
                    shared_meta.get("raw_y_sha256") if shared_meta is not None else None
                ),
                "artifact_id": artifact_id,
                "sample_ids": generated_ids.tolist(),
                "reconstruction_sample_ids": recon_ids.tolist(),
                "generated": generated_stats,
                "reconstruction": recon_stats,
                "latent_update": latent_update,
                "paired_groups": paired_groups,
                "score_finite": True if group == "C" else None,
                "tweedie": tweedie_doc,
                "finite": True,
                "timings": timings,
                "config_hash": ctx.config_hash,
            }
            ctx.write_json_artifact(
                "sample_metrics", "sample_metrics.json", metrics_doc
            )
            manifest_timings = timings
            ctx.update_manifest(
                dataset=dataset,
                D=latent_dim,
                seed=seed,
                group=group,
                inflation=inflation,
                requested_inflation=requested_inflation,
                sig2_ref=float(sig2_ref),
                sig2_actual=float(sig2_actual),
                flow_id=flow_id,
                flow_model_id=loaded_flow.metadata.get("model_id"),
                model_id=loaded_flow.metadata.get("model_id"),
                codec_id=codec_artifacts.codec_id,
                normalization_id=codec_artifacts.normalization_id,
                split_id=codec_artifacts.split_id,
                base_batch_id=base_batch_id,
                base_batch_sha256=base_batch_sha256,
                y_batch_id=y_batch_id,
                split=split,
                sample_seed=sample_seed,
                n_samples=n_samples,
                n_reconstruction_samples=len(recon_ids),
                sample_ids=generated_ids.tolist(),
                reconstruction_sample_ids=recon_ids.tolist(),
                codec_weights_hash=codec_artifacts.weights_hash,
                flow_weights_hash=loaded_flow.weights_hash,
                flow_train_s=flow_train_s,
                codec_dir=str(codec_dir),
                flow_dir=str(flow_dir),
                shared_y_dir=(str(shared_y_dir) if group in ("B", "C") else None),
                shared_y_sha256=(
                    shared_meta.get("raw_y_sha256") if shared_meta is not None else None
                ),
                artifact_id=artifact_id,
                seeds=seeds,
                latent_update=latent_update,
                paired_groups=paired_groups,
                e2e_s=e2e_seconds,
                timings=manifest_timings,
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
    parser.add_argument("--inflation", default=None)
    parser.add_argument(
        "--variance",
        "--sig2",
        dest="sig2",
        type=float,
        default=None,
        help="training variance sigma^2 for groups B/C",
    )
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
