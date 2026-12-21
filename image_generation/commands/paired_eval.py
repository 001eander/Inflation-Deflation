"""CLI command: paired evaluation of B, C, F(alphas) and pca_B sample runs.

Produces aligned paired sample grids/arrays, per-group feature-distribution
metrics (Fréchet distance, Improved Precision/Recall, reconstruction Fréchet
distance), training-memory nearest-neighbor diagnostics in the frozen feature
space, and libary train-only verification reports.
"""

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
    STATUS_NOT_EVALUABLE,
    STATUS_OK,
    Layout,
    RunContext,
    rows_to_csv,
    verify_run,
)
from image_generation.codec import CodecError, load_codec
from image_generation.commands.sample import resolve_nid_flow_binding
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
from image_generation.features import (
    MNIST_EXTRACTOR_ID,
    ExtractorError,
    load_extractor,
)
from image_generation.flows import (
    FlowError,
    default_flow_id,
    normalize_dataset_name,
    normalize_match_mode,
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
    save_paired_image_grid,
)

PAIRED_CSV_COLUMNS: tuple[str, ...] = (
    "label",
    "group",
    "alpha",
    "sample_run_id",
    "sample_status",
    "n_samples",
    "geometry_id",
    "neighborhood_id",
    "geometry_comparison_evaluable",
    "reliable_count",
    "reliable_fraction",
    "fallback_count",
    "fallback_fraction",
    "fallback_too_far",
    "fallback_rank_deficient",
    "fallback_unstable",
    "fallback_no_normal_space",
    "frechet_distance",
    "precision",
    "recall",
    "coverage",
    "reconstruction_frechet_distance",
    "extractor_id",
    "retrieval_s",
    "local_pca_s",
    "gradient_s",
    "score_s",
    "update_s",
    "decode_s",
    "sampling_pipeline_s",
    "sample_e2e_s",
    "evaluation_e2e_s",
)


def _validate_token(token: str, name: str) -> str:
    text = str(token)
    if not text or text in {".", ".."} or "/" in text or "\\" in text:
        raise FlowError(f"invalid {name}: {token!r}")
    return text


def _parse_alpha_values(raw: Any) -> list[float]:
    if raw is None:
        tokens = ["0", "0.25", "0.5", "1"]
    else:
        items = [raw] if isinstance(raw, str) else list(raw)
        tokens = []
        for item in items:
            tokens.extend(part.strip() for part in str(item).split(",") if part.strip())
    if not tokens:
        raise FlowError("--alphas must contain at least one alpha value")
    values: list[float] = []
    for token in tokens:
        try:
            value = float(token)
        except ValueError as exc:
            raise FlowError(f"invalid alpha value {token!r}") from exc
        if not np.isfinite(value) or value < 0.0:
            raise FlowError(
                f"alpha values must be finite and non-negative, got {value!r}"
            )
        if value in values:
            raise FlowError(f"duplicate alpha value {value!r}")
        values.append(value)
    return values


def default_paired_eval_id(
    *,
    dataset: str,
    latent_dim: int,
    seed: int,
    flow_id: str,
    sample_seed: int,
    n_samples: int,
    split: str,
) -> str:
    return (
        f"eval_paired_{dataset}_D{int(latent_dim)}_seed{int(seed)}_{flow_id}"
        f"_sample_seed{int(sample_seed)}_n{int(n_samples)}_{split}"
    )


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FlowError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FlowError(f"failed to read {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise FlowError(f"invalid {label} in {path}: expected an object")
    return payload


def _load_finite_array(path: Path, *, name: str, context: str) -> np.ndarray:
    if not path.is_file():
        raise FlowError(f"missing {name}: {path} ({context})")
    try:
        array = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise FlowError(
            f"failed to load {name} from {path}: {exc} ({context})"
        ) from exc
    if not isinstance(array, np.ndarray):
        array = np.asarray(array)
    if not np.all(np.isfinite(array)):
        raise FlowError(f"non-finite values in {name} at {path} ({context})")
    return array


def _safe_key(label: str, used: set[str]) -> str:
    base = "".join(ch if ch.isalnum() else "_" for ch in str(label)) or "group"
    candidate = base
    index = 1
    while candidate in used:
        candidate = f"{base}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def _resolve_request(
    args: argparse.Namespace, layout: Layout
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset = normalize_dataset_name(args.dataset)
    latent_dim = int(args.latent_dim)
    seed = int(args.seed)
    if latent_dim < 1:
        raise FlowError(f"--latent-dim must be positive, got {latent_dim}")
    if getattr(args, "sig2", None) is None:
        raise FlowError("--variance/--sig2 is required for paired evaluation")
    sig2_ref = float(args.sig2)
    if not np.isfinite(sig2_ref) or sig2_ref <= 0.0:
        raise FlowError(
            f"--variance/--sig2 must be positive and finite, got {args.sig2!r}"
        )
    sample_seed = seed if args.sample_seed is None else int(args.sample_seed)
    n_samples = int(args.n_samples)
    if n_samples < 1:
        raise FlowError(f"--n-samples must be positive, got {n_samples}")
    split = str(args.split)
    if split not in ("val", "test"):
        raise FlowError(f"--split must be 'val' or 'test', got {split!r}")
    alphas = _parse_alpha_values(args.alphas)
    inflation_value = getattr(args, "inflation", None)
    inflation = "iid" if inflation_value in (None, "") else str(inflation_value)
    if inflation not in ("iid", "nid"):
        raise FlowError(
            f"unsupported paired evaluation inflation={inflation!r}; expected "
            "'iid' or 'nid'"
        )
    match_mode_arg = getattr(args, "match_mode", None)
    match_mode: str | None = None
    if inflation == "nid":
        match_mode = normalize_match_mode(match_mode_arg)
    if args.flow_id is not None:
        flow_id = _validate_token(args.flow_id, "flow_id")
    elif inflation == "nid":
        binding = resolve_nid_flow_binding(
            layout,
            dataset=dataset,
            latent_dim=latent_dim,
            seed=seed,
            sig2_ref=float(sig2_ref),
            match_mode=match_mode_arg,
            geometry_dir=(
                Path(args.geometry_dir)
                if getattr(args, "geometry_dir", None) is not None
                else None
            ),
            geometry_id=getattr(args, "geometry_id", None),
            codec_dir=Path(args.codec_dir)
            if args.codec_dir is not None
            else layout.codec_dir(dataset, latent_dim, seed),
        )
        flow_id = _validate_token(str(binding["flow_id"]), "flow_id")
        match_mode = normalize_match_mode(binding.get("match_mode") or match_mode_arg)
    else:
        flow_id = default_flow_id(
            dataset, latent_dim, seed, inflation="iid", sig2=sig2_ref
        )
    base_batch_id = make_base_batch_id(latent_dim, n_samples, sample_seed)
    y_batch_id = make_y_batch_id(flow_id, base_batch_id)
    eval_id = (
        _validate_token(args.eval_id, "eval_id")
        if args.eval_id is not None
        else default_paired_eval_id(
            dataset=dataset,
            latent_dim=latent_dim,
            seed=seed,
            flow_id=flow_id,
            sample_seed=sample_seed,
            n_samples=n_samples,
            split=split,
        )
    )
    targets: list[dict[str, Any]] = []

    def _add(
        label: str,
        group: str,
        alpha: float | None,
        artifact_id: str,
        run_id: str,
    ) -> None:
        targets.append(
            {
                "label": label,
                "group": group,
                "alpha": alpha,
                "artifact_id": artifact_id,
                "run_id": run_id,
                "run_dir": layout.sample_dir(
                    dataset,
                    latent_dim,
                    seed,
                    flow_id,
                    y_batch_id,
                    artifact_id,
                ),
            }
        )

    if inflation == "iid":
        _add(
            "B",
            "B",
            None,
            make_sample_artifact_id("B", split),
            make_sample_run_id(
                "B", dataset, latent_dim, seed, sample_seed, n_samples, split
            ),
        )
        _add(
            "C",
            "C",
            None,
            make_sample_artifact_id("C", split),
            make_sample_run_id(
                "C", dataset, latent_dim, seed, sample_seed, n_samples, split
            ),
        )
        for alpha in alphas:
            label = f"F_alpha_{format_float(alpha)}"
            _add(
                label,
                "F",
                float(alpha),
                make_sample_artifact_id("F", split, alpha=alpha),
                make_sample_run_id(
                    "F",
                    dataset,
                    latent_dim,
                    seed,
                    sample_seed,
                    n_samples,
                    split,
                    alpha=alpha,
                ),
            )
        _add(
            "pca_B",
            "pca_B",
            1.0,
            make_sample_artifact_id("pca_B", split),
            make_sample_run_id(
                "pca_B", dataset, latent_dim, seed, sample_seed, n_samples, split
            ),
        )
    else:
        _add(
            "D",
            "D",
            None,
            make_sample_artifact_id("D", split),
            make_sample_run_id(
                "D", dataset, latent_dim, seed, sample_seed, n_samples, split
            ),
        )
        for alpha in alphas:
            label = f"E_alpha_{format_float(alpha)}"
            _add(
                label,
                "E",
                float(alpha),
                make_sample_artifact_id("E", split, alpha=alpha),
                make_sample_run_id(
                    "E",
                    dataset,
                    latent_dim,
                    seed,
                    sample_seed,
                    n_samples,
                    split,
                    alpha=alpha,
                ),
            )
        _add(
            "pca_D",
            "pca_D",
            1.0,
            make_sample_artifact_id("pca_D", split),
            make_sample_run_id(
                "pca_D", dataset, latent_dim, seed, sample_seed, n_samples, split
            ),
        )
    coords = {
        "dataset": dataset,
        "latent_dim": latent_dim,
        "seed": seed,
        "inflation": inflation,
        "match_mode": match_mode,
        "sig2_ref": float(sig2_ref),
        "sample_seed": int(sample_seed),
        "n_samples": int(n_samples),
        "split": split,
        "alphas": alphas,
        "flow_id": flow_id,
        "base_batch_id": base_batch_id,
        "y_batch_id": y_batch_id,
        "eval_id": eval_id,
    }
    return coords, targets


def _load_sample_target(
    target: dict[str, Any], coords: dict[str, Any]
) -> dict[str, Any]:
    run_dir: Path = target["run_dir"]
    run_id: str = target["run_id"]
    context = f"paired evaluation target {target['label']} run_id={run_id}"
    if not run_dir.is_dir():
        raise FlowError(f"missing sample run directory {run_dir} ({context})")
    report = verify_run(run_dir)
    if not report["ok"]:
        raise FlowError(
            f"sample run {run_id} at {run_dir} has invalid artifacts: "
            f"{format_problems(report['problems'])}"
        )
    manifest = _load_json_object(run_dir / "manifest.json", label="sample manifest")
    config_doc = _load_json_object(run_dir / "config.json", label="sample config")
    config = config_doc.get("config")
    if not isinstance(config, dict):
        raise FlowError(f"invalid sample config in {run_dir} ({context})")
    status = str(manifest.get("status"))
    if status not in (STATUS_OK, STATUS_NOT_EVALUABLE):
        raise FlowError(
            f"sample run {run_id} at {run_dir} has non-completed status "
            f"{status!r}: {manifest.get('reason', '')}"
        )
    if str(manifest.get("run_id", run_dir.name)) != run_id:
        raise FlowError(
            f"sample run id mismatch in {run_dir}: expected {run_id!r}, manifest "
            f"has {manifest.get('run_id')!r}"
        )
    expected_fields = {
        "dataset": coords["dataset"],
        "latent_dim": coords["latent_dim"],
        "seed": coords["seed"],
        "group": target["group"],
        "flow_id": coords["flow_id"],
        "split": coords["split"],
        "n_samples": coords["n_samples"],
        "sample_seed": coords["sample_seed"],
        "base_batch_id": coords["base_batch_id"],
        "y_batch_id": coords["y_batch_id"],
    }
    if coords.get("inflation") is not None:
        expected_fields["inflation"] = coords["inflation"]
    for name, expected in expected_fields.items():
        recorded = config.get(name, manifest.get({"latent_dim": "D"}.get(name, name)))
        if recorded is None or str(recorded) != str(expected):
            raise FlowError(
                f"sample run {run_id} at {run_dir} field {name} mismatch: "
                f"expected {expected!r}, recorded {recorded!r} ({context})"
            )
    recorded_sig2 = float(config.get("sig2_ref", manifest.get("sig2_ref", 0.0)) or 0.0)
    if not np.isclose(recorded_sig2, coords["sig2_ref"], rtol=1e-9, atol=0.0):
        raise FlowError(
            f"sample run {run_id} at {run_dir} sig2_ref mismatch: expected "
            f"{coords['sig2_ref']}, recorded {recorded_sig2} ({context})"
        )
    if target["alpha"] is not None:
        recorded_alpha = config.get("alpha", manifest.get("alpha"))
        if recorded_alpha is None or not np.isclose(
            float(recorded_alpha), float(target["alpha"]), rtol=0.0, atol=0.0
        ):
            raise FlowError(
                f"sample run {run_id} at {run_dir} alpha mismatch: expected "
                f"{target['alpha']}, recorded {recorded_alpha!r} ({context})"
            )
    if coords.get("match_mode") is not None:
        recorded_match_mode = config.get("match_mode", manifest.get("match_mode"))
        if recorded_match_mode is not None and str(recorded_match_mode) != str(
            coords["match_mode"]
        ):
            raise FlowError(
                f"sample run {run_id} at {run_dir} match_mode mismatch: expected "
                f"{coords['match_mode']!r}, recorded {recorded_match_mode!r} "
                f"({context})"
            )
    generated_images = np.ascontiguousarray(
        _load_finite_array(
            run_dir / "generated_images.npy",
            name="generated_images",
            context=context,
        ),
        dtype=np.float32,
    )
    reconstructed_images = np.ascontiguousarray(
        _load_finite_array(
            run_dir / "reconstructed_images.npy",
            name="reconstructed_images",
            context=context,
        ),
        dtype=np.float32,
    )
    sample_ids = np.ascontiguousarray(
        _load_finite_array(
            run_dir / "sample_ids.npy", name="sample_ids", context=context
        ),
        dtype=np.int64,
    )
    recon_ids = np.ascontiguousarray(
        _load_finite_array(
            run_dir / "reconstruction_sample_ids.npy",
            name="reconstruction_sample_ids",
            context=context,
        ),
        dtype=np.int64,
    )
    latents = np.ascontiguousarray(
        _load_finite_array(
            run_dir / "y_latents.npy", name="y_latents", context=context
        ),
        dtype=np.float32,
    )
    if generated_images.ndim != 4 or generated_images.shape[0] != coords["n_samples"]:
        raise FlowError(
            f"invalid generated_images shape {tuple(generated_images.shape)} in "
            f"sample run {run_id} at {run_dir} ({context})"
        )
    if sample_ids.ndim != 1 or len(sample_ids) != len(generated_images):
        raise FlowError(
            f"sample_ids shape mismatch in sample run {run_id} at {run_dir} ({context})"
        )
    if recon_ids.ndim != 1 or len(recon_ids) != len(reconstructed_images):
        raise FlowError(
            f"reconstruction_sample_ids shape mismatch in sample run {run_id} at "
            f"{run_dir} ({context})"
        )
    if latents.ndim != 2 or len(latents) != coords["n_samples"]:
        raise FlowError(
            f"y_latents shape mismatch in sample run {run_id} at {run_dir} ({context})"
        )
    timings = manifest.get("timings")
    if not isinstance(timings, dict):
        timings = {}
    return {
        **target,
        "manifest": manifest,
        "config": config,
        "status": status,
        "generated_images": generated_images,
        "reconstructed_images": reconstructed_images,
        "sample_ids": sample_ids,
        "reconstruction_sample_ids": recon_ids,
        "y_latents": latents,
        "timings": {str(key): float(value) for key, value in timings.items()},
        "base_batch_sha256": config.get(
            "base_batch_sha256", manifest.get("base_batch_sha256")
        ),
        "geometry_id": config.get("geometry_id", manifest.get("geometry_id")),
        "geometry_dir": config.get("geometry_dir", manifest.get("geometry_dir")),
        "neighborhood_id": config.get(
            "neighborhood_id", manifest.get("neighborhood_id")
        ),
        "geometry_comparison_evaluable": config.get(
            "geometry_comparison_evaluable",
            manifest.get("geometry_comparison_evaluable"),
        ),
        "geometry_not_evaluable": config.get(
            "geometry_not_evaluable", manifest.get("geometry_not_evaluable")
        ),
        "fallback_count": manifest.get("fallback_count", config.get("fallback_count")),
        "fallback_fraction": manifest.get(
            "fallback_fraction", config.get("fallback_fraction")
        ),
        "fallback_counts": manifest.get(
            "fallback_counts", config.get("fallback_counts")
        ),
        "fallback_fractions": manifest.get(
            "fallback_fractions", config.get("fallback_fractions")
        ),
        "reliable_count": manifest.get("reliable_count", config.get("reliable_count")),
        "reliable_fraction": manifest.get(
            "reliable_fraction", config.get("reliable_fraction")
        ),
        "codec_id": config.get("codec_id", manifest.get("codec_id")),
        "codec_weights_hash": config.get(
            "codec_weights_hash", manifest.get("codec_weights_hash")
        ),
        "match_mode": config.get("match_mode", manifest.get("match_mode")),
        "sig2_ref": config.get("sig2_ref", manifest.get("sig2_ref")),
        "sig2_actual": config.get("sig2_actual", manifest.get("sig2_actual")),
        "d_est": config.get("d_est", manifest.get("d_est")),
        "d_used": config.get("d_used", manifest.get("d_used")),
        "relative_codim": config.get("relative_codim", manifest.get("relative_codim")),
        "flow_id": config.get("flow_id", manifest.get("flow_id")),
        "y_batch_id": config.get("y_batch_id", manifest.get("y_batch_id")),
        "base_batch_id": config.get("base_batch_id", manifest.get("base_batch_id")),
    }


def _handle_evaluate_paired(args: argparse.Namespace) -> int:
    output_root = Path(args.output_root)
    logs_root = Path(args.logs_root)
    layout = Layout(output_root)
    coords, targets = _resolve_request(args, layout)
    dataset = coords["dataset"]
    latent_dim = coords["latent_dim"]
    seed = coords["seed"]
    split = coords["split"]
    eval_id = coords["eval_id"]
    run_dir = layout.evaluation_dir(dataset, latent_dim, seed, eval_id)
    run_id = eval_id
    if (
        args.skip_existing
        and not args.force
        and is_completed_run(
            run_dir, allowed_statuses=(STATUS_OK, STATUS_NOT_EVALUABLE)
        )
    ):
        report = verify_run(run_dir)
        if not report["ok"]:
            raise FlowError(
                f"existing evaluation run {run_dir} has invalid artifacts: "
                f"{format_problems(report['problems'])}"
            )
        print(f"skipping existing completed evaluation run: {run_dir}")
        return 0
    pr_k = int(args.k)
    if pr_k < 1:
        raise FlowError(f"--pr-k must be a positive integer, got {pr_k}")
    chunk_size = int(args.chunk_size)
    if chunk_size < 1:
        raise FlowError(f"--chunk-size must be a positive integer, got {chunk_size}")
    batch_size = int(args.batch_size)
    if batch_size < 1:
        raise FlowError(f"--batch-size must be a positive integer, got {batch_size}")
    memory_quantile = float(args.memory_quantile)
    if (
        not np.isfinite(memory_quantile)
        or memory_quantile < 0.0
        or memory_quantile > 1.0
    ):
        raise FlowError(
            f"--memory-quantile must be in [0, 1], got {args.memory_quantile!r}"
        )
    memory_train_samples = args.memory_train_samples
    if memory_train_samples is not None and int(memory_train_samples) < 1:
        raise FlowError("--memory-train-samples must be positive or omitted")
    memory_max_cases = int(args.memory_max_cases)
    if memory_max_cases < 0:
        raise FlowError("--memory-max-cases must be non-negative")
    png_max_images = int(args.png_max_images)
    if png_max_images < 1:
        raise FlowError("--png-max-images must be positive")
    codec_dir = (
        Path(args.codec_dir)
        if args.codec_dir is not None
        else layout.codec_dir(dataset, latent_dim, seed)
    )
    config = {
        "stage": "evaluate-paired",
        "dataset": dataset,
        "latent_dim": latent_dim,
        "seed": seed,
        "inflation": coords["inflation"],
        "match_mode": coords["match_mode"],
        "sig2_ref": float(coords["sig2_ref"]),
        "split": split,
        "flow_id": coords["flow_id"],
        "sample_seed": coords["sample_seed"],
        "n_samples": coords["n_samples"],
        "alphas": [float(value) for value in coords["alphas"]],
        "labels": [target["label"] for target in targets],
        "base_batch_id": coords["base_batch_id"],
        "y_batch_id": coords["y_batch_id"],
        "eval_id": eval_id,
        "codec_dir": str(codec_dir),
        "extractor_id": (
            args.extractor_id
            if args.extractor_id is not None
            else (MNIST_EXTRACTOR_ID if dataset == "mnist" else None)
        ),
        "extractor_dir": (
            str(Path(args.extractor_dir)) if args.extractor_dir is not None else None
        ),
        "pr_k": pr_k,
        "chunk_size": chunk_size,
        "batch_size": batch_size,
        "memory_quantile": memory_quantile,
        "memory_train_samples": (
            None if memory_train_samples is None else int(memory_train_samples)
        ),
        "memory_max_cases": memory_max_cases,
        "png_max_images": png_max_images,
        "data_root": args.data_root,
        "device": str(args.device),
    }
    inputs: dict[str, Any] = {
        "codec_dir": str(codec_dir),
        "sample_runs": {target["label"]: str(target["run_dir"]) for target in targets},
    }
    with RunContext(
        run_dir,
        stage="evaluate-paired",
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
            loaded = [_load_sample_target(target, coords) for target in targets]
            by_label = {item["label"]: item for item in loaded}
            reference_item = by_label["D" if coords["inflation"] == "nid" else "B"]
            base_sha = reference_item["base_batch_sha256"]
            if not base_sha:
                raise FlowError(
                    f"sample run {reference_item['run_id']} at "
                    f"{reference_item['run_dir']} is missing base_batch_sha256"
                )
            for item in loaded:
                if str(item["base_batch_sha256"]) != str(base_sha):
                    raise FlowError(
                        f"base_batch_sha256 mismatch for sample run "
                        f"{item['run_id']} at {item['run_dir']}: "
                        f"{item['base_batch_sha256']!r} vs {base_sha!r}"
                    )
                if not np.array_equal(item["sample_ids"], reference_item["sample_ids"]):
                    raise FlowError(
                        f"sample_ids mismatch for paired sample run "
                        f"{item['run_id']} at {item['run_dir']}"
                    )
                if (
                    item["generated_images"].shape
                    != reference_item["generated_images"].shape
                ):
                    raise FlowError(
                        f"generated_images shape mismatch for paired sample run "
                        f"{item['run_id']} at {item['run_dir']}"
                    )
                if not np.array_equal(
                    item["reconstruction_sample_ids"],
                    reference_item["reconstruction_sample_ids"],
                ):
                    raise FlowError(
                        f"reconstruction_sample_ids mismatch for paired sample run "
                        f"{item['run_id']} at {item['run_dir']}"
                    )
                if not np.allclose(
                    item["reconstructed_images"],
                    reference_item["reconstructed_images"],
                    rtol=0.0,
                    atol=1e-6,
                ):
                    raise FlowError(
                        f"reconstructed_images mismatch for paired sample run "
                        f"{item['run_id']} at {item['run_dir']}"
                    )
            geometry_group_names = (
                ("E", "pca_D") if coords["inflation"] == "nid" else ("F", "pca_B")
            )
            geometry_rows = [
                item for item in loaded if item["group"] in geometry_group_names
            ]
            geometry_ids = {str(item["geometry_id"]) for item in geometry_rows}
            neighborhood_ids = {str(item["neighborhood_id"]) for item in geometry_rows}
            if len(geometry_ids) != 1 or None in geometry_ids or "None" in geometry_ids:
                raise FlowError(
                    f"paired geometric sample runs must share one geometry_id, got "
                    f"{sorted(geometry_ids)}"
                )
            if (
                len(neighborhood_ids) != 1
                or None in neighborhood_ids
                or "None" in neighborhood_ids
            ):
                raise FlowError(
                    f"paired geometric sample runs must share one neighborhood_id, "
                    f"got {sorted(neighborhood_ids)}"
                )
            geometry_id = next(iter(geometry_ids))
            neighborhood_id = next(iter(neighborhood_ids))
            geometry_dir: Path | None = None
            if getattr(args, "geometry_dir", None) is not None:
                geometry_dir = Path(args.geometry_dir)
            else:
                from_item = next(
                    (
                        item["geometry_dir"]
                        for item in geometry_rows
                        if item["geometry_dir"] is not None
                        and str(item["geometry_dir"]) not in ("", "None")
                    ),
                    None,
                )
                if from_item is not None:
                    geometry_dir = Path(str(from_item))
                else:
                    candidate = layout.geometry_dir(
                        dataset, latent_dim, seed, geometry_id
                    )
                    if candidate.is_dir():
                        geometry_dir = candidate
            if geometry_dir is None or not geometry_dir.is_dir():
                raise FlowError(
                    f"missing geometry directory for paired evaluation: {geometry_dir}"
                )

            codec_started = time.perf_counter()
            try:
                loaded_codec = load_codec(codec_dir, device="cpu")
            except CodecError as exc:
                raise FlowError(
                    f"failed to load codec from {codec_dir}: {exc}"
                ) from exc
            for item in loaded:
                recorded_hash = item["codec_weights_hash"]
                if recorded_hash and str(recorded_hash) != loaded_codec.weights_hash:
                    raise FlowError(
                        f"codec weights_hash mismatch for sample run {item['run_id']} "
                        f"at {item['run_dir']}: sample records {recorded_hash}, "
                        f"codec has {loaded_codec.weights_hash}"
                    )
            codec_s = float(time.perf_counter() - codec_started)

            memory_split_started = time.perf_counter()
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
                    context=f"paired evaluation {run_id}",
                )
            except NeighborError as exc:
                raise FlowError(
                    f"memory split loading failed for paired evaluation {run_id}: {exc}"
                ) from exc
            memory_split_s = float(time.perf_counter() - memory_split_started)
            reference_images = memory_splits["heldout_images"]
            reference_ids = memory_splits["heldout_ids"]
            id_to_index = {
                int(sample_id): index
                for index, sample_id in enumerate(reference_ids.tolist())
            }
            recon_ids = reference_item["reconstruction_sample_ids"]
            missing_recon = [
                int(sample_id)
                for sample_id in recon_ids
                if int(sample_id) not in id_to_index
            ]
            if missing_recon:
                raise FlowError(
                    f"reconstruction ids {missing_recon[:5]} are not present in "
                    f"reference split {split!r} for paired evaluation {run_id}"
                )
            reconstruction_reference_images = np.ascontiguousarray(
                reference_images[[id_to_index[int(value)] for value in recon_ids]],
                dtype=np.float32,
            )

            try:
                library_doc = verify_codec_banks(
                    feature_train_ids=memory_splits["train_ids"],
                    codec_dir=codec_dir,
                    geometry_dir=geometry_dir,
                    context=f"paired evaluation {run_id}",
                )
            except NeighborError as exc:
                raise FlowError(
                    f"library verification failed for paired evaluation {run_id}: {exc}"
                ) from exc

            if args.extractor_dir is not None:
                extractor_dir = Path(args.extractor_dir)
                expected_extractor_id = args.extractor_id
            else:
                extractor_id = (
                    args.extractor_id
                    if args.extractor_id is not None
                    else (MNIST_EXTRACTOR_ID if dataset == "mnist" else None)
                )
                if extractor_id is None:
                    raise FlowError(
                        f"no default feature extractor for dataset {dataset!r}; "
                        "pass --extractor-dir"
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
                    f"failed to load frozen extractor from {extractor_dir}: {exc}"
                ) from exc

            feature_started = time.perf_counter()
            try:
                reference_features = extractor.extract(
                    reference_images,
                    batch_size=batch_size,
                    context=f"paired evaluation {run_id} reference features",
                )
                reconstruction_features = extractor.extract(
                    reference_item["reconstructed_images"],
                    batch_size=batch_size,
                    context=f"paired evaluation {run_id} reconstruction features",
                )
                reconstruction_reference_features = extractor.extract(
                    reconstruction_reference_images,
                    batch_size=batch_size,
                    context=(
                        f"paired evaluation {run_id} reconstruction reference features"
                    ),
                )
                generated_features: dict[str, np.ndarray] = {}
                for item in loaded:
                    generated_features[item["label"]] = extractor.extract(
                        item["generated_images"],
                        batch_size=batch_size,
                        context=(
                            f"paired evaluation {run_id} {item['label']} features"
                        ),
                    )
            except ExtractorError as exc:
                raise FlowError(
                    f"feature extraction failed for paired evaluation {run_id}: {exc}"
                ) from exc
            feature_seconds = float(time.perf_counter() - feature_started)

            metrics_started = time.perf_counter()
            extractor_info = {
                "extractor_id": extractor.extractor_id,
                "version": extractor.version,
                "feature_dim": int(extractor.feature_dim),
                "weights_hash": extractor.weights_hash,
                "weights_sha256": extractor.weights_sha256,
                "preprocessing": extractor.preprocessing,
                "extractor_dir": str(extractor_dir),
            }
            group_docs: dict[str, Any] = {}
            try:
                for item in loaded:
                    label = item["label"]
                    computed = distribution_metrics(
                        generated_features[label],
                        reference_features,
                        reconstruction_features=reconstruction_features,
                        reconstruction_reference_features=(
                            reconstruction_reference_features
                        ),
                        k=pr_k,
                        chunk_size=chunk_size,
                        context=(
                            f"paired evaluation {run_id} sample_run={item['run_id']}"
                        ),
                    )
                    validate_metric_values(
                        computed,
                        context=(
                            f"paired evaluation {run_id} sample_run={item['run_id']}"
                        ),
                    )
                    sample_timings = dict(item["timings"])
                    fallback_counts = dict(item["fallback_counts"] or {})
                    group_docs[label] = {
                        "label": label,
                        "group": item["group"],
                        "alpha": item["alpha"],
                        "sample_run_id": item["run_id"],
                        "sample_run_dir": str(item["run_dir"]),
                        "sample_status": item["status"],
                        "n_samples": len(item["generated_images"]),
                        "flow_id": item["flow_id"],
                        "y_batch_id": item["y_batch_id"],
                        "base_batch_id": item["base_batch_id"],
                        "match_mode": item["match_mode"],
                        "sig2_ref": item["sig2_ref"],
                        "sig2_actual": item["sig2_actual"],
                        "d_est": item["d_est"],
                        "d_used": item["d_used"],
                        "relative_codim": item["relative_codim"],
                        "geometry_id": item["geometry_id"],
                        "geometry_dir": (
                            None
                            if item["geometry_dir"] is None
                            else str(item["geometry_dir"])
                        ),
                        "neighborhood_id": item["neighborhood_id"],
                        "geometry_comparison_evaluable": item[
                            "geometry_comparison_evaluable"
                        ],
                        "geometry_not_evaluable": item["geometry_not_evaluable"],
                        "fallback_count": item["fallback_count"],
                        "fallback_fraction": item["fallback_fraction"],
                        "fallback_counts": fallback_counts,
                        "fallback_fractions": item["fallback_fractions"],
                        "reliable_count": item["reliable_count"],
                        "reliable_fraction": item["reliable_fraction"],
                        "frechet_distance": computed["frechet_distance"],
                        "precision": computed["precision"],
                        "recall": computed["recall"],
                        "coverage": computed["coverage"],
                        "reconstruction_frechet_distance": computed[
                            "reconstruction_frechet_distance"
                        ],
                        "pr_k": computed["k"],
                        "k": computed["k"],
                        "covered_generated": computed["covered_generated"],
                        "covered_reference": computed["covered_reference"],
                        "feature_dim": computed["feature_dim"],
                        "sample_timings": sample_timings,
                        "timings": {
                            "retrieval_s": float(
                                sample_timings.get("retrieval_s", 0.0)
                            ),
                            "local_pca_s": float(
                                sample_timings.get("local_pca_s", 0.0)
                            ),
                            "gradient_s": float(sample_timings.get("gradient_s", 0.0)),
                            "score_s": float(sample_timings.get("score_s", 0.0)),
                            "update_s": float(sample_timings.get("update_s", 0.0)),
                            "decode_s": float(sample_timings.get("decode_s", 0.0)),
                            "sampling_pipeline_s": float(
                                sample_timings.get("sampling_pipeline_s", 0.0)
                            ),
                            "sample_e2e_s": float(sample_timings.get("e2e_s", 0.0)),
                        },
                    }
            except MetricError as exc:
                raise FlowError(
                    f"metric computation failed for paired evaluation {run_id}: {exc}"
                ) from exc
            metrics_seconds = float(time.perf_counter() - metrics_started)

            memory_started = time.perf_counter()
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
                    context=f"paired evaluation {run_id}",
                )
            except (NeighborError, ExtractorError) as exc:
                raise FlowError(
                    f"memory reference cache loading failed for paired evaluation "
                    f"{run_id}: {exc}"
                ) from exc
            if not np.array_equal(
                memory_reference.train_ids, memory_splits["train_ids"]
            ):
                raise FlowError(
                    f"memory cache training IDs do not match split IDs for paired "
                    f"evaluation {run_id}"
                )
            if not np.array_equal(memory_reference.heldout_ids, reference_ids):
                raise FlowError(
                    f"memory cache held-out IDs do not match reference split IDs for "
                    f"paired evaluation {run_id}"
                )
            try:
                memory_analysis = analyze_memory(
                    generated_features,
                    memory_reference.heldout_features,
                    memory_reference.train_features,
                    train_ids=memory_reference.train_ids,
                    heldout_ids=memory_reference.heldout_ids,
                    generated_sample_ids={
                        item["label"]: item["sample_ids"] for item in loaded
                    },
                    memory_quantile=memory_quantile,
                    max_cases=memory_max_cases,
                    extractor_info=extractor_info,
                    heldout_result=memory_reference.heldout_distance_result(),
                    context=f"paired evaluation {run_id}",
                )
            except NeighborError as exc:
                raise FlowError(
                    f"memory analysis failed for paired evaluation {run_id}: {exc}"
                ) from exc
            memory_doc = dict(memory_analysis.report)
            memory_doc.update(
                {
                    "split": split,
                    "heldout_split": split,
                    "geometry_id": geometry_id,
                    "geometry_dir": str(geometry_dir),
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
            validate_metric_values(
                memory_doc, context=f"paired evaluation {run_id} memory"
            )
            memory_arrays_payload: dict[str, np.ndarray] = {
                "heldout_distances": memory_analysis.heldout.distances.astype(
                    np.float32
                ),
                "heldout_neighbor_ids": memory_analysis.heldout.neighbor_ids.astype(
                    np.int64
                ),
                "heldout_sample_ids": memory_splits["heldout_ids"].astype(np.int64),
            }
            used_keys: set[str] = set()
            array_keys: dict[str, dict[str, str]] = {}
            for label in sorted(group_docs):
                safe = _safe_key(label, used_keys)
                group_result = memory_analysis.groups[label]
                memory_arrays_payload[f"generated_distances_{safe}"] = (
                    group_result.distances.astype(np.float32)
                )
                memory_arrays_payload[f"generated_neighbor_ids_{safe}"] = (
                    group_result.neighbor_ids.astype(np.int64)
                )
                memory_arrays_payload[f"generated_sample_ids_{safe}"] = (
                    memory_analysis.group_sample_ids[label].astype(np.int64)
                )
                array_keys[label] = {
                    "safe_key": safe,
                    "generated_distances": f"generated_distances_{safe}",
                    "generated_neighbor_ids": f"generated_neighbor_ids_{safe}",
                    "generated_sample_ids": f"generated_sample_ids_{safe}",
                }
            memory_doc["array_keys"] = array_keys
            memory_arrays_path = run_dir / "memory_distances.npz"
            atomic_save_npz(memory_arrays_path, **memory_arrays_payload)
            ctx.record("memory_distances", memory_arrays_path)
            memory_distance_plot = render_memory_distance_plot(
                memory_analysis, run_dir / "memory_distances.png"
            )
            ctx.record("memory_distance_plot", memory_distance_plot)
            example_group = min(
                group_docs,
                key=lambda label: (
                    -int(memory_doc["groups"][label]["memory"]["flagged_count"]),
                    label,
                ),
            )
            memory_examples_plot = render_memory_examples_png(
                memory_analysis,
                generated_images_by_group={
                    item["label"]: item["generated_images"] for item in loaded
                },
                heldout_images=reference_images,
                train_images=memory_splits["train_images"],
                path=run_dir / "memory_examples.png",
                group=example_group,
                max_examples=min(8, png_max_images),
                context=f"paired evaluation {run_id} memory examples",
            )
            ctx.record("memory_examples_plot", memory_examples_plot)
            memory_doc["examples_group"] = example_group
            ctx.write_json_artifact("memory_json", "memory.json", memory_doc)
            ctx.write_json_artifact(
                "library_verification", "library_verification.json", library_doc
            )
            memory_seconds = float(time.perf_counter() - memory_started)

            # Paired images and arrays aligned by shared sample IDs.
            paired_png_path = save_paired_image_grid(
                {item["label"]: item["generated_images"] for item in loaded},
                run_dir / "paired_samples.png",
                max_images=png_max_images,
                context=f"paired samples {run_id}",
            )
            ctx.record("paired_samples_png", paired_png_path)
            paired_payload: dict[str, np.ndarray] = {
                "sample_ids": np.ascontiguousarray(
                    reference_item["sample_ids"], dtype=np.int64
                )
            }
            paired_keys: dict[str, dict[str, str]] = {}
            used_paired: set[str] = set()
            for item in loaded:
                label = item["label"]
                safe = _safe_key(label, used_paired)
                paired_payload[f"images_{safe}"] = np.ascontiguousarray(
                    item["generated_images"], dtype=np.float32
                )
                paired_payload[f"latents_{safe}"] = np.ascontiguousarray(
                    item["y_latents"], dtype=np.float32
                )
                paired_keys[label] = {
                    "safe_key": safe,
                    "images": f"images_{safe}",
                    "latents": f"latents_{safe}",
                }
            paired_arrays_path = run_dir / "paired_arrays.npz"
            atomic_save_npz(paired_arrays_path, **paired_payload)
            ctx.record("paired_arrays", paired_arrays_path)

            for role, filename, array in (
                ("reference_features", "reference_features.npy", reference_features),
                (
                    "reconstruction_features",
                    "reconstruction_features.npy",
                    reconstruction_features,
                ),
                (
                    "memory_train_features",
                    "memory_train_features.npy",
                    memory_reference.train_features,
                ),
            ):
                path = run_dir / filename
                atomic_save_npy(path, np.ascontiguousarray(array, dtype=np.float32))
                ctx.record(role, path)
            for label, features in generated_features.items():
                safe = "".join(ch if ch.isalnum() else "_" for ch in label)
                path = run_dir / f"generated_features_{safe}.npy"
                atomic_save_npy(path, np.ascontiguousarray(features, dtype=np.float32))
                ctx.record(f"generated_features_{safe}", path)

            e2e_seconds = float(time.perf_counter() - handler_started)
            timings = {
                "codec_load_s": codec_s,
                "memory_split_load_s": memory_split_s,
                "feature_extraction_s": feature_seconds,
                "metrics_s": metrics_seconds,
                "memory_s": memory_seconds,
                "e2e_s": e2e_seconds,
            }
            for name, seconds in timings.items():
                if not np.isfinite(seconds) or seconds < 0.0:
                    raise FlowError(
                        f"invalid timing {name}={seconds!r} in paired evaluation {run_id}"
                    )
                ctx.add_timing(name, seconds)

            geometry_evaluable = all(
                doc["geometry_comparison_evaluable"] is not False
                for doc in group_docs.values()
            )
            not_evaluable = not geometry_evaluable
            paired_doc = {
                "labels": sorted(group_docs),
                "sample_ids": [int(value) for value in reference_item["sample_ids"]],
                "base_batch_id": coords["base_batch_id"],
                "base_batch_sha256": base_sha,
                "y_batch_id": coords["y_batch_id"],
                "array_keys": paired_keys,
                "files": {
                    "samples_png": "paired_samples.png",
                    "arrays_npz": "paired_arrays.npz",
                },
            }
            metrics_doc: dict[str, Any] = {
                "stage": "evaluate-paired",
                "dataset": dataset,
                "D": latent_dim,
                "seed": seed,
                "inflation": coords["inflation"],
                "match_mode": coords["match_mode"],
                "flow_id": coords["flow_id"],
                "sig2_ref": float(coords["sig2_ref"]),
                "sig2_actual": float(
                    reference_item["config"].get("sig2_actual", coords["sig2_ref"])
                    or coords["sig2_ref"]
                ),
                "split": split,
                "sample_seed": coords["sample_seed"],
                "n_samples": coords["n_samples"],
                "alphas": [float(value) for value in coords["alphas"]],
                "base_batch_id": coords["base_batch_id"],
                "base_batch_sha256": base_sha,
                "y_batch_id": coords["y_batch_id"],
                "codec_id": loaded_codec.model_id,
                "codec_dir": str(codec_dir),
                "codec_weights_hash": loaded_codec.weights_hash,
                "extractor_id": extractor.extractor_id,
                "extractor_version": extractor.version,
                "extractor_dir": str(extractor_dir),
                "extractor_weights_sha256": extractor.weights_sha256,
                "extractor_weights_hash": extractor.weights_hash,
                "extractor_preprocessing": extractor.preprocessing,
                "geometry_id": geometry_id,
                "geometry_dir": str(geometry_dir),
                "neighborhood_id": neighborhood_id,
                "geometry_comparison_evaluable": bool(geometry_evaluable),
                "not_evaluable": bool(not_evaluable),
                "reference": {
                    "split": split,
                    "split_id": memory_splits["split_id"],
                    "split_seed": memory_splits["split_seed"],
                    "data_root": memory_splits["data_root"],
                    "n_samples": len(reference_images),
                    "sample_ids_sha256": sha256_bytes(
                        np.ascontiguousarray(reference_ids, dtype="<i8").tobytes()
                    ),
                },
                "labels": sorted(group_docs),
                "groups": {key: group_docs[key] for key in sorted(group_docs)},
                "paired": paired_doc,
                "memory": memory_doc,
                "library_verification": library_doc,
                "pr_k": pr_k,
                "chunk_size": chunk_size,
                "feature_dim": int(reference_features.shape[1]),
                "finite": True,
                "timings": timings,
                "config_hash": ctx.config_hash,
            }
            validate_metric_values(
                metrics_doc, context=f"paired evaluation {run_id} final metrics"
            )
            ctx.write_json_artifact("metrics", "metrics.json", metrics_doc)
            csv_rows: list[dict[str, Any]] = []
            for label in sorted(group_docs):
                doc = group_docs[label]
                fallback_counts = doc.get("fallback_counts") or {}
                row = {
                    "label": label,
                    "group": doc["group"],
                    "alpha": doc["alpha"],
                    "sample_run_id": doc["sample_run_id"],
                    "sample_status": doc["sample_status"],
                    "n_samples": doc["n_samples"],
                    "geometry_id": doc["geometry_id"],
                    "neighborhood_id": doc["neighborhood_id"],
                    "geometry_comparison_evaluable": doc[
                        "geometry_comparison_evaluable"
                    ],
                    "reliable_count": doc["reliable_count"],
                    "reliable_fraction": doc["reliable_fraction"],
                    "fallback_count": doc["fallback_count"],
                    "fallback_fraction": doc["fallback_fraction"],
                    "fallback_too_far": fallback_counts.get("too_far"),
                    "fallback_rank_deficient": fallback_counts.get("rank_deficient"),
                    "fallback_unstable": fallback_counts.get("unstable"),
                    "fallback_no_normal_space": fallback_counts.get("no_normal_space"),
                    "frechet_distance": doc["frechet_distance"],
                    "precision": doc["precision"],
                    "recall": doc["recall"],
                    "coverage": doc["coverage"],
                    "reconstruction_frechet_distance": doc[
                        "reconstruction_frechet_distance"
                    ],
                    "extractor_id": extractor.extractor_id,
                    **{
                        key: doc["timings"].get(key)
                        for key in (
                            "retrieval_s",
                            "local_pca_s",
                            "gradient_s",
                            "score_s",
                            "update_s",
                            "decode_s",
                            "sampling_pipeline_s",
                            "sample_e2e_s",
                        )
                    },
                    "evaluation_e2e_s": e2e_seconds,
                }
                csv_rows.append(row)
            csv_path = rows_to_csv(
                run_dir / "paired_metrics.csv",
                csv_rows,
                columns=list(PAIRED_CSV_COLUMNS),
            )
            ctx.record("paired_metrics_csv", csv_path)

            if not_evaluable:
                ctx.set_status(
                    STATUS_NOT_EVALUABLE,
                    reason="geometry comparison not evaluable for paired sample runs",
                    exit_code=0,
                )
                status_label = STATUS_NOT_EVALUABLE
            else:
                ctx.set_status(STATUS_OK, exit_code=0)
                status_label = STATUS_OK
            manifest_group_label = (
                "D,E(alphas),pca_D"
                if coords["inflation"] == "nid"
                else "B,C,F(alphas),pca_B"
            )
            reference_sig2_actual = (
                reference_item["config"].get("sig2_actual", coords["sig2_ref"])
                or coords["sig2_ref"]
            )
            ctx.update_manifest(
                dataset=dataset,
                D=latent_dim,
                seed=seed,
                group=manifest_group_label,
                inflation=coords["inflation"],
                match_mode=coords["match_mode"],
                sig2_ref=float(coords["sig2_ref"]),
                sig2_actual=float(reference_sig2_actual),
                split=split,
                flow_id=coords["flow_id"],
                sample_seed=coords["sample_seed"],
                n_samples=coords["n_samples"],
                labels=sorted(group_docs),
                alphas=[float(value) for value in coords["alphas"]],
                codec_id=loaded_codec.model_id,
                codec_dir=str(codec_dir),
                extractor_id=extractor.extractor_id,
                extractor_version=extractor.version,
                extractor_weights_sha256=extractor.weights_sha256,
                geometry_id=geometry_id,
                geometry_dir=str(geometry_dir),
                neighborhood_id=neighborhood_id,
                geometry_comparison_evaluable=bool(geometry_evaluable),
                not_evaluable=bool(not_evaluable),
                base_batch_id=coords["base_batch_id"],
                base_batch_sha256=base_sha,
                y_batch_id=coords["y_batch_id"],
                memory_flagged_count=sum(
                    int(memory_doc["groups"][label]["memory"]["flagged_count"])
                    for label in memory_doc["groups"]
                ),
                memory_quantile=memory_quantile,
                library_verification_ok=library_doc["ok"],
                finite=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"evaluation run {run_id} at {run_dir} failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        print(
            f"evaluate-paired {run_id} status={status_label} "
            f"groups={len(metrics_doc['groups'])} run_dir={run_dir}"
        )
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "evaluate-paired",
        help=(
            "Paired evaluation of B, C, F(alphas) and pca_B sample runs with "
            "feature metrics, paired artifacts and training-memory diagnostics"
        ),
    )
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--inflation",
        choices=("iid", "nid"),
        default="iid",
        help="Sample family to evaluate: iid (B/C/F/pca_B) or nid (D/E/pca_D)",
    )
    parser.add_argument(
        "--match-mode",
        default=None,
        help="NID variance matching mode (matched_energy or matched_variance)",
    )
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
    parser.add_argument("--alphas", default=None)
    parser.add_argument("--geometry-id", default=None)
    parser.add_argument("--geometry-dir", default=None)
    parser.add_argument("--eval-id", default=None)
    parser.add_argument("--codec-dir", default=None)
    parser.add_argument("--extractor-id", default=None)
    parser.add_argument("--extractor-dir", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--pr-k", dest="k", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--png-max-images", type=int, default=16)
    parser.add_argument("--memory-quantile", type=float, default=0.05)
    parser.add_argument("--memory-train-samples", type=int, default=None)
    parser.add_argument("--memory-max-cases", type=int, default=10)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--logs-root", default=str(DEFAULT_LOGS_ROOT))
    parser.add_argument("--job-tag", default=None)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--device", default="auto")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--force", action="store_true")
    existing.add_argument("--skip-existing", action="store_true")
    parser.set_defaults(handler=_handle_evaluate_paired)


__all__ = ["default_paired_eval_id", "register"]
