"""CLI command: latent-space geometry and retrieval reliability diagnostics.

Usage::

    python -m image_generation geometry \
        --dataset mnist --latent-dim 32 --seed 0 \
        [--codec-dir PATH] --output-root ... --logs-root ... --job-tag ...

Reads frozen codec artifacts (normalized train/val/test latents, sample IDs,
normalization and split metadata), builds a train-only latent bank with a
persisted exact k-d tree index, estimates global intrinsic dimension with
TwoNN, runs multi-scale local PCA, calibrates reliability thresholds on the
validation split, classifies constructed unreliable cases and writes example
query/neighbor tables and a PNG.  Labels are never read.  Codec artifact or
weight failures are localized to the geometry run directory and fail non-zero.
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
    STATUS_FAILED,
    STATUS_NOT_EVALUABLE,
    STATUS_OK,
    Layout,
    RunContext,
    rows_to_csv,
    verify_run,
)
from image_generation.common import (
    atomic_save_npz,
    resolve_device,
)
from image_generation.geometry import ROUNDING_RULES
from image_generation.latent_geometry import (
    LatentGeometryError,
    build_latent_bank_from_artifacts,
    diagnose_latent_geometry,
    load_codec_latent_artifacts,
    make_geometry_id,
    render_examples_png,
    select_validation_queries,
    validate_training_bank,
)

DEFAULT_K_VALUES: tuple[int, ...] = (16, 32, 64)

RELIABILITY_COLUMNS = (
    "scope",
    "total",
    "reliable_count",
    "reliable_fraction",
    "unreliable_count",
    "unreliable_fraction",
    "not_evaluable",
    "count_ok",
    "count_rank_deficient",
    "count_too_far",
    "count_unstable",
    "count_no_normal_space",
    "fraction_ok",
    "fraction_rank_deficient",
    "fraction_too_far",
    "fraction_unstable",
    "fraction_no_normal_space",
)

QUERY_COLUMNS = (
    "case_set",
    "target",
    "scope",
    "query_index",
    "query_id",
    "reliable",
    "reason",
    "kth_distance",
    "max_kth_distance",
    "direction_change_degrees",
    "max_direction_change_degrees",
    "numerical_rank",
    "tangent_dim",
    "ambient_dim",
)

MULTISCALE_COLUMNS = (
    "split",
    "k",
    "n_queries",
    "kth_distance_min",
    "kth_distance_p25",
    "kth_distance_median",
    "kth_distance_p90",
    "kth_distance_max",
    "numerical_rank_min",
    "numerical_rank_median",
    "numerical_rank_max",
    "rank_deficient_count",
    "rank_deficient_fraction",
    "tangent_cross_scale_median_degrees",
    "tangent_cross_scale_p90_degrees",
    "normal_cross_scale_median_degrees",
    "normal_cross_scale_p90_degrees",
    "is_reference_k",
    "tangent_dim",
    "ambient_dim",
    "relative_tolerance",
)


def _normalize_dataset(name: str) -> str:
    key = str(name).lower()
    if key == "cifar-10":
        return "cifar10"
    return key


def _parse_k_list(raw: Any) -> list[int]:
    if raw is None:
        return list(DEFAULT_K_VALUES)
    tokens: list[str] = []
    for item in raw:
        tokens.extend(part.strip() for part in str(item).split(",") if part.strip())
    if not tokens:
        raise ValueError("--k-list must contain at least one positive integer")
    values: list[int] = []
    for token in tokens:
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(
                f"invalid --k-list entry {token!r}; expected integers"
            ) from exc
        if value < 2:
            raise ValueError(f"--k-list entries must be >= 2, got {value}")
        values.append(value)
    if len(set(values)) != len(values):
        raise ValueError("--k-list must not contain duplicates")
    return sorted(values)


def _validate_common_args(args: argparse.Namespace, k_values: list[int]) -> int:
    if int(args.latent_dim) < 1:
        raise ValueError(f"--latent-dim must be positive, got {args.latent_dim}")
    quantile = float(args.val_quantile)
    if not np.isfinite(quantile) or quantile < 0.0 or quantile > 1.0:
        raise ValueError("--val-quantile must be finite and in [0, 1]")
    tolerance = float(args.relative_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("--relative-tolerance must be finite and non-negative")
    if int(args.twonn_bootstrap) < 0:
        raise ValueError("--twonn-bootstrap must be non-negative")
    if int(args.n_example_neighbors) < 1:
        raise ValueError("--n-example-neighbors must be positive")
    if int(args.n_examples) < 1:
        raise ValueError("--n-examples must be positive")
    if int(args.n_far_cases) < 0:
        raise ValueError("--n-far-cases must be non-negative")
    if int(args.timing_max_queries) < 0:
        raise ValueError("--timing-max-queries must be non-negative")
    for name in ("max_train_samples", "max_val_samples"):
        value = getattr(args, name)
        if value is not None and int(value) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive or omitted")
    if args.reference_k is None:
        return k_values[-1]
    reference = int(args.reference_k)
    if reference not in k_values:
        raise ValueError(
            f"--reference-k={reference} must be one of --k-list={k_values}"
        )
    return reference


def _build_config(
    args: argparse.Namespace,
    dataset_name: str,
    codec_dir: Path,
    k_values: list[int],
    reference_k: int,
    binding: Any | None,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "stage": "geometry",
        "dataset": dataset_name,
        "latent_dim": int(args.latent_dim),
        "seed": int(args.seed),
        "codec_dir": str(codec_dir),
        "k_values": [int(k) for k in k_values],
        "reference_k": int(reference_k),
        "rounding_rule": str(args.rounding_rule),
        "val_quantile": float(args.val_quantile),
        "relative_tolerance": float(args.relative_tolerance),
        "twonn_bootstrap": int(args.twonn_bootstrap),
        "timing_max_queries": int(args.timing_max_queries),
        "n_example_neighbors": int(args.n_example_neighbors),
        "n_examples": int(args.n_examples),
        "n_far_cases": int(args.n_far_cases),
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "device": str(args.device),
        "preprocessing": "frozen codec normalized latents (train-only bank)",
        "codec_id": binding.codec_id if binding is not None else None,
        "codec_weights_hash": binding.weights_hash if binding is not None else None,
        "normalization_id": (binding.normalization_id if binding is not None else None),
        "normalization_scale": (
            float(binding.normalization_scale) if binding is not None else None
        ),
        "normalization_s2": (
            float(binding.normalization_s2) if binding is not None else None
        ),
        "split_id": binding.split_id if binding is not None else None,
        "split_seed": binding.split_seed if binding is not None else None,
    }
    return config


def _is_completed_run(run_dir: Path) -> bool:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return manifest.get("status") in {STATUS_OK, STATUS_NOT_EVALUABLE}


def _reliability_rows(result: Any) -> list[dict[str, Any]]:
    def _row(
        scope: str, summary: dict[str, Any], not_evaluable: bool
    ) -> dict[str, Any]:
        counts = dict(summary.get("counts", {}))
        fractions = dict(summary.get("fractions", {}))
        return {
            "scope": scope,
            "total": int(summary.get("total", summary.get("count", 0))),
            "reliable_count": int(summary.get("reliable_count", 0)),
            "reliable_fraction": float(summary.get("reliable_fraction", 0.0)),
            "unreliable_count": int(summary.get("unreliable_count", 0)),
            "unreliable_fraction": float(summary.get("unreliable_fraction", 0.0)),
            "not_evaluable": bool(not_evaluable),
            "count_ok": int(counts.get("ok", 0)),
            "count_rank_deficient": int(counts.get("rank_deficient", 0)),
            "count_too_far": int(counts.get("too_far", 0)),
            "count_unstable": int(counts.get("unstable", 0)),
            "count_no_normal_space": int(counts.get("no_normal_space", 0)),
            "fraction_ok": float(fractions.get("ok", 0.0)),
            "fraction_rank_deficient": float(fractions.get("rank_deficient", 0.0)),
            "fraction_too_far": float(fractions.get("too_far", 0.0)),
            "fraction_unstable": float(fractions.get("unstable", 0.0)),
            "fraction_no_normal_space": float(fractions.get("no_normal_space", 0.0)),
        }

    reliability = result.reliability
    rows = [
        _row(
            "validation",
            reliability["validation"],
            bool(reliability.get("not_evaluable", False)),
        ),
        _row(
            "constructed",
            reliability["constructed"],
            bool(reliability["constructed"].get("not_evaluable", False)),
        ),
    ]
    for target, summary in reliability["constructed"].get("by_target", {}).items():
        rows.append(
            _row(
                f"constructed_{target}",
                summary,
                bool(reliability.get("not_evaluable", False)),
            )
        )
    return rows


def _handle_geometry(args: argparse.Namespace) -> int:
    dataset_name = _normalize_dataset(args.dataset)
    if dataset_name not in {"mnist", "cifar10"}:
        raise ValueError(f"unsupported dataset: {args.dataset!r}")
    latent_dim = int(args.latent_dim)
    seed = int(args.seed)
    k_values = _parse_k_list(args.k_list)
    reference_k = _validate_common_args(args, k_values)
    layout = Layout(args.output_root)
    logs_root = Path(args.logs_root)
    codec_dir = (
        Path(args.codec_dir)
        if args.codec_dir is not None
        else layout.codec_dir(dataset_name, latent_dim, seed)
    )
    try:
        device = resolve_device(args.device)
    except Exception as exc:
        raise RuntimeError(f"failed to resolve device {args.device!r}: {exc}") from exc

    handler_started = time.perf_counter()
    load_started = time.perf_counter()
    artifacts = None
    load_error: Exception | None = None
    try:
        artifacts = load_codec_latent_artifacts(
            codec_dir,
            dataset=dataset_name,
            latent_dim=latent_dim,
        )
    except Exception as exc:  # noqa: BLE001
        load_error = exc
    load_s = time.perf_counter() - load_started

    if artifacts is None:
        assert load_error is not None
        config = _build_config(
            args, dataset_name, codec_dir, k_values, reference_k, binding=None
        )
        geometry_id = make_geometry_id(dataset_name, latent_dim, seed, config)
        config["geometry_id"] = geometry_id
        run_dir = layout.geometry_dir(dataset_name, latent_dim, seed, geometry_id)
        message = (
            f"geometry run {geometry_id} at {run_dir} failed: "
            f"{type(load_error).__name__}: {load_error}"
        )
        with RunContext(
            run_dir,
            stage="geometry",
            run_id=geometry_id,
            config=config,
            inputs={
                "codec_dir": str(codec_dir),
                "failed_stage": "load_codec_artifacts",
            },
            logs_root=logs_root,
            job_tag=args.job_tag,
            worker=args.worker,
            device=device,
            force=args.force,
        ) as ctx:
            ctx.update_manifest(
                dataset=dataset_name,
                D=latent_dim,
                seed=seed,
                codec_dir=str(codec_dir),
            )
            ctx.set_status(STATUS_FAILED, reason=message, exit_code=1)
            raise RuntimeError(message) from load_error

    config = _build_config(
        args, dataset_name, codec_dir, k_values, reference_k, binding=artifacts
    )
    geometry_id = make_geometry_id(dataset_name, latent_dim, seed, config)
    config["geometry_id"] = geometry_id
    run_dir = layout.geometry_dir(dataset_name, latent_dim, seed, geometry_id)

    if run_dir.exists() and _is_completed_run(run_dir) and not args.force:
        if args.skip_existing:
            report = verify_run(run_dir)
            if not report["ok"]:
                problems = "; ".join(
                    f"{item.get('kind')}:{item.get('path') or item.get('file') or item.get('artifact_id')}"
                    for item in report.get("problems", [])
                )
                raise LatentGeometryError(
                    f"existing geometry run {run_dir} has invalid artifacts: {problems}"
                )
            print(f"skipping existing completed geometry run: {run_dir}")
            return 0
        raise RuntimeError(
            f"geometry run {geometry_id} at {run_dir} already completed "
            f"(use --force or --skip-existing)"
        )

    inputs = {
        "codec_dir": str(codec_dir),
        "codec_id": artifacts.codec_id,
        "normalization_id": artifacts.normalization_id,
        "split_id": artifacts.split_id,
    }
    with RunContext(
        run_dir,
        stage="geometry",
        run_id=geometry_id,
        config=config,
        inputs=inputs,
        logs_root=logs_root,
        job_tag=args.job_tag,
        worker=args.worker,
        device=device,
        force=args.force,
    ) as ctx:
        try:
            codec_inputs = (
                ("codec_weights", "codec.pt"),
                ("codec_metadata", "codec.json"),
                ("normalization", "normalization.npz"),
                ("splits", "splits.json"),
                ("train_latents_normalized", "train_latents_normalized.npy"),
                ("train_ids", "train_ids.npy"),
                ("val_latents_normalized", "val_latents_normalized.npy"),
                ("val_ids", "val_ids.npy"),
                ("test_latents_normalized", "test_latents_normalized.npy"),
                ("test_ids", "test_ids.npy"),
            )
            for role, filename in codec_inputs:
                path = codec_dir / filename
                if path.is_file():
                    ctx.add_input(role, path=path)

            ctx.add_timing("artifact_load_s", float(load_s))

            bank_started = time.perf_counter()
            bank = build_latent_bank_from_artifacts(
                artifacts,
                max_train_samples=args.max_train_samples,
                seed=seed,
            )
            val_latents, val_ids = select_validation_queries(
                artifacts,
                max_val_samples=args.max_val_samples,
                seed=seed,
            )
            validation = validate_training_bank(bank, artifacts)
            bank_build_s = time.perf_counter() - bank_started

            bank_save_started = time.perf_counter()
            storage = bank.save(run_dir)
            bank_save_s = time.perf_counter() - bank_save_started
            ctx.record("latent_bank", storage.latent_path)
            ctx.record("latent_ids", storage.ids_path)
            ctx.record("latent_index", storage.index_path)

            result = diagnose_latent_geometry(
                bank,
                val_latents,
                val_ids,
                k_values=k_values,
                reference_k=reference_k,
                rounding_rule=args.rounding_rule,
                val_quantile=args.val_quantile,
                relative_tolerance=args.relative_tolerance,
                twonn_bootstrap=args.twonn_bootstrap,
                seed=seed,
                n_example_neighbors=args.n_example_neighbors,
                n_examples=args.n_examples,
                timing_max_queries=args.timing_max_queries,
                n_far_cases=args.n_far_cases,
                index_bytes=storage.index_bytes,
            )

            ctx.write_json_artifact("twonn_json", "twonn.json", result.twonn.to_dict())
            ctx.write_json_artifact(
                "thresholds_json", "thresholds.json", result.thresholds
            )
            ctx.write_json_artifact(
                "reliability_json", "reliability.json", result.reliability
            )

            reliability_csv = rows_to_csv(
                run_dir / "reliability.csv",
                _reliability_rows(result),
                columns=list(RELIABILITY_COLUMNS),
            )
            ctx.record("reliability_csv", reliability_csv)
            multiscale_csv = rows_to_csv(
                run_dir / "multiscale.csv",
                result.multiscale_rows,
                columns=list(MULTISCALE_COLUMNS),
            )
            ctx.record("multiscale_csv", multiscale_csv)
            queries_csv = rows_to_csv(
                run_dir / "queries.csv",
                result.query_rows,
                columns=list(QUERY_COLUMNS),
            )
            ctx.record("queries_csv", queries_csv)

            examples = result.examples
            if examples:
                query_points = np.stack([item.point for item in examples]).astype(
                    np.float64
                )
                query_ids = np.asarray(
                    [item.query_id for item in examples], dtype=np.int64
                )
                neighbor_indices = np.stack(
                    [item.neighbor_indices for item in examples]
                ).astype(np.int64)
                neighbor_distances = np.stack(
                    [item.neighbor_distances for item in examples]
                ).astype(np.float64)
                neighbor_points = np.stack(
                    [item.neighbor_points for item in examples]
                ).astype(np.float64)
                neighbor_ids = np.stack(
                    [item.neighbor_ids for item in examples]
                ).astype(np.int64)
                example_names = np.asarray([item.name for item in examples], dtype="U")
                example_reasons = np.asarray(
                    [item.reason for item in examples], dtype="U"
                )
                example_query_indices = np.asarray(
                    [item.query_index for item in examples], dtype=np.int64
                )
                example_reliable = np.asarray(
                    [item.reliable for item in examples], dtype=bool
                )
            else:  # pragma: no cover - diagnose requires at least one example
                query_points = np.zeros((0, bank.dim), dtype=np.float64)
                query_ids = np.zeros(0, dtype=np.int64)
                neighbor_indices = np.zeros(
                    (0, args.n_example_neighbors), dtype=np.int64
                )
                neighbor_distances = np.zeros(
                    (0, args.n_example_neighbors), dtype=np.float64
                )
                neighbor_points = np.zeros(
                    (0, args.n_example_neighbors, bank.dim), dtype=np.float64
                )
                neighbor_ids = np.zeros((0, args.n_example_neighbors), dtype=np.int64)
                example_names = np.zeros(0, dtype="U")
                example_reasons = np.zeros(0, dtype="U")
                example_query_indices = np.zeros(0, dtype=np.int64)
                example_reliable = np.zeros(0, dtype=bool)
            neighbors_npz = atomic_save_npz(
                run_dir / "neighbors.npz",
                query_points=query_points,
                query_ids=query_ids,
                neighbor_indices=neighbor_indices,
                neighbor_distances=neighbor_distances,
                neighbor_points=neighbor_points,
                neighbor_ids=neighbor_ids,
                example_names=example_names,
                example_reasons=example_reasons,
                example_query_indices=example_query_indices,
                example_reliable=example_reliable,
            )
            ctx.record("neighbors_npz", neighbors_npz)
            ctx.write_json_artifact(
                "examples_json",
                "examples.json",
                {
                    "n_examples": len(examples),
                    "n_neighbors": int(args.n_example_neighbors),
                    "neighbors_file": "neighbors.npz",
                    "image_file": "examples.png",
                    "examples": [item.to_dict() for item in examples],
                },
            )
            render_started = time.perf_counter()
            examples_png = render_examples_png(result, bank, run_dir / "examples.png")
            render_s = time.perf_counter() - render_started
            ctx.record("examples_png", examples_png)

            timings_all = {
                **result.timings,
                "artifact_load_s": float(load_s),
                "bank_build_s": float(bank_build_s),
                "bank_save_s": float(bank_save_s),
                "examples_render_s": float(render_s),
                "geometry_total_s": float(time.perf_counter() - handler_started),
            }
            latency = result.timings["query_latency"]

            def _latency_value(part: str, field: str) -> float:
                value = latency[part][field]
                return 0.0 if value is None else float(value)

            ctx.add_timing("twonn_s", float(result.timings["twonn_s"]))
            ctx.add_timing(
                "multiscale_val_s", float(result.timings["multiscale_val_s"])
            )
            ctx.add_timing("calibration_s", float(result.timings["calibration_s"]))
            ctx.add_timing("constructed_s", float(result.timings["constructed_s"]))
            ctx.add_timing("examples_s", float(result.timings["examples_s"]))
            ctx.add_timing(
                "self_exclusion_s", float(result.timings["self_exclusion_s"])
            )
            ctx.add_timing("bank_build_s", float(bank_build_s))
            ctx.add_timing("bank_save_s", float(bank_save_s))
            ctx.add_timing("examples_render_s", float(render_s))
            ctx.add_timing("geometry_total_s", float(timings_all["geometry_total_s"]))
            ctx.add_timing(
                "retrieval_ms_per_query_mean",
                _latency_value("retrieval_ms", "per_query_scale_mean"),
            )
            ctx.add_timing(
                "retrieval_ms_per_query_median",
                _latency_value("retrieval_ms", "per_query_scale_median"),
            )
            ctx.add_timing(
                "local_pca_ms_per_query_mean",
                _latency_value("local_pca_ms", "per_query_scale_mean"),
            )
            ctx.add_timing(
                "local_pca_ms_per_query_median",
                _latency_value("local_pca_ms", "per_query_scale_median"),
            )

            geometry_doc = {
                "geometry_id": geometry_id,
                "status": result.status,
                "reason": result.reason,
                "not_evaluable": bool(result.status != STATUS_OK),
                "dataset": dataset_name,
                "latent_dim": latent_dim,
                "D": latent_dim,
                "seed": seed,
                "d_est": result.d_est,
                "d_used": result.d_used,
                "rounding_rule": result.rounding_rule,
                "relative_codimension": result.relative_codimension,
                "relative_codimension_est": result.relative_codimension_est,
                "evaluation_tangent_dim": result.evaluation_tangent_dim,
                "tangent_dim": result.evaluation_tangent_dim,
                "reference_k": result.reference_k,
                "k_values": [int(k) for k in result.k_values],
                "relative_tolerance": result.relative_tolerance,
                "val_quantile": result.val_quantile,
                "binding": {
                    **artifacts.binding_dict(),
                    "codec_counts": dict(artifacts.counts),
                    "codec_max_samples": dict(artifacts.max_samples),
                    "split_validation": validation,
                },
                "labels_used": False,
                "query_uses_labels": False,
                "neighborhood_config": {
                    "k_values": [int(k) for k in result.k_values],
                    "reference_k": int(result.reference_k),
                    "relative_tolerance": float(result.relative_tolerance),
                    "exclude_self_by_sample_id": True,
                    "duplicate_coordinates_preserved": True,
                    "k_gt_d_values": [
                        int(k)
                        for k in result.k_values
                        if result.d_used is not None and k > result.d_used
                    ],
                    "k_le_d_values": [
                        int(k)
                        for k in result.k_values
                        if result.d_used is not None and k <= result.d_used
                    ],
                    "k_gt_d_available": bool(
                        result.d_used is not None
                        and any(k > result.d_used for k in result.k_values)
                    ),
                },
                "twonn": result.twonn.to_dict(),
                "bank": {
                    "n_samples": len(bank),
                    "latent_dim": bank.dim,
                    "latent_dtype": "float32",
                    "bank_bytes": int(storage.bank_bytes),
                    "bank_file_bytes": int(storage.bank_file_bytes),
                    "index_bytes": int(storage.index_bytes),
                    "index_file_bytes": int(storage.index_file_bytes),
                    "index_format": "scipy.spatial.cKDTree (pickle protocol 4)",
                    "index_persisted": True,
                    "index_rebuild_supported": True,
                    "files": {
                        "latent_bank": "latent_bank.npy",
                        "latent_ids": "latent_ids.npy",
                        "latent_index": "latent_index.pkl",
                    },
                    "sample_id_self_exclusion": True,
                    "duplicate_coordinates_preserved": True,
                    "training_only_validation": validation,
                    "max_train_samples": args.max_train_samples,
                },
                "max_val_samples": args.max_val_samples,
                "n_val_queries": int(result.val_geometry.query_count),
                "thresholds": result.thresholds,
                "reliability": result.reliability,
                "constructed_cases": result.constructed_cases,
                "self_exclusion": result.self_exclusion,
                "examples": {
                    "n_examples": len(result.examples),
                    "n_neighbors": int(args.n_example_neighbors),
                    "files": {
                        "json": "examples.json",
                        "npz": "neighbors.npz",
                        "png": "examples.png",
                    },
                    "items": [
                        {
                            "name": item.name,
                            "query_index": item.query_index,
                            "query_id": item.query_id,
                            "reason": item.reason,
                            "reliable": item.reliable,
                        }
                        for item in result.examples
                    ],
                },
                "timings": timings_all,
                "config_hash": ctx.config_hash,
            }
            ctx.write_json_artifact("geometry_json", "geometry.json", geometry_doc)

            ctx.update_manifest(
                dataset=dataset_name,
                D=latent_dim,
                seed=seed,
                split_id=artifacts.split_id,
                split_seed=artifacts.split_seed,
                codec_id=artifacts.codec_id,
                codec_weights_hash=artifacts.weights_hash,
                normalization_id=artifacts.normalization_id,
                normalization_scale=artifacts.normalization_scale,
                codec_dir=str(codec_dir),
                geometry_id=geometry_id,
                geometry_status=result.status,
                geometry_reason=result.reason,
                d_est=result.d_est,
                d_used=result.d_used,
                rounding_rule=result.rounding_rule,
                relative_codim=result.relative_codimension,
                relative_codimension_est=result.relative_codimension_est,
                tangent_dim=result.evaluation_tangent_dim,
                evaluation_tangent_dim=result.evaluation_tangent_dim,
                reference_k=result.reference_k,
                k_values=[int(k) for k in result.k_values],
                val_quantile=result.val_quantile,
                relative_tolerance=result.relative_tolerance,
                n_train_codec=artifacts.counts.get("train"),
                n_bank=len(bank),
                n_val_codec=artifacts.counts.get("val"),
                n_test_codec=artifacts.counts.get("test"),
                n_val_queries=int(result.val_geometry.query_count),
                max_train_samples=args.max_train_samples,
                max_val_samples=args.max_val_samples,
                bank_bytes=int(storage.bank_bytes),
                bank_file_bytes=int(storage.bank_file_bytes),
                index_bytes=int(storage.index_bytes),
                index_file_bytes=int(storage.index_file_bytes),
                duplicate_count=result.twonn.duplicate_count,
                duplicate_fraction=result.twonn.duplicate_fraction,
                twonn_d_est_deduplicated=result.twonn.d_est_deduplicated,
                twonn_bootstrap_std=result.twonn.bootstrap_std,
                reliability_validation=result.reliability["validation"],
                reliability_constructed=result.reliability["constructed"],
                query_latency=latency,
                self_exclusion=result.self_exclusion,
                timings_geometry=timings_all,
            )
            if result.status == STATUS_OK:
                ctx.set_status(STATUS_OK, exit_code=0)
            else:
                ctx.set_status(
                    STATUS_NOT_EVALUABLE,
                    reason=result.reason or "geometry not evaluable",
                    exit_code=0,
                )
        except Exception as exc:
            message = (
                f"geometry run {geometry_id} at {run_dir} failed: "
                f"{type(exc).__name__}: {exc}"
            )
            ctx.set_status(STATUS_FAILED, reason=message, exit_code=1)
            raise RuntimeError(message) from exc

    print(
        f"geometry {geometry_id} status={result.status} "
        f"d_used={result.d_used} run_dir={run_dir}"
    )
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "geometry",
        help=(
            "Run latent-space TwoNN, multi-scale local PCA and retrieval "
            "reliability diagnostics on a frozen codec"
        ),
    )
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), default="mnist")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--codec-dir",
        default=None,
        help=(
            "Frozen codec run directory (default: "
            "Layout.codec_dir(dataset, latent_dim, seed))"
        ),
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--logs-root", default=str(DEFAULT_LOGS_ROOT))
    parser.add_argument("--job-tag", default=None)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--k-list",
        nargs="+",
        default=None,
        help=(
            "Neighborhood sizes for multi-scale local PCA; accepts space or "
            "comma separated integers (default: 16 32 64)"
        ),
    )
    parser.add_argument("--reference-k", type=int, default=None)
    parser.add_argument(
        "--rounding-rule",
        choices=ROUNDING_RULES,
        default="round",
        help="Rounding rule for d_est -> d_used (default: round)",
    )
    parser.add_argument("--val-quantile", type=float, default=0.95)
    parser.add_argument("--relative-tolerance", type=float, default=1e-6)
    parser.add_argument("--n-example-neighbors", type=int, default=5)
    parser.add_argument("--n-examples", type=int, default=4)
    parser.add_argument("--n-far-cases", type=int, default=4)
    parser.add_argument("--twonn-bootstrap", type=int, default=200)
    parser.add_argument("--timing-max-queries", type=int, default=64)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--force", action="store_true")
    existing.add_argument("--skip-existing", action="store_true")
    parser.set_defaults(handler=_handle_geometry)


__all__ = ["register"]
