"""Strictly read-only summary and paired differences for the MNIST full matrix.

The summary only reads artifacts under ``output_root`` and writes its tables and
figures under ``analysis_root/<report_tag>``.  It never trains, resamples or
modifies anything in the diagnostics output tree.  Missing, corrupt or failed
runs are localized by run id and path and are never counted as successful.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import (
    DEFAULT_ANALYSIS_ROOT,
    DEFAULT_OUTPUT_ROOT,
    Layout,
    find_run_dirs,
    rows_to_csv,
    verify_run,
)
from .common import (
    atomic_write_json,
    format_float,
    format_problems,
    sha256_file,
)
from .metrics import MetricError, validate_metric_values
from .protocol import (
    METRIC_ALIASES,
    METRIC_FIELDS,
    NLL_POLICY,
    PRESET_CIFAR10_FULL,
    PRESET_MNIST_FULL,
    PROTOCOL_NAME,
    PROTOCOL_NAME_CIFAR10_FULL,
    build_cifar10_protocol,
    build_full_plan,
    build_mnist_protocol,
    collect_referenced_geometry_ids,
    discover_geometry_summaries,
    load_protocol,
    make_full_eval_id,
    read_geometry_summary,
    select_geometry_summary,
    validate_protocol,
)
from .sampling import (
    make_y_batch_id,
    save_paired_image_grid,
)

AGGREGATE_FIELDS: tuple[str, ...] = (
    "frechet_distance",
    "precision",
    "recall",
    "coverage",
    "reconstruction_frechet_distance",
    "fallback_fraction",
    "actual_directional_variance",
    "sig2_actual",
    "expected_mean_squared_perturbation",
    "empirical_mean_squared_perturbation",
    "empirical_directional_variance",
    "relative_codim",
)
STATUS_VALUES = ("ok", "not_evaluable", "failed", "missing", "invalid", "corrupt")

FALLBACK_CSV_COLUMNS: tuple[str, ...] = (
    "D",
    "split",
    "variance",
    "match_mode",
    "group",
    "alpha",
    "n_seeds",
    "seeds",
    "total_samples",
    "fallback_count",
    "fallback_fraction_mean",
    "fallback_fraction_sd",
    "too_far_count",
    "rank_deficient_count",
    "unstable_count",
    "no_normal_space_count",
    "too_far_fraction",
    "rank_deficient_fraction",
    "unstable_fraction",
    "no_normal_space_fraction",
)

ROW_CSV_COLUMNS: tuple[str, ...] = (
    "split",
    "D",
    "seed",
    "variance",
    "match_mode",
    "group",
    "alpha",
    "flow_id",
    "flow_model_id",
    "flow_training_config_hash",
    "flow_match_mode",
    "y_batch_id",
    "base_batch_id",
    "sample_run_id",
    "sample_status",
    "sample_healthy",
    "evaluation_run_id",
    "evaluation_status",
    "evaluation_healthy",
    "finite",
    "n_samples",
    "n_reference_samples",
    "sig2_ref",
    "sig2_actual",
    "actual_directional_variance",
    "direction_variance",
    "expected_mean_squared_perturbation",
    "empirical_mean_squared_perturbation",
    "empirical_directional_variance",
    "d_est",
    "d_used",
    "relative_codim",
    "rounding_rule",
    "geometry_id",
    "geometry_status",
    "geometry_reason",
    "neighborhood_id",
    "geometry_comparison_evaluable",
    "n_bank",
    "bank_bytes",
    "bank_file_bytes",
    "index_bytes",
    "index_file_bytes",
    "fallback_count",
    "fallback_fraction",
    "fallback_counts",
    "fallback_fractions",
    "reliable_count",
    "reliable_fraction",
    "total",
    "frechet_distance",
    "fid",
    "precision",
    "recall",
    "coverage",
    "reconstruction_frechet_distance",
    "reconstruction_fid",
    "target_distribution",
    "nll_per_dim",
    "extractor_id",
    "extractor_version",
    "extractor_weights_sha256",
    "extractor_weights_path",
    "extractor_preprocessing",
    "memory_check",
    "memory_flagged_count",
    "memory_flagged_fraction",
    "memory_threshold_distance",
    "memory_extreme_threshold_distance",
    "memory_ks_statistic",
    "memory_median_ratio",
    "memory_case_ids",
    "library_verification_ok",
    "codec_id",
    "codec_weights_hash",
    "flow_weights_hash",
    "base_batch_sha256",
    "worker",
    "job_tag",
    "sample_run_dir",
    "evaluation_run_dir",
)

PAIRED_CSV_COLUMNS: tuple[str, ...] = (
    "D",
    "seed",
    "split",
    "variance",
    "match_mode",
    "pair",
    "group_left",
    "group_right",
    "alpha",
    "left_sample_run_id",
    "left_sample_status",
    "left_evaluation_run_id",
    "left_evaluation_status",
    "right_sample_run_id",
    "right_sample_status",
    "right_evaluation_run_id",
    "right_evaluation_status",
    "diff_frechet_distance",
    "diff_precision",
    "diff_recall",
    "diff_coverage",
    "diff_reconstruction_frechet_distance",
    "status",
    "reason",
)

PAIRED_AGG_CSV_COLUMNS: tuple[str, ...] = (
    "D",
    "split",
    "variance",
    "match_mode",
    "pair",
    "alpha",
    "n_seeds",
    "seeds",
    "mean_diff_frechet_distance",
    "sd_diff_frechet_distance",
    "mean_diff_precision",
    "sd_diff_precision",
    "mean_diff_recall",
    "sd_diff_recall",
    "mean_diff_coverage",
    "sd_diff_coverage",
    "mean_diff_reconstruction_frechet_distance",
    "sd_diff_reconstruction_frechet_distance",
)

RESOURCE_CSV_COLUMNS: tuple[str, ...] = (
    "stage",
    "D",
    "seed",
    "run_id",
    "flow_id",
    "group",
    "alpha",
    "status",
    "wall_seconds",
    "train_s",
    "sampling_pipeline_s",
    "e2e_s",
    "inverse_s",
    "score_s",
    "update_s",
    "decode_s",
    "retrieval_s",
    "local_pca_s",
    "gradient_s",
    "feature_extraction_s",
    "metrics_s",
    "memory_s",
    "geometry_total_s",
    "twonn_s",
    "encode_s",
    "normalize_s",
    "n_bank",
    "bank_bytes",
    "bank_file_bytes",
    "index_bytes",
    "index_file_bytes",
    "latent_bank_path",
    "latent_index_path",
    "host",
    "gpu",
    "worker",
    "job_tag",
    "run_dir",
)

CODEC_RECONSTRUCTION_COLUMNS: tuple[str, ...] = (
    "D",
    "seed",
    "split",
    "n_samples",
    "mse",
    "rmse",
    "mae",
    "max_abs_error",
    "psnr_db",
    "finite",
)

MEMORY_CSV_COLUMNS: tuple[str, ...] = (
    "D",
    "seed",
    "split",
    "variance",
    "match_mode",
    "group",
    "alpha",
    "flow_id",
    "memory_group",
    "memory_check",
    "n_train_library",
    "n_heldout",
    "quantile",
    "threshold_distance",
    "extreme_threshold_distance",
    "flagged_count",
    "flagged_fraction",
    "generated_median_distance",
    "heldout_median_distance",
    "ks_statistic",
    "median_ratio",
    "case_ids",
    "cases_json",
    "sample_run_id",
    "evaluation_run_id",
    "run_dir",
    "memory_files_json",
)

LIBRARY_CSV_COLUMNS: tuple[str, ...] = (
    "D",
    "seed",
    "geometry_id",
    "sample_run_id",
    "evaluation_run_id",
    "run_dir",
    "feature_library_ok",
    "feature_subset_of_train",
    "feature_val_overlap",
    "feature_test_overlap",
    "feature_n_ids",
    "feature_ids_sha256",
    "geometry_library_ok",
    "geometry_applicable",
    "geometry_subset_of_train",
    "geometry_val_overlap",
    "geometry_test_overlap",
    "geometry_n_ids",
    "geometry_ids_sha256",
)


class FullSummaryError(RuntimeError):
    """Raised for invalid summary configuration."""


def default_full_report_tag(dataset: str = "mnist", split: str = "val") -> str:
    tag = f"{dataset}_full"
    if split == "test":
        tag += "_test"
    return tag


# ---------------------------------------------------------------------------
# Small read-only helpers
# ---------------------------------------------------------------------------


def _read_json_dict(path: Path) -> tuple[dict[str, Any], str | None]:
    if not path.is_file():
        return {}, f"missing JSON file: {path}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {}, f"corrupt JSON in {path}: {exc}"
    if not isinstance(payload, dict):
        return {}, f"invalid JSON in {path}: expected an object"
    return payload, None


def _finite_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _add_anomaly(
    anomalies: list[dict[str, Any]],
    kind: str,
    *,
    stage: str,
    run_id: str,
    run_dir: str | Path | None,
    reason: str,
    problems: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> None:
    entry: dict[str, Any] = {
        "kind": str(kind),
        "stage": str(stage),
        "run_id": str(run_id),
        "run_dir": None if run_dir is None else str(run_dir),
        "path": None if run_dir is None else str(run_dir),
        "reason": str(reason),
    }
    if problems:
        entry["problems"] = problems
    for key, value in extra.items():
        entry[key] = value
    anomalies.append(entry)


def _sort_anomalies(anomalies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[tuple[str, ...], dict[str, Any]] = {}
    for entry in anomalies:
        key = (
            str(entry.get("kind", "")),
            str(entry.get("stage", "")),
            str(entry.get("run_id", "")),
            str(entry.get("run_dir") or entry.get("path") or ""),
            str(entry.get("reason", "")),
        )
        unique.setdefault(key, entry)
    return [unique[key] for key in sorted(unique)]


class _RunInspector:
    """Cached read-only inspection of a run directory."""

    def __init__(self, anomalies: list[dict[str, Any]]) -> None:
        self.anomalies = anomalies
        self.cache: dict[str, dict[str, Any]] = {}

    def inspect(self, run_dir: Path | str) -> dict[str, Any]:
        path = Path(run_dir)
        key = str(path)
        if key in self.cache:
            return self.cache[key]
        record: dict[str, Any] = {
            "path": key,
            "manifest_path": str(path / "manifest.json"),
            "config_path": str(path / "config.json"),
            "exists": path.is_dir(),
            "manifest": {},
            "config": {},
            "config_inner": {},
            "timings": {},
            "problems": [],
            "manifest_status": None,
            "status": "missing",
            "reason": "",
            "healthy": False,
        }
        if not path.is_dir():
            record["reason"] = f"missing run directory: {path}"
            self.cache[key] = record
            return record
        manifest_path = path / "manifest.json"
        manifest: dict[str, Any] = {}
        manifest_error: str | None = None
        if not manifest_path.is_file():
            manifest_error = f"missing manifest.json in {path}"
            record["problems"].append(
                {
                    "kind": "missing_file",
                    "file": "manifest.json",
                    "path": str(manifest_path),
                }
            )
        else:
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise TypeError("manifest.json is not an object")
                manifest = loaded
            except Exception as exc:  # noqa: BLE001
                manifest_error = f"corrupt manifest.json in {path}: {exc}"
                record["problems"].append(
                    {
                        "kind": "corrupt_json",
                        "file": "manifest.json",
                        "path": str(manifest_path),
                        "error": str(exc),
                    }
                )
        record["manifest"] = manifest
        config_path = path / "config.json"
        if config_path.is_file():
            try:
                config_doc = json.loads(config_path.read_text(encoding="utf-8"))
                if isinstance(config_doc, dict) and isinstance(
                    config_doc.get("config"), dict
                ):
                    record["config_inner"] = config_doc["config"]
                    record["config"] = config_doc
            except Exception as exc:  # noqa: BLE001
                record["problems"].append(
                    {
                        "kind": "corrupt_json",
                        "file": "config.json",
                        "path": str(config_path),
                        "error": str(exc),
                    }
                )
        manifest_status = manifest.get("status")
        record["manifest_status"] = manifest_status
        timings = manifest.get("timings")
        if isinstance(timings, dict):
            record["timings"] = {
                str(name): float(value)
                for name, value in timings.items()
                if _finite_or_none(value) is not None
            }
        if manifest_error is not None:
            record["status"] = "corrupt" if manifest else "missing"
            record["reason"] = manifest_error
            self.cache[key] = record
            return record
        if manifest_status == "failed":
            record["status"] = "failed"
            record["reason"] = str(manifest.get("reason") or "status=failed")
            self.cache[key] = record
            return record
        if manifest_status not in ("ok", "not_evaluable"):
            record["status"] = "invalid"
            record["reason"] = f"unexpected manifest status {manifest_status!r}"
            record["problems"].append(
                {
                    "kind": "unexpected_status",
                    "file": "manifest.json",
                    "path": str(manifest_path),
                    "status": manifest_status,
                }
            )
            self.cache[key] = record
            return record
        report = verify_run(path)
        if not report["ok"]:
            record["problems"].extend(report["problems"])
            record["status"] = "invalid"
            record["reason"] = format_problems(report["problems"])
            self.cache[key] = record
            return record
        record["status"] = str(manifest_status)
        record["healthy"] = manifest_status == "ok"
        record["reason"] = str(manifest.get("reason") or "")
        self.cache[key] = record
        return record


def _notify_issue(
    anomalies: list[dict[str, Any]],
    record: dict[str, Any],
    *,
    stage: str,
    expected_run_id: str | None = None,
    missing_kind: str | None = None,
    failed_kind: str | None = None,
    extra: dict[str, Any] | None = None,
    notify_missing: bool = True,
) -> None:
    status = record.get("status")
    run_id = str(
        expected_run_id
        or record.get("manifest", {}).get("run_id")
        or Path(str(record.get("path", ""))).name
    )
    run_dir = record.get("path")
    kwargs = dict(extra or {})
    if status == "missing":
        if notify_missing and missing_kind:
            _add_anomaly(
                anomalies,
                missing_kind,
                stage=stage,
                run_id=run_id,
                run_dir=run_dir,
                reason=str(record.get("reason") or "missing run"),
                problems=record.get("problems") or None,
                **kwargs,
            )
    elif status == "failed":
        _add_anomaly(
            anomalies,
            failed_kind or f"failed_{stage}",
            stage=stage,
            run_id=run_id,
            run_dir=run_dir,
            reason=str(record.get("reason") or "failed run"),
            problems=record.get("problems") or None,
            **kwargs,
        )
    elif status in ("invalid", "corrupt"):
        problems = record.get("problems") or []
        if any(
            item.get("kind") == "corrupt_json" and item.get("file") == "manifest.json"
            for item in problems
        ):
            kind = "corrupt_manifest"
        elif any(
            item.get("kind") in ("missing_artifact", "missing_file", "missing_run_dir")
            for item in problems
        ):
            kind = "missing_artifact"
        else:
            kind = "invalid_artifacts"
        _add_anomaly(
            anomalies,
            kind,
            stage=stage,
            run_id=run_id,
            run_dir=run_dir,
            reason=str(record.get("reason") or status),
            problems=problems or None,
            **kwargs,
        )


def _values_from_manifest_config(
    record: dict[str, Any], key: str, default: Any = None
) -> Any:
    config = record.get("config_inner") or {}
    manifest = record.get("manifest") or {}
    if key in config and config[key] is not None:
        return config[key]
    if key in manifest and manifest[key] is not None:
        return manifest[key]
    return default


# ---------------------------------------------------------------------------
# Aggregation / paired differences (public pure helpers)
# ---------------------------------------------------------------------------


def _alpha_key(group: str, alpha: Any) -> Any:
    if group in ("E", "F"):
        value = _finite_or_none(alpha)
        return None if value is None else float(value)
    return None


def _row_identity(
    row: dict[str, Any],
) -> tuple[int, int, float, str, str, float | None]:
    return (
        int(row["D"]),
        int(row["seed"]),
        round(float(row["variance"]), 12),
        str(row.get("match_mode") or ""),
        str(row["group"]),
        _alpha_key(str(row["group"]), row.get("alpha")),
    )


def aggregate_full_rows(
    rows: list[dict[str, Any]],
    *,
    seeds: list[int] | tuple[int, ...],
    fields: tuple[str, ...] = AGGREGATE_FIELDS,
) -> list[dict[str, Any]]:
    """Aggregate per-seed rows into mean/sd statistics (sample sd ddof=1)."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            int(row["D"]),
            round(float(row["variance"]), 12),
            str(row.get("match_mode") or ""),
            str(row["group"]),
            _alpha_key(str(row["group"]), row.get("alpha")),
        )
        grouped[key].append(row)
    aggregated: list[dict[str, Any]] = []
    for key in sorted(
        grouped,
        key=lambda item: (
            item[0],
            item[1],
            item[2],
            item[3],
            -1.0 if item[4] is None else float(item[4]),
        ),
    ):
        dim, variance, match_mode, group, alpha = key
        entries = sorted(grouped[key], key=lambda row: int(row["seed"]))
        by_seed = {int(row["seed"]): row for row in entries}
        fields_doc: dict[str, dict[str, Any]] = {}
        for field_name in fields:
            values: list[float] = []
            by_seed_values: list[dict[str, Any]] = []
            for seed in seeds:
                row = by_seed.get(int(seed))
                value = None
                if row is not None and row.get("finite"):
                    value = _finite_or_none(row.get(field_name))
                if value is not None:
                    values.append(float(value))
                    by_seed_values.append({"seed": int(seed), "value": float(value)})
                else:
                    by_seed_values.append({"seed": int(seed), "value": None})
            if values:
                array = np.asarray(values, dtype=np.float64)
                mean = float(np.mean(array))
                sd = float(np.std(array, ddof=1)) if len(values) > 1 else 0.0
                fields_doc[field_name] = {
                    "mean": mean,
                    "sd": sd,
                    "min": float(np.min(array)),
                    "max": float(np.max(array)),
                    "n": len(values),
                    "by_seed": by_seed_values,
                }
            else:
                fields_doc[field_name] = {
                    "mean": None,
                    "sd": None,
                    "min": None,
                    "max": None,
                    "n": 0,
                    "by_seed": by_seed_values,
                }
        finite_seeds = [
            int(seed)
            for seed in seeds
            if by_seed.get(int(seed)) is not None and by_seed[int(seed)].get("finite")
        ]
        aggregated.append(
            {
                "D": int(dim),
                "variance": float(variance),
                "match_mode": match_mode or None,
                "group": group,
                "alpha": alpha,
                "seeds": finite_seeds,
                "missing_seeds": [
                    int(seed) for seed in seeds if int(seed) not in finite_seeds
                ],
                "n_seeds": len(finite_seeds),
                "n_seeds_protocol": len(seeds),
                "metrics": fields_doc,
                "mean": {name: doc["mean"] for name, doc in fields_doc.items()},
                "sd": {name: doc["sd"] for name, doc in fields_doc.items()},
                "statuses": {
                    str(int(seed)): {
                        "sample_status": by_seed[int(seed)].get("sample_status"),
                        "evaluation_status": by_seed[int(seed)].get(
                            "evaluation_status"
                        ),
                        "finite": by_seed[int(seed)].get("finite"),
                    }
                    for seed in sorted(by_seed)
                },
            }
        )
    return aggregated


_PAIRED_METRIC_FIELDS = (
    "frechet_distance",
    "precision",
    "recall",
    "coverage",
    "reconstruction_frechet_distance",
)


def _is_primary_pair(entry: dict[str, Any]) -> bool:
    pair = entry["pair"]
    if pair in ("B-A", "C-B", "C-A", "D-B"):
        return True
    if pair in ("E-F", "E-D", "F-C", "F-B"):
        return entry.get("alpha") is not None and float(entry["alpha"]) == 1.0
    return False


def compute_paired_differences(
    rows: list[dict[str, Any]],
    *,
    dims: list[int],
    seeds: list[int],
    variances: list[float],
    match_modes: list[str],
    alphas: list[float],
    split: str,
    not_evaluable: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Compute per-seed paired differences (left minus right)."""
    index: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        index.setdefault(_row_identity(row), row)

    skipped_lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
    for entry in not_evaluable or []:
        key = (
            int(entry.get("D", -1)),
            int(entry.get("seed", -1)),
            round(float(entry.get("variance", 0.0)), 12),
            str(entry.get("match_mode") or ""),
            str(entry.get("group") or ""),
            _alpha_key(str(entry.get("group") or ""), entry.get("alpha")),
        )
        skipped_lookup.setdefault(key, entry)

    def _lookup(
        dim: int,
        seed: int,
        variance: float,
        match_mode: str | None,
        group: str,
        alpha: float | None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        if group == "A":
            variance = 0.0
        if group in ("A", "B", "C", "F", "pca_B"):
            match_mode = None
        key = (
            int(dim),
            int(seed),
            round(float(variance), 12),
            str(match_mode or ""),
            str(group),
            _alpha_key(group, alpha),
        )
        row = index.get(key)
        skip = skipped_lookup.get(key)
        if skip is not None:
            # Geometry-dependent skipped entries carry no match_mode in some
            # plans; fall back to group+variance+alpha matching when needed.
            return row, skip
        for candidate, entry in skipped_lookup.items():
            if (
                candidate[0] == key[0]
                and candidate[1] == key[1]
                and candidate[2] == key[2]
                and candidate[4] == key[4]
                and candidate[5] == key[5]
                and (not key[3] or not candidate[3] or candidate[3] == key[3])
            ):
                return row, entry
        return row, None

    differences: list[dict[str, Any]] = []
    positives = [float(v) for v in variances if float(v) > 0.0]

    def _record(
        *,
        dim: int,
        seed: int,
        variance: float,
        match_mode: str | None,
        pair: str,
        left_group: str,
        right_group: str,
        alpha: float | None,
    ) -> None:
        left_row, left_skip = _lookup(
            dim, seed, variance, match_mode, left_group, alpha
        )
        right_row, right_skip = _lookup(
            dim, seed, variance, match_mode, right_group, alpha
        )

        def _side(
            row: dict[str, Any] | None, skip: dict[str, Any] | None
        ) -> dict[str, Any]:
            if row is None:
                return {
                    "sample_run_id": None if skip is None else skip.get("run_id"),
                    "sample_status": "not_evaluable" if skip is not None else "missing",
                    "evaluation_run_id": None,
                    "evaluation_status": "not_evaluable"
                    if skip is not None
                    else "missing",
                    "finite": False,
                    "reason": (
                        str(skip.get("reason") or "not evaluable")
                        if skip is not None
                        else "missing row"
                    ),
                }
            return {
                "sample_run_id": row.get("sample_run_id"),
                "sample_status": row.get("sample_status"),
                "evaluation_run_id": row.get("evaluation_run_id"),
                "evaluation_status": row.get("evaluation_status"),
                "finite": bool(row.get("finite")),
                "reason": "",
            }

        left = _side(left_row, left_skip)
        right = _side(right_row, right_skip)
        diff: dict[str, float | None] = {}
        status = "ok"
        reasons: list[str] = []
        if left_skip is not None or right_skip is not None:
            status = "not_evaluable"
            reasons.append(
                str((left_skip or right_skip or {}).get("reason") or "not evaluable")
            )
        elif left_row is None or right_row is None:
            status = "missing"
            reasons.append(
                f"missing row(s): left={left_row is not None}, "
                f"right={right_row is not None}"
            )
        elif not left_row.get("finite") or not right_row.get("finite"):
            status = "incomplete"
            reasons.append(
                "non-finite or unhealthy row: left="
                f"{left_row.get('sample_status')}/{left_row.get('evaluation_status')}, "
                f"right={right_row.get('sample_status')}/"
                f"{right_row.get('evaluation_status')}"
            )
        if status == "ok":
            assert left_row is not None and right_row is not None
            for metric in _PAIRED_METRIC_FIELDS:
                left_value = _finite_or_none(left_row.get(metric))
                right_value = _finite_or_none(right_row.get(metric))
                if left_value is None or right_value is None:
                    diff[metric] = None
                    status = "incomplete"
                    reasons.append(f"missing metric {metric}")
                else:
                    diff[metric] = float(left_value - right_value)
        else:
            for metric in _PAIRED_METRIC_FIELDS:
                diff[metric] = None
        entry = {
            "D": int(dim),
            "seed": int(seed),
            "split": str(split),
            "variance": float(variance),
            "match_mode": match_mode,
            "pair": pair,
            "group_left": left_group,
            "group_right": right_group,
            "alpha": None if alpha is None else float(alpha),
            "left": left,
            "right": right,
            "diff": diff,
            "status": status,
            "reason": "; ".join(reasons),
        }
        for metric, value in diff.items():
            entry[f"diff_{metric}"] = value
        entry["primary"] = _is_primary_pair(entry)
        differences.append(entry)

    for dim in dims:
        for seed in seeds:
            for variance in positives:
                for pair, left_group, right_group in (
                    ("B-A", "B", "A"),
                    ("C-B", "C", "B"),
                    ("C-A", "C", "A"),
                ):
                    _record(
                        dim=dim,
                        seed=seed,
                        variance=variance,
                        match_mode=None,
                        pair=pair,
                        left_group=left_group,
                        right_group=right_group,
                        alpha=None,
                    )
                for alpha in alphas:
                    for pair, left_group, right_group in (
                        ("F-C", "F", "C"),
                        ("F-B", "F", "B"),
                    ):
                        _record(
                            dim=dim,
                            seed=seed,
                            variance=variance,
                            match_mode=None,
                            pair=pair,
                            left_group=left_group,
                            right_group=right_group,
                            alpha=float(alpha),
                        )
                for match_mode in match_modes:
                    _record(
                        dim=dim,
                        seed=seed,
                        variance=variance,
                        match_mode=match_mode,
                        pair="D-B",
                        left_group="D",
                        right_group="B",
                        alpha=None,
                    )
                    for alpha in alphas:
                        for pair, left_group, right_group in (
                            ("E-F", "E", "F"),
                            ("E-D", "E", "D"),
                        ):
                            _record(
                                dim=dim,
                                seed=seed,
                                variance=variance,
                                match_mode=match_mode,
                                pair=pair,
                                left_group=left_group,
                                right_group=right_group,
                                alpha=float(alpha),
                            )
    differences.sort(
        key=lambda entry: (
            entry["D"],
            entry["seed"],
            entry["variance"],
            str(entry["match_mode"] or ""),
            entry["pair"],
            -1.0 if entry["alpha"] is None else float(entry["alpha"]),
        )
    )
    return differences


def aggregate_paired_differences(
    differences: list[dict[str, Any]], *, split: str
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for entry in differences:
        key = (
            int(entry["D"]),
            round(float(entry["variance"]), 12),
            str(entry.get("match_mode") or ""),
            str(entry["pair"]),
            -1.0 if entry.get("alpha") is None else float(entry["alpha"]),
        )
        grouped[key].append(entry)
    aggregates: list[dict[str, Any]] = []
    for key in sorted(grouped):
        dim, variance, match_mode, pair, alpha = key
        entries = sorted(grouped[key], key=lambda entry: int(entry["seed"]))
        metrics_doc: dict[str, dict[str, Any]] = {}
        for metric in _PAIRED_METRIC_FIELDS:
            values: list[float] = []
            by_seed: list[dict[str, Any]] = []
            for entry in entries:
                value = (
                    _finite_or_none(entry.get(f"diff_{metric}"))
                    if entry.get("status") == "ok"
                    else None
                )
                if value is not None:
                    values.append(float(value))
                by_seed.append({"seed": int(entry["seed"]), "value": value})
            if values:
                array = np.asarray(values, dtype=np.float64)
                metrics_doc[metric] = {
                    "mean": float(np.mean(array)),
                    "sd": float(np.std(array, ddof=1)) if len(values) > 1 else 0.0,
                    "n": len(values),
                    "by_seed": by_seed,
                }
            else:
                metrics_doc[metric] = {
                    "mean": None,
                    "sd": None,
                    "n": 0,
                    "by_seed": by_seed,
                }
        aggregates.append(
            {
                "D": int(dim),
                "split": str(split),
                "variance": float(variance),
                "match_mode": match_mode or None,
                "pair": pair,
                "alpha": None if alpha < 0.0 else float(alpha),
                "n_seeds": len(entries),
                "seeds": [int(entry["seed"]) for entry in entries],
                "metrics": metrics_doc,
                "statuses": {
                    str(int(entry["seed"])): entry["status"] for entry in entries
                },
            }
        )
    return aggregates


def build_fallback_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            int(row["D"]),
            round(float(row["variance"]), 12),
            str(row.get("match_mode") or ""),
            str(row["group"]),
            _alpha_key(str(row["group"]), row.get("alpha")),
        )
        grouped.setdefault(key, []).append(row)
    summary: list[dict[str, Any]] = []
    reasons = ("too_far", "rank_deficient", "unstable", "no_normal_space")
    for key in sorted(
        grouped,
        key=lambda item: (
            item[0],
            item[1],
            item[2],
            item[3],
            -1.0 if item[4] is None else float(item[4]),
        ),
    ):
        dim, variance, match_mode, group, alpha = key
        entries = sorted(grouped[key], key=lambda row: int(row["seed"]))
        seeds: list[int] = []
        fractions: list[float] = []
        total_samples = 0
        fallback_count = 0
        reason_counts = {reason: 0 for reason in reasons}
        for row in entries:
            if not row.get("finite"):
                continue
            seed = int(row["seed"])
            counts = row.get("fallback_counts")
            counts = counts if isinstance(counts, dict) else {}
            total = row.get("total")
            if total is None:
                total = row.get("n_samples") or 0
            try:
                total_int = int(total)
            except (TypeError, ValueError):
                total_int = 0
            raw_fallback = row.get("fallback_count")
            if raw_fallback is None:
                raw_fallback = sum(
                    int(value)
                    for name, value in counts.items()
                    if name != "ok" and isinstance(value, (int, np.integer))
                )
            fallback_int = int(raw_fallback or 0)
            fraction = _finite_or_none(row.get("fallback_fraction"))
            if fraction is None:
                fraction = (
                    float(fallback_int) / float(total_int) if total_int > 0 else 0.0
                )
            seeds.append(seed)
            fractions.append(float(fraction))
            total_samples += total_int
            fallback_count += fallback_int
            for reason in reasons:
                value = counts.get(reason, 0)
                reason_counts[reason] += int(value or 0)
        if fractions:
            array = np.asarray(fractions, dtype=np.float64)
            mean_fraction = float(np.mean(array))
            sd_fraction = float(np.std(array, ddof=1)) if len(fractions) > 1 else 0.0
        else:
            mean_fraction = None
            sd_fraction = None
        reason_fractions = {
            reason: (
                float(reason_counts[reason]) / float(total_samples)
                if total_samples > 0
                else None
            )
            for reason in reasons
        }
        summary.append(
            {
                "D": int(dim),
                "variance": float(variance),
                "match_mode": match_mode or None,
                "group": group,
                "alpha": alpha,
                "seeds": seeds,
                "n_seeds": len(seeds),
                "total_samples": total_samples,
                "fallback_count": fallback_count,
                "fallback_fraction_mean": mean_fraction,
                "fallback_fraction_sd": sd_fraction,
                **{f"{reason}_count": reason_counts[reason] for reason in reasons},
                **{
                    f"{reason}_fraction": reason_fractions[reason] for reason in reasons
                },
            }
        )
    return summary


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


def _resolve_summary_protocol(
    layout: Layout,
    *,
    protocol: dict[str, Any] | None,
    protocol_path: Path | str | None,
    dataset: str = "mnist",
) -> tuple[dict[str, Any], str]:
    if protocol is not None:
        return validate_protocol(protocol), "argument"
    if protocol_path is not None:
        return load_protocol(protocol_path), str(protocol_path)
    normalized = str(dataset).lower()
    if normalized in ("cifar10", "cifar-10"):
        protocol_name = PROTOCOL_NAME_CIFAR10_FULL
        builder = build_cifar10_protocol
    else:
        protocol_name = PROTOCOL_NAME
        builder = build_mnist_protocol
    default_path = layout.protocol_path(protocol_name)
    if default_path.is_file():
        return load_protocol(default_path), str(default_path)
    return builder(), "protocol_default_fallback"


def _runtime_roots(protocol: dict[str, Any], layout: Layout) -> dict[str, Path | None]:
    overrides = protocol.get("runtime_overrides") or {}
    single_pair = len(protocol["dims"]) * len(protocol["seeds"]) == 1

    def _path(key: str) -> Path | None:
        raw = overrides.get(key)
        if raw is None:
            return None
        return Path(str(raw))

    extractor_override = _path("extractor_dir")
    codec_override = _path("codec_dir") if single_pair else None
    geometry_override = _path("geometry_dir") if single_pair else None
    return {
        "extractor_dir": extractor_override,
        "codec_dir": codec_override,
        "geometry_dir": geometry_override,
    }


def _scan_geometry(
    output_root: Path,
    layout: Layout,
    protocol: dict[str, Any],
    pairs: list[tuple[int, int]],
    *,
    dataset: str,
    geometry_override: Path | None,
    anomalies: list[dict[str, Any]],
    not_evaluable: list[dict[str, Any]],
    codec_records: dict[tuple[int, int], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], dict[str, Any]]]:
    geometry_records: list[dict[str, Any]] = []
    geometry_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    references = collect_referenced_geometry_ids(output_root, dataset)
    for dim, seed in pairs:
        summaries = discover_geometry_summaries(
            layout, dataset=dataset, dim=dim, seed=seed
        )
        if not summaries and geometry_override is not None:
            summary = read_geometry_summary(
                geometry_override,
                dataset=dataset,
                dim=dim,
                seed=seed,
                verify=True,
            )
            summaries = [summary]
        else:
            # Verify each discovered run (including artifact sha hashes).
            verify_paths: list[dict[str, Any]] = []
            for summary in summaries:
                verified = read_geometry_summary(
                    Path(summary["geometry_dir"]),
                    dataset=dataset,
                    dim=dim,
                    seed=seed,
                    verify=True,
                )
                verify_paths.append(verified)
            summaries = verify_paths
        for summary in summaries:
            status = summary["status"]
            geometry_id = str(summary.get("geometry_id") or "")
            geometry_dir = str(summary.get("geometry_dir") or "")
            if status in ("failed", "invalid", "corrupt"):
                kind = "failed_geometry" if status == "failed" else "invalid_artifacts"
                _add_anomaly(
                    anomalies,
                    kind,
                    stage="geometry",
                    run_id=geometry_id,
                    run_dir=geometry_dir,
                    reason=str(summary.get("reason") or status),
                    problems=summary.get("problems") or None,
                    D=int(dim),
                    seed=int(seed),
                    geometry_status=status,
                )
            elif status == "not_evaluable":
                not_evaluable.append(
                    {
                        "kind": "geometry",
                        "stage": "geometry",
                        "D": int(dim),
                        "seed": int(seed),
                        "run_id": geometry_id,
                        "path": geometry_dir,
                        "geometry_id": geometry_id,
                        "status": "not_evaluable",
                        "reason": str(
                            summary.get("reason") or "geometry not evaluable"
                        ),
                    }
                )
            record = dict(summary)
            geometry_records.append(record)
        ref_counts = references.get((int(dim), int(seed)), {})
        codec_binding = (codec_records or {}).get((int(dim), int(seed)), {})
        selected = select_geometry_summary(
            summaries,
            referenced_ids=ref_counts,
            codec_id=codec_binding.get("codec_id"),
            normalization_id=codec_binding.get("normalization_id"),
            split_id=codec_binding.get("split_id"),
        )
        if selected is not None:
            selected_id = str(selected.get("geometry_id") or "")
            selected_dir = str(selected.get("geometry_dir") or "")
            reference_count = int(ref_counts.get(selected_id, 0))
            selected["selection_reason"] = (
                "referenced_by_runs" if reference_count > 0 else "status_priority"
            )
            selected["referenced_run_count"] = reference_count
            selected["referenced_geometry_ids"] = {
                str(gid): int(count) for gid, count in sorted(ref_counts.items())
            }
            for record in geometry_records:
                if (
                    str(record.get("geometry_id") or "") == selected_id
                    and str(record.get("geometry_dir") or "") == selected_dir
                ):
                    record["selected"] = True
                    record["selection_reason"] = selected["selection_reason"]
                    record["referenced_run_count"] = reference_count
                    record["referenced_geometry_ids"] = dict(
                        selected["referenced_geometry_ids"]
                    )
                    break
        if selected is None:
            missing_path = (
                layout.root
                / "geometry"
                / dataset
                / f"D_{int(dim)}"
                / f"seed_{int(seed)}"
            )
            missing_id = f"geometry_{dataset}_D{dim}_seed{seed}"
            _add_anomaly(
                anomalies,
                "missing_geometry",
                stage="geometry",
                run_id=missing_id,
                run_dir=missing_path,
                reason=f"no geometry run found for D={dim}, seed={seed}",
                D=int(dim),
                seed=int(seed),
            )
            selected = {
                "geometry_id": missing_id,
                "geometry_dir": str(missing_path),
                "status": "missing",
                "reason": "missing geometry run",
                "d_est": None,
                "d_used": None,
                "relative_codim": None,
                "rounding_rule": None,
                "k_values": None,
                "reference_k": None,
                "n_bank": None,
                "bank_bytes": None,
                "bank_file_bytes": None,
                "index_bytes": None,
                "index_file_bytes": None,
                "evaluable": False,
                "problems": [],
            }
        geometry_by_pair[(dim, seed)] = selected
    return geometry_records, geometry_by_pair


def _scan_codecs_and_extractor(
    layout: Layout,
    protocol: dict[str, Any],
    pairs: list[tuple[int, int]],
    *,
    dataset: str,
    inspector: _RunInspector,
    anomalies: list[dict[str, Any]],
    roots: dict[str, Path | None],
) -> tuple[dict[tuple[int, int], dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    codec_records: dict[tuple[int, int], dict[str, Any]] = {}
    codec_reconstruction: list[dict[str, Any]] = []
    for dim, seed in pairs:
        if roots["codec_dir"] is not None and roots["codec_dir"].is_dir():
            codec_dir = roots["codec_dir"]
        else:
            codec_dir = layout.codec_dir(dataset, dim, seed)
        rec = inspector.inspect(codec_dir)
        _notify_issue(
            anomalies,
            rec,
            stage="codec",
            expected_run_id=str(
                rec.get("manifest", {}).get("run_id")
                or f"codec_{dataset}_D{dim}_seed{seed}"
            ),
            missing_kind="missing_codec",
            failed_kind="failed_codec",
            extra={"D": int(dim), "seed": int(seed)},
        )
        manifest = rec.get("manifest") or {}
        config_inner = rec.get("config_inner") or {}
        bindings = {
            "codec_dir": str(codec_dir),
            "codec_id": manifest.get("codec_id") or manifest.get("model_id"),
            "weights_hash": manifest.get("codec_weights_hash")
            or manifest.get("weights_hash"),
            "normalization_id": manifest.get("normalization_id")
            or config_inner.get("normalization_id"),
            "split_id": manifest.get("split_id") or config_inner.get("split_id"),
        }
        codec_records[(int(dim), int(seed))] = {
            "record": rec,
            "dir": codec_dir,
            **bindings,
        }
        recon_doc, _recon_error = _read_json_dict(
            codec_dir / "reconstruction_metrics.json"
        )
        reconstruction = recon_doc.get("reconstruction")
        if isinstance(reconstruction, dict):
            for split_name in sorted(reconstruction):
                metrics = reconstruction[split_name]
                if not isinstance(metrics, dict):
                    continue
                codec_reconstruction.append(
                    {
                        "D": int(dim),
                        "seed": int(seed),
                        "split": str(split_name),
                        "n_samples": metrics.get("n_samples"),
                        "mse": metrics.get("mse"),
                        "rmse": metrics.get("rmse"),
                        "mae": metrics.get("mae"),
                        "max_abs_error": metrics.get("max_abs_error"),
                        "psnr_db": metrics.get("psnr_db"),
                        "finite": metrics.get("finite"),
                    }
                )
    extractor_id = str(protocol["extractor"]["id"])
    extractor_override = (
        roots["extractor_dir"] is not None and roots["extractor_dir"].is_dir()
    )
    if extractor_override:
        extractor_dir = roots["extractor_dir"]
    else:
        extractor_dir = layout.extractor_dir(extractor_id)
    extractor_rec = inspector.inspect(extractor_dir)
    extractor_meta, _meta_error = _read_json_dict(extractor_dir / "meta.json")
    if (
        extractor_override
        and extractor_rec.get("status") == "missing"
        and extractor_meta
    ):
        weights_path_raw = extractor_meta.get("weights_path")
        expected_sha = extractor_meta.get("weights_sha256")
        weights_ok = False
        weights_reason = ""
        if not weights_path_raw:
            weights_reason = "extractor meta missing weights_path"
        else:
            weights_file = Path(str(weights_path_raw)).expanduser()
            if not weights_file.is_file():
                weights_reason = f"missing extractor weights: {weights_file}"
            else:
                try:
                    actual_sha = sha256_file(weights_file)
                    expected_text = None if expected_sha is None else str(expected_sha)
                    if expected_text and actual_sha != expected_text:
                        weights_reason = (
                            f"extractor weights sha256 mismatch: expected "
                            f"{expected_text}, got {actual_sha}"
                        )
                    else:
                        weights_ok = True
                except Exception as exc:  # noqa: BLE001 - corrupt weights
                    weights_reason = f"failed to hash extractor weights: {exc}"
        external_status = "ok" if weights_ok else "invalid"
        extractor_rec = {
            "path": str(extractor_dir),
            "manifest_path": str(extractor_dir / "manifest.json"),
            "config_path": str(extractor_dir / "config.json"),
            "exists": True,
            "manifest": {
                "run_id": str(extractor_meta.get("extractor_id") or extractor_id),
                "status": external_status,
                "extractor_id": extractor_meta.get("extractor_id"),
                "extractor_type": extractor_meta.get("extractor_type"),
                "weights_path": weights_path_raw,
                "weights_sha256": expected_sha,
                "feature_dim": extractor_meta.get("feature_dim"),
            },
            "config": {},
            "config_inner": {},
            "timings": {},
            "problems": (
                []
                if weights_ok
                else [
                    {
                        "kind": "invalid_weights",
                        "path": str(weights_path_raw),
                        "reason": weights_reason,
                    }
                ]
            ),
            "manifest_status": external_status,
            "status": external_status,
            "reason": "" if weights_ok else weights_reason,
            "healthy": weights_ok,
            "external_override": True,
        }
        if not weights_ok:
            _add_anomaly(
                anomalies,
                "invalid_weights",
                stage="extractor",
                run_id=str(extractor_meta.get("extractor_id") or extractor_id),
                run_dir=extractor_dir,
                reason=weights_reason,
                path=weights_path_raw,
                problems=extractor_rec["problems"],
            )
    else:
        _notify_issue(
            anomalies,
            extractor_rec,
            stage="extractor",
            expected_run_id=str(
                extractor_rec.get("manifest", {}).get("run_id") or extractor_id
            ),
            missing_kind="missing_extractor",
            failed_kind="failed_extractor",
        )
    actual_extractor_id = str(
        extractor_meta.get("extractor_id")
        or extractor_rec.get("manifest", {}).get("extractor_id")
        or extractor_id
    )
    extractor_record = {
        "record": extractor_rec,
        "dir": extractor_dir,
        "extractor_id": actual_extractor_id,
        "protocol_extractor_id": extractor_id,
        "meta": extractor_meta,
        "extractor_type": extractor_meta.get("extractor_type")
        or extractor_rec.get("manifest", {}).get("extractor_type"),
        "weights_path": extractor_meta.get("weights_path")
        or extractor_rec.get("manifest", {}).get("weights_path"),
        "weights_sha256": extractor_meta.get("weights_sha256")
        or extractor_rec.get("manifest", {}).get("weights_sha256"),
        "feature_dim": extractor_meta.get("feature_dim")
        or extractor_rec.get("manifest", {}).get("feature_dim"),
        "library": extractor_meta.get("library"),
        "preprocessing": extractor_meta.get("preprocessing"),
        "external_override": extractor_override
        and not (extractor_dir / "manifest.json").is_file(),
    }
    return codec_records, codec_reconstruction, extractor_record


def _scan_actual_stage_dirs(
    layout: Layout,
    stage: str,
    inspector: _RunInspector,
    anomalies: list[dict[str, Any]],
    *,
    root_relatives: tuple[tuple[str, ...], ...],
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for parts in root_relatives:
        root = layout.root.joinpath(*parts)
        if not root.is_dir():
            continue
        for run_dir in find_run_dirs(root):
            rec = inspector.inspect(run_dir)
            records[str(run_dir)] = rec
            status = rec.get("status")
            if status in ("failed", "invalid", "corrupt"):
                _notify_issue(
                    anomalies,
                    rec,
                    stage=stage,
                    failed_kind=f"failed_{stage}"
                    if stage != "evaluate"
                    else "failed_evaluation",
                    notify_missing=False,
                )
    return records


def _scan_evals(
    layout: Layout,
    inspector: _RunInspector,
    anomalies: list[dict[str, Any]],
    *,
    dataset: str,
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    root = layout.root / "evaluation" / dataset
    if not root.is_dir():
        return records
    for eval_dir in find_run_dirs(root):
        rec = inspector.inspect(eval_dir)
        metrics: dict[str, Any] = {}
        metrics_error: str | None = None
        metrics_path = eval_dir / "metrics.json"
        if rec.get("status") in ("ok", "not_evaluable"):
            metrics, metrics_error = _read_json_dict(metrics_path)
            if metrics_error is not None:
                _add_anomaly(
                    anomalies,
                    "missing_metrics"
                    if "missing" in metrics_error
                    else "corrupt_metrics",
                    stage="evaluate",
                    run_id=str(rec["manifest"].get("run_id", eval_dir.name)),
                    run_dir=eval_dir,
                    reason=metrics_error,
                    problems=[{"path": str(metrics_path), "reason": metrics_error}],
                )
                rec["status"] = "invalid"
                rec["healthy"] = False
                rec["problem_note"] = metrics_error
            else:
                try:
                    validate_metric_values(
                        metrics, context=f"full summary evaluation {eval_dir.name}"
                    )
                except MetricError as exc:
                    _add_anomaly(
                        anomalies,
                        "nonfinite_metrics",
                        stage="evaluate",
                        run_id=str(rec["manifest"].get("run_id", eval_dir.name)),
                        run_dir=eval_dir,
                        reason=str(exc),
                    )
                    rec["status"] = "invalid"
                    rec["healthy"] = False
                if metrics.get("finite") is False:
                    _add_anomaly(
                        anomalies,
                        "nonfinite_metrics",
                        stage="evaluate",
                        run_id=str(rec["manifest"].get("run_id", eval_dir.name)),
                        run_dir=eval_dir,
                        reason="metrics.json finite=false",
                    )
                    rec["status"] = "invalid"
                    rec["healthy"] = False
        elif rec.get("status") in ("failed", "invalid", "corrupt"):
            _notify_issue(
                anomalies,
                rec,
                stage="evaluate",
                failed_kind="failed_evaluation",
                notify_missing=False,
            )
        rec["metrics"] = metrics
        rec["metrics_path"] = str(metrics_path)
        records[str(eval_dir)] = rec
    return records


def collect_full_summary(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    *,
    protocol: dict[str, Any] | None = None,
    protocol_path: Path | str | None = None,
    split: str = "val",
    dataset: str | None = None,
) -> dict[str, Any]:
    """Read the diagnostics tree and collect tables without writing anything."""
    if split not in ("val", "test"):
        raise FullSummaryError(f"unsupported split {split!r}")
    requested_dataset = str(dataset or "mnist").lower()
    if requested_dataset == "cifar-10":
        requested_dataset = "cifar10"
    if requested_dataset not in ("mnist", "cifar10"):
        raise FullSummaryError(f"unsupported dataset {dataset!r}")
    layout = Layout(output_root)
    resolved_protocol, protocol_source = _resolve_summary_protocol(
        layout,
        protocol=protocol,
        protocol_path=protocol_path,
        dataset=requested_dataset,
    )
    protocol_dataset = str(resolved_protocol["dataset"]).lower()
    protocol_name = str(
        resolved_protocol.get("protocol_name")
        or (
            PROTOCOL_NAME_CIFAR10_FULL
            if protocol_dataset == "cifar10"
            else PROTOCOL_NAME
        )
    )
    protocol_present = (
        protocol is not None
        or protocol_path is not None
        or layout.protocol_path(protocol_name).is_file()
    )
    roots = _runtime_roots(resolved_protocol, layout)
    pairs = [
        (int(dim), int(seed))
        for dim in resolved_protocol["dims"]
        for seed in resolved_protocol["seeds"]
    ]
    anomalies: list[dict[str, Any]] = []
    not_evaluable: list[dict[str, Any]] = []
    inspector = _RunInspector(anomalies)

    codec_records, codec_reconstruction, extractor_record = _scan_codecs_and_extractor(
        layout,
        resolved_protocol,
        pairs,
        dataset=protocol_dataset,
        inspector=inspector,
        anomalies=anomalies,
        roots=roots,
    )
    geometry_records, geometry_by_pair = _scan_geometry(
        Path(output_root),
        layout,
        resolved_protocol,
        pairs,
        dataset=protocol_dataset,
        geometry_override=roots["geometry_dir"],
        anomalies=anomalies,
        not_evaluable=not_evaluable,
        codec_records=codec_records,
    )

    plan = build_full_plan(
        resolved_protocol,
        geometry_by_pair=geometry_by_pair,
        split=split,
        output_root=output_root,
    )
    for entry in plan.get("not_evaluable", []):
        not_evaluable.append(
            {
                "kind": "skipped_group",
                "stage": "sample",
                "D": int(entry.get("D", -1)),
                "seed": int(entry.get("seed", -1)),
                "variance": entry.get("variance"),
                "match_mode": entry.get("match_mode"),
                "group": entry.get("group"),
                "alpha": entry.get("alpha"),
                "flow_id": entry.get("flow_id"),
                "run_id": entry.get("sample_run_id"),
                "path": entry.get("sample_run_dir"),
                "status": "not_evaluable",
                "reason": str(entry.get("reason") or "not evaluable"),
            }
        )

    # Scan actual flow/sample/evaluation dirs and backfill stage issues.
    _scan_actual_stage_dirs(
        layout,
        "flow",
        inspector,
        anomalies,
        root_relatives=(("flows", protocol_dataset),),
    )
    _scan_actual_stage_dirs(
        layout,
        "sample",
        inspector,
        anomalies,
        root_relatives=(("samples", protocol_dataset),),
    )
    actual_eval_records = _scan_evals(
        layout, inspector, anomalies, dataset=protocol_dataset
    )

    flow_records: dict[tuple[int, int, str], dict[str, Any]] = {}
    flow_inventory: list[dict[str, Any]] = []
    for flow_entry in plan["flow_runs"]:
        if flow_entry.get("status") != "planned":
            continue
        dim = int(flow_entry["D"])
        seed = int(flow_entry["seed"])
        flow_id = str(flow_entry["flow_id"])
        flow_dir = Path(str(flow_entry["flow_dir"]))
        rec = inspector.inspect(flow_dir)
        _notify_issue(
            anomalies,
            rec,
            stage="flow",
            expected_run_id=flow_id,
            missing_kind="missing_flow",
            failed_kind="failed_flow",
            extra={
                "D": dim,
                "seed": seed,
                "flow_id": flow_id,
                "group": flow_entry.get("group"),
            },
        )
        if rec.get("status") == "not_evaluable":
            _add_anomaly(
                anomalies,
                "unexpected_not_evaluable",
                stage="flow",
                run_id=flow_id,
                run_dir=flow_dir,
                reason=str(rec.get("reason") or "unexpected not_evaluable flow"),
                D=dim,
                seed=seed,
                flow_id=flow_id,
            )
        manifest = rec.get("manifest") or {}
        record_doc = {
            "record": rec,
            "flow_dir": flow_dir,
            "flow_id": flow_id,
            "D": dim,
            "seed": seed,
            "group": manifest.get("group", flow_entry.get("group")),
            "inflation": manifest.get("inflation", flow_entry.get("inflation")),
            "match_mode": manifest.get("match_mode", flow_entry.get("match_mode")),
            "sig2_ref": _finite_or_none(manifest.get("sig2_ref")),
            "sig2_actual": _finite_or_none(
                manifest.get("sig2_actual", manifest.get("actual_directional_variance"))
            ),
            "actual_directional_variance": _finite_or_none(
                manifest.get(
                    "actual_directional_variance",
                    manifest.get("direction_variance", manifest.get("sig2_actual")),
                )
            ),
            "expected_mean_squared_perturbation": _finite_or_none(
                manifest.get("expected_mean_squared_perturbation")
            ),
            "empirical_mean_squared_perturbation": _finite_or_none(
                manifest.get("empirical_mean_squared_perturbation")
            ),
            "val_empirical_mean_squared_perturbation": _finite_or_none(
                manifest.get("val_empirical_mean_squared_perturbation")
            ),
            "empirical_directional_variance": _finite_or_none(
                manifest.get("empirical_directional_variance")
            ),
            "d_est": _finite_or_none(manifest.get("d_est")),
            "d_used": manifest.get("d_used"),
            "relative_codim": _finite_or_none(manifest.get("relative_codim")),
            "rounding_rule": manifest.get("rounding_rule"),
            "geometry_id": manifest.get("geometry_id"),
            "geometry_dir": manifest.get("geometry_dir"),
            "geometry_status": manifest.get("geometry_status"),
            "geometry_reason": manifest.get("geometry_reason"),
            "target_distribution": manifest.get("target_distribution"),
            "best_val_nll_per_dim": _finite_or_none(
                manifest.get("best_val_nll_per_dim")
            ),
            "weights_hash": manifest.get(
                "flow_weights_hash", manifest.get("weights_hash")
            ),
            "model_id": manifest.get("model_id", manifest.get("flow_model_id")),
            "training_config_hash": manifest.get("training_config_hash"),
            "train_s": _finite_or_none(
                manifest.get("train_seconds")
                if manifest.get("train_seconds") is not None
                else (manifest.get("timings") or {}).get("train_s")
            ),
            "codec_id": manifest.get("codec_id"),
            "codec_weights_hash": manifest.get("codec_weights_hash"),
            "normalization_id": manifest.get("normalization_id"),
            "split_id": manifest.get("split_id"),
        }
        flow_records[(dim, seed, flow_id)] = record_doc
        flow_inventory.append(
            {
                "stage": "flow",
                "D": dim,
                "seed": seed,
                "run_id": flow_id,
                "path": str(flow_dir),
                "status": rec.get("status"),
                "healthy": bool(rec.get("healthy")),
                "reason": rec.get("reason") or "",
                "flow_id": flow_id,
                "group": record_doc["group"],
                "inflation": record_doc["inflation"],
                "match_mode": record_doc["match_mode"],
                "split": split,
            }
        )

    # Expected sample and evaluation runs.
    planned_sample_entries = [
        entry
        for entry in plan["sample_runs"]
        if entry.get("status") == "planned" and entry.get("sample_run_dir")
    ]
    unique_sample_entries: dict[str, dict[str, Any]] = {}
    for entry in sorted(
        planned_sample_entries,
        key=lambda item: (
            not bool(item.get("is_canonical", True)),
            str(item["sample_run_dir"]),
            str(item["group"]),
            -1.0 if item["alpha"] is None else float(item["alpha"]),
        ),
    ):
        unique_sample_entries.setdefault(str(entry["sample_run_dir"]), entry)

    sample_inventory: list[dict[str, Any]] = []
    eval_inventory: list[dict[str, Any]] = []
    sample_records_by_dir: dict[str, dict[str, Any]] = {}
    eval_by_sample_dir: dict[str, dict[str, Any]] = {}
    for sample_dir_str, entry in sorted(unique_sample_entries.items()):
        sample_dir = Path(sample_dir_str)
        rec = inspector.inspect(sample_dir)
        _notify_issue(
            anomalies,
            rec,
            stage="sample",
            expected_run_id=str(entry.get("sample_run_id")),
            missing_kind="missing_sample",
            failed_kind="failed_sample",
            extra={
                "D": int(entry["D"]),
                "seed": int(entry["seed"]),
                "flow_id": entry.get("flow_id"),
                "group": entry.get("group"),
                "alpha": entry.get("alpha"),
                "variance": entry.get("variance"),
                "match_mode": entry.get("match_mode"),
            },
        )
        if rec.get("status") == "not_evaluable":
            not_evaluable.append(
                {
                    "kind": "sample",
                    "stage": "sample",
                    "D": int(entry["D"]),
                    "seed": int(entry["seed"]),
                    "variance": entry.get("variance"),
                    "match_mode": entry.get("match_mode"),
                    "group": entry.get("group"),
                    "alpha": entry.get("alpha"),
                    "flow_id": entry.get("flow_id"),
                    "run_id": str(entry.get("sample_run_id")),
                    "path": sample_dir_str,
                    "status": "not_evaluable",
                    "reason": str(rec.get("reason") or "sample not evaluable"),
                }
            )
        sample_records_by_dir[sample_dir_str] = {"record": rec, "entry": entry}
        sample_inventory.append(
            {
                "stage": "sample",
                "D": int(entry["D"]),
                "seed": int(entry["seed"]),
                "run_id": str(
                    rec.get("manifest", {}).get("run_id") or entry.get("sample_run_id")
                ),
                "path": sample_dir_str,
                "status": rec.get("status"),
                "healthy": bool(rec.get("healthy")),
                "reason": rec.get("reason") or "",
                "flow_id": entry.get("flow_id"),
                "group": entry.get("group"),
                "alpha": entry.get("alpha"),
                "variance": entry.get("variance"),
                "match_mode": entry.get("match_mode"),
                "split": split,
            }
        )
        dim = int(entry["D"])
        seed = int(entry["seed"])
        group = str(entry["group"])
        alpha_for_id = (
            float(entry["alpha"])
            if group in ("F", "E") and entry["alpha"] is not None
            else None
        )
        eval_id = make_full_eval_id(
            dataset=protocol_dataset,
            dim=dim,
            seed=seed,
            flow_id=str(entry["flow_id"]),
            group=group,
            alpha=alpha_for_id,
            sample_seed=int(entry["sample_seed"]),
            n_samples=int(entry["n_samples"]),
            split=split,
        )
        eval_dir = layout.evaluation_dir(protocol_dataset, dim, seed, eval_id)
        eval_rec = actual_eval_records.get(str(eval_dir)) or inspector.inspect(eval_dir)
        if eval_rec.get("status") not in ("ok", "not_evaluable"):
            # Only notify missing when the evaluation directory truly is absent.
            _notify_issue(
                anomalies,
                eval_rec,
                stage="evaluate",
                expected_run_id=eval_id,
                missing_kind="missing_evaluation",
                failed_kind="failed_evaluation",
                extra={
                    "D": dim,
                    "seed": seed,
                    "flow_id": entry.get("flow_id"),
                    "group": group,
                    "alpha": entry.get("alpha"),
                    "sample_run_id": str(entry.get("sample_run_id")),
                    "sample_run_dir": sample_dir_str,
                },
                notify_missing=True,
            )
        if eval_rec.get("status") == "not_evaluable":
            not_evaluable.append(
                {
                    "kind": "evaluation",
                    "stage": "evaluate",
                    "D": dim,
                    "seed": seed,
                    "flow_id": entry.get("flow_id"),
                    "group": group,
                    "alpha": entry.get("alpha"),
                    "run_id": eval_id,
                    "path": str(eval_dir),
                    "status": "not_evaluable",
                    "reason": str(eval_rec.get("reason") or "evaluation not evaluable"),
                }
            )
        eval_inventory.append(
            {
                "stage": "evaluate",
                "D": dim,
                "seed": seed,
                "run_id": eval_id,
                "path": str(eval_dir),
                "status": eval_rec.get("status"),
                "healthy": bool(eval_rec.get("healthy")),
                "reason": eval_rec.get("reason") or "",
                "flow_id": entry.get("flow_id"),
                "group": group,
                "alpha": entry.get("alpha"),
                "sample_run_id": str(entry.get("sample_run_id")),
                "sample_run_dir": sample_dir_str,
                "split": split,
            }
        )
        eval_by_sample_dir[sample_dir_str] = {
            "record": eval_rec,
            "eval_id": eval_id,
            "eval_dir": eval_dir,
        }

    # Build per-configuration rows (including aliases sharing an NID flow).
    rows: list[dict[str, Any]] = []
    for entry in planned_sample_entries:
        sample_dir_str = str(entry["sample_run_dir"])
        sample_bundle = sample_records_by_dir.get(sample_dir_str)
        if sample_bundle is None:
            continue
        sample_rec = sample_bundle["record"]
        sample_manifest = sample_rec.get("manifest") or {}
        sample_config = sample_rec.get("config_inner") or {}
        eval_bundle = eval_by_sample_dir.get(sample_dir_str)
        eval_rec = eval_bundle["record"] if eval_bundle else None
        eval_manifest = (eval_rec or {}).get("manifest") or {}
        eval_metrics = (eval_rec or {}).get("metrics") or {}
        eval_ok = bool(
            eval_rec is not None
            and eval_rec.get("status") == "ok"
            and eval_rec.get("healthy")
        )
        sample_ok = bool(sample_rec.get("healthy"))
        dim = int(entry["D"])
        seed = int(entry["seed"])
        flow_id = str(entry["flow_id"])
        flow_doc = flow_records.get((dim, seed, flow_id), {})
        geometry_selected = geometry_by_pair.get((dim, seed), {})
        eval_mismatch = False
        if eval_ok:
            checks = {
                "sample_run_dir": (
                    eval_metrics.get(
                        "sample_run_dir", eval_manifest.get("sample_run_dir")
                    ),
                    sample_dir_str,
                ),
                "flow_id": (
                    eval_metrics.get("flow_id", eval_manifest.get("flow_id")),
                    flow_id,
                ),
                "y_batch_id": (
                    eval_metrics.get("y_batch_id", eval_manifest.get("y_batch_id")),
                    sample_config.get("y_batch_id", sample_manifest.get("y_batch_id")),
                ),
                "base_batch_id": (
                    eval_metrics.get(
                        "base_batch_id", eval_manifest.get("base_batch_id")
                    ),
                    sample_config.get(
                        "base_batch_id", sample_manifest.get("base_batch_id")
                    ),
                ),
                "base_batch_sha256": (
                    eval_metrics.get(
                        "base_batch_sha256", eval_manifest.get("base_batch_sha256")
                    ),
                    sample_config.get(
                        "base_batch_sha256",
                        sample_manifest.get("base_batch_sha256"),
                    ),
                ),
            }
            mismatches = []
            for name, (recorded, expected) in checks.items():
                if (
                    recorded is not None
                    and expected is not None
                    and str(recorded) != str(expected)
                ):
                    mismatches.append(f"{name}: eval={recorded!r} sample={expected!r}")
            if mismatches:
                eval_mismatch = True
                eval_ok = False
                _add_anomaly(
                    anomalies,
                    "evaluation_mismatch",
                    stage="evaluate",
                    run_id=str(
                        eval_rec.get("manifest", {}).get(
                            "run_id", eval_bundle["eval_id"] if eval_bundle else ""
                        )
                    ),
                    run_dir=(eval_bundle["eval_dir"] if eval_bundle else None),
                    reason="; ".join(mismatches),
                    D=dim,
                    seed=seed,
                    flow_id=flow_id,
                    group=entry.get("group"),
                    alpha=entry.get("alpha"),
                    sample_run_dir=sample_dir_str,
                )
        metric_values = {
            name: (_finite_or_none(eval_metrics.get(name)) if eval_ok else None)
            for name in METRIC_FIELDS
        }
        row_finite = bool(
            sample_ok
            and eval_ok
            and all(value is not None for value in metric_values.values())
        )
        sample_timings = sample_rec.get("timings") or {}
        eval_timings = eval_rec.get("timings") if eval_rec else {}
        if not isinstance(eval_timings, dict) or not eval_timings:
            eval_timings = {}
            if eval_rec:
                metrics_timings = eval_metrics.get("timings")
                if isinstance(metrics_timings, dict):
                    eval_timings = {
                        str(name): float(value)
                        for name, value in metrics_timings.items()
                        if _finite_or_none(value) is not None
                    }
        timings: dict[str, float] = {}
        for key, value in sample_timings.items():
            number = _finite_or_none(value)
            if number is not None:
                timings[str(key)] = number
        if flow_doc.get("train_s") is not None:
            timings.setdefault("train_s", float(flow_doc["train_s"]))
        for key, value in eval_timings.items():
            number = _finite_or_none(value)
            if number is not None:
                timings[str(key)] = number
        if "e2e_s" in sample_timings:
            timings["sample_e2e_s"] = timings.get("e2e_s")
        if "e2e_s" in eval_timings:
            timings["evaluation_e2e_s"] = timings.get("e2e_s")
        flow_group = flow_doc.get("group")
        group = str(entry["group"])
        alpha = entry.get("alpha")
        match_mode = entry.get("match_mode")
        sig2_ref = float(entry.get("sig2_ref", entry.get("variance", 0.0)))
        direction_variance = _finite_or_none(
            sample_config.get(
                "direction_variance", sample_manifest.get("direction_variance")
            )
        )
        sig2_actual = _finite_or_none(
            flow_doc.get("sig2_actual")
            if flow_doc.get("sig2_actual") is not None
            else sample_config.get("sig2_actual", sample_manifest.get("sig2_actual"))
        )
        actual_directional = _finite_or_none(
            flow_doc.get("actual_directional_variance")
            if flow_doc.get("actual_directional_variance") is not None
            else sample_config.get(
                "direction_variance",
                sample_manifest.get("direction_variance", sig2_actual),
            )
        )
        geometry_id = (
            sample_config.get("geometry_id", sample_manifest.get("geometry_id"))
            or flow_doc.get("geometry_id")
            or geometry_selected.get("geometry_id")
        )
        d_est = _finite_or_none(
            sample_config.get("d_est", sample_manifest.get("d_est"))
        )
        if d_est is None:
            d_est = flow_doc.get("d_est")
        if d_est is None:
            d_est = _finite_or_none(geometry_selected.get("d_est"))
        d_used_raw = sample_config.get("d_used", sample_manifest.get("d_used"))
        if d_used_raw is None:
            d_used_raw = flow_doc.get("d_used")
        if d_used_raw is None:
            d_used_raw = geometry_selected.get("d_used")
        relative_codim = _finite_or_none(
            sample_config.get("relative_codim", sample_manifest.get("relative_codim"))
        )
        if relative_codim is None:
            relative_codim = flow_doc.get("relative_codim")
        if relative_codim is None:
            relative_codim = _finite_or_none(geometry_selected.get("relative_codim"))
        rounding_rule = (
            sample_config.get("rounding_rule", sample_manifest.get("rounding_rule"))
            or flow_doc.get("rounding_rule")
            or geometry_selected.get("rounding_rule")
        )
        geometry_status = sample_config.get(
            "geometry_status",
            sample_manifest.get("geometry_status", geometry_selected.get("status")),
        )
        geometry_reason = (
            sample_config.get("geometry_reason", sample_manifest.get("geometry_reason"))
            or geometry_selected.get("reason")
            or ""
        )
        fallback_counts = sample_manifest.get(
            "fallback_counts", sample_config.get("fallback_counts")
        )
        geometry_bank = geometry_selected
        if geometry_id and geometry_bank.get("geometry_id") != geometry_id:
            for candidate in geometry_records:
                if candidate.get("geometry_id") == geometry_id:
                    geometry_bank = candidate
                    break
        bank_fields = {
            key: geometry_bank.get(key)
            for key in (
                "n_bank",
                "bank_bytes",
                "bank_file_bytes",
                "index_bytes",
                "index_file_bytes",
                "latent_bank_path",
                "latent_index_path",
            )
        }
        memory_doc = eval_metrics.get("memory") if eval_ok else None
        library_doc = eval_metrics.get("library_verification") if eval_ok else None
        memory_fields: dict[str, Any] = {
            "memory_check": False,
            "memory_group": None,
            "memory_n_train_library": None,
            "memory_n_heldout": None,
            "memory_quantile": None,
            "memory_threshold_distance": None,
            "memory_extreme_threshold_distance": None,
            "memory_flagged_count": None,
            "memory_flagged_fraction": None,
            "memory_generated_median_distance": None,
            "memory_heldout_median_distance": None,
            "memory_ks_statistic": None,
            "memory_median_ratio": None,
            "memory_case_ids": [],
            "memory_cases": [],
            "memory_files": {},
        }
        if isinstance(memory_doc, dict):
            groups_doc = memory_doc.get("groups")
            groups_doc = groups_doc if isinstance(groups_doc, dict) else {}
            memory_group = memory_doc.get("sample_group")
            if memory_group is None and len(groups_doc) == 1:
                memory_group = next(iter(groups_doc))
            group_doc = (
                groups_doc.get(memory_group, {})
                if isinstance(memory_group, str)
                else {}
            )
            mem_doc = group_doc.get("memory", {}) if isinstance(group_doc, dict) else {}
            thresholds_doc = memory_doc.get("thresholds")
            thresholds_doc = thresholds_doc if isinstance(thresholds_doc, dict) else {}
            distance_stats = (
                group_doc.get("distance_stats", {})
                if isinstance(group_doc, dict)
                else {}
            )
            heldout_block = memory_doc.get("heldout")
            heldout_stats = (
                heldout_block.get("distance_stats", {})
                if isinstance(heldout_block, dict)
                else {}
            )
            memory_fields.update(
                {
                    "memory_check": True,
                    "memory_group": memory_group,
                    "memory_n_train_library": memory_doc.get("n_train_library"),
                    "memory_n_heldout": memory_doc.get("n_heldout"),
                    "memory_quantile": _finite_or_none(thresholds_doc.get("quantile")),
                    "memory_threshold_distance": _finite_or_none(
                        thresholds_doc.get("heldout_quantile_distance")
                    ),
                    "memory_extreme_threshold_distance": _finite_or_none(
                        thresholds_doc.get("heldout_min_distance")
                    ),
                    "memory_flagged_count": (
                        None
                        if not isinstance(mem_doc, dict)
                        else mem_doc.get("flagged_count")
                    ),
                    "memory_flagged_fraction": _finite_or_none(
                        (
                            group_doc.get("flagged_fraction")
                            if isinstance(group_doc, dict)
                            else None
                        )
                        if isinstance(group_doc, dict)
                        and group_doc.get("flagged_fraction") is not None
                        else (
                            mem_doc.get("flagged_fraction")
                            if isinstance(mem_doc, dict)
                            else None
                        )
                    ),
                    "memory_generated_median_distance": _finite_or_none(
                        distance_stats.get("median")
                        if isinstance(distance_stats, dict)
                        else None
                    ),
                    "memory_heldout_median_distance": _finite_or_none(
                        heldout_stats.get("median")
                        if isinstance(heldout_stats, dict)
                        else None
                    ),
                    "memory_ks_statistic": _finite_or_none(
                        group_doc.get("ks_statistic")
                        if isinstance(group_doc, dict)
                        else None
                    ),
                    "memory_median_ratio": _finite_or_none(
                        group_doc.get("median_ratio")
                        if isinstance(group_doc, dict)
                        else None
                    ),
                    "memory_case_ids": list(
                        mem_doc.get("case_ids", []) if isinstance(mem_doc, dict) else []
                    ),
                    "memory_cases": list(
                        mem_doc.get("cases", []) if isinstance(mem_doc, dict) else []
                    ),
                    "memory_files": dict(eval_metrics.get("memory_files") or {}),
                }
            )
        row_eval_id = (
            eval_manifest.get("run_id", eval_bundle["eval_id"]) if eval_bundle else None
        )
        row_eval_dir = str(eval_bundle["eval_dir"]) if eval_bundle else None
        memory_required = bool(
            resolved_protocol.get("evaluation", {}).get("memory_check", False)
        )
        if eval_ok and memory_required:
            if not isinstance(memory_doc, dict):
                _add_anomaly(
                    anomalies,
                    "missing_memory_check",
                    stage="evaluate",
                    run_id=str(row_eval_id or ""),
                    run_dir=row_eval_dir,
                    reason="evaluation metrics are missing embedded memory check",
                    D=dim,
                    seed=seed,
                    flow_id=flow_id,
                    group=group,
                    alpha=alpha,
                )
            else:
                for role in (
                    "json",
                    "distances_npz",
                    "distance_plot",
                    "examples_plot",
                ):
                    recorded_path = memory_fields["memory_files"].get(role)
                    if not recorded_path or not Path(str(recorded_path)).is_file():
                        _add_anomaly(
                            anomalies,
                            "missing_memory_artifact",
                            stage="evaluate",
                            run_id=str(row_eval_id or ""),
                            run_dir=row_eval_dir,
                            reason=f"missing memory artifact {role}: {recorded_path}",
                            path=recorded_path,
                            D=dim,
                            seed=seed,
                            flow_id=flow_id,
                            group=group,
                            alpha=alpha,
                        )
            if not isinstance(library_doc, dict):
                _add_anomaly(
                    anomalies,
                    "missing_library_verification",
                    stage="evaluate",
                    run_id=str(row_eval_id or ""),
                    run_dir=row_eval_dir,
                    reason="evaluation metrics are missing library_verification",
                    D=dim,
                    seed=seed,
                    flow_id=flow_id,
                    group=group,
                    alpha=alpha,
                )
            elif not bool(library_doc.get("ok")):
                _add_anomaly(
                    anomalies,
                    "library_verification_failed",
                    stage="evaluate",
                    run_id=str(row_eval_id or ""),
                    run_dir=row_eval_dir,
                    reason="library verification reported ok=false",
                    D=dim,
                    seed=seed,
                    flow_id=flow_id,
                    group=group,
                    alpha=alpha,
                )
        row = {
            "split": split,
            "D": dim,
            "seed": seed,
            "variance": float(entry.get("variance", sig2_ref)),
            "match_mode": match_mode,
            "group": group,
            "alpha": None if alpha is None else float(alpha),
            "flow_id": flow_id,
            "flow_model_id": (
                sample_manifest.get("flow_model_id")
                or sample_config.get("flow_model_id")
                or flow_doc.get("model_id")
            ),
            "flow_training_config_hash": flow_doc.get("training_config_hash"),
            "flow_match_mode": entry.get("flow_match_mode", flow_doc.get("match_mode")),
            "flow_sig2_ref": entry.get("flow_sig2_ref"),
            "flow_group": flow_group,
            "flow_status": flow_doc.get("record", {}).get("status"),
            "y_batch_id": sample_config.get(
                "y_batch_id", sample_manifest.get("y_batch_id")
            ),
            "base_batch_id": sample_config.get(
                "base_batch_id", sample_manifest.get("base_batch_id")
            ),
            "base_batch_sha256": sample_config.get(
                "base_batch_sha256", sample_manifest.get("base_batch_sha256")
            ),
            "sample_run_id": sample_manifest.get("run_id", entry.get("sample_run_id")),
            "sample_run_dir": sample_dir_str,
            "sample_status": sample_rec.get("status"),
            "sample_healthy": sample_ok,
            "sample_reason": sample_rec.get("reason") or "",
            "evaluation_run_id": (
                eval_manifest.get("run_id", eval_bundle["eval_id"])
                if eval_bundle
                else None
            ),
            "evaluation_run_dir": (
                str(eval_bundle["eval_dir"]) if eval_bundle else None
            ),
            "evaluation_status": eval_rec.get("status") if eval_rec else "missing",
            "evaluation_healthy": eval_ok,
            "evaluation_reason": (eval_rec.get("reason") or "") if eval_rec else "",
            "evaluation_mismatch": eval_mismatch,
            "finite": row_finite,
            "n_samples": sample_config.get(
                "n_samples", sample_manifest.get("n_samples")
            ),
            "n_reference_samples": eval_metrics.get("n_reference_samples")
            if eval_ok
            else None,
            "sig2_ref": sig2_ref,
            "sample_recorded_sig2_ref": _finite_or_none(
                sample_config.get("sig2_ref", sample_manifest.get("sig2_ref"))
            ),
            "sample_recorded_match_mode": sample_config.get(
                "match_mode", sample_manifest.get("match_mode")
            ),
            "sig2_actual": sig2_actual,
            "actual_directional_variance": actual_directional,
            "direction_variance": direction_variance,
            "expected_mean_squared_perturbation": flow_doc.get(
                "expected_mean_squared_perturbation"
            ),
            "empirical_mean_squared_perturbation": flow_doc.get(
                "empirical_mean_squared_perturbation"
            ),
            "val_empirical_mean_squared_perturbation": flow_doc.get(
                "val_empirical_mean_squared_perturbation"
            ),
            "empirical_directional_variance": flow_doc.get(
                "empirical_directional_variance"
            ),
            "d_est": d_est,
            "d_used": None if d_used_raw is None else int(d_used_raw),
            "relative_codim": relative_codim,
            "rounding_rule": rounding_rule
            or resolved_protocol.get("geometry", {}).get("rounding_rule"),
            "geometry_id": geometry_id,
            "geometry_status": geometry_status,
            "geometry_reason": geometry_reason,
            "neighborhood_id": sample_config.get(
                "neighborhood_id", sample_manifest.get("neighborhood_id")
            ),
            "geometry_comparison_evaluable": sample_config.get(
                "geometry_comparison_evaluable",
                sample_manifest.get("geometry_comparison_evaluable"),
            ),
            **bank_fields,
            **memory_fields,
            "library_verification_ok": (
                library_doc.get("ok") if isinstance(library_doc, dict) else None
            ),
            "library_verification": (
                dict(library_doc) if isinstance(library_doc, dict) else None
            ),
            "fallback_count": sample_manifest.get(
                "fallback_count", sample_config.get("fallback_count")
            ),
            "fallback_fraction": _finite_or_none(
                sample_manifest.get(
                    "fallback_fraction", sample_config.get("fallback_fraction")
                )
            ),
            "fallback_counts": fallback_counts,
            "fallback_fractions": sample_manifest.get(
                "fallback_fractions", sample_config.get("fallback_fractions")
            ),
            "reliable_count": sample_manifest.get(
                "reliable_count", sample_config.get("reliable_count")
            ),
            "reliable_fraction": _finite_or_none(
                sample_manifest.get(
                    "reliable_fraction", sample_config.get("reliable_fraction")
                )
            ),
            "total": sample_manifest.get("total", sample_config.get("total")),
            "frechet_distance": metric_values["frechet_distance"],
            "fid": metric_values["frechet_distance"],
            "precision": metric_values["precision"],
            "recall": metric_values["recall"],
            "coverage": metric_values["coverage"],
            "reconstruction_frechet_distance": metric_values[
                "reconstruction_frechet_distance"
            ],
            "reconstruction_fid": metric_values["reconstruction_frechet_distance"],
            "target_distribution": flow_doc.get("target_distribution"),
            "nll_per_dim": flow_doc.get("best_val_nll_per_dim"),
            "nll_validated_on": "same target distribution only; never ranked across targets",
            "extractor_id": eval_metrics.get("extractor_id") if eval_ok else None,
            "extractor_version": eval_metrics.get("extractor_version")
            if eval_ok
            else None,
            "extractor_preprocessing": (
                eval_metrics.get("extractor_preprocessing")
                or eval_metrics.get("preprocessing")
            )
            if eval_ok
            else None,
            "extractor_weights_sha256": eval_metrics.get("extractor_weights_sha256")
            if eval_ok
            else None,
            "extractor_weights_path": eval_metrics.get("extractor_weights_path")
            if eval_ok
            else None,
            "extractor_type": eval_metrics.get("extractor_type") if eval_ok else None,
            "extractor_library": extractor_record.get("library") if eval_ok else None,
            "codec_id": sample_config.get("codec_id", sample_manifest.get("codec_id"))
            or flow_doc.get("codec_id"),
            "codec_weights_hash": sample_config.get(
                "codec_weights_hash", sample_manifest.get("codec_weights_hash")
            )
            or flow_doc.get("codec_weights_hash"),
            "flow_weights_hash": sample_manifest.get("flow_weights_hash")
            or flow_doc.get("weights_hash"),
            "normalization_id": sample_config.get(
                "normalization_id", sample_manifest.get("normalization_id")
            ),
            "split_id": sample_config.get("split_id", sample_manifest.get("split_id")),
            "timings": timings,
            "sample_timings": sample_timings,
            "evaluation_timings": eval_timings,
            "worker": sample_manifest.get("worker"),
            "job_tag": sample_manifest.get("job_tag"),
            "sample_manifest_status": sample_manifest.get("status"),
            "evaluation_manifest_status": eval_manifest.get("status"),
            "config_hash": sample_config.get("config_hash"),
        }
        rows.append(row)

    rows.sort(
        key=lambda row: (
            row["D"],
            row["seed"],
            row["variance"],
            str(row.get("match_mode") or ""),
            row["group"],
            -1.0 if row["alpha"] is None else float(row["alpha"]),
            str(row.get("flow_match_mode") or ""),
            str(row.get("sample_run_dir") or ""),
        )
    )

    # Shared model / sample batch checks.
    shared_checks: list[dict[str, Any]] = []

    def _shared_failure(
        *,
        scope: str,
        dim: int,
        seed: int,
        flow_id: str | None,
        problem: str,
        run_id: str,
        run_dir: str | Path | None,
        group: str | None = None,
    ) -> None:
        shared_checks.append(
            {
                "scope": scope,
                "D": int(dim),
                "seed": int(seed),
                "flow_id": flow_id,
                "ok": False,
                "problem": problem,
                "run_id": run_id,
                "run_dir": None if run_dir is None else str(run_dir),
            }
        )
        _add_anomaly(
            anomalies,
            "shared_id_violation",
            stage=scope,
            run_id=str(run_id),
            run_dir=run_dir,
            reason=problem,
            D=int(dim),
            seed=int(seed),
            flow_id=flow_id,
            group=group,
        )

    for dim, seed in pairs:
        pair_sample_entries = sorted(unique_sample_entries.items())
        base_ids: dict[str, list[tuple[str, str]]] = defaultdict(list)
        base_shas: dict[str, list[tuple[str, str]]] = defaultdict(list)
        by_flow: dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]] = (
            defaultdict(list)
        )
        codec_hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for sample_dir_str, entry in pair_sample_entries:
            if int(entry["D"]) != dim or int(entry["seed"]) != seed:
                continue
            rec = sample_records_by_dir[sample_dir_str]["record"]
            if rec.get("status") == "missing":
                continue
            manifest = rec.get("manifest") or {}
            config_inner = rec.get("config_inner") or {}
            run_id = str(manifest.get("run_id", entry.get("sample_run_id")))
            base_id = config_inner.get("base_batch_id", manifest.get("base_batch_id"))
            if base_id is not None:
                base_ids[str(base_id)].append((run_id, sample_dir_str))
            base_sha = config_inner.get(
                "base_batch_sha256", manifest.get("base_batch_sha256")
            )
            if base_sha is not None:
                base_shas[str(base_sha)].append((run_id, sample_dir_str))
            flow_id = str(entry["flow_id"])
            by_flow[flow_id].append((sample_dir_str, entry, rec))
            codec_hash = config_inner.get(
                "codec_weights_hash", manifest.get("codec_weights_hash")
            )
            if codec_hash is not None:
                codec_hashes[str(codec_hash)].append((run_id, sample_dir_str))
        if len(base_ids) > 1:
            for base_id, entries_list in sorted(base_ids.items()):
                if len(base_ids) == 1:
                    continue
                for run_id, path in entries_list:
                    _shared_failure(
                        scope="sample_base_batch",
                        dim=dim,
                        seed=seed,
                        flow_id=None,
                        problem=(
                            f"base_batch_id mismatch within D={dim}, seed={seed}: "
                            f"found {sorted(base_ids)}"
                        ),
                        run_id=run_id,
                        run_dir=path,
                    )
        if len(base_shas) > 1:
            for base_sha, entries_list in sorted(base_shas.items()):
                for run_id, path in entries_list:
                    _shared_failure(
                        scope="sample_base_batch",
                        dim=dim,
                        seed=seed,
                        flow_id=None,
                        problem=(
                            f"base_batch_sha256 mismatch within D={dim}, seed={seed}: "
                            f"found {sorted(base_shas)}"
                        ),
                        run_id=run_id,
                        run_dir=path,
                    )
        if len(codec_hashes) > 1:
            for codec_hash, entries_list in sorted(codec_hashes.items()):
                for run_id, path in entries_list:
                    _shared_failure(
                        scope="codec_binding",
                        dim=dim,
                        seed=seed,
                        flow_id=None,
                        problem=(
                            f"codec weights_hash mismatch within D={dim}, seed={seed}: "
                            f"found {sorted(codec_hashes)}"
                        ),
                        run_id=run_id,
                        run_dir=path,
                    )
        codec_info = codec_records.get((dim, seed), {})
        expected_codec_hash = codec_info.get("weights_hash")
        if expected_codec_hash:
            for codec_hash, entries_list in codec_hashes.items():
                if codec_hash != expected_codec_hash:
                    for run_id, path in entries_list:
                        _shared_failure(
                            scope="codec_binding",
                            dim=dim,
                            seed=seed,
                            flow_id=None,
                            problem=(
                                "sample codec_weights_hash mismatch with codec run: "
                                f"sample={codec_hash}, codec={expected_codec_hash}"
                            ),
                            run_id=run_id,
                            run_dir=path,
                        )
        for flow_id in sorted(by_flow):
            items = by_flow[flow_id]
            y_ids: dict[str, list[tuple[str, str]]] = defaultdict(list)
            weight_hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)
            shared_y_hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)
            flow_mismatches: list[tuple[str, str, str]] = []
            geometry_ids: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for sample_dir_str, entry, rec in items:
                manifest = rec.get("manifest") or {}
                config_inner = rec.get("config_inner") or {}
                run_id = str(manifest.get("run_id", entry.get("sample_run_id")))
                recorded_flow = config_inner.get("flow_id", manifest.get("flow_id"))
                if recorded_flow is not None and str(recorded_flow) != str(flow_id):
                    flow_mismatches.append((run_id, sample_dir_str, str(recorded_flow)))
                y_id = config_inner.get("y_batch_id", manifest.get("y_batch_id"))
                if y_id is not None:
                    y_ids[str(y_id)].append((run_id, sample_dir_str))
                weights = manifest.get("flow_weights_hash")
                if weights is not None:
                    weight_hashes[str(weights)].append((run_id, sample_dir_str))
                shared_y = manifest.get("shared_y_sha256")
                if shared_y is not None:
                    shared_y_hashes[str(shared_y)].append((run_id, sample_dir_str))
                geo_id = config_inner.get("geometry_id", manifest.get("geometry_id"))
                if geo_id is not None:
                    geometry_ids[str(geo_id)].append((run_id, sample_dir_str))
            for run_id, path, recorded_flow in flow_mismatches:
                _shared_failure(
                    scope="flow_binding",
                    dim=dim,
                    seed=seed,
                    flow_id=flow_id,
                    problem=(
                        f"sample flow_id mismatch: expected {flow_id}, recorded "
                        f"{recorded_flow}"
                    ),
                    run_id=run_id,
                    run_dir=path,
                )
            expected_base = None
            for _, _, rec in items:
                manifest = rec.get("manifest") or {}
                config_inner = rec.get("config_inner") or {}
                expected_base = config_inner.get(
                    "base_batch_id", manifest.get("base_batch_id")
                )
                if expected_base is not None:
                    break
            expected_y = (
                make_y_batch_id(flow_id, str(expected_base))
                if expected_base is not None
                else None
            )
            if len(y_ids) > 1:
                for y_id, entries_list in sorted(y_ids.items()):
                    for run_id, path in entries_list:
                        _shared_failure(
                            scope="y_batch",
                            dim=dim,
                            seed=seed,
                            flow_id=flow_id,
                            problem=(
                                f"y_batch_id mismatch for flow {flow_id}: found "
                                f"{sorted(y_ids)}"
                            ),
                            run_id=run_id,
                            run_dir=path,
                        )
            elif expected_y is not None and y_ids:
                y_id = next(iter(y_ids))
                if y_id != expected_y:
                    for run_id, path in y_ids[y_id]:
                        _shared_failure(
                            scope="y_batch",
                            dim=dim,
                            seed=seed,
                            flow_id=flow_id,
                            problem=(
                                f"y_batch_id mismatch for flow {flow_id}: expected "
                                f"{expected_y}, recorded {y_id}"
                            ),
                            run_id=run_id,
                            run_dir=path,
                        )
            if len(weight_hashes) > 1:
                for weights, entries_list in sorted(weight_hashes.items()):
                    for run_id, path in entries_list:
                        _shared_failure(
                            scope="flow_weights",
                            dim=dim,
                            seed=seed,
                            flow_id=flow_id,
                            problem=(
                                f"flow_weights_hash mismatch for flow {flow_id}: "
                                f"found {sorted(weight_hashes)}"
                            ),
                            run_id=run_id,
                            run_dir=path,
                        )
            if len(shared_y_hashes) > 1:
                for shared_y, entries_list in sorted(shared_y_hashes.items()):
                    for run_id, path in entries_list:
                        _shared_failure(
                            scope="shared_y",
                            dim=dim,
                            seed=seed,
                            flow_id=flow_id,
                            problem=(
                                f"shared_y_sha256 mismatch for flow {flow_id}: "
                                f"found {sorted(shared_y_hashes)}"
                            ),
                            run_id=run_id,
                            run_dir=path,
                        )
            if len(geometry_ids) > 1:
                for geo_id, entries_list in sorted(geometry_ids.items()):
                    for run_id, path in entries_list:
                        _shared_failure(
                            scope="geometry_binding",
                            dim=dim,
                            seed=seed,
                            flow_id=flow_id,
                            problem=(
                                f"geometry_id mismatch for flow {flow_id}: found "
                                f"{sorted(geometry_ids)}"
                            ),
                            run_id=run_id,
                            run_dir=path,
                        )
            shared_checks.append(
                {
                    "scope": "flow_family",
                    "D": int(dim),
                    "seed": int(seed),
                    "flow_id": flow_id,
                    "ok": not (
                        flow_mismatches
                        or len(y_ids) > 1
                        or len(weight_hashes) > 1
                        or len(shared_y_hashes) > 1
                        or len(geometry_ids) > 1
                    ),
                    "base_batch_id": expected_base,
                    "y_batch_id": next(iter(y_ids)) if len(y_ids) == 1 else None,
                    "flow_weights_hash": (
                        next(iter(weight_hashes)) if len(weight_hashes) == 1 else None
                    ),
                    "n_groups": len(items),
                    "groups": sorted({str(item[1]["group"]) for item in items}),
                }
            )
        shared_checks.append(
            {
                "scope": "pair_batch",
                "D": int(dim),
                "seed": int(seed),
                "ok": len(base_ids) <= 1 and len(base_shas) <= 1,
                "base_batch_id": next(iter(base_ids)) if len(base_ids) == 1 else None,
                "base_batch_sha256": (
                    next(iter(base_shas)) if len(base_shas) == 1 else None
                ),
                "n_sample_runs": sum(len(v) for v in base_ids.values()),
            }
        )

    # Aggregates and paired differences.
    seeds = [int(seed) for seed in resolved_protocol["seeds"]]
    variances = [float(value) for value in resolved_protocol["variances"]]
    match_modes = [str(value) for value in resolved_protocol["match_modes"]]
    alphas = [float(value) for value in resolved_protocol["alphas"]]
    aggregate_statistics = aggregate_full_rows(rows, seeds=seeds)
    fallback_summary = build_fallback_summary(rows)
    paired_all = compute_paired_differences(
        rows,
        dims=[int(dim) for dim in resolved_protocol["dims"]],
        seeds=seeds,
        variances=variances,
        match_modes=match_modes,
        alphas=alphas,
        split=split,
        not_evaluable=not_evaluable,
    )
    paired_primary = [entry for entry in paired_all if entry.get("primary")]
    paired_aggregates = aggregate_paired_differences(paired_all, split=split)
    paired_primary_aggregates = aggregate_paired_differences(
        paired_primary, split=split
    )

    # Inventory + status summary.
    inventory: list[dict[str, Any]] = []
    extractor_rec = extractor_record["record"]
    inventory.append(
        {
            "stage": "extractor",
            "run_id": str(
                extractor_rec.get("manifest", {}).get("run_id")
                or resolved_protocol["extractor"]["id"]
            ),
            "path": str(extractor_record["dir"]),
            "status": extractor_rec.get("status"),
            "healthy": bool(extractor_rec.get("healthy")),
            "reason": extractor_rec.get("reason") or "",
            "extractor_id": extractor_record["extractor_id"],
            "protocol_extractor_id": extractor_record["protocol_extractor_id"],
        }
    )
    for dim, seed in pairs:
        codec_rec = codec_records.get((dim, seed), {})
        rec = codec_rec.get("record", {})
        inventory.append(
            {
                "stage": "codec",
                "D": int(dim),
                "seed": int(seed),
                "run_id": str(
                    rec.get("manifest", {}).get("run_id")
                    or f"codec_{protocol_dataset}_D{dim}_seed{seed}"
                ),
                "path": codec_rec.get("dir"),
                "status": rec.get("status"),
                "healthy": bool(rec.get("healthy")),
                "reason": rec.get("reason") or "",
                "split": split,
            }
        )
    for geometry_record in geometry_records:
        inventory.append(
            {
                "stage": "geometry",
                "D": int(geometry_record.get("D") or 0),
                "seed": int(geometry_record.get("seed") or 0),
                "run_id": str(geometry_record.get("geometry_id") or ""),
                "path": str(geometry_record.get("geometry_dir") or ""),
                "status": geometry_record.get("status"),
                "healthy": geometry_record.get("status") == "ok",
                "reason": geometry_record.get("reason") or "",
                "d_est": geometry_record.get("d_est"),
                "d_used": geometry_record.get("d_used"),
                "relative_codim": geometry_record.get("relative_codim"),
                "n_bank": geometry_record.get("n_bank"),
                "bank_bytes": geometry_record.get("bank_bytes"),
                "bank_file_bytes": geometry_record.get("bank_file_bytes"),
                "index_bytes": geometry_record.get("index_bytes"),
                "index_file_bytes": geometry_record.get("index_file_bytes"),
                "latent_bank_path": geometry_record.get("latent_bank_path"),
                "latent_index_path": geometry_record.get("latent_index_path"),
                "split": split,
            }
        )
    for geometry_by_pair_entry in geometry_by_pair.values():
        if geometry_by_pair_entry.get("status") == "missing" and not any(
            item.get("stage") == "geometry"
            and item.get("run_id") == geometry_by_pair_entry.get("geometry_id")
            for item in inventory
        ):
            inventory.append(
                {
                    "stage": "geometry",
                    "D": int(geometry_by_pair_entry.get("D") or 0),
                    "seed": int(geometry_by_pair_entry.get("seed") or 0),
                    "run_id": str(geometry_by_pair_entry.get("geometry_id") or ""),
                    "path": str(geometry_by_pair_entry.get("geometry_dir") or ""),
                    "status": "missing",
                    "healthy": False,
                    "reason": geometry_by_pair_entry.get("reason") or "",
                    "split": split,
                }
            )
    inventory.extend(flow_inventory)
    inventory.extend(sample_inventory)
    inventory.extend(eval_inventory)
    status_counts = {status: 0 for status in STATUS_VALUES}
    for item in inventory:
        status = str(item.get("status") or "missing")
        if status not in status_counts:
            status_counts["invalid"] += 1
        else:
            status_counts[status] += 1
    status_counts["total"] = len(inventory)
    status_counts["not_evaluable_expected"] = len(not_evaluable)
    status_counts["anomalies"] = 0  # filled after final sorting/writing

    anomalies_sorted = _sort_anomalies(anomalies)
    not_evaluable_sorted = sorted(
        {
            (
                str(entry.get("kind")),
                str(entry.get("stage")),
                int(entry.get("D", -1)),
                int(entry.get("seed", -1)),
                -1.0 if entry.get("variance") is None else float(entry.get("variance")),
                str(entry.get("match_mode") or ""),
                str(entry.get("group") or ""),
                -1.0 if entry.get("alpha") is None else float(entry.get("alpha")),
                str(entry.get("run_id") or ""),
                str(entry.get("path") or entry.get("geometry_dir") or ""),
                str(entry.get("reason") or ""),
            ): entry
            for entry in not_evaluable
        }.items(),
        key=lambda item: item[0],
    )
    not_evaluable_list = [entry for _, entry in not_evaluable_sorted]
    missing_list = [
        item
        for item in anomalies_sorted
        if str(item.get("kind", "")).startswith("missing_")
    ]
    failed_list = [
        item
        for item in anomalies_sorted
        if str(item.get("kind", "")).startswith("failed_")
    ]
    invalid_kinds = {
        "invalid_artifacts",
        "corrupt_manifest",
        "missing_metrics",
        "corrupt_metrics",
        "nonfinite_metrics",
        "evaluation_mismatch",
        "unexpected_not_evaluable",
        "shared_id_violation",
        "corrupt_generated_images",
        "library_verification_failed",
        "missing_library_verification",
        "missing_memory_artifact",
        "missing_memory_check",
    }
    invalid_list = [
        item for item in anomalies_sorted if item.get("kind") in invalid_kinds
    ]
    shared_id_violations = [
        item for item in anomalies_sorted if item.get("kind") == "shared_id_violation"
    ]

    # Resource rows.
    resources: list[dict[str, Any]] = []

    def _resource_from(
        rec: dict[str, Any],
        stage: str,
        *,
        dim: int | None = None,
        seed: int | None = None,
        flow_id: str | None = None,
        group: str | None = None,
        alpha: float | None = None,
    ) -> None:
        manifest = rec.get("manifest") or {}
        timings = rec.get("timings") or {}
        resources.append(
            {
                "stage": stage,
                "D": dim,
                "seed": seed,
                "run_id": str(manifest.get("run_id") or Path(rec["path"]).name),
                "flow_id": flow_id or manifest.get("flow_id"),
                "group": group if group is not None else manifest.get("group"),
                "alpha": (alpha if alpha is not None else manifest.get("alpha")),
                "status": rec.get("status"),
                "wall_seconds": _finite_or_none(manifest.get("wall_seconds")),
                **{
                    key: _finite_or_none(timings.get(key))
                    for key in (
                        "train_s",
                        "sampling_pipeline_s",
                        "e2e_s",
                        "inverse_s",
                        "score_s",
                        "update_s",
                        "decode_s",
                        "retrieval_s",
                        "local_pca_s",
                        "gradient_s",
                        "feature_extraction_s",
                        "metrics_s",
                        "memory_s",
                        "geometry_total_s",
                        "twonn_s",
                        "encode_s",
                        "normalize_s",
                    )
                },
                "host": manifest.get("host"),
                "n_bank": manifest.get("n_bank"),
                "bank_bytes": manifest.get("bank_bytes"),
                "bank_file_bytes": manifest.get("bank_file_bytes"),
                "index_bytes": manifest.get("index_bytes"),
                "index_file_bytes": manifest.get("index_file_bytes"),
                "latent_bank_path": manifest.get("latent_bank_path"),
                "latent_index_path": manifest.get("latent_index_path"),
                "gpu": manifest.get("gpu"),
                "worker": manifest.get("worker"),
                "job_tag": manifest.get("job_tag"),
                "run_dir": rec.get("path"),
            }
        )

    # Extractor/codec/geometry/flow/sample/evaluate resources from inventory
    # records already inspected.
    _resource_from(extractor_rec, "extractor")
    for dim, seed in pairs:
        codec_bundle = codec_records.get((dim, seed), {})
        _resource_from(
            codec_bundle.get("record", {}),
            "codec",
            dim=int(dim),
            seed=int(seed),
        )
    for geometry_record in geometry_records:
        geometry_rec = inspector.inspect(
            Path(str(geometry_record.get("geometry_dir") or ""))
        )
        _resource_from(
            geometry_rec,
            "geometry",
            dim=geometry_record.get("D"),
            seed=geometry_record.get("seed"),
        )
    for (dim, seed, flow_id), flow_doc in flow_records.items():
        _resource_from(
            flow_doc["record"],
            "flow",
            dim=dim,
            seed=seed,
            flow_id=flow_id,
        )
    for sample_dir_str, bundle in sample_records_by_dir.items():
        entry = bundle["entry"]
        _resource_from(
            bundle["record"],
            "sample",
            dim=int(entry["D"]),
            seed=int(entry["seed"]),
            flow_id=entry.get("flow_id"),
            group=entry.get("group"),
            alpha=entry.get("alpha"),
        )
    for sample_dir_str, eval_bundle in eval_by_sample_dir.items():
        entry = unique_sample_entries[sample_dir_str]
        _resource_from(
            eval_bundle["record"],
            "evaluate",
            dim=int(entry["D"]),
            seed=int(entry["seed"]),
            flow_id=entry.get("flow_id"),
            group=entry.get("group"),
            alpha=entry.get("alpha"),
        )
    resources.sort(
        key=lambda row: (
            -1 if row["D"] is None else int(row["D"]),
            -1 if row["seed"] is None else int(row["seed"]),
            str(row["stage"]),
            str(row["run_id"]),
            str(row["run_dir"]),
        )
    )
    resource_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in resources:
        resource_groups[(row["D"], row["seed"], row["stage"])].append(row)
    resource_summary: list[dict[str, Any]] = []
    for key in sorted(
        resource_groups,
        key=lambda item: (
            -1 if item[0] is None else int(item[0]),
            -1 if item[1] is None else int(item[1]),
            str(item[2]),
        ),
    ):
        items = resource_groups[key]
        walls = [
            float(item["wall_seconds"])
            for item in items
            if item.get("wall_seconds") is not None
        ]
        resource_summary.append(
            {
                "D": key[0],
                "seed": key[1],
                "stage": key[2],
                "runs": len(items),
                "total_wall_seconds": float(sum(walls)) if walls else None,
                "mean_wall_seconds": float(np.mean(walls)) if walls else None,
                "max_wall_seconds": float(max(walls)) if walls else None,
            }
        )

    memory_rows: list[dict[str, Any]] = []
    memorization_cases: list[dict[str, Any]] = []
    library_rows: list[dict[str, Any]] = []
    for row in rows:
        if row.get("memory_check"):
            memory_rows.append(
                {
                    "D": row["D"],
                    "seed": row["seed"],
                    "split": row["split"],
                    "variance": row["variance"],
                    "match_mode": row["match_mode"],
                    "group": row["group"],
                    "alpha": row["alpha"],
                    "flow_id": row["flow_id"],
                    "memory_group": row.get("memory_group"),
                    "n_train_library": row.get("memory_n_train_library"),
                    "n_heldout": row.get("memory_n_heldout"),
                    "quantile": row.get("memory_quantile"),
                    "threshold_distance": row.get("memory_threshold_distance"),
                    "extreme_threshold_distance": row.get(
                        "memory_extreme_threshold_distance"
                    ),
                    "flagged_count": row.get("memory_flagged_count"),
                    "flagged_fraction": row.get("memory_flagged_fraction"),
                    "generated_median_distance": row.get(
                        "memory_generated_median_distance"
                    ),
                    "heldout_median_distance": row.get(
                        "memory_heldout_median_distance"
                    ),
                    "ks_statistic": row.get("memory_ks_statistic"),
                    "median_ratio": row.get("memory_median_ratio"),
                    "case_ids": list(row.get("memory_case_ids") or []),
                    "cases": list(row.get("memory_cases") or []),
                    "memory_files": dict(row.get("memory_files") or {}),
                    "sample_run_id": row.get("sample_run_id"),
                    "evaluation_run_id": row.get("evaluation_run_id"),
                    "run_dir": row.get("evaluation_run_dir"),
                }
            )
            for case in row.get("memory_cases") or []:
                memorization_cases.append(
                    {
                        "D": row["D"],
                        "seed": row["seed"],
                        "split": row["split"],
                        "variance": row["variance"],
                        "match_mode": row["match_mode"],
                        "group": row["group"],
                        "alpha": row["alpha"],
                        "flow_id": row["flow_id"],
                        "memory_group": row.get("memory_group"),
                        "sample_id": case.get("sample_id"),
                        "nearest_train_id": case.get("nearest_train_id"),
                        "distance": case.get("distance"),
                        "severity": case.get("severity"),
                        "threshold": case.get("threshold"),
                        "extreme_threshold": case.get("extreme_threshold"),
                        "sample_run_id": row.get("sample_run_id"),
                        "evaluation_run_id": row.get("evaluation_run_id"),
                        "run_dir": row.get("evaluation_run_dir"),
                    }
                )
        library_doc = row.get("library_verification")
        if isinstance(library_doc, dict):
            feature_lib = library_doc.get("feature_library")
            feature_lib = feature_lib if isinstance(feature_lib, dict) else {}
            geometry_lib = library_doc.get("geometry_library")
            geometry_lib = geometry_lib if isinstance(geometry_lib, dict) else {}
            library_rows.append(
                {
                    "D": row["D"],
                    "seed": row["seed"],
                    "geometry_id": row.get("geometry_id"),
                    "sample_run_id": row.get("sample_run_id"),
                    "evaluation_run_id": row.get("evaluation_run_id"),
                    "run_dir": row.get("evaluation_run_dir"),
                    "ok": bool(library_doc.get("ok")),
                    "feature_library_ok": bool(feature_lib.get("ok")),
                    "feature_subset_of_train": bool(feature_lib.get("subset_of_train")),
                    "feature_val_overlap": feature_lib.get("val_overlap"),
                    "feature_test_overlap": feature_lib.get("test_overlap"),
                    "feature_n_ids": feature_lib.get("n_ids"),
                    "feature_ids_sha256": feature_lib.get("ids_sha256"),
                    "geometry_library_ok": bool(geometry_lib.get("ok")),
                    "geometry_applicable": geometry_lib.get("applicable"),
                    "geometry_subset_of_train": geometry_lib.get("subset_of_train"),
                    "geometry_val_overlap": geometry_lib.get("val_overlap"),
                    "geometry_test_overlap": geometry_lib.get("test_overlap"),
                    "geometry_n_ids": geometry_lib.get("n_ids"),
                    "geometry_ids_sha256": geometry_lib.get("ids_sha256"),
                    "report": dict(library_doc),
                }
            )
    memorization_cases.sort(
        key=lambda item: (
            int(item["D"]),
            int(item["seed"]),
            float(item["variance"]),
            str(item.get("match_mode") or ""),
            str(item["group"]),
            -1.0 if item.get("alpha") is None else float(item["alpha"]),
            float("inf")
            if _finite_or_none(item.get("distance")) is None
            else float(item["distance"]),
            int(item.get("sample_id") or 0),
        )
    )
    memory_required = bool(
        resolved_protocol.get("evaluation", {}).get("memory_check", False)
    )
    library_verification_ok = (
        all(item.get("ok") for item in library_rows) if library_rows else None
    )
    memory_block = {
        "enabled": memory_required,
        "rows": memory_rows,
        "cases": memorization_cases,
        "flagged_total": int(
            sum(
                int(item.get("flagged_count") or 0)
                for item in memory_rows
                if item.get("flagged_count") is not None
            )
        ),
        "library_verification": library_rows,
        "library_verification_ok": library_verification_ok,
        "distance_metric": "euclidean",
        "neighbor_k": 1,
        "feature_space": "frozen_extractor_penultimate_features",
        "threshold_definition": (
            "generated sample flagged when 1-NN distance to train library <= "
            "held-out real-to-train quantile threshold; extreme when <= minimum "
            "held-out distance"
        ),
    }

    return {
        "schema_version": 1,
        "preset": str(
            resolved_protocol.get("preset")
            or (
                PRESET_CIFAR10_FULL
                if protocol_dataset == "cifar10"
                else PRESET_MNIST_FULL
            )
        ),
        "dataset": protocol_dataset,
        "split": split,
        "protocol": resolved_protocol,
        "protocol_source": protocol_source,
        "protocol_present": bool(protocol_present),
        "nll_policy": dict(NLL_POLICY),
        "metric_fields": list(METRIC_FIELDS),
        "metric_aliases": dict(METRIC_ALIASES),
        "rows": rows,
        "aggregate_statistics": aggregate_statistics,
        "aggregate_method": {
            "sd": "sample standard deviation (ddof=1); 0.0 when n=1",
            "fields": list(AGGREGATE_FIELDS),
        },
        "paired_differences": paired_all,
        "paired_primary_differences": paired_primary,
        "paired_aggregates": paired_aggregates,
        "paired_primary_aggregates": paired_primary_aggregates,
        "paired_difference_convention": (
            "diff_<metric> = left metric - right metric for pairs "
            "B-A, C-B, C-A, D-B, E-F, E-D, F-C, F-B; lower FID is better so "
            "negative diff_<frechet_distance> favors the left group. "
            "Primary contrast table uses alpha=1 for E/F/F-C/F-B and all "
            "baseline pairs B-A, C-B, C-A, D-B. D-B, E-F and E-D are expanded "
            "per match_mode; F-C and F-B are IID-only comparisons (independent "
            "of NID match_mode) evaluated once per alpha."
        ),
        "paired_expansion": {
            "sign": "left - right",
            "B-A": {"alpha": None, "match_mode": "not_applicable"},
            "C-B": {"alpha": None, "match_mode": "not_applicable"},
            "C-A": {"alpha": None, "match_mode": "not_applicable"},
            "D-B": {"alpha": None, "match_mode": "expanded"},
            "E-F": {"alpha": "all_alphas", "match_mode": "expanded"},
            "E-D": {"alpha": "all_alphas", "match_mode": "expanded"},
            "F-C": {
                "alpha": "all_alphas",
                "match_mode": "not_applicable_iid_only",
            },
            "F-B": {
                "alpha": "all_alphas",
                "match_mode": "not_applicable_iid_only",
            },
            "primary": (
                "alpha=1.0 for E-F, E-D, F-C, F-B; alpha=None for B-A, C-B, C-A, D-B"
            ),
        },
        "fallback_summary": fallback_summary,
        "codec_reconstruction": codec_reconstruction,
        "shared_id_checks": sorted(
            shared_checks,
            key=lambda item: (
                str(item.get("scope")),
                int(item.get("D") or 0),
                int(item.get("seed") or 0),
                str(item.get("flow_id") or ""),
                bool(item.get("ok")),
            ),
        ),
        "shared_id_violations": shared_id_violations,
        "run_inventory": inventory,
        "status_summary": status_counts,
        "missing": missing_list,
        "failed": failed_list,
        "invalid": invalid_list,
        "not_evaluable": not_evaluable_list,
        "anomalies": anomalies_sorted,
        "geometry": geometry_records,
        "geometry_selection": [
            {
                "D": int(dim),
                "seed": int(seed),
                "geometry_id": entry.get("geometry_id"),
                "geometry_dir": entry.get("geometry_dir"),
                "status": entry.get("status"),
                "reason": entry.get("reason", ""),
                "selection_reason": entry.get("selection_reason"),
                "referenced_run_count": entry.get("referenced_run_count", 0),
                "referenced_geometry_ids": entry.get("referenced_geometry_ids", {}),
                "codec_id": entry.get("codec_id"),
                "normalization_id": entry.get("normalization_id"),
                "split_id": entry.get("split_id"),
            }
            for (dim, seed), entry in sorted(geometry_by_pair.items())
        ],
        "codecs": [
            {
                "D": dim,
                "seed": seed,
                "path": str(bundle.get("dir")),
                "status": bundle.get("record", {}).get("status"),
                "healthy": bundle.get("record", {}).get("healthy"),
                "codec_id": bundle.get("codec_id"),
                "weights_hash": bundle.get("weights_hash"),
                "normalization_id": bundle.get("normalization_id"),
                "split_id": bundle.get("split_id"),
            }
            for (dim, seed), bundle in sorted(codec_records.items())
        ],
        "extractor": {
            "stage": "extractor",
            "path": str(extractor_record["dir"]),
            "status": extractor_rec.get("status"),
            "healthy": extractor_rec.get("healthy"),
            "extractor_id": extractor_record["extractor_id"],
            "protocol_extractor_id": extractor_record["protocol_extractor_id"],
            "extractor_type": extractor_record.get("extractor_type"),
            "weights_path": extractor_record.get("weights_path"),
            "weights_sha256": extractor_record.get("weights_sha256"),
            "feature_dim": extractor_record.get("feature_dim"),
            "library": extractor_record.get("library"),
            "preprocessing": extractor_record.get("preprocessing"),
            "external_override": extractor_record.get("external_override", False),
            "protocol_extractor": resolved_protocol.get("extractor"),
        },
        "memory": memory_block,
        "memory_summary": memory_rows,
        "memorization_cases": memorization_cases,
        "library_verification": library_rows,
        "memory_check_enabled": memory_required,
        "invalid_kinds": sorted(invalid_kinds),
        "resources": resources,
        "resource_summary": resource_summary,
        "plan": {
            "pairs": plan["pairs"],
            "flow_runs": [
                {
                    key: value
                    for key, value in entry.items()
                    if key
                    in (
                        "flow_id",
                        "D",
                        "seed",
                        "group",
                        "inflation",
                        "match_mode",
                        "sig2_ref",
                        "sig2_actual",
                        "geometry_id",
                        "geometry_dir",
                        "configurations",
                        "canonical_config",
                        "status",
                    )
                }
                for entry in plan["flow_runs"]
            ],
        },
    }


# ---------------------------------------------------------------------------
# Figures and writing
# ---------------------------------------------------------------------------


def _row_lookup_for_figures(
    rows: list[dict[str, Any]],
) -> dict[tuple[Any, ...], dict[str, Any]]:
    table: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = (
            int(row["D"]),
            int(row["seed"]),
            round(float(row["variance"]), 12),
            str(row.get("match_mode") or ""),
            str(row["group"]),
            _alpha_key(str(row["group"]), row.get("alpha")),
        )
        table.setdefault(key, row)
    return table


def _load_images_for_figure(
    row: dict[str, Any],
    anomalies: list[dict[str, Any]],
    cache: dict[str, np.ndarray | None],
) -> np.ndarray | None:
    sample_dir = Path(str(row.get("sample_run_dir") or ""))
    path = sample_dir / "generated_images.npy"
    key = str(path)
    if key in cache:
        return cache[key]
    if not row.get("finite") and not row.get("sample_healthy"):
        cache[key] = None
        return None
    try:
        array = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        _add_anomaly(
            anomalies,
            "corrupt_generated_images",
            stage="summary",
            run_id=str(row.get("sample_run_id") or sample_dir.name),
            run_dir=sample_dir,
            reason=f"failed to load {path}: {exc}",
            problems=[{"path": str(path), "reason": str(exc)}],
        )
        cache[key] = None
        return None
    cache[key] = array
    return array


def _generate_full_paired_grids(
    *,
    summary: dict[str, Any],
    analysis_dir: Path,
    protocol: dict[str, Any],
    split: str,
    max_images: int,
    anomalies: list[dict[str, Any]],
) -> list[str]:
    rows = summary["rows"]
    table = _row_lookup_for_figures(rows)
    cache: dict[str, np.ndarray | None] = {}
    relative_paths: list[str] = []
    alphas = [float(value) for value in protocol["alphas"]]

    def _images_for(
        dim: int,
        seed: int,
        variance: float,
        match_mode: str | None,
        group: str,
        alpha: float | None,
    ) -> np.ndarray | None:
        lookup_variance = 0.0 if group == "A" else variance
        key = (
            int(dim),
            int(seed),
            round(float(lookup_variance), 12),
            str(match_mode or ""),
            group,
            _alpha_key(group, alpha),
        )
        row = table.get(key)
        if row is None:
            return None
        return _load_images_for_figure(row, anomalies, cache)

    primary_alpha = 1.0 if 1.0 in alphas else (max(alphas) if alphas else None)
    alpha_values: list[float | None] = []
    if primary_alpha is not None:
        alpha_values.append(primary_alpha)
    for value in alphas:
        if primary_alpha is None or not math.isclose(
            float(value), float(primary_alpha), rel_tol=0.0, abs_tol=1e-12
        ):
            alpha_values.append(float(value))
    if not alpha_values:
        alpha_values = [None]
    for dim in [int(value) for value in protocol["dims"]]:
        for seed in [int(value) for value in protocol["seeds"]]:
            for variance in [
                float(value) for value in protocol["variances"] if float(value) > 0.0
            ]:
                for alpha_value in alpha_values:
                    suffix = (
                        ""
                        if alpha_value is None
                        or (
                            primary_alpha is not None
                            and math.isclose(
                                float(alpha_value),
                                float(primary_alpha),
                                rel_tol=0.0,
                                abs_tol=1e-12,
                            )
                        )
                        else f"_alpha_{format_float(float(alpha_value))}"
                    )
                    iid_arrays: dict[str, np.ndarray] = {}
                    alpha_label_iid = (
                        "none"
                        if alpha_value is None
                        else format_float(float(alpha_value))
                    )
                    for label, group, alpha in (
                        ("A", "A", None),
                        ("B", "B", None),
                        ("C", "C", None),
                        (
                            f"F_alpha_{alpha_label_iid}",
                            "F",
                            alpha_value,
                        ),
                        ("pca_B", "pca_B", 1.0),
                    ):
                        if label.startswith("F_alpha_") and alpha_value is None:
                            continue
                        images = _images_for(dim, seed, variance, None, group, alpha)
                        if images is not None:
                            iid_arrays[label] = images
                    if len(iid_arrays) >= 2:
                        relative = str(
                            Path("paired")
                            / (
                                f"paired_D{dim}_seed{seed}_sig2_"
                                f"{format_float(variance)}_{split}_iid{suffix}.png"
                            )
                        )
                        save_paired_image_grid(
                            iid_arrays,
                            analysis_dir / relative,
                            max_images=max_images,
                            context=(
                                f"full summary paired IID grid D={dim} seed={seed} "
                                f"sig2={format_float(variance)} "
                                f"alpha={alpha_value} split={split}"
                            ),
                        )
                        relative_paths.append(relative)
                    for match_mode in protocol["match_modes"]:
                        nid_arrays: dict[str, np.ndarray] = {}
                        alpha_label = (
                            "none"
                            if alpha_value is None
                            else format_float(float(alpha_value))
                        )
                        label_specs: list[tuple[str, str, str | None, float | None]] = [
                            ("B", "B", None, None),
                            ("C", "C", None, None),
                            ("D", "D", str(match_mode), None),
                            (
                                f"E_alpha_{alpha_label}",
                                "E",
                                str(match_mode),
                                alpha_value,
                            ),
                            (
                                f"F_alpha_{alpha_label}",
                                "F",
                                None,
                                alpha_value,
                            ),
                            ("pca_B", "pca_B", None, 1.0),
                            ("pca_D", "pca_D", str(match_mode), 1.0),
                        ]
                        for label, group, mode, alpha in label_specs:
                            if group in ("E", "F") and alpha is None:
                                continue
                            images = _images_for(
                                dim, seed, variance, mode, group, alpha
                            )
                            if images is not None:
                                nid_arrays[label] = images
                        if len(nid_arrays) >= 2:
                            relative = str(
                                Path("paired")
                                / (
                                    f"paired_D{dim}_seed{seed}_sig2_"
                                    f"{format_float(variance)}_{match_mode}_"
                                    f"{split}_nid{suffix}.png"
                                )
                            )
                            save_paired_image_grid(
                                nid_arrays,
                                analysis_dir / relative,
                                max_images=max_images,
                                context=(
                                    f"full summary paired NID grid D={dim} "
                                    f"seed={seed} sig2={format_float(variance)} "
                                    f"match_mode={match_mode} alpha={alpha_value} "
                                    f"split={split}"
                                ),
                            )
                            relative_paths.append(relative)
    return sorted(relative_paths)


def _render_paired_fid_plot(
    aggregates: list[dict[str, Any]],
    path: Path,
    *,
    protocol: dict[str, Any],
) -> Path | None:
    if not aggregates:
        return None
    import os
    import tempfile

    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "image_generation_mplconfig"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dims = [int(value) for value in protocol["dims"]]
    positives = sorted(
        float(value) for value in protocol["variances"] if float(value) > 0.0
    )
    alphas = [float(value) for value in protocol["alphas"]]
    primary_alpha = 1.0 if 1.0 in alphas else (max(alphas) if alphas else None)
    match_modes = [str(value) for value in protocol["match_modes"]]
    preferred_mode = (
        "matched_energy"
        if "matched_energy" in match_modes
        else (match_modes[0] if match_modes else None)
    )
    plot_pairs = (
        ("B-A", ""),
        ("C-B", ""),
        ("C-A", ""),
        ("D-B", preferred_mode or ""),
        ("E-F", preferred_mode or ""),
        ("E-D", preferred_mode or ""),
        ("F-C", ""),
        ("F-B", ""),
    )
    fig, axes = plt.subplots(
        1, len(dims), figsize=(4.2 * max(len(dims), 1), 3.6), squeeze=False
    )
    x_positions = np.arange(len(positives), dtype=np.float64)
    xtick_labels = [format_float(value) for value in positives]
    any_data = False
    for axis_index, dim in enumerate(dims):
        axis = axes[0, axis_index]
        for pair, mode in plot_pairs:
            values: list[float] = []
            for variance in positives:
                target_alpha = None
                if pair in ("E-F", "E-D", "F-C", "F-B"):
                    target_alpha = primary_alpha
                candidates = [
                    entry
                    for entry in aggregates
                    if int(entry["D"]) == dim
                    and float(entry["variance"]) == float(variance)
                    and str(entry["pair"]) == pair
                    and str(entry.get("match_mode") or "") == str(mode)
                    and (
                        (target_alpha is None and entry.get("alpha") is None)
                        or (
                            target_alpha is not None
                            and entry.get("alpha") is not None
                            and float(entry["alpha"]) == float(target_alpha)
                        )
                    )
                ]
                value = None
                if candidates:
                    value = _finite_or_none(
                        candidates[0]["metrics"]["frechet_distance"]["mean"]
                    )
                values.append(float("nan") if value is None else float(value))
            if any(math.isfinite(value) for value in values):
                any_data = True
                axis.plot(
                    x_positions,
                    np.asarray(values, dtype=np.float64),
                    marker="o",
                    linewidth=1.2,
                    markersize=3.5,
                    label=pair,
                )
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        axis.set_title(f"D={dim}")
        axis.set_xticks(x_positions)
        axis.set_xticklabels(xtick_labels if xtick_labels else [""])
        axis.set_xlabel("variance")
        if axis_index == 0:
            axis.set_ylabel("mean paired delta FID (left - right)")
        if xtick_labels:
            axis.legend(fontsize=6, ncol=2, loc="best")
    fig.suptitle(f"Paired FID differences (alpha={primary_alpha})")
    fig.tight_layout()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not any_data:
        plt.close(fig)
        return None
    fig.savefig(target, dpi=100, metadata={"Software": None})
    plt.close(fig)
    return target


def _write_csv_pair_files(
    report_dir: Path,
    summary: dict[str, Any],
    paired_all: list[dict[str, Any]],
    paired_primary: list[dict[str, Any]],
    paired_aggregates: list[dict[str, Any]],
    paired_primary_aggregates: list[dict[str, Any]],
) -> list[str]:
    written: list[str] = []

    def _write(rel: str, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
        rows_to_csv(report_dir / rel, rows, columns=list(columns))
        written.append(rel)

    row_csv = []
    for row in summary["rows"]:
        row_csv.append(
            {
                **{
                    column: row.get(column)
                    for column in ROW_CSV_COLUMNS
                    if column not in ("fallback_counts", "fallback_fractions")
                },
                "fallback_counts": json.dumps(
                    row.get("fallback_counts") or {}, sort_keys=True
                ),
                "fallback_fractions": json.dumps(
                    row.get("fallback_fractions") or {}, sort_keys=True
                ),
            }
        )
    _write("metrics_table.csv", row_csv, ROW_CSV_COLUMNS)

    def _paired_rows(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for entry in entries:
            left = entry.get("left") or {}
            right = entry.get("right") or {}
            row = {
                "D": entry["D"],
                "seed": entry["seed"],
                "split": entry["split"],
                "variance": entry["variance"],
                "match_mode": entry.get("match_mode"),
                "pair": entry["pair"],
                "group_left": entry["group_left"],
                "group_right": entry["group_right"],
                "alpha": entry.get("alpha"),
                "left_sample_run_id": left.get("sample_run_id"),
                "left_sample_status": left.get("sample_status"),
                "left_evaluation_run_id": left.get("evaluation_run_id"),
                "left_evaluation_status": left.get("evaluation_status"),
                "right_sample_run_id": right.get("sample_run_id"),
                "right_sample_status": right.get("sample_status"),
                "right_evaluation_run_id": right.get("evaluation_run_id"),
                "right_evaluation_status": right.get("evaluation_status"),
                "status": entry.get("status"),
                "reason": entry.get("reason"),
            }
            for metric in _PAIRED_METRIC_FIELDS:
                row[f"diff_{metric}"] = entry.get(f"diff_{metric}")
            rows.append(row)
        return rows

    _write(
        "paired_differences.csv",
        _paired_rows(paired_all),
        PAIRED_CSV_COLUMNS,
    )
    _write(
        "paired_differences_alpha1.csv",
        _paired_rows(paired_primary),
        PAIRED_CSV_COLUMNS,
    )

    def _paired_agg_rows(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for entry in entries:
            row = {
                "D": entry["D"],
                "split": entry["split"],
                "variance": entry["variance"],
                "match_mode": entry.get("match_mode"),
                "pair": entry["pair"],
                "alpha": entry.get("alpha"),
                "n_seeds": entry.get("n_seeds"),
                "seeds": ",".join(str(seed) for seed in entry.get("seeds", [])),
            }
            for metric in _PAIRED_METRIC_FIELDS:
                metric_doc = entry["metrics"].get(metric, {})
                row[f"mean_diff_{metric}"] = metric_doc.get("mean")
                row[f"sd_diff_{metric}"] = metric_doc.get("sd")
            rows.append(row)
        return rows

    _write(
        "paired_aggregates.csv",
        _paired_agg_rows(paired_aggregates),
        PAIRED_AGG_CSV_COLUMNS,
    )
    _write(
        "paired_primary_aggregates.csv",
        _paired_agg_rows(paired_primary_aggregates),
        PAIRED_AGG_CSV_COLUMNS,
    )

    fallback_rows = []
    for entry in summary["fallback_summary"]:
        fallback_rows.append(
            {
                "D": entry["D"],
                "split": summary["split"],
                "variance": entry["variance"],
                "match_mode": entry.get("match_mode"),
                "group": entry["group"],
                "alpha": entry.get("alpha"),
                "n_seeds": entry.get("n_seeds"),
                "seeds": ",".join(str(seed) for seed in entry.get("seeds", [])),
                "total_samples": entry.get("total_samples"),
                "fallback_count": entry.get("fallback_count"),
                "fallback_fraction_mean": entry.get("fallback_fraction_mean"),
                "fallback_fraction_sd": entry.get("fallback_fraction_sd"),
                "too_far_count": entry.get("too_far_count"),
                "rank_deficient_count": entry.get("rank_deficient_count"),
                "unstable_count": entry.get("unstable_count"),
                "no_normal_space_count": entry.get("no_normal_space_count"),
                "too_far_fraction": entry.get("too_far_fraction"),
                "rank_deficient_fraction": entry.get("rank_deficient_fraction"),
                "unstable_fraction": entry.get("unstable_fraction"),
                "no_normal_space_fraction": entry.get("no_normal_space_fraction"),
            }
        )
    _write("fallback_summary.csv", fallback_rows, FALLBACK_CSV_COLUMNS)
    _write(
        "codec_reconstruction.csv",
        summary.get("codec_reconstruction", []),
        CODEC_RECONSTRUCTION_COLUMNS,
    )
    _write("resources.csv", summary.get("resources", []), RESOURCE_CSV_COLUMNS)
    shared_rows = []
    for check in summary.get("shared_id_checks", []):
        shared_rows.append(
            {
                "scope": check.get("scope"),
                "D": check.get("D"),
                "seed": check.get("seed"),
                "flow_id": check.get("flow_id"),
                "ok": check.get("ok"),
                "problem": check.get("problem"),
                "base_batch_id": check.get("base_batch_id"),
                "y_batch_id": check.get("y_batch_id"),
                "n_groups": check.get("n_groups"),
            }
        )
    _write(
        "shared_id_checks.csv",
        shared_rows,
        (
            "scope",
            "D",
            "seed",
            "flow_id",
            "ok",
            "problem",
            "base_batch_id",
            "y_batch_id",
            "n_groups",
        ),
    )
    memory_csv_rows = []
    for entry in summary.get("memory_summary", []):
        memory_csv_rows.append(
            {
                **{
                    column: entry.get(column)
                    for column in MEMORY_CSV_COLUMNS
                    if column
                    not in (
                        "case_ids",
                        "cases_json",
                        "memory_files_json",
                    )
                },
                "case_ids": json.dumps(entry.get("case_ids") or []),
                "cases_json": json.dumps(entry.get("cases") or [], sort_keys=True),
                "memory_files_json": json.dumps(
                    entry.get("memory_files") or {}, sort_keys=True
                ),
            }
        )
    _write("memory_summary.csv", memory_csv_rows, MEMORY_CSV_COLUMNS)
    _write(
        "library_verification.csv",
        summary.get("library_verification", []),
        LIBRARY_CSV_COLUMNS,
    )
    return written


def _copy_memory_figures(
    summary: dict[str, Any], report_dir: Path
) -> tuple[list[str], list[dict[str, Any]]]:
    """Copy per-evaluation memory plots read-only into the analysis report."""
    figures: list[str] = []
    problems: list[dict[str, Any]] = []
    memory_block = summary.get("memory")
    if not isinstance(memory_block, dict):
        return figures, problems
    for entry in memory_block.get("rows", []) or []:
        files = entry.get("memory_files")
        files = files if isinstance(files, dict) else {}
        sample_run_id = str(entry.get("sample_run_id") or "unknown")
        for role, filename in (
            ("distance_plot", "memory_distances.png"),
            ("examples_plot", "memory_examples.png"),
        ):
            recorded = files.get(role)
            if not recorded:
                continue
            source = Path(str(recorded))
            if not source.is_file():
                continue
            relative = Path("memory") / f"{sample_run_id}_{filename}"
            target = report_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            data = source.read_bytes()
            if not target.is_file() or target.read_bytes() != data:
                target.write_bytes(data)
            figures.append(str(relative))
    return sorted(set(figures)), problems


def summarize_full(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    analysis_root: Path | str = DEFAULT_ANALYSIS_ROOT,
    *,
    protocol: dict[str, Any] | None = None,
    protocol_path: Path | str | None = None,
    dataset: str | None = None,
    split: str = "val",
    report_tag: str | None = None,
    png_max_images: int = 16,
) -> dict[str, Any]:
    """Read-only summary: build tables/figures under analysis_root only."""
    output_path = Path(output_root)
    analysis_path = Path(analysis_root)
    summary = collect_full_summary(
        output_path,
        protocol=protocol,
        protocol_path=protocol_path,
        dataset=dataset,
        split=split,
    )
    dataset_name = str(summary["dataset"])
    tag = report_tag or default_full_report_tag(dataset_name, split)
    report_dir = analysis_path / tag
    summary["output_root"] = str(output_path)
    summary["analysis_root"] = str(analysis_path)
    summary["report_tag"] = tag
    protocol_doc = summary["protocol"]
    anomalies = list(summary.get("anomalies", []))
    report_dir.mkdir(parents=True, exist_ok=True)
    paired_grids = _generate_full_paired_grids(
        summary=summary,
        analysis_dir=report_dir,
        protocol=protocol_doc,
        split=split,
        max_images=int(png_max_images),
        anomalies=anomalies,
    )
    summary["paired_grids"] = paired_grids
    plot_path = _render_paired_fid_plot(
        summary.get("paired_primary_aggregates", []),
        report_dir / "paired_fid_differences.png",
        protocol=protocol_doc,
    )
    summary["paired_fid_plot"] = (
        None if plot_path is None else str(plot_path.relative_to(report_dir))
    )
    memory_figures, _ = _copy_memory_figures(summary, report_dir)
    if isinstance(summary.get("memory"), dict):
        summary["memory"]["figures"] = memory_figures
    anomalies_sorted = _sort_anomalies(anomalies)
    summary["anomalies"] = anomalies_sorted
    summary["missing"] = [
        item
        for item in anomalies_sorted
        if str(item.get("kind", "")).startswith("missing_")
    ]
    summary["failed"] = [
        item
        for item in anomalies_sorted
        if str(item.get("kind", "")).startswith("failed_")
    ]
    invalid_kinds = {
        "invalid_artifacts",
        "corrupt_manifest",
        "missing_metrics",
        "corrupt_metrics",
        "nonfinite_metrics",
        "evaluation_mismatch",
        "unexpected_not_evaluable",
        "shared_id_violation",
        "corrupt_generated_images",
        "library_verification_failed",
        "missing_library_verification",
        "missing_memory_artifact",
        "missing_memory_check",
    }
    summary["invalid"] = [
        item for item in anomalies_sorted if item.get("kind") in invalid_kinds
    ]
    summary["shared_id_violations"] = [
        item for item in anomalies_sorted if item.get("kind") == "shared_id_violation"
    ]
    summary["status_summary"] = dict(summary.get("status_summary", {}))
    summary["status_summary"]["anomalies"] = len(anomalies_sorted)
    written_files = _write_csv_pair_files(
        report_dir,
        summary,
        summary["paired_differences"],
        summary["paired_primary_differences"],
        summary["paired_aggregates"],
        summary["paired_primary_aggregates"],
    )
    for grid in paired_grids:
        written_files.append(grid)
    if summary["paired_fid_plot"]:
        written_files.append(summary["paired_fid_plot"])
    written_files.extend(memory_figures)
    summary["files"] = sorted(written_files)
    atomic_write_json(report_dir / "summary.json", summary)
    return summary


def collect_mnist_full_summary(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    *,
    protocol: dict[str, Any] | None = None,
    protocol_path: Path | str | None = None,
    split: str = "val",
) -> dict[str, Any]:
    return collect_full_summary(
        output_root,
        protocol=protocol,
        protocol_path=protocol_path,
        split=split,
        dataset="mnist",
    )


def collect_cifar10_full_summary(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    *,
    protocol: dict[str, Any] | None = None,
    protocol_path: Path | str | None = None,
    split: str = "val",
) -> dict[str, Any]:
    return collect_full_summary(
        output_root,
        protocol=protocol,
        protocol_path=protocol_path,
        split=split,
        dataset="cifar10",
    )


def summarize_mnist_full(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    analysis_root: Path | str = DEFAULT_ANALYSIS_ROOT,
    *,
    protocol: dict[str, Any] | None = None,
    protocol_path: Path | str | None = None,
    split: str = "val",
    report_tag: str | None = None,
    png_max_images: int = 16,
) -> dict[str, Any]:
    return summarize_full(
        output_root,
        analysis_root,
        protocol=protocol,
        protocol_path=protocol_path,
        dataset="mnist",
        split=split,
        report_tag=report_tag,
        png_max_images=png_max_images,
    )


def summarize_cifar10_full(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    analysis_root: Path | str = DEFAULT_ANALYSIS_ROOT,
    *,
    protocol: dict[str, Any] | None = None,
    protocol_path: Path | str | None = None,
    split: str = "val",
    report_tag: str | None = None,
    png_max_images: int = 16,
) -> dict[str, Any]:
    return summarize_full(
        output_root,
        analysis_root,
        protocol=protocol,
        protocol_path=protocol_path,
        dataset="cifar10",
        split=split,
        report_tag=report_tag,
        png_max_images=png_max_images,
    )


__all__ = [
    "AGGREGATE_FIELDS",
    "FullSummaryError",
    "aggregate_full_rows",
    "aggregate_paired_differences",
    "build_fallback_summary",
    "collect_cifar10_full_summary",
    "collect_full_summary",
    "collect_mnist_full_summary",
    "compute_paired_differences",
    "default_full_report_tag",
    "summarize_cifar10_full",
    "summarize_full",
    "summarize_mnist_full",
]
