"""Strictly read-only research report for synthetic, MNIST and CIFAR-10 outputs.

The report scans existing run directories under ``output_root`` and writes only
under ``analysis_root/<report_tag>``.  It never trains, samples or modifies the
diagnostics output tree, and it never touches ``outputs/sphere_correlated``.
All numbers are traceable to a ``run_id`` and ``run_dir``, and every table is
written in a deterministic order so repeated read-only runs are identical.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import (
    DEFAULT_ANALYSIS_ROOT,
    DEFAULT_OUTPUT_ROOT,
    Layout,
    rows_to_csv,
    verify_run,
)
from .common import (
    atomic_write_text,
    format_float,
    json_safe,
    sanitize_token,
)
from .full_summary import (
    aggregate_full_rows,
    build_fallback_summary,
    collect_full_summary,
)
from .protocol import (
    CIFAR10_FULL_ALPHAS,
    CIFAR10_FULL_DIMS,
    CIFAR10_FULL_INITIAL_VARIANCES,
    CIFAR10_FULL_MATCH_MODES,
    CIFAR10_FULL_SEEDS,
    MNIST_FULL_ALPHAS,
    MNIST_FULL_DIMS,
    MNIST_FULL_INITIAL_VARIANCES,
    MNIST_FULL_MATCH_MODES,
    MNIST_FULL_SEEDS,
    PROTOCOL_NAME,
    PROTOCOL_NAME_CIFAR10_FULL,
    ProtocolError,
    collect_referenced_geometry_ids,
    load_protocol,
    select_geometry_summary,
)

REPORT_SCHEMA_VERSION = 1
DEFAULT_REPORT_TAG = "research_report"
ALL_DATASETS: tuple[str, ...] = ("mnist", "cifar10", "synthetic")
SYNTHETIC_SUITES: tuple[str, ...] = ("realnvp", "plane", "sphere", "swiss_roll")

PRIMARY_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("B-A", "B", "A"),
    ("C-B", "C", "B"),
    ("C-A", "C", "A"),
    ("D-B", "D", "B"),
    ("E-F", "E", "F"),
    ("F-C", "F", "C"),
    ("E-D", "E", "D"),
    ("F-B", "F", "B"),
)

PCA_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("F-pca_B", "F", "pca_B"),
    ("E-pca_D", "E", "pca_D"),
    ("pca_B-B", "pca_B", "B"),
    ("pca_D-D", "pca_D", "D"),
)

METRIC_FIELDS: tuple[str, ...] = (
    "frechet_distance",
    "precision",
    "recall",
    "coverage",
    "reconstruction_frechet_distance",
)

NLL_POLICY: dict[str, Any] = {
    "comparable_only_within_same_target_distribution": True,
    "cross_configuration_nll_ranking": False,
    "cross_target_ranking": False,
    "note": (
        "NLL is reported only per flow and tagged by target_distribution. "
        "Negative log-likelihoods from different target distributions are never "
        "ranked or compared horizontally."
    ),
}

NEAR_PRECISION_TOLERANCE = 0.02
FID_EPS = 1e-9
RECALL_EPS = 1e-9


class ReportError(RuntimeError):
    """Raised for invalid report arguments or unreadable report configuration."""


# ---------------------------------------------------------------------------
# Small read-only helpers
# ---------------------------------------------------------------------------


def default_report_tag() -> str:
    return DEFAULT_REPORT_TAG


def parse_report_datasets(spec: Any) -> list[str]:
    """Parse a comma-separated dataset selection deterministically."""
    if spec is None:
        return list(ALL_DATASETS)
    if isinstance(spec, str):
        tokens = [part.strip().lower() for part in spec.split(",") if part.strip()]
    else:
        tokens = []
        for item in spec:
            tokens.extend(
                part.strip().lower() for part in str(item).split(",") if part.strip()
            )
    if not tokens:
        raise ReportError("datasets selection must not be empty")
    normalized: list[str] = []
    for token in tokens:
        if token in ("synthetic", "manifolds", "diagnostics", "synthetic_manifolds"):
            name = "synthetic"
        elif token in ("mnist",):
            name = "mnist"
        elif token in ("cifar10", "cifar-10", "cifar"):
            name = "cifar10"
        elif token == "all":
            for value in ALL_DATASETS:
                if value not in normalized:
                    normalized.append(value)
            continue
        else:
            raise ReportError(f"unsupported dataset in report selection: {token!r}")
        if name not in normalized:
            normalized.append(name)
    return normalized


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _float_or_none(value: Any) -> float | None:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.lower() in ("true", "false"):
            return 1.0 if text.lower() == "true" else 0.0
        try:
            value = float(text)
        except ValueError:
            return None
    return _finite(value)


def _bool_or_none(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes"):
            return True
        if text in ("false", "0", "no"):
            return False
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            return None
        return bool(value)
    return None


def _write_json(path: Path, payload: Any, *, pretty: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if pretty:
        text = (
            json.dumps(
                json_safe(payload, non_finite_none=True),
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
    else:
        text = (
            json.dumps(
                json_safe(payload, non_finite_none=True),
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        )
    return atomic_write_text(path, text)


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            json_safe(value, non_finite_none=True), sort_keys=True, ensure_ascii=False
        )
    if isinstance(value, float):
        return "" if not math.isfinite(value) else repr(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_csv(
    path: Path, rows: Iterable[dict[str, Any]], columns: Sequence[str]
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = [
        {column: _csv_value(row.get(column)) for column in columns} for row in rows
    ]
    rows_to_csv(path, normalized, columns=list(columns))
    return path.name


def _fmt(value: Any, digits: int = 6) -> str:
    number = _float_or_none(value)
    if number is None:
        return "NA"
    if number == 0.0:
        return "0"
    return f"{number:.{digits}g}"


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


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except Exception:  # noqa: BLE001
        return []


def _make_issue(
    dataset: str,
    kind: str,
    *,
    stage: str,
    run_id: str,
    run_dir: str | Path | None,
    reason: str,
    path: str | Path | None = None,
    category: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    resolved_path = path if path is not None else run_dir
    entry = {
        "dataset": str(dataset),
        "kind": str(kind),
        "stage": str(stage),
        "run_id": str(run_id),
        "run_dir": None if run_dir is None else str(run_dir),
        "path": None if resolved_path is None else str(resolved_path),
        "reason": str(reason),
    }
    if category is not None:
        entry["category"] = str(category)
    else:
        kind_text = str(kind)
        if kind_text.startswith("missing_") or kind_text == "missing":
            entry["category"] = "missing"
        elif kind_text.startswith("failed_"):
            entry["category"] = "failed"
        elif "not_evaluable" in kind_text:
            entry["category"] = "not_evaluable"
        else:
            entry["category"] = "invalid"
    for key, value in extra.items():
        entry[key] = value
    return entry


def _sort_issues(issues: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[tuple[str, ...], dict[str, Any]] = {}
    for item in issues:
        key = (
            str(item.get("dataset", "")),
            str(item.get("category", "")),
            str(item.get("kind", "")),
            str(item.get("stage", "")),
            str(item.get("run_id", "")),
            str(item.get("run_dir", "")),
            str(item.get("path", "")),
            str(item.get("reason", "")),
        )
        unique.setdefault(key, item)
    return [unique[key] for key in sorted(unique)]


# ---------------------------------------------------------------------------
# Synthetic manifold diagnostics (strictly read-only)
# ---------------------------------------------------------------------------

_SYNTHETIC_RUN_COLUMNS = (
    "dataset",
    "suite",
    "run_id",
    "run_dir",
    "status",
    "ok",
    "reason",
    "seed",
    "analytic_geometry_ok",
    "roundtrip_ok",
    "roundtrip_max_error",
    "finite_difference_ok",
    "finite_difference_max_abs_error",
    "checkpoint_reload_ok",
    "checkpoint_reload_max_abs_diff",
    "noise_energy_ok",
    "noise_energy_empirical_iid",
    "noise_energy_empirical_nid",
    "noise_energy_within_tolerance",
    "analytic_normal_score_ok",
    "alpha_zero_ok",
    "alpha_one_ok",
    "zero_alpha_reproduction_ok",
    "free_generation_enabled",
    "free_generation_all_finite",
    "diagnostics_source",
)

_SYNTHETIC_INFLATION_COLUMNS = (
    "dataset",
    "suite",
    "run_id",
    "run_dir",
    "manifold",
    "comparison",
    "mode",
    "sigma2_iid",
    "sigma2_nid",
    "n_samples",
    "expected_energy_iid",
    "expected_energy_nid",
    "empirical_energy_iid",
    "empirical_energy_nid",
    "empirical_tangent_energy_iid",
    "empirical_tangent_energy_nid",
    "empirical_normal_energy_iid",
    "empirical_normal_energy_nid",
    "empirical_tangent_fraction_iid",
    "empirical_tangent_fraction_nid",
    "empirical_normal_fraction_iid",
    "empirical_normal_fraction_nid",
    "iid_tangent_expected",
    "iid_normal_expected",
    "nid_tangent_expected",
    "nid_normal_expected",
    "iid_tangent_empirical",
    "iid_normal_empirical",
    "nid_tangent_empirical",
    "nid_normal_empirical",
    "expected_energy_difference",
    "empirical_energy_difference",
    "sampling_se_combined",
    "tolerance",
    "within_expected_tolerance",
    "analytic_geometry_ok",
    "source",
)

_SYNTHETIC_RECOVERY_COLUMNS = (
    "dataset",
    "suite",
    "run_id",
    "run_dir",
    "noise_setting",
    "noise_mode",
    "sigma2_dir",
    "method",
    "recovery_error_mean",
    "recovery_error_median",
    "recovery_error_p90",
    "recovery_error_max",
    "tangent_offset_mean",
    "tangent_offset_median",
    "tangent_offset_p90",
    "tangent_offset_max",
    "normal_residual_abs_mean",
    "normal_angle_degrees_mean",
    "radial_error_signed_mean",
    "radial_error_abs_mean",
    "kth_distance_mean",
    "reliable_count",
    "reliable_fraction",
    "cross_layer_affected_query_count",
    "source",
)

_SYNTHETIC_FREE_GENERATION_COLUMNS = (
    "dataset",
    "suite",
    "run_id",
    "run_dir",
    "enabled",
    "n_samples",
    "distance_mean",
    "distance_median",
    "distance_p90",
    "distance_max",
    "signed_radial_mean",
    "grid_total_variation",
    "out_of_bounds_fraction",
    "all_finite",
    "source",
)

_SYNTHETIC_LEGACY_COLUMNS = (
    "dataset",
    "suite",
    "run_id",
    "run_dir",
    "latent_distribution",
    "noise_type",
    "n_points",
    "u",
    "v",
    "abs_dot_tangent",
    "abs_dot_analytic_normal",
    "abs_dot_tangent_min",
    "abs_dot_tangent_max",
    "abs_dot_analytic_normal_min",
    "abs_dot_analytic_normal_max",
    "max_abs_point_error_vs_analytic",
    "max_abs_unit_norm_error",
    "noise_radial_tangent_leak_max_abs",
    "mutates_input_in_place_detected",
    "caller_array_preserved",
    "source",
)

_SYNTHETIC_MULTISCALE_COLUMNS = (
    "dataset",
    "suite",
    "run_id",
    "run_dir",
    "condition",
    "k",
    "normal_angle_mean",
    "normal_angle_median",
    "normal_angle_p90",
    "tangent_cross_scale_mean",
    "tangent_cross_scale_median",
    "tangent_cross_scale_p90",
    "kth_distance_median",
    "rank_deficient_fraction",
    "reliable_count",
    "reliable_fraction",
    "reason_counts",
    "source",
)

_SYNTHETIC_CROSS_LAYER_COLUMNS = (
    "dataset",
    "suite",
    "run_id",
    "run_dir",
    "noise_setting",
    "threshold_t",
    "affected_query_count",
    "affected_query_fraction",
    "neighbor_cross_layer_fraction",
    "projected_cross_layer_count",
    "example_count",
    "source",
)


def _stat_mean(stats: Any) -> float | None:
    if isinstance(stats, dict):
        return _finite(stats.get("mean"))
    return _finite(stats)


def _stats_prefix(prefix: str, stats: Any) -> dict[str, Any]:
    doc = stats if isinstance(stats, dict) else {}
    return {
        f"{prefix}_mean": _finite(doc.get("mean")),
        f"{prefix}_median": _finite(doc.get("median")),
        f"{prefix}_p90": _finite(doc.get("p90")),
        f"{prefix}_max": _finite(doc.get("max")),
        f"{prefix}_min": _finite(doc.get("min")),
        f"{prefix}_rmse": _finite(doc.get("rmse")),
    }


def _inflation_row_from_comparison(
    *,
    suite: str,
    run_id: str,
    run_dir: Path,
    manifold: str | None,
    comparison: str,
    payload: dict[str, Any],
    analytic_ok: bool | None,
    source: str,
) -> dict[str, Any]:
    directional = payload.get("directional_variance")
    if not isinstance(directional, dict):
        directional = {}

    def _energy(key: str, which: str) -> float | None:
        block = payload.get(key)
        if isinstance(block, dict):
            return _finite(block.get(which))
        return _finite(payload.get(f"{key}_{which}"))

    row = {
        "dataset": "synthetic",
        "suite": suite,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "manifold": manifold or suite,
        "comparison": comparison,
        "mode": payload.get("mode"),
        "sigma2_iid": _finite(payload.get("sigma2_iid")),
        "sigma2_nid": _finite(payload.get("sigma2_nid")),
        "n_samples": payload.get("n_samples"),
        "expected_energy_iid": _energy("expected_energy", "iid"),
        "expected_energy_nid": _energy("expected_energy", "nid"),
        "empirical_energy_iid": _energy("empirical_energy", "iid"),
        "empirical_energy_nid": _energy("empirical_energy", "nid"),
        "empirical_tangent_energy_iid": _energy("empirical_tangent_energy", "iid"),
        "empirical_tangent_energy_nid": _energy("empirical_tangent_energy", "nid"),
        "empirical_normal_energy_iid": _energy("empirical_normal_energy", "iid"),
        "empirical_normal_energy_nid": _energy("empirical_normal_energy", "nid"),
        "empirical_tangent_fraction_iid": _energy("empirical_tangent_fraction", "iid"),
        "empirical_tangent_fraction_nid": _energy("empirical_tangent_fraction", "nid"),
        "empirical_normal_fraction_iid": _energy("empirical_normal_fraction", "iid"),
        "empirical_normal_fraction_nid": _energy("empirical_normal_fraction", "nid"),
        "iid_tangent_expected": _finite(directional.get("iid_tangent_expected")),
        "iid_normal_expected": _finite(directional.get("iid_normal_expected")),
        "nid_tangent_expected": _finite(directional.get("nid_tangent_expected")),
        "nid_normal_expected": _finite(directional.get("nid_normal_expected")),
        "iid_tangent_empirical": _finite(directional.get("iid_tangent_empirical")),
        "iid_normal_empirical": _finite(directional.get("iid_normal_empirical")),
        "nid_tangent_empirical": _finite(directional.get("nid_tangent_empirical")),
        "nid_normal_empirical": _finite(directional.get("nid_normal_empirical")),
        "expected_energy_difference": _finite(
            payload.get("expected_energy_difference")
        ),
        "empirical_energy_difference": _finite(
            payload.get("empirical_energy_difference")
        ),
        "sampling_se_combined": _finite(
            (payload.get("sampling_se") or {}).get("combined")
            if isinstance(payload.get("sampling_se"), dict)
            else payload.get("sampling_se_combined")
        ),
        "tolerance": _finite(payload.get("tolerance")),
        "within_expected_tolerance": _bool_or_none(
            payload.get("within_expected_tolerance")
        ),
        "analytic_geometry_ok": analytic_ok,
        "source": source,
    }
    return row


def _inflate_inflation_rows_from_csv(
    suite: str, run_id: str, run_dir: Path, analytic_ok: bool | None
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in _read_csv_rows(run_dir / "inflation_comparison.csv"):
        comparison = str(raw.get("comparison") or "").strip()
        if not comparison:
            continue
        row = {
            "dataset": "synthetic",
            "suite": suite,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "manifold": None,
            "comparison": comparison,
            "mode": raw.get("mode"),
            "sigma2_iid": _float_or_none(raw.get("sigma2_iid")),
            "sigma2_nid": _float_or_none(raw.get("sigma2_nid")),
            "n_samples": _float_or_none(raw.get("n_samples")),
            "expected_energy_iid": _float_or_none(raw.get("expected_energy_iid")),
            "expected_energy_nid": _float_or_none(raw.get("expected_energy_nid")),
            "empirical_energy_iid": _float_or_none(raw.get("empirical_energy_iid")),
            "empirical_energy_nid": _float_or_none(raw.get("empirical_energy_nid")),
            "empirical_tangent_energy_iid": _float_or_none(
                raw.get("empirical_tangent_energy_iid")
            ),
            "empirical_tangent_energy_nid": _float_or_none(
                raw.get("empirical_tangent_energy_nid")
            ),
            "empirical_normal_energy_iid": _float_or_none(
                raw.get("empirical_normal_energy_iid")
            ),
            "empirical_normal_energy_nid": _float_or_none(
                raw.get("empirical_normal_energy_nid")
            ),
            "empirical_tangent_fraction_iid": _float_or_none(
                raw.get("empirical_tangent_fraction_iid")
            ),
            "empirical_tangent_fraction_nid": _float_or_none(
                raw.get("empirical_tangent_fraction_nid")
            ),
            "empirical_normal_fraction_iid": _float_or_none(
                raw.get("empirical_normal_fraction_iid")
            ),
            "empirical_normal_fraction_nid": _float_or_none(
                raw.get("empirical_normal_fraction_nid")
            ),
            "iid_tangent_expected": _float_or_none(raw.get("iid_tangent_expected")),
            "iid_normal_expected": _float_or_none(raw.get("iid_normal_expected")),
            "nid_tangent_expected": _float_or_none(raw.get("nid_tangent_expected")),
            "nid_normal_expected": _float_or_none(raw.get("nid_normal_expected")),
            "iid_tangent_empirical": _float_or_none(raw.get("iid_tangent_empirical")),
            "iid_normal_empirical": _float_or_none(raw.get("iid_normal_empirical")),
            "nid_tangent_empirical": _float_or_none(raw.get("nid_tangent_empirical")),
            "nid_normal_empirical": _float_or_none(raw.get("nid_normal_empirical")),
            "expected_energy_difference": _float_or_none(
                raw.get("expected_energy_difference")
            ),
            "empirical_energy_difference": _float_or_none(
                raw.get("empirical_energy_difference")
            ),
            "sampling_se_combined": _float_or_none(raw.get("sampling_se_combined")),
            "tolerance": _float_or_none(raw.get("tolerance")),
            "within_expected_tolerance": _bool_or_none(
                raw.get("within_expected_tolerance")
            ),
            "analytic_geometry_ok": analytic_ok,
            "source": "csv",
        }
        rows.append(row)
    return rows


def _recovery_rows_from_json(
    suite: str, run_id: str, run_dir: Path, paired_recovery: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    settings = paired_recovery.get("noise_settings")
    if not isinstance(settings, dict):
        return rows
    order = paired_recovery.get("noise_setting_order")
    names = (
        [str(name) for name in order if str(name) in settings]
        if isinstance(order, list)
        else sorted(settings)
    )
    for setting in sorted(
        settings, key=lambda name: names.index(name) if name in names else 999
    ):
        payload = settings.get(setting)
        if not isinstance(payload, dict):
            continue
        entries: list[tuple[str, dict[str, Any]]] = []
        noisy = payload.get("noisy")
        if isinstance(noisy, dict):
            entries.append(("noisy", noisy))
        methods = payload.get("methods")
        if isinstance(methods, dict):
            for method in sorted(methods):
                if isinstance(methods[method], dict):
                    entries.append((str(method), methods[method]))
        for method, doc in entries:
            row: dict[str, Any] = {
                "dataset": "synthetic",
                "suite": suite,
                "run_id": run_id,
                "run_dir": str(run_dir),
                "noise_setting": str(setting),
                "noise_mode": payload.get("noise_mode"),
                "sigma2_dir": _finite(payload.get("sigma2_dir")),
                "method": method,
                "source": "json",
            }
            for metric in (
                "recovery_error",
                "tangent_offset",
                "normal_residual_abs",
            ):
                row.update(_stats_prefix(metric, doc.get(metric)))
            row["normal_angle_degrees_mean"] = _stat_mean(
                doc.get("normal_angle_degrees")
            )
            row["radial_error_signed_mean"] = _stat_mean(doc.get("radial_error_signed"))
            row["radial_error_abs_mean"] = _stat_mean(doc.get("radial_error_abs"))
            row["kth_distance_mean"] = _stat_mean(doc.get("kth_distance"))
            reliability = doc.get("reliability")
            if isinstance(reliability, dict):
                row["reliable_count"] = reliability.get("reliable_count")
                row["reliable_fraction"] = _finite(reliability.get("reliable_fraction"))
            cross_layer = doc.get("cross_layer")
            if isinstance(cross_layer, dict):
                row["cross_layer_affected_query_count"] = cross_layer.get(
                    "affected_query_count"
                )
            rows.append(row)
    return rows


def _recovery_rows_from_csv(
    suite: str, run_id: str, run_dir: Path
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in _read_csv_rows(run_dir / "paired_recovery.csv"):
        row = {
            "dataset": "synthetic",
            "suite": suite,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "noise_setting": raw.get("noise_setting"),
            "noise_mode": raw.get("noise_mode"),
            "sigma2_dir": _float_or_none(raw.get("sigma2_dir")),
            "method": raw.get("method"),
            "recovery_error_mean": _float_or_none(raw.get("recovery_error_mean")),
            "recovery_error_median": _float_or_none(raw.get("recovery_error_median")),
            "recovery_error_p90": _float_or_none(raw.get("recovery_error_p90")),
            "recovery_error_max": _float_or_none(raw.get("recovery_error_max")),
            "tangent_offset_mean": _float_or_none(raw.get("tangent_offset_mean")),
            "tangent_offset_median": _float_or_none(raw.get("tangent_offset_median")),
            "tangent_offset_p90": _float_or_none(raw.get("tangent_offset_p90")),
            "tangent_offset_max": _float_or_none(raw.get("tangent_offset_max")),
            "normal_residual_abs_mean": _float_or_none(
                raw.get("normal_residual_abs_mean")
            ),
            "normal_angle_degrees_mean": _float_or_none(
                raw.get("normal_angle_degrees_mean")
            ),
            "radial_error_signed_mean": _float_or_none(
                raw.get("radial_error_signed_mean")
            ),
            "radial_error_abs_mean": _float_or_none(raw.get("radial_error_abs_mean")),
            "kth_distance_mean": _float_or_none(raw.get("kth_distance_mean")),
            "reliable_count": _float_or_none(raw.get("reliable_count")),
            "reliable_fraction": _float_or_none(raw.get("reliable_fraction")),
            "cross_layer_affected_query_count": _float_or_none(
                raw.get("cross_layer_affected_query_count")
            ),
            "source": "csv",
        }
        rows.append(row)
    return rows


def _free_generation_row_from_json(
    suite: str, run_id: str, run_dir: Path, payload: dict[str, Any]
) -> dict[str, Any]:
    geometry_bias = payload.get("geometry_bias")
    geometry_bias = geometry_bias if isinstance(geometry_bias, dict) else {}
    distribution_bias = payload.get("distribution_bias")
    distribution_bias = distribution_bias if isinstance(distribution_bias, dict) else {}
    distances = geometry_bias.get("distance_to_manifold")
    distances = distances if isinstance(distances, dict) else {}
    signed = geometry_bias.get("signed_radial_error")
    signed = signed if isinstance(signed, dict) else {}
    return {
        "dataset": "synthetic",
        "suite": suite,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "enabled": _bool_or_none(payload.get("enabled")),
        "n_samples": payload.get("n_samples"),
        "distance_mean": _finite(distances.get("mean")),
        "distance_median": _finite(distances.get("median")),
        "distance_p90": _finite(distances.get("p90")),
        "distance_max": _finite(distances.get("max")),
        "signed_radial_mean": _finite(signed.get("mean")),
        "grid_total_variation": _finite(distribution_bias.get("grid_total_variation")),
        "out_of_bounds_fraction": _finite(
            distribution_bias.get("out_of_bounds_fraction")
        ),
        "all_finite": _bool_or_none(payload.get("all_finite")),
        "source": "json",
    }


def _free_generation_row_from_csv(
    suite: str, run_id: str, run_dir: Path
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in _read_csv_rows(run_dir / "free_generation.csv"):
        rows.append(
            {
                "dataset": "synthetic",
                "suite": suite,
                "run_id": run_id,
                "run_dir": str(run_dir),
                "enabled": _bool_or_none(raw.get("enabled")),
                "n_samples": _float_or_none(raw.get("n_samples")),
                "distance_mean": _float_or_none(raw.get("distance_mean")),
                "distance_median": _float_or_none(raw.get("distance_median")),
                "distance_p90": _float_or_none(raw.get("distance_p90")),
                "distance_max": _float_or_none(raw.get("distance_max")),
                "signed_radial_mean": _float_or_none(raw.get("signed_radial_mean")),
                "grid_total_variation": _float_or_none(raw.get("grid_total_variation")),
                "out_of_bounds_fraction": _float_or_none(
                    raw.get("out_of_bounds_fraction")
                ),
                "all_finite": _bool_or_none(raw.get("all_finite")),
                "source": "csv",
            }
        )
    return rows


def _legacy_rows_from_json(
    suite: str, run_id: str, run_dir: Path, payload: dict[str, Any]
) -> list[dict[str, Any]]:
    base = {
        "dataset": "synthetic",
        "suite": suite,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "latent_distribution": payload.get("latent_distribution"),
        "noise_type": payload.get("noise_type"),
        "n_points": payload.get("n_points"),
        "abs_dot_tangent_min": _finite(payload.get("abs_dot_tangent_min")),
        "abs_dot_tangent_max": _finite(payload.get("abs_dot_tangent_max")),
        "abs_dot_analytic_normal_min": _finite(
            payload.get("abs_dot_analytic_normal_min")
        ),
        "abs_dot_analytic_normal_max": _finite(
            payload.get("abs_dot_analytic_normal_max")
        ),
        "max_abs_point_error_vs_analytic": _finite(
            payload.get("max_abs_point_error_vs_analytic")
        ),
        "max_abs_unit_norm_error": _finite(payload.get("max_abs_unit_norm_error")),
        "noise_radial_tangent_leak_max_abs": _finite(
            payload.get("noise_radial_tangent_leak_max_abs")
        ),
        "mutates_input_in_place_detected": _bool_or_none(
            payload.get("mutates_input_in_place_detected")
        ),
        "caller_array_preserved": _bool_or_none(payload.get("caller_array_preserved")),
        "source": "json",
    }
    v_values = payload.get("v_values")
    tangent_dots = payload.get("abs_dot_tangent")
    normal_dots = payload.get("abs_dot_analytic_normal")
    if (
        isinstance(v_values, list)
        and isinstance(tangent_dots, list)
        and isinstance(normal_dots, list)
    ):
        rows: list[dict[str, Any]] = []
        for index, value in enumerate(v_values):
            rows.append(
                {
                    **base,
                    "u": _finite(payload.get("u")),
                    "v": _finite(value),
                    "abs_dot_tangent": _finite(
                        tangent_dots[index] if index < len(tangent_dots) else None
                    ),
                    "abs_dot_analytic_normal": _finite(
                        normal_dots[index] if index < len(normal_dots) else None
                    ),
                }
            )
        return rows
    return [{**base, "u": _finite(payload.get("u")), "v": None}]


def _legacy_rows_from_csv(
    suite: str, run_id: str, run_dir: Path
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in _read_csv_rows(run_dir / "legacy_audit.csv"):
        rows.append(
            {
                "dataset": "synthetic",
                "suite": suite,
                "run_id": run_id,
                "run_dir": str(run_dir),
                "latent_distribution": raw.get("latent_distribution"),
                "noise_type": raw.get("noise_type"),
                "n_points": _float_or_none(raw.get("n_points")),
                "u": _float_or_none(raw.get("u")),
                "v": _float_or_none(raw.get("v")),
                "abs_dot_tangent": _float_or_none(raw.get("abs_dot_tangent")),
                "abs_dot_analytic_normal": _float_or_none(
                    raw.get("abs_dot_analytic_normal")
                ),
                "abs_dot_tangent_min": _float_or_none(raw.get("abs_dot_tangent_min")),
                "abs_dot_tangent_max": _float_or_none(raw.get("abs_dot_tangent_max")),
                "abs_dot_analytic_normal_min": _float_or_none(
                    raw.get("abs_dot_analytic_normal_min")
                ),
                "abs_dot_analytic_normal_max": _float_or_none(
                    raw.get("abs_dot_analytic_normal_max")
                ),
                "max_abs_point_error_vs_analytic": _float_or_none(
                    raw.get("max_abs_point_error_vs_analytic")
                ),
                "max_abs_unit_norm_error": _float_or_none(
                    raw.get("max_abs_unit_norm_error")
                ),
                "noise_radial_tangent_leak_max_abs": _float_or_none(
                    raw.get("noise_radial_tangent_leak_max_abs")
                ),
                "mutates_input_in_place_detected": _bool_or_none(
                    raw.get("mutates_input_in_place_detected")
                ),
                "caller_array_preserved": _bool_or_none(
                    raw.get("caller_array_preserved")
                ),
                "source": "csv",
            }
        )
    return rows


def _multiscale_rows(
    suite: str, run_id: str, run_dir: Path, payload: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not isinstance(payload, dict):
        return rows
    for condition in ("clean", "noisy"):
        block = payload.get(condition)
        if not isinstance(block, dict):
            continue
        by_scale = block.get("by_scale")
        if not isinstance(by_scale, list):
            continue
        for scale in by_scale:
            if not isinstance(scale, dict):
                continue
            reliability = scale.get("reliability")
            reliability = reliability if isinstance(reliability, dict) else {}
            normal_angle = scale.get("normal_angle_degrees")
            normal_angle = normal_angle if isinstance(normal_angle, dict) else {}
            tangent_cross = scale.get("tangent_cross_scale_max_degrees")
            tangent_cross = tangent_cross if isinstance(tangent_cross, dict) else {}
            kth = scale.get("kth_distance")
            kth = kth if isinstance(kth, dict) else {}
            rows.append(
                {
                    "dataset": "synthetic",
                    "suite": suite,
                    "run_id": run_id,
                    "run_dir": str(run_dir),
                    "condition": condition,
                    "k": scale.get("k"),
                    "normal_angle_mean": _finite(normal_angle.get("mean")),
                    "normal_angle_median": _finite(normal_angle.get("median")),
                    "normal_angle_p90": _finite(normal_angle.get("p90")),
                    "tangent_cross_scale_mean": _finite(tangent_cross.get("mean")),
                    "tangent_cross_scale_median": _finite(tangent_cross.get("median")),
                    "tangent_cross_scale_p90": _finite(tangent_cross.get("p90")),
                    "kth_distance_median": _finite(kth.get("median")),
                    "rank_deficient_fraction": _finite(
                        scale.get("rank_deficient_fraction")
                    ),
                    "reliable_count": reliability.get("reliable_count"),
                    "reliable_fraction": _finite(reliability.get("reliable_fraction")),
                    "reason_counts": reliability.get("reason_counts"),
                    "source": "json",
                }
            )
    return rows


def _cross_layer_rows(
    suite: str,
    run_id: str,
    run_dir: Path,
    paired_recovery: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    block = paired_recovery.get("swiss_roll_cross_layer")
    if not isinstance(block, dict):
        return rows
    for setting in sorted(block):
        payload = block.get(setting)
        if not isinstance(payload, dict):
            continue
        rows.append(
            {
                "dataset": "synthetic",
                "suite": suite,
                "run_id": run_id,
                "run_dir": str(run_dir),
                "noise_setting": setting,
                "threshold_t": _finite(payload.get("threshold_t")),
                "affected_query_count": payload.get("affected_query_count"),
                "affected_query_fraction": _finite(
                    payload.get("affected_query_fraction")
                ),
                "neighbor_cross_layer_fraction": _finite(
                    payload.get("neighbor_cross_layer_fraction")
                ),
                "projected_cross_layer_count": payload.get(
                    "projected_cross_layer_count"
                ),
                "example_count": payload.get("example_count"),
                "source": "json",
            }
        )
    return rows


def _synthetic_run_summary_row(
    *,
    suite: str,
    run_id: str,
    run_dir: Path,
    manifest_status: str | None,
    diagnostics: dict[str, Any],
    source: str,
    reason: str,
) -> dict[str, Any]:
    config = diagnostics.get("config")
    config = config if isinstance(config, dict) else {}
    analytic = diagnostics.get("analytic_geometry")
    analytic_ok = (
        _bool_or_none(analytic.get("ok")) if isinstance(analytic, dict) else None
    )
    roundtrip = diagnostics.get("roundtrip")
    finite_diff = diagnostics.get("finite_difference")
    reload_check = diagnostics.get("checkpoint_reload")
    noise_energy = diagnostics.get("noise_energy")
    analytic_score = diagnostics.get("analytic_normal_score")
    zero_alpha = diagnostics.get("zero_alpha_reproduction")
    free_generation = diagnostics.get("free_generation")
    update = (
        analytic_score.get("update")
        if isinstance(analytic_score, dict)
        and isinstance(analytic_score.get("update"), dict)
        else {}
    )
    row: dict[str, Any] = {
        "dataset": "synthetic",
        "suite": suite,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "status": manifest_status or "missing",
        "ok": bool(
            manifest_status == "ok"
            and diagnostics.get("ok") is True
            and source == "json"
        ),
        "reason": str(diagnostics.get("reason") or reason or ""),
        "seed": diagnostics.get("seed", config.get("seed")),
        "analytic_geometry_ok": analytic_ok,
        "diagnostics_source": source,
        "free_generation_enabled": _bool_or_none(
            free_generation.get("enabled")
            if isinstance(free_generation, dict)
            else None
        ),
        "free_generation_all_finite": _bool_or_none(
            free_generation.get("all_finite")
            if isinstance(free_generation, dict)
            else None
        ),
    }
    if isinstance(roundtrip, dict):
        row.update(
            {
                "roundtrip_ok": _bool_or_none(roundtrip.get("ok")),
                "roundtrip_max_error": _finite(roundtrip.get("max_roundtrip_error")),
            }
        )
    if isinstance(finite_diff, dict):
        row.update(
            {
                "finite_difference_ok": _bool_or_none(finite_diff.get("ok")),
                "finite_difference_max_abs_error": _finite(
                    finite_diff.get("max_abs_error")
                ),
            }
        )
    if isinstance(reload_check, dict):
        row.update(
            {
                "checkpoint_reload_ok": _bool_or_none(reload_check.get("ok")),
                "checkpoint_reload_max_abs_diff": _finite(
                    reload_check.get("max_abs_diff")
                ),
            }
        )
    if isinstance(noise_energy, dict):
        empirical = noise_energy.get("empirical_energy")
        empirical = empirical if isinstance(empirical, dict) else {}
        row.update(
            {
                "noise_energy_ok": _bool_or_none(noise_energy.get("within_tolerance")),
                "noise_energy_empirical_iid": _finite(empirical.get("iid")),
                "noise_energy_empirical_nid": _finite(empirical.get("nid")),
                "noise_energy_within_tolerance": _bool_or_none(
                    noise_energy.get("within_tolerance")
                ),
            }
        )
    if isinstance(analytic_score, dict):
        row.update(
            {
                "analytic_normal_score_ok": _bool_or_none(analytic_score.get("ok")),
                "alpha_zero_ok": _bool_or_none(
                    (update.get("alpha_zero") or {}).get("ok")
                    if isinstance(update.get("alpha_zero"), dict)
                    else None
                ),
                "alpha_one_ok": _bool_or_none(
                    (update.get("alpha_one") or {}).get("ok")
                    if isinstance(update.get("alpha_one"), dict)
                    else None
                ),
            }
        )
    if isinstance(zero_alpha, dict):
        row["zero_alpha_reproduction_ok"] = _bool_or_none(zero_alpha.get("ok"))
    return row


def collect_synthetic_report(output_root: Path | str) -> dict[str, Any]:
    """Read synthetic manifold diagnostics without modifying the output tree."""
    layout = Layout(output_root)
    diag_root = layout.root / "diagnostics"
    result: dict[str, Any] = {
        "suites": {suite: [] for suite in SYNTHETIC_SUITES},
        "selected": {},
        "runs": [],
        "inflation_comparison": [],
        "paired_recovery": [],
        "free_generation": [],
        "legacy_audit": [],
        "multiscale": [],
        "cross_layer": [],
        "images": [],
        "failures": [],
        "missing": [],
        "not_evaluable": [],
    }
    if not diag_root.is_dir():
        result["missing"].append(
            _make_issue(
                "synthetic",
                "missing_diagnostics_root",
                stage="diagnostics",
                run_id="diagnostics",
                run_dir=diag_root,
                reason=f"missing diagnostics root: {diag_root}",
            )
        )
        return result
    for suite in SYNTHETIC_SUITES:
        suite_dir = diag_root / suite
        if not suite_dir.is_dir():
            result["missing"].append(
                _make_issue(
                    "synthetic",
                    "missing_diagnostic_suite",
                    stage="diagnostics",
                    run_id=f"{suite}_suite",
                    run_dir=suite_dir,
                    reason=f"missing diagnostics suite {suite}: {suite_dir}",
                )
            )
            continue
        run_dirs = sorted(path for path in suite_dir.iterdir() if path.is_dir())
        if not run_dirs:
            result["missing"].append(
                _make_issue(
                    "synthetic",
                    "missing_diagnostic_suite",
                    stage="diagnostics",
                    run_id=f"{suite}_suite",
                    run_dir=suite_dir,
                    reason=f"diagnostics suite {suite} has no runs: {suite_dir}",
                )
            )
            continue
        for run_dir in run_dirs:
            run_id = run_dir.name
            manifest, manifest_error = _read_json_dict(run_dir / "manifest.json")
            if manifest:
                run_id = str(manifest.get("run_id") or run_id)
            if manifest_error is not None:
                result["failures"].append(
                    _make_issue(
                        "synthetic",
                        "corrupt_manifest"
                        if "corrupt" in manifest_error
                        else "missing_manifest",
                        stage="diagnostics",
                        run_id=run_id,
                        run_dir=run_dir,
                        path=run_dir / "manifest.json",
                        reason=manifest_error,
                    )
                )
            manifest_status = (
                str(manifest.get("status")) if manifest.get("status") else None
            )
            if manifest_status == "failed":
                result["failures"].append(
                    _make_issue(
                        "synthetic",
                        "failed_diagnostics",
                        stage="diagnostics",
                        run_id=run_id,
                        run_dir=run_dir,
                        reason=str(manifest.get("reason") or "status=failed"),
                    )
                )
            verification = verify_run(run_dir)
            if not verification["ok"]:
                for problem in verification["problems"]:
                    path = problem.get("path") or problem.get("file") or run_dir
                    result["failures"].append(
                        _make_issue(
                            "synthetic",
                            "invalid_artifacts",
                            stage="diagnostics",
                            run_id=run_id,
                            run_dir=run_dir,
                            path=run_dir / str(path)
                            if not Path(str(path)).is_absolute()
                            else path,
                            reason=problem.get("kind", "artifact problem"),
                        )
                    )
            diagnostics, diag_error = _read_json_dict(run_dir / "diagnostics.json")
            source = "json"
            if diag_error is not None:
                result["failures"].append(
                    _make_issue(
                        "synthetic",
                        "corrupt_diagnostics"
                        if "corrupt" in diag_error
                        else "missing_diagnostics",
                        stage="diagnostics",
                        run_id=run_id,
                        run_dir=run_dir,
                        path=run_dir / "diagnostics.json",
                        reason=diag_error,
                    )
                )
                source = "csv"
                diagnostics = {}
            summary_row = _synthetic_run_summary_row(
                suite=suite,
                run_id=run_id,
                run_dir=run_dir,
                manifest_status=manifest_status,
                diagnostics=diagnostics,
                source=source if diagnostics else "csv",
                reason=str(manifest.get("reason") or ""),
            )
            result["runs"].append(summary_row)
            result["suites"][suite].append(
                {
                    "run_id": run_id,
                    "run_dir": str(run_dir),
                    "status": summary_row["status"],
                    "ok": summary_row["ok"],
                    "manifest": manifest,
                    "diagnostics": diagnostics,
                }
            )
            if manifest_status == "not_evaluable":
                result["not_evaluable"].append(
                    _make_issue(
                        "synthetic",
                        "diagnostics_not_evaluable",
                        stage="diagnostics",
                        run_id=run_id,
                        run_dir=run_dir,
                        reason=str(manifest.get("reason") or "not evaluable"),
                        category="not_evaluable",
                    )
                )

            analytic = diagnostics.get("analytic_geometry")
            analytic_ok = (
                _bool_or_none(analytic.get("ok"))
                if isinstance(analytic, dict)
                else None
            )
            if diagnostics:
                inflation = diagnostics.get("inflation_comparison")
                if isinstance(inflation, dict):
                    manifold = inflation.get("manifold") or diagnostics.get("manifold")
                    for comparison in ("same_energy", "same_variance"):
                        payload = inflation.get(comparison)
                        if isinstance(payload, dict):
                            result["inflation_comparison"].append(
                                _inflation_row_from_comparison(
                                    suite=suite,
                                    run_id=run_id,
                                    run_dir=run_dir,
                                    manifold=str(manifold)
                                    if manifold is not None
                                    else None,
                                    comparison=comparison,
                                    payload=payload,
                                    analytic_ok=analytic_ok,
                                    source="json",
                                )
                            )
                paired = diagnostics.get("paired_recovery")
                if isinstance(paired, dict):
                    result["paired_recovery"].extend(
                        _recovery_rows_from_json(suite, run_id, run_dir, paired)
                    )
                    result["cross_layer"].extend(
                        _cross_layer_rows(suite, run_id, run_dir, paired)
                    )
                free_gen = diagnostics.get("free_generation")
                if isinstance(free_gen, dict):
                    result["free_generation"].append(
                        _free_generation_row_from_json(suite, run_id, run_dir, free_gen)
                    )
                multiscale = diagnostics.get("multiscale_normals")
                if isinstance(multiscale, dict):
                    result["multiscale"].extend(
                        _multiscale_rows(suite, run_id, run_dir, multiscale)
                    )
                legacy = diagnostics.get("legacy_simulator_audit")
                if isinstance(legacy, dict):
                    result["legacy_audit"].extend(
                        _legacy_rows_from_json(suite, run_id, run_dir, legacy)
                    )
            else:
                result["inflation_comparison"].extend(
                    _inflate_inflation_rows_from_csv(
                        suite, run_id, run_dir, analytic_ok
                    )
                )
                result["paired_recovery"].extend(
                    _recovery_rows_from_csv(suite, run_id, run_dir)
                )
                result["free_generation"].extend(
                    _free_generation_row_from_csv(suite, run_id, run_dir)
                )
                result["legacy_audit"].extend(
                    _legacy_rows_from_csv(suite, run_id, run_dir)
                )

            for png in sorted(run_dir.glob("*.png")):
                result["images"].append(
                    {
                        "dataset": "synthetic",
                        "suite": suite,
                        "run_id": run_id,
                        "run_dir": str(run_dir),
                        "role": png.stem,
                        "source_path": str(png),
                    }
                )

        candidates = sorted(
            (entry for entry in result["suites"][suite] if entry["ok"]),
            key=lambda entry: entry["run_id"],
        )
        if candidates:
            result["selected"][suite] = candidates[0]["run_id"]
    for key in (
        "runs",
        "inflation_comparison",
        "paired_recovery",
        "free_generation",
        "legacy_audit",
        "multiscale",
        "cross_layer",
        "images",
    ):
        result[key] = sorted(
            result[key],
            key=lambda item: (
                str(item.get("suite", "")),
                str(item.get("run_id", "")),
                str(item.get("comparison", "")),
                str(item.get("noise_setting", "")),
                str(item.get("method", "")),
                str(item.get("condition", "")),
                str(item.get("k", "")),
                str(item.get("v", "")),
                str(item.get("role", "")),
                str(item.get("source_path", "")),
            ),
        )
    return result


# ---------------------------------------------------------------------------
# Image experiment report collection (strictly read-only)
# ---------------------------------------------------------------------------

_IMAGE_RUN_COLUMNS = (
    "dataset",
    "source",
    "split",
    "D",
    "seed",
    "variance",
    "match_mode",
    "group",
    "alpha",
    "flow_id",
    "flow_model_id",
    "flow_weights_hash",
    "y_batch_id",
    "base_batch_id",
    "base_batch_sha256",
    "sample_run_id",
    "sample_run_dir",
    "sample_status",
    "sample_healthy",
    "evaluation_run_id",
    "evaluation_run_dir",
    "evaluation_status",
    "evaluation_healthy",
    "finite",
    "n_samples",
    "n_reference_samples",
    "frechet_distance",
    "fid",
    "precision",
    "recall",
    "coverage",
    "reconstruction_frechet_distance",
    "reconstruction_fid",
    "target_distribution",
    "nll_per_dim",
    "nll_validated_on",
    "d_est",
    "d_used",
    "relative_codim",
    "rounding_rule",
    "geometry_id",
    "geometry_status",
    "geometry_reason",
    "fallback_count",
    "fallback_fraction",
    "fallback_counts",
    "fallback_fractions",
    "reliable_count",
    "reliable_fraction",
    "total",
    "extractor_id",
    "extractor_version",
    "extractor_weights_sha256",
    "extractor_preprocessing",
    "codec_id",
    "codec_weights_hash",
    "normalization_id",
    "split_id",
    "memory_check",
    "memory_flagged_count",
    "memory_flagged_fraction",
    "memory_ks_statistic",
    "memory_median_ratio",
    "memory_case_ids",
    "library_verification_ok",
    "n_bank",
    "bank_bytes",
    "bank_file_bytes",
    "index_bytes",
    "index_file_bytes",
    "sample_inverse_s",
    "sample_score_s",
    "sample_update_s",
    "sample_decode_s",
    "sample_retrieval_s",
    "sample_local_pca_s",
    "sample_gradient_s",
    "sample_pipeline_s",
    "sample_e2e_s",
    "evaluation_feature_extraction_s",
    "evaluation_metrics_s",
    "evaluation_memory_s",
    "evaluation_e2e_s",
    "wall_seconds",
    "worker",
    "job_tag",
)

_IMAGE_AGGREGATE_COLUMNS = (
    "dataset",
    "split",
    "D",
    "variance",
    "match_mode",
    "group",
    "alpha",
    "n_seeds",
    "seeds",
    "missing_seeds",
    "mean_frechet_distance",
    "sd_frechet_distance",
    "mean_precision",
    "sd_precision",
    "mean_recall",
    "sd_recall",
    "mean_coverage",
    "sd_coverage",
    "mean_reconstruction_frechet_distance",
    "sd_reconstruction_frechet_distance",
    "mean_fallback_fraction",
    "sd_fallback_fraction",
)

_VARIANCE_SCAN_COLUMNS = (
    "dataset",
    "split",
    "D",
    "variance",
    "match_mode",
    "group",
    "alpha",
    "n_seeds",
    "seeds",
    "mean_fid",
    "sd_fid",
    "mean_precision",
    "sd_precision",
    "mean_recall",
    "sd_recall",
    "mean_coverage",
    "sd_coverage",
    "mean_reconstruction_fid",
    "sd_reconstruction_fid",
    "mean_fallback_fraction",
)

_ALPHA_CURVE_COLUMNS = (
    "dataset",
    "split",
    "D",
    "variance",
    "match_mode",
    "group",
    "alpha",
    "n_seeds",
    "seeds",
    "mean_fid",
    "sd_fid",
    "mean_precision",
    "sd_precision",
    "mean_recall",
    "sd_recall",
    "mean_coverage",
    "sd_coverage",
    "mean_fallback_fraction",
)

_PAIRED_DIFF_COLUMNS = (
    "dataset",
    "split",
    "D",
    "seed",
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
    "status",
    "reason",
    "diff_frechet_distance",
    "diff_precision",
    "diff_recall",
    "diff_coverage",
    "diff_reconstruction_frechet_distance",
)

_PAIRED_AGGREGATE_COLUMNS = (
    "dataset",
    "split",
    "D",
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

_CODEC_RECONSTRUCTION_COLUMNS = (
    "dataset",
    "D",
    "seed",
    "split",
    "codec_run_id",
    "run_dir",
    "n_samples",
    "mse",
    "rmse",
    "mae",
    "max_abs_error",
    "psnr_db",
    "finite",
)

_GEOMETRY_DIMENSION_COLUMNS = (
    "dataset",
    "D",
    "seed",
    "geometry_id",
    "run_dir",
    "status",
    "reason",
    "d_est",
    "d_used",
    "rounding_rule",
    "relative_codim",
    "relative_codim_est",
    "twonn_bootstrap_std",
    "twonn_ci_low",
    "twonn_ci_high",
    "twonn_replicates",
    "tangent_dim",
    "reference_k",
    "k_values",
    "n_bank",
    "bank_bytes",
    "bank_file_bytes",
    "index_bytes",
    "index_file_bytes",
    "bank_file_exists",
    "index_file_exists",
    "bank_ids_subset_of_train",
    "val_overlap",
    "test_overlap",
    "reliable_fraction",
    "selected",
)

_FALLBACK_COLUMNS = (
    "dataset",
    "split",
    "D",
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

_RESOURCE_COLUMNS = (
    "dataset",
    "split",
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

_RESOURCE_SUMMARY_COLUMNS = (
    "dataset",
    "split",
    "D",
    "seed",
    "stage",
    "runs",
    "total_wall_seconds",
    "mean_wall_seconds",
    "max_wall_seconds",
)

_RETRIEVAL_STORAGE_COLUMNS = (
    "dataset",
    "D",
    "seed",
    "group",
    "n_runs",
    "sample_pipeline_s_mean",
    "sample_e2e_s_mean",
    "retrieval_s_mean",
    "local_pca_s_mean",
    "gradient_s_mean",
    "decode_s_mean",
    "n_bank",
    "bank_bytes",
    "bank_file_bytes",
    "index_bytes",
    "index_file_bytes",
    "retrieval_ms_per_query_mean",
    "local_pca_ms_per_query_mean",
)

_MEMORY_COLUMNS = (
    "dataset",
    "split",
    "D",
    "seed",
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
    "memory_files_json",
    "sample_run_id",
    "evaluation_run_id",
    "run_dir",
)

_MEMORY_CASE_COLUMNS = (
    "dataset",
    "split",
    "D",
    "seed",
    "variance",
    "match_mode",
    "group",
    "alpha",
    "memory_group",
    "sample_id",
    "nearest_train_id",
    "distance",
    "severity",
    "threshold",
    "extreme_threshold",
    "sample_run_id",
    "evaluation_run_id",
    "run_dir",
)

_LIBRARY_COLUMNS = (
    "dataset",
    "stage",
    "D",
    "seed",
    "geometry_id",
    "run_id",
    "sample_run_id",
    "evaluation_run_id",
    "run_dir",
    "ok",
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
    "source",
)

_FAILURE_COLUMNS = (
    "dataset",
    "category",
    "kind",
    "stage",
    "run_id",
    "run_dir",
    "path",
    "reason",
    "D",
    "seed",
    "group",
    "alpha",
    "variance",
    "match_mode",
)

_IMAGE_COLUMNS = (
    "dataset",
    "split",
    "role",
    "source_path",
    "report_path",
    "run_id",
    "evaluation_run_id",
    "D",
    "seed",
    "variance",
    "match_mode",
    "group",
    "alpha",
)


def _empty_image_report(dataset: str) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "protocol": None,
        "splits": [],
        "rows": [],
        "aggregates": [],
        "paired_differences": [],
        "paired_aggregates": [],
        "pca_paired_differences": [],
        "pca_paired_aggregates": [],
        "variance_scan": [],
        "alpha_curves": [],
        "codec_reconstruction": [],
        "geometry_dimensions": [],
        "fallback_summary": [],
        "resources": [],
        "resource_summary": [],
        "retrieval_storage_summary": [],
        "memory_summary": [],
        "memory_cases": [],
        "library_verification": [],
        "images": [],
        "failures": [],
        "missing": [],
        "failed": [],
        "invalid": [],
        "not_evaluable": [],
        "hypotheses": {},
        "hypotheses_by_split": {},
    }


def _protocol_template(dataset: str) -> dict[str, Any]:
    if dataset == "cifar10":
        dims = list(CIFAR10_FULL_DIMS)
        seeds = list(CIFAR10_FULL_SEEDS)
        variances = list(CIFAR10_FULL_INITIAL_VARIANCES)
        match_modes = list(CIFAR10_FULL_MATCH_MODES)
        alphas = list(CIFAR10_FULL_ALPHAS)
        protocol_name = PROTOCOL_NAME_CIFAR10_FULL
    else:
        dims = list(MNIST_FULL_DIMS)
        seeds = list(MNIST_FULL_SEEDS)
        variances = list(MNIST_FULL_INITIAL_VARIANCES)
        match_modes = list(MNIST_FULL_MATCH_MODES)
        alphas = list(MNIST_FULL_ALPHAS)
        protocol_name = PROTOCOL_NAME
    return {
        "protocol_name": protocol_name,
        "dataset": dataset,
        "dims": dims,
        "seeds": seeds,
        "variances": variances,
        "match_modes": match_modes,
        "alphas": alphas,
        "protocol_present": False,
    }


def _normalize_protocol_doc(protocol: dict[str, Any], dataset: str) -> dict[str, Any]:
    return {
        "protocol_name": str(protocol.get("protocol_name") or ""),
        "dataset": str(protocol.get("dataset") or dataset),
        "dims": [int(value) for value in protocol.get("dims", [])],
        "seeds": [int(value) for value in protocol.get("seeds", [])],
        "variances": [float(value) for value in protocol.get("variances", [])],
        "match_modes": [str(value) for value in protocol.get("match_modes", [])],
        "alphas": [float(value) for value in protocol.get("alphas", [])],
        "protocol_present": True,
    }


def _alpha_key(group: str, alpha: Any) -> float | None:
    if group in ("E", "F"):
        value = _finite(alpha)
        return None if value is None else float(value)
    return None


def _row_identity(row: dict[str, Any], *, default_split: str = "") -> tuple[Any, ...]:
    return (
        str(row.get("split") or default_split),
        int(row["D"]),
        int(row["seed"]),
        round(float(row.get("variance") or 0.0), 12),
        str(row.get("match_mode") or ""),
        str(row["group"]),
        _alpha_key(str(row["group"]), row.get("alpha")),
    )


def _enrich_image_row(row: dict[str, Any], dataset: str, split: str) -> dict[str, Any]:
    out = dict(row)
    out["dataset"] = dataset
    out["split"] = str(out.get("split") or split)
    out.setdefault("source", "full")
    out.setdefault("flow_model_id", out.get("model_id"))
    out.setdefault("flow_weights_hash", out.get("weights_hash"))
    out["sample_healthy"] = bool(out.get("sample_healthy"))
    out["evaluation_healthy"] = bool(out.get("evaluation_healthy"))
    out["finite"] = bool(out.get("finite"))
    out.setdefault("frechet_distance", None)
    out.setdefault("fid", out.get("frechet_distance"))
    out.setdefault("reconstruction_fid", out.get("reconstruction_frechet_distance"))
    out.setdefault(
        "nll_validated_on",
        "same target distribution only; never ranked across targets",
    )
    sample_timings = out.get("sample_timings")
    if not isinstance(sample_timings, dict):
        sample_timings = (
            out.get("timings") if isinstance(out.get("timings"), dict) else {}
        )
    eval_timings = out.get("evaluation_timings")
    if not isinstance(eval_timings, dict):
        eval_timings = {}
    for key in (
        "inverse_s",
        "score_s",
        "update_s",
        "decode_s",
        "retrieval_s",
        "local_pca_s",
        "gradient_s",
        "sampling_pipeline_s",
        "e2e_s",
    ):
        out.setdefault(f"sample_{key}", _finite(sample_timings.get(key)))
    for key in ("feature_extraction_s", "metrics_s", "memory_s", "e2e_s"):
        out.setdefault(f"evaluation_{key}", _finite(eval_timings.get(key)))
    out.setdefault("wall_seconds", _finite(out.get("wall_seconds")))
    return out


def _flatten_image_row(row: dict[str, Any]) -> dict[str, Any]:
    return {column: row.get(column) for column in _IMAGE_RUN_COLUMNS}


def _flatten_aggregate_row(row: dict[str, Any]) -> dict[str, Any]:
    metrics = row.get("metrics") or {}
    out = {
        "dataset": row.get("dataset"),
        "split": row.get("split"),
        "D": row.get("D"),
        "variance": row.get("variance"),
        "match_mode": row.get("match_mode"),
        "group": row.get("group"),
        "alpha": row.get("alpha"),
        "n_seeds": row.get("n_seeds"),
        "seeds": ",".join(str(seed) for seed in row.get("seeds", [])),
        "missing_seeds": ",".join(str(seed) for seed in row.get("missing_seeds", [])),
    }
    names = {
        "frechet_distance": "frechet_distance",
        "precision": "precision",
        "recall": "recall",
        "coverage": "coverage",
        "reconstruction_frechet_distance": "reconstruction_frechet_distance",
        "fallback_fraction": "fallback_fraction",
    }
    for field_name, suffix in names.items():
        doc = metrics.get(field_name) or {}
        out[f"mean_{suffix}"] = _finite(doc.get("mean"))
        out[f"sd_{suffix}"] = _finite(doc.get("sd"))
    return out


def _codec_binding_for_geometry(
    output_root: Path, dataset: str, dim: int, seed: int
) -> dict[str, Any]:
    codec_dir = output_root / "codecs" / dataset / f"D_{int(dim)}" / f"seed_{int(seed)}"
    manifest, _ = _read_json_dict(codec_dir / "manifest.json")
    config_doc, _ = _read_json_dict(codec_dir / "config.json")
    inner = (
        config_doc.get("config") if isinstance(config_doc.get("config"), dict) else {}
    )
    return {
        "codec_id": manifest.get("codec_id")
        or manifest.get("model_id")
        or inner.get("codec_id")
        or inner.get("model_id"),
        "normalization_id": manifest.get("normalization_id")
        or inner.get("normalization_id"),
        "split_id": manifest.get("split_id") or inner.get("split_id"),
    }


def _scan_geometry_dimensions(
    output_root: Path, dataset: str
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[int, int], dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    rows: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    not_evaluable: list[dict[str, Any]] = []
    library_rows: list[dict[str, Any]] = []
    references = collect_referenced_geometry_ids(output_root, dataset)
    root = output_root / "geometry" / dataset
    if not root.is_dir():
        return rows, {}, issues, library_rows
    for run_dir in sorted(path for path in root.glob("D_*/seed_*/*") if path.is_dir()):
        parts = run_dir.parts
        dim_guess = seed_guess = None
        for part in reversed(parts):
            if part.startswith("D_") and part[2:].isdigit():
                dim_guess = int(part[2:])
            elif part.startswith("seed_") and part[5:].isdigit():
                seed_guess = int(part[5:])
        manifest, manifest_error = _read_json_dict(run_dir / "manifest.json")
        geometry_doc, geometry_error = _read_json_dict(run_dir / "geometry.json")
        twonn_doc, twonn_error = _read_json_dict(run_dir / "twonn.json")
        reliability_doc, _ = _read_json_dict(run_dir / "reliability.json")
        geometry_id = str(
            geometry_doc.get("geometry_id")
            or manifest.get("geometry_id")
            or run_dir.name
        )
        if manifest_error and "missing" not in manifest_error:
            issues.append(
                _make_issue(
                    dataset,
                    "corrupt_manifest",
                    stage="geometry",
                    run_id=geometry_id,
                    run_dir=run_dir,
                    path=run_dir / "manifest.json",
                    reason=manifest_error,
                )
            )
        elif manifest_error:
            issues.append(
                _make_issue(
                    dataset,
                    "missing_geometry_manifest",
                    stage="geometry",
                    run_id=geometry_id,
                    run_dir=run_dir,
                    path=run_dir / "manifest.json",
                    reason=manifest_error,
                )
            )
        if geometry_error:
            issues.append(
                _make_issue(
                    dataset,
                    "corrupt_geometry_json"
                    if "corrupt" in geometry_error
                    else "missing_geometry_json",
                    stage="geometry",
                    run_id=geometry_id,
                    run_dir=run_dir,
                    path=run_dir / "geometry.json",
                    reason=geometry_error,
                )
            )
        if twonn_error and "missing" not in twonn_error:
            issues.append(
                _make_issue(
                    dataset,
                    "corrupt_twonn_json",
                    stage="geometry",
                    run_id=geometry_id,
                    run_dir=run_dir,
                    path=run_dir / "twonn.json",
                    reason=twonn_error,
                )
            )
        status = str(manifest.get("status") or geometry_doc.get("status") or "missing")
        if geometry_doc.get("not_evaluable"):
            status = "not_evaluable"
        reason = str(
            geometry_doc.get("reason")
            or manifest.get("geometry_reason")
            or manifest.get("reason")
            or ""
        )
        dim = int(
            geometry_doc.get("D")
            or geometry_doc.get("latent_dim")
            or manifest.get("D")
            or dim_guess
            or 0
        )
        seed = int(
            geometry_doc.get("seed")
            if geometry_doc.get("seed") is not None
            else (
                manifest.get("seed")
                if manifest.get("seed") is not None
                else (seed_guess if seed_guess is not None else 0)
            )
        )
        twonn = twonn_doc or (
            geometry_doc.get("twonn")
            if isinstance(geometry_doc.get("twonn"), dict)
            else {}
        )
        d_est = _finite(
            geometry_doc.get("d_est", manifest.get("d_est", twonn.get("d_est")))
        )
        d_used_raw = geometry_doc.get(
            "d_used", manifest.get("d_used", twonn.get("d_used"))
        )
        d_used = int(d_used_raw) if d_used_raw is not None else None
        rounding_rule = (
            geometry_doc.get("rounding_rule")
            or manifest.get("rounding_rule")
            or twonn.get("rounding_rule")
        )
        rel = _finite(
            geometry_doc.get(
                "relative_codimension",
                geometry_doc.get(
                    "relative_codim",
                    manifest.get("relative_codim", twonn.get("relative_codimension")),
                ),
            )
        )
        rel_est = _finite(
            geometry_doc.get(
                "relative_codimension_est", twonn.get("relative_codimension_est")
            )
        )
        bank_doc = (
            geometry_doc.get("bank")
            if isinstance(geometry_doc.get("bank"), dict)
            else {}
        )
        n_bank = manifest.get("n_bank", bank_doc.get("n_samples"))
        bank_bytes = manifest.get("bank_bytes", bank_doc.get("bank_bytes"))
        bank_file_bytes = manifest.get(
            "bank_file_bytes", bank_doc.get("bank_file_bytes")
        )
        index_bytes = manifest.get("index_bytes", bank_doc.get("index_bytes"))
        index_file_bytes = manifest.get(
            "index_file_bytes", bank_doc.get("index_file_bytes")
        )
        bank_path = run_dir / "latent_bank.npy"
        index_path = run_dir / "latent_index.pkl"
        binding = (
            geometry_doc.get("binding")
            if isinstance(geometry_doc.get("binding"), dict)
            else {}
        )
        validation = (
            binding.get("split_validation")
            if isinstance(binding.get("split_validation"), dict)
            else {}
        )
        reliability_val = (
            reliability_doc.get("validation")
            if isinstance(reliability_doc.get("validation"), dict)
            else {}
        )
        row = {
            "dataset": dataset,
            "D": dim,
            "seed": seed,
            "geometry_id": geometry_id,
            "run_dir": str(run_dir),
            "codec_id": geometry_doc.get("codec_id")
            or binding.get("codec_id")
            or manifest.get("codec_id"),
            "normalization_id": geometry_doc.get("normalization_id")
            or binding.get("normalization_id")
            or manifest.get("normalization_id"),
            "split_id": geometry_doc.get("split_id")
            or binding.get("split_id")
            or manifest.get("split_id"),
            "status": status,
            "reason": reason,
            "d_est": d_est,
            "d_used": d_used,
            "rounding_rule": rounding_rule,
            "relative_codim": rel,
            "relative_codim_est": rel_est,
            "twonn_bootstrap_std": _finite(twonn.get("bootstrap_std")),
            "twonn_ci_low": _finite(twonn.get("bootstrap_ci_low")),
            "twonn_ci_high": _finite(twonn.get("bootstrap_ci_high")),
            "twonn_replicates": twonn.get("bootstrap_replicates"),
            "tangent_dim": geometry_doc.get(
                "evaluation_tangent_dim",
                geometry_doc.get("tangent_dim", manifest.get("tangent_dim")),
            ),
            "reference_k": geometry_doc.get("reference_k", manifest.get("reference_k")),
            "k_values": geometry_doc.get("k_values", manifest.get("k_values")),
            "n_bank": n_bank,
            "bank_bytes": bank_bytes,
            "bank_file_bytes": bank_file_bytes,
            "index_bytes": index_bytes,
            "index_file_bytes": index_file_bytes,
            "bank_file_exists": bank_path.is_file(),
            "index_file_exists": index_path.is_file(),
            "bank_ids_subset_of_train": _bool_or_none(
                validation.get("bank_ids_subset_of_train")
                if validation.get("bank_ids_subset_of_train") is not None
                else (bank_doc.get("training_only_validation") or {}).get(
                    "bank_ids_subset_of_train"
                )
                if isinstance(bank_doc.get("training_only_validation"), dict)
                else None
            ),
            "val_overlap": validation.get("val_overlap"),
            "test_overlap": validation.get("test_overlap"),
            "reliable_fraction": _finite(reliability_val.get("reliable_fraction")),
            "selected": False,
            "retrieval_ms_per_query_mean": _finite(
                (manifest.get("timings") or {}).get("retrieval_ms_per_query_mean")
            ),
            "local_pca_ms_per_query_mean": _finite(
                (manifest.get("timings") or {}).get("local_pca_ms_per_query_mean")
            ),
        }
        rows.append(row)
        if status == "not_evaluable":
            not_evaluable.append(
                _make_issue(
                    dataset,
                    "geometry_not_evaluable",
                    stage="geometry",
                    run_id=geometry_id,
                    run_dir=run_dir,
                    reason=reason or "geometry not evaluable",
                    category="not_evaluable",
                    D=dim,
                    seed=seed,
                )
            )
        elif status in ("failed",):
            issues.append(
                _make_issue(
                    dataset,
                    "failed_geometry",
                    stage="geometry",
                    run_id=geometry_id,
                    run_dir=run_dir,
                    reason=reason or "geometry status=failed",
                    D=dim,
                    seed=seed,
                )
            )
        if status == "ok" and (not bank_path.is_file() or not index_path.is_file()):
            issues.append(
                _make_issue(
                    dataset,
                    "invalid_geometry",
                    stage="geometry",
                    run_id=geometry_id,
                    run_dir=run_dir,
                    path=bank_path if not bank_path.is_file() else index_path,
                    reason="missing geometry latent bank or index file",
                    D=dim,
                    seed=seed,
                )
            )
        if status == "ok":
            library_ok = bool(
                _bool_or_none(validation.get("bank_ids_subset_of_train")) is not False
                and bank_path.is_file()
                and index_path.is_file()
            )
            library_rows.append(
                {
                    "dataset": dataset,
                    "stage": "geometry",
                    "D": dim,
                    "seed": seed,
                    "geometry_id": geometry_id,
                    "run_id": geometry_id,
                    "sample_run_id": None,
                    "evaluation_run_id": None,
                    "run_dir": str(run_dir),
                    "ok": library_ok,
                    "feature_library_ok": None,
                    "feature_subset_of_train": None,
                    "feature_val_overlap": None,
                    "feature_test_overlap": None,
                    "feature_n_ids": None,
                    "feature_ids_sha256": None,
                    "geometry_library_ok": library_ok,
                    "geometry_applicable": True,
                    "geometry_subset_of_train": _bool_or_none(
                        validation.get("bank_ids_subset_of_train")
                    ),
                    "geometry_val_overlap": validation.get("val_overlap"),
                    "geometry_test_overlap": validation.get("test_overlap"),
                    "geometry_n_ids": n_bank,
                    "geometry_ids_sha256": validation.get("bank_ids_sha256"),
                    "source": "geometry_json",
                }
            )
    by_pair: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_pair[(int(row["D"]), int(row["seed"]))].append(row)
    selected: dict[tuple[int, int], dict[str, Any]] = {}
    for key in sorted(by_pair):
        candidates = by_pair[key]
        ref_counts = references.get(key, {})
        binding = _codec_binding_for_geometry(output_root, dataset, *key)
        chosen = select_geometry_summary(
            candidates,
            referenced_ids=ref_counts,
            codec_id=binding.get("codec_id"),
            normalization_id=binding.get("normalization_id"),
            split_id=binding.get("split_id"),
        )
        if chosen is None:
            continue
        geometry_id = str(chosen.get("geometry_id") or "")
        reference_count = int(ref_counts.get(geometry_id, 0))
        chosen["selected"] = True
        chosen["selection_reason"] = (
            "referenced_by_runs" if reference_count > 0 else "status_priority"
        )
        chosen["referenced_run_count"] = reference_count
        chosen["referenced_geometry_ids"] = {
            str(gid): int(count) for gid, count in sorted(ref_counts.items())
        }
        selected[key] = chosen
    rows.sort(
        key=lambda item: (
            int(item["D"]),
            int(item["seed"]),
            str(item["geometry_id"]),
        )
    )
    library_rows.sort(
        key=lambda item: (
            str(item.get("dataset")),
            str(item.get("stage")),
            int(item.get("D") or 0),
            int(item.get("seed") or 0),
            str(item.get("run_id") or ""),
        )
    )
    return rows, selected, issues, library_rows


def _scan_codec_reconstruction(
    output_root: Path, dataset: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    root = output_root / "codecs" / dataset
    if not root.is_dir():
        return rows, issues
    for codec_dir in sorted(root.glob("D_*/seed_*")):
        if not codec_dir.is_dir():
            continue
        dim = seed = None
        for part in codec_dir.parts:
            if part.startswith("D_") and part[2:].isdigit():
                dim = int(part[2:])
            elif part.startswith("seed_") and part[5:].isdigit():
                seed = int(part[5:])
        manifest, manifest_error = _read_json_dict(codec_dir / "manifest.json")
        run_id = str(manifest.get("run_id") or f"codec_{dataset}_D{dim}_seed{seed}")
        if manifest_error:
            issues.append(
                _make_issue(
                    dataset,
                    "corrupt_manifest"
                    if "corrupt" in manifest_error
                    else "missing_codec_manifest",
                    stage="codec",
                    run_id=run_id,
                    run_dir=codec_dir,
                    path=codec_dir / "manifest.json",
                    reason=manifest_error,
                    D=dim,
                    seed=seed,
                )
            )
        if manifest.get("status") == "failed":
            issues.append(
                _make_issue(
                    dataset,
                    "failed_codec",
                    stage="codec",
                    run_id=run_id,
                    run_dir=codec_dir,
                    reason=str(manifest.get("reason") or "codec status=failed"),
                    D=dim,
                    seed=seed,
                )
            )
        recon_path = codec_dir / "reconstruction_metrics.json"
        recon, recon_error = _read_json_dict(recon_path)
        if recon_error:
            issues.append(
                _make_issue(
                    dataset,
                    "corrupt_codec_reconstruction"
                    if "corrupt" in recon_error
                    else "missing_codec_reconstruction",
                    stage="codec",
                    run_id=run_id,
                    run_dir=codec_dir,
                    path=recon_path,
                    reason=recon_error,
                    D=dim,
                    seed=seed,
                )
            )
            continue
        reconstruction = recon.get("reconstruction")
        if not isinstance(reconstruction, dict):
            issues.append(
                _make_issue(
                    dataset,
                    "corrupt_codec_reconstruction",
                    stage="codec",
                    run_id=run_id,
                    run_dir=codec_dir,
                    path=recon_path,
                    reason="missing reconstruction section",
                    D=dim,
                    seed=seed,
                )
            )
            continue
        for split_name in sorted(reconstruction):
            metrics = reconstruction.get(split_name)
            if not isinstance(metrics, dict):
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "D": dim,
                    "seed": seed,
                    "split": str(split_name),
                    "codec_run_id": run_id,
                    "run_dir": str(codec_dir),
                    "n_samples": metrics.get("n_samples"),
                    "mse": _finite(metrics.get("mse")),
                    "rmse": _finite(metrics.get("rmse")),
                    "mae": _finite(metrics.get("mae")),
                    "max_abs_error": _finite(metrics.get("max_abs_error")),
                    "psnr_db": _finite(metrics.get("psnr_db")),
                    "finite": _bool_or_none(metrics.get("finite")),
                }
            )
    rows.sort(
        key=lambda item: (
            int(item["D"] or 0),
            int(item["seed"] or 0),
            str(item["split"]),
        )
    )
    return rows, issues


def _has_dataset_outputs(output_root: Path, dataset: str) -> bool:
    for sub in ("samples", "evaluation", "flows", "codecs", "geometry"):
        path = output_root / sub / dataset
        if path.is_dir() and any(path.iterdir()):
            return True
    return False


def _split_present(output_root: Path, dataset: str, split: str) -> bool:
    if split == "val":
        return True
    sample_root = output_root / "samples" / dataset
    if sample_root.is_dir():
        for path in sample_root.rglob("*"):
            if path.is_dir() and path.name.endswith(f"_split_{split}"):
                return True
    eval_root = output_root / "evaluation" / dataset
    if eval_root.is_dir():
        for path in eval_root.rglob("*"):
            if path.is_dir() and path.name.endswith(f"_{split}"):
                return True
    return False


def _scan_eval_memory_and_library(
    output_root: Path, dataset: str
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    memory_rows: list[dict[str, Any]] = []
    memory_cases: list[dict[str, Any]] = []
    library_rows: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    eval_root = output_root / "evaluation" / dataset
    if not eval_root.is_dir():
        return memory_rows, memory_cases, library_rows, issues, images
    for eval_dir in sorted(
        path for path in eval_root.glob("D_*/seed_*/*") if path.is_dir()
    ):
        memory_path = eval_dir / "memory.json"
        library_path = eval_dir / "library_verification.json"
        has_memory = memory_path.is_file()
        has_library = library_path.is_file()
        if not has_memory and not has_library:
            continue
        config_doc, _ = _read_json_dict(eval_dir / "config.json")
        config = (
            config_doc.get("config")
            if isinstance(config_doc.get("config"), dict)
            else {}
        )
        manifest, _ = _read_json_dict(eval_dir / "manifest.json")
        metrics, _ = _read_json_dict(eval_dir / "metrics.json")
        dim = None
        seed = None
        for part in eval_dir.parts:
            if part.startswith("D_") and part[2:].isdigit():
                dim = int(part[2:])
            elif part.startswith("seed_") and part[5:].isdigit():
                seed = int(part[5:])
        dim = int(
            config.get("latent_dim")
            or manifest.get("D")
            or metrics.get("D")
            or dim
            or 0
        )
        seed = int(
            config.get(
                "seed",
                manifest.get(
                    "seed", metrics.get("seed", seed if seed is not None else 0)
                ),
            )
        )
        group = config.get("group", manifest.get("group", metrics.get("group")))
        alpha_raw = config.get("alpha", manifest.get("alpha", metrics.get("alpha")))
        alpha = None if alpha_raw is None else float(alpha_raw)
        variance = _finite(
            config.get(
                "sig2_ref",
                manifest.get("sig2_ref", metrics.get("sig2_ref")),
            )
        )
        match_mode = config.get(
            "match_mode", manifest.get("match_mode", metrics.get("match_mode"))
        )
        split = str(
            config.get("split", manifest.get("split", metrics.get("split", "val")))
        )
        flow_id = config.get("flow_id", manifest.get("flow_id", metrics.get("flow_id")))
        sample_run_id = (
            config.get("sample_run_id")
            or manifest.get("sample_run_id")
            or metrics.get("sample_run_id")
        )
        eval_run_id = str(manifest.get("run_id") or eval_dir.name)
        if has_memory:
            memory_doc, memory_error = _read_json_dict(memory_path)
            if memory_error:
                issues.append(
                    _make_issue(
                        dataset,
                        "corrupt_memory_json"
                        if "corrupt" in memory_error
                        else "missing_memory_json",
                        stage="evaluate",
                        run_id=eval_run_id,
                        run_dir=eval_dir,
                        path=memory_path,
                        reason=memory_error,
                        D=dim,
                        seed=seed,
                        group=group,
                        alpha=alpha,
                        variance=variance,
                        match_mode=match_mode,
                    )
                )
            elif memory_doc:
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
                group_doc = group_doc if isinstance(group_doc, dict) else {}
                mem_doc = group_doc.get("memory", {})
                mem_doc = mem_doc if isinstance(mem_doc, dict) else {}
                thresholds = memory_doc.get("thresholds")
                thresholds = thresholds if isinstance(thresholds, dict) else {}
                heldout = memory_doc.get("heldout")
                heldout = heldout if isinstance(heldout, dict) else {}
                heldout_stats = heldout.get("distance_stats")
                heldout_stats = heldout_stats if isinstance(heldout_stats, dict) else {}
                distance_stats = group_doc.get("distance_stats")
                distance_stats = (
                    distance_stats if isinstance(distance_stats, dict) else {}
                )
                case_list = list(mem_doc.get("cases") or [])
                row = {
                    "dataset": dataset,
                    "split": split,
                    "D": dim,
                    "seed": seed,
                    "variance": variance,
                    "match_mode": match_mode,
                    "group": group,
                    "alpha": alpha,
                    "flow_id": flow_id,
                    "memory_group": memory_group,
                    "memory_check": True,
                    "n_train_library": memory_doc.get("n_train_library"),
                    "n_heldout": memory_doc.get("n_heldout"),
                    "quantile": _finite(thresholds.get("quantile")),
                    "threshold_distance": _finite(
                        thresholds.get("heldout_quantile_distance")
                    ),
                    "extreme_threshold_distance": _finite(
                        thresholds.get("heldout_min_distance")
                    ),
                    "flagged_count": mem_doc.get("flagged_count"),
                    "flagged_fraction": _finite(
                        group_doc.get(
                            "flagged_fraction", mem_doc.get("flagged_fraction")
                        )
                    ),
                    "generated_median_distance": _finite(distance_stats.get("median")),
                    "heldout_median_distance": _finite(heldout_stats.get("median")),
                    "ks_statistic": _finite(group_doc.get("ks_statistic")),
                    "median_ratio": _finite(group_doc.get("median_ratio")),
                    "case_ids": list(mem_doc.get("case_ids") or []),
                    "cases_json": case_list,
                    "memory_files_json": dict(memory_doc.get("files") or {}),
                    "sample_run_id": sample_run_id,
                    "evaluation_run_id": eval_run_id,
                    "run_dir": str(eval_dir),
                }
                memory_rows.append(row)
                for case in case_list:
                    if not isinstance(case, dict):
                        continue
                    memory_cases.append(
                        {
                            "dataset": dataset,
                            "split": split,
                            "D": dim,
                            "seed": seed,
                            "variance": variance,
                            "match_mode": match_mode,
                            "group": group,
                            "alpha": alpha,
                            "memory_group": memory_group,
                            "sample_id": case.get("sample_id"),
                            "nearest_train_id": case.get("nearest_train_id"),
                            "distance": _finite(case.get("distance")),
                            "severity": case.get("severity"),
                            "threshold": _finite(case.get("threshold")),
                            "extreme_threshold": _finite(case.get("extreme_threshold")),
                            "sample_run_id": sample_run_id,
                            "evaluation_run_id": eval_run_id,
                            "run_dir": str(eval_dir),
                        }
                    )
        if has_library:
            library_doc, library_error = _read_json_dict(library_path)
            if library_error:
                issues.append(
                    _make_issue(
                        dataset,
                        "corrupt_library_verification"
                        if "corrupt" in library_error
                        else "missing_library_verification",
                        stage="evaluate",
                        run_id=eval_run_id,
                        run_dir=eval_dir,
                        path=library_path,
                        reason=library_error,
                        D=dim,
                        seed=seed,
                        group=group,
                        alpha=alpha,
                        variance=variance,
                        match_mode=match_mode,
                    )
                )
            elif library_doc:
                feature_lib = library_doc.get("feature_library")
                feature_lib = feature_lib if isinstance(feature_lib, dict) else {}
                geometry_lib = library_doc.get("geometry_library")
                geometry_lib = geometry_lib if isinstance(geometry_lib, dict) else {}
                library_rows.append(
                    {
                        "dataset": dataset,
                        "stage": "evaluate",
                        "D": dim,
                        "seed": seed,
                        "geometry_id": config.get(
                            "geometry_id", manifest.get("geometry_id")
                        ),
                        "run_id": eval_run_id,
                        "sample_run_id": sample_run_id,
                        "evaluation_run_id": eval_run_id,
                        "run_dir": str(eval_dir),
                        "ok": bool(library_doc.get("ok")),
                        "feature_library_ok": bool(feature_lib.get("ok")),
                        "feature_subset_of_train": bool(
                            feature_lib.get("subset_of_train")
                        ),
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
                        "source": "library_verification_json",
                    }
                )
        for filename, role in (
            ("memory_examples.png", "memory_examples"),
            ("memory_distances.png", "memory_distances"),
        ):
            source = eval_dir / filename
            if source.is_file():
                images.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "role": role,
                        "source_path": str(source),
                        "run_id": eval_run_id,
                        "evaluation_run_id": eval_run_id,
                        "D": dim,
                        "seed": seed,
                        "variance": variance,
                        "match_mode": match_mode,
                        "group": group,
                        "alpha": alpha,
                    }
                )
    memory_rows.sort(
        key=lambda item: (
            int(item["D"]),
            int(item["seed"]),
            float(item["variance"] or 0.0),
            str(item.get("match_mode") or ""),
            str(item.get("group") or ""),
            -1.0 if item.get("alpha") is None else float(item["alpha"]),
            str(item.get("evaluation_run_id") or ""),
        )
    )
    memory_cases.sort(
        key=lambda item: (
            int(item["D"]),
            int(item["seed"]),
            float(item["variance"] or 0.0),
            str(item.get("match_mode") or ""),
            str(item.get("group") or ""),
            -1.0 if item.get("alpha") is None else float(item["alpha"]),
            float("inf")
            if _finite(item.get("distance")) is None
            else float(item["distance"]),
            int(item.get("sample_id") or 0),
        )
    )
    return memory_rows, memory_cases, library_rows, issues, images


def _scan_direct_pilot_rows(
    output_root: Path,
    dataset: str,
    *,
    full_sample_dirs: set[str],
    full_eval_dirs: set[str],
    geometry_selected: dict[tuple[int, int], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    not_evaluable: list[dict[str, Any]] = []
    sample_root = output_root / "samples" / dataset
    eval_root = output_root / "evaluation" / dataset
    if not sample_root.is_dir():
        return rows, issues, not_evaluable
    eval_by_sample: dict[str, dict[str, Any]] = {}
    eval_by_logical: dict[tuple[Any, ...], dict[str, Any]] = {}
    if eval_root.is_dir():
        for eval_dir in sorted(
            path for path in eval_root.glob("D_*/seed_*/*") if path.is_dir()
        ):
            if str(eval_dir) in full_eval_dirs:
                continue
            metrics, metrics_error = _read_json_dict(eval_dir / "metrics.json")
            config_doc, _ = _read_json_dict(eval_dir / "config.json")
            config = (
                config_doc.get("config")
                if isinstance(config_doc.get("config"), dict)
                else {}
            )
            manifest, _ = _read_json_dict(eval_dir / "manifest.json")
            sample_dir = (
                metrics.get("sample_run_dir")
                or manifest.get("sample_run_dir")
                or config.get("sample_run_dir")
            )
            info = {
                "eval_dir": eval_dir,
                "eval_id": str(manifest.get("run_id") or eval_dir.name),
                "manifest": manifest,
                "config": config,
                "metrics": metrics,
                "metrics_error": metrics_error,
            }
            if sample_dir:
                eval_by_sample.setdefault(str(sample_dir), info)
            logical_key = (
                str(metrics.get("sample_run_id", manifest.get("sample_run_id", ""))),
                str(metrics.get("group", manifest.get("group", ""))),
                str(metrics.get("flow_id", manifest.get("flow_id", ""))),
                round(
                    float(
                        metrics.get("sig2_ref", manifest.get("sig2_ref", 0.0)) or 0.0
                    ),
                    12,
                ),
                str(metrics.get("split", manifest.get("split", ""))),
            )
            eval_by_logical.setdefault(logical_key, info)
    candidate_dirs: set[Path] = set()
    for pattern in ("manifest.json", "config.json"):
        for path in sample_root.rglob(pattern):
            candidate_dirs.add(path.parent)
    for sample_dir in sorted(candidate_dirs):
        if str(sample_dir) in full_sample_dirs:
            continue
        manifest, manifest_error = _read_json_dict(sample_dir / "manifest.json")
        config_doc, config_error = _read_json_dict(sample_dir / "config.json")
        config = (
            config_doc.get("config")
            if isinstance(config_doc.get("config"), dict)
            else {}
        )
        run_id = str(manifest.get("run_id") or sample_dir.name)
        if manifest_error:
            issues.append(
                _make_issue(
                    dataset,
                    "corrupt_manifest"
                    if "corrupt" in manifest_error
                    else "missing_manifest",
                    stage="sample",
                    run_id=run_id,
                    run_dir=sample_dir,
                    path=sample_dir / "manifest.json",
                    reason=manifest_error,
                )
            )
            if not manifest:
                continue
        if config_error:
            issues.append(
                _make_issue(
                    dataset,
                    "corrupt_config" if "corrupt" in config_error else "missing_config",
                    stage="sample",
                    run_id=run_id,
                    run_dir=sample_dir,
                    path=sample_dir / "config.json",
                    reason=config_error,
                )
            )
        dim = seed = None
        for part in sample_dir.parts:
            if part.startswith("D_") and part[2:].isdigit():
                dim = int(part[2:])
            elif part.startswith("seed_") and part[5:].isdigit():
                seed = int(part[5:])
        dim = int(config.get("latent_dim") or manifest.get("D") or dim or 0)
        seed = int(
            config.get(
                "seed",
                manifest.get("seed", seed if seed is not None else 0),
            )
        )
        split = str(config.get("split", manifest.get("split", "val")))
        if split not in ("val", "test"):
            split = "val"
        group = str(config.get("group", manifest.get("group", "")))
        alpha_raw = config.get("alpha", manifest.get("alpha"))
        alpha = None if alpha_raw is None else float(alpha_raw)
        variance = _finite(
            config.get(
                "sig2_ref",
                config.get(
                    "variance",
                    manifest.get("sig2_ref", manifest.get("variance", 0.0)),
                ),
            )
        )
        variance = 0.0 if variance is None else float(variance)
        match_mode = config.get("match_mode", manifest.get("match_mode"))
        flow_id = config.get("flow_id", manifest.get("flow_id"))
        flow_info: dict[str, Any] = {}
        flow_dir_raw = config.get("flow_dir") or manifest.get("flow_dir")
        if isinstance(flow_dir_raw, str) and flow_dir_raw:
            flow_manifest, _ = _read_json_dict(Path(flow_dir_raw) / "manifest.json")
            flow_info = flow_manifest
        target_distribution = config.get(
            "target_distribution",
            manifest.get("target_distribution", flow_info.get("target_distribution")),
        )
        nll_per_dim = _finite(
            flow_info.get("best_val_nll_per_dim", manifest.get("best_val_nll_per_dim"))
        )
        status = str(manifest.get("status") or "missing")
        healthy = status == "ok"
        if not healthy:
            kind = "failed_sample" if status == "failed" else "invalid_sample"
            issues.append(
                _make_issue(
                    dataset,
                    kind,
                    stage="sample",
                    run_id=run_id,
                    run_dir=sample_dir,
                    reason=str(manifest.get("reason") or f"status={status}"),
                    D=dim,
                    seed=seed,
                    group=group,
                    alpha=alpha,
                    variance=variance,
                    match_mode=match_mode,
                )
            )
        verification = verify_run(sample_dir)
        if not verification["ok"]:
            healthy = False
            for problem in verification["problems"]:
                path = problem.get("path") or problem.get("file") or sample_dir
                issues.append(
                    _make_issue(
                        dataset,
                        "invalid_artifacts",
                        stage="sample",
                        run_id=run_id,
                        run_dir=sample_dir,
                        path=path
                        if Path(str(path)).is_absolute()
                        else sample_dir / str(path),
                        reason=problem.get("kind", "artifact problem"),
                        D=dim,
                        seed=seed,
                        group=group,
                        alpha=alpha,
                        variance=variance,
                        match_mode=match_mode,
                    )
                )
        eval_info = eval_by_sample.get(str(sample_dir))
        if eval_info is None:
            logical_key = (
                str(config.get("sample_run_id", manifest.get("sample_run_id", run_id))),
                group,
                str(flow_id),
                round(float(variance), 12),
                split,
            )
            eval_info = eval_by_logical.get(logical_key)
        eval_ok = False
        evaluation_status = "missing"
        evaluation_run_id = None
        evaluation_run_dir = None
        eval_metrics: dict[str, Any] = {}
        eval_reason = ""
        if eval_info is None:
            issues.append(
                _make_issue(
                    dataset,
                    "missing_evaluation",
                    stage="evaluate",
                    run_id=f"eval_missing_{run_id}",
                    run_dir=sample_dir,
                    reason=f"no evaluation found for pilot sample {run_id}",
                    D=dim,
                    seed=seed,
                    group=group,
                    alpha=alpha,
                    variance=variance,
                    match_mode=match_mode,
                )
            )
        else:
            eval_dir = eval_info["eval_dir"]
            evaluation_run_id = eval_info["eval_id"]
            evaluation_run_dir = str(eval_dir)
            eval_manifest = eval_info["manifest"]
            evaluation_status = str(eval_manifest.get("status") or "missing")
            eval_metrics = eval_info["metrics"]
            eval_reason = str(eval_manifest.get("reason") or "")
            if eval_info["metrics_error"]:
                evaluation_status = "invalid"
                kind = (
                    "corrupt_metrics"
                    if "corrupt" in eval_info["metrics_error"]
                    else "missing_metrics"
                )
                issues.append(
                    _make_issue(
                        dataset,
                        kind,
                        stage="evaluate",
                        run_id=str(evaluation_run_id),
                        run_dir=eval_dir,
                        path=eval_dir / "metrics.json",
                        reason=eval_info["metrics_error"],
                        D=dim,
                        seed=seed,
                        group=group,
                        alpha=alpha,
                        variance=variance,
                        match_mode=match_mode,
                    )
                )
            elif evaluation_status == "failed":
                issues.append(
                    _make_issue(
                        dataset,
                        "failed_evaluation",
                        stage="evaluate",
                        run_id=str(evaluation_run_id),
                        run_dir=eval_dir,
                        reason=eval_reason or "evaluation status=failed",
                        D=dim,
                        seed=seed,
                        group=group,
                        alpha=alpha,
                        variance=variance,
                        match_mode=match_mode,
                    )
                )
            elif evaluation_status != "ok":
                evaluation_status = "invalid"
            if evaluation_status == "ok":
                verification_eval = verify_run(eval_dir)
                if not verification_eval["ok"]:
                    evaluation_status = "invalid"
                    for problem in verification_eval["problems"]:
                        path = problem.get("path") or problem.get("file") or eval_dir
                        issues.append(
                            _make_issue(
                                dataset,
                                "invalid_artifacts",
                                stage="evaluate",
                                run_id=str(evaluation_run_id),
                                run_dir=eval_dir,
                                path=path
                                if Path(str(path)).is_absolute()
                                else eval_dir / str(path),
                                reason=problem.get("kind", "artifact problem"),
                                D=dim,
                                seed=seed,
                                group=group,
                                alpha=alpha,
                                variance=variance,
                                match_mode=match_mode,
                            )
                        )
                elif eval_metrics.get("finite") is False:
                    evaluation_status = "invalid"
                    issues.append(
                        _make_issue(
                            dataset,
                            "nonfinite_metrics",
                            stage="evaluate",
                            run_id=str(evaluation_run_id),
                            run_dir=eval_dir,
                            path=eval_dir / "metrics.json",
                            reason="metrics.json finite=false",
                            D=dim,
                            seed=seed,
                            group=group,
                            alpha=alpha,
                            variance=variance,
                            match_mode=match_mode,
                        )
                    )
            eval_ok = evaluation_status == "ok"
        metric_values: dict[str, Any] = {}
        for name in METRIC_FIELDS:
            value = _finite(eval_metrics.get(name)) if eval_ok else None
            metric_values[name] = value
        row_finite = bool(
            healthy
            and eval_ok
            and all(value is not None for value in metric_values.values())
        )
        if eval_ok and not row_finite:
            issues.append(
                _make_issue(
                    dataset,
                    "nonfinite_metrics",
                    stage="evaluate",
                    run_id=str(evaluation_run_id or run_id),
                    run_dir=evaluation_run_dir or sample_dir,
                    reason="pilot evaluation metrics are missing or non-finite",
                    D=dim,
                    seed=seed,
                    group=group,
                    alpha=alpha,
                    variance=variance,
                    match_mode=match_mode,
                )
            )
        geometry_row = geometry_selected.get((dim, seed), {})
        sample_timings = manifest.get("timings")
        sample_timings = sample_timings if isinstance(sample_timings, dict) else {}
        eval_manifest = eval_info["manifest"] if eval_info else {}
        eval_timings = eval_manifest.get("timings")
        if not isinstance(eval_timings, dict) or not eval_timings:
            eval_timings = eval_metrics.get("timings")
            eval_timings = eval_timings if isinstance(eval_timings, dict) else {}
        sample_own_timings: dict[str, float] = {}
        for key, value in sample_timings.items():
            number = _finite(value)
            if number is not None:
                sample_own_timings[str(key)] = number
        eval_own_timings: dict[str, float] = {}
        for key, value in eval_timings.items():
            number = _finite(value)
            if number is not None:
                eval_own_timings[str(key)] = number
        merged_timings: dict[str, float] = dict(sample_own_timings)
        merged_timings.update(eval_own_timings)
        d_est = _finite(
            config.get("d_est", manifest.get("d_est", geometry_row.get("d_est")))
        )
        d_used_raw = config.get(
            "d_used", manifest.get("d_used", geometry_row.get("d_used"))
        )
        d_used = int(d_used_raw) if d_used_raw is not None else None
        relative_codim = _finite(
            config.get(
                "relative_codim",
                manifest.get("relative_codim", geometry_row.get("relative_codim")),
            )
        )
        row = {
            "dataset": dataset,
            "source": "pilot",
            "split": split,
            "D": dim,
            "seed": seed,
            "variance": variance,
            "match_mode": match_mode,
            "group": group,
            "alpha": alpha,
            "flow_id": flow_id,
            "flow_model_id": config.get(
                "flow_model_id",
                manifest.get("flow_model_id", flow_info.get("model_id")),
            ),
            "flow_weights_hash": manifest.get(
                "flow_weights_hash", config.get("flow_weights_hash")
            ),
            "y_batch_id": config.get("y_batch_id", manifest.get("y_batch_id")),
            "base_batch_id": config.get("base_batch_id", manifest.get("base_batch_id")),
            "base_batch_sha256": config.get(
                "base_batch_sha256", manifest.get("base_batch_sha256")
            ),
            "sample_run_id": run_id,
            "sample_run_dir": str(sample_dir),
            "sample_status": status,
            "sample_healthy": healthy,
            "sample_reason": str(manifest.get("reason") or ""),
            "evaluation_run_id": evaluation_run_id,
            "evaluation_run_dir": evaluation_run_dir,
            "evaluation_status": evaluation_status,
            "evaluation_healthy": eval_ok,
            "evaluation_reason": eval_reason,
            "finite": row_finite,
            "n_samples": config.get("n_samples", manifest.get("n_samples")),
            "n_reference_samples": eval_metrics.get("n_reference_samples")
            if eval_ok
            else None,
            "frechet_distance": metric_values["frechet_distance"],
            "fid": metric_values["frechet_distance"],
            "precision": metric_values["precision"],
            "recall": metric_values["recall"],
            "coverage": metric_values["coverage"],
            "reconstruction_frechet_distance": metric_values[
                "reconstruction_frechet_distance"
            ],
            "reconstruction_fid": metric_values["reconstruction_frechet_distance"],
            "target_distribution": target_distribution,
            "nll_per_dim": nll_per_dim,
            "nll_validated_on": "same target distribution only; never ranked across targets",
            "d_est": d_est,
            "d_used": d_used,
            "relative_codim": relative_codim,
            "rounding_rule": config.get(
                "rounding_rule",
                manifest.get("rounding_rule", geometry_row.get("rounding_rule")),
            ),
            "geometry_id": config.get(
                "geometry_id",
                manifest.get("geometry_id", geometry_row.get("geometry_id")),
            ),
            "geometry_status": config.get(
                "geometry_status",
                manifest.get("geometry_status", geometry_row.get("status")),
            ),
            "geometry_reason": config.get(
                "geometry_reason",
                manifest.get("geometry_reason", geometry_row.get("reason", "")),
            ),
            "fallback_count": manifest.get(
                "fallback_count", config.get("fallback_count")
            ),
            "fallback_fraction": _finite(
                manifest.get("fallback_fraction", config.get("fallback_fraction"))
            ),
            "fallback_counts": manifest.get(
                "fallback_counts", config.get("fallback_counts")
            ),
            "fallback_fractions": manifest.get(
                "fallback_fractions", config.get("fallback_fractions")
            ),
            "reliable_count": manifest.get(
                "reliable_count", config.get("reliable_count")
            ),
            "reliable_fraction": _finite(
                manifest.get("reliable_fraction", config.get("reliable_fraction"))
            ),
            "total": manifest.get("total", config.get("total")),
            "extractor_id": eval_metrics.get("extractor_id")
            or eval_manifest.get("extractor_id"),
            "extractor_version": eval_metrics.get("extractor_version")
            or eval_manifest.get("extractor_version"),
            "extractor_weights_sha256": eval_metrics.get("extractor_weights_sha256"),
            "extractor_preprocessing": eval_metrics.get(
                "extractor_preprocessing", eval_metrics.get("preprocessing")
            ),
            "codec_id": config.get("codec_id", manifest.get("codec_id")),
            "codec_weights_hash": config.get(
                "codec_weights_hash", manifest.get("codec_weights_hash")
            ),
            "normalization_id": config.get(
                "normalization_id", manifest.get("normalization_id")
            ),
            "split_id": config.get("split_id", manifest.get("split_id")),
            "memory_check": False,
            "memory_flagged_count": None,
            "memory_flagged_fraction": None,
            "memory_ks_statistic": None,
            "memory_median_ratio": None,
            "memory_case_ids": [],
            "library_verification_ok": None,
            "n_bank": manifest.get("n_bank", geometry_row.get("n_bank")),
            "bank_bytes": manifest.get("bank_bytes", geometry_row.get("bank_bytes")),
            "bank_file_bytes": manifest.get(
                "bank_file_bytes", geometry_row.get("bank_file_bytes")
            ),
            "index_bytes": manifest.get("index_bytes", geometry_row.get("index_bytes")),
            "index_file_bytes": manifest.get(
                "index_file_bytes", geometry_row.get("index_file_bytes")
            ),
            "sample_timings": sample_own_timings,
            "evaluation_timings": eval_own_timings,
            "timings": merged_timings,
            "wall_seconds": _finite(manifest.get("wall_seconds")),
            "worker": manifest.get("worker"),
            "job_tag": manifest.get("job_tag"),
        }
        rows.append(_enrich_image_row(row, dataset, split))
        if status == "not_evaluable":
            not_evaluable.append(
                _make_issue(
                    dataset,
                    "not_evaluable_sample",
                    stage="sample",
                    run_id=run_id,
                    run_dir=sample_dir,
                    reason=str(manifest.get("reason") or "not evaluable"),
                    category="not_evaluable",
                    split=split,
                    D=dim,
                    seed=seed,
                    group=group,
                    alpha=alpha,
                    variance=variance,
                    match_mode=match_mode,
                )
            )
    return rows, issues, not_evaluable


def compute_report_paired_differences(
    rows: list[dict[str, Any]],
    *,
    dims: list[int],
    seeds: list[int],
    variances: list[float],
    match_modes: list[str],
    alphas: list[float],
    split: str,
    pairs: Iterable[tuple[str, str, str]] = PRIMARY_PAIRS,
    not_evaluable: list[dict[str, Any]] | None = None,
    dataset: str = "",
) -> list[dict[str, Any]]:
    """Compute per-seed paired differences (left minus right) for image rows."""
    split_key = str(split)
    index: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in sorted(
        rows,
        key=lambda item: (
            0 if item.get("source") == "full" else 1,
            str(item.get("sample_run_dir") or ""),
            str(item.get("sample_run_id") or ""),
        ),
    ):
        index.setdefault(_row_identity(row, default_split=split_key), row)
    skipped_lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
    for entry in not_evaluable or []:
        entry_split = str(entry.get("split") or "")
        if entry_split != split_key:
            continue
        group = str(entry.get("group") or "")
        key = (
            split_key,
            int(entry.get("D", -1)),
            int(entry.get("seed", -1)),
            round(float(entry.get("variance") or 0.0), 12),
            str(entry.get("match_mode") or ""),
            group,
            _alpha_key(group, entry.get("alpha")),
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
            split_key,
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
            return row, skip
        for candidate, entry in skipped_lookup.items():
            if (
                candidate[1] == key[1]
                and candidate[2] == key[2]
                and candidate[3] == key[3]
                and candidate[5] == key[5]
                and candidate[6] == key[6]
                and (not key[4] or not candidate[4] or candidate[4] == key[4])
            ):
                return row, entry
        return row, None

    differences: list[dict[str, Any]] = []
    positives = [float(value) for value in variances if float(value) > 0.0]
    pair_specs = list(pairs)
    pair_names = {name for name, _, _ in pair_specs}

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
                    "sample_run_dir": None if skip is None else skip.get("path"),
                    "evaluation_run_id": None,
                    "evaluation_status": "not_evaluable"
                    if skip is not None
                    else "missing",
                    "evaluation_run_dir": None,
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
                "sample_run_dir": row.get("sample_run_dir"),
                "evaluation_run_id": row.get("evaluation_run_id"),
                "evaluation_status": row.get("evaluation_status"),
                "evaluation_run_dir": row.get("evaluation_run_dir"),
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
            for metric in METRIC_FIELDS:
                left_value = _finite(left_row.get(metric))
                right_value = _finite(right_row.get(metric))
                if left_value is None or right_value is None:
                    diff[metric] = None
                    status = "incomplete"
                    reasons.append(f"missing metric {metric}")
                else:
                    diff[metric] = float(left_value - right_value)
        else:
            for metric in METRIC_FIELDS:
                diff[metric] = None
        entry = {
            "dataset": dataset,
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
        entry["primary"] = (
            pair in ("B-A", "C-B", "C-A", "D-B")
            or (
                pair in ("E-F", "E-D", "F-C", "F-B")
                and alpha is not None
                and float(alpha) == 1.0
            )
            or (
                pair in ("F-pca_B", "E-pca_D")
                and alpha is not None
                and float(alpha) == 1.0
            )
        )
        differences.append(entry)

    for dim in dims:
        for seed in seeds:
            for variance in positives:
                for pair, left_group, right_group in (
                    ("B-A", "B", "A"),
                    ("C-B", "C", "B"),
                    ("C-A", "C", "A"),
                ):
                    if pair in pair_names:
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
                        if pair in pair_names:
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
                    if "D-B" in pair_names:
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
                            if pair in pair_names:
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
                if "pca_B-B" in pair_names:
                    _record(
                        dim=dim,
                        seed=seed,
                        variance=variance,
                        match_mode=None,
                        pair="pca_B-B",
                        left_group="pca_B",
                        right_group="B",
                        alpha=None,
                    )
                for alpha in alphas:
                    if "F-pca_B" in pair_names:
                        _record(
                            dim=dim,
                            seed=seed,
                            variance=variance,
                            match_mode=None,
                            pair="F-pca_B",
                            left_group="F",
                            right_group="pca_B",
                            alpha=float(alpha),
                        )
                for match_mode in match_modes:
                    if "pca_D-D" in pair_names:
                        _record(
                            dim=dim,
                            seed=seed,
                            variance=variance,
                            match_mode=match_mode,
                            pair="pca_D-D",
                            left_group="pca_D",
                            right_group="D",
                            alpha=None,
                        )
                    for alpha in alphas:
                        if "E-pca_D" in pair_names:
                            _record(
                                dim=dim,
                                seed=seed,
                                variance=variance,
                                match_mode=match_mode,
                                pair="E-pca_D",
                                left_group="E",
                                right_group="pca_D",
                                alpha=float(alpha),
                            )
    differences.sort(
        key=lambda entry: (
            entry["D"],
            entry["seed"],
            entry["variance"],
            str(entry.get("match_mode") or ""),
            entry["pair"],
            -1.0 if entry.get("alpha") is None else float(entry["alpha"]),
        )
    )
    return differences


def aggregate_report_paired_differences(
    differences: list[dict[str, Any]], *, split: str
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for entry in differences:
        key = (
            entry.get("dataset", ""),
            int(entry["D"]),
            round(float(entry["variance"]), 12),
            str(entry.get("match_mode") or ""),
            str(entry["pair"]),
            -1.0 if entry.get("alpha") is None else float(entry["alpha"]),
        )
        grouped[key].append(entry)
    aggregates: list[dict[str, Any]] = []
    for key in sorted(grouped):
        dataset, dim, variance, match_mode, pair, alpha = key
        entries = sorted(grouped[key], key=lambda entry: int(entry["seed"]))
        metrics_doc: dict[str, dict[str, Any]] = {}
        for metric in METRIC_FIELDS:
            values: list[float] = []
            by_seed: list[dict[str, Any]] = []
            for entry in entries:
                value = (
                    _finite(entry.get(f"diff_{metric}"))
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
                "dataset": dataset,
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


def _flatten_paired_entry(
    entry: dict[str, Any], *, aggregate: bool = False
) -> dict[str, Any]:
    if aggregate:
        out = {
            "dataset": entry.get("dataset"),
            "split": entry.get("split"),
            "D": entry.get("D"),
            "variance": entry.get("variance"),
            "match_mode": entry.get("match_mode"),
            "pair": entry.get("pair"),
            "alpha": entry.get("alpha"),
            "n_seeds": entry.get("n_seeds"),
            "seeds": ",".join(str(seed) for seed in entry.get("seeds", [])),
        }
        for metric in METRIC_FIELDS:
            doc = (entry.get("metrics") or {}).get(metric, {})
            out[f"mean_diff_{metric}"] = _finite(doc.get("mean"))
            out[f"sd_diff_{metric}"] = _finite(doc.get("sd"))
        return out
    left = entry.get("left") or {}
    right = entry.get("right") or {}
    out = {
        "dataset": entry.get("dataset"),
        "split": entry.get("split"),
        "D": entry.get("D"),
        "seed": entry.get("seed"),
        "variance": entry.get("variance"),
        "match_mode": entry.get("match_mode"),
        "pair": entry.get("pair"),
        "group_left": entry.get("group_left"),
        "group_right": entry.get("group_right"),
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
    for metric in METRIC_FIELDS:
        out[f"diff_{metric}"] = _finite(entry.get(f"diff_{metric}"))
    return out


def _flatten_alpha_row(row: dict[str, Any]) -> dict[str, Any]:
    metrics = row.get("metrics") or {}

    def _mean(name: str) -> float | None:
        return _finite((metrics.get(name) or {}).get("mean"))

    def _sd(name: str) -> float | None:
        return _finite((metrics.get(name) or {}).get("sd"))

    return {
        "dataset": row.get("dataset"),
        "split": row.get("split"),
        "D": row.get("D"),
        "variance": row.get("variance"),
        "match_mode": row.get("match_mode"),
        "group": row.get("group"),
        "alpha": row.get("alpha"),
        "n_seeds": row.get("n_seeds"),
        "seeds": ",".join(str(seed) for seed in row.get("seeds", [])),
        "mean_fid": _mean("frechet_distance"),
        "sd_fid": _sd("frechet_distance"),
        "mean_precision": _mean("precision"),
        "sd_precision": _sd("precision"),
        "mean_recall": _mean("recall"),
        "sd_recall": _sd("recall"),
        "mean_coverage": _mean("coverage"),
        "sd_coverage": _sd("coverage"),
        "mean_reconstruction_fid": _mean("reconstruction_frechet_distance"),
        "sd_reconstruction_fid": _sd("reconstruction_frechet_distance"),
        "mean_fallback_fraction": _mean("fallback_fraction"),
    }


def _flatten_variance_scan_row(row: dict[str, Any]) -> dict[str, Any]:
    flat = _flatten_alpha_row(row)
    return {column: flat.get(column) for column in _VARIANCE_SCAN_COLUMNS}


def _summarize_resources(
    resources: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in resources:
        key = (
            row.get("dataset"),
            row.get("split"),
            row.get("D"),
            row.get("seed"),
            row.get("stage"),
        )
        grouped[key].append(row)
    summary: list[dict[str, Any]] = []
    for key in sorted(
        grouped,
        key=lambda item: (
            str(item[0] or ""),
            str(item[1] or ""),
            -1 if item[2] is None else int(item[2]),
            -1 if item[3] is None else int(item[3]),
            str(item[4] or ""),
        ),
    ):
        dataset, split, dim, seed, stage = key
        items = grouped[key]
        walls = [
            float(row["wall_seconds"])
            for row in items
            if _finite(row.get("wall_seconds")) is not None
        ]
        summary.append(
            {
                "dataset": dataset,
                "split": split,
                "D": dim,
                "seed": seed,
                "stage": stage,
                "runs": len(items),
                "total_wall_seconds": float(sum(walls)) if walls else None,
                "mean_wall_seconds": float(np.mean(walls)) if walls else None,
                "max_wall_seconds": float(max(walls)) if walls else None,
            }
        )
    return summary


def _retrieval_storage_summary(
    rows: list[dict[str, Any]],
    geometry_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    geometry_by_pair = {
        (int(row["D"]), int(row["seed"])): row
        for row in geometry_rows
        if row.get("selected")
    }
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                row.get("dataset"),
                int(row["D"]),
                int(row["seed"]),
                str(row.get("group") or ""),
            )
        ].append(row)
    out: list[dict[str, Any]] = []
    for key in sorted(grouped):
        dataset, dim, seed, group = key
        items = grouped[key]

        def _mean(field: str, _items: list[dict[str, Any]] = items) -> float | None:
            values: list[float] = []
            for item in _items:
                value = _finite(item.get(field))
                if value is not None:
                    values.append(value)
            return float(np.mean(values)) if values else None

        geometry = geometry_by_pair.get((dim, seed), {})
        out.append(
            {
                "dataset": dataset,
                "D": dim,
                "seed": seed,
                "group": group,
                "n_runs": len(items),
                "sample_pipeline_s_mean": _mean("sample_sampling_pipeline_s"),
                "sample_e2e_s_mean": _mean("sample_e2e_s"),
                "retrieval_s_mean": _mean("sample_retrieval_s"),
                "local_pca_s_mean": _mean("sample_local_pca_s"),
                "gradient_s_mean": _mean("sample_gradient_s"),
                "decode_s_mean": _mean("sample_decode_s"),
                "n_bank": geometry.get("n_bank"),
                "bank_bytes": geometry.get("bank_bytes"),
                "bank_file_bytes": geometry.get("bank_file_bytes"),
                "index_bytes": geometry.get("index_bytes"),
                "index_file_bytes": geometry.get("index_file_bytes"),
                "retrieval_ms_per_query_mean": geometry.get(
                    "retrieval_ms_per_query_mean"
                ),
                "local_pca_ms_per_query_mean": geometry.get(
                    "local_pca_ms_per_query_mean"
                ),
            }
        )
    return out


def _collect_row_images(
    rows: list[dict[str, Any]],
    geometry_rows: list[dict[str, Any]],
    dataset: str,
) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        sample_dir = Path(str(row.get("sample_run_dir") or ""))
        if not sample_dir.is_dir():
            continue
        for filename, role in (
            ("reconstruction_samples.png", "reconstruction_samples"),
            ("generated_samples.png", "generated_samples"),
            ("paired_samples.png", "paired_samples"),
        ):
            source = sample_dir / filename
            if not source.is_file() or str(source) in seen:
                continue
            seen.add(str(source))
            images.append(
                {
                    "dataset": dataset,
                    "split": row.get("split"),
                    "role": role,
                    "source_path": str(source),
                    "run_id": row.get("sample_run_id"),
                    "evaluation_run_id": row.get("evaluation_run_id"),
                    "D": row.get("D"),
                    "seed": row.get("seed"),
                    "variance": row.get("variance"),
                    "match_mode": row.get("match_mode"),
                    "group": row.get("group"),
                    "alpha": row.get("alpha"),
                }
            )
    for geometry in geometry_rows:
        source = Path(str(geometry.get("run_dir") or "")) / "examples.png"
        if not source.is_file() or str(source) in seen:
            continue
        seen.add(str(source))
        images.append(
            {
                "dataset": dataset,
                "split": "val",
                "role": "geometry_examples",
                "source_path": str(source),
                "run_id": geometry.get("geometry_id"),
                "evaluation_run_id": None,
                "D": geometry.get("D"),
                "seed": geometry.get("seed"),
                "variance": None,
                "match_mode": None,
                "group": None,
                "alpha": None,
            }
        )
    return images


def _normalize_full_anomalies(
    dataset: str,
    split: str,
    full: dict[str, Any],
    *,
    output_root: Path | None = None,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for entry in full.get("anomalies", []):
        issue = dict(entry)
        issue["dataset"] = dataset
        issue["split"] = split
        problems = entry.get("problems")
        if isinstance(problems, list):
            for problem in problems:
                if isinstance(problem, dict) and problem.get("path"):
                    issue["path"] = str(problem["path"])
                    break
        issue.setdefault("category", None)
        if issue["category"] is None:
            kind_text = str(issue.get("kind") or "")
            if kind_text.startswith("missing_"):
                issue["category"] = "missing"
            elif kind_text.startswith("failed_"):
                issue["category"] = "failed"
            else:
                issue["category"] = "invalid"
        issues.append(issue)
    for entry in full.get("not_evaluable", []):
        expected_path = entry.get("path") or entry.get("run_dir")
        if not expected_path and output_root is not None:
            dim_value = entry.get("D")
            seed_value = entry.get("seed")
            if dim_value is not None and seed_value is not None:
                expected_path = (
                    Path(output_root)
                    / "samples"
                    / dataset
                    / f"D_{int(dim_value)}"
                    / f"seed_{int(seed_value)}"
                )
            else:
                expected_path = Path(output_root)
        issue = _make_issue(
            dataset,
            f"not_evaluable_{entry.get('kind', 'entry')}",
            stage=str(entry.get("stage") or ""),
            run_id=str(entry.get("run_id") or entry.get("geometry_id") or ""),
            run_dir=expected_path,
            path=expected_path,
            reason=str(entry.get("reason") or "not evaluable"),
            category="not_evaluable",
            split=split,
            D=entry.get("D"),
            seed=entry.get("seed"),
            group=entry.get("group"),
            alpha=entry.get("alpha"),
            variance=entry.get("variance"),
            match_mode=entry.get("match_mode"),
        )
        issues.append(issue)
    return issues


_REQUIRED_SYNTHETIC_SUITES: tuple[str, ...] = ("sphere", "swiss_roll")


def _paired_index(
    differences: list[dict[str, Any]],
) -> dict[tuple[Any, ...], dict[str, Any]]:
    index: dict[tuple[Any, ...], dict[str, Any]] = {}
    for entry in differences:
        key = (
            int(entry["D"]),
            int(entry["seed"]),
            round(float(entry["variance"]), 12),
            str(entry.get("match_mode") or ""),
            str(entry["pair"]),
            None if entry.get("alpha") is None else round(float(entry["alpha"]), 12),
        )
        index.setdefault(key, entry)
    return index


def _lookup_paired(
    index: dict[tuple[Any, ...], dict[str, Any]],
    *,
    pair: str,
    dim: int,
    seed: int,
    variance: float,
    match_mode: str | None,
    alpha: float | None,
) -> dict[str, Any] | None:
    key = (
        int(dim),
        int(seed),
        round(float(variance), 12),
        str(match_mode or ""),
        str(pair),
        None if alpha is None else round(float(alpha), 12),
    )
    return index.get(key)


def _collect_pair_entries(
    index: dict[tuple[Any, ...], dict[str, Any]],
    *,
    pair: str,
    dims: Sequence[int],
    seeds: Sequence[int],
    variances: Sequence[float],
    match_mode: str | None,
    alpha: float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entries: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for dim in dims:
        for seed in seeds:
            for variance in variances:
                entry = _lookup_paired(
                    index,
                    pair=pair,
                    dim=int(dim),
                    seed=int(seed),
                    variance=float(variance),
                    match_mode=match_mode,
                    alpha=alpha,
                )
                if (
                    entry is None
                    or entry.get("status") != "ok"
                    or _finite(entry.get("diff_frechet_distance")) is None
                    or _finite(entry.get("diff_recall")) is None
                ):
                    missing.append(
                        {
                            "D": int(dim),
                            "seed": int(seed),
                            "variance": float(variance),
                            "match_mode": match_mode,
                            "pair": pair,
                            "alpha": alpha,
                            "status": None if entry is None else entry.get("status"),
                            "reason": None if entry is None else entry.get("reason"),
                        }
                    )
                else:
                    entries.append(entry)
    return entries, missing


def _mean_sd(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(array))
    sd = float(np.std(array, ddof=1)) if len(values) > 1 else 0.0
    return mean, sd


def _effect_label(fid_mean: float | None, recall_mean: float | None) -> str:
    if fid_mean is None:
        return "incomplete"
    if fid_mean < -FID_EPS:
        if recall_mean is not None and recall_mean < -RECALL_EPS:
            return "tradeoff"
        return "positive"
    if fid_mean > FID_EPS:
        return "negative"
    return "null"


def _summarize_pair_entries(entries: list[dict[str, Any]]) -> dict[str, Any]:
    fid_values = [
        value
        for value in (_finite(entry.get("diff_frechet_distance")) for entry in entries)
        if value is not None
    ]
    recall_values = [
        value
        for value in (_finite(entry.get("diff_recall")) for entry in entries)
        if value is not None
    ]
    precision_values = [
        value
        for value in (_finite(entry.get("diff_precision")) for entry in entries)
        if value is not None
    ]
    fid_mean, fid_sd = _mean_sd(fid_values)
    recall_mean, recall_sd = _mean_sd(recall_values)
    precision_mean, precision_sd = _mean_sd(precision_values)
    return {
        "n": len(entries),
        "fid_mean": fid_mean,
        "fid_sd": fid_sd,
        "recall_mean": recall_mean,
        "recall_sd": recall_sd,
        "precision_mean": precision_mean,
        "precision_sd": precision_sd,
        "effect": _effect_label(fid_mean, recall_mean),
        "by_seed": sorted(
            {
                int(entry["seed"]): {
                    "fid": _finite(entry.get("diff_frechet_distance")),
                    "precision": _finite(entry.get("diff_precision")),
                    "recall": _finite(entry.get("diff_recall")),
                }
                for entry in entries
            }.items()
        ),
    }


def _paired_run_ids(entries: list[dict[str, Any]]) -> list[str]:
    ids: set[str] = set()
    for entry in entries:
        for side in ("left", "right"):
            block = entry.get(side)
            if not isinstance(block, dict):
                continue
            for key in ("sample_run_id", "evaluation_run_id"):
                value = block.get(key)
                if value:
                    ids.add(str(value))
            for key in ("sample_run_dir", "evaluation_run_dir"):
                value = block.get(key)
                if value:
                    ids.add(str(value))
    return sorted(ids)


def _protocol_primary_alpha(alphas: Sequence[float]) -> float:
    values = [float(value) for value in alphas]
    if any(abs(value - 1.0) <= 1e-12 for value in values):
        return 1.0
    return max(values) if values else 1.0


def _synthetic_mode_evidence(
    synthetic: dict[str, Any], comparison: str
) -> dict[str, Any]:
    selected = synthetic.get("selected")
    selected = selected if isinstance(selected, dict) else {}
    runs = {
        (str(row.get("suite")), str(row.get("run_id"))): row
        for row in synthetic.get("runs", [])
    }
    comparison_rows = synthetic.get("inflation_comparison", [])
    suite_results: dict[str, Any] = {}
    for suite in _REQUIRED_SYNTHETIC_SUITES:
        run_id = selected.get(suite)
        if not run_id:
            suite_results[suite] = {
                "status": "insufficient",
                "reason": f"missing successful {suite} diagnostics run",
                "run_id": None,
            }
            continue
        run_row = runs.get((suite, str(run_id)))
        if run_row is None or not run_row.get("ok"):
            suite_results[suite] = {
                "status": "insufficient",
                "reason": f"{suite} diagnostics JSON missing/corrupt (run_id={run_id})",
                "run_id": str(run_id),
            }
            continue
        row = next(
            (
                item
                for item in comparison_rows
                if str(item.get("suite")) == suite
                and str(item.get("run_id")) == str(run_id)
                and str(item.get("comparison")) == comparison
            ),
            None,
        )
        if row is None:
            suite_results[suite] = {
                "status": "insufficient",
                "reason": f"missing {comparison} row for {suite} run_id={run_id}",
                "run_id": str(run_id),
            }
            continue
        if row.get("analytic_geometry_ok") is not True:
            suite_results[suite] = {
                "status": "insufficient",
                "reason": f"analytic geometry check not ok for {suite} run_id={run_id}",
                "run_id": str(run_id),
                "run_dir": row.get("run_dir"),
            }
            continue
        if row.get("within_expected_tolerance") is not True:
            suite_results[suite] = {
                "status": "insufficient",
                "reason": (
                    f"energy/variance control within_expected_tolerance is not true "
                    f"for {suite} {comparison}"
                ),
                "run_id": str(run_id),
                "run_dir": row.get("run_dir"),
            }
            continue
        iid_fraction = _finite(row.get("empirical_tangent_fraction_iid"))
        nid_fraction = _finite(row.get("empirical_tangent_fraction_nid"))
        iid_energy = _finite(row.get("empirical_tangent_energy_iid"))
        nid_energy = _finite(row.get("empirical_tangent_energy_nid"))
        if iid_fraction is None or nid_fraction is None:
            suite_results[suite] = {
                "status": "insufficient",
                "reason": f"missing tangent perturbation values for {suite}",
                "run_id": str(run_id),
                "run_dir": row.get("run_dir"),
            }
            continue
        tangent_reduced = iid_fraction > 0.01 and nid_fraction < 0.1 * iid_fraction
        suite_results[suite] = {
            "status": "supports" if tangent_reduced else "contradicts",
            "reason": (
                "NID tangent fraction at least 10x lower than IID"
                if tangent_reduced
                else "NID tangent fraction was not at least 10x lower than IID"
            ),
            "run_id": str(run_id),
            "run_dir": row.get("run_dir"),
            "iid_tangent_fraction": iid_fraction,
            "nid_tangent_fraction": nid_fraction,
            "iid_tangent_energy": iid_energy,
            "nid_tangent_energy": nid_energy,
            "within_expected_tolerance": True,
        }
    statuses = [item.get("status") for item in suite_results.values()]
    if any(status == "insufficient" for status in statuses):
        verdict = "证据不足"
        reason = "missing or invalid synthetic manifold evidence"
    elif all(status == "supports" for status in statuses):
        verdict = "支持"
        reason = "sphere and Swiss Roll analytic tangent perturbation reduced under NID"
    else:
        verdict = "不支持"
        reason = "analytic tangent perturbation was not reduced on all required suites"
    run_ids = sorted(
        {
            str(item.get("run_id"))
            for item in suite_results.values()
            if item.get("run_id")
        }
    )
    return {
        "verdict": verdict,
        "reason": reason,
        "suites": suite_results,
        "run_ids": run_ids,
    }


def _image_h3_mode(
    paired_index: dict[tuple[Any, ...], dict[str, Any]],
    *,
    protocol: dict[str, Any],
    match_mode: str,
    primary_alpha: float,
) -> dict[str, Any]:
    dims = protocol["dims"]
    seeds = protocol["seeds"]
    positives = [float(v) for v in protocol["variances"] if float(v) > 0.0]
    if not dims or not seeds or not positives:
        return {
            "verdict": "证据不足",
            "reason": "missing protocol dimensions/seeds/positive variances",
            "contrasts": {},
            "run_ids": [],
        }
    db_entries, db_missing = _collect_pair_entries(
        paired_index,
        pair="D-B",
        dims=dims,
        seeds=seeds,
        variances=positives,
        match_mode=match_mode,
        alpha=None,
    )
    ef_entries, ef_missing = _collect_pair_entries(
        paired_index,
        pair="E-F",
        dims=dims,
        seeds=seeds,
        variances=positives,
        match_mode=match_mode,
        alpha=primary_alpha,
    )
    db_summary = (
        _summarize_pair_entries(db_entries)
        if db_entries
        else {
            "effect": "incomplete",
            "n": 0,
        }
    )
    ef_summary = (
        _summarize_pair_entries(ef_entries)
        if ef_entries
        else {
            "effect": "incomplete",
            "n": 0,
        }
    )
    if db_missing or ef_missing:
        verdict = "证据不足"
        reason = (
            f"D-B incomplete ({len(db_missing)} missing) or "
            f"E-F incomplete ({len(ef_missing)} missing)"
        )
    elif db_summary["effect"] == "positive" and ef_summary["effect"] == "positive":
        verdict = "支持"
        reason = (
            "both D-B and E-F lower FID without recall loss "
            f"(alpha={format_float(primary_alpha)})"
        )
    else:
        verdict = "不支持"
        reason = f"D-B effect={db_summary['effect']}, E-F effect={ef_summary['effect']}"
    run_ids = _paired_run_ids(db_entries + ef_entries)
    return {
        "verdict": verdict,
        "reason": reason,
        "contrasts": {
            "D-B": {**db_summary, "missing": db_missing},
            "E-F": {**ef_summary, "missing": ef_missing},
        },
        "run_ids": run_ids,
        "alpha": primary_alpha,
        "match_mode": match_mode,
    }


def _evaluate_h3(
    paired_index: dict[tuple[Any, ...], dict[str, Any]],
    *,
    protocol: dict[str, Any],
    synthetic: dict[str, Any],
    primary_alpha: float,
) -> dict[str, Any]:
    mode_map = {
        "matched_energy": "same_energy",
        "matched_variance": "same_variance",
    }
    modes_detail: dict[str, Any] = {}
    run_ids: set[str] = set()
    for match_mode in ("matched_energy", "matched_variance"):
        comparison = mode_map[match_mode]
        synthetic_evidence = _synthetic_mode_evidence(synthetic, comparison)
        image_evidence = _image_h3_mode(
            paired_index,
            protocol=protocol,
            match_mode=match_mode,
            primary_alpha=primary_alpha,
        )
        if (
            synthetic_evidence["verdict"] == "证据不足"
            or image_evidence["verdict"] == "证据不足"
        ):
            verdict = "证据不足"
        elif (
            synthetic_evidence["verdict"] == "支持"
            and image_evidence["verdict"] == "支持"
        ):
            verdict = "支持"
        else:
            verdict = "不支持"
        modes_detail[match_mode] = {
            "verdict": verdict,
            "synthetic": synthetic_evidence,
            "image": image_evidence,
            "same_energy_control": comparison == "same_energy",
        }
        run_ids.update(synthetic_evidence.get("run_ids", []))
        run_ids.update(image_evidence.get("run_ids", []))
    primary_mode = "matched_energy"
    primary = modes_detail[primary_mode]
    return {
        "verdict": primary["verdict"],
        "basis": (
            f"primary same-energy (matched_energy): {primary['verdict']} "
            f"[synthetic={primary['synthetic']['verdict']}, "
            f"image={primary['image']['verdict']}]; "
            f"same-variance control (matched_variance): "
            f"{modes_detail['matched_variance']['verdict']} "
            f"[synthetic={modes_detail['matched_variance']['synthetic']['verdict']}, "
            f"image={modes_detail['matched_variance']['image']['verdict']}]. "
            f"{primary['synthetic']['reason']}; {primary['image']['reason']}"
        ),
        "details": {
            "primary_mode": primary_mode,
            "modes": modes_detail,
            "mode_map": mode_map,
        },
        "run_ids": sorted(run_ids),
    }


def _evaluate_h4_mode(
    paired_index: dict[tuple[Any, ...], dict[str, Any]],
    *,
    protocol: dict[str, Any],
    match_mode: str,
    primary_alpha: float,
) -> dict[str, Any]:
    dims = protocol["dims"]
    seeds = protocol["seeds"]
    positives = [float(v) for v in protocol["variances"] if float(v) > 0.0]
    contrasts: dict[str, Any] = {}
    run_ids: set[str] = set()
    specs = (
        ("F-C", "F-C", None),
        ("F-B", "F-B", None),
        ("E-D", "E-D", match_mode),
        ("F-pca_B", "F-pca_B", None),
        ("E-pca_D", "E-pca_D", match_mode),
    )
    for label, pair, mode in specs:
        entries, missing = _collect_pair_entries(
            paired_index,
            pair=pair,
            dims=dims,
            seeds=seeds,
            variances=positives,
            match_mode=mode,
            alpha=primary_alpha,
        )
        matched: list[dict[str, Any]] = []
        for entry in entries:
            precision_diff = _finite(entry.get("diff_precision"))
            recall_diff = _finite(entry.get("diff_recall"))
            if precision_diff is None or recall_diff is None:
                continue
            if abs(precision_diff) <= NEAR_PRECISION_TOLERANCE + 1e-12:
                matched.append(entry)
        matched_pairs = [
            {
                "D": int(entry["D"]),
                "seed": int(entry["seed"]),
                "variance": float(entry["variance"]),
                "diff_precision": _finite(entry.get("diff_precision")),
                "diff_recall": _finite(entry.get("diff_recall")),
                "diff_fid": _finite(entry.get("diff_frechet_distance")),
            }
            for entry in matched
        ]
        matched_recall_values = [
            value
            for value in (_finite(item.get("diff_recall")) for item in matched)
            if value is not None
        ]
        matched_precision_values = [
            value
            for value in (_finite(item.get("diff_precision")) for item in matched)
            if value is not None
        ]
        matched_fid_values = [
            value
            for value in (
                _finite(item.get("diff_frechet_distance")) for item in matched
            )
            if value is not None
        ]
        recall_mean, recall_sd = _mean_sd(matched_recall_values)
        precision_mean, precision_sd = _mean_sd(matched_precision_values)
        fid_mean, fid_sd = _mean_sd(matched_fid_values)
        contrast_status = "complete" if not missing else "incomplete"
        if missing:
            verdict = "证据不足"
            reason = f"incomplete paired evidence ({len(missing)} missing)"
        elif not matched:
            verdict = "不支持"
            reason = (
                "no precision-matched pairs within tolerance "
                f"|diff_precision| <= {NEAR_PRECISION_TOLERANCE}"
            )
        elif recall_mean is not None and recall_mean > RECALL_EPS:
            verdict = "支持"
            reason = (
                f"mean recall difference {recall_mean:.6g} at near-equal "
                f"precision (|diff_precision|<= {NEAR_PRECISION_TOLERANCE})"
            )
        else:
            verdict = "不支持"
            reason = (
                f"mean recall difference {recall_mean if recall_mean is not None else 'NA'} "
                "does not show coverage retention at near-equal precision"
            )
        tradeoff = bool(
            fid_mean is not None
            and recall_mean is not None
            and fid_mean < -FID_EPS
            and recall_mean < -RECALL_EPS
        )
        contrasts[label] = {
            "pair": pair,
            "match_mode": mode,
            "alpha": primary_alpha,
            "status": contrast_status,
            "verdict": verdict,
            "reason": reason,
            "n_complete": len(entries),
            "n_matched": len(matched),
            "matched_pairs": matched_pairs,
            "precision_mean": precision_mean,
            "precision_sd": precision_sd,
            "recall_mean": recall_mean,
            "recall_sd": recall_sd,
            "fid_mean": fid_mean,
            "fid_sd": fid_sd,
            "tradeoff": tradeoff,
            "missing": missing,
        }
        run_ids.update(_paired_run_ids(entries))
    if any(item["verdict"] == "证据不足" for item in contrasts.values()):
        verdict = "证据不足"
        basis = "one or more required contrasts have incomplete paired evidence"
    elif all(item["verdict"] == "支持" for item in contrasts.values()):
        verdict = "支持"
        basis = (
            "all F-C, E-D, F-B, F-pca_B and E-pca_D contrasts show coverage "
            "retention on precision-matched pairs (|diff_precision|<= "
            f"{NEAR_PRECISION_TOLERANCE})"
        )
    else:
        verdict = "不支持"
        failed = [
            label for label, item in contrasts.items() if item["verdict"] != "支持"
        ]
        basis = (
            f"coverage retention at near-equal precision was not supported for "
            f"contrasts {failed} (precision tolerance {NEAR_PRECISION_TOLERANCE}); "
            "see per-contrast precision coverage tradeoff details"
        )
    return {
        "verdict": verdict,
        "basis": basis,
        "contrasts": contrasts,
        "run_ids": sorted(run_ids),
        "match_mode": match_mode,
    }


def _evaluate_h4(
    paired_index: dict[tuple[Any, ...], dict[str, Any]],
    *,
    protocol: dict[str, Any],
    primary_alpha: float,
) -> dict[str, Any]:
    modes_detail: dict[str, Any] = {}
    run_ids: set[str] = set()
    match_modes = list(protocol.get("match_modes") or [])
    for match_mode in match_modes:
        detail = _evaluate_h4_mode(
            paired_index,
            protocol=protocol,
            match_mode=match_mode,
            primary_alpha=primary_alpha,
        )
        modes_detail[match_mode] = detail
        run_ids.update(detail.get("run_ids", []))
    primary_mode = (
        "matched_energy"
        if "matched_energy" in match_modes
        else (match_modes[0] if match_modes else "matched_energy")
    )
    if primary_mode not in modes_detail:
        primary_detail = {
            "verdict": "证据不足",
            "basis": "primary match mode not present in protocol",
            "contrasts": {},
            "run_ids": [],
        }
    else:
        primary_detail = modes_detail[primary_mode]
    control_summary = {
        mode: detail["verdict"]
        for mode, detail in modes_detail.items()
        if mode != primary_mode
    }
    basis = primary_detail["basis"]
    if control_summary:
        basis += "; other match modes: " + ", ".join(
            f"{mode}={verdict}" for mode, verdict in sorted(control_summary.items())
        )
    return {
        "verdict": primary_detail["verdict"],
        "basis": basis,
        "details": {
            "primary_mode": primary_mode,
            "near_precision_tolerance": NEAR_PRECISION_TOLERANCE,
            "contrasts": primary_detail.get("contrasts", {}),
            "modes": {
                mode: {
                    "verdict": detail["verdict"],
                    "basis": detail["basis"],
                    "contrasts": detail.get("contrasts", {}),
                }
                for mode, detail in modes_detail.items()
            },
        },
        "run_ids": sorted(run_ids),
    }


def _evaluate_h1(
    paired_index: dict[tuple[Any, ...], dict[str, Any]],
    *,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    dims = protocol["dims"]
    seeds = protocol["seeds"]
    positives = [float(v) for v in protocol["variances"] if float(v) > 0.0]
    if not dims or not seeds or not positives:
        return {
            "verdict": "证据不足",
            "basis": "missing protocol dimensions, seeds or positive variances",
            "details": {"by_variance": []},
            "run_ids": [],
        }
    by_variance: list[dict[str, Any]] = []
    run_ids: set[str] = set()
    complete_variants: list[dict[str, Any]] = []
    missing_any: list[dict[str, Any]] = []
    for variance in positives:
        variant: dict[str, Any] = {"variance": float(variance), "contrasts": {}}
        complete = True
        for pair in ("B-A", "C-B", "C-A"):
            entries, missing = _collect_pair_entries(
                paired_index,
                pair=pair,
                dims=dims,
                seeds=seeds,
                variances=[variance],
                match_mode=None,
                alpha=None,
            )
            run_ids.update(_paired_run_ids(entries))
            if missing:
                complete = False
                missing_any.extend(missing)
                variant["contrasts"][pair] = {
                    "status": "incomplete",
                    "verdict": "证据不足",
                    "missing": missing,
                }
                continue
            summary = _summarize_pair_entries(entries)
            summary["verdict"] = (
                "支持"
                if summary["effect"] == "positive"
                else ("证据不足" if summary["effect"] == "incomplete" else "不支持")
            )
            variant["contrasts"][pair] = summary
        variant["complete"] = complete
        by_variance.append(variant)
        if complete:
            complete_variants.append(variant)
    if not complete_variants:
        verdict = "证据不足"
        basis = (
            "no complete positive variance with all B-A, C-B and C-A contrasts "
            f"across protocol dims/seeds ({len(missing_any)} missing pairs)"
        )
    else:
        support_variants: list[float] = []
        contradiction_variants: list[float] = []
        tradeoff_variants: list[float] = []
        for variant in complete_variants:
            effects = {
                pair: variant["contrasts"][pair]["effect"]
                for pair in ("B-A", "C-B", "C-A")
            }
            if (
                effects["C-A"] == "positive"
                and effects["B-A"] in ("positive", "null")
                and effects["C-B"] in ("positive", "null")
            ):
                support_variants.append(variant["variance"])
            elif effects["C-A"] == "tradeoff":
                tradeoff_variants.append(variant["variance"])
            elif effects["C-A"] == "negative" or (
                effects["B-A"] in ("negative", "tradeoff")
                or effects["C-B"] in ("negative", "tradeoff")
            ):
                contradiction_variants.append(variant["variance"])
        variance_text = "; ".join(
            "v="
            + format_float(variant["variance"])
            + ": "
            + ", ".join(
                f"{pair} fid={variant['contrasts'][pair].get('fid_mean'):.6g}, "
                f"recall={variant['contrasts'][pair].get('recall_mean'):.6g}"
                if variant["contrasts"][pair].get("fid_mean") is not None
                else f"{pair} incomplete"
                for pair in ("B-A", "C-B", "C-A")
            )
            for variant in complete_variants
        )
        if support_variants and not contradiction_variants and not tradeoff_variants:
            verdict = "支持"
            basis = (
                "complete variance(s) "
                f"{[format_float(v) for v in support_variants]} show C-A lower FID "
                "without recall loss and neither B-A nor C-B harmful; "
                f"{variance_text}"
            )
        else:
            verdict = "不支持"
            reasons: list[str] = []
            if contradiction_variants:
                reasons.append(
                    f"contradictory complete variances {[format_float(v) for v in contradiction_variants]}"
                )
            if tradeoff_variants:
                reasons.append(
                    f"quality-coverage tradeoff variances {[format_float(v) for v in tradeoff_variants]}"
                )
            if not support_variants:
                reasons.append(
                    "no complete variance has C-A FID improvement with recall "
                    "retention and non-harmful components"
                )
            basis = "; ".join(reasons) + "; " + variance_text
    return {
        "verdict": verdict,
        "basis": basis,
        "details": {
            "complete_variances": [
                float(variant["variance"]) for variant in complete_variants
            ],
            "by_variance": by_variance,
        },
        "run_ids": sorted(run_ids),
    }


def _evaluate_h2(
    paired_index: dict[tuple[Any, ...], dict[str, Any]],
    *,
    protocol: dict[str, Any],
    geometry_dimensions: list[dict[str, Any]],
    codec_reconstruction: list[dict[str, Any]],
    split: str,
) -> dict[str, Any]:
    dims = [int(value) for value in protocol["dims"]]
    seeds = [int(value) for value in protocol["seeds"]]
    positives = [float(v) for v in protocol["variances"] if float(v) > 0.0]
    limitations = (
        "仅 3 个编码维数用于探索趋势，不能外推为完整函数关系；"
        "内在维数 d 由 TwoNN 估计，受 bootstrap 不确定度与取整规则影响，"
        "同时需结合重建质量解读。"
    )
    if len(dims) < 3 or not seeds or not positives:
        return {
            "verdict": "证据不足",
            "basis": f"fewer than 3 protocol dimensions or missing seeds/variances. {limitations}",
            "details": {
                "rounding_rule": None,
                "d_uncertainty": [],
                "reconstruction": [],
            },
            "run_ids": [],
        }
    improvements: dict[str, dict[str, Any]] = {}
    missing_any: list[dict[str, Any]] = []
    run_ids: set[str] = set()
    for dim in dims:
        entries, missing = _collect_pair_entries(
            paired_index,
            pair="C-A",
            dims=[dim],
            seeds=seeds,
            variances=positives,
            match_mode=None,
            alpha=None,
        )
        run_ids.update(_paired_run_ids(entries))
        if missing:
            missing_any.extend(missing)
            improvements[str(dim)] = {
                "status": "incomplete",
                "missing": missing,
            }
            continue
        # A FID - C FID = -(C - A) paired difference.
        values = [
            -float(_finite(entry.get("diff_frechet_distance"))) for entry in entries
        ]
        mean, sd = _mean_sd(values)
        improvements[str(dim)] = {
            "status": "ok",
            "a_minus_c_fid_mean": mean,
            "a_minus_c_fid_sd": sd,
            "n": len(values),
        }
    selected_geometry = {
        (int(row["D"]), int(row["seed"])): row
        for row in geometry_dimensions
        if row.get("selected")
    }
    geometry_details: dict[str, Any] = {}
    d_uncertainty: list[dict[str, Any]] = []
    rounding_rules: set[str] = set()
    for dim in dims:
        codim_values: list[float] = []
        d_values: list[float] = []
        for seed in seeds:
            row = selected_geometry.get((dim, seed))
            if (
                row is None
                or row.get("status") != "ok"
                or row.get("d_used") is None
                or row.get("d_est") is None
            ):
                missing_any.append(
                    {
                        "D": dim,
                        "seed": seed,
                        "source": "geometry",
                        "reason": "missing selected geometry d estimate",
                    }
                )
                continue
            codim = (float(dim) - float(row["d_used"])) / float(dim)
            codim_values.append(codim)
            d_values.append(float(row["d_est"]))
            if row.get("geometry_id"):
                run_ids.add(str(row["geometry_id"]))
            if row.get("run_dir"):
                run_ids.add(str(row["run_dir"]))
            if row.get("rounding_rule"):
                rounding_rules.add(str(row["rounding_rule"]))
            d_uncertainty.append(
                {
                    "D": dim,
                    "seed": seed,
                    "geometry_id": row.get("geometry_id"),
                    "d_est": _finite(row.get("d_est")),
                    "d_used": row.get("d_used"),
                    "rounding_rule": row.get("rounding_rule"),
                    "relative_codim": codim,
                    "twonn_bootstrap_std": _finite(row.get("twonn_bootstrap_std")),
                    "twonn_ci_low": _finite(row.get("twonn_ci_low")),
                    "twonn_ci_high": _finite(row.get("twonn_ci_high")),
                }
            )
        geometry_details[str(dim)] = {
            "relative_codim_mean": float(np.mean(codim_values))
            if codim_values
            else None,
            "d_est_mean": float(np.mean(d_values)) if d_values else None,
            "n_seeds": len(codim_values),
        }
    reconstruction_rows: list[dict[str, Any]] = []
    reconstruction_by_dim: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in codec_reconstruction:
        if int(row.get("D") or 0) not in dims or int(row.get("seed") or 0) not in seeds:
            continue
        if str(row.get("split")) != str(split):
            continue
        reconstruction_rows.append(row)
        reconstruction_by_dim[str(int(row["D"]))].append(row)
    for dim in dims:
        rows_for_dim = reconstruction_by_dim.get(str(dim), [])
        present_seeds = {
            int(row["seed"])
            for row in rows_for_dim
            if _finite(row.get("psnr_db")) is not None
            or _finite(row.get("rmse")) is not None
        }
        for seed in seeds:
            if seed not in present_seeds:
                missing_any.append(
                    {
                        "D": dim,
                        "seed": seed,
                        "source": "codec_reconstruction",
                        "reason": "missing codec reconstruction metrics",
                    }
                )
    reconstruction_summary: dict[str, Any] = {}
    for dim in dims:
        rows_for_dim = reconstruction_by_dim.get(str(dim), [])
        psnrs = [
            value
            for value in (_finite(row.get("psnr_db")) for row in rows_for_dim)
            if value is not None
        ]
        rmses = [
            value
            for value in (_finite(row.get("rmse")) for row in rows_for_dim)
            if value is not None
        ]
        reconstruction_summary[str(dim)] = {
            "psnr_db_mean": float(np.mean(psnrs)) if psnrs else None,
            "rmse_mean": float(np.mean(rmses)) if rmses else None,
            "n": len(rows_for_dim),
        }
    if missing_any:
        verdict = "证据不足"
        basis = (
            f"incomplete paired or geometry/reconstruction evidence "
            f"({len(missing_any)} missing items). {limitations}"
        )
    else:
        dim_improvement = {
            dim: improvements[str(dim)]["a_minus_c_fid_mean"] for dim in dims
        }
        dim_codim = {
            dim: geometry_details[str(dim)]["relative_codim_mean"] for dim in dims
        }
        if any(value is None for value in dim_codim.values()):
            verdict = "证据不足"
            basis = f"relative codimension unavailable. {limitations}"
        else:
            ordered = sorted(dims, key=lambda d: (dim_codim[d], d))
            unique_codim = {round(dim_codim[d], 12) for d in dims}
            if len(unique_codim) < 2:
                verdict = "证据不足"
                basis = f"relative codimension does not distinguish dimensions. {limitations}"
            elif any(dim_improvement[d] <= FID_EPS for d in dims):
                verdict = "不支持"
                basis = (
                    "A FID - C FID is not positive for every dimension: "
                    + ", ".join(f"D={d}: {dim_improvement[d]:.6g}" for d in dims)
                    + f". {limitations}"
                )
            else:
                strictly_increasing = all(
                    dim_improvement[ordered[i]]
                    < dim_improvement[ordered[i + 1]] - FID_EPS
                    for i in range(len(ordered) - 1)
                    if dim_codim[ordered[i]] < dim_codim[ordered[i + 1]] - 1e-12
                )
                strictly_decreasing = all(
                    dim_improvement[ordered[i]]
                    > dim_improvement[ordered[i + 1]] + FID_EPS
                    for i in range(len(ordered) - 1)
                    if dim_codim[ordered[i]] < dim_codim[ordered[i + 1]] - 1e-12
                )
                if strictly_increasing:
                    verdict = "支持"
                    basis = (
                        "within-dimension A FID - C FID increases monotonically "
                        "with relative codimension (D-d_used)/D across "
                        + ", ".join(
                            f"D={d} (codim={dim_codim[d]:.6g}, improvement={dim_improvement[d]:.6g})"
                            for d in ordered
                        )
                        + f"; rounding={sorted(rounding_rules)}. {limitations}"
                    )
                elif strictly_decreasing:
                    verdict = "不支持"
                    basis = (
                        "within-dimension A FID - C FID decreases with relative "
                        "codimension across "
                        + ", ".join(
                            f"D={d} (codim={dim_codim[d]:.6g}, improvement={dim_improvement[d]:.6g})"
                            for d in ordered
                        )
                        + f". {limitations}"
                    )
                else:
                    verdict = "不支持"
                    basis = (
                        "within-dimension A FID - C FID is not monotonic with "
                        "relative codimension across "
                        + ", ".join(
                            f"D={d} (codim={dim_codim[d]:.6g}, improvement={dim_improvement[d]:.6g})"
                            for d in ordered
                        )
                        + f". {limitations}"
                    )
    return {
        "verdict": verdict,
        "basis": basis,
        "details": {
            "improvements": improvements,
            "relative_codim": geometry_details,
            "rounding_rule": sorted(rounding_rules),
            "d_uncertainty": sorted(
                d_uncertainty,
                key=lambda item: (int(item["D"]), int(item["seed"])),
            ),
            "reconstruction": [
                {
                    "D": int(dim),
                    **reconstruction_summary[str(dim)],
                }
                for dim in dims
            ],
            "reconstruction_rows": reconstruction_rows,
            "limitations": limitations,
        },
        "run_ids": sorted(run_ids),
    }


def evaluate_dataset_hypotheses(
    dataset_report: dict[str, Any],
    synthetic: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate H1-H4 for each split of a dataset report."""
    protocol = dataset_report.get("protocol") or {}
    alphas = [float(value) for value in protocol.get("alphas", [])]
    primary_alpha = _protocol_primary_alpha(alphas)
    synthetic_payload = synthetic if isinstance(synthetic, dict) else {}
    all_entries: list[dict[str, Any]] = []
    by_split: dict[str, dict[str, Any]] = {}
    splits = list(dataset_report.get("splits") or [])
    if not splits and dataset_report.get("rows"):
        splits = sorted({str(row.get("split")) for row in dataset_report["rows"]})
    for split in splits:
        paired_diffs = [
            entry
            for entry in dataset_report.get("paired_differences", [])
            if str(entry.get("split")) == split
        ]
        pca_diffs = [
            entry
            for entry in dataset_report.get("pca_paired_differences", [])
            if str(entry.get("split")) == split
        ]
        paired_index = _paired_index(paired_diffs + pca_diffs)
        geometry_dimensions = [
            row
            for row in dataset_report.get("geometry_dimensions", [])
            if row.get("selected")
        ]
        codec_rows = dataset_report.get("codec_reconstruction", [])
        h1 = _evaluate_h1(paired_index, protocol=protocol)
        h2 = _evaluate_h2(
            paired_index,
            protocol=protocol,
            geometry_dimensions=geometry_dimensions,
            codec_reconstruction=codec_rows,
            split=split,
        )
        h3 = _evaluate_h3(
            paired_index,
            protocol=protocol,
            synthetic=synthetic_payload,
            primary_alpha=primary_alpha,
        )
        h4 = _evaluate_h4(paired_index, protocol=protocol, primary_alpha=primary_alpha)
        split_entries: dict[str, Any] = {}
        for name, result in (("H1", h1), ("H2", h2), ("H3", h3), ("H4", h4)):
            entry = {
                "dataset": dataset_report.get("dataset"),
                "split": split,
                "hypothesis": name,
                "verdict": result["verdict"],
                "criterion": EVIDENCE_RULES[name],
                "basis": result["basis"],
                "run_ids": sorted(set(result.get("run_ids", []))),
                "details": result.get("details", {}),
            }
            split_entries[name] = entry
            all_entries.append(entry)
        by_split[split] = split_entries
    return all_entries, by_split


def _flatten_hypothesis_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": entry.get("dataset"),
        "split": entry.get("split"),
        "hypothesis": entry.get("hypothesis"),
        "verdict": entry.get("verdict"),
        "criterion": entry.get("criterion"),
        "basis": entry.get("basis"),
        "run_ids": ",".join(str(item) for item in entry.get("run_ids", [])),
        "details_json": entry.get("details", {}),
    }


def collect_image_dataset_report(
    output_root: Path | str, dataset: str, *, synthetic: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Collect and evaluate all existing pilot/full outputs for one dataset."""
    data = _empty_image_report(dataset)
    root = Path(output_root)
    layout = Layout(root)
    issues: list[dict[str, Any]] = []
    protocol_name = (
        PROTOCOL_NAME_CIFAR10_FULL if dataset == "cifar10" else PROTOCOL_NAME
    )
    protocol_path = layout.protocol_path(protocol_name)
    loaded_protocol: dict[str, Any] | None = None
    protocol_template = _protocol_template(dataset)
    if protocol_path.is_file():
        try:
            loaded_protocol = load_protocol(protocol_path)
            protocol_doc = _normalize_protocol_doc(loaded_protocol, dataset)
        except ProtocolError as exc:
            issues.append(
                _make_issue(
                    dataset,
                    "corrupt_protocol",
                    stage="protocol",
                    run_id=f"{protocol_name}_protocol",
                    run_dir=root / "protocols",
                    path=protocol_path,
                    reason=str(exc),
                )
            )
            protocol_doc = protocol_template
    else:
        protocol_doc = protocol_template
    protocol_doc = dict(protocol_doc)
    protocol_doc["protocol_path"] = str(protocol_path)
    data["protocol"] = protocol_doc

    if not _has_dataset_outputs(root, dataset):
        issue = _make_issue(
            dataset,
            "missing_dataset_outputs",
            stage="dataset",
            run_id=f"{dataset}_dataset",
            run_dir=root,
            reason=f"no {dataset} outputs found under {root}",
        )
        data["missing"].append(issue)
        data["failures"].append(issue)
        return data

    geometry_rows, geometry_selected, geometry_issues, geometry_library = (
        _scan_geometry_dimensions(root, dataset)
    )
    issues.extend(geometry_issues)
    codec_rows, codec_issues = _scan_codec_reconstruction(root, dataset)
    issues.extend(codec_issues)
    memory_rows, memory_cases, eval_library, eval_issues, eval_memory_images = (
        _scan_eval_memory_and_library(root, dataset)
    )
    issues.extend(eval_issues)

    splits = ["val"]
    if _split_present(root, dataset, "test"):
        splits.append("test")
    data["splits"] = splits
    all_rows: list[dict[str, Any]] = []
    full_not_evaluable: list[dict[str, Any]] = []
    fallback_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    full_sample_dirs: set[str] = set()
    full_eval_dirs: set[str] = set()
    full_rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in splits:
        try:
            full = collect_full_summary(
                root,
                protocol=loaded_protocol,
                dataset=dataset,
                split=split,
            )
        except Exception as exc:  # noqa: BLE001 - report must localize failures
            issues.append(
                _make_issue(
                    dataset,
                    "failed_full_summary",
                    stage="summary",
                    run_id=f"{dataset}_{split}_full_summary",
                    run_dir=root,
                    reason=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        split_rows: list[dict[str, Any]] = []
        for row in full.get("rows", []):
            normalized = _enrich_image_row(row, dataset, split)
            normalized["source"] = "full"
            split_rows.append(normalized)
            if row.get("sample_run_dir"):
                full_sample_dirs.add(str(row["sample_run_dir"]))
            if row.get("evaluation_run_dir"):
                full_eval_dirs.add(str(row["evaluation_run_dir"]))
        all_rows.extend(split_rows)
        full_rows_by_split[split] = split_rows
        issues.extend(_normalize_full_anomalies(dataset, split, full, output_root=root))
        full_not_evaluable.extend(
            {
                **entry,
                "dataset": dataset,
                "split": split,
            }
            for entry in full.get("not_evaluable", [])
        )
        for entry in full.get("fallback_summary", []):
            fallback_rows.append(
                {
                    **entry,
                    "dataset": dataset,
                    "split": split,
                }
            )
        for entry in full.get("resources", []):
            resource_rows.append(
                {
                    **entry,
                    "dataset": dataset,
                    "split": split,
                }
            )
        full_geo_selected = {
            (int(item.get("D") or 0), int(item.get("seed") or 0)): item
            for item in full.get("geometry", [])
            if item.get("status") == "ok" and item.get("evaluable")
        }
        for key, item in full_geo_selected.items():
            if key not in geometry_selected:
                geometry_selected[key] = {
                    **item,
                    "dataset": dataset,
                    "D": key[0],
                    "seed": key[1],
                }

    pilot_rows, pilot_issues, pilot_not_evaluable = _scan_direct_pilot_rows(
        root,
        dataset,
        full_sample_dirs=full_sample_dirs,
        full_eval_dirs=full_eval_dirs,
        geometry_selected=geometry_selected,
    )
    all_rows.extend(pilot_rows)
    issues.extend(pilot_issues)
    for entry in pilot_not_evaluable:
        issues.append(entry)
        full_not_evaluable.append(entry)

    all_rows.sort(
        key=lambda row: (
            str(row.get("dataset")),
            str(row.get("split")),
            int(row["D"]),
            int(row["seed"]),
            float(row.get("variance") or 0.0),
            str(row.get("match_mode") or ""),
            str(row.get("group") or ""),
            -1.0 if row.get("alpha") is None else float(row.get("alpha")),
            str(row.get("sample_run_dir") or ""),
            str(row.get("source") or ""),
        )
    )
    data["rows"] = all_rows

    discovered_dims = {int(row["D"]) for row in all_rows}
    discovered_seeds = {int(row["seed"]) for row in all_rows}
    discovered_variances = {float(row.get("variance") or 0.0) for row in all_rows}
    discovered_match_modes = {
        str(row.get("match_mode"))
        for row in all_rows
        if row.get("match_mode") is not None
    }
    discovered_alphas = {
        float(row.get("alpha"))
        for row in all_rows
        if row.get("alpha") is not None and row.get("group") in ("E", "F")
    }
    dims = sorted(set(protocol_doc.get("dims") or []) | discovered_dims)
    seeds = sorted(set(protocol_doc.get("seeds") or []) | discovered_seeds)
    variances = sorted(
        {float(value) for value in (protocol_doc.get("variances") or [])}
        | discovered_variances
    )
    match_modes = sorted(
        {str(value) for value in (protocol_doc.get("match_modes") or [])}
        | discovered_match_modes
    )
    alphas = sorted(
        {float(value) for value in (protocol_doc.get("alphas") or [])}
        | discovered_alphas
    )

    aggregate_list: list[dict[str, Any]] = []
    paired_all: list[dict[str, Any]] = []
    paired_agg_all: list[dict[str, Any]] = []
    pca_paired_all: list[dict[str, Any]] = []
    pca_paired_agg_all: list[dict[str, Any]] = []
    variance_scan: list[dict[str, Any]] = []
    alpha_curves: list[dict[str, Any]] = []
    for split in splits:
        split_rows = [row for row in all_rows if row.get("split") == split]
        if not split_rows and split not in full_rows_by_split:
            continue
        try:
            aggregates = aggregate_full_rows(split_rows, seeds=seeds)
        except Exception:  # noqa: BLE001 - malformed rows localized elsewhere
            aggregates = []
        for entry in aggregates:
            entry["dataset"] = dataset
            entry["split"] = split
        aggregate_list.extend(aggregates)
        variance_scan.extend(_flatten_variance_scan_row(entry) for entry in aggregates)
        alpha_curves.extend(
            _flatten_alpha_row(entry)
            for entry in aggregates
            if entry.get("group") in ("E", "F", "pca_B", "pca_D")
        )
        paired = compute_report_paired_differences(
            split_rows,
            dims=dims,
            seeds=seeds,
            variances=variances,
            match_modes=match_modes,
            alphas=alphas,
            split=split,
            pairs=PRIMARY_PAIRS,
            not_evaluable=full_not_evaluable,
            dataset=dataset,
        )
        paired_all.extend(paired)
        paired_agg_all.extend(aggregate_report_paired_differences(paired, split=split))
        pca_paired = compute_report_paired_differences(
            split_rows,
            dims=dims,
            seeds=seeds,
            variances=variances,
            match_modes=match_modes,
            alphas=alphas,
            split=split,
            pairs=PCA_PAIRS,
            not_evaluable=full_not_evaluable,
            dataset=dataset,
        )
        pca_paired_all.extend(pca_paired)
        pca_paired_agg_all.extend(
            aggregate_report_paired_differences(pca_paired, split=split)
        )
        if not fallback_rows:
            try:
                fallback_rows.extend(
                    {
                        **entry,
                        "dataset": dataset,
                        "split": split,
                    }
                    for entry in build_fallback_summary(split_rows)
                )
            except Exception:  # noqa: BLE001, S110
                pass

    for row in all_rows:
        if not isinstance(row, dict) or row.get("source") != "pilot":
            continue
        for stage, timings_key, timing_source in (
            ("sample", "sample_timings", row.get("sample_timings") or {}),
            ("evaluate", "evaluation_timings", row.get("evaluation_timings") or {}),
        ):
            if stage == "evaluate" and not timing_source:
                continue
            resource_rows.append(
                {
                    "dataset": dataset,
                    "split": row.get("split"),
                    "stage": stage,
                    "D": row.get("D"),
                    "seed": row.get("seed"),
                    "run_id": row.get("sample_run_id")
                    if stage == "sample"
                    else row.get("evaluation_run_id"),
                    "flow_id": row.get("flow_id"),
                    "group": row.get("group"),
                    "alpha": row.get("alpha"),
                    "status": row.get("sample_status")
                    if stage == "sample"
                    else row.get("evaluation_status"),
                    "wall_seconds": row.get("wall_seconds"),
                    **{
                        key: _finite(timing_source.get(key))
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
                    "n_bank": row.get("n_bank"),
                    "bank_bytes": row.get("bank_bytes"),
                    "bank_file_bytes": row.get("bank_file_bytes"),
                    "index_bytes": row.get("index_bytes"),
                    "index_file_bytes": row.get("index_file_bytes"),
                    "latent_bank_path": None,
                    "latent_index_path": None,
                    "host": None,
                    "gpu": None,
                    "worker": row.get("worker"),
                    "job_tag": row.get("job_tag"),
                    "run_dir": row.get("sample_run_dir")
                    if stage == "sample"
                    else row.get("evaluation_run_dir"),
                }
            )

    # Geometry/memory/library rows from direct scans plus full summary fallback.
    for row in memory_rows:
        for original in all_rows:
            if original.get("evaluation_run_id") == row.get(
                "evaluation_run_id"
            ) and original.get("sample_run_dir"):
                row["sample_run_id"] = original.get("sample_run_id")
                break
    data["geometry_dimensions"] = geometry_rows
    data["geometry_selection"] = [
        {
            "D": int(row["D"]),
            "seed": int(row["seed"]),
            "geometry_id": row.get("geometry_id"),
            "run_dir": row.get("run_dir"),
            "status": row.get("status"),
            "selection_reason": row.get("selection_reason"),
            "referenced_run_count": row.get("referenced_run_count", 0),
            "referenced_geometry_ids": row.get("referenced_geometry_ids", {}),
            "codec_id": row.get("codec_id"),
            "normalization_id": row.get("normalization_id"),
            "split_id": row.get("split_id"),
        }
        for row in geometry_rows
        if row.get("selected")
    ]
    data["codec_reconstruction"] = codec_rows
    data["aggregates"] = sorted(
        aggregate_list,
        key=lambda item: (
            str(item.get("dataset")),
            str(item.get("split")),
            int(item["D"]),
            float(item["variance"]),
            str(item.get("match_mode") or ""),
            str(item.get("group") or ""),
            -1.0 if item.get("alpha") is None else float(item.get("alpha")),
        ),
    )
    data["paired_differences"] = paired_all
    data["paired_aggregates"] = paired_agg_all
    data["pca_paired_differences"] = pca_paired_all
    data["pca_paired_aggregates"] = pca_paired_agg_all
    data["variance_scan"] = variance_scan
    data["alpha_curves"] = alpha_curves
    data["fallback_summary"] = sorted(
        fallback_rows,
        key=lambda item: (
            str(item.get("dataset")),
            str(item.get("split")),
            int(item.get("D") or 0),
            float(item.get("variance") or 0.0),
            str(item.get("match_mode") or ""),
            str(item.get("group") or ""),
            -1.0 if item.get("alpha") is None else float(item.get("alpha")),
        ),
    )
    data["resources"] = sorted(
        resource_rows,
        key=lambda row: (
            str(row.get("dataset")),
            str(row.get("split")),
            -1 if row.get("D") is None else int(row["D"]),
            -1 if row.get("seed") is None else int(row["seed"]),
            str(row.get("stage")),
            str(row.get("run_id")),
            str(row.get("run_dir")),
        ),
    )
    data["resource_summary"] = _summarize_resources(data["resources"])
    data["retrieval_storage_summary"] = _retrieval_storage_summary(
        all_rows, geometry_rows
    )
    data["memory_summary"] = memory_rows
    data["memory_cases"] = memory_cases
    data["library_verification"] = sorted(
        geometry_library + eval_library,
        key=lambda item: (
            str(item.get("dataset")),
            str(item.get("stage")),
            int(item.get("D") or 0),
            int(item.get("seed") or 0),
            str(item.get("run_id") or ""),
            str(item.get("run_dir") or ""),
        ),
    )
    data["images"] = _collect_row_images(all_rows, geometry_rows, dataset)
    data["images"].extend(eval_memory_images)

    all_issues = _sort_issues(issues)
    data["failures"] = all_issues
    data["missing"] = [item for item in all_issues if item.get("category") == "missing"]
    data["failed"] = [item for item in all_issues if item.get("category") == "failed"]
    data["invalid"] = [item for item in all_issues if item.get("category") == "invalid"]
    data["not_evaluable"] = [
        item for item in all_issues if item.get("category") == "not_evaluable"
    ]
    hypothesis_entries, hypotheses_by_split = evaluate_dataset_hypotheses(
        data, synthetic
    )
    data["hypotheses"] = hypothesis_entries
    data["hypotheses_by_split"] = hypotheses_by_split
    return data


# ---------------------------------------------------------------------------
# Hypotheses and report writing
# ---------------------------------------------------------------------------

EVIDENCE_RULES: dict[str, Any] = {
    "metric_conventions": {
        "quality_metric": "frechet_distance (lower is better)",
        "coverage_metric": "recall (alias coverage; higher is better)",
        "paired_difference": "left - right; negative FID difference favors left",
        "sd": "sample standard deviation (ddof=1); 0 when n=1",
        "near_precision_tolerance": NEAR_PRECISION_TOLERANCE,
        "near_precision_definition": (
            "a paired contrast is near-precision matched when "
            "|precision_left - precision_right| <= 0.02"
        ),
    },
    "H1": (
        "Use paired B-A (training inflation), C-B (generation-time denoising) "
        "and C-A (combined) at each complete positive variance over all protocol "
        "dimensions and seeds. A contrast is favorable when mean paired FID < 0 "
        "and mean paired recall >= 0 across all required pairs; FID improvement "
        "with recall loss is a tradeoff, not support. H1 is supported when a "
        "complete variance has favorable C-A and neither component (B-A, C-B) is "
        "negative or a tradeoff; if complete evidence exists but this does not "
        "hold the result is not supported; missing/partial dims, seeds or "
        "not_evaluable geometry is insufficient evidence."
    ),
    "H2": (
        "Within each dimension compute improvement = mean(A FID - C FID) over "
        "complete seeds and positive protocol variances (positive means C is "
        "better). Compare with relative codimension (D - d_used)/D using the "
        "geometry rounding rule and report TwoNN d_est bootstrap uncertainty and "
        "codec reconstruction quality. Supported when all three dimensions are "
        "complete and improvement is strictly positive and monotonically "
        "increasing with relative codimension; three dimensions are exploratory "
        "only and cannot establish a universal trend."
    ),
    "H3": (
        "Primary decision uses the matched-energy control; matched-variance is "
        "interpreted and reported separately. Synthetic evidence compares "
        "analytic tangent-space perturbation fractions (and tangent energies) of "
        "NID vs IID on the sphere and Swiss Roll: support requires valid "
        "energy/variance controls and NID tangent fraction at least 10x lower "
        "than IID (IID tangent fraction > 1e-2). Image evidence requires complete "
        "D-B and E-F (alpha=1) paired results over all protocol dimensions and "
        "seeds, with lower FID and no recall loss for both. Overall support needs "
        "both synthetic and image support; complete negative evidence yields not "
        "supported; missing/not_evaluable evidence yields insufficient."
    ),
    "H4": (
        "Use F-C, E-D, F-B at alpha=1 (primary matched-energy when present, "
        "matched-variance reported separately) and local PCA baselines F-pca_B "
        "and E-pca_D at alpha=1. Coverage is compared at similar generation "
        "precision: each paired contrast with |precision_left - precision_right| "
        "<= 0.02 is precision-matched, and coverage retention requires positive "
        "mean recall difference (left - right) on the complete precision-matched "
        "subset. Support requires complete evidence for all required contrasts "
        "and positive coverage retention for all; quality-coverage tradeoffs are "
        "reported explicitly."
    ),
    "nll": dict(NLL_POLICY),
}


def _copy_synthetic_images(
    report_dir: Path, synthetic: dict[str, Any], png_max_images: int
) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    seen: set[str] = set()
    per_run_cap = max(1, int(png_max_images))
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for entry in sorted(
        synthetic.get("images", []),
        key=lambda item: (
            str(item.get("suite", "")),
            str(item.get("run_id", "")),
            str(item.get("role", "")),
            str(item.get("source_path", "")),
        ),
    ):
        source = Path(str(entry.get("source_path", "")))
        if not source.is_file():
            continue
        key = (str(entry["suite"]), str(entry["run_id"]))
        if counts[key] >= per_run_cap:
            continue
        target_rel = (
            Path("figures")
            / "synthetic"
            / entry["suite"]
            / entry["run_id"]
            / source.name
        )
        target = report_dir / target_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.read_bytes() != source.read_bytes():
            target.write_bytes(source.read_bytes())
        counts[key] += 1
        relative = target_rel.as_posix()
        if relative in seen:
            continue
        seen.add(relative)
        copied.append(
            {
                **entry,
                "report_path": relative,
            }
        )
    return copied


def _copy_image_artifacts(
    report_dir: Path, images: list[dict[str, Any]], png_max_images: int
) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    role_priority = {
        "reconstruction_samples": 0,
        "generated_samples": 1,
        "paired_samples": 2,
        "memory_examples": 0,
        "memory_distances": 1,
        "geometry_examples": 0,
    }
    group_priority = {
        "A": 0,
        "B": 1,
        "C": 2,
        "D": 3,
        "E": 4,
        "F": 5,
        "pca_B": 6,
        "pca_D": 7,
    }
    budget = max(1, int(png_max_images))
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    ordered = sorted(
        images,
        key=lambda item: (
            str(item.get("dataset", "")),
            str(item.get("split", "")),
            str(item.get("role", ""))
            in ("memory_examples", "memory_distances", "geometry_examples"),
            role_priority.get(str(item.get("role", "")), 99),
            int(item.get("D") or 0),
            int(item.get("seed") or 0),
            float(item.get("variance") or 0.0),
            str(item.get("match_mode") or ""),
            group_priority.get(str(item.get("group") or ""), 99),
            str(item.get("group") or ""),
            -1.0 if item.get("alpha") is None else float(item.get("alpha")),
            str(item.get("source_path") or ""),
            str(item.get("run_id") or ""),
        ),
    )
    for entry in ordered:
        source = Path(str(entry.get("source_path", "")))
        if not source.is_file():
            continue
        dataset = str(entry.get("dataset", ""))
        split = str(entry.get("split") or "val")
        role = str(entry.get("role") or "figure")
        category = (
            "memory"
            if role.startswith("memory_")
            else ("geometry" if role.startswith("geometry_") else "samples")
        )
        key = (dataset, split if category == "samples" else category, category)
        if counts[key] >= budget:
            continue
        token = sanitize_token(
            f"{entry.get('D')}_{entry.get('seed')}_{entry.get('group')}_"
            f"{entry.get('alpha')}_{entry.get('run_id')}"
        )
        target_rel = (
            Path("figures")
            / "images"
            / dataset
            / category
            / f"{role}_{token}_{source.name}"
        )
        target = report_dir / target_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.read_bytes() != source.read_bytes():
            target.write_bytes(source.read_bytes())
        relative = target_rel.as_posix()
        if relative in seen_targets:
            continue
        seen_targets.add(relative)
        counts[key] += 1
        copied.append({**entry, "report_path": relative})
    return sorted(
        copied,
        key=lambda item: (
            str(item.get("dataset", "")),
            str(item.get("report_path", "")),
            str(item.get("source_path", "")),
        ),
    )


REPORT_FIGURE_DPI = 80


def _pyplot():
    import os
    import tempfile

    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "image_generation_report_mplconfig"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save_figure(fig, path: Path, plt) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=REPORT_FIGURE_DPI, metadata={"Software": None})
    plt.close(fig)
    return path.relative_to(path.parents[2]).as_posix()


def _render_synthetic_figures(report_dir: Path, synthetic: dict[str, Any]) -> list[str]:
    rows = [
        row
        for row in synthetic.get("inflation_comparison", [])
        if row.get("comparison") in ("same_energy", "same_variance")
    ]
    if not rows:
        return []
    plt = _pyplot()
    suites = sorted({str(row.get("suite")) for row in rows})
    comparisons = ["same_energy", "same_variance"]
    fig, axes = plt.subplots(
        1, len(suites), figsize=(4.2 * max(1, len(suites)), 3.6), squeeze=False
    )
    for index, suite in enumerate(suites):
        axis = axes[0, index]
        x = np.arange(len(comparisons), dtype=np.float64)
        width = 0.35
        iid_values = []
        nid_values = []
        for comparison in comparisons:
            match = next(
                (
                    row
                    for row in rows
                    if str(row.get("suite")) == suite
                    and str(row.get("comparison")) == comparison
                ),
                None,
            )
            iid_values.append(
                float(_finite(match.get("empirical_tangent_fraction_iid")) or 0.0)
                if match
                else 0.0
            )
            nid_values.append(
                float(_finite(match.get("empirical_tangent_fraction_nid")) or 0.0)
                if match
                else 0.0
            )
        axis.bar(x - width / 2, iid_values, width, label="IID")
        axis.bar(x + width / 2, nid_values, width, label="NID")
        axis.set_xticks(x)
        axis.set_xticklabels(comparisons)
        axis.set_title(f"{suite} tangent perturbation fraction")
        axis.set_ylabel("empirical tangent fraction")
        axis.legend(fontsize=7, loc="best")
    fig.subplots_adjust(
        left=0.09, right=0.99, top=0.88, bottom=0.2, wspace=0.32, hspace=0.35
    )
    relative = _save_figure(
        fig,
        report_dir / "figures" / "generated" / "synthetic_tangent_perturbation.png",
        plt,
    )
    return [relative]


def _render_image_figures(
    report_dir: Path,
    dataset: str,
    dataset_report: dict[str, Any],
) -> list[str]:
    rows = dataset_report.get("rows", [])
    if not rows:
        return []
    plt = _pyplot()
    figures: list[str] = []
    splits = sorted({str(row.get("split")) for row in rows})
    for split in splits:
        split_rows = [row for row in rows if str(row.get("split")) == split]
        if not split_rows:
            continue
        # 1) Paired FID differences bar chart at primary alpha/match mode.
        paired_aggs = [
            entry
            for entry in dataset_report.get("paired_aggregates", [])
            if str(entry.get("split")) == split
        ]
        if paired_aggs:
            dims = sorted({int(entry["D"]) for entry in paired_aggs})
            positive = sorted(
                {
                    float(entry["variance"])
                    for entry in paired_aggs
                    if float(entry["variance"]) > 0.0
                }
            )
            variances = positive[:1]
            match_modes = sorted(
                {
                    str(entry.get("match_mode"))
                    for entry in paired_aggs
                    if entry.get("match_mode")
                }
            )
            primary_mode = (
                "matched_energy"
                if "matched_energy" in match_modes
                else (match_modes[0] if match_modes else None)
            )
            pair_order = [
                "B-A",
                "C-B",
                "C-A",
                "D-B",
                "F-C",
                "E-D",
                "F-B",
                "E-F",
            ]
            fig, axes = plt.subplots(
                1,
                max(1, len(dims)),
                figsize=(4.2 * max(1, len(dims)), 3.6),
                squeeze=False,
            )
            any_data = False
            for axis_index, dim in enumerate(dims):
                axis = axes[0, axis_index]
                values: list[float] = []
                labels: list[str] = []
                for pair in pair_order:
                    entry = next(
                        (
                            item
                            for item in paired_aggs
                            if int(item["D"]) == dim
                            and pair == item["pair"]
                            and (not variances or float(item["variance"]) in variances)
                            and (
                                (
                                    pair in ("B-A", "C-B", "C-A", "D-B")
                                    and item.get("match_mode")
                                    == (primary_mode if pair == "D-B" else None)
                                    and item.get("alpha") is None
                                )
                                or (
                                    pair in ("E-F", "E-D")
                                    and item.get("match_mode") == primary_mode
                                    and item.get("alpha") is not None
                                    and abs(float(item["alpha"]) - 1.0) <= 1e-12
                                )
                                or (
                                    pair in ("F-C", "F-B")
                                    and item.get("match_mode") is None
                                    and item.get("alpha") is not None
                                    and abs(float(item["alpha"]) - 1.0) <= 1e-12
                                )
                            )
                        ),
                        None,
                    )
                    if entry is None:
                        continue
                    value = _finite(
                        (entry.get("metrics") or {})
                        .get("frechet_distance", {})
                        .get("mean")
                    )
                    if value is None:
                        continue
                    values.append(float(value))
                    labels.append(pair)
                if values:
                    any_data = True
                    positions = np.arange(len(values), dtype=np.float64)
                    axis.bar(positions, values, color="tab:blue")
                    axis.axhline(0.0, color="black", linewidth=0.8)
                    axis.set_xticks(positions)
                    axis.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
                    axis.set_title(f"D={dim} paired delta FID")
                    if axis_index == 0:
                        axis.set_ylabel("mean paired delta FID (left - right)")
            if any_data:
                fig.subplots_adjust(
                    left=0.09,
                    right=0.99,
                    top=0.88,
                    bottom=0.2,
                    wspace=0.32,
                    hspace=0.35,
                )
                figures.append(
                    _save_figure(
                        fig,
                        report_dir
                        / "figures"
                        / "generated"
                        / f"{dataset}_{split}_paired_fid.png",
                        plt,
                    )
                )
            else:
                plt.close(fig)
        # 2) Variance scan lines (mean FID vs variance by group).
        aggregates = [
            entry
            for entry in dataset_report.get("aggregates", [])
            if str(entry.get("split")) == split
        ]
        if aggregates:
            dims = sorted({int(entry["D"]) for entry in aggregates})
            fig, axes = plt.subplots(
                1,
                max(1, len(dims)),
                figsize=(4.2 * max(1, len(dims)), 3.6),
                squeeze=False,
            )
            any_data = False
            for axis_index, dim in enumerate(dims):
                axis = axes[0, axis_index]
                for group in ("A", "B", "C", "D", "pca_B", "pca_D"):
                    points: list[tuple[float, float]] = []
                    for entry in aggregates:
                        if int(entry["D"]) != dim or entry.get("group") != group:
                            continue
                        if entry.get("alpha") is not None:
                            continue
                        if (
                            group in ("D", "pca_D")
                            and entry.get("match_mode") != "matched_energy"
                        ):
                            continue
                        if (
                            group in ("A", "B", "C", "pca_B")
                            and entry.get("match_mode") is not None
                        ):
                            continue
                        value = _finite(
                            (entry.get("metrics") or {})
                            .get("frechet_distance", {})
                            .get("mean")
                        )
                        if value is not None:
                            points.append((float(entry["variance"]), float(value)))
                    if points:
                        any_data = True
                        points.sort()
                        xs = [item[0] for item in points]
                        ys = [item[1] for item in points]
                        axis.plot(xs, ys, marker="o", label=group)
                axis.set_title(f"D={dim} variance scan")
                axis.set_xlabel("variance")
                if axis_index == 0:
                    axis.set_ylabel("mean FID")
                if axis.get_legend_handles_labels()[0]:
                    axis.legend(fontsize=6, loc="best")
            if any_data:
                fig.subplots_adjust(
                    left=0.09,
                    right=0.99,
                    top=0.88,
                    bottom=0.2,
                    wspace=0.32,
                    hspace=0.35,
                )
                figures.append(
                    _save_figure(
                        fig,
                        report_dir
                        / "figures"
                        / "generated"
                        / f"{dataset}_{split}_variance_scan.png",
                        plt,
                    )
                )
            else:
                plt.close(fig)
        # 3) Alpha curves with local PCA baselines.
        alpha_rows = [
            row
            for row in dataset_report.get("alpha_curves", [])
            if str(row.get("split")) == split
        ]
        if alpha_rows:
            dims = sorted({int(row["D"]) for row in alpha_rows})
            fig, axes = plt.subplots(
                len(dims),
                2,
                figsize=(6.2, 2.8 * max(1, len(dims))),
                squeeze=False,
            )
            any_data = False
            for row_index, dim in enumerate(dims):
                for metric_index, (metric_key, label) in enumerate(
                    (("mean_fid", "mean FID"), ("mean_recall", "mean recall"))
                ):
                    axis = axes[row_index, metric_index]
                    for group in ("E", "F", "pca_B", "pca_D"):
                        points: list[tuple[float, float]] = []
                        for row in alpha_rows:
                            if int(row["D"]) != dim or row.get("group") != group:
                                continue
                            if (
                                group == "E"
                                and row.get("match_mode") != "matched_energy"
                            ):
                                continue
                            if group == "F" and row.get("match_mode") is not None:
                                continue
                            if (
                                group == "pca_D"
                                and row.get("match_mode") != "matched_energy"
                            ):
                                continue
                            if group == "pca_B" and row.get("match_mode") is not None:
                                continue
                            value = _finite(row.get(metric_key))
                            if value is None:
                                continue
                            alpha = row.get("alpha")
                            x_value = -0.1 if alpha is None else float(alpha)
                            if alpha is None:
                                x_value = -0.15 if group == "pca_B" else 1.1
                            points.append((x_value, float(value)))
                        if points:
                            any_data = True
                            points.sort()
                            axis.plot(
                                [p[0] for p in points],
                                [p[1] for p in points],
                                marker="o",
                                linestyle="--" if group.startswith("pca") else "-",
                                label=group,
                            )
                    axis.set_title(f"D={dim} {label}")
                    axis.set_xlabel("alpha")
                    axis.set_ylabel(label)
                    if axis.get_legend_handles_labels()[0]:
                        axis.legend(fontsize=6, loc="best")
            if any_data:
                fig.subplots_adjust(
                    left=0.09,
                    right=0.99,
                    top=0.88,
                    bottom=0.2,
                    wspace=0.32,
                    hspace=0.35,
                )
                figures.append(
                    _save_figure(
                        fig,
                        report_dir
                        / "figures"
                        / "generated"
                        / f"{dataset}_{split}_alpha_curves.png",
                        plt,
                    )
                )
            else:
                plt.close(fig)
        # 4) Precision-recall scatter.
        points = []
        for row in split_rows:
            if not row.get("finite"):
                continue
            precision = _finite(row.get("precision"))
            recall = _finite(row.get("recall"))
            if precision is None or recall is None:
                continue
            points.append((precision, recall, str(row.get("group"))))
        if points:
            groups = sorted({point[2] for point in points})
            fig, axis = plt.subplots(figsize=(5.4, 4.2))
            for group in groups:
                xs = [p[0] for p in points if p[2] == group]
                ys = [p[1] for p in points if p[2] == group]
                axis.scatter(xs, ys, s=12, alpha=0.7, label=group)
            axis.set_xlabel("precision")
            axis.set_ylabel("recall / coverage")
            axis.set_title(f"{dataset} {split} precision-recall")
            axis.legend(fontsize=6, ncol=2, loc="best")
            fig.subplots_adjust(
                left=0.09, right=0.99, top=0.88, bottom=0.2, wspace=0.32, hspace=0.35
            )
            figures.append(
                _save_figure(
                    fig,
                    report_dir
                    / "figures"
                    / "generated"
                    / f"{dataset}_{split}_precision_recall.png",
                    plt,
                )
            )
    return figures


def _render_report_figures(
    report_dir: Path,
    *,
    synthetic: dict[str, Any] | None,
    dataset_reports: dict[str, dict[str, Any]],
) -> list[str]:
    figures: list[str] = []
    if isinstance(synthetic, dict) and synthetic.get("inflation_comparison"):
        try:
            figures.extend(_render_synthetic_figures(report_dir, synthetic))
        except Exception:  # noqa: BLE001, S110
            pass
    for dataset in ("mnist", "cifar10"):
        data = dataset_reports.get(dataset)
        if not isinstance(data, dict):
            continue
        figures.extend(_render_image_figures(report_dir, dataset, data))
    return figures


def _render_synthetic_markdown(
    synthetic: dict[str, Any], synthetic_images: list[dict[str, Any]]
) -> list[str]:
    lines: list[str] = []
    lines.append("## 合成流形诊断（Synthetic Manifold Diagnostics）")
    lines.append("")
    lines.append(
        "数据来源：`outputs/diagnostics/image_generation/diagnostics/*` 下的只读 JSON/CSV/图。"
    )
    lines.append("")
    if synthetic.get("selected"):
        selected_text = ", ".join(
            f"{suite}={run_id}"
            for suite, run_id in sorted(synthetic["selected"].items())
        )
        lines.append(f"选用的诊断运行：{selected_text}")
        lines.append("")
    lines.append("### 诊断运行清单")
    lines.append("")
    lines.append(
        "| suite | run_id | 状态 | ok | roundtrip | finite_diff | checkpoint | 路径 |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in synthetic.get("runs", []):
        lines.append(
            "| {suite} | {run_id} | {status} | {ok} | {rt} | {fd} | {ck} | {path} |".format(
                suite=row.get("suite"),
                run_id=row.get("run_id"),
                status=row.get("status"),
                ok=row.get("ok"),
                rt=_fmt(row.get("roundtrip_ok")),
                fd=_fmt(row.get("finite_difference_ok")),
                ck=_fmt(row.get("checkpoint_reload_ok")),
                path=row.get("run_dir"),
            )
        )
    lines.append("")
    lines.append("### 解析切向扰动、同能量与同方差对照")
    lines.append("")
    lines.append(
        "| suite | run_id | comparison | mode | σ²_IID | σ²_NID | 实测切向能量 IID | 实测切向能量 NID | 切向比例 IID | 切向比例 NID | 能量对照有效 | source |"
    )
    lines.append(
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for row in synthetic.get("inflation_comparison", []):
        lines.append(
            "| {suite} | {run_id} | {comparison} | {mode} | {si} | {sn} | {ti} | {tn} | {fi} | {fn} | {valid} |".format(
                suite=row.get("suite"),
                run_id=row.get("run_id"),
                comparison=row.get("comparison"),
                mode=row.get("mode"),
                si=_fmt(row.get("sigma2_iid")),
                sn=_fmt(row.get("sigma2_nid")),
                ti=_fmt(row.get("empirical_tangent_energy_iid")),
                tn=_fmt(row.get("empirical_tangent_energy_nid")),
                fi=_fmt(row.get("empirical_tangent_fraction_iid")),
                fn=_fmt(row.get("empirical_tangent_fraction_nid")),
                valid=row.get("within_expected_tolerance"),
            )
            + f" {row.get('source')} |"
        )
    lines.append("")
    lines.append("### 配对恢复（Paired Recovery）")
    lines.append("")
    lines.append(
        "| suite | run_id | noise_setting | method | recovery_error_mean | tangent_offset_mean | normal_residual_abs_mean | reliable_fraction |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in synthetic.get("paired_recovery", []):
        lines.append(
            "| {suite} | {run_id} | {setting} | {method} | {err} | {tan} | {nor} | {rel} |".format(
                suite=row.get("suite"),
                run_id=row.get("run_id"),
                setting=row.get("noise_setting"),
                method=row.get("method"),
                err=_fmt(row.get("recovery_error_mean")),
                tan=_fmt(row.get("tangent_offset_mean")),
                nor=_fmt(row.get("normal_residual_abs_mean")),
                rel=_fmt(row.get("reliable_fraction")),
            )
        )
    lines.append("")
    lines.append("### 自由生成（Free Generation）")
    lines.append("")
    lines.append(
        "| suite | run_id | n_samples | distance_to_manifold_mean | grid_total_variation | out_of_bounds_fraction | all_finite |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in synthetic.get("free_generation", []):
        lines.append(
            "| {suite} | {run_id} | {n} | {dist} | {tv} | {oob} | {fin} |".format(
                suite=row.get("suite"),
                run_id=row.get("run_id"),
                n=row.get("n_samples"),
                dist=_fmt(row.get("distance_mean")),
                tv=_fmt(row.get("grid_total_variation")),
                oob=_fmt(row.get("out_of_bounds_fraction")),
                fin=row.get("all_finite"),
            )
        )
    lines.append("")
    lines.append("### 旧模拟器偏差审计")
    lines.append("")
    lines.append(
        "| suite | run_id | latent_distribution | noise_type | v | |old_normal·tangent| | |old_normal·analytic_normal| | u/tangent 最小 | 最大 |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in synthetic.get("legacy_audit", []):
        lines.append(
            "| {suite} | {run_id} | {lat} | {nt} | {v} | {t} | {n} | {tmin} | {tmax} |".format(
                suite=row.get("suite"),
                run_id=row.get("run_id"),
                lat=row.get("latent_distribution"),
                nt=row.get("noise_type"),
                v=_fmt(row.get("v"), 4),
                t=_fmt(row.get("abs_dot_tangent"), 4),
                n=_fmt(row.get("abs_dot_analytic_normal"), 4),
                tmin=_fmt(row.get("abs_dot_tangent_min"), 4),
                tmax=_fmt(row.get("abs_dot_tangent_max"), 4),
            )
        )
    lines.append("")
    if synthetic.get("multiscale"):
        lines.append("### 多尺度法向可靠性")
        lines.append("")
        lines.append(
            "| suite | run_id | condition | k | normal_angle_mean | normal_angle_p90 | reliable_fraction | rank_deficient_fraction |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in synthetic.get("multiscale", []):
            lines.append(
                "| {suite} | {run_id} | {cond} | {k} | {mean} | {p90} | {rel} | {rank} |".format(
                    suite=row.get("suite"),
                    run_id=row.get("run_id"),
                    cond=row.get("condition"),
                    k=row.get("k"),
                    mean=_fmt(row.get("normal_angle_mean")),
                    p90=_fmt(row.get("normal_angle_p90")),
                    rel=_fmt(row.get("reliable_fraction")),
                    rank=_fmt(row.get("rank_deficient_fraction")),
                )
            )
        lines.append("")
    if synthetic.get("cross_layer"):
        lines.append("### Swiss Roll 跨层案例")
        lines.append("")
        lines.append(
            "| run_id | noise_setting | affected_query_count | affected_query_fraction | projected_cross_layer_count |"
        )
        lines.append("| --- | --- | --- | --- | --- |")
        for row in synthetic.get("cross_layer", []):
            lines.append(
                "| {run_id} | {setting} | {count} | {frac} | {proj} |".format(
                    run_id=row.get("run_id"),
                    setting=row.get("noise_setting"),
                    count=row.get("affected_query_count"),
                    frac=_fmt(row.get("affected_query_fraction")),
                    proj=row.get("projected_cross_layer_count"),
                )
            )
        lines.append("")
    if synthetic_images:
        lines.append("### 诊断图")
        lines.append("")
        for image in synthetic_images:
            relative = image["report_path"]
            lines.append(
                f"- [{relative}]({relative})（来源 `{image['run_dir']}`，run_id `{image['run_id']}`）"
            )
        lines.append("")
    return lines


def _md_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        text = _fmt(value)
        return text
    if isinstance(value, (dict, list, tuple)):
        text = json.dumps(
            json_safe(value, non_finite_none=True), ensure_ascii=False, sort_keys=True
        )
    else:
        text = str(value)
    return text.replace("|", "/").replace("\n", " ")


def _md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
    return lines


def _render_image_dataset_markdown(
    dataset: str,
    dataset_report: dict[str, Any],
    all_images: list[dict[str, Any]],
    all_failures: list[dict[str, Any]],
) -> list[str]:
    lines: list[str] = []
    lines.append(f"## {dataset.upper()} 实验")
    lines.append("")
    protocol = dataset_report.get("protocol") or {}
    if protocol:
        lines.append(
            "- protocol_path: `{path}` (present={present})".format(
                path=protocol.get("protocol_path"),
                present=protocol.get("protocol_present"),
            )
        )
        lines.append(
            "- dims={dims}, seeds={seeds}, variances={variances}, "
            "match_modes={modes}, alphas={alphas}".format(
                dims=protocol.get("dims"),
                seeds=protocol.get("seeds"),
                variances=protocol.get("variances"),
                modes=protocol.get("match_modes"),
                alphas=protocol.get("alphas"),
            )
        )
        lines.append(
            "- NLL 仅在相同 target_distribution 内比较，不跨目标分布横向排名；逐行结果见下表 target_distribution 列。"
        )
        lines.append("")
    missing = dataset_report.get("missing", [])
    if missing:
        lines.append("缺失说明：")
        lines.append("")
        for issue in missing:
            lines.append(
                f"- `{issue.get('kind')}` run_id=`{issue.get('run_id')}` "
                f"path=`{issue.get('path')}` reason={issue.get('reason')}"
            )
        lines.append("")
    rows = dataset_report.get("rows", [])
    if not rows and not dataset_report.get("failures"):
        lines.append("未发现可评估的运行产物。")
        lines.append("")
        return lines
    hypotheses_by_split = dataset_report.get("hypotheses_by_split", {})
    for split in dataset_report.get(
        "splits", sorted({str(r.get("split")) for r in rows})
    ):
        split_rows = [row for row in rows if str(row.get("split")) == split]
        lines.append(f"### {split.upper()} 假设结论")
        lines.append("")
        split_hypotheses = hypotheses_by_split.get(split, {})
        if split_hypotheses:
            lines.extend(
                _md_table(
                    ("假设", "判定", "依据", "运行(run_id / run_dir)"),
                    [
                        (
                            name,
                            entry.get("verdict"),
                            entry.get("basis"),
                            ", ".join(
                                str(item) for item in entry.get("run_ids", [])[:6]
                            ),
                        )
                        for name, entry in sorted(split_hypotheses.items())
                    ],
                )
            )
        else:
            lines.append("未评估（缺少 split 数据）。")
        lines.append("")
        if not split_rows:
            lines.append("该 split 没有可用逐种子结果。")
            lines.append("")
        else:
            lines.append(f"### {split.upper()} 逐种子结果")
            lines.append("")
            lines.extend(
                _md_table(
                    (
                        "D",
                        "seed",
                        "variance",
                        "match_mode",
                        "group",
                        "alpha",
                        "source",
                        "FID",
                        "Precision",
                        "Recall",
                        "Coverage",
                        "ReconFID",
                        "finite",
                        "nll_per_dim",
                        "target_distribution",
                        "sample_run_id",
                        "evaluation_run_id",
                    ),
                    [
                        (
                            row.get("D"),
                            row.get("seed"),
                            row.get("variance"),
                            row.get("match_mode"),
                            row.get("group"),
                            row.get("alpha"),
                            row.get("source"),
                            row.get("frechet_distance"),
                            row.get("precision"),
                            row.get("recall"),
                            row.get("coverage"),
                            row.get("reconstruction_frechet_distance"),
                            row.get("finite"),
                            row.get("nll_per_dim"),
                            row.get("target_distribution"),
                            row.get("sample_run_id"),
                            row.get("evaluation_run_id"),
                        )
                        for row in split_rows
                    ],
                )
            )
            lines.append("")
            paired_aggs = [
                entry
                for entry in dataset_report.get("paired_aggregates", [])
                if str(entry.get("split")) == split
            ]
            if paired_aggs:
                lines.append(
                    f"### {split.upper()} 配对差值汇总（mean ± sd，left - right）"
                )
                lines.append("")
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "variance",
                            "match_mode",
                            "pair",
                            "alpha",
                            "n_seeds",
                            "seeds",
                            "mean ΔFID",
                            "sd ΔFID",
                            "mean ΔPrecision",
                            "mean ΔRecall",
                            "sd ΔRecall",
                        ),
                        [
                            (
                                entry.get("D"),
                                entry.get("variance"),
                                entry.get("match_mode"),
                                entry.get("pair"),
                                entry.get("alpha"),
                                entry.get("n_seeds"),
                                ",".join(str(s) for s in entry.get("seeds", [])),
                                (entry.get("metrics") or {})
                                .get("frechet_distance", {})
                                .get("mean"),
                                (entry.get("metrics") or {})
                                .get("frechet_distance", {})
                                .get("sd"),
                                (entry.get("metrics") or {})
                                .get("precision", {})
                                .get("mean"),
                                (entry.get("metrics") or {})
                                .get("recall", {})
                                .get("mean"),
                                (entry.get("metrics") or {})
                                .get("recall", {})
                                .get("sd"),
                            )
                            for entry in paired_aggs
                        ],
                    )
                )
                lines.append("")
            pca_aggs = [
                entry
                for entry in dataset_report.get("pca_paired_aggregates", [])
                if str(entry.get("split")) == split
            ]
            if pca_aggs:
                lines.append(f"### {split.upper()} 局部 PCA 投影基准配对比较")
                lines.append("")
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "variance",
                            "match_mode",
                            "pair",
                            "alpha",
                            "n_seeds",
                            "mean ΔFID",
                            "mean ΔPrecision",
                            "mean ΔRecall",
                        ),
                        [
                            (
                                entry.get("D"),
                                entry.get("variance"),
                                entry.get("match_mode"),
                                entry.get("pair"),
                                entry.get("alpha"),
                                entry.get("n_seeds"),
                                (entry.get("metrics") or {})
                                .get("frechet_distance", {})
                                .get("mean"),
                                (entry.get("metrics") or {})
                                .get("precision", {})
                                .get("mean"),
                                (entry.get("metrics") or {})
                                .get("recall", {})
                                .get("mean"),
                            )
                            for entry in pca_aggs
                        ],
                    )
                )
                lines.append("")
            paired_diffs = [
                entry
                for entry in dataset_report.get("paired_differences", [])
                if str(entry.get("split")) == split
            ]
            if paired_diffs:
                lines.append(
                    f"### {split.upper()} 逐种子配对差值（详见 paired_differences.csv）"
                )
                lines.append("")
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "seed",
                            "variance",
                            "match_mode",
                            "pair",
                            "alpha",
                            "status",
                            "ΔFID",
                            "ΔPrecision",
                            "ΔRecall",
                            "ΔCoverage",
                            "left_eval",
                            "right_eval",
                        ),
                        [
                            (
                                entry.get("D"),
                                entry.get("seed"),
                                entry.get("variance"),
                                entry.get("match_mode"),
                                entry.get("pair"),
                                entry.get("alpha"),
                                entry.get("status"),
                                entry.get("diff_frechet_distance"),
                                entry.get("diff_precision"),
                                entry.get("diff_recall"),
                                entry.get("diff_coverage"),
                                (entry.get("left") or {}).get("evaluation_run_id"),
                                (entry.get("right") or {}).get("evaluation_run_id"),
                            )
                            for entry in paired_diffs
                        ],
                    )
                )
                lines.append("")
            variance_rows = [
                row
                for row in dataset_report.get("variance_scan", [])
                if str(row.get("split")) == split
            ]
            if variance_rows:
                lines.append(f"### {split.upper()} 方差扫描")
                lines.append("")
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "variance",
                            "match_mode",
                            "group",
                            "alpha",
                            "n_seeds",
                            "mean FID",
                            "sd FID",
                            "mean Precision",
                            "mean Recall",
                            "mean fallback",
                        ),
                        [
                            (
                                row.get("D"),
                                row.get("variance"),
                                row.get("match_mode"),
                                row.get("group"),
                                row.get("alpha"),
                                row.get("n_seeds"),
                                row.get("mean_fid"),
                                row.get("sd_fid"),
                                row.get("mean_precision"),
                                row.get("mean_recall"),
                                row.get("mean_fallback_fraction"),
                            )
                            for row in variance_rows
                        ],
                    )
                )
                lines.append("")
            alpha_rows = [
                row
                for row in dataset_report.get("alpha_curves", [])
                if str(row.get("split")) == split
            ]
            if alpha_rows:
                lines.append(
                    f"### {split.upper()} 去噪强度曲线（alpha，含 pca_B / pca_D）"
                )
                lines.append("")
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "variance",
                            "match_mode",
                            "group",
                            "alpha",
                            "n_seeds",
                            "mean FID",
                            "sd FID",
                            "mean Precision",
                            "mean Recall",
                            "sd Recall",
                        ),
                        [
                            (
                                row.get("D"),
                                row.get("variance"),
                                row.get("match_mode"),
                                row.get("group"),
                                row.get("alpha"),
                                row.get("n_seeds"),
                                row.get("mean_fid"),
                                row.get("sd_fid"),
                                row.get("mean_precision"),
                                row.get("mean_recall"),
                                row.get("sd_recall"),
                            )
                            for row in alpha_rows
                        ],
                    )
                )
                lines.append("")
            tradeoff = []
            for entry in paired_aggs:
                metrics = entry.get("metrics") or {}
                fid_mean = _finite(metrics.get("frechet_distance", {}).get("mean"))
                recall_mean = _finite(metrics.get("recall", {}).get("mean"))
                if (
                    fid_mean is not None
                    and recall_mean is not None
                    and fid_mean < -FID_EPS
                    and recall_mean < -RECALL_EPS
                ):
                    tradeoff.append(
                        (
                            entry.get("D"),
                            entry.get("variance"),
                            entry.get("match_mode"),
                            entry.get("pair"),
                            entry.get("alpha"),
                            fid_mean,
                            recall_mean,
                        )
                    )
            lines.append(f"### {split.upper()} 质量-覆盖率权衡")
            lines.append("")
            if tradeoff:
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "variance",
                            "match_mode",
                            "pair",
                            "alpha",
                            "mean ΔFID",
                            "mean ΔRecall",
                        ),
                        tradeoff,
                    )
                )
            else:
                lines.append("未发现“FID 改善但 recall 下降”的汇总配对权衡。")
            lines.append("")
            codec_rows = [
                row
                for row in dataset_report.get("codec_reconstruction", [])
                if str(row.get("split")) == split
            ]
            lines.append(f"### {split.upper()} 重建质量")
            lines.append("")
            if codec_rows:
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "seed",
                            "split",
                            "n_samples",
                            "mse",
                            "rmse",
                            "psnr_db",
                            "finite",
                            "run_dir",
                        ),
                        [
                            (
                                row.get("D"),
                                row.get("seed"),
                                row.get("split"),
                                row.get("n_samples"),
                                row.get("mse"),
                                row.get("rmse"),
                                row.get("psnr_db"),
                                row.get("finite"),
                                row.get("run_dir"),
                            )
                            for row in codec_rows
                        ],
                    )
                )
            else:
                lines.append("未发现 codec reconstruction_metrics.json。")
            lines.append("")
            geometry_rows = [
                row
                for row in dataset_report.get("geometry_dimensions", [])
                if row.get("selected")
            ]
            lines.append(f"### {split.upper()} 几何与内在维数估计")
            lines.append("")
            if geometry_rows:
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "seed",
                            "geometry_id",
                            "status",
                            "d_est",
                            "d_used",
                            "rounding_rule",
                            "relative_codim",
                            "twonn_bootstrap_std",
                            "twonn_ci_low",
                            "twonn_ci_high",
                            "run_dir",
                        ),
                        [
                            (
                                row.get("D"),
                                row.get("seed"),
                                row.get("geometry_id"),
                                row.get("status"),
                                row.get("d_est"),
                                row.get("d_used"),
                                row.get("rounding_rule"),
                                row.get("relative_codim"),
                                row.get("twonn_bootstrap_std"),
                                row.get("twonn_ci_low"),
                                row.get("twonn_ci_high"),
                                row.get("run_dir"),
                            )
                            for row in geometry_rows
                        ],
                    )
                )
            else:
                lines.append("未发现成功几何运行。")
            lines.append("")
            split_images = [
                image
                for image in all_images
                if image.get("dataset") == dataset
                and str(image.get("split") or "val") == split
            ]
            lines.append(f"### {split.upper()} 重建与生成样图")
            lines.append("")
            if split_images:
                for image in split_images[:200]:
                    rel = image.get("report_path") or image.get("source_path")
                    lines.append(
                        f"- `{image.get('role')}` D={image.get('D')} seed={image.get('seed')} "
                        f"group={image.get('group')} alpha={image.get('alpha')} "
                        f"run_id=`{image.get('run_id')}` source=`{image.get('source_path')}` "
                        f"report=`{rel}`"
                    )
                lines.append("")
            else:
                lines.append("未发现样图 PNG。")
                lines.append("")
            lines.append(f"### {split.upper()} 近邻记忆案例与库/索引核验")
            lines.append("")
            memory_rows = [
                row
                for row in dataset_report.get("memory_summary", [])
                if str(row.get("split")) == split
            ]
            memory_cases = [
                row
                for row in dataset_report.get("memory_cases", [])
                if str(row.get("split")) == split
            ]
            if memory_rows:
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "seed",
                            "variance",
                            "match_mode",
                            "group",
                            "alpha",
                            "flagged_count",
                            "flagged_fraction",
                            "threshold_distance",
                            "ks_statistic",
                            "median_ratio",
                            "case_ids",
                            "evaluation_run_id",
                            "run_dir",
                        ),
                        [
                            (
                                row.get("D"),
                                row.get("seed"),
                                row.get("variance"),
                                row.get("match_mode"),
                                row.get("group"),
                                row.get("alpha"),
                                row.get("flagged_count"),
                                row.get("flagged_fraction"),
                                row.get("threshold_distance"),
                                row.get("ks_statistic"),
                                row.get("median_ratio"),
                                row.get("case_ids"),
                                row.get("evaluation_run_id"),
                                row.get("run_dir"),
                            )
                            for row in memory_rows
                        ],
                    )
                )
                lines.append("")
                if memory_cases:
                    lines.append("近邻案例：")
                    lines.append("")
                    lines.extend(
                        _md_table(
                            (
                                "D",
                                "seed",
                                "variance",
                                "match_mode",
                                "group",
                                "alpha",
                                "sample_id",
                                "nearest_train_id",
                                "distance",
                                "severity",
                                "run_dir",
                            ),
                            [
                                (
                                    row.get("D"),
                                    row.get("seed"),
                                    row.get("variance"),
                                    row.get("match_mode"),
                                    row.get("group"),
                                    row.get("alpha"),
                                    row.get("sample_id"),
                                    row.get("nearest_train_id"),
                                    row.get("distance"),
                                    row.get("severity"),
                                    row.get("run_dir"),
                                )
                                for row in memory_cases[:200]
                            ],
                        )
                    )
                    lines.append("")
            else:
                lines.append("- 未发现 memory.json（未执行或未启用记忆检查）。")
            library_rows = [
                row for row in dataset_report.get("library_verification", [])
            ]
            if library_rows:
                ok_count = sum(1 for row in library_rows if row.get("ok"))
                failed_rows = [row for row in library_rows if not row.get("ok")]
                lines.append(
                    f"- 库/索引核验行数={len(library_rows)}, ok={ok_count}, failed={len(failed_rows)}；"
                    "完整结果见 `tables/library_verification.csv`。"
                )
                lines.extend(
                    _md_table(
                        (
                            "stage",
                            "D",
                            "seed",
                            "run_id",
                            "geometry_id",
                            "ok",
                            "feature_library_ok",
                            "feature_subset_of_train",
                            "feature_val_overlap",
                            "feature_test_overlap",
                            "geometry_library_ok",
                            "geometry_applicable",
                            "geometry_subset_of_train",
                            "geometry_val_overlap",
                            "geometry_test_overlap",
                            "run_dir",
                        ),
                        [
                            (
                                row.get("stage"),
                                row.get("D"),
                                row.get("seed"),
                                row.get("run_id"),
                                row.get("geometry_id"),
                                row.get("ok"),
                                row.get("feature_library_ok"),
                                row.get("feature_subset_of_train"),
                                row.get("feature_val_overlap"),
                                row.get("feature_test_overlap"),
                                row.get("geometry_library_ok"),
                                row.get("geometry_applicable"),
                                row.get("geometry_subset_of_train"),
                                row.get("geometry_val_overlap"),
                                row.get("geometry_test_overlap"),
                                row.get("run_dir"),
                            )
                            for row in library_rows[:60]
                        ],
                    )
                )
                lines.append("")
            lines.append(f"### {split.upper()} 资源耗时、检索、存储与回退比例")
            lines.append("")
            resource_summary = dataset_report.get("resource_summary", [])
            if resource_summary:
                rows_for_split = [
                    row for row in resource_summary if str(row.get("split")) == split
                ]
                if rows_for_split:
                    lines.extend(
                        _md_table(
                            (
                                "D",
                                "seed",
                                "stage",
                                "runs",
                                "total_wall_s",
                                "mean_wall_s",
                                "max_wall_s",
                            ),
                            [
                                (
                                    row.get("D"),
                                    row.get("seed"),
                                    row.get("stage"),
                                    row.get("runs"),
                                    row.get("total_wall_seconds"),
                                    row.get("mean_wall_seconds"),
                                    row.get("max_wall_seconds"),
                                )
                                for row in rows_for_split
                            ],
                        )
                    )
                    lines.append("")
            retrieval_rows = dataset_report.get("retrieval_storage_summary", [])
            if retrieval_rows:
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "seed",
                            "group",
                            "n_runs",
                            "sample_pipeline_s_mean",
                            "sample_e2e_s_mean",
                            "retrieval_s_mean",
                            "local_pca_s_mean",
                            "n_bank",
                            "bank_bytes",
                            "bank_file_bytes",
                            "index_bytes",
                            "index_file_bytes",
                            "retrieval_ms_per_query_mean",
                            "local_pca_ms_per_query_mean",
                        ),
                        [
                            (
                                row.get("D"),
                                row.get("seed"),
                                row.get("group"),
                                row.get("n_runs"),
                                row.get("sample_pipeline_s_mean"),
                                row.get("sample_e2e_s_mean"),
                                row.get("retrieval_s_mean"),
                                row.get("local_pca_s_mean"),
                                row.get("n_bank"),
                                row.get("bank_bytes"),
                                row.get("bank_file_bytes"),
                                row.get("index_bytes"),
                                row.get("index_file_bytes"),
                                row.get("retrieval_ms_per_query_mean"),
                                row.get("local_pca_ms_per_query_mean"),
                            )
                            for row in retrieval_rows
                        ],
                    )
                )
                lines.append("")
            fallback_rows = [
                row
                for row in dataset_report.get("fallback_summary", [])
                if str(row.get("split")) == split
            ]
            if fallback_rows:
                lines.append("回退样本保留在总样本与全部指标中；按原因统计如下：")
                lines.append("")
                lines.extend(
                    _md_table(
                        (
                            "D",
                            "variance",
                            "match_mode",
                            "group",
                            "alpha",
                            "n_seeds",
                            "total_samples",
                            "fallback_count",
                            "fallback_fraction_mean",
                            "fallback_fraction_sd",
                            "too_far_fraction",
                            "rank_deficient_fraction",
                            "unstable_fraction",
                            "no_normal_space_fraction",
                        ),
                        [
                            (
                                row.get("D"),
                                row.get("variance"),
                                row.get("match_mode"),
                                row.get("group"),
                                row.get("alpha"),
                                row.get("n_seeds"),
                                row.get("total_samples"),
                                row.get("fallback_count"),
                                row.get("fallback_fraction_mean"),
                                row.get("fallback_fraction_sd"),
                                row.get("too_far_fraction"),
                                row.get("rank_deficient_fraction"),
                                row.get("unstable_fraction"),
                                row.get("no_normal_space_fraction"),
                            )
                            for row in fallback_rows
                        ],
                    )
                )
                lines.append("")
    dataset_failures = [
        item for item in all_failures if str(item.get("dataset")) == dataset
    ]
    lines.append(f"### {dataset.upper()} 失败、缺失与不可评估清单")
    lines.append("")
    if dataset_failures:
        lines.extend(
            _md_table(
                ("category", "kind", "stage", "run_id", "path", "reason"),
                [
                    (
                        item.get("category"),
                        item.get("kind"),
                        item.get("stage"),
                        item.get("run_id"),
                        item.get("path"),
                        item.get("reason"),
                    )
                    for item in dataset_failures
                ],
            )
        )
    else:
        lines.append("无。")
    lines.append("")
    return lines


def _build_report_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# 几何感知 Inflation-Deflation 只读研究报告")
    lines.append("")
    lines.append(f"- report_tag: `{payload['report_tag']}`")
    lines.append(f"- output_root: `{payload['inputs']['output_root']}`")
    lines.append(f"- analysis_root: `{payload['inputs']['analysis_root']}`")
    lines.append("- 数据集: " + ", ".join(payload.get("dataset_selection", [])))
    lines.append(
        "- 只读声明: 本报告仅读取已有产物，不训练、不采样、不修改 output_root 或 outputs/sphere_correlated。"
    )
    lines.append(
        "- NLL 规则: 潜空间 NLL 只在相同 `target_distribution` 内比较，绝不跨目标分布横向排名。"
    )
    lines.append("")
    lines.append("## 评测标准与证据规则")
    lines.append("")
    for key in ("metric_conventions", "H1", "H2", "H3", "H4", "nll"):
        lines.append(
            f"- **{key}**: {json.dumps(EVIDENCE_RULES[key], ensure_ascii=False, sort_keys=True) if isinstance(EVIDENCE_RULES[key], dict) else EVIDENCE_RULES[key]}"
        )
    lines.append("")
    if payload.get("hypotheses"):
        lines.append("## H1–H4 结论汇总")
        lines.append("")
        lines.append("| 数据集 | split | 假设 | 判定 | 依据 | 运行 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for entry in payload["hypotheses"]:
            lines.append(
                "| {dataset} | {split} | {hypothesis} | {verdict} | {basis} | {runs} |".format(
                    dataset=entry.get("dataset"),
                    split=entry.get("split"),
                    hypothesis=entry.get("hypothesis"),
                    verdict=entry.get("verdict"),
                    basis=str(entry.get("basis", "")).replace("|", "/"),
                    runs=",".join(
                        str(item) for item in (entry.get("run_ids") or [])[:8]
                    ),
                )
            )
        lines.append("")
    synthetic = payload.get("synthetic")
    if isinstance(synthetic, dict):
        lines.extend(
            _render_synthetic_markdown(synthetic, payload.get("synthetic_images", []))
        )
    for dataset in ("mnist", "cifar10"):
        dataset_report = payload.get("dataset_reports", {}).get(dataset)
        if dataset_report is None:
            continue
        lines.extend(
            _render_image_dataset_markdown(
                dataset,
                dataset_report,
                payload.get("images", []),
                payload.get("failures", []),
            )
        )
    failures = payload.get("failures", [])
    lines.append("## 失败、缺失与不可评估清单")
    lines.append("")
    if failures:
        lines.append("| dataset | category | kind | stage | run_id | path | reason |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for issue in failures:
            lines.append(
                "| {dataset} | {category} | {kind} | {stage} | {run_id} | {path} | {reason} |".format(
                    dataset=issue.get("dataset"),
                    category=issue.get("category"),
                    kind=issue.get("kind"),
                    stage=issue.get("stage"),
                    run_id=issue.get("run_id"),
                    path=issue.get("path"),
                    reason=str(issue.get("reason", "")).replace("|", "/"),
                )
            )
    else:
        lines.append("未发现失败、缺失或不可评估项。")
    lines.append("")
    lines.append("## 披露事项与适用范围")
    lines.append("")
    lines.append(
        "- 质量-覆盖率权衡：所有配对表同时给出 FID（越低越好）与 recall/coverage（越高越好）；FID 改善但覆盖率下降时标注为权衡，不视为支持。"
    )
    lines.append(
        "- 回退样本：回退样本保留在总样本与指标中，并按 too_far / rank_deficient / unstable / no_normal_space 统计比例。"
    )
    lines.append(
        "- 检索与采样开销：记录采样流水线、检索、局部 PCA、梯度、解码耗时以及潜变量库/索引存储占用。"
    )
    lines.append(
        "- 训练样本记忆风险：报告生成分布到训练库的 1-NN 距离分布、flagged 比例与近邻案例；库/索引核验结果单独列出。"
    )
    lines.append(
        "- NLL：仅在同一目标分布内具有可比性，表格必须同时携带 target_distribution，不跨目标分布排名。"
    )
    lines.append("")
    lines.append("## 产物清单")
    lines.append("")
    for rel in payload.get("tables", {}).values():
        lines.append(f"- `{rel}`")
    for rel in payload.get("figures", []):
        lines.append(f"- `{rel}`")
    lines.append("")
    return "\n".join(lines)


def _clean_report_dir(report_dir: Path, analysis_root: Path) -> None:
    resolved = report_dir.resolve()
    root = analysis_root.resolve()
    if resolved == root or root not in resolved.parents:
        raise ReportError(
            f"refusing to clear report directory outside analysis_root: {report_dir}"
        )
    if report_dir.is_dir():
        shutil.rmtree(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)


def generate_report(
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    analysis_root: Path | str = DEFAULT_ANALYSIS_ROOT,
    *,
    report_tag: str | None = None,
    datasets: str | Sequence[str] | None = None,
    png_max_images: int = 16,
    force: bool = False,
    render_figures: bool = True,
) -> dict[str, Any]:
    """Generate a deterministic read-only research report."""
    output_path = Path(output_root)
    analysis_path = Path(analysis_root)
    selected = parse_report_datasets(datasets)
    tag = str(report_tag) if report_tag else default_report_tag()
    if not tag or "/" in tag or "\\" in tag or tag in (".", ".."):
        raise ReportError(f"invalid report_tag: {report_tag!r}")
    if int(png_max_images) < 1:
        raise ReportError("png_max_images must be positive")
    report_dir = analysis_path / tag
    if force and report_dir.exists():
        _clean_report_dir(report_dir, analysis_path)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "tables").mkdir(parents=True, exist_ok=True)
    (report_dir / "figures").mkdir(parents=True, exist_ok=True)

    tables: dict[str, str] = {}
    all_failures: list[dict[str, Any]] = []
    all_images: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_tag": tag,
        "dataset_selection": selected,
        "read_only": True,
        "nll_policy": dict(NLL_POLICY),
        "evidence_rules": EVIDENCE_RULES,
        "inputs": {
            "output_root": str(output_path),
            "analysis_root": str(analysis_path),
        },
        "dataset_reports": {},
        "hypotheses": [],
        "hypothesis_verdicts": {},
        "figures": [],
    }

    synthetic: dict[str, Any] | None = None
    synthetic_images: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    image_aggregates: list[dict[str, Any]] = []
    image_paired_diffs: list[dict[str, Any]] = []
    image_paired_aggs: list[dict[str, Any]] = []
    image_pca_diffs: list[dict[str, Any]] = []
    image_pca_aggs: list[dict[str, Any]] = []
    image_variance_scan: list[dict[str, Any]] = []
    image_alpha_curves: list[dict[str, Any]] = []
    image_codec_rows: list[dict[str, Any]] = []
    image_geometry_rows: list[dict[str, Any]] = []
    image_fallback_rows: list[dict[str, Any]] = []
    image_resources: list[dict[str, Any]] = []
    image_resource_summary: list[dict[str, Any]] = []
    image_retrieval_rows: list[dict[str, Any]] = []
    image_memory_rows: list[dict[str, Any]] = []
    image_memory_cases: list[dict[str, Any]] = []
    image_library_rows: list[dict[str, Any]] = []
    image_artifacts: list[dict[str, Any]] = []
    hypotheses_rows: list[dict[str, Any]] = []
    hypotheses_all: list[dict[str, Any]] = []
    hypothesis_verdicts: dict[str, dict[str, dict[str, str]]] = {}
    if "synthetic" in selected:
        synthetic = collect_synthetic_report(output_path)
        synthetic_images = _copy_synthetic_images(report_dir, synthetic, png_max_images)
        all_images.extend(synthetic_images)
        tables["synthetic_runs"] = "tables/" + _write_csv(
            report_dir / "tables" / "synthetic_runs.csv",
            synthetic["runs"],
            _SYNTHETIC_RUN_COLUMNS,
        )
        tables["synthetic_inflation_comparison"] = "tables/" + _write_csv(
            report_dir / "tables" / "synthetic_inflation_comparison.csv",
            synthetic["inflation_comparison"],
            _SYNTHETIC_INFLATION_COLUMNS,
        )
        tables["synthetic_paired_recovery"] = "tables/" + _write_csv(
            report_dir / "tables" / "synthetic_paired_recovery.csv",
            synthetic["paired_recovery"],
            _SYNTHETIC_RECOVERY_COLUMNS,
        )
        tables["synthetic_free_generation"] = "tables/" + _write_csv(
            report_dir / "tables" / "synthetic_free_generation.csv",
            synthetic["free_generation"],
            _SYNTHETIC_FREE_GENERATION_COLUMNS,
        )
        tables["synthetic_legacy_audit"] = "tables/" + _write_csv(
            report_dir / "tables" / "synthetic_legacy_audit.csv",
            synthetic["legacy_audit"],
            _SYNTHETIC_LEGACY_COLUMNS,
        )
        tables["synthetic_multiscale"] = "tables/" + _write_csv(
            report_dir / "tables" / "synthetic_multiscale.csv",
            synthetic["multiscale"],
            _SYNTHETIC_MULTISCALE_COLUMNS,
        )
        tables["synthetic_cross_layer"] = "tables/" + _write_csv(
            report_dir / "tables" / "synthetic_cross_layer.csv",
            synthetic["cross_layer"],
            _SYNTHETIC_CROSS_LAYER_COLUMNS,
        )
        all_failures.extend(synthetic["failures"])
        all_failures.extend(synthetic["missing"])
        all_failures.extend(synthetic["not_evaluable"])
        synthetic_payload = {
            **synthetic,
            "images": synthetic_images,
        }
        payload["synthetic"] = synthetic_payload
        payload["synthetic_images"] = synthetic_images
    else:
        synthetic = {
            "runs": [],
            "inflation_comparison": [],
            "paired_recovery": [],
            "free_generation": [],
            "legacy_audit": [],
            "multiscale": [],
            "cross_layer": [],
            "images": [],
            "failures": [],
            "missing": [],
            "not_evaluable": [],
            "selected": {},
        }

    image_dataset_selected = False
    for dataset in ("mnist", "cifar10"):
        if dataset not in selected:
            continue
        image_dataset_selected = True
        dataset_report = collect_image_dataset_report(
            output_path, dataset, synthetic=synthetic
        )
        payload["dataset_reports"][dataset] = dataset_report
        all_failures.extend(dataset_report.get("failures", []))
        all_failures.extend(dataset_report.get("missing", []))
        all_failures.extend(dataset_report.get("failed", []))
        all_failures.extend(dataset_report.get("invalid", []))
        all_failures.extend(dataset_report.get("not_evaluable", []))
        image_rows.extend(
            _flatten_image_row(row) for row in dataset_report.get("rows", [])
        )
        image_aggregates.extend(
            _flatten_aggregate_row(row) for row in dataset_report.get("aggregates", [])
        )
        image_paired_diffs.extend(
            _flatten_paired_entry(row)
            for row in dataset_report.get("paired_differences", [])
        )
        image_paired_aggs.extend(
            _flatten_paired_entry(row, aggregate=True)
            for row in dataset_report.get("paired_aggregates", [])
        )
        image_pca_diffs.extend(
            _flatten_paired_entry(row)
            for row in dataset_report.get("pca_paired_differences", [])
        )
        image_pca_aggs.extend(
            _flatten_paired_entry(row, aggregate=True)
            for row in dataset_report.get("pca_paired_aggregates", [])
        )
        image_variance_scan.extend(dataset_report.get("variance_scan", []))
        image_alpha_curves.extend(dataset_report.get("alpha_curves", []))
        image_codec_rows.extend(dataset_report.get("codec_reconstruction", []))
        image_geometry_rows.extend(dataset_report.get("geometry_dimensions", []))
        image_fallback_rows.extend(dataset_report.get("fallback_summary", []))
        image_resources.extend(dataset_report.get("resources", []))
        image_resource_summary.extend(dataset_report.get("resource_summary", []))
        image_retrieval_rows.extend(dataset_report.get("retrieval_storage_summary", []))
        image_memory_rows.extend(dataset_report.get("memory_summary", []))
        image_memory_cases.extend(dataset_report.get("memory_cases", []))
        image_library_rows.extend(dataset_report.get("library_verification", []))
        image_artifacts.extend(dataset_report.get("images", []))
        for entry in dataset_report.get("hypotheses", []):
            hypotheses_all.append(entry)
            hypotheses_rows.append(_flatten_hypothesis_entry(entry))
        hypothesis_verdicts[dataset] = {
            split: {
                name: entry.get("verdict")
                for name, entry in sorted(split_entries.items())
            }
            for split, split_entries in dataset_report.get(
                "hypotheses_by_split", {}
            ).items()
        }
        all_images.extend(dataset_report.get("images", []))

    image_artifacts_copied = _copy_image_artifacts(
        report_dir, image_artifacts, png_max_images
    )
    copied_by_source = {
        (entry.get("source_path"), entry.get("run_id")): entry
        for entry in image_artifacts_copied
    }
    all_images = [
        copied_by_source.get((item.get("source_path"), item.get("run_id")), item)
        for item in all_images
    ]

    if image_dataset_selected:
        tables["image_runs"] = "tables/" + _write_csv(
            report_dir / "tables" / "image_runs.csv",
            image_rows,
            _IMAGE_RUN_COLUMNS,
        )
        tables["image_aggregates"] = "tables/" + _write_csv(
            report_dir / "tables" / "image_aggregates.csv",
            image_aggregates,
            _IMAGE_AGGREGATE_COLUMNS,
        )
        tables["paired_differences"] = "tables/" + _write_csv(
            report_dir / "tables" / "paired_differences.csv",
            image_paired_diffs,
            _PAIRED_DIFF_COLUMNS,
        )
        tables["paired_aggregates"] = "tables/" + _write_csv(
            report_dir / "tables" / "paired_aggregates.csv",
            image_paired_aggs,
            _PAIRED_AGGREGATE_COLUMNS,
        )
        tables["pca_paired_differences"] = "tables/" + _write_csv(
            report_dir / "tables" / "pca_paired_differences.csv",
            image_pca_diffs,
            _PAIRED_DIFF_COLUMNS,
        )
        tables["pca_paired_aggregates"] = "tables/" + _write_csv(
            report_dir / "tables" / "pca_paired_aggregates.csv",
            image_pca_aggs,
            _PAIRED_AGGREGATE_COLUMNS,
        )
        tables["variance_scan"] = "tables/" + _write_csv(
            report_dir / "tables" / "variance_scan.csv",
            image_variance_scan,
            _VARIANCE_SCAN_COLUMNS,
        )
        tables["alpha_curves"] = "tables/" + _write_csv(
            report_dir / "tables" / "alpha_curves.csv",
            image_alpha_curves,
            _ALPHA_CURVE_COLUMNS,
        )
        tables["codec_reconstruction"] = "tables/" + _write_csv(
            report_dir / "tables" / "codec_reconstruction.csv",
            image_codec_rows,
            _CODEC_RECONSTRUCTION_COLUMNS,
        )
        tables["geometry_dimensions"] = "tables/" + _write_csv(
            report_dir / "tables" / "geometry_dimensions.csv",
            image_geometry_rows,
            _GEOMETRY_DIMENSION_COLUMNS,
        )
        tables["fallback_summary"] = "tables/" + _write_csv(
            report_dir / "tables" / "fallback_summary.csv",
            image_fallback_rows,
            _FALLBACK_COLUMNS,
        )
        tables["resources"] = "tables/" + _write_csv(
            report_dir / "tables" / "resources.csv",
            image_resources,
            _RESOURCE_COLUMNS,
        )
        tables["resource_summary"] = "tables/" + _write_csv(
            report_dir / "tables" / "resource_summary.csv",
            image_resource_summary,
            _RESOURCE_SUMMARY_COLUMNS,
        )
        tables["retrieval_storage_summary"] = "tables/" + _write_csv(
            report_dir / "tables" / "retrieval_storage_summary.csv",
            image_retrieval_rows,
            _RETRIEVAL_STORAGE_COLUMNS,
        )
        tables["memory_summary"] = "tables/" + _write_csv(
            report_dir / "tables" / "memory_summary.csv",
            image_memory_rows,
            _MEMORY_COLUMNS,
        )
        tables["memory_cases"] = "tables/" + _write_csv(
            report_dir / "tables" / "memory_cases.csv",
            image_memory_cases,
            _MEMORY_CASE_COLUMNS,
        )
        tables["library_verification"] = "tables/" + _write_csv(
            report_dir / "tables" / "library_verification.csv",
            image_library_rows,
            _LIBRARY_COLUMNS,
        )
        tables["images"] = "tables/" + _write_csv(
            report_dir / "tables" / "images.csv",
            sorted(
                all_images,
                key=lambda item: (
                    str(item.get("dataset", "")),
                    str(item.get("report_path", "")),
                    str(item.get("source_path", "")),
                ),
            ),
            _IMAGE_COLUMNS,
        )

    all_failures = _sort_issues(all_failures)
    payload["hypotheses"] = sorted(
        hypotheses_all,
        key=lambda entry: (
            str(entry.get("dataset")),
            str(entry.get("split")),
            str(entry.get("hypothesis")),
        ),
    )
    payload["hypothesis_verdicts"] = hypothesis_verdicts
    payload["failures"] = all_failures
    payload["missing"] = [
        item for item in all_failures if item.get("category") == "missing"
    ]
    payload["failed"] = [
        item for item in all_failures if item.get("category") == "failed"
    ]
    payload["invalid"] = [
        item for item in all_failures if item.get("category") == "invalid"
    ]
    payload["not_evaluable"] = [
        item for item in all_failures if item.get("category") == "not_evaluable"
    ]
    payload["images"] = sorted(
        all_images,
        key=lambda item: (
            str(item.get("dataset", "")),
            str(item.get("report_path", "")),
            str(item.get("source_path", "")),
        ),
    )
    tables["failures_missing"] = "tables/" + _write_csv(
        report_dir / "tables" / "failures_missing.csv",
        all_failures,
        _FAILURE_COLUMNS,
    )
    if image_dataset_selected:
        tables["hypotheses"] = "tables/" + _write_csv(
            report_dir / "tables" / "hypotheses.csv",
            hypotheses_rows,
            (
                "dataset",
                "split",
                "hypothesis",
                "verdict",
                "criterion",
                "basis",
                "run_ids",
                "details_json",
            ),
        )
    if render_figures:
        _render_report_figures(
            report_dir,
            synthetic=synthetic,
            dataset_reports=payload.get("dataset_reports", {}),
        )
    figure_paths = sorted(
        path.relative_to(report_dir).as_posix()
        for path in (report_dir / "figures").rglob("*.png")
        if path.is_file()
    )
    payload["figures"] = figure_paths
    payload["tables"] = tables

    has_any_data = bool(
        (synthetic and synthetic["runs"])
        or any(
            payload["dataset_reports"].get(dataset, {}).get("rows")
            for dataset in ("mnist", "cifar10")
        )
    )
    if not has_any_data:
        payload["status"] = "missing"
    elif all_failures:
        payload["status"] = "incomplete"
    else:
        payload["status"] = "ok"

    markdown = _build_report_markdown(payload)
    atomic_write_text(report_dir / "report.md", markdown)
    _write_json(report_dir / "report.json", payload, pretty=False)
    return payload


__all__ = [
    "ALL_DATASETS",
    "DEFAULT_REPORT_TAG",
    "EVIDENCE_RULES",
    "NEAR_PRECISION_TOLERANCE",
    "NLL_POLICY",
    "REPORT_SCHEMA_VERSION",
    "ReportError",
    "collect_image_dataset_report",
    "collect_synthetic_report",
    "default_report_tag",
    "generate_report",
    "parse_report_datasets",
]
