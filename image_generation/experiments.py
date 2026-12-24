"""MNIST/CIFAR-10 A–C pilot orchestration and strictly read-only summaries.

``run_mnist_pilot`` and ``run_cifar10_pilot`` drive the existing CLI stages
(codec, fixed extractor, flows, sampling, evaluation) through the same public
commands and then write a read-only summary with paired A/B/C grids, a
validation metric table, protocol/preprocessing records, generation-cost
estimates and a deterministic recommendation.

``summarize_pilot`` only reads the diagnostics output tree and writes its
report under ``analysis_root``; it never trains models or modifies training
artifacts.  Different target distributions (for example IID inflation at
different variances) are tagged in the table, and negative log-likelihood is
never ranked across different target distributions.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import (
    DEFAULT_ANALYSIS_ROOT,
    DEFAULT_OUTPUT_ROOT,
    Layout,
    find_run_dirs,
    load_manifest,
    rows_to_csv,
    verify_run,
)
from .common import (
    atomic_write_json,
    format_float,
    format_problems,
    sanitize_token,
)
from .data import DEFAULT_DATA_ROOT
from .flows import default_flow_id, normalize_dataset_name
from .metrics import MetricError, validate_metric_values
from .sampling import (
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
    save_paired_image_grid,
)

PRESET_MNIST_PILOT = "mnist-pilot"
PRESET_CIFAR10_PILOT = "cifar10-pilot"
PRESET_CIFAR10_FULL = "cifar10-full"
MNIST_PILOT_VARIANCES: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
CIFAR10_PILOT_VARIANCES: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
_GROUP_ORDER = {"A": 0, "B": 1, "C": 2}

SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "split",
    "variance",
    "group",
    "inflation",
    "sig2_ref",
    "sig2_actual",
    "flow_id",
    "target_distribution",
    "nll_per_dim",
    "sample_run_id",
    "sample_status",
    "evaluation_run_id",
    "evaluation_status",
    "extractor_id",
    "extractor_version",
    "frechet_distance",
    "precision",
    "recall",
    "coverage",
    "reconstruction_frechet_distance",
    "n_samples",
    "n_reference_samples",
    "train_s",
    "gradient_s",
    "score_s",
    "inverse_s",
    "update_s",
    "denormalize_s",
    "decode_s",
    "sampling_pipeline_s",
    "e2e_s",
    "base_batch_id",
    "base_batch_sha256",
    "y_batch_id",
    "extractor_weights_sha256",
    "fid",
    "reconstruction_fid",
)

NLL_POLICY: dict[str, Any] = {
    "comparable_only_within_same_target_distribution": True,
    "cross_variance_nll_ranking": False,
    "note": (
        "NLL is reported per flow tagged by target_distribution. A/B/C at "
        "different training variances target different distributions, so NLL "
        "is not ranked or used for cross-configuration recommendations."
    ),
}


class ExperimentError(RuntimeError):
    """Raised for invalid pilot configuration or orchestration failures."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def parse_variances(spec: Any) -> list[float]:
    """Parse a comma-separated variance list; always include the 0 baseline."""
    if spec is None:
        values = list(MNIST_PILOT_VARIANCES)
    elif isinstance(spec, str):
        parts = [part.strip() for part in spec.split(",") if part.strip()]
        if not parts:
            raise ExperimentError("variances list must not be empty")
        values = []
        for part in parts:
            try:
                values.append(float(part))
            except ValueError as exc:
                raise ExperimentError(f"invalid variance {part!r}") from exc
    else:
        values = [float(value) for value in spec]
    values = [float(value) for value in values]
    if any(not np.isfinite(value) or value < 0.0 for value in values):
        raise ExperimentError("variances must be finite and non-negative")
    values = sorted(set(values))
    if 0.0 not in values:
        values = [0.0, *values]
    return values


def default_report_tag(dataset: str, latent_dim: int, seed: int) -> str:
    return f"pilot_{normalize_dataset_name(dataset)}_D{int(latent_dim)}_seed{int(seed)}"


def _finite_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _add_anomaly(
    anomalies: list[dict[str, Any]],
    kind: str,
    *,
    run_id: str,
    run_dir: Path | str,
    stage: str,
    reason: str,
    **extra: Any,
) -> None:
    entry: dict[str, Any] = {
        "kind": str(kind),
        "stage": str(stage),
        "run_id": str(run_id),
        "run_dir": str(run_dir),
        "reason": str(reason),
    }
    for key, value in extra.items():
        entry[key] = value
    anomalies.append(entry)


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - corrupt JSON is reported by verify_run
        return {}
    return payload if isinstance(payload, dict) else {}


def _timings_from(
    manifest: dict[str, Any], metrics: dict[str, Any]
) -> dict[str, float]:
    raw = manifest.get("timings")
    if not isinstance(raw, dict):
        raw = metrics.get("timings")
    if not isinstance(raw, dict):
        raw = {}
    timings: dict[str, float] = {}
    for key, value in raw.items():
        number = _finite_float_or_none(value)
        if number is not None:
            timings[str(key)] = float(number)
    return timings


def _scan_flow_records(
    output_root: Path,
    *,
    dataset: str,
    latent_dim: int,
    seed: int,
    anomalies: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    layout = Layout(output_root)
    flow_root = (
        layout.root / "flows" / dataset / f"D_{int(latent_dim)}" / f"seed_{int(seed)}"
    )
    flows: dict[str, dict[str, Any]] = {}
    if not flow_root.is_dir():
        return flows
    for flow_dir in find_run_dirs(flow_root):
        try:
            manifest = load_manifest(flow_dir)
        except Exception as exc:  # noqa: BLE001
            _add_anomaly(
                anomalies,
                "corrupt_manifest",
                run_id=flow_dir.name,
                run_dir=flow_dir,
                stage="flow",
                reason=str(exc),
            )
            continue
        flow_metrics = _read_json_dict(flow_dir / "flow_metrics.json")
        flow_id = str(
            manifest.get("flow_id") or flow_metrics.get("flow_id") or flow_dir.name
        )
        status = str(manifest.get("status", ""))
        healthy = status == "ok"
        if not healthy:
            _add_anomaly(
                anomalies,
                "failed_flow",
                run_id=flow_id,
                run_dir=flow_dir,
                stage="flow",
                reason=str(manifest.get("reason") or f"status={status!r}"),
            )
        else:
            report = verify_run(flow_dir)
            if not report["ok"]:
                healthy = False
                _add_anomaly(
                    anomalies,
                    "invalid_artifacts",
                    run_id=flow_id,
                    run_dir=flow_dir,
                    stage="flow",
                    reason=format_problems(report["problems"]),
                )
        timings = _timings_from(manifest, flow_metrics)
        train_s = _finite_float_or_none(
            manifest.get("train_seconds", timings.get("train_s"))
        )
        best_val_nll = manifest.get(
            "best_val_nll_per_dim", flow_metrics.get("best_val_nll_per_dim")
        )
        target_distribution = manifest.get(
            "target_distribution", flow_metrics.get("target_distribution")
        )
        record = {
            "flow_id": flow_id,
            "run_id": flow_id,
            "run_dir": str(flow_dir),
            "status": status,
            "healthy": bool(healthy),
            "group": manifest.get("group", flow_metrics.get("group")),
            "inflation": manifest.get("inflation", flow_metrics.get("inflation")),
            "sig2_ref": _finite_float_or_none(
                manifest.get("sig2_ref", flow_metrics.get("sig2_ref"))
            ),
            "sig2_actual": _finite_float_or_none(
                manifest.get("sig2_actual", flow_metrics.get("sig2_actual"))
            ),
            "model_id": manifest.get("model_id", flow_metrics.get("model_id")),
            "training_config_hash": manifest.get(
                "training_config_hash", flow_metrics.get("training_config_hash")
            ),
            "target_distribution": target_distribution,
            "best_val_nll_per_dim": _finite_float_or_none(best_val_nll),
            "train_s": train_s,
            "weights_hash": manifest.get(
                "flow_weights_hash", flow_metrics.get("weights_hash")
            ),
        }
        if record["best_val_nll_per_dim"] is None and healthy:
            _add_anomaly(
                anomalies,
                "nonfinite_flow_nll",
                run_id=flow_id,
                run_dir=flow_dir,
                stage="flow",
                reason=f"non-finite or missing best_val_nll_per_dim={best_val_nll!r}",
            )
        flows[flow_id] = record
    return flows


def _scan_sample_records(
    output_root: Path,
    *,
    dataset: str,
    latent_dim: int,
    seed: int,
    split_filter: str | None,
    anomalies: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    layout = Layout(output_root)
    sample_root = (
        layout.root / "samples" / dataset / f"D_{int(latent_dim)}" / f"seed_{int(seed)}"
    )
    records: list[dict[str, Any]] = []
    if not sample_root.is_dir():
        return records
    for sample_dir in find_run_dirs(sample_root):
        try:
            manifest = load_manifest(sample_dir)
        except Exception as exc:  # noqa: BLE001
            _add_anomaly(
                anomalies,
                "corrupt_manifest",
                run_id=sample_dir.name,
                run_dir=sample_dir,
                stage="sample",
                reason=str(exc),
            )
            continue
        if manifest.get("stage") not in (None, "sample"):
            continue
        config_doc = _read_json_dict(sample_dir / "config.json")
        config = (
            config_doc.get("config")
            if isinstance(config_doc.get("config"), dict)
            else {}
        )
        sample_metrics = _read_json_dict(sample_dir / "sample_metrics.json")
        sample_split = str(config.get("split", manifest.get("split", "")))
        if split_filter is not None and sample_split != split_filter:
            continue
        run_id = str(manifest.get("run_id", sample_dir.name))
        status = str(manifest.get("status", ""))
        healthy = status == "ok"
        if not healthy:
            _add_anomaly(
                anomalies,
                "failed_sample",
                run_id=run_id,
                run_dir=sample_dir,
                stage="sample",
                reason=str(manifest.get("reason") or f"status={status!r}"),
            )
        else:
            report = verify_run(sample_dir)
            if not report["ok"]:
                healthy = False
                _add_anomaly(
                    anomalies,
                    "invalid_artifacts",
                    run_id=run_id,
                    run_dir=sample_dir,
                    stage="sample",
                    reason=format_problems(report["problems"]),
                )
        timings = _timings_from(manifest, sample_metrics)
        if sample_metrics and sample_metrics.get("finite") is False:
            healthy = False
            _add_anomaly(
                anomalies,
                "nonfinite_sample_metrics",
                run_id=run_id,
                run_dir=sample_dir,
                stage="sample",
                reason="sample_metrics finite=false",
            )
        group = str(config.get("group", manifest.get("group", "")))
        sig2_ref = _finite_float_or_none(
            config.get("sig2_ref", manifest.get("sig2_ref", 0.0))
        )
        record = {
            "run_id": run_id,
            "run_dir": str(sample_dir),
            "status": status,
            "healthy": bool(healthy),
            "split": sample_split,
            "group": group,
            "inflation": str(config.get("inflation", manifest.get("inflation", ""))),
            "sig2_ref": 0.0 if sig2_ref is None else float(sig2_ref),
            "sig2_actual": _finite_float_or_none(
                config.get("sig2_actual", manifest.get("sig2_actual", 0.0))
            ),
            "flow_id": str(config.get("flow_id", manifest.get("flow_id", ""))),
            "flow_weights_hash": manifest.get(
                "flow_weights_hash", config.get("flow_weights_hash")
            ),
            "flow_model_id": manifest.get("flow_model_id", config.get("flow_model_id")),
            "base_batch_id": config.get("base_batch_id", manifest.get("base_batch_id")),
            "base_batch_sha256": config.get(
                "base_batch_sha256", manifest.get("base_batch_sha256")
            ),
            "y_batch_id": config.get("y_batch_id", manifest.get("y_batch_id")),
            "artifact_id": config.get("artifact_id", manifest.get("artifact_id")),
            "sample_seed": config.get("sample_seed", manifest.get("sample_seed")),
            "n_samples": int(
                config.get("n_samples", manifest.get("n_samples", 0)) or 0
            ),
            "timings": timings,
            "latent_update": config.get(
                "latent_update", sample_metrics.get("latent_update")
            ),
        }
        records.append(record)
    return records


def _scan_evaluation_records(
    output_root: Path,
    *,
    dataset: str,
    latent_dim: int,
    seed: int,
    split_filter: str | None,
    anomalies: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    layout = Layout(output_root)
    eval_root = (
        layout.root
        / "evaluation"
        / dataset
        / f"D_{int(latent_dim)}"
        / f"seed_{int(seed)}"
    )
    records: list[dict[str, Any]] = []
    if not eval_root.is_dir():
        return records
    for eval_dir in find_run_dirs(eval_root):
        try:
            manifest = load_manifest(eval_dir)
        except Exception as exc:  # noqa: BLE001
            _add_anomaly(
                anomalies,
                "corrupt_manifest",
                run_id=eval_dir.name,
                run_dir=eval_dir,
                stage="evaluate",
                reason=str(exc),
            )
            continue
        if manifest.get("stage") not in (None, "evaluate"):
            continue
        config_doc = _read_json_dict(eval_dir / "config.json")
        config = (
            config_doc.get("config")
            if isinstance(config_doc.get("config"), dict)
            else {}
        )
        split = str(config.get("split", manifest.get("split", "")))
        if split_filter is not None and split != split_filter:
            continue
        eval_id = str(manifest.get("run_id", eval_dir.name))
        status = str(manifest.get("status", ""))
        healthy = status == "ok"
        if not healthy:
            _add_anomaly(
                anomalies,
                "failed_evaluation",
                run_id=eval_id,
                run_dir=eval_dir,
                stage="evaluate",
                reason=str(manifest.get("reason") or f"status={status!r}"),
            )
        else:
            report = verify_run(eval_dir)
            if not report["ok"]:
                healthy = False
                _add_anomaly(
                    anomalies,
                    "invalid_artifacts",
                    run_id=eval_id,
                    run_dir=eval_dir,
                    stage="evaluate",
                    reason=format_problems(report["problems"]),
                )
        metrics: dict[str, Any] = {}
        metrics_path = eval_dir / "metrics.json"
        if not metrics_path.is_file():
            if healthy:
                _add_anomaly(
                    anomalies,
                    "missing_metrics",
                    run_id=eval_id,
                    run_dir=eval_dir,
                    stage="evaluate",
                    reason=f"missing metrics.json: {metrics_path}",
                )
            healthy = False
        else:
            try:
                loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise TypeError("metrics.json is not a dict")
                metrics = loaded
            except Exception as exc:  # noqa: BLE001
                _add_anomaly(
                    anomalies,
                    "corrupt_metrics",
                    run_id=eval_id,
                    run_dir=eval_dir,
                    stage="evaluate",
                    reason=str(exc),
                )
                healthy = False
            else:
                try:
                    validate_metric_values(
                        metrics, context=f"summary evaluation {eval_id}"
                    )
                except MetricError as exc:
                    healthy = False
                    _add_anomaly(
                        anomalies,
                        "nonfinite_metrics",
                        run_id=eval_id,
                        run_dir=eval_dir,
                        stage="evaluate",
                        reason=str(exc),
                    )
                if metrics.get("finite") is False:
                    healthy = False
                    _add_anomaly(
                        anomalies,
                        "nonfinite_metrics",
                        run_id=eval_id,
                        run_dir=eval_dir,
                        stage="evaluate",
                        reason="metrics.json finite=false",
                    )
        records.append(
            {
                "evaluation_run_id": eval_id,
                "evaluation_run_dir": str(eval_dir),
                "evaluation_status": status,
                "healthy": bool(healthy),
                "split": split,
                "metrics": metrics,
                "config": config,
                "manifest": manifest,
            }
        )
    return records


def _match_evaluation(
    sample: dict[str, Any],
    by_dir: dict[str, dict[str, Any]],
    by_logical: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any] | None:
    exact = by_dir.get(str(sample["run_dir"]))
    if exact is not None:
        return exact
    key = (
        sample["run_id"],
        sample["group"],
        sample["flow_id"],
        round(float(sample["sig2_ref"]), 12),
        sample["split"],
    )
    return by_logical.get(key)


def _build_rows(
    sample_records: list[dict[str, Any]],
    flows: dict[str, dict[str, Any]],
    eval_records: list[dict[str, Any]],
    anomalies: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    healthy_evals = [
        rec
        for rec in sorted(
            eval_records,
            key=lambda rec: (
                str(rec["evaluation_run_id"]),
                str(rec["evaluation_run_dir"]),
            ),
        )
        if rec["healthy"]
    ]
    by_dir: dict[str, dict[str, Any]] = {}
    by_logical: dict[tuple[Any, ...], dict[str, Any]] = {}
    for rec in healthy_evals:
        metrics = rec["metrics"]
        sample_dir = metrics.get("sample_run_dir") or rec["manifest"].get(
            "sample_run_dir"
        )
        if sample_dir:
            by_dir.setdefault(str(sample_dir), rec)
        key = (
            str(metrics.get("sample_run_id", rec["manifest"].get("sample_run_id", ""))),
            str(metrics.get("group", rec["manifest"].get("group", ""))),
            str(metrics.get("flow_id", rec["manifest"].get("flow_id", ""))),
            round(
                float(
                    metrics.get("sig2_ref", rec["manifest"].get("sig2_ref", 0.0)) or 0.0
                ),
                12,
            ),
            str(metrics.get("split", rec["manifest"].get("split", ""))),
        )
        by_logical.setdefault(key, rec)

    rows: list[dict[str, Any]] = []
    for record in sample_records:
        flow_rec = flows.get(record["flow_id"], {})
        if record["healthy"] and record["flow_id"] and not flow_rec:
            _add_anomaly(
                anomalies,
                "missing_flow_record",
                run_id=record["run_id"],
                run_dir=record["run_dir"],
                stage="sample",
                reason=f"flow_id={record['flow_id']} has no flow run record",
            )
        eval_rec = _match_evaluation(record, by_dir, by_logical)
        if record["healthy"] and eval_rec is None:
            _add_anomaly(
                anomalies,
                "missing_evaluation",
                run_id=record["run_id"],
                run_dir=record["run_dir"],
                stage="evaluate",
                reason=f"no successful evaluation found for sample {record['run_id']}",
            )
        metrics = eval_rec["metrics"] if eval_rec is not None else {}
        timings: dict[str, float] = {}
        for key in (
            "train_s",
            "gradient_s",
            "score_s",
            "inverse_s",
            "update_s",
            "denormalize_s",
            "decode_s",
            "sampling_pipeline_s",
            "e2e_s",
        ):
            value = record["timings"].get(key)
            if value is None and key == "train_s":
                value = flow_rec.get("train_s")
            timings[key] = _finite_float_or_none(value)
        metric_values = {
            key: _finite_float_or_none(metrics.get(key))
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
            )
        }
        eval_ok = bool(eval_rec is not None and eval_rec["healthy"])
        row_finite = bool(
            eval_ok and all(value is not None for value in metric_values.values())
        )
        row = {
            "split": record["split"],
            "variance": float(record["sig2_ref"]),
            "group": record["group"],
            "inflation": record["inflation"],
            "sig2_ref": float(record["sig2_ref"]),
            "sig2_actual": (
                float(record["sig2_actual"])
                if record["sig2_actual"] is not None
                else None
            ),
            "flow_id": record["flow_id"],
            "flow_model_id": flow_rec.get("model_id") or record.get("flow_model_id"),
            "flow_status": flow_rec.get("status"),
            "target_distribution": flow_rec.get("target_distribution"),
            "nll_per_dim": flow_rec.get("best_val_nll_per_dim"),
            "nll_validated_on": "same target distribution only; never ranked across targets",
            "sample_run_id": record["run_id"],
            "sample_run_dir": record["run_dir"],
            "sample_status": record["status"],
            "evaluation_run_id": (
                eval_rec["evaluation_run_id"] if eval_rec is not None else None
            ),
            "evaluation_run_dir": (
                eval_rec["evaluation_run_dir"] if eval_rec is not None else None
            ),
            "evaluation_status": (
                eval_rec["evaluation_status"] if eval_rec is not None else None
            ),
            "extractor_id": (
                metrics.get("extractor_id")
                or (
                    eval_rec["manifest"].get("extractor_id")
                    if eval_rec is not None
                    else None
                )
            ),
            "extractor_version": (
                metrics.get("extractor_version")
                or (
                    eval_rec["manifest"].get("extractor_version")
                    if eval_rec is not None
                    else None
                )
            ),
            "frechet_distance": metric_values["frechet_distance"],
            "fid": metric_values["frechet_distance"],
            "precision": metric_values["precision"],
            "recall": metric_values["recall"],
            "coverage": metric_values["coverage"],
            "reconstruction_frechet_distance": metric_values[
                "reconstruction_frechet_distance"
            ],
            "reconstruction_fid": metric_values["reconstruction_frechet_distance"],
            "extractor_weights_sha256": (
                metrics.get("extractor_weights_sha256")
                or (
                    eval_rec["manifest"].get("extractor_weights_sha256")
                    if eval_rec is not None
                    else None
                )
            ),
            "extractor_preprocessing": (
                metrics.get("extractor_preprocessing") or metrics.get("preprocessing")
            ),
            "pr_k": metrics.get("pr_k"),
            "generated_shape": metrics.get("generated_shape"),
            "n_samples": int(record["n_samples"]),
            "n_reference_samples": (
                int(metrics["n_reference_samples"])
                if metrics.get("n_reference_samples") is not None
                else None
            ),
            "base_batch_id": record["base_batch_id"],
            "base_batch_sha256": record["base_batch_sha256"],
            "y_batch_id": record["y_batch_id"],
            "artifact_id": record["artifact_id"],
            "sample_seed": record["sample_seed"],
            "timings": timings,
            "finite": row_finite,
        }
        rows.append(row)

    rows.sort(
        key=lambda row: (
            str(row["split"]),
            float(row["variance"]),
            _GROUP_ORDER.get(row["group"], 99),
            str(row["group"]),
            str(row["flow_id"]),
            str(row["sample_run_id"]),
            str(row["sample_run_dir"]),
        )
    )
    return rows


def _generate_paired_grids(
    *,
    rows: list[dict[str, Any]],
    analysis_dir: Path,
    split: str,
    max_images: int,
    anomalies: list[dict[str, Any]],
) -> list[str]:
    positive_variances = sorted(
        {
            float(row["variance"])
            for row in rows
            if row["group"] in ("B", "C")
            and float(row["variance"]) > 0.0
            and row["sample_status"] == "ok"
        }
    )
    relative_paths: list[str] = []
    # Baseline A grids for the zero-variance configuration (no paired B/C).
    zero_rows = [
        row
        for row in rows
        if row["split"] == split
        and row["group"] == "A"
        and float(row["variance"]) == 0.0
        and row["sample_status"] == "ok"
        and row.get("base_batch_id")
    ]
    for a_row in sorted(
        zero_rows,
        key=lambda row: (
            str(row["base_batch_id"]),
            str(row["sample_run_id"]),
            str(row["sample_run_dir"]),
        ),
    ):
        base_id = str(a_row["base_batch_id"])
        path = Path(a_row["sample_run_dir"]) / "generated_images.npy"
        try:
            images = np.load(path, allow_pickle=False)
        except Exception as exc:  # noqa: BLE001
            _add_anomaly(
                anomalies,
                "corrupt_generated_images",
                run_id=a_row["sample_run_id"],
                run_dir=a_row["sample_run_dir"],
                stage="summary",
                reason=f"failed to load {path}: {exc}",
            )
            continue
        filename = f"paired_{split}_sig2_0_base_{sanitize_token(base_id)}.png"
        relative = str(Path("paired") / filename)
        try:
            save_paired_image_grid(
                {"A": images},
                analysis_dir / relative,
                max_images=max_images,
                context=f"summary baseline grid base_batch_id={base_id}",
            )
        except Exception as exc:  # noqa: BLE001
            _add_anomaly(
                anomalies,
                "paired_grid_failure",
                run_id=a_row["sample_run_id"],
                run_dir=a_row["sample_run_dir"],
                stage="summary",
                reason=str(exc),
            )
            continue
        if relative not in relative_paths:
            relative_paths.append(relative)

    for variance in positive_variances:
        b_rows = [
            row
            for row in rows
            if row["split"] == split
            and row["group"] == "B"
            and float(row["variance"]) == variance
            and row["sample_status"] == "ok"
            and row.get("base_batch_id")
        ]
        for b_row in sorted(
            b_rows,
            key=lambda row: (
                str(row["base_batch_id"]),
                str(row["sample_seed"]),
                int(row["n_samples"]),
                str(row["sample_run_id"]),
                str(row["sample_run_dir"]),
            ),
        ):
            base_id = str(b_row["base_batch_id"])
            a_matches = [
                row
                for row in rows
                if row["split"] == split
                and row["group"] == "A"
                and float(row["variance"]) == 0.0
                and row["sample_status"] == "ok"
                and str(row.get("base_batch_id")) == base_id
            ]
            c_matches = [
                row
                for row in rows
                if row["split"] == split
                and row["group"] == "C"
                and float(row["variance"]) == variance
                and row["sample_status"] == "ok"
                and str(row.get("base_batch_id")) == base_id
            ]
            if not a_matches or not c_matches:
                _add_anomaly(
                    anomalies,
                    "incomplete_pair",
                    run_id=b_row["sample_run_id"],
                    run_dir=b_row["sample_run_dir"],
                    stage="summary",
                    reason=(
                        f"cannot pair A/B/C for variance {format_float(variance)} "
                        f"and base_batch_id={base_id}: "
                        f"found A={len(a_matches)}, C={len(c_matches)}"
                    ),
                )
                continue
            row_sort_key = lambda row: (
                str(row["sample_run_id"]),
                str(row["sample_run_dir"]),
            )
            a_row = min(a_matches, key=row_sort_key)
            c_row = min(c_matches, key=row_sort_key)
            shas = {
                value
                for value in (
                    a_row.get("base_batch_sha256"),
                    b_row.get("base_batch_sha256"),
                    c_row.get("base_batch_sha256"),
                )
                if value is not None
            }
            if len(shas) > 1:
                _add_anomaly(
                    anomalies,
                    "base_batch_mismatch",
                    run_id=str(base_id),
                    run_dir=str(b_row["sample_run_dir"]),
                    stage="summary",
                    reason=f"base_batch_sha256 differs across A/B/C: {sorted(shas)}",
                )
                continue
            arrays: dict[str, np.ndarray] = {}
            failed = False
            for label, source_row in (
                ("A", a_row),
                ("B", b_row),
                ("C", c_row),
            ):
                path = Path(source_row["sample_run_dir"]) / "generated_images.npy"
                try:
                    arrays[label] = np.load(path, allow_pickle=False)
                except Exception as exc:  # noqa: BLE001
                    failed = True
                    _add_anomaly(
                        anomalies,
                        "corrupt_generated_images",
                        run_id=source_row["sample_run_id"],
                        run_dir=source_row["sample_run_dir"],
                        stage="summary",
                        reason=f"failed to load {path}: {exc}",
                    )
                    break
            if failed:
                continue
            filename = (
                f"paired_{split}_sig2_{format_float(variance)}"
                f"_base_{sanitize_token(base_id)}.png"
            )
            relative = str(Path("paired") / filename)
            target = analysis_dir / relative
            try:
                save_paired_image_grid(
                    {"A": arrays["A"], "B": arrays["B"], "C": arrays["C"]},
                    target,
                    max_images=max_images,
                    context=(
                        f"summary paired grid variance={format_float(variance)} "
                        f"base_batch_id={base_id}"
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                _add_anomaly(
                    anomalies,
                    "paired_grid_failure",
                    run_id=b_row["sample_run_id"],
                    run_dir=b_row["sample_run_dir"],
                    stage="summary",
                    reason=str(exc),
                )
                continue
            if relative not in relative_paths:
                relative_paths.append(relative)
    return sorted(relative_paths)


def _build_recommendation(
    rows: list[dict[str, Any]],
    anomalies: list[dict[str, Any]],
) -> dict[str, Any]:
    baseline_rows = sorted(
        [
            row
            for row in rows
            if row["group"] == "A"
            and float(row["variance"]) == 0.0
            and row.get("frechet_distance") is not None
            and row.get("finite")
        ],
        key=lambda row: (
            str(row["split"]),
            str(row["sample_run_id"]),
            str(row["sample_run_dir"]),
        ),
    )
    baseline = baseline_rows[0] if baseline_rows else None
    baseline_fid = baseline["frechet_distance"] if baseline is not None else None
    baseline_recall = baseline["recall"] if baseline is not None else None

    positive_rows = [
        row
        for row in rows
        if row["group"] in ("B", "C")
        and float(row["variance"]) > 0.0
        and row.get("frechet_distance") is not None
        and row.get("finite")
    ]
    by_variance: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in positive_rows:
        by_variance[float(row["variance"])].append(row)

    variance_summary: list[dict[str, Any]] = []
    negative_results: list[dict[str, Any]] = []
    for variance in sorted(by_variance):
        candidates = sorted(
            by_variance[variance],
            key=lambda row: (
                float(row["frechet_distance"]),
                0 if row["group"] == "B" else 1,
                str(row["sample_run_id"]),
            ),
        )
        best = candidates[0]
        improvement = (
            None
            if baseline_fid is None
            else float(baseline_fid - best["frechet_distance"])
        )
        relative = (
            None
            if baseline_fid is None or float(baseline_fid) <= 0.0
            else float(improvement / baseline_fid)
        )
        variance_entry = {
            "variance": float(variance),
            "best_group": best["group"],
            "best_frechet_distance": float(best["frechet_distance"]),
            "best_precision": float(best["precision"]),
            "best_recall": float(best["recall"]),
            "delta_vs_A": improvement,
            "relative_delta_vs_A": relative,
            "best_sample_run_id": best["sample_run_id"],
            "best_n_samples": int(best["n_samples"]),
            "groups_evaluated": sorted(row["group"] for row in candidates),
        }
        variance_summary.append(variance_entry)
        for row in candidates:
            reasons: list[str] = []
            if baseline_fid is not None:
                delta = float(baseline_fid - row["frechet_distance"])
                if delta <= 0.0:
                    reasons.append("frechet_distance did not improve over A baseline")
            if (
                baseline_recall is not None
                and row.get("recall") is not None
                and float(row["recall"]) < float(baseline_recall) - 1e-12
            ):
                reasons.append("recall below A baseline")
            if reasons:
                negative_results.append(
                    {
                        "variance": float(variance),
                        "group": row["group"],
                        "sample_run_id": row["sample_run_id"],
                        "frechet_distance": float(row["frechet_distance"]),
                        "precision": float(row["precision"]),
                        "recall": float(row["recall"]),
                        "delta_vs_A": (
                            None
                            if baseline_fid is None
                            else float(baseline_fid - row["frechet_distance"])
                        ),
                        "reasons": reasons,
                    }
                )
    negative_results.sort(
        key=lambda entry: (
            float(entry["variance"]),
            _GROUP_ORDER.get(entry["group"], 99),
            str(entry["sample_run_id"]),
        )
    )

    rationale: list[str] = [
        (
            "Validation comparisons use the fixed extractor and a shared base batch; "
            "lower frechet_distance is better while recall/coverage tracks diversity."
        ),
        (
            "NLL is comparable only within the same target distribution and is never "
            "ranked across variances in this recommendation."
        ),
    ]
    if baseline is None:
        rationale.append("No usable zero-variance/A baseline was found.")
    if not variance_summary:
        rationale.append(
            "No usable positive-variance B/C evaluation rows were found; no "
            "positive variance range can be recommended."
        )
        return {
            "recommended_variance": None,
            "recommended_group": None,
            "recommended_positive_variances": [],
            "recommended_variance_range": None,
            "include_zero_baseline": True,
            "recommended_sample_size": None,
            "variance_summary": variance_summary,
            "negative_results": negative_results,
            "rationale": rationale,
            "anomalies_count": len(anomalies),
        }

    best_entry = min(
        variance_summary,
        key=lambda entry: (
            float(entry["best_frechet_distance"]),
            float(entry["variance"]),
        ),
    )
    tested_positive = sorted(by_variance)
    best_index = tested_positive.index(float(best_entry["variance"]))
    grid = tested_positive[
        max(0, best_index - 1) : min(len(tested_positive), best_index + 2)
    ]
    best_row = next(
        row
        for row in positive_rows
        if row["sample_run_id"] == best_entry["best_sample_run_id"]
        and row["group"] == best_entry["best_group"]
    )
    pilot_n = max(int(best_row["n_samples"]), 1)
    relative_margin = best_entry["relative_delta_vs_A"]
    if best_entry["delta_vs_A"] is not None and best_entry["delta_vs_A"] > 0.0:
        if relative_margin is not None and relative_margin >= 0.05:
            multiplier = 4
            size_reason = (
                "clear validation improvement; 4x pilot n reduces metric noise"
            )
        else:
            multiplier = 8
            size_reason = "small validation improvement; 8x pilot n improves power"
    else:
        multiplier = 4
        size_reason = (
            "no positive Frechet improvement over A; keep a modest 4x sample size "
            "for confirmation while retaining negative results"
        )
    recommended_n = int(pilot_n * multiplier)
    timings = best_row["timings"]
    per_sample_seconds = 0.0
    timing_key = "sampling_pipeline_s"
    for key in ("sampling_pipeline_s", "e2e_s"):
        value = _finite_float_or_none(timings.get(key))
        if value is not None and value >= 0.0:
            timing_key = key
            per_sample_seconds = float(value) / float(pilot_n)
            if per_sample_seconds > 0.0:
                break
    estimated_seconds = float(per_sample_seconds * recommended_n)
    if best_entry["delta_vs_A"] is None:
        rationale.append(
            f"Recommended variance {format_float(best_entry['variance'])} with "
            f"group {best_entry['best_group']} has the lowest validation "
            f"frechet_distance={best_entry['best_frechet_distance']:.6g}; "
            "A baseline Frechet was unavailable."
        )
    else:
        rationale.append(
            f"Recommended variance {format_float(best_entry['variance'])} with "
            f"group {best_entry['best_group']} achieved validation "
            f"frechet_distance={best_entry['best_frechet_distance']:.6g} "
            f"(delta_vs_A={best_entry['delta_vs_A']:.6g}, "
            f"recall={best_entry['best_recall']:.6g})."
        )
    rationale.append(
        "Formal variance scan grid "
        f"{[float(value) for value in grid]} brackets the best tested variance; "
        "retain variance 0 (group A) as the shared baseline and keep all "
        "negative results."
    )
    rationale.append(
        f"Sample-size recommendation: {recommended_n} samples ({size_reason}); "
        f"estimated sampling time {estimated_seconds:.6g}s at the measured "
        f"{per_sample_seconds:.6g}s/sample cost."
    )
    if negative_results:
        rationale.append(
            f"Retained {len(negative_results)} negative result row(s) in "
            "negative_results."
        )
    if anomalies:
        rationale.append(
            f"Retained {len(anomalies)} localized anomaly entry/entries in anomalies."
        )
    return {
        "recommended_variance": float(best_entry["variance"]),
        "recommended_group": best_entry["best_group"],
        "recommended_positive_variances": [float(value) for value in grid],
        "recommended_variance_range": {
            "min": float(min(grid)),
            "max": float(max(grid)),
            "grid": [float(value) for value in grid],
        },
        "include_zero_baseline": True,
        "recommended_sample_size": {
            "pilot_n_samples": pilot_n,
            "multiplier": multiplier,
            "recommended_n_samples": recommended_n,
            "estimated_seconds_per_sample": per_sample_seconds,
            "estimated_sampling_seconds": estimated_seconds,
            "basis": size_reason,
            "timing_key": timing_key,
        },
        "variance_summary": variance_summary,
        "negative_results": negative_results,
        "rationale": rationale,
        "anomalies_count": len(anomalies),
    }


def _sort_anomalies(anomalies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[tuple[str, ...], dict[str, Any]] = {}
    for entry in anomalies:
        key = (
            str(entry.get("kind", "")),
            str(entry.get("stage", "")),
            str(entry.get("run_id", "")),
            str(entry.get("run_dir", "")),
            str(entry.get("reason", "")),
        )
        unique.setdefault(key, entry)
    return [unique[key] for key in sorted(unique)]


def _unique_row_values(rows: list[dict[str, Any]], key: str) -> Any:
    unique: dict[str, Any] = {}
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        token = (
            json.dumps(value, sort_keys=True) if isinstance(value, dict) else str(value)
        )
        unique.setdefault(token, value)
    values = [unique[token] for token in sorted(unique)]
    if not values:
        return None
    return values[0] if len(values) == 1 else values


def _build_protocol(
    rows: list[dict[str, Any]], *, dataset: str, split: str
) -> dict[str, Any]:
    n_reference = _unique_row_values(rows, "n_reference_samples")
    pr_k = _unique_row_values(rows, "pr_k")
    return {
        "dataset": dataset,
        "split": str(split),
        "split_role": (
            "validation split used for variance/group selection and cost "
            "estimation; test split reserved for final evaluation"
        ),
        "reference_split": str(split),
        "reference_set": "held-out real split images",
        "reference_convention": (
            "same preprocessing applied to real reference, reconstructed and "
            "generated images; reference count recorded per evaluation"
        ),
        "n_reference_samples": n_reference,
        "test_reserved_for_final": True,
        "extractor_id": _unique_row_values(rows, "extractor_id"),
        "extractor_version": _unique_row_values(rows, "extractor_version"),
        "extractor_weights_sha256": _unique_row_values(
            rows, "extractor_weights_sha256"
        ),
        "preprocessing": _unique_row_values(rows, "extractor_preprocessing"),
        "cross_dataset_metric_comparison": False,
        "metric_interpretation": (
            "MNIST and CIFAR-10 use different fixed extractors; metrics are "
            "interpreted separately within each dataset and never compared "
            "across datasets."
        ),
        "pr_k": pr_k,
        "metric_fields": [
            "frechet_distance",
            "precision",
            "recall",
            "coverage",
            "reconstruction_frechet_distance",
        ],
        "metric_aliases": {
            "fid": "frechet_distance",
            "reconstruction_fid": "reconstruction_frechet_distance",
        },
    }


def _build_validation_selection_basis(
    rows: list[dict[str, Any]], *, dataset: str, split: str
) -> dict[str, Any]:
    variances = sorted({float(row["variance"]) for row in rows})
    groups = sorted({str(row["group"]) for row in rows})
    n_samples = _unique_row_values(rows, "n_samples")
    n_reference = _unique_row_values(rows, "n_reference_samples")
    return {
        "dataset": dataset,
        "split": str(split),
        "purpose": (
            "Validation split selects variance/group and estimates generation "
            "cost; test split is reserved for final comparison."
        ),
        "primary_metric": "frechet_distance",
        "lower_is_better": [
            "frechet_distance",
            "fid",
            "reconstruction_frechet_distance",
            "reconstruction_fid",
        ],
        "diversity_metric": "recall",
        "diversity_alias": "coverage",
        "variances_tested": variances,
        "groups": groups,
        "n_samples": n_samples,
        "n_reference_samples": n_reference,
        "preprocessing_convention": (
            "fixed in extractor meta.json; CIFAR-10 uses deterministic "
            "clip->rint->uint8 before fixed Inception-v3 features"
            if dataset == "cifar10"
            else "fixed MNIST CNN preprocessing in extractor meta.json"
        ),
        "reference_set_convention": (
            "held-out split images; val for pilot/selection, test reserved"
        ),
        "formal_comparison_note": (
            "Formal comparisons fix extractor version/weights, preprocessing, "
            "reference split and sample count; recommended sample size is "
            "reported in recommended_sample_size."
        ),
    }


def _build_generation_cost_estimate(
    recommendation: dict[str, Any],
) -> dict[str, Any]:
    recommended = recommendation.get("recommended_sample_size")
    if not isinstance(recommended, dict):
        recommended = {}
    return {
        "pilot_n_samples": recommended.get("pilot_n_samples"),
        "multiplier": recommended.get("multiplier"),
        "recommended_n_samples": recommended.get("recommended_n_samples"),
        "estimated_seconds_per_sample": recommended.get("estimated_seconds_per_sample"),
        "estimated_sampling_seconds": recommended.get("estimated_sampling_seconds"),
        "basis": recommended.get("timing_key") or "sampling_pipeline_s",
        "size_basis": recommended.get("basis"),
        "note": (
            "Estimated from measured pilot sampling timings divided by pilot "
            "sample count and scaled to the recommended formal sample size."
        ),
    }


def collect_pilot_summary(
    output_root: Path | str,
    *,
    dataset: str = "mnist",
    latent_dim: int = 32,
    seed: int = 0,
    split: str = "val",
    preset: str | None = None,
) -> dict[str, Any]:
    """Collect pilot flow/sample/evaluation records without writing anything."""
    normalized_dataset = normalize_dataset_name(dataset)
    anomalies: list[dict[str, Any]] = []
    flows = _scan_flow_records(
        Path(output_root),
        dataset=normalized_dataset,
        latent_dim=int(latent_dim),
        seed=int(seed),
        anomalies=anomalies,
    )
    sample_records = _scan_sample_records(
        Path(output_root),
        dataset=normalized_dataset,
        latent_dim=int(latent_dim),
        seed=int(seed),
        split_filter=split,
        anomalies=anomalies,
    )
    eval_records = _scan_evaluation_records(
        Path(output_root),
        dataset=normalized_dataset,
        latent_dim=int(latent_dim),
        seed=int(seed),
        split_filter=split,
        anomalies=anomalies,
    )

    base_shas: dict[str, set[str]] = defaultdict(set)
    base_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in sample_records:
        base_id = record.get("base_batch_id")
        base_sha = record.get("base_batch_sha256")
        if base_id and base_sha:
            base_shas[str(base_id)].add(str(base_sha))
            base_runs[str(base_id)].append(record)
    for base_id, shas in sorted(base_shas.items()):
        if len(shas) > 1:
            runs = sorted(base_runs[base_id], key=lambda rec: rec["run_dir"])
            _add_anomaly(
                anomalies,
                "base_batch_mismatch",
                run_id=base_id,
                run_dir=runs[0]["run_dir"],
                stage="sample",
                reason=(
                    f"groups share base_batch_id={base_id} with differing "
                    f"base_batch_sha256 values: {sorted(shas)}"
                ),
            )

    for flow_id, flow_rec in sorted(flows.items()):
        if not flow_rec["healthy"]:
            continue
        matching = [record for record in sample_records if record["flow_id"] == flow_id]
        if not matching:
            _add_anomaly(
                anomalies,
                "missing_sample",
                run_id=flow_id,
                run_dir=flow_rec["run_dir"],
                stage="sample",
                reason="trained flow has no matching sample run",
            )
    rows = _build_rows(sample_records, flows, eval_records, anomalies)
    for row in rows:
        if row["evaluation_status"] == "ok" and not row["finite"]:
            _add_anomaly(
                anomalies,
                "nonfinite_metrics",
                run_id=str(row["sample_run_id"]),
                run_dir=str(row["sample_run_dir"]),
                stage="evaluate",
                reason="row metrics are missing or non-finite",
            )
    anomalies = _sort_anomalies(anomalies)
    if preset is None:
        preset = {
            "mnist": PRESET_MNIST_PILOT,
            "cifar10": PRESET_CIFAR10_PILOT,
        }.get(normalized_dataset, f"{normalized_dataset}-pilot")
    return {
        "schema_version": 1,
        "preset": str(preset),
        "dataset": normalized_dataset,
        "D": int(latent_dim),
        "seed": int(seed),
        "split": str(split),
        "rows": rows,
        "anomalies": anomalies,
        "nll_policy": dict(NLL_POLICY),
        "protocol": _build_protocol(rows, dataset=normalized_dataset, split=str(split)),
        "validation_selection_basis": _build_validation_selection_basis(
            rows, dataset=normalized_dataset, split=str(split)
        ),
    }


def summarize_pilot(
    output_root: Path | str,
    analysis_root: Path | str = DEFAULT_ANALYSIS_ROOT,
    *,
    dataset: str = "mnist",
    latent_dim: int = 32,
    seed: int = 0,
    split: str = "val",
    report_tag: str | None = None,
    png_max_images: int = 16,
    preset: str | None = None,
) -> dict[str, Any]:
    """Read-only summary: build tables/grids and write them under analysis_root."""
    normalized_dataset = normalize_dataset_name(dataset)
    tag = report_tag or default_report_tag(
        normalized_dataset, int(latent_dim), int(seed)
    )
    report_dir = Path(analysis_root) / tag
    summary = collect_pilot_summary(
        output_root,
        dataset=normalized_dataset,
        latent_dim=int(latent_dim),
        seed=int(seed),
        split=split,
        preset=preset,
    )
    summary["output_root"] = str(Path(output_root))
    summary["report_tag"] = tag
    paired_grids = _generate_paired_grids(
        rows=summary["rows"],
        analysis_dir=report_dir,
        split=str(split),
        max_images=int(png_max_images),
        anomalies=summary["anomalies"],
    )
    summary["anomalies"] = _sort_anomalies(summary["anomalies"])
    summary["paired_grids"] = paired_grids
    summary["recommendation"] = _build_recommendation(
        summary["rows"], summary["anomalies"]
    )
    summary["generation_cost_estimate"] = _build_generation_cost_estimate(
        summary["recommendation"]
    )
    summary["variances"] = sorted({float(row["variance"]) for row in summary["rows"]})
    report_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report_dir / "summary.json", summary)
    csv_rows = []
    for row in summary["rows"]:
        timings = row.get("timings") or {}
        csv_rows.append(
            {
                "split": row.get("split"),
                "variance": row.get("variance"),
                "group": row.get("group"),
                "inflation": row.get("inflation"),
                "sig2_ref": row.get("sig2_ref"),
                "sig2_actual": row.get("sig2_actual"),
                "flow_id": row.get("flow_id"),
                "target_distribution": row.get("target_distribution"),
                "nll_per_dim": row.get("nll_per_dim"),
                "sample_run_id": row.get("sample_run_id"),
                "sample_status": row.get("sample_status"),
                "evaluation_run_id": row.get("evaluation_run_id"),
                "evaluation_status": row.get("evaluation_status"),
                "extractor_id": row.get("extractor_id"),
                "extractor_version": row.get("extractor_version"),
                "extractor_weights_sha256": row.get("extractor_weights_sha256"),
                "frechet_distance": row.get("frechet_distance"),
                "fid": row.get("fid"),
                "precision": row.get("precision"),
                "recall": row.get("recall"),
                "coverage": row.get("coverage"),
                "reconstruction_frechet_distance": row.get(
                    "reconstruction_frechet_distance"
                ),
                "reconstruction_fid": row.get("reconstruction_fid"),
                "n_samples": row.get("n_samples"),
                "n_reference_samples": row.get("n_reference_samples"),
                "train_s": timings.get("train_s"),
                "gradient_s": timings.get("gradient_s"),
                "score_s": timings.get("score_s"),
                "inverse_s": timings.get("inverse_s"),
                "update_s": timings.get("update_s"),
                "denormalize_s": timings.get("denormalize_s"),
                "decode_s": timings.get("decode_s"),
                "sampling_pipeline_s": timings.get("sampling_pipeline_s"),
                "e2e_s": timings.get("e2e_s"),
                "base_batch_id": row.get("base_batch_id"),
                "base_batch_sha256": row.get("base_batch_sha256"),
                "y_batch_id": row.get("y_batch_id"),
            }
        )
    rows_to_csv(
        report_dir / "metrics_table.csv",
        csv_rows,
        columns=list(SUMMARY_CSV_COLUMNS),
    )
    return summary


# ---------------------------------------------------------------------------
# Pilot orchestration
# ---------------------------------------------------------------------------


def _append_reuse_flags(args: list[str], *, force: bool) -> list[str]:
    return [*args, "--force" if force else "--skip-existing"]


def _run_abc_pilot(
    options: dict[str, Any], *, dataset: str, preset: str
) -> dict[str, Any]:
    """Run one A–C pilot stage graph for MNIST or CIFAR-10."""
    from .cli import main as cli_main

    dataset = normalize_dataset_name(dataset)
    if dataset not in ("mnist", "cifar10"):
        raise ExperimentError(f"unsupported pilot dataset: {dataset!r}")
    requested_dataset = options.get("dataset")
    if requested_dataset is not None:
        requested_name = normalize_dataset_name(requested_dataset)
        if requested_name != dataset:
            raise ExperimentError(
                f"preset '{preset}' supports dataset={dataset!r} only, "
                f"got {requested_dataset!r}"
            )
    latent_dim = int(options.get("latent_dim", 32))
    seed = int(options.get("seed", 0))
    variances = parse_variances(options.get("variances"))
    output_root = Path(options.get("output_root", DEFAULT_OUTPUT_ROOT))
    logs_root = Path(options.get("logs_root", "logs/jobs"))
    analysis_root = Path(options.get("analysis_root", DEFAULT_ANALYSIS_ROOT))
    split = str(options.get("split", "val"))
    if split not in ("val", "test"):
        raise ExperimentError(f"unsupported pilot split: {split!r}")
    job_tag = options.get("job_tag")
    worker = options.get("worker")
    device = str(options.get("device", "auto"))
    force = bool(options.get("force", False))
    layout = Layout(output_root)
    n_samples = int(256 if options.get("n_samples") is None else options["n_samples"])
    if n_samples < 1:
        raise ExperimentError(f"n_samples must be positive, got {n_samples}")
    sample_seed = (
        seed if options.get("sample_seed") is None else int(options["sample_seed"])
    )
    split_seed = int(options.get("split_seed", 1224))
    val_fraction = float(options.get("val_fraction", 0.1))
    data_root = str(options.get("data_root") or DEFAULT_DATA_ROOT)
    default_extractor_id = (
        "mnist_cnn_v1" if dataset == "mnist" else "cifar10_inception_v3"
    )
    extractor_id = str(options.get("extractor_id") or default_extractor_id)
    extractor_dir_arg = options.get("extractor_dir")
    codec_dir_arg = options.get("codec_dir")
    failures: list[dict[str, Any]] = []

    def _common_remote_args() -> list[str]:
        args = ["--output-root", str(output_root), "--logs-root", str(logs_root)]
        if job_tag is not None:
            args.extend(["--job-tag", str(job_tag)])
        if worker is not None:
            args.extend(["--worker", str(worker)])
        args.extend(["--device", device])
        return args

    def _run_stage(stage: str, args: list[str], label: str) -> int:
        code = int(cli_main(args) or 0)
        if code != 0:
            failures.append(
                {"stage": stage, "label": label, "cli_args": args, "exit_code": code}
            )
        return code

    # 1. Frozen feature extractor.
    if extractor_dir_arg is not None:
        extractor_dir = Path(extractor_dir_arg)
        if not extractor_dir.is_dir():
            raise ExperimentError(
                f"extractor directory does not exist: {extractor_dir}"
            )
    else:
        if dataset == "mnist":
            extractor_args = [
                "prepare-extractor",
                "--dataset",
                "mnist",
                "--name",
                extractor_id,
                "--seed",
                str(seed),
                "--split-seed",
                str(split_seed),
                "--val-fraction",
                str(val_fraction),
                "--data-root",
                data_root,
                "--epochs",
                str(int(options.get("extractor_epochs", 10))),
                "--batch-size",
                str(int(options.get("extractor_batch_size", 128))),
                "--learning-rate",
                str(float(options.get("extractor_learning_rate", 1e-3))),
                *_common_remote_args(),
            ]
            for flag, key in (
                ("--max-train-samples", "max_train_samples"),
                ("--max-val-samples", "max_val_samples"),
                ("--max-test-samples", "max_test_samples"),
            ):
                if options.get(key) is not None:
                    extractor_args.extend([flag, str(int(options[key]))])
        else:
            extractor_args = [
                "prepare-extractor",
                "--dataset",
                dataset,
                "--name",
                extractor_id,
                *_common_remote_args(),
            ]
            if options.get("inception_weights") is not None:
                extractor_args.extend(
                    ["--inception-weights", str(options["inception_weights"])]
                )
        extractor_args = _append_reuse_flags(extractor_args, force=force)
        if _run_stage("extractor", extractor_args, "extractor") != 0:
            raise ExperimentError(
                f"pilot extractor stage failed; see {layout.extractor_dir(extractor_id)}"
            )
        extractor_dir = layout.extractor_dir(extractor_id)

    # 2. Frozen codec and latents.
    if codec_dir_arg is not None:
        codec_dir = Path(codec_dir_arg)
        if not codec_dir.is_dir():
            raise ExperimentError(f"codec directory does not exist: {codec_dir}")
    else:
        codec_args = [
            "train-codec",
            "--dataset",
            dataset,
            "--latent-dim",
            str(latent_dim),
            "--seed",
            str(seed),
            "--split-seed",
            str(split_seed),
            "--val-fraction",
            str(val_fraction),
            "--data-root",
            data_root,
            "--hidden-dims",
            str(options.get("codec_hidden_dims", "256,128")),
            "--epochs",
            str(int(options.get("codec_epochs", 10))),
            "--batch-size",
            str(int(options.get("codec_batch_size", 128))),
            "--learning-rate",
            str(float(options.get("codec_learning_rate", 1e-3))),
            *_common_remote_args(),
        ]
        for flag, key in (
            ("--max-train-samples", "max_train_samples"),
            ("--max-val-samples", "max_val_samples"),
            ("--max-test-samples", "max_test_samples"),
        ):
            if options.get(key) is not None:
                codec_args.extend([flag, str(int(options[key]))])
        codec_args = _append_reuse_flags(codec_args, force=force)
        if _run_stage("codec", codec_args, "codec") != 0:
            raise ExperimentError(
                f"pilot codec stage failed; see "
                f"{layout.codec_dir(dataset, latent_dim, seed)}"
            )
        codec_dir = layout.codec_dir(dataset, latent_dim, seed)

    # 3. Flows: A once; one IID flow per positive variance; sigma2=0 reuses A.
    flow_common = [
        "train-flow",
        "--dataset",
        dataset,
        "--latent-dim",
        str(latent_dim),
        "--seed",
        str(seed),
        "--epochs",
        str(int(options.get("flow_epochs", 10))),
        "--batch-size",
        str(int(options.get("flow_batch_size", 128))),
        "--hidden-dim",
        str(int(options.get("flow_hidden_dim", 64))),
        "--n-layers",
        str(int(options.get("flow_n_layers", 4))),
        "--lr",
        str(float(options.get("flow_learning_rate", 1e-3))),
        "--codec-dir",
        str(codec_dir),
        *_common_remote_args(),
    ]
    if options.get("flow_max_steps") is not None:
        flow_common.extend(["--max-steps", str(int(options["flow_max_steps"]))])
    for flag, key in (
        ("--max-train-samples", "flow_max_train_samples"),
        ("--max-val-samples", "flow_max_val_samples"),
    ):
        if options.get(key) is not None:
            flow_common.extend([flag, str(int(options[key]))])
    if options.get("noise_seed") is not None:
        flow_common.extend(["--noise-seed", str(int(options["noise_seed"]))])
    flow_common = _append_reuse_flags(flow_common, force=force)

    flow_a_id = default_flow_id(dataset, latent_dim, seed)
    flow_status: dict[str, int] = {}
    flow_status[flow_a_id] = _run_stage(
        "flow", [*flow_common, "--inflation", "none"], f"A_seed{seed}"
    )
    positive_variances = [value for value in variances if value > 0.0]
    for variance in positive_variances:
        flow_id = default_flow_id(
            dataset, latent_dim, seed, inflation="iid", sig2=variance
        )
        flow_status[flow_id] = _run_stage(
            "flow",
            [*flow_common, "--inflation", "iid", "--variance", str(variance)],
            f"B_sig2_{format_float(variance)}",
        )

    # 4. Sampling: A baseline once, then B/C paired on the shared base vector.
    sample_common = [
        "sample",
        "--dataset",
        dataset,
        "--latent-dim",
        str(latent_dim),
        "--seed",
        str(seed),
        "--n-samples",
        str(n_samples),
        "--sample-seed",
        str(sample_seed),
        "--split",
        split,
        "--batch-size",
        str(int(options.get("sample_batch_size", 256))),
        "--png-max-images",
        str(int(options.get("png_max_images", 16))),
        "--codec-dir",
        str(codec_dir),
        *_common_remote_args(),
    ]
    sample_common = _append_reuse_flags(sample_common, force=force)
    base_batch_id = make_base_batch_id(latent_dim, n_samples, sample_seed)

    sample_ok: dict[tuple[str, float], bool] = {}
    A_flow_dir = layout.flow_dir(dataset, latent_dim, seed, flow_a_id)
    if flow_status.get(flow_a_id, 1) == 0:
        code = _run_stage(
            "sample",
            [
                *sample_common,
                "--group",
                "A",
                "--flow-dir",
                str(A_flow_dir),
            ],
            "A_sig2_0",
        )
        sample_ok[("A", 0.0)] = code == 0
    else:
        sample_ok[("A", 0.0)] = False

    for variance in positive_variances:
        flow_id = default_flow_id(
            dataset, latent_dim, seed, inflation="iid", sig2=variance
        )
        flow_dir = layout.flow_dir(dataset, latent_dim, seed, flow_id)
        if flow_status.get(flow_id, 1) != 0:
            sample_ok[("B", variance)] = False
            sample_ok[("C", variance)] = False
            continue
        for group in ("B", "C"):
            code = _run_stage(
                "sample",
                [
                    *sample_common,
                    "--group",
                    group,
                    "--inflation",
                    "iid",
                    "--variance",
                    str(variance),
                    "--flow-dir",
                    str(flow_dir),
                ],
                f"{group}_sig2_{format_float(variance)}",
            )
            sample_ok[(group, variance)] = code == 0

    # 5. Evaluation on the validation split through the unified evaluate CLI.
    def _sample_run_dir(group: str, variance: float) -> Path:
        flow_id = (
            flow_a_id
            if group == "A"
            else default_flow_id(
                dataset, latent_dim, seed, inflation="iid", sig2=variance
            )
        )
        y_batch_id = make_y_batch_id(flow_id, base_batch_id)
        artifact_id = make_sample_artifact_id(group, split)
        return layout.sample_dir(
            dataset, latent_dim, seed, flow_id, y_batch_id, artifact_id
        )

    eval_common = [
        "evaluate",
        "--pr-k",
        str(int(options.get("pr_k", 3))),
        "--chunk-size",
        str(int(options.get("chunk_size", 1024))),
        "--batch-size",
        str(int(options.get("eval_batch_size", 256))),
        "--data-root",
        data_root,
        "--output-root",
        str(output_root),
        "--logs-root",
        str(logs_root),
        "--device",
        device,
    ]
    if job_tag is not None:
        eval_common.extend(["--job-tag", str(job_tag)])
    if worker is not None:
        eval_common.extend(["--worker", str(worker)])
    if extractor_dir_arg is not None:
        eval_common.extend(["--extractor-dir", str(extractor_dir)])
    else:
        eval_common.extend(["--extractor-id", extractor_id])
    if options.get("eval_memory_check") is False:
        eval_common.append("--no-memory-check")
    eval_common = _append_reuse_flags(eval_common, force=force)

    eval_jobs: list[tuple[str, float]] = [("A", 0.0)]
    for variance in positive_variances:
        eval_jobs.extend([("B", variance), ("C", variance)])
    for group, variance in eval_jobs:
        if not sample_ok.get((group, variance), False):
            continue
        sample_run_dir = _sample_run_dir(group, variance)
        _run_stage(
            "evaluate",
            [*eval_common, "--run-dir", str(sample_run_dir)],
            f"{group}_sig2_{format_float(variance)}",
        )

    # 6. Read-only summary and analysis outputs.
    summary = summarize_pilot(
        output_root,
        analysis_root,
        dataset=dataset,
        latent_dim=latent_dim,
        seed=seed,
        split=split,
        report_tag=options.get("report_tag"),
        png_max_images=int(options.get("png_max_images", 16)),
        preset=preset,
    )
    tag = summary["report_tag"]
    exit_code = 0 if not failures and not summary.get("anomalies") else 1
    return {
        "exit_code": exit_code,
        "summary": summary,
        "report_dir": str(Path(analysis_root) / tag),
        "stage_failures": failures,
    }


def run_mnist_pilot(options: dict[str, Any]) -> dict[str, Any]:
    """Run the MNIST A–C pilot stages and write a read-only summary."""
    requested = options.get("dataset")
    if requested is not None and normalize_dataset_name(requested) != "mnist":
        raise ExperimentError(
            f"preset '{PRESET_MNIST_PILOT}' supports dataset='mnist' only, "
            f"got {requested!r}"
        )
    return _run_abc_pilot(options, dataset="mnist", preset=PRESET_MNIST_PILOT)


def run_cifar10_pilot(options: dict[str, Any]) -> dict[str, Any]:
    """Run the CIFAR-10 A–C pilot stages and write a read-only summary."""
    requested = options.get("dataset")
    if requested is not None and normalize_dataset_name(requested) != "cifar10":
        raise ExperimentError(
            f"preset '{PRESET_CIFAR10_PILOT}' supports dataset='cifar10' only, "
            f"got {requested!r}"
        )
    return _run_abc_pilot(options, dataset="cifar10", preset=PRESET_CIFAR10_PILOT)


# ---------------------------------------------------------------------------
# MNIST full-mechanism preset (ticket #19)
# ---------------------------------------------------------------------------


_FULL_TRAINING_OPTION_KEYS: tuple[str, ...] = (
    "extractor_seed",
    "extractor_epochs",
    "extractor_batch_size",
    "extractor_learning_rate",
    "codec_hidden_dims",
    "codec_epochs",
    "codec_batch_size",
    "codec_learning_rate",
    "codec_activation",
    "flow_epochs",
    "flow_max_steps",
    "flow_batch_size",
    "flow_hidden_dim",
    "flow_n_layers",
    "flow_learning_rate",
    "flow_max_train_samples",
    "flow_max_val_samples",
    "noise_seed",
    "sample_batch_size",
    "eval_batch_size",
    "chunk_size",
    "pr_k",
    "png_max_images",
    "max_train_samples",
    "max_val_samples",
    "max_test_samples",
    "eval_memory_check",
    "memory_quantile",
    "memory_max_cases",
    "memory_train_samples",
)


def _full_training_options(options: dict[str, Any]) -> dict[str, Any]:
    training: dict[str, Any] = {}
    for key in _FULL_TRAINING_OPTION_KEYS:
        if key in options and options[key] is not None:
            training[key] = options[key]
    if "eval_memory_check" in options and options["eval_memory_check"] is not None:
        training["eval_memory_check"] = bool(options["eval_memory_check"])
    return training


def _full_runtime_overrides(options: dict[str, Any]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for key in ("extractor_dir", "codec_dir", "geometry_dir", "sample_seed"):
        value = options.get(key)
        if value is not None:
            overrides[key] = str(value)
    return overrides


def build_full_eval_args(
    *,
    sample_dir: Path,
    eval_id: str,
    evaluation_cfg: dict[str, Any],
    training: dict[str, Any],
    data_root: str,
    remote_args: list[str],
    reuse_flag: str,
    extractor_dir_arg: str | Path | None,
    extractor_dir: Path,
    extractor_id: str,
) -> list[str]:
    """Build one full-preset evaluate CLI invocation from the locked protocol."""
    args: list[str] = [
        "evaluate",
        "--run-dir",
        str(sample_dir),
        "--eval-id",
        eval_id,
        "--pr-k",
        str(int(evaluation_cfg.get("pr_k", 3))),
        "--chunk-size",
        str(int(evaluation_cfg.get("chunk_size", 1024))),
        "--batch-size",
        str(int(evaluation_cfg.get("batch_size", 256))),
        "--png-max-images",
        str(int(training.get("png_max_images", 16))),
        "--data-root",
        data_root,
        *remote_args,
        reuse_flag,
    ]
    if extractor_dir_arg is not None:
        args.extend(["--extractor-dir", str(extractor_dir)])
    else:
        args.extend(["--extractor-id", extractor_id])
    if not bool(evaluation_cfg.get("memory_check", False)):
        args.append("--no-memory-check")
    else:
        if evaluation_cfg.get("memory_quantile") is not None:
            args.extend(
                [
                    "--memory-quantile",
                    str(float(evaluation_cfg["memory_quantile"])),
                ]
            )
        if evaluation_cfg.get("memory_max_cases") is not None:
            args.extend(
                [
                    "--memory-max-cases",
                    str(int(evaluation_cfg["memory_max_cases"])),
                ]
            )
        if evaluation_cfg.get("memory_train_samples") is not None:
            args.extend(
                [
                    "--memory-train-samples",
                    str(int(evaluation_cfg["memory_train_samples"])),
                ]
            )
    return args


def _append_max_sample_flags(
    args: list[str], training: dict[str, Any], *, prefixes: dict[str, str]
) -> None:
    for source_key, flag in prefixes.items():
        value = training.get(source_key)
        if value is not None:
            args.extend([flag, str(int(value))])


def _read_codec_manifest_fields(codec_dir: Path) -> dict[str, Any]:
    try:
        manifest = load_manifest(codec_dir)
    except Exception:  # noqa: BLE001 - downstream validation reports missing artifacts
        return {}
    return {
        "codec_id": manifest.get("codec_id")
        or manifest.get("model_id")
        or manifest.get("codec_model_id"),
        "normalization_id": manifest.get("normalization_id"),
        "split_id": manifest.get("split_id"),
        "weights_hash": manifest.get("codec_weights_hash"),
    }


def _select_pair_geometry(
    layout: Layout,
    *,
    protocol: dict[str, Any],
    dim: int,
    seed: int,
    codec_dir: Path,
    override_dir: Path | None,
    dataset: str = "mnist",
) -> dict[str, Any]:
    from .protocol import (
        collect_referenced_geometry_ids,
        discover_geometry_summaries,
        read_geometry_summary,
        select_geometry_summary,
    )

    if override_dir is not None:
        summary = read_geometry_summary(
            override_dir, dataset=dataset, dim=dim, seed=seed
        )
        return summary
    summaries = discover_geometry_summaries(layout, dataset=dataset, dim=dim, seed=seed)
    codec_fields = _read_codec_manifest_fields(codec_dir)
    references = collect_referenced_geometry_ids(layout.root, dataset).get(
        (int(dim), int(seed)), {}
    )
    selected = select_geometry_summary(
        summaries,
        referenced_ids=references,
        codec_id=codec_fields.get("codec_id"),
        normalization_id=codec_fields.get("normalization_id"),
        split_id=codec_fields.get("split_id"),
    )
    if selected is None:
        missing = f"no geometry run found under {layout.root / 'geometry' / dataset / f'D_{dim}' / f'seed_{seed}'}"
        return {
            "geometry_id": None,
            "geometry_dir": None,
            "status": "missing",
            "reason": missing,
            "d_est": None,
            "d_used": None,
            "relative_codim": None,
            "rounding_rule": None,
            "k_values": None,
            "reference_k": None,
            "evaluable": False,
            "problems": [],
        }
    return selected


def _dry_run_full(
    options: dict[str, Any],
    protocol: dict[str, Any],
    *,
    dataset: str,
    preset: str,
    pairs: list[tuple[int, int]],
    output_root: Path,
    logs_root: Path,
    job_tag: str,
    worker_label: str,
    device: str,
    evaluate_test: bool,
) -> list[str]:
    commands: list[str] = []
    layout = Layout(output_root)
    training = protocol["training"]
    split_seed = protocol["split"]["split_seed"]
    val_fraction = protocol["split"]["val_fraction"]
    data_root = protocol["data_root"]
    extractor_id = protocol["extractor"]["id"]
    geometry = protocol["geometry"]

    def emit(text: str) -> None:
        commands.append(text)
        print(f"dry_run {text}")

    if options.get("extractor_dir") is None:
        if dataset == "mnist":
            emit(
                "command: prepare-extractor --dataset mnist --name "
                f"{extractor_id} --seed {training.get('extractor_seed', 0)} "
                f"--split-seed {split_seed} --val-fraction {val_fraction} "
                f"--data-root {data_root} --output-root {output_root} "
                f"--logs-root {logs_root} --job-tag {job_tag} --worker {worker_label} "
                f"--device {device} --skip-existing"
            )
        else:
            weights_note = ""
            if options.get("inception_weights") is not None:
                weights_note = f" --inception-weights {options['inception_weights']}"
            emit(
                "command: prepare-extractor --dataset cifar10 --name "
                f"{extractor_id}{weights_note} --output-root {output_root} "
                f"--logs-root {logs_root} --job-tag {job_tag} --worker {worker_label} "
                f"--device {device} --skip-existing"
            )
    for dim, seed in pairs:
        emit(f"pair D={dim} seed={seed}")
        emit(
            f"command: train-codec --dataset {dataset} --latent-dim {dim} "
            f"--seed {seed} --codec-dir {layout.codec_dir(dataset, dim, seed)} "
            f"--output-root {output_root} --skip-existing"
        )
        if options.get("geometry_dir") is not None:
            emit(f"command: geometry reuse --geometry-dir {options['geometry_dir']}")
        else:
            emit(
                f"command: geometry --dataset {dataset} --latent-dim {dim} "
                f"--seed {seed} --k-list "
                f"{','.join(str(k) for k in geometry['k_values'])} "
                f"--reference-k {geometry['reference_k']} "
                f"--rounding-rule {geometry['rounding_rule']} "
                f"--output-root {output_root} --skip-existing"
            )
        emit(
            f"command: train-flow --dataset {dataset} --latent-dim {dim} "
            f"--seed {seed} --inflation none --output-root {output_root} "
            f"--logs-root {logs_root} --job-tag {job_tag} "
            f"--worker {worker_label} --device {device} --skip-existing"
        )
        for variance in protocol["variances"]:
            if variance <= 0.0:
                continue
            emit(
                f"command: train-flow --dataset {dataset} --latent-dim {dim} "
                f"--seed {seed} --inflation iid --variance {variance} "
                f"--output-root {output_root} --skip-existing"
            )
            emit(
                f"command: sample/evaluate D={dim} seed={seed} variance={variance} "
                "groups=A,B,C,F(alpha="
                + ",".join(str(a) for a in protocol["alphas"])
                + "),pca_B split=val"
            )
            for match_mode in protocol["match_modes"]:
                emit(
                    f"command: train-flow --dataset {dataset} --latent-dim {dim} "
                    f"--seed {seed} --inflation nid --variance {variance} "
                    f"--match-mode {match_mode} --output-root {output_root} "
                    "--skip-existing"
                )
                emit(
                    f"command: sample/evaluate D={dim} seed={seed} variance={variance} "
                    f"match_mode={match_mode} groups=D,E(alpha="
                    + ",".join(str(a) for a in protocol["alphas"])
                    + "),pca_D split=val"
                )
        if evaluate_test:
            emit(
                f"command: sample/evaluate D={dim} seed={seed} split=test "
                "--evaluate-test final evaluation only"
            )
    return commands


def _run_full_experiment(
    options: dict[str, Any], *, dataset: str, preset: str
) -> dict[str, Any]:
    """Run a full A-F matrix for one dataset, persistence and read-only summary."""
    from .artifacts import get_job_tag
    from .cli import main as cli_main
    from .protocol import (
        ProtocolError,
        build_cifar10_protocol,
        build_full_plan,
        build_mnist_protocol,
        ensure_protocol,
        make_full_eval_id,
        read_geometry_summary,
        resolve_worker_config,
        shard_matrix_pairs,
    )

    dataset = normalize_dataset_name(dataset)
    requested_dataset = options.get("dataset")
    if (
        requested_dataset is not None
        and normalize_dataset_name(requested_dataset) != dataset
    ):
        raise ExperimentError(
            f"preset '{preset}' supports dataset={dataset!r} only, "
            f"got {requested_dataset!r}"
        )
    output_root = Path(options.get("output_root", DEFAULT_OUTPUT_ROOT))
    logs_root = Path(options.get("logs_root", "logs/jobs"))
    analysis_root = Path(options.get("analysis_root", DEFAULT_ANALYSIS_ROOT))
    job_tag = str(options.get("job_tag") or get_job_tag(None))
    device = str(options.get("device", "auto"))
    force = bool(options.get("force", False))
    reuse_flag = "--force" if force else "--skip-existing"
    evaluate_test = bool(options.get("evaluate_test", False))
    split_option = str(options.get("split", "val") or "val")
    if split_option == "test" and not evaluate_test:
        raise ExperimentError(
            f"{preset} reserves the test split for final evaluation; pass "
            "--evaluate-test to run the explicit test evaluation stage"
        )
    layout = Layout(output_root)
    training = _full_training_options(options)
    runtime_overrides = _full_runtime_overrides(options)
    if options.get("inception_weights") is not None:
        runtime_overrides["inception_weights"] = str(options["inception_weights"])
    extractor_dir_arg = options.get("extractor_dir")
    if extractor_dir_arg is not None and not Path(extractor_dir_arg).is_dir():
        raise ExperimentError(
            f"extractor directory does not exist: {extractor_dir_arg}"
        )
    codec_dir_arg = options.get("codec_dir")
    if codec_dir_arg is not None and not Path(codec_dir_arg).is_dir():
        raise ExperimentError(f"codec directory does not exist: {codec_dir_arg}")
    geometry_dir_arg = options.get("geometry_dir")
    if geometry_dir_arg is not None and not Path(geometry_dir_arg).is_dir():
        raise ExperimentError(f"geometry directory does not exist: {geometry_dir_arg}")
    default_extractor_id = (
        "mnist_cnn_v1" if dataset == "mnist" else "cifar10_inception_v3"
    )
    extractor_id = str(options.get("extractor_id") or default_extractor_id)

    protocol_common: dict[str, Any] = {
        "dims": options.get("dims"),
        "seeds": options.get("seeds"),
        "variances": options.get("variances"),
        "match_modes": options.get("match_modes"),
        "alphas": options.get("alphas"),
        "n_samples": options.get("n_samples"),
        "geometry_k_values": options.get("geometry_k_values"),
        "geometry_reference_k": options.get("geometry_reference_k"),
        "split_seed": int(options.get("split_seed", 1224)),
        "val_fraction": float(options.get("val_fraction", 0.1)),
        "data_root": str(options.get("data_root") or DEFAULT_DATA_ROOT),
        "training": training,
        "pilot_summary": options.get("pilot_summary"),
        "analysis_root": analysis_root,
        "extractor_id": extractor_id,
        "runtime_overrides": runtime_overrides,
    }
    try:
        if dataset == "mnist":
            candidate = build_mnist_protocol(**protocol_common)
        else:
            candidate = build_cifar10_protocol(
                **protocol_common,
                inception_weights=options.get("inception_weights"),
            )
        worker_index, num_workers = resolve_worker_config(options)
        pairs = shard_matrix_pairs(candidate, worker_index, num_workers)
    except ProtocolError as exc:
        raise ExperimentError(str(exc)) from exc
    worker_label = f"{worker_index}/{num_workers}"

    if bool(options.get("dry_run", False)):
        commands = _dry_run_full(
            options,
            candidate,
            dataset=dataset,
            preset=preset,
            pairs=pairs,
            output_root=output_root,
            logs_root=logs_root,
            job_tag=job_tag,
            worker_label=worker_label,
            device=device,
            evaluate_test=evaluate_test,
        )
        return {
            "exit_code": 0,
            "summary": {
                "rows": [],
                "anomalies": [],
                "not_evaluable": [],
                "dry_run": True,
                "commands": commands,
            },
            "report_dir": None,
            "stage_failures": [],
            "protocol": candidate,
            "dry_run": True,
        }

    try:
        protocol, _created = ensure_protocol(layout, candidate)
    except ProtocolError as exc:
        raise ExperimentError(str(exc)) from exc
    training = dict(protocol["training"])
    evaluation_cfg = protocol["evaluation"]
    dims = [int(value) for value in protocol["dims"]]
    seeds = [int(value) for value in protocol["seeds"]]
    split_seed = int(protocol["split"]["split_seed"])
    val_fraction = float(protocol["split"]["val_fraction"])
    data_root = str(protocol["data_root"])
    extractor_id = str(protocol["extractor"]["id"])
    geometry_cfg = protocol["geometry"]
    failures: list[dict[str, Any]] = []

    def _remote_args() -> list[str]:
        return [
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            job_tag,
            "--worker",
            worker_label,
            "--device",
            device,
        ]

    def _run_stage(stage: str, args: list[str], label: str) -> int:
        try:
            code = int(cli_main(args) or 0)
        except SystemExit as exc:  # pragma: no cover - argparse errors
            code = int(exc.code or 1)
        except Exception as exc:  # noqa: BLE001 - localized stage failure
            print(f"stage_failure stage={stage} label={label} error={exc}")
            code = 1
        if code != 0:
            failures.append(
                {
                    "stage": stage,
                    "label": label,
                    "cli_args": list(args),
                    "exit_code": code,
                }
            )
            print(f"stage_failure stage={stage} label={label} exit_code={code}")
        return code

    # 1. Global fixed feature extractor (once).
    if extractor_dir_arg is not None:
        extractor_dir = Path(extractor_dir_arg)
    else:
        if dataset == "mnist":
            extractor_args = [
                "prepare-extractor",
                "--dataset",
                "mnist",
                "--name",
                extractor_id,
                "--seed",
                str(int(training.get("extractor_seed", 0))),
                "--split-seed",
                str(split_seed),
                "--val-fraction",
                str(val_fraction),
                "--data-root",
                data_root,
                "--epochs",
                str(int(training.get("extractor_epochs", 10))),
                "--batch-size",
                str(int(training.get("extractor_batch_size", 128))),
                "--learning-rate",
                str(float(training.get("extractor_learning_rate", 1e-3))),
                *_remote_args(),
                reuse_flag,
            ]
            _append_max_sample_flags(
                extractor_args,
                training,
                prefixes={
                    "max_train_samples": "--max-train-samples",
                    "max_val_samples": "--max-val-samples",
                    "max_test_samples": "--max-test-samples",
                },
            )
        else:
            extractor_args = [
                "prepare-extractor",
                "--dataset",
                "cifar10",
                "--name",
                extractor_id,
                *_remote_args(),
                reuse_flag,
            ]
            if options.get("inception_weights") is not None:
                extractor_args.extend(
                    ["--inception-weights", str(options["inception_weights"])]
                )
        if _run_stage("extractor", extractor_args, "extractor") != 0:
            raise ExperimentError(
                f"{preset} extractor stage failed; see "
                f"{layout.extractor_dir(extractor_id)}"
            )
        extractor_dir = layout.extractor_dir(extractor_id)

    # 2. Per-pair codec and geometry preparation (sharded by (D, seed)).
    codec_dirs: dict[tuple[int, int], Path] = {}
    geometry_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    pair_failed: set[tuple[int, int]] = set()
    for dim, seed in pairs:
        pair_label = f"D{dim}_seed{seed}"
        if codec_dir_arg is not None:
            if len(pairs) > 1 or len(dims) * len(seeds) > 1:
                raise ExperimentError(
                    "--codec-dir override requires a single (D, seed) pair"
                )
            codec_dir = Path(codec_dir_arg)
        else:
            codec_args = [
                "train-codec",
                "--dataset",
                dataset,
                "--latent-dim",
                str(dim),
                "--seed",
                str(seed),
                "--split-seed",
                str(split_seed),
                "--val-fraction",
                str(val_fraction),
                "--hidden-dims",
                str(training.get("codec_hidden_dims", "256,128")),
                "--activation",
                str(training.get("codec_activation", "gelu")),
                "--epochs",
                str(int(training.get("codec_epochs", 10))),
                "--batch-size",
                str(int(training.get("codec_batch_size", 128))),
                "--learning-rate",
                str(float(training.get("codec_learning_rate", 1e-3))),
                "--data-root",
                data_root,
                *_remote_args(),
                reuse_flag,
            ]
            _append_max_sample_flags(
                codec_args,
                training,
                prefixes={
                    "max_train_samples": "--max-train-samples",
                    "max_val_samples": "--max-val-samples",
                    "max_test_samples": "--max-test-samples",
                },
            )
            code = _run_stage("codec", codec_args, pair_label)
            codec_dir = layout.codec_dir(dataset, dim, seed)
            if code != 0 or not codec_dir.is_dir():
                pair_failed.add((dim, seed))
                geometry_by_pair[(dim, seed)] = {
                    "geometry_id": None,
                    "geometry_dir": None,
                    "status": "missing",
                    "reason": "codec stage failed",
                    "evaluable": False,
                    "problems": [],
                }
                continue
        codec_dirs[(dim, seed)] = codec_dir
        if geometry_dir_arg is not None:
            if len(pairs) > 1 or len(dims) * len(seeds) > 1:
                raise ExperimentError(
                    "--geometry-dir override requires a single (D, seed) pair"
                )
            geometry_by_pair[(dim, seed)] = read_geometry_summary(
                Path(geometry_dir_arg), dataset=dataset, dim=dim, seed=seed
            )
            continue
        geometry_args = [
            "geometry",
            "--dataset",
            dataset,
            "--latent-dim",
            str(dim),
            "--seed",
            str(seed),
            "--codec-dir",
            str(codec_dir),
            "--k-list",
            ",".join(str(int(k)) for k in geometry_cfg["k_values"]),
            "--reference-k",
            str(int(geometry_cfg["reference_k"])),
            "--rounding-rule",
            str(geometry_cfg.get("rounding_rule", "round")),
            "--val-quantile",
            str(float(geometry_cfg.get("val_quantile", 0.95))),
            "--relative-tolerance",
            str(float(geometry_cfg.get("relative_tolerance", 1e-6))),
            "--twonn-bootstrap",
            str(int(geometry_cfg.get("twonn_bootstrap", 200))),
            *_remote_args(),
            reuse_flag,
        ]
        for flag, key in (
            ("--max-train-samples", "max_train_samples"),
            ("--max-val-samples", "max_val_samples"),
        ):
            if training.get(key) is not None:
                geometry_args.extend([flag, str(int(training[key]))])
        _run_stage("geometry", geometry_args, pair_label)
        summary_geometry = _select_pair_geometry(
            layout,
            protocol=protocol,
            dim=dim,
            seed=seed,
            codec_dir=codec_dir,
            override_dir=None,
            dataset=dataset,
        )
        geometry_by_pair[(dim, seed)] = summary_geometry
        if summary_geometry.get("status") not in ("ok", "not_evaluable"):
            pair_failed.add((dim, seed))

    # 3. Train flows: A once, IID per positive variance, NID per actual variance.
    val_plan = build_full_plan(
        protocol,
        geometry_by_pair=geometry_by_pair,
        split="val",
        pairs=pairs,
        output_root=output_root,
    )

    def _train_flow_for_entry(entry: dict[str, Any]) -> bool:
        dim = int(entry["D"])
        seed = int(entry["seed"])
        flow_id = str(entry["flow_id"])
        if entry["group"] == "A":
            inflation = "none"
            extra: list[str] = []
        elif entry["group"] == "B":
            inflation = "iid"
            extra = ["--variance", str(float(entry["sig2_ref"]))]
        else:
            inflation = "nid"
            canonical = entry.get("canonical_config") or {
                "variance": entry["sig2_ref"],
                "match_mode": entry["match_mode"],
            }
            geometry_dir_value = entry.get("geometry_dir")
            extra = [
                "--variance",
                str(float(canonical["variance"])),
                "--match-mode",
                str(canonical["match_mode"]),
            ]
            if geometry_dir_value is not None:
                extra.extend(["--geometry-dir", str(geometry_dir_value)])
            else:
                geometry_id_value = entry.get("geometry_id")
                if geometry_id_value is not None:
                    extra.extend(["--geometry-id", str(geometry_id_value)])
        codec_dir = codec_dirs.get((dim, seed))
        if codec_dir is None:
            return False
        flow_args = [
            "train-flow",
            "--dataset",
            dataset,
            "--latent-dim",
            str(dim),
            "--seed",
            str(seed),
            "--inflation",
            inflation,
            *extra,
            "--epochs",
            str(int(training.get("flow_epochs", 10))),
            "--batch-size",
            str(int(training.get("flow_batch_size", 128))),
            "--hidden-dim",
            str(int(training.get("flow_hidden_dim", 64))),
            "--n-layers",
            str(int(training.get("flow_n_layers", 4))),
            "--lr",
            str(float(training.get("flow_learning_rate", 1e-3))),
            "--codec-dir",
            str(codec_dir),
            *_remote_args(),
            reuse_flag,
        ]
        if training.get("flow_max_steps") is not None:
            flow_args.extend(["--max-steps", str(int(training["flow_max_steps"]))])
        if training.get("flow_max_train_samples") is not None:
            flow_args.extend(
                [
                    "--max-train-samples",
                    str(int(training["flow_max_train_samples"])),
                ]
            )
        if training.get("flow_max_val_samples") is not None:
            flow_args.extend(
                ["--max-val-samples", str(int(training["flow_max_val_samples"]))]
            )
        if training.get("noise_seed") is not None:
            flow_args.extend(["--noise-seed", str(int(training["noise_seed"]))])
        label = f"{entry['group']}_D{dim}_seed{seed}_{flow_id}"
        return _run_stage("flow", flow_args, label) == 0

    flow_ok: dict[tuple[int, int, str], bool] = {}
    for entry in val_plan["flow_runs"]:
        if entry.get("status") != "planned":
            continue
        key = (int(entry["D"]), int(entry["seed"]), str(entry["flow_id"]))
        flow_ok[key] = _train_flow_for_entry(entry)

    def _sample_args_for(
        entry: dict[str, Any],
        *,
        codec_dir: Path,
        alphas_batch: list[float] | None = None,
        png_max_images: int,
    ) -> list[str]:
        dim = int(entry["D"])
        seed = int(entry["seed"])
        group = str(entry["group"])
        args = [
            "sample",
            "--dataset",
            dataset,
            "--latent-dim",
            str(dim),
            "--seed",
            str(seed),
            "--n-samples",
            str(int(entry["n_samples"])),
            "--sample-seed",
            str(int(entry["sample_seed"])),
            "--split",
            str(entry["split"]),
            "--batch-size",
            str(int(training.get("sample_batch_size", 256))),
            "--png-max-images",
            str(int(png_max_images)),
            "--codec-dir",
            str(codec_dir),
            *_remote_args(),
            reuse_flag,
        ]
        geometry_dir_value = entry.get("geometry_dir")
        flow_dir_value = entry.get("flow_dir")
        if group == "A":
            args.extend(["--group", "A", "--flow-dir", str(flow_dir_value)])
        elif group in ("B", "C"):
            args.extend(
                [
                    "--group",
                    group,
                    "--inflation",
                    "iid",
                    "--variance",
                    str(float(entry["sig2_ref"])),
                    "--flow-dir",
                    str(flow_dir_value),
                ]
            )
        elif group in ("F", "pca_B"):
            args.extend(
                [
                    "--group",
                    group,
                    "--inflation",
                    "iid",
                    "--variance",
                    str(float(entry["sig2_ref"])),
                    "--flow-dir",
                    str(flow_dir_value),
                    "--geometry-dir",
                    str(geometry_dir_value),
                ]
            )
            if group == "F":
                values = alphas_batch if alphas_batch is not None else [entry["alpha"]]
                args.extend(
                    ["--alphas", ",".join(format_float(float(a)) for a in values)]
                )
        else:
            args.extend(
                [
                    "--group",
                    group,
                    "--inflation",
                    "nid",
                    "--variance",
                    str(float(entry["cli_sig2_ref"])),
                    "--match-mode",
                    str(entry["cli_match_mode"]),
                    "--flow-dir",
                    str(flow_dir_value),
                    "--geometry-dir",
                    str(geometry_dir_value),
                ]
            )
            if group == "E":
                values = alphas_batch if alphas_batch is not None else [entry["alpha"]]
                args.extend(
                    ["--alphas", ",".join(format_float(float(a)) for a in values)]
                )
        return args

    def _run_sampling_and_evaluation(plan: dict[str, Any], split_name: str) -> None:
        planned = [
            entry
            for entry in plan["sample_runs"]
            if entry.get("status") == "planned" and entry.get("sample_run_dir")
        ]
        unique_by_dir: dict[str, dict[str, Any]] = {}
        for entry in sorted(
            planned,
            key=lambda item: (
                not bool(item.get("is_canonical", True)),
                str(item["sample_run_dir"]),
                str(item["group"]),
                -1.0 if item["alpha"] is None else float(item["alpha"]),
                str(item.get("flow_id")),
            ),
        ):
            unique_by_dir.setdefault(str(entry["sample_run_dir"]), entry)
        unique_entries = list(unique_by_dir.values())
        pair_order = {pair: index for index, pair in enumerate(pairs)}
        group_priority = {
            "A": 0,
            "B": 1,
            "C": 2,
            "F": 3,
            "pca_B": 4,
            "D": 5,
            "E": 6,
            "pca_D": 7,
        }

        def entry_sort_key(entry: dict[str, Any]) -> tuple[Any, ...]:
            return (
                pair_order.get((int(entry["D"]), int(entry["seed"])), 99),
                group_priority.get(str(entry["group"]), 99),
                str(entry.get("flow_id")),
                float(entry["variance"]),
                -1.0 if entry["alpha"] is None else float(entry["alpha"]),
                str(entry["sample_run_dir"]),
            )

        work_items: list[dict[str, Any]] = []
        batch_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for entry in unique_entries:
            if entry["group"] in ("F", "E"):
                if entry["group"] == "F":
                    batch_key = (
                        "F",
                        int(entry["D"]),
                        int(entry["seed"]),
                        str(entry["flow_id"]),
                        float(entry["variance"]),
                    )
                else:
                    batch_key = (
                        "E",
                        int(entry["D"]),
                        int(entry["seed"]),
                        str(entry["flow_id"]),
                        str(entry["cli_sig2_ref"]),
                        str(entry["cli_match_mode"]),
                    )
                batch_groups.setdefault(batch_key, []).append(entry)
            else:
                work_items.append(
                    {
                        "kind": "single",
                        "entries": [entry],
                        "sort": entry_sort_key(entry),
                    }
                )
        for entries in batch_groups.values():
            entries.sort(
                key=lambda item: -1.0 if item["alpha"] is None else float(item["alpha"])
            )
            work_items.append(
                {
                    "kind": "alphas",
                    "entries": entries,
                    "sort": entry_sort_key(entries[0]),
                }
            )
        work_items.sort(key=lambda item: item["sort"])

        accepted_sample_dirs: set[str] = set()
        for item in work_items:
            entries = item["entries"]
            entry = entries[0]
            dim = int(entry["D"])
            seed = int(entry["seed"])
            flow_id = str(entry["flow_id"])
            codec_dir = codec_dirs.get((dim, seed))
            if codec_dir is None or not flow_ok.get((dim, seed, flow_id), False):
                continue
            alphas_batch = (
                [float(sub["alpha"]) for sub in entries]
                if item["kind"] == "alphas"
                else None
            )
            args = _sample_args_for(
                entry,
                codec_dir=codec_dir,
                alphas_batch=alphas_batch,
                png_max_images=int(training.get("png_max_images", 16)),
            )
            label = (
                f"{entry['group']}_D{dim}_seed{seed}_sig2_"
                f"{format_float(float(entry['variance']))}_split_{split_name}"
            )
            code = _run_stage("sample", args, label)
            if code == 0:
                for sub in entries:
                    accepted_sample_dirs.add(str(sub["sample_run_dir"]))

        for entry in sorted(unique_entries, key=entry_sort_key):
            sample_dir = Path(str(entry["sample_run_dir"]))
            if str(sample_dir) not in accepted_sample_dirs:
                continue
            if not (sample_dir / "manifest.json").is_file():
                continue
            try:
                sample_manifest = load_manifest(sample_dir)
            except Exception:  # noqa: BLE001, S112 - localized by summary/check
                continue
            if sample_manifest.get("status") not in ("ok", "not_evaluable"):
                continue
            dim = int(entry["D"])
            seed = int(entry["seed"])
            group = str(entry["group"])
            alpha_for_id = float(entry["alpha"]) if group in ("F", "E") else None
            eval_id = make_full_eval_id(
                dataset=dataset,
                dim=dim,
                seed=seed,
                flow_id=str(entry["flow_id"]),
                group=group,
                alpha=alpha_for_id,
                sample_seed=int(entry["sample_seed"]),
                n_samples=int(entry["n_samples"]),
                split=split_name,
            )
            eval_args = build_full_eval_args(
                sample_dir=sample_dir,
                eval_id=eval_id,
                evaluation_cfg=evaluation_cfg,
                training=training,
                data_root=data_root,
                remote_args=list(_remote_args()),
                reuse_flag=reuse_flag,
                extractor_dir_arg=extractor_dir_arg,
                extractor_dir=extractor_dir,
                extractor_id=extractor_id,
            )
            eval_label = (
                f"{group}_D{dim}_seed{seed}_flow_{entry['flow_id']}_split_{split_name}"
            )
            _run_stage("evaluate", eval_args, eval_label)

    _run_sampling_and_evaluation(val_plan, "val")
    if evaluate_test:
        test_plan = build_full_plan(
            protocol,
            geometry_by_pair=geometry_by_pair,
            split="test",
            pairs=pairs,
            output_root=output_root,
        )
        _run_sampling_and_evaluation(test_plan, "test")

    summary: dict[str, Any] | None = None
    test_summary: dict[str, Any] | None = None
    report_dir: Path | None = None
    summary_anomalies: list[dict[str, Any]] = []
    if not bool(options.get("skip_summary", False)) and num_workers == 1:
        from .full_summary import (
            default_full_report_tag,
            summarize_full,
        )

        report_tag = options.get("report_tag") or default_full_report_tag(
            dataset, "val"
        )
        summary = summarize_full(
            output_root,
            analysis_root,
            protocol=protocol,
            dataset=dataset,
            split="val",
            report_tag=report_tag,
            png_max_images=int(training.get("png_max_images", 16)),
        )
        report_dir = Path(analysis_root) / str(report_tag)
        summary_anomalies = list(summary.get("anomalies", []))
        if evaluate_test:
            test_tag = (
                f"{report_tag}_test"
                if options.get("report_tag")
                else default_full_report_tag(dataset, "test")
            )
            test_summary = summarize_full(
                output_root,
                analysis_root,
                protocol=protocol,
                dataset=dataset,
                split="test",
                report_tag=test_tag,
                png_max_images=int(training.get("png_max_images", 16)),
            )
            summary_anomalies.extend(test_summary.get("anomalies", []))
    elif num_workers > 1:
        print(
            f"sharded {preset} run skipped automatic summary; run "
            f"'summary --preset {preset}' after all shards finish"
        )

    exit_code = 0 if not failures and not summary_anomalies else 1
    mini_summary = summary or {
        "rows": [],
        "anomalies": [],
        "not_evaluable": [],
        "split": "val",
    }
    return {
        "exit_code": exit_code,
        "summary": mini_summary,
        "test_summary": test_summary,
        "report_dir": None if report_dir is None else str(report_dir),
        "stage_failures": failures,
        "protocol": protocol,
        "dry_run": False,
    }


def run_mnist_full(options: dict[str, Any]) -> dict[str, Any]:
    """Run the full MNIST A-F matrix, persistence and read-only summary."""
    return _run_full_experiment(options, dataset="mnist", preset="mnist-full")


def run_cifar10_full(options: dict[str, Any]) -> dict[str, Any]:
    """Run the full CIFAR-10 A-F matrix, persistence and read-only summary."""
    return _run_full_experiment(options, dataset="cifar10", preset=PRESET_CIFAR10_FULL)
