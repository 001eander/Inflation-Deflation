"""Locked MNIST full-mechanism protocol and deterministic matrix expansion.

The formal MNIST experiment (ticket #19) locks its variance grid, geometry
rules, extractor, split policy, sample count and training hyperparameters in a
JSON protocol file stored under the diagnostics output tree.  Selection uses
the validation split only; the test split is reserved for explicit final
evaluation via ``--evaluate-test``.

``build_mnist_full_plan`` expands the protocol into flow and sample run
descriptions, reusing one flow per actual directional variance and assigning
shared codec/flow/base/y-batch identifiers.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import Layout, verify_run
from .common import (
    atomic_write_json,
    format_float,
    git_commit,
    json_safe,
    sha256_file,
    utc_now,
)
from .data import DEFAULT_DATA_ROOT, SPLIT_SEED, VAL_FRACTION
from .features import (
    CIFAR10_INCEPTION_EXTRACTOR_ID,
    INCEPTION_FEATURE_DIM,
    INCEPTION_FEATURES_LIST,
    INCEPTION_MODEL_NAME,
    INCEPTION_WEIGHTS_SHA256,
    cifar10_preprocessing_metadata,
    cifar10_reference_set_metadata,
    resolve_inception_weights_path,
)
from .flows import (
    FlowError,
    default_flow_id,
    normalize_match_mode,
    resolve_nid_variance,
)
from .sampling import (
    make_base_batch_id,
    make_sample_artifact_id,
    make_sample_run_id,
    make_y_batch_id,
)

PROTOCOL_SCHEMA_VERSION = 1
PROTOCOL_NAME = "mnist_full"
PROTOCOL_NAME_CIFAR10_FULL = "cifar10_full"
PRESET_MNIST_FULL = "mnist-full"
PRESET_CIFAR10_FULL = "cifar10-full"
MNIST_FULL_DIMS: tuple[int, ...] = (16, 32, 64)
MNIST_FULL_SEEDS: tuple[int, ...] = (0, 1, 2)
MNIST_FULL_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
MNIST_FULL_MATCH_MODES: tuple[str, ...] = ("matched_energy", "matched_variance")
MNIST_FULL_INITIAL_VARIANCES: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
CIFAR10_FULL_DIMS: tuple[int, ...] = (32, 128, 512)
CIFAR10_FULL_SEEDS: tuple[int, ...] = (0, 1, 2)
CIFAR10_FULL_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
CIFAR10_FULL_MATCH_MODES: tuple[str, ...] = (
    "matched_energy",
    "matched_variance",
)
CIFAR10_FULL_INITIAL_VARIANCES: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
DEFAULT_EVALUATION_SAMPLES = 1024
DEFAULT_GEOMETRY_K_VALUES: tuple[int, ...] = (16, 32, 64)
DEFAULT_GEOMETRY_REFERENCE_K = 64
DEFAULT_GEOMETRY_ROUNDING_RULE = "round"
DEFAULT_EXTRACTOR_ID = "mnist_cnn_v1"
DEFAULT_CIFAR10_EXTRACTOR_ID = CIFAR10_INCEPTION_EXTRACTOR_ID
DEFAULT_EXTRACTOR_PREPROCESSING = (
    "MNIST single-channel normalization mean=0.1307 std=0.3081; frozen "
    "mnist_cnn_v1 small CNN classifier features (128-d penultimate layer)"
)
DEFAULT_CIFAR10_EXTRACTOR_PREPROCESSING = (
    "CIFAR-10 RGB 3x32x32 float32 in [0, 1] converted with "
    "uint8(rint(clip(x, 0, 1) * 255)), then frozen torch-fidelity "
    "FeatureExtractorInceptionV3 (inception-v3, 2048-d) with local weights only"
)
METRIC_FIELDS: tuple[str, ...] = (
    "frechet_distance",
    "precision",
    "recall",
    "coverage",
    "reconstruction_frechet_distance",
)
METRIC_ALIASES: dict[str, str] = {
    "fid": "frechet_distance",
    "reconstruction_fid": "reconstruction_frechet_distance",
}
NLL_POLICY: dict[str, Any] = {
    "comparable_only_within_same_target_distribution": True,
    "cross_configuration_nll_ranking": False,
    "note": (
        "NLL is reported tagged by target_distribution and is never ranked "
        "across different target distributions."
    ),
}
DEFAULT_TRAINING: dict[str, Any] = {
    "extractor_seed": 0,
    "extractor_epochs": 10,
    "extractor_batch_size": 128,
    "extractor_learning_rate": 1e-3,
    "codec_hidden_dims": "256,128",
    "codec_epochs": 10,
    "codec_batch_size": 128,
    "codec_learning_rate": 1e-3,
    "codec_activation": "gelu",
    "flow_epochs": 10,
    "flow_max_steps": None,
    "flow_batch_size": 128,
    "flow_hidden_dim": 64,
    "flow_n_layers": 4,
    "flow_learning_rate": 1e-3,
    "flow_max_train_samples": None,
    "flow_max_val_samples": None,
    "noise_seed": None,
    "sample_batch_size": 256,
    "eval_batch_size": 256,
    "chunk_size": 1024,
    "pr_k": 3,
    "png_max_images": 16,
    "max_train_samples": None,
    "max_val_samples": None,
    "max_test_samples": None,
    "eval_memory_check": True,
    "memory_quantile": 0.05,
    "memory_max_cases": 10,
    "memory_train_samples": None,
}
DEFAULT_CIFAR10_TRAINING: dict[str, Any] = {
    **DEFAULT_TRAINING,
    "eval_memory_check": True,
    "memory_quantile": 0.05,
    "memory_max_cases": 10,
    "memory_train_samples": None,
}
DEFAULT_GEOMETRY_CONFIG: dict[str, Any] = {
    "rounding_rule": DEFAULT_GEOMETRY_ROUNDING_RULE,
    "k_values": list(DEFAULT_GEOMETRY_K_VALUES),
    "reference_k": DEFAULT_GEOMETRY_REFERENCE_K,
    "val_quantile": 0.95,
    "relative_tolerance": 1e-6,
    "twonn_bootstrap": 200,
    "reliability_threshold_source": "validation_quantile",
    "exclude_self_by_sample_id": True,
    "latent_bank_split": "train",
}


class ProtocolError(ValueError):
    """Raised for invalid or conflicting locked MNIST full protocols."""


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _split_tokens(spec: Any) -> list[str]:
    if spec is None:
        return []
    if isinstance(spec, str) or (
        isinstance(spec, (int, float)) and not isinstance(spec, bool)
    ):
        items = [spec]
    else:
        items = list(spec)
    tokens: list[str] = []
    for item in items:
        tokens.extend(part.strip() for part in str(item).split(",") if part.strip())
    return tokens


def parse_int_list(
    spec: Any,
    *,
    name: str,
    default: tuple[int, ...],
    minimum: int = 1,
) -> list[int]:
    if spec is None:
        return [int(value) for value in default]
    tokens = _split_tokens(spec)
    if not tokens:
        raise ProtocolError(f"{name} must contain at least one integer")
    values: list[int] = []
    for token in tokens:
        try:
            value = int(token)
        except ValueError as exc:
            raise ProtocolError(f"invalid {name} entry {token!r}") from exc
        if value < minimum:
            raise ProtocolError(f"{name} entries must be >= {minimum}, got {value}")
        values.append(value)
    return sorted(set(values))


def parse_alpha_list(spec: Any, *, default: tuple[float, ...]) -> list[float]:
    if spec is None:
        return [float(value) for value in default]
    tokens = _split_tokens(spec)
    if not tokens:
        raise ProtocolError("alphas must contain at least one value")
    values: list[float] = []
    for token in tokens:
        try:
            value = float(token)
        except ValueError as exc:
            raise ProtocolError(f"invalid alpha value {token!r}") from exc
        if not np.isfinite(value) or value < 0.0:
            raise ProtocolError(
                f"alphas must be finite and non-negative, got {value!r}"
            )
        values.append(value)
    return sorted(set(values))


def parse_variances(
    spec: Any, *, default: tuple[float, ...] = MNIST_FULL_INITIAL_VARIANCES
) -> list[float]:
    if spec is None:
        values = [float(value) for value in default]
    else:
        tokens = _split_tokens(spec)
        if not tokens:
            raise ProtocolError("variances must contain at least one value")
        values = []
        for token in tokens:
            try:
                values.append(float(token))
            except ValueError as exc:
                raise ProtocolError(f"invalid variance value {token!r}") from exc
    if any(not np.isfinite(value) or value < 0.0 for value in values):
        raise ProtocolError("variances must be finite and non-negative")
    values = sorted(set(values))
    if 0.0 not in values:
        values = [0.0, *values]
    return values


def parse_match_modes(spec: Any, *, default: tuple[str, ...]) -> list[str]:
    if spec is None:
        return list(default)
    tokens = _split_tokens(spec)
    if not tokens:
        raise ProtocolError("match_modes must contain at least one value")
    values: list[str] = []
    for token in tokens:
        try:
            mode = normalize_match_mode(token)
        except FlowError as exc:
            raise ProtocolError(str(exc)) from exc
        values.append(mode)
    return sorted(set(values))


# ---------------------------------------------------------------------------
# Pilot recommendation reference
# ---------------------------------------------------------------------------


def find_pilot_summary(
    analysis_root: Path | str, *, dataset: str = "mnist"
) -> Path | None:
    root = Path(analysis_root)
    if not root.is_dir():
        return None
    candidates = sorted(root.glob(f"pilot_{dataset}_*/summary.json"))
    for candidate in candidates:
        try:
            doc = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001, S112 - skip corrupt pilot summaries
            continue
        if (
            isinstance(doc, dict)
            and doc.get("dataset") == dataset
            and isinstance(doc.get("recommendation"), dict)
        ):
            return candidate
    return None


def read_pilot_reference(path: Path | str) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ProtocolError(f"pilot summary does not exist: {source}")
    try:
        doc = json.loads(source.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProtocolError(f"failed to read pilot summary {source}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ProtocolError(f"invalid pilot summary in {source}: expected an object")
    recommendation = doc.get("recommendation")
    if not isinstance(recommendation, dict):
        raise ProtocolError(f"pilot summary {source} has no recommendation object")
    reference: dict[str, Any] = {
        "path": str(source),
        "sha256": sha256_file(source),
        "preset": doc.get("preset"),
        "dataset": doc.get("dataset"),
        "D": doc.get("D"),
        "seed": doc.get("seed"),
        "split": doc.get("split"),
        "recommended_variance": recommendation.get("recommended_variance"),
        "recommended_group": recommendation.get("recommended_group"),
        "recommended_positive_variances": recommendation.get(
            "recommended_positive_variances"
        ),
        "recommended_sample_size": recommendation.get("recommended_sample_size"),
        "negative_results_count": len(recommendation.get("negative_results") or []),
        "anomalies_count": recommendation.get("anomalies_count"),
        "recommendation": json_safe(recommendation),
    }
    return reference


# ---------------------------------------------------------------------------
# Protocol construction / persistence
# ---------------------------------------------------------------------------


def _source_entry(source: str, raw: Any = None, **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"source": source}
    if raw is not None:
        entry["raw"] = json_safe(raw)
    entry.update(json_safe(extra))
    return entry


def _inception_library_versions() -> dict[str, str]:
    def _version(name: str) -> str:
        try:
            return str(importlib.metadata.version(name))
        except Exception:  # noqa: BLE001 - optional metadata
            return "unknown"

    return {
        "torch_fidelity": _version("torch-fidelity"),
        "torch": _version("torch"),
        "torchvision": _version("torchvision"),
    }


def _build_protocol(
    *,
    dataset: str,
    preset: str,
    protocol_name: str,
    default_dims: tuple[int, ...],
    default_seeds: tuple[int, ...],
    default_match_modes: tuple[str, ...],
    default_alphas: tuple[float, ...],
    initial_variances: tuple[float, ...],
    default_extractor_id: str,
    default_extractor_doc: dict[str, Any],
    default_training: dict[str, Any],
    default_evaluation_samples: int = DEFAULT_EVALUATION_SAMPLES,
    dims: Any = None,
    seeds: Any = None,
    variances: Any = None,
    match_modes: Any = None,
    alphas: Any = None,
    n_samples: int | None = None,
    geometry_k_values: Any = None,
    geometry_reference_k: int | None = None,
    rounding_rule: str = DEFAULT_GEOMETRY_ROUNDING_RULE,
    val_quantile: float = 0.95,
    relative_tolerance: float = 1e-6,
    twonn_bootstrap: int = 200,
    split_seed: int = SPLIT_SEED,
    val_fraction: float = VAL_FRACTION,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    training: dict[str, Any] | None = None,
    pilot_summary: Path | str | None = None,
    analysis_root: Path | str | None = None,
    extractor_id: str | None = None,
    runtime_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a locked full-mechanism protocol for MNIST or CIFAR-10."""
    resolved_extractor_id = (
        default_extractor_id if extractor_id is None else str(extractor_id)
    )
    dims_source = _source_entry(
        "cli_override" if dims is not None else "protocol_default", dims
    )
    seeds_source = _source_entry(
        "cli_override" if seeds is not None else "protocol_default", seeds
    )
    match_modes_source = _source_entry(
        "cli_override" if match_modes is not None else "protocol_default",
        match_modes,
    )
    alphas_source = _source_entry(
        "cli_override" if alphas is not None else "protocol_default",
        alphas,
    )
    resolved_dims = parse_int_list(dims, name="dims", default=default_dims)
    resolved_seeds = parse_int_list(
        seeds, name="seeds", default=default_seeds, minimum=0
    )
    resolved_match_modes = parse_match_modes(match_modes, default=default_match_modes)
    resolved_alphas = parse_alpha_list(alphas, default=default_alphas)

    pilot_reference: dict[str, Any] | None = None
    candidate_path: Path | None = None
    if pilot_summary is not None:
        candidate_path = Path(pilot_summary)
    elif analysis_root is not None:
        candidate_path = find_pilot_summary(analysis_root, dataset=dataset)
    if candidate_path is not None:
        pilot_reference = read_pilot_reference(candidate_path)

    if variances is not None:
        resolved_variances = parse_variances(variances, default=initial_variances)
        variances_source = _source_entry(
            "cli_override", variances, selected=list(resolved_variances)
        )
    elif pilot_reference is not None and pilot_reference.get(
        "recommended_positive_variances"
    ):
        positives = sorted(
            {
                float(value)
                for value in pilot_reference["recommended_positive_variances"]
            }
        )
        resolved_variances = [0.0, *positives]
        variances_source = _source_entry(
            "pilot_recommendation",
            pilot_reference["path"],
            pilot_summary=pilot_reference["path"],
            pilot_sha256=pilot_reference["sha256"],
            recommended_variance=pilot_reference.get("recommended_variance"),
            recommended_group=pilot_reference.get("recommended_group"),
            recommended_positive_variances=positives,
            selected=list(resolved_variances),
        )
    else:
        resolved_variances = parse_variances(None, default=initial_variances)
        variances_source = _source_entry(
            "initial_grid",
            list(initial_variances),
            selected=list(resolved_variances),
        )

    pilot_n_samples: int | None = None
    if pilot_reference is not None:
        recommended = pilot_reference.get("recommended_sample_size")
        if isinstance(recommended, dict):
            value = recommended.get("recommended_n_samples")
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and int(value) >= 1
            ):
                pilot_n_samples = int(value)
    if n_samples is not None:
        resolved_n_samples = int(n_samples)
        if resolved_n_samples < 1:
            raise ProtocolError(f"n_samples must be positive, got {n_samples}")
        n_samples_source = _source_entry(
            "cli_override", n_samples, value=resolved_n_samples
        )
    elif pilot_n_samples is not None:
        resolved_n_samples = pilot_n_samples
        n_samples_source = _source_entry(
            "pilot_recommendation",
            pilot_reference["path"],
            pilot_summary=pilot_reference["path"],
            pilot_sha256=pilot_reference["sha256"],
            value=resolved_n_samples,
        )
    else:
        resolved_n_samples = int(default_evaluation_samples)
        n_samples_source = {
            "source": "protocol_default",
            "value": resolved_n_samples,
            "note": ("formal sample size; pilot recommendation was not available"),
        }

    k_values = parse_int_list(
        geometry_k_values, name="geometry_k_values", default=DEFAULT_GEOMETRY_K_VALUES
    )
    if geometry_reference_k is None:
        reference_k = (
            k_values[-1]
            if geometry_k_values is not None
            else DEFAULT_GEOMETRY_REFERENCE_K
        )
    else:
        reference_k = int(geometry_reference_k)
    if reference_k not in k_values:
        raise ProtocolError(
            f"geometry_reference_k={reference_k} must be one of k_values={k_values}"
        )
    geometry_source = _source_entry(
        "cli_override"
        if (geometry_k_values is not None or geometry_reference_k is not None)
        else "protocol_default",
        {
            "k_values": geometry_k_values,
            "reference_k": geometry_reference_k,
        }
        if (geometry_k_values is not None or geometry_reference_k is not None)
        else None,
    )

    if not np.isfinite(val_quantile) or not 0.0 <= float(val_quantile) <= 1.0:
        raise ProtocolError(f"val_quantile must be in [0, 1], got {val_quantile!r}")
    if not np.isfinite(relative_tolerance) or float(relative_tolerance) < 0.0:
        raise ProtocolError(
            f"relative_tolerance must be non-negative, got {relative_tolerance!r}"
        )
    if int(twonn_bootstrap) < 0:
        raise ProtocolError("twonn_bootstrap must be non-negative")
    if int(split_seed) < 0:
        raise ProtocolError("split_seed must be non-negative")
    if not np.isfinite(val_fraction) or not 0.0 < float(val_fraction) < 1.0:
        raise ProtocolError(f"val_fraction must be in (0, 1), got {val_fraction!r}")

    training_config = dict(default_training)
    if training:
        training_config.update(json_safe(training))
    # Keep evaluation-related settings consistent with the locked training dict.
    pr_k = int(training_config.get("pr_k", 3))
    chunk_size = int(training_config.get("chunk_size", 1024))
    eval_batch_size = int(training_config.get("eval_batch_size", 256))
    if pr_k < 1 or chunk_size < 1 or eval_batch_size < 1:
        raise ProtocolError("pr_k, chunk_size and eval_batch_size must be positive")

    geometry = {
        "rounding_rule": str(rounding_rule),
        "k_values": list(k_values),
        "reference_k": int(reference_k),
        "val_quantile": float(val_quantile),
        "relative_tolerance": float(relative_tolerance),
        "twonn_bootstrap": int(twonn_bootstrap),
        "reliability_threshold_source": "validation_quantile",
        "exclude_self_by_sample_id": True,
        "latent_bank_split": "train",
        "fallback_rules": {
            "reasons": [
                "too_far",
                "rank_deficient",
                "unstable",
                "no_normal_space",
            ],
            "action": "keep_raw_y",
            "counted_in_total": True,
            "threshold_split": "val",
            "not_evaluable_policy": "keep_A_to_C_and_skip_geometry_groups",
        },
        "source": geometry_source,
    }
    split = {
        "split_seed": int(split_seed),
        "val_fraction": float(val_fraction),
        "selection_split": "val",
        "final_evaluation_split": "test",
        "test_only_final": True,
        "test_evaluation_flag": "--evaluate-test",
    }
    evaluation = {
        "n_samples": int(resolved_n_samples),
        "n_samples_source": n_samples_source,
        "pr_k": pr_k,
        "chunk_size": chunk_size,
        "batch_size": eval_batch_size,
        "reference_split": "val",
        "sample_seed_policy": "equals_seed",
        "fallback_policy": "keep_fallback_samples_in_total",
        "memory_check": bool(training_config.get("eval_memory_check", False)),
        "metric_fields": list(METRIC_FIELDS),
        "metric_aliases": dict(METRIC_ALIASES),
        "nll_policy": dict(NLL_POLICY),
    }
    memory_quantile = float(training_config.get("memory_quantile", 0.05))
    if (
        not np.isfinite(memory_quantile)
        or memory_quantile < 0.0
        or memory_quantile > 1.0
    ):
        raise ProtocolError(
            f"memory_quantile must be in [0, 1], got {memory_quantile!r}"
        )
    memory_max_cases = int(training_config.get("memory_max_cases", 10))
    if memory_max_cases < 0:
        raise ProtocolError("memory_max_cases must be non-negative")
    memory_train_samples = training_config.get("memory_train_samples")
    if memory_train_samples is not None and int(memory_train_samples) < 1:
        raise ProtocolError("memory_train_samples must be positive or None")
    evaluation.update(
        {
            "memory_quantile": memory_quantile,
            "memory_max_cases": memory_max_cases,
            "memory_train_samples": (
                None if memory_train_samples is None else int(memory_train_samples)
            ),
        }
    )
    dataset_label = "MNIST" if dataset == "mnist" else "CIFAR-10"
    grid_text = ",".join(format_float(float(value)) for value in initial_variances)
    extractor_label = (
        "mnist_cnn_v1"
        if dataset == "mnist"
        else "CIFAR-10 Inception-v3 (torch-fidelity, local weights)"
    )
    rationale = [
        (
            "Validation split is used for variance/geometry/noise-strength "
            "selection; the test split is reserved for final evaluation behind "
            "the explicit --evaluate-test flag."
        ),
        (
            f"Initial {dataset_label} variance grid is {grid_text}; a pilot "
            "recommendation is referenced when available, and explicit CLI "
            "overrides are recorded with their source."
        ),
        (
            "Geometry uses TwoNN with rounding rule "
            f"{rounding_rule!r}, reference k={reference_k}, validation-quantile "
            "reliability thresholds, and a train-only latent bank excluding self "
            "queries by sample ID."
        ),
        (
            f"A single frozen {extractor_label} extractor, shared codec per "
            "(D, seed), and shared base/flow/y batches keep all group "
            "comparisons paired."
        ),
        (
            "NLL is compared only within the same target distribution and is "
            "never ranked across configurations."
        ),
    ]
    if pilot_reference is not None:
        rationale.append(
            "Referenced pilot summary "
            f"{pilot_reference['path']} (sha256={pilot_reference['sha256']})."
        )
    else:
        rationale.append(
            "No pilot summary recommendation was found; protocol defaults were "
            "locked and recorded."
        )
    selection = {
        "selection_split": "val",
        "final_evaluation_split": "test",
        "test_only_final": True,
        "test_evaluation_flag": "--evaluate-test",
        "pilot_reference": pilot_reference,
        "variances_source": variances_source,
        "n_samples_source": n_samples_source,
        "dims_source": dims_source,
        "seeds_source": seeds_source,
        "match_modes_source": match_modes_source,
        "alphas_source": alphas_source,
        "geometry_source": geometry_source,
        "overrides": json_safe(runtime_overrides or {}),
        "rationale": rationale,
        "git_commit": git_commit(),
        "locked_at": utc_now(),
    }
    extractor_doc = dict(default_extractor_doc)
    extractor_doc.update(
        {
            "id": resolved_extractor_id,
            "name": resolved_extractor_id,
            "source": (
                "cli_override"
                if resolved_extractor_id != default_extractor_id
                else "protocol_default"
            ),
        }
    )
    protocol: dict[str, Any] = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "protocol_name": protocol_name,
        "preset": preset,
        "dataset": dataset,
        "dims": resolved_dims,
        "dims_source": dims_source,
        "seeds": resolved_seeds,
        "seeds_source": seeds_source,
        "variances": resolved_variances,
        "variances_source": variances_source,
        "match_modes": resolved_match_modes,
        "match_modes_source": match_modes_source,
        "alphas": resolved_alphas,
        "alphas_source": alphas_source,
        "extractor": extractor_doc,
        "split": split,
        "geometry": geometry,
        "geometry_source": geometry_source,
        "evaluation": evaluation,
        "data_root": str(data_root),
        "training": training_config,
        "runtime_overrides": json_safe(runtime_overrides or {}),
        "selection": selection,
    }
    return json_safe(protocol)


def build_mnist_protocol(
    *,
    dims: Any = None,
    seeds: Any = None,
    variances: Any = None,
    match_modes: Any = None,
    alphas: Any = None,
    n_samples: int | None = None,
    geometry_k_values: Any = None,
    geometry_reference_k: int | None = None,
    rounding_rule: str = DEFAULT_GEOMETRY_ROUNDING_RULE,
    val_quantile: float = 0.95,
    relative_tolerance: float = 1e-6,
    twonn_bootstrap: int = 200,
    split_seed: int = SPLIT_SEED,
    val_fraction: float = VAL_FRACTION,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    training: dict[str, Any] | None = None,
    pilot_summary: Path | str | None = None,
    analysis_root: Path | str | None = None,
    extractor_id: str = DEFAULT_EXTRACTOR_ID,
    runtime_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the locked MNIST full protocol from defaults and overrides."""
    return _build_protocol(
        dataset="mnist",
        preset=PRESET_MNIST_FULL,
        protocol_name=PROTOCOL_NAME,
        default_dims=MNIST_FULL_DIMS,
        default_seeds=MNIST_FULL_SEEDS,
        default_match_modes=MNIST_FULL_MATCH_MODES,
        default_alphas=MNIST_FULL_ALPHAS,
        initial_variances=MNIST_FULL_INITIAL_VARIANCES,
        default_extractor_id=DEFAULT_EXTRACTOR_ID,
        default_extractor_doc={
            "version": "1.0",
            "feature_dim": 128,
            "preprocessing": DEFAULT_EXTRACTOR_PREPROCESSING,
            "training_split": "train",
            "checkpoint_selection_split": "val",
        },
        default_training=DEFAULT_TRAINING,
        default_evaluation_samples=DEFAULT_EVALUATION_SAMPLES,
        dims=dims,
        seeds=seeds,
        variances=variances,
        match_modes=match_modes,
        alphas=alphas,
        n_samples=n_samples,
        geometry_k_values=geometry_k_values,
        geometry_reference_k=geometry_reference_k,
        rounding_rule=rounding_rule,
        val_quantile=val_quantile,
        relative_tolerance=relative_tolerance,
        twonn_bootstrap=twonn_bootstrap,
        split_seed=split_seed,
        val_fraction=val_fraction,
        data_root=data_root,
        training=training,
        pilot_summary=pilot_summary,
        analysis_root=analysis_root,
        extractor_id=extractor_id,
        runtime_overrides=runtime_overrides,
    )


def build_cifar10_protocol(
    *,
    dims: Any = None,
    seeds: Any = None,
    variances: Any = None,
    match_modes: Any = None,
    alphas: Any = None,
    n_samples: int | None = None,
    geometry_k_values: Any = None,
    geometry_reference_k: int | None = None,
    rounding_rule: str = DEFAULT_GEOMETRY_ROUNDING_RULE,
    val_quantile: float = 0.95,
    relative_tolerance: float = 1e-6,
    twonn_bootstrap: int = 200,
    split_seed: int = SPLIT_SEED,
    val_fraction: float = VAL_FRACTION,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    training: dict[str, Any] | None = None,
    pilot_summary: Path | str | None = None,
    analysis_root: Path | str | None = None,
    extractor_id: str | None = None,
    inception_weights: Path | str | None = None,
    runtime_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the locked CIFAR-10 full protocol with fixed Inception contract."""
    resolved_extractor_id = (
        DEFAULT_CIFAR10_EXTRACTOR_ID if extractor_id is None else str(extractor_id)
    )
    weights_path = resolve_inception_weights_path(inception_weights)
    library = _inception_library_versions()
    extractor_doc = {
        "version": "1.0",
        "extractor_type": "inception_v3",
        "feature_dim": INCEPTION_FEATURE_DIM,
        "model_name": INCEPTION_MODEL_NAME,
        "backend": "torch-fidelity",
        "features_list": list(INCEPTION_FEATURES_LIST),
        "weights_path": str(weights_path),
        "weights_sha256": INCEPTION_WEIGHTS_SHA256,
        "expected_weights_sha256": INCEPTION_WEIGHTS_SHA256,
        "torch_fidelity_version": library["torch_fidelity"],
        "library": library,
        "preprocessing": cifar10_preprocessing_metadata(),
        "preprocessing_description": DEFAULT_CIFAR10_EXTRACTOR_PREPROCESSING,
        "reference_set": cifar10_reference_set_metadata(),
        "training_split": "train",
        "checkpoint_selection_split": "val",
        "local_weights_only": True,
        "allow_auto_download": False,
        "fixed": True,
    }
    return _build_protocol(
        dataset="cifar10",
        preset=PRESET_CIFAR10_FULL,
        protocol_name=PROTOCOL_NAME_CIFAR10_FULL,
        default_dims=CIFAR10_FULL_DIMS,
        default_seeds=CIFAR10_FULL_SEEDS,
        default_match_modes=CIFAR10_FULL_MATCH_MODES,
        default_alphas=CIFAR10_FULL_ALPHAS,
        initial_variances=CIFAR10_FULL_INITIAL_VARIANCES,
        default_extractor_id=DEFAULT_CIFAR10_EXTRACTOR_ID,
        default_extractor_doc=extractor_doc,
        default_training=DEFAULT_CIFAR10_TRAINING,
        default_evaluation_samples=DEFAULT_EVALUATION_SAMPLES,
        dims=dims,
        seeds=seeds,
        variances=variances,
        match_modes=match_modes,
        alphas=alphas,
        n_samples=n_samples,
        geometry_k_values=geometry_k_values,
        geometry_reference_k=geometry_reference_k,
        rounding_rule=rounding_rule,
        val_quantile=val_quantile,
        relative_tolerance=relative_tolerance,
        twonn_bootstrap=twonn_bootstrap,
        split_seed=split_seed,
        val_fraction=val_fraction,
        data_root=data_root,
        training=training,
        pilot_summary=pilot_summary,
        analysis_root=analysis_root,
        extractor_id=resolved_extractor_id,
        runtime_overrides=runtime_overrides,
    )


def validate_protocol(protocol: Any) -> dict[str, Any]:
    if not isinstance(protocol, dict):
        raise ProtocolError("protocol must be a JSON object")
    required = (
        "schema_version",
        "protocol_name",
        "dataset",
        "dims",
        "seeds",
        "variances",
        "match_modes",
        "alphas",
        "split",
        "geometry",
        "evaluation",
        "training",
        "extractor",
    )
    missing = [key for key in required if key not in protocol]
    if missing:
        raise ProtocolError(f"protocol is missing required keys: {missing}")
    protocol_name = str(protocol.get("protocol_name"))
    dataset_by_protocol = {
        PROTOCOL_NAME: "mnist",
        PROTOCOL_NAME_CIFAR10_FULL: "cifar10",
    }
    expected_dataset = dataset_by_protocol.get(protocol_name)
    if expected_dataset is None:
        raise ProtocolError(f"unsupported protocol_name={protocol_name!r}")
    expected_preset = (
        PRESET_MNIST_FULL if expected_dataset == "mnist" else PRESET_CIFAR10_FULL
    )
    if protocol.get("dataset") != expected_dataset:
        raise ProtocolError(
            f"protocol {protocol_name!r} requires dataset={expected_dataset!r}, "
            f"got {protocol.get('dataset')!r}"
        )
    if "preset" in protocol and str(protocol.get("preset")) != expected_preset:
        raise ProtocolError(
            f"protocol {protocol_name!r} requires preset={expected_preset!r}, "
            f"got {protocol.get('preset')!r}"
        )
    if int(protocol.get("schema_version", -1)) != PROTOCOL_SCHEMA_VERSION:
        raise ProtocolError(
            f"unsupported protocol schema_version={protocol.get('schema_version')!r}"
        )
    dims = protocol.get("dims")
    seeds = protocol.get("seeds")
    if not isinstance(dims, list) or not dims:
        raise ProtocolError("protocol dims must be a non-empty list")
    if not isinstance(seeds, list) or not seeds:
        raise ProtocolError("protocol seeds must be a non-empty list")
    for value in dims:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ProtocolError(f"invalid protocol dim: {value!r}")
    for value in seeds:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ProtocolError(f"invalid protocol seed: {value!r}")
    variances = protocol.get("variances")
    if not isinstance(variances, list) or not variances:
        raise ProtocolError("protocol variances must be a non-empty list")
    try:
        parsed_variances = parse_variances(variances)
    except ProtocolError as exc:
        raise ProtocolError(f"invalid protocol variances: {exc}") from exc
    if parsed_variances != list(variances) or 0.0 not in parsed_variances:
        raise ProtocolError("protocol variances must be sorted and include 0")
    try:
        match_modes = parse_match_modes(
            protocol.get("match_modes"),
            default=(
                MNIST_FULL_MATCH_MODES
                if expected_dataset == "mnist"
                else CIFAR10_FULL_MATCH_MODES
            ),
        )
        alphas = parse_alpha_list(
            protocol.get("alphas"),
            default=(
                MNIST_FULL_ALPHAS
                if expected_dataset == "mnist"
                else CIFAR10_FULL_ALPHAS
            ),
        )
    except ProtocolError as exc:
        raise ProtocolError(f"invalid protocol match_modes/alphas: {exc}") from exc
    if match_modes != protocol.get("match_modes"):
        raise ProtocolError("protocol match_modes must be normalised and sorted")
    if alphas != protocol.get("alphas"):
        raise ProtocolError("protocol alphas must be normalised and sorted")
    evaluation = protocol.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ProtocolError("protocol evaluation must be an object")
    if int(evaluation.get("n_samples", 0)) < 1:
        raise ProtocolError("protocol evaluation.n_samples must be positive")
    split = protocol.get("split")
    if not isinstance(split, dict) or split.get("selection_split") != "val":
        raise ProtocolError("protocol split.selection_split must be 'val'")
    if (
        "final_evaluation_split" in split
        and split.get("final_evaluation_split") != "test"
    ):
        raise ProtocolError("protocol split.final_evaluation_split must be 'test'")
    if "test_only_final" in split and not bool(split.get("test_only_final")):
        raise ProtocolError("protocol split.test_only_final must be true")
    if not isinstance(protocol.get("geometry"), dict):
        raise ProtocolError("protocol geometry must be an object")
    geometry = protocol["geometry"]
    k_values = geometry.get("k_values")
    reference_k = geometry.get("reference_k")
    if not isinstance(k_values, list) or not k_values:
        raise ProtocolError("protocol geometry.k_values must be a non-empty list")
    if reference_k not in k_values:
        raise ProtocolError("protocol geometry.reference_k must be in k_values")
    if not isinstance(protocol.get("extractor"), dict):
        raise ProtocolError("protocol extractor must be an object")
    extractor = protocol["extractor"]
    if not str(extractor.get("id", "")):
        raise ProtocolError("protocol extractor.id must be non-empty")
    if expected_dataset == "cifar10":
        for key in (
            "weights_path",
            "weights_sha256",
            "torch_fidelity_version",
            "preprocessing",
        ):
            if not extractor.get(key):
                raise ProtocolError(
                    f"CIFAR-10 full protocol extractor requires non-empty {key!r}"
                )
        if str(extractor.get("weights_sha256")) != INCEPTION_WEIGHTS_SHA256:
            raise ProtocolError(
                "CIFAR-10 full protocol extractor.weights_sha256 does not match "
                "the fixed InceptionV3 weights sha256"
            )
    if not isinstance(protocol.get("training"), dict):
        raise ProtocolError("protocol training must be an object")
    return protocol


def protocol_signature(protocol: dict[str, Any]) -> dict[str, Any]:
    """Effective configuration used to detect conflicts with a locked protocol."""
    evaluation = protocol.get("evaluation", {})
    geometry = protocol.get("geometry", {})
    split = protocol.get("split", {})
    extractor = protocol.get("extractor", {})
    return json_safe(
        {
            "protocol_name": protocol.get("protocol_name"),
            "dataset": protocol.get("dataset"),
            "dims": protocol.get("dims"),
            "seeds": protocol.get("seeds"),
            "variances": protocol.get("variances"),
            "match_modes": protocol.get("match_modes"),
            "alphas": protocol.get("alphas"),
            "n_samples": evaluation.get("n_samples"),
            "pr_k": evaluation.get("pr_k"),
            "chunk_size": evaluation.get("chunk_size"),
            "geometry": {
                "rounding_rule": geometry.get("rounding_rule"),
                "k_values": geometry.get("k_values"),
                "reference_k": geometry.get("reference_k"),
                "val_quantile": geometry.get("val_quantile"),
                "relative_tolerance": geometry.get("relative_tolerance"),
            },
            "split": {
                "split_seed": split.get("split_seed"),
                "val_fraction": split.get("val_fraction"),
                "selection_split": split.get("selection_split"),
                "test_only_final": split.get("test_only_final"),
            },
            "extractor": {
                "id": extractor.get("id"),
                "weights_path": extractor.get("weights_path"),
                "weights_sha256": extractor.get("weights_sha256"),
                "torch_fidelity_version": extractor.get("torch_fidelity_version"),
                "preprocessing": extractor.get("preprocessing"),
            },
            "data_root": protocol.get("data_root"),
            "training": protocol.get("training"),
            "runtime_overrides": protocol.get("runtime_overrides", {}),
        }
    )


def write_protocol(path: Path | str, protocol: dict[str, Any]) -> Path:
    validate_protocol(protocol)
    return atomic_write_json(Path(path), protocol)


def load_protocol(path: Path | str) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ProtocolError(f"missing protocol file: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProtocolError(f"failed to read protocol {source}: {exc}") from exc
    return validate_protocol(payload)


def ensure_protocol(
    layout: Layout,
    protocol: dict[str, Any],
    *,
    protocol_name: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Write ``protocol`` if unlocked; otherwise require an identical lock."""
    validate_protocol(protocol)
    name = str(protocol_name or protocol.get("protocol_name") or PROTOCOL_NAME)
    path = layout.protocol_path(name)
    if path.is_file():
        stored = load_protocol(path)
        stored_sig = protocol_signature(stored)
        candidate_sig = protocol_signature(protocol)
        if stored_sig != candidate_sig:
            changed = sorted(
                key
                for key in set(stored_sig) | set(candidate_sig)
                if stored_sig.get(key) != candidate_sig.get(key)
            )
            raise ProtocolError(
                f"existing locked protocol {path} does not match requested "
                f"configuration (changed: {changed}); use a different output "
                "root or remove the locked protocol explicitly"
            )
        return stored, False
    write_protocol(path, protocol)
    return protocol, True


def ensure_mnist_protocol(
    layout: Layout, protocol: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    return ensure_protocol(layout, protocol, protocol_name=PROTOCOL_NAME)


def ensure_cifar10_protocol(
    layout: Layout, protocol: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    return ensure_protocol(layout, protocol, protocol_name=PROTOCOL_NAME_CIFAR10_FULL)


def shard_matrix_pairs(
    protocol: dict[str, Any], worker_index: int, num_workers: int
) -> list[tuple[int, int]]:
    if (
        isinstance(worker_index, bool)
        or isinstance(num_workers, bool)
        or int(num_workers) < 1
        or not 0 <= int(worker_index) < int(num_workers)
    ):
        raise ProtocolError(
            f"invalid worker_index={worker_index!r}, num_workers={num_workers!r}"
        )
    pairs = [
        (int(dim), int(seed))
        for dim in protocol.get("dims", [])
        for seed in protocol.get("seeds", [])
    ]
    return [
        pair
        for index, pair in enumerate(pairs)
        if index % int(num_workers) == int(worker_index)
    ]


def resolve_worker_config(
    options: dict[str, Any], env: dict[str, str] | None = None
) -> tuple[int, int]:
    environ = os.environ if env is None else env
    raw_index = options.get("worker_index")
    if raw_index is None:
        raw_index = environ.get("WORKER_INDEX", 0)
    raw_count = options.get("num_workers")
    if raw_count is None:
        raw_count = options.get("worker_count")
    if raw_count is None:
        raw_count = environ.get("WORKER_COUNT", 1)
    try:
        worker_index = int(raw_index)
        num_workers = int(raw_count)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(
            f"invalid worker sharding index/count: {raw_index!r}/{raw_count!r}"
        ) from exc
    if num_workers < 1 or not 0 <= worker_index < num_workers:
        raise ProtocolError(
            f"invalid worker_index={worker_index}, num_workers={num_workers}"
        )
    return worker_index, num_workers


# ---------------------------------------------------------------------------
# Geometry summary helpers
# ---------------------------------------------------------------------------


def read_geometry_summary(
    geometry_dir: Path | str,
    *,
    dataset: str = "mnist",
    dim: int | None = None,
    seed: int | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """Read a geometry run's status/dimension info without training anything."""
    source = Path(geometry_dir)
    geometry_id = source.name
    summary: dict[str, Any] = {
        "geometry_dir": str(source),
        "geometry_id": geometry_id,
        "dataset": dataset,
        "D": dim,
        "seed": seed,
        "status": "missing",
        "manifest_status": None,
        "reason": "",
        "d_est": None,
        "d_used": None,
        "relative_codim": None,
        "rounding_rule": None,
        "k_values": None,
        "reference_k": None,
        "tangent_dim": None,
        "codec_id": None,
        "normalization_id": None,
        "split_id": None,
        "n_bank": None,
        "bank_bytes": None,
        "bank_file_bytes": None,
        "index_bytes": None,
        "index_file_bytes": None,
        "latent_bank_path": None,
        "latent_index_path": None,
        "evaluable": False,
        "problems": [],
    }
    if not source.is_dir():
        summary["reason"] = f"missing geometry directory: {source}"
        return summary
    problems: list[dict[str, Any]] = []
    if verify:
        report = verify_run(source)
        if not report["ok"]:
            problems.extend(report["problems"])
    manifest: dict[str, Any] = {}
    config_inner: dict[str, Any] = {}
    geometry_doc: dict[str, Any] = {}
    thresholds_doc: dict[str, Any] = {}
    manifest_path = source / "manifest.json"
    try:
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            manifest = loaded
    except Exception as exc:  # noqa: BLE001 - corrupt manifests become problems
        problems.append(
            {
                "kind": "corrupt_manifest",
                "file": "manifest.json",
                "path": str(manifest_path),
                "error": str(exc),
            }
        )
    config_path = source / "config.json"
    if config_path.is_file():
        try:
            config_doc = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(config_doc, dict) and isinstance(
                config_doc.get("config"), dict
            ):
                config_inner = config_doc["config"]
        except Exception as exc:  # noqa: BLE001
            problems.append(
                {
                    "kind": "corrupt_json",
                    "file": "config.json",
                    "path": str(config_path),
                    "error": str(exc),
                }
            )
    geometry_path = source / "geometry.json"
    if geometry_path.is_file():
        try:
            loaded_geo = json.loads(geometry_path.read_text(encoding="utf-8"))
            if isinstance(loaded_geo, dict):
                geometry_doc = loaded_geo
        except Exception as exc:  # noqa: BLE001
            problems.append(
                {
                    "kind": "corrupt_json",
                    "file": "geometry.json",
                    "path": str(geometry_path),
                    "error": str(exc),
                }
            )
    thresholds_path = source / "thresholds.json"
    if thresholds_path.is_file():
        try:
            loaded_thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
            if isinstance(loaded_thresholds, dict):
                thresholds_doc = loaded_thresholds
        except Exception:  # noqa: BLE001 - optional diagnostic doc
            thresholds_doc = {}

    manifest_status = manifest.get("status")
    status = str(manifest_status or "missing")
    geometry_not_evaluable = bool(
        manifest_status == "not_evaluable"
        or geometry_doc.get("not_evaluable")
        or geometry_doc.get("status") == "not_evaluable"
        or manifest.get("geometry_not_evaluable")
    )
    if geometry_not_evaluable and manifest_status in (None, "ok"):
        status = "not_evaluable"
    if manifest_status == "failed":
        status = "failed"
    if problems and manifest_status not in ("failed", "not_evaluable"):
        # Missing/corrupt manifest or artifact hashes make the run unusable.
        status = "invalid"
    reason = str(
        geometry_doc.get("reason")
        or manifest.get("geometry_reason")
        or (manifest.get("reason") if status in ("not_evaluable", "failed") else "")
        or ""
    )
    ambient_raw = (
        geometry_doc.get("latent_dim")
        or geometry_doc.get("D")
        or config_inner.get("latent_dim")
        or manifest.get("D")
    )
    ambient = None
    try:
        ambient = None if ambient_raw is None else int(ambient_raw)
    except (TypeError, ValueError):
        ambient = None
    d_used_raw = geometry_doc.get("d_used", manifest.get("d_used"))
    tangent_raw = (
        geometry_doc.get("evaluation_tangent_dim")
        or geometry_doc.get("tangent_dim")
        or config_inner.get("tangent_dim")
        or manifest.get("tangent_dim")
    )
    tangent_dim = None
    try:
        tangent_dim = None if tangent_raw is None else int(tangent_raw)
    except (TypeError, ValueError):
        tangent_dim = None
    d_est_raw = geometry_doc.get("d_est", manifest.get("d_est"))
    d_est = None
    if d_est_raw is not None:
        try:
            d_est = float(d_est_raw)
        except (TypeError, ValueError):
            d_est = None
    rounding_rule = str(
        geometry_doc.get("rounding_rule")
        or config_inner.get("rounding_rule")
        or manifest.get("rounding_rule")
        or ""
    )
    d_used: int | None = None
    if d_used_raw is not None:
        try:
            d_used = int(d_used_raw)
        except (TypeError, ValueError):
            d_used = None
    elif d_est is not None and rounding_rule in ("round", "floor", "ceil"):
        if rounding_rule == "round":
            d_used = int(np.floor(d_est + 0.5))
        elif rounding_rule == "floor":
            d_used = int(np.floor(d_est))
        else:
            d_used = int(np.ceil(d_est))
    else:
        d_used = tangent_dim
    if d_est is None and d_used is not None:
        d_est = float(d_used)
    relative_codim_raw = geometry_doc.get(
        "relative_codimension",
        geometry_doc.get("relative_codim", manifest.get("relative_codim")),
    )
    if relative_codim_raw is None:
        if ambient and d_used is not None:
            relative_codim = float(ambient - d_used) / float(ambient)
        else:
            relative_codim = None
    else:
        try:
            relative_codim = float(relative_codim_raw)
        except (TypeError, ValueError):
            relative_codim = None
    k_values_raw = (
        geometry_doc.get("k_values")
        or thresholds_doc.get("k_values")
        or config_inner.get("k_values")
        or manifest.get("k_values")
    )
    k_values = None
    if isinstance(k_values_raw, (list, tuple)):
        try:
            k_values = [int(value) for value in k_values_raw]
        except (TypeError, ValueError):
            k_values = None
    reference_raw = (
        geometry_doc.get("reference_k")
        or thresholds_doc.get("reference_k")
        or config_inner.get("reference_k")
        or manifest.get("reference_k")
    )
    reference_k = None
    if reference_raw is not None:
        try:
            reference_k = int(reference_raw)
        except (TypeError, ValueError):
            reference_k = None
    binding = dict(geometry_doc.get("binding") or {})
    bank_doc = (
        geometry_doc.get("bank") if isinstance(geometry_doc.get("bank"), dict) else {}
    )

    def _as_int(value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    n_bank = _as_int(manifest.get("n_bank", bank_doc.get("n_samples")))
    bank_bytes = _as_int(manifest.get("bank_bytes", bank_doc.get("bank_bytes")))
    bank_file_bytes = _as_int(
        manifest.get("bank_file_bytes", bank_doc.get("bank_file_bytes"))
    )
    index_bytes = _as_int(manifest.get("index_bytes", bank_doc.get("index_bytes")))
    index_file_bytes = _as_int(
        manifest.get("index_file_bytes", bank_doc.get("index_file_bytes"))
    )
    evaluable = bool(
        status == "ok"
        and not geometry_not_evaluable
        and d_used is not None
        and 0 <= int(d_used) < int(ambient if ambient is not None else (dim or 0))
        and tangent_dim is not None
        and 0 <= int(tangent_dim) < int(ambient if ambient is not None else (dim or 0))
        and int(d_used) == int(tangent_dim)
    )
    if status == "ok" and not evaluable and not reason:
        if d_used is not None and ambient and int(d_used) >= int(ambient):
            reason = "d_used_ge_D_no_normal_space"
        else:
            reason = "no_normal_space"
    summary.update(
        {
            "dataset": str(
                geometry_doc.get("dataset")
                or config_inner.get("dataset")
                or manifest.get("dataset")
                or dataset
            ).lower(),
            "D": int(
                ambient if ambient is not None else (dim if dim is not None else 0)
            ),
            "seed": int(
                geometry_doc.get("seed")
                if geometry_doc.get("seed") is not None
                else manifest.get("seed", seed if seed is not None else 0)
            ),
            "status": status,
            "manifest_status": manifest_status,
            "reason": reason,
            "d_est": d_est,
            "d_used": d_used,
            "relative_codim": relative_codim,
            "rounding_rule": rounding_rule or None,
            "k_values": k_values,
            "reference_k": reference_k,
            "tangent_dim": tangent_dim,
            "codec_id": geometry_doc.get("codec_id")
            or binding.get("codec_id")
            or manifest.get("codec_id"),
            "normalization_id": geometry_doc.get("normalization_id")
            or binding.get("normalization_id")
            or manifest.get("normalization_id"),
            "split_id": geometry_doc.get("split_id")
            or binding.get("split_id")
            or manifest.get("split_id"),
            "n_bank": n_bank,
            "bank_bytes": bank_bytes,
            "bank_file_bytes": bank_file_bytes,
            "index_bytes": index_bytes,
            "index_file_bytes": index_file_bytes,
            "latent_bank_path": str(source / "latent_bank.npy"),
            "latent_index_path": str(source / "latent_index.pkl"),
            "evaluable": evaluable,
            "problems": problems,
        }
    )
    return summary


def discover_geometry_summaries(
    layout: Layout,
    *,
    dataset: str,
    dim: int,
    seed: int,
    output_root: Path | str | None = None,
) -> list[dict[str, Any]]:
    root = (
        Path(layout.root) / "geometry" / dataset / f"D_{int(dim)}" / f"seed_{int(seed)}"
    )
    summaries: list[dict[str, Any]] = []
    if root.is_dir():
        for directory in sorted(path for path in root.iterdir() if path.is_dir()):
            summary = read_geometry_summary(
                directory, dataset=dataset, dim=dim, seed=seed
            )
            summaries.append(summary)
    return summaries


def _json_object_or_empty(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - unreadable run metadata is simply skipped
        return {}
    return payload if isinstance(payload, dict) else {}


def _geometry_id_from_docs(
    manifest: dict[str, Any],
    config_doc: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> str | None:
    inner = (
        config_doc.get("config") if isinstance(config_doc.get("config"), dict) else {}
    )
    candidates = [
        manifest.get("geometry_id"),
        inner.get("geometry_id"),
        config_doc.get("geometry_id"),
    ]
    if metrics:
        candidates.append(metrics.get("geometry_id"))
        memory = metrics.get("memory")
        if isinstance(memory, dict):
            candidates.append(memory.get("geometry_id"))
    for value in candidates:
        if value is not None and str(value) not in ("", "None"):
            return str(value)
    return None


def _pair_from_geometry_path(path: Path) -> tuple[int, int] | None:
    dim = seed = None
    for part in path.parts:
        if part.startswith("D_") and part[2:].isdigit():
            dim = int(part[2:])
        elif part.startswith("seed_") and part[5:].isdigit():
            seed = int(part[5:])
    if dim is None or seed is None:
        return None
    return dim, seed


def collect_referenced_geometry_ids(
    output_root: Path | str, dataset: str
) -> dict[tuple[int, int], dict[str, int]]:
    """Count geometry IDs referenced by existing flow/sample/evaluation runs.

    The scan is strictly read-only and tolerates partial or corrupt run
    directories so reports and summaries can localize bad runs elsewhere.
    """
    root = Path(output_root)
    normalized_dataset = str(dataset).lower()
    references: dict[tuple[int, int], dict[str, int]] = {}

    def _record(
        path: Path,
        manifest: dict[str, Any],
        config_doc: dict[str, Any],
        metrics: dict[str, Any] | None = None,
    ) -> None:
        geometry_id = _geometry_id_from_docs(manifest, config_doc, metrics)
        if geometry_id is None:
            return
        pair = _pair_from_geometry_path(path)
        if pair is None:
            dim_raw = manifest.get("D", manifest.get("latent_dim"))
            seed_raw = manifest.get("seed")
            if dim_raw is None or seed_raw is None:
                return
            try:
                pair = (int(dim_raw), int(seed_raw))
            except (TypeError, ValueError):
                return
        bucket = references.setdefault(pair, {})
        bucket[geometry_id] = bucket.get(geometry_id, 0) + 1

    # Flows (NID flows bind geometry explicitly).
    flow_root = root / "flows" / normalized_dataset
    if flow_root.is_dir():
        for run_dir in sorted(
            path for path in flow_root.glob("D_*/seed_*/*") if path.is_dir()
        ):
            manifest = _json_object_or_empty(run_dir / "manifest.json")
            config_doc = _json_object_or_empty(run_dir / "config.json")
            _record(run_dir, manifest, config_doc)

    # Samples (geometry groups bind a geometry run in manifest/config).
    sample_root = root / "samples" / normalized_dataset
    if sample_root.is_dir():
        run_dirs: set[Path] = set()
        for name in ("manifest.json", "config.json"):
            for path in sample_root.rglob(name):
                run_dirs.add(path.parent)
        for run_dir in sorted(run_dirs):
            manifest = _json_object_or_empty(run_dir / "manifest.json")
            config_doc = _json_object_or_empty(run_dir / "config.json")
            _record(run_dir, manifest, config_doc)

    # Evaluations (manifests/metrics propagate sample geometry lineage).
    eval_root = root / "evaluation" / normalized_dataset
    if eval_root.is_dir():
        for run_dir in sorted(
            path for path in eval_root.glob("D_*/seed_*/*") if path.is_dir()
        ):
            manifest = _json_object_or_empty(run_dir / "manifest.json")
            config_doc = _json_object_or_empty(run_dir / "config.json")
            metrics = _json_object_or_empty(run_dir / "metrics.json")
            _record(run_dir, manifest, config_doc, metrics)
    return references


def select_geometry_summary(
    summaries: list[dict[str, Any]],
    *,
    referenced_ids: Any = None,
    codec_id: str | None = None,
    normalization_id: str | None = None,
    split_id: str | None = None,
) -> dict[str, Any] | None:
    """Pick the deterministic geometry summary, preferring referenced runs.

    When ``referenced_ids`` (an iterable of IDs or a mapping of ID -> run count)
    is supplied, geometry runs actually referenced by existing flow/sample/
    evaluation artifacts are preferred.  Codec/normalization/split binding
    filters are applied to disambiguate candidate summaries.
    """
    if not summaries:
        return None
    if referenced_ids is None:
        ref_set: set[str] = set()
    elif isinstance(referenced_ids, dict):
        ref_set = {
            str(key)
            for key, count in referenced_ids.items()
            if count is not None and count != 0
        }
    else:
        ref_set = {str(item) for item in referenced_ids if item is not None}

    def _binding_ok(entry: dict[str, Any]) -> bool:
        for key, expected in (
            ("codec_id", codec_id),
            ("normalization_id", normalization_id),
            ("split_id", split_id),
        ):
            if expected is None:
                continue
            actual = entry.get(key)
            if actual is not None and str(actual) != str(expected):
                return False
        return True

    candidates = list(summaries)
    if ref_set:
        referenced = [
            entry
            for entry in candidates
            if str(entry.get("geometry_id") or "") in ref_set
        ]
        if referenced:
            bound = [entry for entry in referenced if _binding_ok(entry)]
            candidates = bound or referenced
        else:
            bound = [entry for entry in candidates if _binding_ok(entry)]
            if bound:
                candidates = bound
    else:
        bound = [entry for entry in candidates if _binding_ok(entry)]
        if bound:
            candidates = bound
    for target in ("ok", "not_evaluable", "failed", "invalid"):
        matches = [entry for entry in candidates if entry.get("status") == target]
        if matches:
            return min(matches, key=lambda entry: str(entry.get("geometry_id") or ""))
    return min(candidates, key=lambda entry: str(entry.get("geometry_id") or ""))


# ---------------------------------------------------------------------------
# Matrix expansion
# ---------------------------------------------------------------------------

_DEFAULT_SCENE = object()


def _normalize_geometry_entry(
    entry: dict[str, Any] | None, *, dim: int, seed: int
) -> dict[str, Any]:
    if not isinstance(entry, dict):
        return {
            "geometry_id": None,
            "geometry_dir": None,
            "status": "missing",
            "reason": "",
            "d_est": None,
            "d_used": None,
            "relative_codim": None,
            "rounding_rule": None,
            "k_values": None,
            "reference_k": None,
            "evaluable": False,
        }
    normalized = dict(entry)
    normalized.setdefault("geometry_id", None)
    normalized.setdefault("geometry_dir", None)
    status = str(normalized.get("status") or "missing")
    normalized["status"] = status
    d_used = normalized.get("d_used")
    evaluable = normalized.get("evaluable")
    if evaluable is None:
        evaluable = bool(
            status == "ok" and d_used is not None and 0 <= int(d_used) < int(dim)
        )
    normalized["evaluable"] = bool(
        status == "ok"
        and evaluable
        and d_used is not None
        and 0 <= int(d_used) < int(dim)
    )
    normalized.setdefault("reason", "")
    return normalized


def build_full_plan(
    protocol: dict[str, Any],
    *,
    geometry_by_pair: dict[tuple[int, int], dict[str, Any]] | None = None,
    split: str = "val",
    pairs: list[tuple[int, int]] | None = None,
    sample_seed_override: int | None = None,
    n_samples_override: int | None = None,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Expand the protocol into planned flows, samples and skipped entries."""
    if split not in ("val", "test"):
        raise ProtocolError(f"unsupported split {split!r}")
    validate_protocol(protocol)
    dataset = str(protocol.get("dataset", "mnist"))
    dims = [int(value) for value in protocol["dims"]]
    seeds = [int(value) for value in protocol["seeds"]]
    variances = sorted(float(value) for value in protocol["variances"])
    positives = [value for value in variances if value > 0.0]
    match_modes = [str(value) for value in protocol["match_modes"]]
    alphas = [float(value) for value in protocol["alphas"]]
    evaluation = protocol["evaluation"]
    n_samples = int(
        n_samples_override
        if n_samples_override is not None
        else evaluation.get("n_samples", DEFAULT_EVALUATION_SAMPLES)
    )
    if n_samples < 1:
        raise ProtocolError("n_samples must be positive")
    runtime_overrides = protocol.get("runtime_overrides") or {}
    override_sample_seed = runtime_overrides.get("sample_seed")
    if sample_seed_override is None and override_sample_seed is not None:
        sample_seed_override = int(override_sample_seed)
    if pairs is None:
        selected_pairs = [(dim, seed) for dim in dims for seed in seeds]
    else:
        allowed = {(int(d), int(s)) for d in dims for s in seeds}
        selected_pairs = []
        for pair in pairs:
            normalized = (int(pair[0]), int(pair[1]))
            if normalized not in allowed:
                raise ProtocolError(f"pair {pair!r} is not part of the protocol")
            selected_pairs.append(normalized)
    layout = Layout(Path(output_root) if output_root is not None else Path("."))

    flow_runs: list[dict[str, Any]] = []
    sample_runs: list[dict[str, Any]] = []
    not_evaluable: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    pair_records: list[dict[str, Any]] = []

    def _flow_dir(dim: int, seed: int, flow_id: str) -> str:
        return str(layout.flow_dir(dataset, dim, seed, flow_id))

    def _sample_entry(
        *,
        group: str,
        alpha: float | None,
        dim: int,
        seed: int,
        sample_seed: int,
        n_samples_value: int,
        split_name: str,
        flow_id: str,
        y_batch_id: str | None,
        base_batch_id: str | None,
        variance: float,
        sig2_actual: float | None,
        match_mode: str | None,
        geometry_id: str | None,
        geometry_dir: str | None,
        geometry_evaluable: bool,
        status: str,
        reason: str,
        is_canonical: bool = True,
        cli_sig2_ref: float | None = None,
        cli_match_mode: str | None = None,
        flow_match_mode: str | None = None,
        flow_sig2_ref: float | None = None,
        configurations: list[dict[str, Any]] | None = None,
        path_override: str | None = None,
    ) -> dict[str, Any]:
        artifact_alpha = alpha if group in ("F", "E") else None
        artifact_id = (
            make_sample_artifact_id(group, split_name, alpha=artifact_alpha)
            if flow_id
            else None
        )
        run_id = (
            make_sample_run_id(
                group,
                dataset,
                dim,
                seed,
                sample_seed,
                n_samples_value,
                split_name,
                alpha=artifact_alpha,
            )
            if flow_id
            else f"sample_{group}_{dataset}_D{dim}_seed{seed}_{split_name}"
        )
        if path_override is not None:
            run_dir = path_override
        elif flow_id and y_batch_id and artifact_id:
            run_dir = str(
                layout.sample_dir(dataset, dim, seed, flow_id, y_batch_id, artifact_id)
            )
        else:
            run_dir = None
        return {
            "key": f"{flow_id or group}|{group}|{alpha}|{split_name}|{variance}|{match_mode}",
            "dataset": dataset,
            "D": int(dim),
            "seed": int(seed),
            "split": split_name,
            "sample_seed": int(sample_seed),
            "n_samples": int(n_samples_value),
            "group": group,
            "alpha": None if alpha is None else float(alpha),
            "variance": float(variance),
            "sig2_ref": float(variance),
            "sig2_actual": None if sig2_actual is None else float(sig2_actual),
            "match_mode": match_mode,
            "flow_id": flow_id,
            "flow_match_mode": flow_match_mode,
            "flow_sig2_ref": flow_sig2_ref,
            "cli_sig2_ref": (
                float(cli_sig2_ref) if cli_sig2_ref is not None else float(variance)
            ),
            "cli_match_mode": cli_match_mode
            if cli_match_mode is not None
            else match_mode,
            "y_batch_id": y_batch_id,
            "base_batch_id": base_batch_id,
            "artifact_id": artifact_id,
            "sample_run_id": run_id,
            "sample_run_dir": run_dir,
            "flow_dir": _flow_dir(dim, seed, flow_id) if flow_id else None,
            "geometry_id": geometry_id,
            "geometry_dir": geometry_dir,
            "geometry_comparable": bool(geometry_evaluable),
            "geometry_evaluable": bool(geometry_evaluable),
            "is_canonical": bool(is_canonical),
            "configurations": configurations or [],
            "status": status,
            "reason": reason,
        }

    for dim, seed in selected_pairs:
        geometry = _normalize_geometry_entry(
            (geometry_by_pair or {}).get((dim, seed)), dim=dim, seed=seed
        )
        geometry_usable = bool(geometry["evaluable"])
        geometry_id = geometry.get("geometry_id")
        geometry_dir = geometry.get("geometry_dir")
        geometry_status = geometry["status"]
        geometry_reason = str(geometry.get("reason") or "")
        sample_seed = (
            seed if sample_seed_override is None else int(sample_seed_override)
        )
        base_batch_id = make_base_batch_id(dim, n_samples, sample_seed)

        def _geometry_skip_status_reason(
            geometry_status: str = geometry_status,
            geometry_usable: bool = geometry_usable,
            geometry_reason: str = geometry_reason,
        ) -> tuple[str, str]:
            if geometry_status == "not_evaluable" or (
                geometry_status == "ok" and not geometry_usable
            ):
                return (
                    "not_evaluable",
                    geometry_reason or "geometry not evaluable (no normal space)",
                )
            detail = geometry_reason or f"geometry status={geometry_status}"
            return "skipped", f"geometry {geometry_status}: {detail}"

        # Group A flow and sample (sigma2 = 0 baseline).
        flow_a_id = default_flow_id(dataset, dim, seed)
        flow_runs.append(
            {
                "key": f"flow_A_D{dim}_seed{seed}",
                "dataset": dataset,
                "D": int(dim),
                "seed": int(seed),
                "flow_id": flow_a_id,
                "group": "A",
                "inflation": "none",
                "sig2_ref": 0.0,
                "sig2_actual": 0.0,
                "match_mode": None,
                "geometry_id": geometry_id,
                "geometry_dir": geometry_dir,
                "geometry_evaluable": geometry_usable,
                "configurations": [{"variance": 0.0, "match_mode": None}],
                "canonical_config": None,
                "status": "planned",
                "reason": "",
                "flow_dir": _flow_dir(dim, seed, flow_a_id),
            }
        )
        y_a = make_y_batch_id(flow_a_id, base_batch_id)
        sample_runs.append(
            _sample_entry(
                group="A",
                alpha=None,
                dim=dim,
                seed=seed,
                sample_seed=sample_seed,
                n_samples_value=n_samples,
                split_name=split,
                flow_id=flow_a_id,
                y_batch_id=y_a,
                base_batch_id=base_batch_id,
                variance=0.0,
                sig2_actual=0.0,
                match_mode=None,
                geometry_id=geometry_id,
                geometry_dir=geometry_dir,
                geometry_evaluable=geometry_usable,
                status="planned",
                reason="",
                is_canonical=True,
                cli_sig2_ref=0.0,
                cli_match_mode=None,
                flow_match_mode=None,
                flow_sig2_ref=0.0,
                configurations=[{"variance": 0.0, "match_mode": None}],
            )
        )

        # IID flows: one per positive variance, shared by B/C/F/pca_B.
        iid_flows: dict[float, dict[str, Any]] = {}
        for variance in positives:
            flow_id = default_flow_id(
                dataset, dim, seed, inflation="iid", sig2=variance
            )
            flow_entry = {
                "key": f"flow_B_D{dim}_seed{seed}_sig2_{format_float(variance)}",
                "dataset": dataset,
                "D": int(dim),
                "seed": int(seed),
                "flow_id": flow_id,
                "group": "B",
                "inflation": "iid",
                "sig2_ref": float(variance),
                "sig2_actual": float(variance),
                "match_mode": None,
                "geometry_id": geometry_id,
                "geometry_dir": geometry_dir,
                "geometry_evaluable": geometry_usable,
                "configurations": [{"variance": float(variance), "match_mode": None}],
                "canonical_config": {"variance": float(variance), "match_mode": None},
                "status": "planned",
                "reason": "",
                "flow_dir": _flow_dir(dim, seed, flow_id),
            }
            flow_runs.append(flow_entry)
            iid_flows[variance] = flow_entry
            y_iid = make_y_batch_id(flow_id, base_batch_id)
            for group in ("B", "C"):
                sample_runs.append(
                    _sample_entry(
                        group=group,
                        alpha=None,
                        dim=dim,
                        seed=seed,
                        sample_seed=sample_seed,
                        n_samples_value=n_samples,
                        split_name=split,
                        flow_id=flow_id,
                        y_batch_id=y_iid,
                        base_batch_id=base_batch_id,
                        variance=variance,
                        sig2_actual=float(variance),
                        match_mode=None,
                        geometry_id=geometry_id,
                        geometry_dir=geometry_dir,
                        geometry_evaluable=geometry_usable,
                        status="planned",
                        reason="",
                        is_canonical=True,
                        cli_sig2_ref=float(variance),
                        cli_match_mode=None,
                        flow_match_mode=None,
                        flow_sig2_ref=float(variance),
                        configurations=flow_entry["configurations"],
                    )
                )
            if geometry_usable:
                for alpha in alphas:
                    sample_runs.append(
                        _sample_entry(
                            group="F",
                            alpha=alpha,
                            dim=dim,
                            seed=seed,
                            sample_seed=sample_seed,
                            n_samples_value=n_samples,
                            split_name=split,
                            flow_id=flow_id,
                            y_batch_id=y_iid,
                            base_batch_id=base_batch_id,
                            variance=variance,
                            sig2_actual=float(variance),
                            match_mode=None,
                            geometry_id=geometry_id,
                            geometry_dir=geometry_dir,
                            geometry_evaluable=True,
                            status="planned",
                            reason="",
                            is_canonical=True,
                            cli_sig2_ref=float(variance),
                            cli_match_mode=None,
                            flow_match_mode=None,
                            flow_sig2_ref=float(variance),
                            configurations=flow_entry["configurations"],
                        )
                    )
                sample_runs.append(
                    _sample_entry(
                        group="pca_B",
                        alpha=1.0,
                        dim=dim,
                        seed=seed,
                        sample_seed=sample_seed,
                        n_samples_value=n_samples,
                        split_name=split,
                        flow_id=flow_id,
                        y_batch_id=y_iid,
                        base_batch_id=base_batch_id,
                        variance=variance,
                        sig2_actual=float(variance),
                        match_mode=None,
                        geometry_id=geometry_id,
                        geometry_dir=geometry_dir,
                        geometry_evaluable=True,
                        status="planned",
                        reason="",
                        is_canonical=True,
                        cli_sig2_ref=float(variance),
                        cli_match_mode=None,
                        flow_match_mode=None,
                        flow_sig2_ref=float(variance),
                        configurations=flow_entry["configurations"],
                    )
                )
            else:
                skip_status, skip_reason = _geometry_skip_status_reason()
                for alpha in alphas:
                    entry = _sample_entry(
                        group="F",
                        alpha=alpha,
                        dim=dim,
                        seed=seed,
                        sample_seed=sample_seed,
                        n_samples_value=n_samples,
                        split_name=split,
                        flow_id=flow_id,
                        y_batch_id=y_iid,
                        base_batch_id=base_batch_id,
                        variance=variance,
                        sig2_actual=float(variance),
                        match_mode=None,
                        geometry_id=geometry_id,
                        geometry_dir=geometry_dir,
                        geometry_evaluable=False,
                        status=skip_status,
                        reason=skip_reason,
                        is_canonical=True,
                        cli_sig2_ref=float(variance),
                        cli_match_mode=None,
                        flow_match_mode=None,
                        flow_sig2_ref=float(variance),
                        configurations=flow_entry["configurations"],
                    )
                    sample_runs.append(entry)
                    skipped.append(entry)
                    if skip_status == "not_evaluable":
                        not_evaluable.append(entry)
                pca_entry = _sample_entry(
                    group="pca_B",
                    alpha=1.0,
                    dim=dim,
                    seed=seed,
                    sample_seed=sample_seed,
                    n_samples_value=n_samples,
                    split_name=split,
                    flow_id=flow_id,
                    y_batch_id=y_iid,
                    base_batch_id=base_batch_id,
                    variance=variance,
                    sig2_actual=float(variance),
                    match_mode=None,
                    geometry_id=geometry_id,
                    geometry_dir=geometry_dir,
                    geometry_evaluable=False,
                    status=skip_status,
                    reason=skip_reason,
                    is_canonical=True,
                    cli_sig2_ref=float(variance),
                    cli_match_mode=None,
                    flow_match_mode=None,
                    flow_sig2_ref=float(variance),
                    configurations=flow_entry["configurations"],
                )
                sample_runs.append(pca_entry)
                skipped.append(pca_entry)
                if skip_status == "not_evaluable":
                    not_evaluable.append(pca_entry)

        # NID flows and samples, deduplicated by actual directional variance.
        nid_flows_by_id: dict[str, dict[str, Any]] = {}
        nid_config_entries: list[dict[str, Any]] = []
        for variance in positives:
            for match_mode in match_modes:
                if geometry_usable:
                    try:
                        actual = float(
                            resolve_nid_variance(
                                variance,
                                dim,
                                int(geometry["d_used"]),
                                match_mode,
                            )
                        )
                    except FlowError:
                        geometry_usable = False
                        skip_status, skip_reason = _geometry_skip_status_reason()
                        config_entry = {
                            "variance": variance,
                            "match_mode": match_mode,
                            "status": skip_status,
                            "reason": skip_reason,
                        }
                        nid_config_entries.append(config_entry)
                        continue
                    flow_id = default_flow_id(
                        dataset, dim, seed, inflation="nid", sig2=actual
                    )
                    config_entry = {
                        "variance": float(variance),
                        "match_mode": match_mode,
                        "sig2_ref": float(variance),
                        "sig2_actual": actual,
                        "flow_id": flow_id,
                        "status": "planned",
                        "reason": "",
                    }
                    nid_config_entries.append(config_entry)
                    if flow_id not in nid_flows_by_id:
                        flow_entry = {
                            "key": f"flow_D_D{dim}_seed{seed}_nid_sig2_{format_float(actual)}",
                            "dataset": dataset,
                            "D": int(dim),
                            "seed": int(seed),
                            "flow_id": flow_id,
                            "group": "D",
                            "inflation": "nid",
                            "sig2_ref": float(variance),
                            "sig2_actual": actual,
                            "match_mode": match_mode,
                            "geometry_id": geometry_id,
                            "geometry_dir": geometry_dir,
                            "geometry_evaluable": True,
                            "configurations": [],
                            "canonical_config": None,
                            "status": "planned",
                            "reason": "",
                            "flow_dir": _flow_dir(dim, seed, flow_id),
                        }
                        nid_flows_by_id[flow_id] = flow_entry
                        flow_runs.append(flow_entry)
                    nid_flows_by_id[flow_id]["configurations"].append(
                        {
                            "variance": float(variance),
                            "match_mode": match_mode,
                            "sig2_ref": float(variance),
                            "sig2_actual": actual,
                        }
                    )
                else:
                    skip_status, skip_reason = _geometry_skip_status_reason()
                    nid_config_entries.append(
                        {
                            "variance": float(variance),
                            "match_mode": match_mode,
                            "status": skip_status,
                            "reason": skip_reason,
                        }
                    )
        for flow_entry in nid_flows_by_id.values():
            configs = sorted(
                flow_entry["configurations"],
                key=lambda item: (float(item["variance"]), str(item["match_mode"])),
            )
            canonical = {
                "variance": float(configs[0]["variance"]),
                "match_mode": str(configs[0]["match_mode"]),
            }
            flow_entry["canonical_config"] = canonical
            flow_entry["configurations"] = configs
        for config in nid_config_entries:
            variance = float(config["variance"])
            match_mode = str(config["match_mode"])
            if config["status"] != "planned":
                skip_status = config["status"]
                skip_reason = config["reason"]
                groups: list[tuple[str, float | None]] = [("D", None)]
                groups.extend(("E", alpha) for alpha in alphas)
                groups.append(("pca_D", 1.0))
                for group, alpha in groups:
                    entry = _sample_entry(
                        group=group,
                        alpha=alpha,
                        dim=dim,
                        seed=seed,
                        sample_seed=sample_seed,
                        n_samples_value=n_samples,
                        split_name=split,
                        flow_id=None,
                        y_batch_id=None,
                        base_batch_id=base_batch_id,
                        variance=variance,
                        sig2_actual=None,
                        match_mode=match_mode,
                        geometry_id=geometry_id,
                        geometry_dir=geometry_dir,
                        geometry_evaluable=False,
                        status=skip_status,
                        reason=skip_reason,
                        is_canonical=True,
                        cli_sig2_ref=variance,
                        cli_match_mode=match_mode,
                        flow_match_mode=match_mode,
                        flow_sig2_ref=variance,
                        configurations=[],
                    )
                    sample_runs.append(entry)
                    skipped.append(entry)
                    if skip_status == "not_evaluable":
                        not_evaluable.append(entry)
                continue
            flow_entry = nid_flows_by_id[config["flow_id"]]
            canonical = flow_entry["canonical_config"]
            is_canonical = (
                float(canonical["variance"]) == variance
                and str(canonical["match_mode"]) == match_mode
            )
            y_nid = make_y_batch_id(flow_entry["flow_id"], base_batch_id)
            groups = [("D", None)]
            groups.extend(("E", alpha) for alpha in alphas)
            groups.append(("pca_D", 1.0))
            for group, alpha in groups:
                sample_runs.append(
                    _sample_entry(
                        group=group,
                        alpha=alpha,
                        dim=dim,
                        seed=seed,
                        sample_seed=sample_seed,
                        n_samples_value=n_samples,
                        split_name=split,
                        flow_id=flow_entry["flow_id"],
                        y_batch_id=y_nid,
                        base_batch_id=base_batch_id,
                        variance=variance,
                        sig2_actual=float(config["sig2_actual"]),
                        match_mode=match_mode,
                        geometry_id=geometry_id,
                        geometry_dir=geometry_dir,
                        geometry_evaluable=True,
                        status="planned",
                        reason="",
                        is_canonical=is_canonical,
                        cli_sig2_ref=float(canonical["variance"]),
                        cli_match_mode=str(canonical["match_mode"]),
                        flow_match_mode=str(canonical["match_mode"]),
                        flow_sig2_ref=float(canonical["variance"]),
                        configurations=flow_entry["configurations"],
                    )
                )
        pair_records.append(
            {
                "D": int(dim),
                "seed": int(seed),
                "sample_seed": int(sample_seed),
                "n_samples": int(n_samples),
                "base_batch_id": base_batch_id,
                "geometry": geometry,
                "geometry_status": geometry_status,
                "geometry_evaluable": bool(geometry["evaluable"]),
            }
        )
    return {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "protocol_name": protocol.get(
            "protocol_name",
            PROTOCOL_NAME_CIFAR10_FULL if dataset == "cifar10" else PROTOCOL_NAME,
        ),
        "dataset": dataset,
        "split": split,
        "n_samples": int(n_samples),
        "dims": dims,
        "seeds": seeds,
        "variances": variances,
        "match_modes": match_modes,
        "alphas": alphas,
        "pairs": pair_records,
        "flow_runs": flow_runs,
        "sample_runs": sample_runs,
        "skipped": skipped,
        "not_evaluable": not_evaluable,
        "geometry_by_pair": {
            f"{dim}_{seed}": entry
            for (dim, seed), entry in sorted((geometry_by_pair or {}).items())
        },
    }


def build_mnist_full_plan(protocol: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return build_full_plan(protocol, **kwargs)


def build_cifar10_full_plan(protocol: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return build_full_plan(protocol, **kwargs)


def make_full_eval_id(
    *,
    dataset: str,
    dim: int,
    seed: int,
    flow_id: str,
    group: str,
    alpha: float | None,
    sample_seed: int,
    n_samples: int,
    split: str,
) -> str:
    token = (
        f"eval_full_{group}_{dataset}_D{int(dim)}_seed{int(seed)}_{flow_id}"
        f"_sample_seed{int(sample_seed)}_n{int(n_samples)}_{split}"
    )
    if group in ("F", "E") and alpha is not None:
        token += f"_alpha_{format_float(float(alpha))}"
    return token


__all__ = [
    "CIFAR10_FULL_ALPHAS",
    "CIFAR10_FULL_DIMS",
    "CIFAR10_FULL_INITIAL_VARIANCES",
    "CIFAR10_FULL_MATCH_MODES",
    "CIFAR10_FULL_SEEDS",
    "DEFAULT_CIFAR10_EXTRACTOR_ID",
    "DEFAULT_CIFAR10_EXTRACTOR_PREPROCESSING",
    "DEFAULT_CIFAR10_TRAINING",
    "DEFAULT_EVALUATION_SAMPLES",
    "DEFAULT_EXTRACTOR_ID",
    "DEFAULT_GEOMETRY_CONFIG",
    "DEFAULT_TRAINING",
    "METRIC_ALIASES",
    "METRIC_FIELDS",
    "MNIST_FULL_ALPHAS",
    "MNIST_FULL_DIMS",
    "MNIST_FULL_INITIAL_VARIANCES",
    "MNIST_FULL_MATCH_MODES",
    "MNIST_FULL_SEEDS",
    "NLL_POLICY",
    "PRESET_CIFAR10_FULL",
    "PRESET_MNIST_FULL",
    "PROTOCOL_NAME",
    "PROTOCOL_NAME_CIFAR10_FULL",
    "ProtocolError",
    "build_cifar10_full_plan",
    "build_cifar10_protocol",
    "build_full_plan",
    "build_mnist_full_plan",
    "build_mnist_protocol",
    "collect_referenced_geometry_ids",
    "discover_geometry_summaries",
    "ensure_cifar10_protocol",
    "ensure_mnist_protocol",
    "ensure_protocol",
    "find_pilot_summary",
    "load_protocol",
    "make_full_eval_id",
    "parse_alpha_list",
    "parse_int_list",
    "parse_match_modes",
    "parse_variances",
    "protocol_signature",
    "read_geometry_summary",
    "read_pilot_reference",
    "resolve_worker_config",
    "select_geometry_summary",
    "shard_matrix_pairs",
    "validate_protocol",
    "write_protocol",
]
