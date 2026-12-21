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
    STATUS_FAILED,
    STATUS_NOT_EVALUABLE,
    STATUS_OK,
    Layout,
    RunContext,
    find_run_dirs,
    load_manifest,
    verify_run,
)
from image_generation.common import (
    atomic_save_npy,
    atomic_save_npz,
    format_float,
    resolve_device,
)
from image_generation.denoise import (
    DenoiseError,
    estimate_generation_geometry,
    load_geometry_reference,
)
from image_generation.flows import (
    FlowError,
    default_flow_id,
    describe_nid_geometry,
    flow_score,
    load_codec_artifacts,
    load_flow,
    normalize_dataset_name,
    normalize_match_mode,
    resolve_nid_variance,
)
from image_generation.latent_geometry import resolve_geometry_dir
from image_generation.sampling import (
    SHARED_Y_ARRAY_FILENAME,
    SHARED_Y_META_FILENAME,
    generate_base_epsilon,
    image_batch_statistics,
    latent_batch_sha256,
    load_shared_y_batch,
    make_base_batch_id,
    make_sample_artifact_id,
    make_sample_run_id,
    make_y_batch_id,
    reconstruct_real_samples,
    sample_images,
    sample_normal_score,
    sample_pca_projection,
    sample_tweedie,
    save_image_grid,
    save_latent_batch,
    save_paired_image_grid,
    save_shared_y_batch,
)
from image_generation.updates import tangent_project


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
    if group not in ("A", "B", "C", "D", "E", "F", "pca_B", "pca_D"):
        raise FlowError(
            f"unsupported group={group!r}; "
            "supported groups are A, B, C, D, E, F, pca_B and pca_D"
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
    if group in ("D", "E", "pca_D"):
        inflation = "nid" if requested_inflation is None else requested_inflation
        if inflation != "nid":
            raise FlowError(
                f"group {group} only supports inflation='nid', got {inflation!r}"
            )
        if sig2_value is None:
            raise FlowError(
                f"group {group} requires --variance/--sig2 (positive reference "
                "variance sig2_ref)"
            )
        value = float(sig2_value)
        if not np.isfinite(value) or value < 0.0:
            raise FlowError(
                f"--variance/--sig2 must be finite and non-negative, got {sig2_value!r}"
            )
        if value == 0.0:
            raise FlowError(
                f"group {group} requires a positive variance; variance 0 "
                "corresponds to the group A baseline"
            )
        return group, "nid", float(value), requested_inflation
    inflation = "iid" if requested_inflation is None else requested_inflation
    if inflation != "iid":
        raise FlowError(
            f"group {group} only supports inflation='iid', got {inflation!r}"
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


def _group_label(group: str, alpha: float | None) -> str | None:
    if group in ("F", "E"):
        if alpha is None:
            return None
        return f"{group}_alpha_{format_float(float(alpha))}"
    return group


def _safe_array_key(label: str, used: set[str]) -> str:
    base = "".join(ch if ch.isalnum() else "_" for ch in str(label)) or "group"
    candidate = base
    index = 1
    while candidate in used:
        candidate = f"{base}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def _load_finite_images_for_pairing(
    path: Path, *, expected_shape: tuple[int, ...] | None = None
) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        array = np.load(path, allow_pickle=False)
    except Exception:  # noqa: BLE001 - ignore unreadable siblings
        return None
    if array.ndim != 4 or array.shape[0] < 1:
        return None
    if expected_shape is not None and tuple(array.shape) != tuple(expected_shape):
        return None
    if not np.all(np.isfinite(array)):
        return None
    return np.ascontiguousarray(array, dtype=np.float32)


def _load_finite_latents_for_pairing(
    path: Path, *, expected_shape: tuple[int, int]
) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        array = np.load(path, allow_pickle=False)
    except Exception:  # noqa: BLE001 - ignore unreadable siblings
        return None
    if tuple(array.shape) != tuple(expected_shape) or not np.all(np.isfinite(array)):
        return None
    return np.ascontiguousarray(array, dtype=np.float32)


def _collect_paired_groups(
    layout: Layout,
    *,
    dataset: str,
    latent_dim: int,
    seed: int,
    group: str,
    alpha: float | None,
    flow_id: str,
    base_batch_id: str,
    base_batch_sha256: str,
    current_run_dir: Path,
    current_images: np.ndarray,
    current_latents: np.ndarray | None,
    expected_sig2_ref: float | None = None,
    extra_groups: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Find aligned sibling sample runs sharing this base batch."""
    root = (
        layout.root / "samples" / dataset / f"D_{int(latent_dim)}" / f"seed_{int(seed)}"
    )
    current_shape = tuple(np.asarray(current_images).shape)
    selected: dict[str, dict[str, Any]] = {}
    if root.is_dir():
        current_resolved = str(current_run_dir.resolve())
        candidates: list[tuple[str, str, np.ndarray, np.ndarray | None]] = []
        for sibling_dir in find_run_dirs(root):
            if str(sibling_dir.resolve()) == current_resolved:
                continue
            try:
                manifest = load_manifest(sibling_dir)
            except Exception:  # noqa: BLE001, S112 - ignore incomplete siblings
                continue
            if manifest.get("stage") not in (None, "sample"):
                continue
            if manifest.get("status") not in (STATUS_OK, STATUS_NOT_EVALUABLE):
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
            if sibling_group not in (
                "A",
                "B",
                "C",
                "D",
                "E",
                "F",
                "pca_B",
                "pca_D",
            ):
                continue
            sibling_base = config.get("base_batch_id", manifest.get("base_batch_id"))
            if str(sibling_base) != str(base_batch_id):
                continue
            sibling_sha = config.get(
                "base_batch_sha256", manifest.get("base_batch_sha256")
            )
            if sibling_sha and str(sibling_sha) != str(base_batch_sha256):
                continue
            try:
                sibling_sig2 = float(
                    config.get("sig2_ref", manifest.get("sig2_ref", 0.0)) or 0.0
                )
            except (TypeError, ValueError):
                continue
            sibling_flow = str(config.get("flow_id", manifest.get("flow_id", "")))
            if sibling_group == "A":
                if sibling_sig2 != 0.0:
                    continue
            else:
                if sibling_flow != flow_id:
                    continue
                if expected_sig2_ref is not None and not np.isclose(
                    sibling_sig2, float(expected_sig2_ref), rtol=1e-9, atol=0.0
                ):
                    continue
            sibling_alpha: float | None = None
            if sibling_group in ("F", "E"):
                raw_alpha = config.get("alpha", manifest.get("alpha"))
                if raw_alpha is None:
                    continue
                try:
                    sibling_alpha = float(raw_alpha)
                except (TypeError, ValueError):
                    continue
            label = _group_label(sibling_group, sibling_alpha)
            if label is None:
                continue
            images = _load_finite_images_for_pairing(
                sibling_dir / "generated_images.npy",
                expected_shape=current_shape,
            )
            if images is None:
                continue
            raw_latents_shape = (
                (
                    len(current_latents),
                    int(np.asarray(current_latents).shape[1]),
                )
                if current_latents is not None
                else (
                    np.asarray(current_images).shape[0],
                    int(latent_dim),
                )
            )
            latents = _load_finite_latents_for_pairing(
                sibling_dir / "y_latents.npy",
                expected_shape=raw_latents_shape,
            )
            candidates.append((label, str(sibling_dir), images, latents))
        for label, _path, images, latents in sorted(
            candidates, key=lambda item: (item[0], item[1])
        ):
            if label in selected:
                continue
            selected[label] = {"images": images, "latents": latents}
    current_label = _group_label(group, alpha)
    if current_label is None:
        raise FlowError(f"invalid pairing group={group!r} alpha={alpha!r}")
    selected[current_label] = {
        "images": np.ascontiguousarray(current_images, dtype=np.float32),
        "latents": (
            None
            if current_latents is None
            else np.ascontiguousarray(current_latents, dtype=np.float32)
        ),
    }
    if extra_groups:
        for raw_label, bundle in extra_groups.items():
            label = str(raw_label)
            images = np.asarray(bundle["images"])
            if tuple(images.shape) != current_shape:
                raise FlowError(
                    f"paired extra group {label!r} image shape {tuple(images.shape)} "
                    f"does not match {current_shape}"
                )
            if not np.all(np.isfinite(images)):
                raise FlowError(f"non-finite paired extra group images for {label!r}")
            latents = bundle.get("latents")
            if latents is not None:
                latents = np.asarray(latents)
                if latents.ndim != 2 or latents.shape[0] != images.shape[0]:
                    raise FlowError(
                        f"paired extra group {label!r} latents shape "
                        f"{tuple(latents.shape)} is invalid"
                    )
                if not np.all(np.isfinite(latents)):
                    raise FlowError(
                        f"non-finite paired extra group latents for {label!r}"
                    )
            selected[label] = {
                "images": np.ascontiguousarray(images, dtype=np.float32),
                "latents": (
                    None
                    if latents is None
                    else np.ascontiguousarray(latents, dtype=np.float32)
                ),
            }
    if len(selected) < 2:
        return {}
    return {key: selected[key] for key in sorted(selected)}


def _save_paired_arrays(
    path: Path,
    bundles: dict[str, dict[str, Any]],
    *,
    sample_ids: np.ndarray,
) -> dict[str, dict[str, str | None]]:
    used: set[str] = set()
    payload: dict[str, np.ndarray] = {
        "sample_ids": np.ascontiguousarray(sample_ids, dtype=np.int64)
    }
    keys: dict[str, dict[str, str | None]] = {}
    for label in sorted(bundles):
        safe = _safe_array_key(label, used)
        images = np.asarray(bundles[label]["images"], dtype=np.float32)
        payload[f"images_{safe}"] = np.ascontiguousarray(images)
        keys[label] = {"images": f"images_{safe}", "latents": None}
        latents = bundles[label].get("latents")
        if latents is not None:
            payload[f"latents_{safe}"] = np.ascontiguousarray(
                np.asarray(latents), dtype=np.float32
            )
            keys[label]["latents"] = f"latents_{safe}"
    atomic_save_npz(path, **payload)
    return keys


def _write_paired_artifacts(
    ctx: RunContext,
    run_dir: Path,
    bundles: dict[str, dict[str, Any]],
    *,
    sample_ids: np.ndarray,
    max_images: int,
    context: str,
) -> tuple[list[str], dict[str, dict[str, str | None]]]:
    if not bundles:
        return [], {}
    paired_png_path = save_paired_image_grid(
        {label: bundle["images"] for label, bundle in bundles.items()},
        run_dir / "paired_samples.png",
        max_images=max_images,
        context=context,
    )
    ctx.record("paired_image", paired_png_path)
    arrays_path = run_dir / "paired_arrays.npz"
    keys = _save_paired_arrays(arrays_path, bundles, sample_ids=sample_ids)
    ctx.record("paired_arrays", arrays_path)
    return sorted(bundles), keys


DEFAULT_F_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)


def _resolve_alphas(args: argparse.Namespace, group: str) -> tuple[float, ...]:
    alpha_raw = getattr(args, "alpha", None)
    alphas_raw = getattr(args, "alphas", None)
    if alpha_raw is not None and alphas_raw is not None:
        raise FlowError("provide either --alpha or --alphas, not both")
    values: list[float] = []
    if alpha_raw is not None:
        try:
            values = [float(alpha_raw)]
        except (TypeError, ValueError) as exc:
            raise FlowError(f"invalid --alpha value {alpha_raw!r}") from exc
    elif alphas_raw is not None:
        items = [alphas_raw] if isinstance(alphas_raw, str) else list(alphas_raw)
        tokens: list[str] = []
        for item in items:
            tokens.extend(part.strip() for part in str(item).split(",") if part.strip())
        if not tokens:
            raise FlowError("--alphas must contain at least one alpha value")
        for token in tokens:
            try:
                values.append(float(token))
            except ValueError as exc:
                raise FlowError(f"invalid alpha value {token!r} in --alphas") from exc
    elif group in ("pca_B", "pca_D"):
        values = [1.0]
    else:
        values = list(DEFAULT_F_ALPHAS)
    for value in values:
        if not np.isfinite(value) or value < 0.0:
            raise FlowError(
                f"alpha values must be finite and non-negative, got {value!r}"
            )
    seen: set[float] = set()
    for value in values:
        if value in seen:
            raise FlowError(f"duplicate alpha value {value!r}")
        seen.add(value)
    if group in ("pca_B", "pca_D"):
        if len(values) != 1 or not np.isclose(values[0], 1.0, rtol=0.0, atol=0.0):
            raise FlowError(
                f"alpha does not apply to group {group}; group {group} records "
                "alpha=1.0"
            )
        return (1.0,)
    if not values:
        raise FlowError("at least one alpha value is required")
    return tuple(values)


def _extract_sampling_seeds(
    flow_metadata: dict[str, Any],
    codec_artifacts: Any,
    seed: int,
    sample_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    split_seed = codec_artifacts.split_seed if codec_artifacts is not None else None
    ae_seed = codec_artifacts.ae_seed if codec_artifacts is not None else None
    flow_seeds = (
        dict(flow_metadata.get("seeds", {}))
        if isinstance(flow_metadata.get("seeds"), dict)
        else {}
    )
    flow_seed = int(flow_seeds.get("flow_seed", flow_metadata.get("seed", seed)))
    val_seed_raw = flow_seeds.get(
        "val_seed",
        flow_seeds.get(
            "validation_seed",
            flow_metadata.get("seed", seed),
        ),
    )
    noise_seed_raw = flow_seeds.get("noise_seed", flow_metadata.get("noise_seed", seed))
    noise_train_seed = flow_seeds.get(
        "noise_train_seed", flow_metadata.get("noise_train_seed")
    )
    noise_val_seed = flow_seeds.get(
        "noise_val_seed", flow_metadata.get("noise_val_seed")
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
        "sample_seed": int(sample_seed),
        "eval_seed": int(seed),
    }
    return seeds, flow_seeds


def _build_geometric_targets(
    layout: Layout,
    *,
    group: str,
    alphas: tuple[float, ...],
    dataset: str,
    latent_dim: int,
    seed: int,
    sample_seed: int,
    n_samples: int,
    split: str,
    flow_id: str,
    y_batch_id: str,
) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    if group == "F":
        for alpha in alphas:
            artifact_id = make_sample_artifact_id("F", split, alpha=alpha)
            run_id = make_sample_run_id(
                "F",
                dataset,
                latent_dim,
                seed,
                sample_seed,
                n_samples,
                split,
                alpha=alpha,
            )
            targets.append(
                {
                    "group": "F",
                    "alpha": float(alpha),
                    "label": f"F_alpha_{format_float(alpha)}",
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
    else:
        artifact_id = make_sample_artifact_id("pca_B", split)
        run_id = make_sample_run_id(
            "pca_B", dataset, latent_dim, seed, sample_seed, n_samples, split
        )
        targets.append(
            {
                "group": "pca_B",
                "alpha": 1.0,
                "label": "pca_B",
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
    for target in targets:
        target.update(
            {
                "dataset": dataset,
                "latent_dim": latent_dim,
                "seed": seed,
                "sample_seed": sample_seed,
                "n_samples": n_samples,
                "split": split,
                "flow_id": flow_id,
                "y_batch_id": y_batch_id,
            }
        )
    return targets


def _record_failed_geometric_targets(
    targets: list[dict[str, Any]],
    *,
    error: Exception,
    args: argparse.Namespace,
    dataset: str,
    latent_dim: int,
    seed: int,
    group: str,
    inflation: str,
    requested_inflation: str | None,
    sig2_ref: float,
    flow_id: str,
    codec_dir: Path,
    flow_dir: Path,
    base_batch_id: str,
    y_batch_id: str,
    logs_root: Path,
) -> None:
    first_message: str | None = None
    for target in targets:
        run_dir = target["run_dir"]
        run_id = target["run_id"]
        config = {
            "stage": "sample",
            "dataset": dataset,
            "latent_dim": latent_dim,
            "seed": seed,
            "group": group,
            "inflation": inflation,
            "requested_inflation": requested_inflation,
            "sig2_ref": float(sig2_ref),
            "sig2_actual": float(sig2_ref),
            "alpha": target["alpha"],
            "flow_id": flow_id,
            "flow_dir": str(flow_dir),
            "codec_dir": str(codec_dir),
            "n_samples": int(target["n_samples"]),
            "sample_seed": int(target["sample_seed"]),
            "split": str(target["split"]),
            "base_batch_id": base_batch_id,
            "y_batch_id": y_batch_id,
            "artifact_id": target["artifact_id"],
        }
        message = (
            f"sample run {run_id} at {run_dir} failed: {type(error).__name__}: {error}"
        )
        with RunContext(
            run_dir,
            stage="sample",
            run_id=run_id,
            config=config,
            inputs={
                "flow_dir": str(flow_dir),
                "codec_dir": str(codec_dir),
                "failed_stage": "sample_geometric",
            },
            logs_root=logs_root,
            job_tag=args.job_tag,
            worker=args.worker,
            device=args.device,
            force=bool(args.force),
        ) as ctx:
            ctx.update_manifest(
                dataset=dataset,
                D=latent_dim,
                seed=seed,
                group=group,
                inflation=inflation,
                requested_inflation=requested_inflation,
                sig2_ref=float(sig2_ref),
                sig2_actual=float(sig2_ref),
                alpha=target["alpha"],
                flow_id=flow_id,
                codec_dir=str(codec_dir),
                flow_dir=str(flow_dir),
                base_batch_id=base_batch_id,
                y_batch_id=y_batch_id,
                split=str(target["split"]),
                sample_seed=int(target["sample_seed"]),
                n_samples=int(target["n_samples"]),
                artifact_id=target["artifact_id"],
            )
            ctx.set_status(STATUS_FAILED, reason=message, exit_code=1)
        if first_message is None:
            first_message = message
    raise RuntimeError(first_message or f"sample failed: {error}")


def _save_geometry_arrays(
    ctx: RunContext,
    run_dir: Path,
    geometry_result: Any,
    *,
    run_id: str,
) -> None:
    mapping = (
        ("neighborhood_means", np.asarray(geometry_result.mean, dtype=np.float32)),
        ("tangent_basis", np.asarray(geometry_result.tangent_basis, dtype=np.float32)),
        ("normal_basis", np.asarray(geometry_result.normal_basis, dtype=np.float32)),
        ("neighbor_ids", np.asarray(geometry_result.neighbor_ids, dtype=np.int64)),
        (
            "neighbor_distances",
            np.asarray(geometry_result.neighbor_distances, dtype=np.float32),
        ),
        (
            "kth_distance",
            np.asarray(geometry_result.kth_distance, dtype=np.float32),
        ),
        (
            "numerical_rank",
            np.asarray(geometry_result.numerical_rank, dtype=np.int64),
        ),
        (
            "direction_change_degrees",
            np.asarray(geometry_result.direction_change_degrees, dtype=np.float32),
        ),
        ("reliable", np.asarray(geometry_result.reliable, dtype=bool)),
    )
    for role, array in mapping:
        if array.size and not np.all(np.isfinite(array.astype(np.float64))):
            raise FlowError(f"non-finite geometry array {role} in {run_id}")
        path = atomic_save_npy(run_dir / f"{role}.npy", np.ascontiguousarray(array))
        ctx.record(role, path)


def _handle_geometric_sample(args: argparse.Namespace) -> int:
    dataset = normalize_dataset_name(args.dataset)
    latent_dim = int(args.latent_dim)
    seed = int(args.seed)
    group, inflation, sig2_ref, requested_inflation = _resolve_sampling_request(
        args.group, getattr(args, "inflation", None), getattr(args, "sig2", None)
    )
    alphas = _resolve_alphas(args, group)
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
    shared_y_dir = layout.y_batch_dir(dataset, latent_dim, seed, flow_id, y_batch_id)
    targets = _build_geometric_targets(
        layout,
        group=group,
        alphas=alphas,
        dataset=dataset,
        latent_dim=latent_dim,
        seed=seed,
        sample_seed=sample_seed,
        n_samples=n_samples,
        split=split,
        flow_id=flow_id,
        y_batch_id=y_batch_id,
    )

    active_targets: list[dict[str, Any]] = []
    for target in targets:
        run_dir = target["run_dir"]
        if args.skip_existing and not args.force and _is_completed_run(run_dir):
            report = verify_run(run_dir)
            if not report["ok"]:
                raise FlowError(
                    f"existing sample run {run_dir} has invalid artifacts: "
                    f"{_format_problems(report['problems'])}"
                )
            print(f"skipping existing completed sample run: {run_dir}")
            continue
        if not args.force and _is_completed_run(run_dir):
            raise FlowError(
                f"sample run {target['run_id']} at {run_dir} already completed "
                f"(use --force or --skip-existing)"
            )
        active_targets.append(target)
    if not active_targets:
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
    shared_raw_y: np.ndarray | None = None
    shared_meta: dict[str, Any] | None = None
    geometry_dir: Path | None = None
    reference = None
    geometry_result = None
    shared_score: np.ndarray | None = None
    preload_error: Exception | None = None
    load_shared_y_s = 0.0
    geometry_load_s = 0.0
    score_s = 0.0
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
            expected_inflation="iid",
            expected_sig2=sig2_ref,
        )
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
            context=f"sample {group} {targets[0]['run_id']}",
        )
        recorded_shared_sig2 = shared_meta.get(
            "sig2_actual", shared_meta.get("sig2_ref")
        )
        expected_shared_sig2 = (
            flow_sig2_actual if flow_sig2_actual is not None else sig2_ref
        )
        if recorded_shared_sig2 is None or not np.isclose(
            float(recorded_shared_sig2),
            float(expected_shared_sig2),
            rtol=1e-9,
            atol=0.0,
        ):
            raise FlowError(
                f"shared y training variance mismatch in {shared_y_dir}: "
                f"shared={recorded_shared_sig2!r}, flow={flow_sig2_actual!r}"
            )
        load_shared_y_s = float(time.perf_counter() - load_started)

        geometry_load_started = time.perf_counter()
        geometry_dir_arg = getattr(args, "geometry_dir", None)
        geometry_id_arg = getattr(args, "geometry_id", None)
        if geometry_dir_arg is not None:
            geometry_dir = Path(geometry_dir_arg)
            if (
                geometry_id_arg is not None
                and str(geometry_id_arg) != geometry_dir.name
            ):
                raise FlowError(
                    f"--geometry-id={geometry_id_arg!r} does not match "
                    f"--geometry-dir={geometry_dir} (checkpoint id "
                    f"{geometry_dir.name!r})"
                )
        else:
            try:
                geometry_dir = resolve_geometry_dir(
                    layout,
                    dataset,
                    latent_dim,
                    seed,
                    codec_id=codec_artifacts.codec_id,
                    normalization_id=codec_artifacts.normalization_id,
                    split_id=codec_artifacts.split_id,
                    geometry_id=(
                        None if geometry_id_arg is None else str(geometry_id_arg)
                    ),
                )
            except (FileNotFoundError, ValueError) as exc:
                raise FlowError(
                    f"failed to resolve geometry run for dataset={dataset!r}, "
                    f"D={latent_dim}, seed={seed}, geometry_id={geometry_id_arg!r}: "
                    f"{exc}"
                ) from exc
        assert geometry_dir is not None
        try:
            reference = load_geometry_reference(
                geometry_dir,
                codec_dir=codec_dir,
                dataset=dataset,
                latent_dim=latent_dim,
                expected_codec_id=codec_artifacts.codec_id,
                expected_codec_weights_hash=codec_artifacts.weights_hash,
                expected_normalization_id=codec_artifacts.normalization_id,
                expected_split_id=codec_artifacts.split_id,
            )
        except DenoiseError as exc:
            raise FlowError(
                f"failed to load geometry run {geometry_dir}: {exc}"
            ) from exc
        geometry_load_s = float(time.perf_counter() - geometry_load_started)
        try:
            geometry_result = estimate_generation_geometry(
                shared_raw_y,
                reference,
                context=f"sample {group} {targets[0]['run_id']}",
            )
        except DenoiseError as exc:
            raise FlowError(
                f"geometry estimation failed for geometry run {geometry_dir}: {exc}"
            ) from exc
        shared_score = None
        if group == "F":
            score_started = time.perf_counter()
            shared_score = flow_score(
                loaded_flow,
                shared_raw_y,
                batch_size=int(args.batch_size),
                context=f"sample F score {targets[0]['run_id']}",
            )
            shared_score = np.ascontiguousarray(shared_score, dtype=np.float32)
            if shared_score.shape != shared_raw_y.shape:
                raise FlowError(
                    f"score shape mismatch in sample F: expected "
                    f"{tuple(shared_raw_y.shape)}, got {tuple(shared_score.shape)}"
                )
            if not np.all(np.isfinite(shared_score)):
                raise FlowError(
                    f"non-finite score output in sample F {targets[0]['run_id']}"
                )
            score_s = float(time.perf_counter() - score_started)
        else:
            score_s = 0.0
    except Exception as exc:  # noqa: BLE001 - recorded as failed run below
        preload_error = exc

    if preload_error is not None:
        _record_failed_geometric_targets(
            active_targets,
            error=preload_error,
            args=args,
            dataset=dataset,
            latent_dim=latent_dim,
            seed=seed,
            group=group,
            inflation=inflation,
            requested_inflation=requested_inflation,
            sig2_ref=sig2_ref,
            flow_id=flow_id,
            codec_dir=codec_dir,
            flow_dir=flow_dir,
            base_batch_id=base_batch_id,
            y_batch_id=y_batch_id,
            logs_root=logs_root,
        )

    assert loaded_flow is not None
    assert codec_artifacts is not None
    assert resolved_device is not None
    assert shared_raw_y is not None
    assert shared_meta is not None
    assert geometry_result is not None
    assert reference is not None
    assert geometry_dir is not None

    sig2_actual = float(flow_sig2_actual if flow_sig2_actual is not None else sig2_ref)
    direction_variance = float(sig2_actual) if group == "F" else None
    seeds, _flow_seeds = _extract_sampling_seeds(
        loaded_flow.metadata, codec_artifacts, seed, sample_seed
    )
    flow_train_s = float(loaded_flow.metadata.get("train_seconds", 0.0) or 0.0)
    if not np.isfinite(flow_train_s) or flow_train_s < 0.0:
        raise FlowError(f"invalid flow training time in {flow_dir}: {flow_train_s!r}")
    neighborhood_id = geometry_result.neighborhood_id

    computed: list[tuple[dict[str, Any], Any, float]] = []
    try:
        for target in active_targets:
            target_started = time.perf_counter()
            if group == "F":
                result = sample_normal_score(
                    loaded_flow,
                    codec_artifacts.codec,
                    codec_artifacts.normalization,
                    shared_raw_y,
                    geometry_result,
                    sig2_actual,
                    alpha=float(target["alpha"]),
                    score=shared_score,
                    batch_size=int(args.batch_size),
                    context=f"sample {target['run_id']}",
                )
            else:
                result = sample_pca_projection(
                    loaded_flow,
                    codec_artifacts.codec,
                    codec_artifacts.normalization,
                    shared_raw_y,
                    geometry_result,
                    batch_size=int(args.batch_size),
                    context=f"sample {target['run_id']}",
                )
            computed.append(
                (target, result, float(time.perf_counter() - target_started))
            )
    except Exception as exc:  # noqa: BLE001 - localized failed manifests
        _record_failed_geometric_targets(
            active_targets,
            error=exc,
            args=args,
            dataset=dataset,
            latent_dim=latent_dim,
            seed=seed,
            group=group,
            inflation=inflation,
            requested_inflation=requested_inflation,
            sig2_ref=sig2_ref,
            flow_id=flow_id,
            codec_dir=codec_dir,
            flow_dir=flow_dir,
            base_batch_id=base_batch_id,
            y_batch_id=y_batch_id,
            logs_root=logs_root,
        )

    extra_groups = {
        target["label"]: {"images": result.images, "latents": result.y}
        for target, result, _ in computed
    }
    shared_precompute_s = float(time.perf_counter() - handler_started)
    for target, result, target_sample_s in computed:
        run_dir: Path = target["run_dir"]
        run_id: str = target["run_id"]
        alpha = float(target["alpha"])
        denoise_result = result.denoise
        latent_update = (
            f"normal_score: y_F = y_B + alpha({format_float(alpha)}) * "
            f"sigma_iid^2 * P_N(y_B) g_theta(y_B); "
            f"direction_variance={format_float(float(sig2_actual))}"
            if group == "F"
            else "local_pca_projection: y_pca_B = m + U U^T (y_B - m)"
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
            "direction_variance": direction_variance,
            "alpha": alpha,
            "alpha_list": [float(value) for value in alphas],
            "flow_id": flow_id,
            "flow_dir": str(flow_dir),
            "flow_model_id": loaded_flow.metadata.get("model_id"),
            "codec_dir": str(codec_dir),
            "codec_id": codec_artifacts.codec_id,
            "normalization_id": codec_artifacts.normalization_id,
            "split_id": codec_artifacts.split_id,
            "codec_weights_hash": codec_artifacts.weights_hash,
            "flow_weights_hash": loaded_flow.weights_hash,
            "n_samples": n_samples,
            "sample_seed": sample_seed,
            "split": split,
            "base_batch_id": base_batch_id,
            "base_batch_sha256": base_batch_sha256,
            "y_batch_id": y_batch_id,
            "shared_y_dir": str(shared_y_dir),
            "artifact_id": target["artifact_id"],
            "geometry_id": reference.geometry_id,
            "geometry_dir": str(geometry_dir),
            "geometry_status": geometry_result.geometry_status,
            "geometry_reason": geometry_result.geometry_reason,
            "geometry_comparison_evaluable": bool(geometry_result.evaluable),
            "geometry_not_evaluable": bool(not geometry_result.evaluable),
            "neighborhood_id": neighborhood_id,
            "batch_size": int(args.batch_size),
            "png_max_images": int(args.png_max_images),
            "device": str(args.device),
            "flow_input": "shared B raw_y (no re-inversion, no retraining)",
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
            "shared_y_batch": str(shared_y_dir / SHARED_Y_META_FILENAME),
            "shared_y_array": str(shared_y_dir / SHARED_Y_ARRAY_FILENAME),
            "geometry_dir": str(geometry_dir),
            "geometry_manifest": str(geometry_dir / "manifest.json"),
            "geometry_config": str(geometry_dir / "config.json"),
            "geometry_json": str(geometry_dir / "geometry.json"),
            "geometry_thresholds": str(geometry_dir / "thresholds.json"),
            "geometry_reliability": str(geometry_dir / "reliability.json"),
            "latent_bank": str(geometry_dir / "latent_bank.npy"),
            "latent_ids": str(geometry_dir / "latent_ids.npy"),
            "latent_index": str(geometry_dir / "latent_index.pkl"),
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
            device=resolved_device,
            force=args.force,
        ) as ctx:
            try:
                ctx.device = resolved_device
                for role, path in (
                    ("geometry_manifest", geometry_dir / "manifest.json"),
                    ("geometry_config", geometry_dir / "config.json"),
                    ("geometry_json", geometry_dir / "geometry.json"),
                    ("geometry_thresholds", geometry_dir / "thresholds.json"),
                    ("geometry_reliability", geometry_dir / "reliability.json"),
                    ("latent_bank", geometry_dir / "latent_bank.npy"),
                    ("latent_ids", geometry_dir / "latent_ids.npy"),
                    ("latent_index", geometry_dir / "latent_index.pkl"),
                ):
                    if path.is_file():
                        ctx.add_input(role, path=path)
                ctx.add_input(
                    "shared_y_batch", path=shared_y_dir / SHARED_Y_META_FILENAME
                )
                ctx.add_input(
                    "shared_y_array", path=shared_y_dir / SHARED_Y_ARRAY_FILENAME
                )

                timings: dict[str, float] = {
                    key: float(value) for key, value in dict(result.timings).items()
                }
                timings.update(
                    {
                        "sample_s": base_generation_s,
                        "base_generation_s": base_generation_s,
                        "load_shared_y_s": load_shared_y_s,
                        "geometry_load_s": geometry_load_s,
                        "geometry_s": float(
                            geometry_result.timings.get("geometry_s", 0.0)
                        ),
                        "retrieval_s": float(
                            geometry_result.timings.get("retrieval_s", 0.0)
                        ),
                        "local_pca_s": float(
                            geometry_result.timings.get("local_pca_s", 0.0)
                        ),
                        "score_s": score_s if group == "F" else 0.0,
                        "gradient_s": score_s if group == "F" else 0.0,
                        "shared_precompute_s": shared_precompute_s,
                        "sampling_pipeline_s": target_sample_s,
                        "train_s": flow_train_s,
                        "inverse_s": float(result.timings.get("inverse_s", 0.0)),
                        "update_s": float(result.timings.get("update_s", 0.0)),
                        "denormalize_s": float(
                            result.timings.get("denormalize_s", 0.0)
                        ),
                        "decode_s": float(result.timings.get("decode_s", 0.0)),
                    }
                )

                raw_y_path = save_latent_batch(
                    run_dir / "raw_y.npy",
                    result.raw_y,
                    role="raw_y",
                    context=f"save raw_y {run_id}",
                )
                ctx.record("raw_y", raw_y_path, artifact_id=y_batch_id)
                base_path = save_latent_batch(
                    run_dir / "base_epsilon.npy",
                    epsilon,
                    role="base_epsilon",
                    context=f"save base batch {run_id}",
                )
                ctx.record("base_batch", base_path, artifact_id=base_batch_id)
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
                    context=f"save restored_latents {run_id}",
                )
                ctx.record("restored_latents", restored_path)

                if group == "F":
                    if result.score is None:
                        raise FlowError(f"missing score array for group F in {run_id}")
                    if not np.all(np.isfinite(result.score)):
                        raise FlowError(
                            f"non-finite score array for group F in {run_id}"
                        )
                    score_path = save_latent_batch(
                        run_dir / "score.npy",
                        result.score,
                        role="score",
                        context=f"save score {run_id}",
                    )
                    ctx.record("score", score_path)
                    if denoise_result.projected_score is None:
                        raise FlowError(
                            f"missing normal-score projection for group F in {run_id}"
                        )
                    if not np.all(np.isfinite(denoise_result.projected_score)):
                        raise FlowError(
                            f"non-finite normal-score projection for group F in {run_id}"
                        )
                    normal_score_path = save_latent_batch(
                        run_dir / "normal_score.npy",
                        denoise_result.projected_score,
                        role="normal_score",
                        context=f"save normal score {run_id}",
                    )
                    ctx.record("normal_score", normal_score_path)

                _save_geometry_arrays(ctx, run_dir, geometry_result, run_id=run_id)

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
                timings["render_generated_s"] = float(
                    time.perf_counter() - render_started
                )

                render_paired_started = time.perf_counter()
                paired_bundles = _collect_paired_groups(
                    layout,
                    dataset=dataset,
                    latent_dim=latent_dim,
                    seed=seed,
                    group=group,
                    alpha=alpha if group == "F" else None,
                    flow_id=flow_id,
                    base_batch_id=base_batch_id,
                    base_batch_sha256=base_batch_sha256,
                    current_run_dir=run_dir,
                    current_images=result.images,
                    current_latents=result.y,
                    expected_sig2_ref=sig2_actual,
                    extra_groups=extra_groups,
                )
                paired_groups, paired_array_keys = _write_paired_artifacts(
                    ctx,
                    run_dir,
                    paired_bundles,
                    sample_ids=generated_ids,
                    max_images=int(args.png_max_images),
                    context=f"paired samples {run_id}",
                )
                timings["render_paired_s"] = float(
                    time.perf_counter() - render_paired_started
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
                    recon_ids_path,
                    np.ascontiguousarray(recon_ids, dtype=np.int64),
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
                    if not np.isfinite(seconds) or seconds < 0.0:
                        raise FlowError(
                            f"invalid timing {name}={seconds!r} in {run_id}"
                        )
                for name, seconds in timings.items():
                    ctx.add_timing(name, seconds)

                denoise_summary = denoise_result.summary()
                geometry_summary = geometry_result.summary()
                fallback_block = {
                    "count": int(denoise_summary["unreliable_count"]),
                    "fraction": float(denoise_summary["unreliable_fraction"]),
                    "counts": {
                        key: int(value)
                        for key, value in denoise_summary["counts"].items()
                    },
                    "fractions": {
                        key: float(value)
                        for key, value in denoise_summary["fractions"].items()
                    },
                    "reliable_count": int(denoise_summary["reliable_count"]),
                    "reliable_fraction": float(denoise_summary["reliable_fraction"]),
                    "total": int(denoise_summary["total"]),
                }
                not_evaluable = bool(not geometry_result.evaluable)
                denoise_doc: dict[str, Any] = {
                    "stage": "sample",
                    "dataset": dataset,
                    "D": latent_dim,
                    "seed": seed,
                    "group": group,
                    "alpha": alpha,
                    "sigma2_ref": float(sig2_ref),
                    "sigma2_actual": float(sig2_actual),
                    "direction_variance": direction_variance,
                    "sigma2_dir": direction_variance,
                    "neighborhood_id": neighborhood_id,
                    "geometry_id": reference.geometry_id,
                    "geometry_dir": str(geometry_dir),
                    "geometry_status": geometry_result.geometry_status,
                    "geometry_reason": geometry_result.geometry_reason,
                    "geometry_comparison_evaluable": bool(geometry_result.evaluable),
                    "not_evaluable": not_evaluable,
                    "method": denoise_result.method,
                    "formula": denoise_result.formula,
                    "gradient_includes_logdet": bool(group == "F"),
                    "score_finite": True if group == "F" else None,
                    "fallback_kept": bool(denoise_result.fallback_kept),
                    "total": int(denoise_summary["total"]),
                    "counts": {
                        key: int(value)
                        for key, value in denoise_summary["counts"].items()
                    },
                    "fractions": {
                        key: float(value)
                        for key, value in denoise_summary["fractions"].items()
                    },
                    "reliable_count": int(denoise_summary["reliable_count"]),
                    "reliable_fraction": float(denoise_summary["reliable_fraction"]),
                    "unreliable_count": int(denoise_summary["unreliable_count"]),
                    "unreliable_fraction": float(
                        denoise_summary["unreliable_fraction"]
                    ),
                    "fallback_count": int(denoise_summary["unreliable_count"]),
                    "fallback_fraction": float(denoise_summary["unreliable_fraction"]),
                    "fallback_counts": {
                        key: int(value)
                        for key, value in denoise_summary["counts"].items()
                    },
                    "fallback_fractions": {
                        key: float(value)
                        for key, value in denoise_summary["fractions"].items()
                    },
                    "fallback": fallback_block,
                    "update_mean_norm": float(denoise_summary["update_mean_norm"]),
                    "update_max_abs": float(denoise_summary["update_max_abs"]),
                    "reasons": list(denoise_summary["reasons"]),
                    "geometry": geometry_summary,
                    "timings": timings,
                    "finite": True,
                    "config_hash": ctx.config_hash,
                }
                ctx.write_json_artifact(
                    "denoise_metrics", "denoise_metrics.json", denoise_doc
                )

                metrics_doc = {
                    "dataset": dataset,
                    "D": latent_dim,
                    "seed": seed,
                    "group": group,
                    "inflation": inflation,
                    "sig2_ref": float(sig2_ref),
                    "sig2_actual": float(sig2_actual),
                    "direction_variance": direction_variance,
                    "sigma2_dir": direction_variance,
                    "alpha": alpha,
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
                    "shared_y_dir": str(shared_y_dir),
                    "shared_y_sha256": shared_meta.get("raw_y_sha256"),
                    "artifact_id": target["artifact_id"],
                    "geometry_id": reference.geometry_id,
                    "geometry_dir": str(geometry_dir),
                    "geometry_status": geometry_result.geometry_status,
                    "geometry_reason": geometry_result.geometry_reason,
                    "geometry_comparison_evaluable": bool(geometry_result.evaluable),
                    "geometry_not_evaluable": not_evaluable,
                    "not_evaluable": not_evaluable,
                    "neighborhood_id": neighborhood_id,
                    "sample_ids": generated_ids.tolist(),
                    "reconstruction_sample_ids": recon_ids.tolist(),
                    "generated": generated_stats,
                    "reconstruction": recon_stats,
                    "latent_update": latent_update,
                    "paired_groups": paired_groups,
                    "paired_array_keys": paired_array_keys,
                    "score_finite": True if group == "F" else None,
                    "tweedie": None,
                    "fallback": fallback_block,
                    "fallback_count": int(denoise_summary["unreliable_count"]),
                    "fallback_fraction": float(denoise_summary["unreliable_fraction"]),
                    "fallback_counts": {
                        key: int(value)
                        for key, value in denoise_summary["counts"].items()
                    },
                    "fallback_fractions": {
                        key: float(value)
                        for key, value in denoise_summary["fractions"].items()
                    },
                    "reliable_count": int(denoise_summary["reliable_count"]),
                    "reliable_fraction": float(denoise_summary["reliable_fraction"]),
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
                    direction_variance=direction_variance,
                    sigma2_dir=direction_variance,
                    alpha=alpha,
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
                    geometry_id=reference.geometry_id,
                    geometry_dir=str(geometry_dir),
                    geometry_status=geometry_result.geometry_status,
                    geometry_reason=geometry_result.geometry_reason,
                    geometry_comparison_evaluable=bool(geometry_result.evaluable),
                    geometry_not_evaluable=not_evaluable,
                    not_evaluable=not_evaluable,
                    neighborhood_id=neighborhood_id,
                    shared_y_dir=str(shared_y_dir),
                    shared_y_sha256=shared_meta.get("raw_y_sha256"),
                    artifact_id=target["artifact_id"],
                    seeds=seeds,
                    latent_update=latent_update,
                    paired_groups=paired_groups,
                    paired_array_keys=paired_array_keys,
                    fallback=fallback_block,
                    fallback_count=int(denoise_summary["unreliable_count"]),
                    fallback_fraction=float(denoise_summary["unreliable_fraction"]),
                    fallback_counts={
                        key: int(value)
                        for key, value in denoise_summary["counts"].items()
                    },
                    fallback_fractions={
                        key: float(value)
                        for key, value in denoise_summary["fractions"].items()
                    },
                    reliable_count=int(denoise_summary["reliable_count"]),
                    reliable_fraction=float(denoise_summary["reliable_fraction"]),
                    e2e_s=e2e_seconds,
                    timings=manifest_timings,
                )
                if not_evaluable:
                    ctx.set_status(
                        STATUS_NOT_EVALUABLE,
                        reason=(
                            f"geometry not evaluable: {geometry_result.geometry_reason}"
                        ),
                        exit_code=0,
                    )
                    status_label = STATUS_NOT_EVALUABLE
                else:
                    ctx.set_status(STATUS_OK, exit_code=0)
                    status_label = STATUS_OK
            except Exception as exc:
                raise RuntimeError(
                    f"sample run {run_id} at {run_dir} failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        print(f"sample {run_id} status={status_label} run_dir={run_dir}")
    return 0


def _read_flow_metadata_dict(flow_dir: Path) -> dict[str, Any]:
    metadata_path = flow_dir / "flow_metadata.json"
    if metadata_path.is_file():
        try:
            loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - fall back to config below
            loaded = None
        if isinstance(loaded, dict):
            return loaded
    config_path = flow_dir / "config.json"
    if config_path.is_file():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - fall back to empty metadata
            loaded = None
        if isinstance(loaded, dict) and isinstance(loaded.get("config"), dict):
            return dict(loaded["config"])
    return {}


def _find_nid_flow_candidates(
    layout: Layout,
    *,
    dataset: str,
    latent_dim: int,
    seed: int,
    sig2_ref: float | None,
    match_mode: str | None,
) -> list[dict[str, Any]]:
    root = (
        layout.root / "flows" / dataset / f"D_{int(latent_dim)}" / f"seed_{int(seed)}"
    )
    if not root.is_dir():
        return []
    matches: list[dict[str, Any]] = []
    for candidate in sorted(path for path in root.iterdir() if path.is_dir()):
        manifest_path = candidate / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001, S112 - skip corrupt sibling manifests
            continue
        if not isinstance(manifest, dict) or manifest.get("status") != STATUS_OK:
            continue
        metadata = _read_flow_metadata_dict(candidate)
        inflation = str(metadata.get("inflation", manifest.get("inflation", "")) or "")
        group = str(metadata.get("group", manifest.get("group", "")) or "")
        if inflation != "nid" or group not in ("D", ""):
            continue
        if not (candidate / "checkpoint_best.pt").is_file():
            continue
        recorded_ref = metadata.get(
            "sig2_ref", manifest.get("sig2_ref", manifest.get("requested_sig2"))
        )
        if sig2_ref is not None and recorded_ref is not None:
            try:
                if not np.isclose(
                    float(recorded_ref), float(sig2_ref), rtol=1e-9, atol=0.0
                ):
                    continue
            except (TypeError, ValueError):
                continue
        recorded_mode = metadata.get("match_mode", manifest.get("match_mode"))
        if (
            match_mode is not None
            and recorded_mode is not None
            and str(recorded_mode) != str(match_mode)
        ):
            continue
        recorded_actual = metadata.get(
            "sig2_actual",
            manifest.get("sig2_actual", manifest.get("requested_sig2")),
        )
        flow_id = str(
            metadata.get("flow_id", manifest.get("flow_id", candidate.name))
            or candidate.name
        )
        matches.append(
            {
                "flow_id": flow_id,
                "flow_dir": candidate,
                "match_mode": (
                    str(recorded_mode) if recorded_mode is not None else None
                ),
                "sig2_ref": (None if recorded_ref is None else float(recorded_ref)),
                "sig2_actual": (
                    None if recorded_actual is None else float(recorded_actual)
                ),
            }
        )
    return matches


def resolve_nid_flow_binding(
    layout: Layout,
    *,
    dataset: str,
    latent_dim: int,
    seed: int,
    sig2_ref: float | None,
    match_mode: str | None = None,
    flow_id: str | None = None,
    flow_dir: Path | None = None,
    geometry_dir: Path | None = None,
    geometry_id: str | None = None,
    codec_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve the NID flow directory/id and optional geometry reference.

    Explicit ``flow_dir``/``flow_id`` are honored directly.  Otherwise the
    geometry run (if evaluable) determines the actual directional variance and
    hence the canonical ``flow_D_*_nid_sig2_*`` id; if that directory does not
    exist, or geometry is unavailable/not evaluable, existing completed NID
    flows matching ``sig2_ref`` and (when explicitly requested) ``match_mode``
    are discovered under the layout.
    """
    requested_mode = None if match_mode is None else normalize_match_mode(match_mode)
    explicit_flow_dir = Path(flow_dir) if flow_dir is not None else None
    explicit_flow_id = _validate_flow_id(flow_id) if flow_id is not None else None
    if explicit_flow_dir is not None and explicit_flow_id is None:
        metadata = _read_flow_metadata_dict(explicit_flow_dir)
        recorded = metadata.get("flow_id")
        if recorded is not None:
            explicit_flow_id = _validate_flow_id(str(recorded))
    if explicit_flow_id is not None:
        return {
            "flow_id": explicit_flow_id,
            "flow_dir": (
                explicit_flow_dir
                if explicit_flow_dir is not None
                else layout.flow_dir(dataset, latent_dim, seed, explicit_flow_id)
            ),
            "match_mode": requested_mode,
            "geometry_dir": geometry_dir,
            "reference": None,
            "geometry_info": None,
            "geometry_error": None,
            "sig2_actual": None,
            "sig2_ref": sig2_ref,
        }

    effective_codec_dir = (
        Path(codec_dir)
        if codec_dir is not None
        else layout.codec_dir(dataset, latent_dim, seed)
    )
    resolved_geometry_dir: Path | None = geometry_dir
    reference = None
    geometry_error: Exception | None = None
    try:
        codec_artifacts = load_codec_artifacts(
            effective_codec_dir,
            device="cpu",
            expected_dim=latent_dim,
            expected_dataset=dataset,
        )
        if resolved_geometry_dir is not None:
            if (
                geometry_id is not None
                and str(geometry_id) != resolved_geometry_dir.name
            ):
                raise FlowError(
                    f"--geometry-id={geometry_id!r} does not match "
                    f"--geometry-dir={resolved_geometry_dir} (checkpoint id "
                    f"{resolved_geometry_dir.name!r})"
                )
        else:
            resolved_geometry_dir = resolve_geometry_dir(
                layout,
                dataset,
                latent_dim,
                seed,
                codec_id=codec_artifacts.codec_id,
                normalization_id=codec_artifacts.normalization_id,
                split_id=codec_artifacts.split_id,
                geometry_id=None if geometry_id is None else str(geometry_id),
            )
        reference = load_geometry_reference(
            resolved_geometry_dir,
            codec_dir=effective_codec_dir,
            dataset=dataset,
            latent_dim=latent_dim,
            expected_codec_id=codec_artifacts.codec_id,
            expected_codec_weights_hash=codec_artifacts.weights_hash,
            expected_normalization_id=codec_artifacts.normalization_id,
            expected_split_id=codec_artifacts.split_id,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced later if needed
        geometry_error = exc
        if resolved_geometry_dir is None:
            resolved_geometry_dir = geometry_dir

    geometry_info: dict[str, Any] | None = None
    candidate_id: str | None = None
    candidate_actual: float | None = None
    candidate_mode = requested_mode or "matched_energy"

    def _bundle(token: str, directory: Path, actual: float | None) -> dict[str, Any]:
        return {
            "flow_id": token,
            "flow_dir": directory,
            "match_mode": candidate_mode,
            "geometry_dir": resolved_geometry_dir,
            "reference": reference,
            "geometry_info": geometry_info,
            "geometry_error": geometry_error,
            "sig2_actual": actual,
            "sig2_ref": sig2_ref,
        }

    if reference is not None:
        geometry_info = describe_nid_geometry(reference)
        if geometry_info["geometry_comparison_evaluable"]:
            if sig2_ref is None:
                raise FlowError(
                    "resolving a NID flow requires --variance/--sig2 when "
                    "geometry is evaluable"
                )
            actual = resolve_nid_variance(
                float(sig2_ref), latent_dim, geometry_info["d_used"], candidate_mode
            )
            candidate_id = default_flow_id(
                dataset, latent_dim, seed, inflation="nid", sig2=actual
            )
            candidate_actual = float(actual)
            candidate_dir = layout.flow_dir(dataset, latent_dim, seed, candidate_id)
            if explicit_flow_dir is not None or candidate_dir.is_dir():
                return _bundle(
                    candidate_id,
                    explicit_flow_dir
                    if explicit_flow_dir is not None
                    else candidate_dir,
                    candidate_actual,
                )
        elif requested_mode == "matched_variance" and sig2_ref is not None:
            candidate_actual = float(sig2_ref)
            candidate_id = default_flow_id(
                dataset, latent_dim, seed, inflation="nid", sig2=candidate_actual
            )
            candidate_mode = "matched_variance"
            candidate_dir = layout.flow_dir(dataset, latent_dim, seed, candidate_id)
            if explicit_flow_dir is not None or candidate_dir.is_dir():
                return _bundle(
                    candidate_id,
                    explicit_flow_dir
                    if explicit_flow_dir is not None
                    else candidate_dir,
                    candidate_actual,
                )

    matches = _find_nid_flow_candidates(
        layout,
        dataset=dataset,
        latent_dim=latent_dim,
        seed=seed,
        sig2_ref=sig2_ref,
        match_mode=requested_mode,
    )
    if len(matches) == 1:
        match = matches[0]
        candidate_mode = match["match_mode"] or requested_mode or "matched_energy"
        return _bundle(
            match["flow_id"],
            explicit_flow_dir if explicit_flow_dir is not None else match["flow_dir"],
            match["sig2_actual"],
        )
    if len(matches) > 1:
        names = ", ".join(sorted(match["flow_id"] for match in matches))
        raise FlowError(
            f"multiple NID flows match sig2_ref={sig2_ref!r}, "
            f"match_mode={requested_mode!r}: {names}; pass --flow-id or --flow-dir"
        )
    if explicit_flow_dir is not None:
        # Missing/empty flow directory: keep the caller-provided location and
        # derive a deterministic id so the failed run is still localized.
        if candidate_id is not None:
            return _bundle(candidate_id, explicit_flow_dir, candidate_actual)
        return _bundle(explicit_flow_dir.name, explicit_flow_dir, None)
    if candidate_id is not None:
        return _bundle(
            candidate_id,
            layout.flow_dir(dataset, latent_dim, seed, candidate_id),
            candidate_actual,
        )
    if geometry_error is not None:
        raise FlowError(
            f"failed to resolve NID flow or geometry for dataset={dataset!r}, "
            f"D={latent_dim}, seed={seed}: {type(geometry_error).__name__}: "
            f"{geometry_error}"
        )
    if requested_mode in (None, "matched_variance") and sig2_ref is not None:
        candidate_actual = float(sig2_ref)
        candidate_mode = requested_mode or "matched_energy"
        candidate_id = default_flow_id(
            dataset,
            latent_dim,
            seed,
            inflation="nid",
            sig2=candidate_actual,
        )
        return _bundle(
            candidate_id,
            layout.flow_dir(dataset, latent_dim, seed, candidate_id),
            candidate_actual,
        )
    raise FlowError(
        f"no NID flow found matching dataset={dataset!r}, D={latent_dim}, "
        f"seed={seed}, sig2_ref={sig2_ref!r}, match_mode={requested_mode!r}; "
        "pass --flow-id or --flow-dir"
    )


def _validate_nid_flow_metadata(
    loaded_flow: Any,
    *,
    flow_dir: Path,
    latent_dim: int,
    sig2_ref_cli: float | None,
    match_mode_requested: str | None,
    geometry_info: dict[str, Any] | None,
) -> dict[str, Any]:
    metadata = loaded_flow.metadata
    if str(metadata.get("inflation")) != "nid":
        raise FlowError(
            f"flow checkpoint at {flow_dir} is not an nid-inflated flow "
            f"(inflation={metadata.get('inflation')!r})"
        )
    group = metadata.get("group")
    if group is not None and str(group) != "D":
        raise FlowError(
            f"flow checkpoint at {flow_dir} has group={group!r}, expected 'D'"
        )
    sig2_actual_raw = metadata.get("sig2_actual", metadata.get("sig2_ref"))
    if sig2_actual_raw is None:
        raise FlowError(
            f"flow checkpoint at {flow_dir} is missing sig2_actual metadata"
        )
    try:
        sig2_actual = float(sig2_actual_raw)
    except (TypeError, ValueError) as exc:
        raise FlowError(
            f"invalid sig2_actual={sig2_actual_raw!r} in {flow_dir}"
        ) from exc
    if not np.isfinite(sig2_actual) or sig2_actual <= 0.0:
        raise FlowError(f"invalid sig2_actual={sig2_actual_raw!r} in {flow_dir}")
    recorded_ref = metadata.get("sig2_ref")
    recorded_ref_value = None
    if recorded_ref is not None:
        try:
            recorded_ref_value = float(recorded_ref)
        except (TypeError, ValueError) as exc:
            raise FlowError(f"invalid sig2_ref={recorded_ref!r} in {flow_dir}") from exc
        if not np.isfinite(recorded_ref_value) or recorded_ref_value <= 0.0:
            raise FlowError(f"invalid sig2_ref={recorded_ref!r} in {flow_dir}")
    if (
        sig2_ref_cli is not None
        and recorded_ref_value is not None
        and not np.isclose(recorded_ref_value, float(sig2_ref_cli), rtol=1e-9, atol=0.0)
    ):
        raise FlowError(
            f"flow reference variance mismatch in {flow_dir}: requested "
            f"sig2_ref={sig2_ref_cli}, checkpoint records "
            f"sig2_ref={recorded_ref_value}"
        )
    flow_mode_recorded = metadata.get("match_mode")
    if match_mode_requested is not None:
        requested = normalize_match_mode(match_mode_requested)
        if flow_mode_recorded is not None and str(flow_mode_recorded) != requested:
            raise FlowError(
                f"flow match_mode mismatch in {flow_dir}: requested "
                f"{requested!r}, checkpoint records {flow_mode_recorded!r}"
            )
        flow_mode = requested
    elif flow_mode_recorded is not None:
        flow_mode = normalize_match_mode(str(flow_mode_recorded))
    else:
        flow_mode = "matched_energy"
    if geometry_info is not None and geometry_info["geometry_comparison_evaluable"]:
        compare_ref = sig2_ref_cli if sig2_ref_cli is not None else recorded_ref_value
        d_used = int(geometry_info["d_used"])
        if compare_ref is None:
            raise FlowError(
                f"cannot verify flow variance against geometry in {flow_dir}: "
                "missing sig2_ref"
            )
        expected_actual = resolve_nid_variance(
            float(compare_ref), latent_dim, d_used, flow_mode
        )
        if not np.isclose(float(expected_actual), sig2_actual, rtol=1e-9, atol=0.0):
            raise FlowError(
                f"flow directional variance mismatch in {flow_dir}: geometry "
                f"d_used={d_used}, sig2_ref={compare_ref}, match_mode={flow_mode} "
                f"implies sig2_actual={expected_actual}, checkpoint records "
                f"{sig2_actual}"
            )
    return {
        "match_mode": flow_mode,
        "sig2_ref": float(
            recorded_ref_value
            if recorded_ref_value is not None
            else (sig2_ref_cli if sig2_ref_cli is not None else 0.0)
        ),
        "sig2_actual": float(sig2_actual),
        "metadata": metadata,
    }


def _flow_ids(loaded_flow: Any) -> str | None:
    model_id = loaded_flow.metadata.get("model_id")
    return None if model_id is None else str(model_id)


def _record_failed_nid_targets(
    targets: list[dict[str, Any]],
    *,
    error: Exception,
    args: argparse.Namespace,
    dataset: str,
    latent_dim: int,
    seed: int,
    group: str,
    match_mode: str | None,
    sig2_ref: float,
    flow_id: str,
    flow_dir: Path,
    codec_dir: Path,
    base_batch_id: str,
    y_batch_id: str,
    shared_y_dir: Path,
    geometry_dir: Path | None,
    geometry_info: dict[str, Any] | None,
    logs_root: Path,
    sig2_actual: float | None = None,
) -> None:
    first_message: str | None = None
    for target in targets:
        run_dir = target["run_dir"]
        run_id = target["run_id"]
        config: dict[str, Any] = {
            "stage": "sample",
            "dataset": dataset,
            "latent_dim": latent_dim,
            "seed": seed,
            "group": group,
            "inflation": "nid",
            "match_mode": match_mode,
            "sig2_ref": float(sig2_ref),
            "sig2_actual": sig2_actual,
            "alpha": target["alpha"],
            "flow_id": flow_id,
            "flow_dir": str(flow_dir),
            "codec_dir": str(codec_dir),
            "n_samples": int(target["n_samples"]),
            "sample_seed": int(target["sample_seed"]),
            "split": str(target["split"]),
            "base_batch_id": base_batch_id,
            "y_batch_id": y_batch_id,
            "shared_y_dir": str(shared_y_dir),
            "geometry_dir": None if geometry_dir is None else str(geometry_dir),
            "artifact_id": target["artifact_id"],
        }
        if geometry_info is not None:
            config.update(geometry_info)
        message = (
            f"sample run {run_id} at {run_dir} failed: {type(error).__name__}: {error}"
        )
        with RunContext(
            run_dir,
            stage="sample",
            run_id=run_id,
            config=config,
            inputs={
                "flow_dir": str(flow_dir),
                "codec_dir": str(codec_dir),
                "shared_y_dir": str(shared_y_dir),
                "geometry_dir": "" if geometry_dir is None else str(geometry_dir),
                "failed_stage": "sample_nid",
            },
            logs_root=logs_root,
            job_tag=args.job_tag,
            worker=args.worker,
            device=args.device,
            force=bool(args.force),
        ) as ctx:
            manifest_fields: dict[str, Any] = {
                "dataset": dataset,
                "D": latent_dim,
                "seed": seed,
                "group": group,
                "inflation": "nid",
                "match_mode": match_mode,
                "sig2_ref": float(sig2_ref),
                "sig2_actual": sig2_actual,
                "alpha": target["alpha"],
                "flow_id": flow_id,
                "flow_dir": str(flow_dir),
                "codec_dir": str(codec_dir),
                "base_batch_id": base_batch_id,
                "y_batch_id": y_batch_id,
                "shared_y_dir": str(shared_y_dir),
                "geometry_dir": "" if geometry_dir is None else str(geometry_dir),
                "split": str(target["split"]),
                "sample_seed": int(target["sample_seed"]),
                "n_samples": int(target["n_samples"]),
                "artifact_id": target["artifact_id"],
            }
            if geometry_info is not None:
                manifest_fields.update(geometry_info)
            ctx.update_manifest(**manifest_fields)
            ctx.set_status(STATUS_FAILED, reason=message, exit_code=1)
        if first_message is None:
            first_message = message
    raise RuntimeError(first_message or f"sample failed: {error}")


def _handle_nid_sample(args: argparse.Namespace) -> int:
    dataset = normalize_dataset_name(args.dataset)
    latent_dim = int(args.latent_dim)
    seed = int(args.seed)
    group, _inflation, sig2_ref, requested_inflation = _resolve_sampling_request(
        args.group, getattr(args, "inflation", None), getattr(args, "sig2", None)
    )
    match_mode_arg = getattr(args, "match_mode", None)
    if match_mode_arg is not None:
        normalize_match_mode(match_mode_arg)
    if group == "D":
        if (
            getattr(args, "alpha", None) is not None
            or getattr(args, "alphas", None) is not None
        ):
            raise FlowError("alpha does not apply to group D")
        alphas: tuple[float | None, ...] = (None,)
    else:
        alphas = _resolve_alphas(args, group)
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
    codec_dir = (
        Path(args.codec_dir)
        if args.codec_dir is not None
        else layout.codec_dir(dataset, latent_dim, seed)
    )
    flow_dir_arg = Path(args.flow_dir) if args.flow_dir is not None else None
    geometry_dir_arg = (
        Path(args.geometry_dir) if args.geometry_dir is not None else None
    )
    geometry_id_arg = getattr(args, "geometry_id", None)
    binding = resolve_nid_flow_binding(
        layout,
        dataset=dataset,
        latent_dim=latent_dim,
        seed=seed,
        sig2_ref=sig2_ref,
        match_mode=match_mode_arg,
        flow_id=args.flow_id,
        flow_dir=flow_dir_arg,
        geometry_dir=geometry_dir_arg,
        geometry_id=geometry_id_arg,
        codec_dir=codec_dir,
    )
    flow_id = _validate_flow_id(str(binding["flow_id"]))
    flow_dir = Path(binding["flow_dir"])
    base_batch_id = make_base_batch_id(latent_dim, n_samples, sample_seed)
    y_batch_id = make_y_batch_id(flow_id, base_batch_id)
    shared_y_dir = layout.y_batch_dir(dataset, latent_dim, seed, flow_id, y_batch_id)

    targets: list[dict[str, Any]] = []
    if group == "D":
        artifact_id = make_sample_artifact_id("D", split)
        run_id = make_sample_run_id(
            "D", dataset, latent_dim, seed, sample_seed, n_samples, split
        )
        targets.append(
            {
                "group": "D",
                "alpha": None,
                "label": "D",
                "artifact_id": artifact_id,
                "run_id": run_id,
                "run_dir": layout.sample_dir(
                    dataset, latent_dim, seed, flow_id, y_batch_id, artifact_id
                ),
            }
        )
    elif group == "E":
        for alpha in alphas:
            assert alpha is not None
            artifact_id = make_sample_artifact_id("E", split, alpha=alpha)
            run_id = make_sample_run_id(
                "E",
                dataset,
                latent_dim,
                seed,
                sample_seed,
                n_samples,
                split,
                alpha=alpha,
            )
            targets.append(
                {
                    "group": "E",
                    "alpha": float(alpha),
                    "label": f"E_alpha_{format_float(alpha)}",
                    "artifact_id": artifact_id,
                    "run_id": run_id,
                    "run_dir": layout.sample_dir(
                        dataset, latent_dim, seed, flow_id, y_batch_id, artifact_id
                    ),
                }
            )
    else:
        artifact_id = make_sample_artifact_id("pca_D", split)
        run_id = make_sample_run_id(
            "pca_D", dataset, latent_dim, seed, sample_seed, n_samples, split
        )
        targets.append(
            {
                "group": "pca_D",
                "alpha": 1.0,
                "label": "pca_D",
                "artifact_id": artifact_id,
                "run_id": run_id,
                "run_dir": layout.sample_dir(
                    dataset, latent_dim, seed, flow_id, y_batch_id, artifact_id
                ),
            }
        )
    for target in targets:
        target.update(
            {
                "dataset": dataset,
                "latent_dim": latent_dim,
                "seed": seed,
                "sample_seed": sample_seed,
                "n_samples": n_samples,
                "split": split,
                "flow_id": flow_id,
                "y_batch_id": y_batch_id,
            }
        )

    active_targets: list[dict[str, Any]] = []
    for target in targets:
        run_dir = target["run_dir"]
        if args.skip_existing and not args.force and _is_completed_run(run_dir):
            report = verify_run(run_dir)
            if not report["ok"]:
                raise FlowError(
                    f"existing sample run {run_dir} has invalid artifacts: "
                    f"{_format_problems(report['problems'])}"
                )
            print(f"skipping existing completed sample run: {run_dir}")
            continue
        if not args.force and _is_completed_run(run_dir):
            raise FlowError(
                f"sample run {target['run_id']} at {run_dir} already completed "
                "(use --force or --skip-existing)"
            )
        active_targets.append(target)
    if not active_targets:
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
    reference = binding.get("reference")
    geometry_info: dict[str, Any] | None = binding.get("geometry_info")
    geometry_dir: Path | None = None
    if binding.get("geometry_dir") is not None:
        geometry_dir = Path(binding["geometry_dir"])
    elif geometry_dir_arg is not None:
        geometry_dir = geometry_dir_arg
    preload_error: Exception | None = None
    shared_raw_y: np.ndarray | None = None
    shared_meta: dict[str, Any] | None = None
    geometry_result = None
    shared_score: np.ndarray | None = None
    flow_info: dict[str, Any] | None = None
    geometry_load_s = 0.0
    load_shared_y_s = 0.0
    score_s = 0.0
    geometry_estimate_s = 0.0
    geometry_required = group in ("E", "pca_D")
    geometry_explicit = geometry_dir_arg is not None or geometry_id_arg is not None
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
        if reference is None:
            geometry_load_started = time.perf_counter()
            try:
                if geometry_dir is None:
                    geometry_dir = resolve_geometry_dir(
                        layout,
                        dataset,
                        latent_dim,
                        seed,
                        codec_id=codec_artifacts.codec_id,
                        normalization_id=codec_artifacts.normalization_id,
                        split_id=codec_artifacts.split_id,
                        geometry_id=(
                            None if geometry_id_arg is None else str(geometry_id_arg)
                        ),
                    )
                try:
                    reference = load_geometry_reference(
                        geometry_dir,
                        codec_dir=codec_dir,
                        dataset=dataset,
                        latent_dim=latent_dim,
                        expected_codec_id=codec_artifacts.codec_id,
                        expected_codec_weights_hash=codec_artifacts.weights_hash,
                        expected_normalization_id=codec_artifacts.normalization_id,
                        expected_split_id=codec_artifacts.split_id,
                    )
                except DenoiseError as exc:
                    raise FlowError(
                        f"failed to load geometry run {geometry_dir}: {exc}"
                    ) from exc
                geometry_load_s = float(time.perf_counter() - geometry_load_started)
            except Exception:
                if geometry_required or geometry_explicit:
                    raise
                reference = None
                geometry_load_s = 0.0
        if reference is not None:
            geometry_info = describe_nid_geometry(reference)
        flow_info = _validate_nid_flow_metadata(
            loaded_flow,
            flow_dir=flow_dir,
            latent_dim=latent_dim,
            sig2_ref_cli=float(sig2_ref),
            match_mode_requested=match_mode_arg,
            geometry_info=geometry_info,
        )
        sig2_actual = float(flow_info["sig2_actual"])
        if group in ("E", "pca_D"):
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
                context=f"sample {group} {targets[0]['run_id']}",
            )
            recorded_shared_sig2 = shared_meta.get(
                "sig2_actual", shared_meta.get("sig2_ref")
            )
            if recorded_shared_sig2 is None or not np.isclose(
                float(recorded_shared_sig2), sig2_actual, rtol=1e-9, atol=0.0
            ):
                raise FlowError(
                    f"shared y directional variance mismatch in {shared_y_dir}: "
                    f"shared={recorded_shared_sig2!r}, flow={sig2_actual!r}"
                )
            load_shared_y_s = float(time.perf_counter() - load_started)
            if reference is None:  # pragma: no cover - guarded by geometry_required
                raise FlowError(f"geometry run is required for group {group}")
            geometry_started = time.perf_counter()
            try:
                geometry_result = estimate_generation_geometry(
                    shared_raw_y,
                    reference,
                    context=f"sample {group} {targets[0]['run_id']}",
                )
            except DenoiseError as exc:
                raise FlowError(
                    f"geometry estimation failed for geometry run {geometry_dir}: {exc}"
                ) from exc
            geometry_estimate_s = float(time.perf_counter() - geometry_started)
            if group == "E":
                score_started = time.perf_counter()
                shared_score = flow_score(
                    loaded_flow,
                    shared_raw_y,
                    batch_size=int(args.batch_size),
                    context=f"sample E score {targets[0]['run_id']}",
                )
                shared_score = np.ascontiguousarray(shared_score, dtype=np.float32)
                if shared_score.shape != shared_raw_y.shape:
                    raise FlowError(
                        f"score shape mismatch in sample E: expected "
                        f"{tuple(shared_raw_y.shape)}, got {tuple(shared_score.shape)}"
                    )
                if not np.all(np.isfinite(shared_score)):
                    raise FlowError(
                        f"non-finite score output in sample E {targets[0]['run_id']}"
                    )
                score_s = float(time.perf_counter() - score_started)
    except Exception as exc:  # noqa: BLE001 - recorded as failed run below
        preload_error = exc

    if preload_error is not None:
        _record_failed_nid_targets(
            active_targets,
            error=preload_error,
            args=args,
            dataset=dataset,
            latent_dim=latent_dim,
            seed=seed,
            group=group,
            match_mode=(None if flow_info is None else str(flow_info["match_mode"]))
            or (
                normalize_match_mode(match_mode_arg)
                if match_mode_arg is not None
                else None
            ),
            sig2_ref=float(sig2_ref),
            flow_id=flow_id,
            flow_dir=flow_dir,
            codec_dir=codec_dir,
            base_batch_id=base_batch_id,
            y_batch_id=y_batch_id,
            shared_y_dir=shared_y_dir,
            geometry_dir=geometry_dir,
            geometry_info=geometry_info,
            logs_root=logs_root,
            sig2_actual=(
                None if flow_info is None else float(flow_info["sig2_actual"])
            ),
        )

    assert loaded_flow is not None
    assert codec_artifacts is not None
    assert resolved_device is not None
    assert flow_info is not None
    sig2_actual = float(flow_info["sig2_actual"])
    sig2_ref_flow = float(flow_info["sig2_ref"])
    match_mode = str(flow_info["match_mode"])
    flow_metadata = loaded_flow.metadata
    seeds, _flow_seeds = _extract_sampling_seeds(
        flow_metadata, codec_artifacts, seed, sample_seed
    )
    flow_train_s = float(flow_metadata.get("train_seconds", 0.0) or 0.0)
    if not np.isfinite(flow_train_s) or flow_train_s < 0.0:
        raise FlowError(f"invalid flow training time in {flow_dir}: {flow_train_s!r}")
    direction_variance = float(sig2_actual) if group == "E" else None
    if geometry_result is not None:
        neighborhood_id = geometry_result.neighborhood_id
        geometry_status_value = geometry_result.geometry_status
        geometry_reason_value = geometry_result.geometry_reason
        geometry_comparison_evaluable = bool(geometry_result.evaluable)
        geometry_not_evaluable_value = bool(not geometry_result.evaluable)
        geometry_id_value = (
            reference.geometry_id
            if reference is not None
            else geometry_info["geometry_id"]
        )
        geometry_dir_value = str(geometry_dir) if geometry_dir is not None else None
        d_est_value = (
            geometry_info["d_est"]
            if geometry_info is not None
            else geometry_result.tangent_dim
        )
        d_used_value = (
            geometry_info["d_used"]
            if geometry_info is not None
            else geometry_result.tangent_dim
        )
        relative_codim_value = (
            geometry_info["relative_codim"] if geometry_info is not None else 0.0
        )
        tangent_dim_value = geometry_result.tangent_dim
        normal_dim_value = geometry_result.normal_dim
        rounding_rule_value = (
            geometry_info["rounding_rule"] if geometry_info is not None else None
        )
        reference_k_value = (
            geometry_info["reference_k"]
            if geometry_info is not None
            else geometry_result.reference_k
        )
        k_values_value = (
            geometry_info["k_values"]
            if geometry_info is not None
            else list(geometry_result.k_values)
        )
    else:
        neighborhood_id = None
        geometry_status_value = (
            geometry_info.get("geometry_status")
            if geometry_info is not None
            else flow_metadata.get("geometry_status")
        )
        geometry_reason_value = (
            geometry_info.get("geometry_reason")
            if geometry_info is not None
            else flow_metadata.get("geometry_reason")
        )
        if geometry_info is not None:
            geometry_comparison_evaluable = bool(
                geometry_info["geometry_comparison_evaluable"]
            )
            geometry_not_evaluable_value = bool(geometry_info["geometry_not_evaluable"])
            geometry_id_value = geometry_info["geometry_id"]
            geometry_dir_value = str(geometry_dir) if geometry_dir is not None else None
            d_est_value = geometry_info["d_est"]
            d_used_value = geometry_info["d_used"]
            relative_codim_value = geometry_info["relative_codim"]
            tangent_dim_value = geometry_info["tangent_dim"]
            normal_dim_value = geometry_info["normal_dim"]
            rounding_rule_value = geometry_info["rounding_rule"]
            reference_k_value = geometry_info["reference_k"]
            k_values_value = geometry_info["k_values"]
        else:
            geometry_comparison_evaluable = flow_metadata.get(
                "geometry_comparison_evaluable"
            )
            geometry_not_evaluable_value = flow_metadata.get("geometry_not_evaluable")
            geometry_id_value = flow_metadata.get("geometry_id")
            geometry_dir_value = (
                str(geometry_dir)
                if geometry_dir is not None
                else flow_metadata.get("geometry_dir")
            )
            d_est_value = flow_metadata.get("d_est")
            d_used_value = flow_metadata.get("d_used")
            relative_codim_value = flow_metadata.get("relative_codim")
            tangent_dim_value = flow_metadata.get("tangent_dim")
            normal_dim_value = flow_metadata.get("normal_dim")
            rounding_rule_value = flow_metadata.get("rounding_rule")
            reference_k_value = flow_metadata.get("reference_k")
            k_values_value = flow_metadata.get("k_values")
    geometry_metadata_fields: dict[str, Any] = {
        "geometry_id": geometry_id_value,
        "geometry_dir": geometry_dir_value,
        "geometry_status": geometry_status_value,
        "geometry_reason": geometry_reason_value,
        "geometry_comparison_evaluable": geometry_comparison_evaluable,
        "geometry_not_evaluable": geometry_not_evaluable_value,
        "neighborhood_id": neighborhood_id,
        "d_est": d_est_value,
        "d_used": d_used_value,
        "relative_codim": relative_codim_value,
        "relative_codimension": relative_codim_value,
        "tangent_dim": tangent_dim_value,
        "normal_dim": normal_dim_value,
        "rounding_rule": rounding_rule_value,
        "reference_k": reference_k_value,
        "k_values": k_values_value,
    }
    noise_fields = {
        key: flow_metadata.get(key)
        for key in (
            "match_mode",
            "sig2_ref",
            "sig2_actual",
            "actual_directional_variance",
            "noise_seed",
            "noise_train_seed",
            "noise_val_seed",
            "empirical_mean_squared_perturbation",
            "expected_mean_squared_perturbation",
            "val_empirical_mean_squared_perturbation",
            "val_expected_mean_squared_perturbation",
            "empirical_variance_per_dim",
            "empirical_directional_variance",
            "tangent_component_max_abs",
            "tangent_mean_squared_perturbation",
            "val_tangent_component_max_abs",
            "target_distribution",
            "training_config_hash",
            "model_id",
        )
    }
    noise_fields["sig2_ref"] = sig2_ref_flow
    noise_fields["sig2_actual"] = sig2_actual
    noise_fields["match_mode"] = match_mode

    computed: list[tuple[dict[str, Any], Any, float]] = []
    try:
        for target in active_targets:
            target_started = time.perf_counter()
            if group == "D":
                result = sample_images(
                    loaded_flow,
                    codec_artifacts.codec,
                    codec_artifacts.normalization,
                    epsilon,
                    batch_size=int(args.batch_size),
                    context=f"sample {target['run_id']}",
                )
            elif group == "E":
                assert geometry_result is not None
                result = sample_normal_score(
                    loaded_flow,
                    codec_artifacts.codec,
                    codec_artifacts.normalization,
                    shared_raw_y,
                    geometry_result,
                    sig2_actual,
                    alpha=float(target["alpha"]),
                    score=shared_score,
                    batch_size=int(args.batch_size),
                    context=f"sample {target['run_id']}",
                )
            else:
                assert geometry_result is not None
                result = sample_pca_projection(
                    loaded_flow,
                    codec_artifacts.codec,
                    codec_artifacts.normalization,
                    shared_raw_y,
                    geometry_result,
                    batch_size=int(args.batch_size),
                    context=f"sample {target['run_id']}",
                )
            computed.append(
                (target, result, float(time.perf_counter() - target_started))
            )
    except Exception as exc:  # noqa: BLE001 - localized failed manifests
        _record_failed_nid_targets(
            active_targets,
            error=exc,
            args=args,
            dataset=dataset,
            latent_dim=latent_dim,
            seed=seed,
            group=group,
            match_mode=match_mode,
            sig2_ref=sig2_ref_flow,
            flow_id=flow_id,
            flow_dir=flow_dir,
            codec_dir=codec_dir,
            base_batch_id=base_batch_id,
            y_batch_id=y_batch_id,
            shared_y_dir=shared_y_dir,
            geometry_dir=geometry_dir,
            geometry_info=geometry_info,
            logs_root=logs_root,
            sig2_actual=sig2_actual,
        )

    extra_groups = {
        target["label"]: {"images": result.images, "latents": result.y}
        for target, result, _ in computed
    }
    shared_precompute_s = float(time.perf_counter() - handler_started)
    for target, result, target_sample_s in computed:
        run_dir: Path = target["run_dir"]
        run_id: str = target["run_id"]
        alpha = target["alpha"]
        denoise_result = result.denoise
        latent_update = (
            "identity (group D normal-inflation flow)"
            if group == "D"
            else (
                f"normal_score: y_E = y_D + alpha({format_float(float(alpha))}) * "
                f"sigma2_nid({format_float(sig2_actual)}) * P_N(y_D) g_theta(y_D)"
                if group == "E"
                else "local_pca_projection: y_pca_D = m + U U^T (y_D - m)"
            )
        )
        config: dict[str, Any] = {
            "stage": "sample",
            "dataset": dataset,
            "D": latent_dim,
            "latent_dim": latent_dim,
            "seed": seed,
            **seeds,
            "seeds": seeds,
            "group": group,
            "inflation": "nid",
            "requested_inflation": requested_inflation,
            "match_mode": match_mode,
            "sig2_ref": sig2_ref_flow,
            "sig2_actual": sig2_actual,
            "variance": sig2_ref_flow,
            "direction_variance": direction_variance,
            "sigma2_dir": direction_variance,
            "alpha": alpha,
            "alpha_list": (
                [None] if group == "D" else [float(value) for value in alphas]
            ),
            "flow_id": flow_id,
            "flow_dir": str(flow_dir),
            "flow_model_id": flow_metadata.get("model_id"),
            "codec_dir": str(codec_dir),
            "codec_id": codec_artifacts.codec_id,
            "normalization_id": codec_artifacts.normalization_id,
            "split_id": codec_artifacts.split_id,
            "codec_weights_hash": codec_artifacts.weights_hash,
            "flow_weights_hash": loaded_flow.weights_hash,
            "n_samples": n_samples,
            "sample_seed": sample_seed,
            "split": split,
            "base_batch_id": base_batch_id,
            "base_batch_sha256": base_batch_sha256,
            "y_batch_id": y_batch_id,
            "shared_y_dir": str(shared_y_dir),
            "artifact_id": target["artifact_id"],
            **geometry_metadata_fields,
            **noise_fields,
            "batch_size": int(args.batch_size),
            "png_max_images": int(args.png_max_images),
            "device": str(args.device),
            "flow_input": (
                "standard_gaussian base epsilon (group D inverse)"
                if group == "D"
                else "shared D raw_y (no re-inversion, no retraining)"
            ),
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
            "shared_y_batch": str(shared_y_dir / SHARED_Y_META_FILENAME),
            "shared_y_array": str(shared_y_dir / SHARED_Y_ARRAY_FILENAME),
        }
        if geometry_dir is not None:
            inputs.update(
                {
                    "geometry_dir": str(geometry_dir),
                    "geometry_manifest": str(geometry_dir / "manifest.json"),
                    "geometry_config": str(geometry_dir / "config.json"),
                    "geometry_json": str(geometry_dir / "geometry.json"),
                    "geometry_thresholds": str(geometry_dir / "thresholds.json"),
                    "latent_bank": str(geometry_dir / "latent_bank.npy"),
                    "latent_ids": str(geometry_dir / "latent_ids.npy"),
                    "latent_index": str(geometry_dir / "latent_index.pkl"),
                }
            )
        with RunContext(
            run_dir,
            stage="sample",
            run_id=run_id,
            config=config,
            inputs=inputs,
            logs_root=logs_root,
            job_tag=args.job_tag,
            worker=args.worker,
            device=resolved_device,
            force=args.force,
        ) as ctx:
            try:
                ctx.device = resolved_device
                if geometry_dir is not None:
                    for role, path in (
                        ("geometry_manifest", geometry_dir / "manifest.json"),
                        ("geometry_config", geometry_dir / "config.json"),
                        ("geometry_json", geometry_dir / "geometry.json"),
                        ("geometry_thresholds", geometry_dir / "thresholds.json"),
                        ("geometry_reliability", geometry_dir / "reliability.json"),
                        ("latent_bank", geometry_dir / "latent_bank.npy"),
                        ("latent_ids", geometry_dir / "latent_ids.npy"),
                        ("latent_index", geometry_dir / "latent_index.pkl"),
                    ):
                        if path.is_file():
                            ctx.add_input(role, path=path)
                if group in ("E", "pca_D"):
                    for role, path in (
                        (
                            "shared_y_batch",
                            shared_y_dir / SHARED_Y_META_FILENAME,
                        ),
                        (
                            "shared_y_array",
                            shared_y_dir / SHARED_Y_ARRAY_FILENAME,
                        ),
                    ):
                        if path.is_file():
                            ctx.add_input(role, path=path)
                timings: dict[str, float] = {
                    key: float(value) for key, value in dict(result.timings).items()
                }
                timings.update(
                    {
                        "sample_s": base_generation_s,
                        "base_generation_s": base_generation_s,
                        "load_shared_y_s": load_shared_y_s,
                        "geometry_load_s": geometry_load_s,
                        "geometry_s": (
                            0.0
                            if geometry_result is None
                            else float(geometry_result.timings.get("geometry_s", 0.0))
                        ),
                        "geometry_estimate_s": geometry_estimate_s,
                        "retrieval_s": (
                            0.0
                            if geometry_result is None
                            else float(geometry_result.timings.get("retrieval_s", 0.0))
                        ),
                        "local_pca_s": (
                            0.0
                            if geometry_result is None
                            else float(geometry_result.timings.get("local_pca_s", 0.0))
                        ),
                        "score_s": score_s if group == "E" else 0.0,
                        "gradient_s": score_s if group == "E" else 0.0,
                        "shared_precompute_s": shared_precompute_s,
                        "sampling_pipeline_s": target_sample_s,
                        "train_s": flow_train_s,
                        "inverse_s": float(result.timings.get("inverse_s", 0.0)),
                        "update_s": float(result.timings.get("update_s", 0.0)),
                        "denormalize_s": float(
                            result.timings.get("denormalize_s", 0.0)
                        ),
                        "decode_s": float(result.timings.get("decode_s", 0.0)),
                    }
                )
                raw_y_path = save_latent_batch(
                    run_dir / "raw_y.npy",
                    result.raw_y,
                    role="raw_y",
                    context=f"save raw_y {run_id}",
                )
                ctx.record("raw_y", raw_y_path, artifact_id=y_batch_id)
                base_path = save_latent_batch(
                    run_dir / "base_epsilon.npy",
                    epsilon,
                    role="base_epsilon",
                    context=f"save base batch {run_id}",
                )
                ctx.record("base_batch", base_path, artifact_id=base_batch_id)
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
                    context=f"save restored_latents {run_id}",
                )
                ctx.record("restored_latents", restored_path)

                if group == "E":
                    if result.score is None:
                        raise FlowError(f"missing score array for group E in {run_id}")
                    if not np.all(np.isfinite(result.score)):
                        raise FlowError(
                            f"non-finite score array for group E in {run_id}"
                        )
                    score_path = save_latent_batch(
                        run_dir / "score.npy",
                        result.score,
                        role="score",
                        context=f"save score {run_id}",
                    )
                    ctx.record("score", score_path)
                    if denoise_result.projected_score is None:
                        raise FlowError(
                            f"missing normal-score projection for group E in {run_id}"
                        )
                    if not np.all(np.isfinite(denoise_result.projected_score)):
                        raise FlowError(
                            f"non-finite normal-score projection for group E in {run_id}"
                        )
                    normal_score_path = save_latent_batch(
                        run_dir / "normal_score.npy",
                        denoise_result.projected_score,
                        role="normal_score",
                        context=f"save normal score {run_id}",
                    )
                    ctx.record("normal_score", normal_score_path)
                if geometry_result is not None:
                    _save_geometry_arrays(ctx, run_dir, geometry_result, run_id=run_id)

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
                timings["render_generated_s"] = float(
                    time.perf_counter() - render_started
                )
                if group == "D":
                    save_shared_started = time.perf_counter()
                    shared_payload = {
                        "flow_id": flow_id,
                        "y_batch_id": y_batch_id,
                        "base_batch_id": base_batch_id,
                        "base_batch_sha256": base_batch_sha256,
                        "flow_weights_hash": loaded_flow.weights_hash,
                        "model_id": flow_metadata.get("model_id"),
                        "sample_seed": sample_seed,
                        "dim": latent_dim,
                        "flow_group": "D",
                        "inflation": "nid",
                        "match_mode": match_mode,
                        "sig2_ref": sig2_ref_flow,
                        "sig2_actual": sig2_actual,
                        "directional_variance": sig2_actual,
                        "d_est": d_est_value,
                        "d_used": d_used_value,
                        "geometry_id": geometry_id_value,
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
                        "shared_y_batch",
                        path=shared_y_dir / SHARED_Y_META_FILENAME,
                    )
                    ctx.add_input(
                        "shared_y_array",
                        path=shared_y_dir / SHARED_Y_ARRAY_FILENAME,
                    )
                render_paired_started = time.perf_counter()
                paired_bundles = _collect_paired_groups(
                    layout,
                    dataset=dataset,
                    latent_dim=latent_dim,
                    seed=seed,
                    group=group,
                    alpha=(float(alpha) if group == "E" else None),
                    flow_id=flow_id,
                    base_batch_id=base_batch_id,
                    base_batch_sha256=base_batch_sha256,
                    current_run_dir=run_dir,
                    current_images=result.images,
                    current_latents=result.y,
                    expected_sig2_ref=sig2_ref_flow,
                    extra_groups=extra_groups,
                )
                paired_groups, paired_array_keys = _write_paired_artifacts(
                    ctx,
                    run_dir,
                    paired_bundles,
                    sample_ids=generated_ids,
                    max_images=int(args.png_max_images),
                    context=f"paired samples {run_id}",
                )
                timings["render_paired_s"] = float(
                    time.perf_counter() - render_paired_started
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
                    if not np.isfinite(seconds) or seconds < 0.0:
                        raise FlowError(
                            f"invalid timing {name}={seconds!r} in {run_id}"
                        )
                for name, seconds in timings.items():
                    ctx.add_timing(name, seconds)

                denoise_summary: dict[str, Any] | None = None
                denoise_doc: dict[str, Any] | None = None
                fallback_block: dict[str, Any] | None = None
                if group in ("E", "pca_D"):
                    assert denoise_result is not None
                    denoise_summary = denoise_result.summary()
                    geometry_summary = geometry_result.summary()
                    fallback_block = {
                        "count": int(denoise_summary["unreliable_count"]),
                        "fraction": float(denoise_summary["unreliable_fraction"]),
                        "counts": {
                            key: int(value)
                            for key, value in denoise_summary["counts"].items()
                        },
                        "fractions": {
                            key: float(value)
                            for key, value in denoise_summary["fractions"].items()
                        },
                        "reliable_count": int(denoise_summary["reliable_count"]),
                        "reliable_fraction": float(
                            denoise_summary["reliable_fraction"]
                        ),
                        "total": int(denoise_summary["total"]),
                    }
                    not_evaluable = bool(not geometry_result.evaluable)
                    denoise_doc = {
                        "stage": "sample",
                        "dataset": dataset,
                        "D": latent_dim,
                        "seed": seed,
                        "group": group,
                        "inflation": "nid",
                        "match_mode": match_mode,
                        "alpha": alpha,
                        "sigma2_ref": sig2_ref_flow,
                        "sigma2_actual": sig2_actual,
                        "direction_variance": direction_variance,
                        "sigma2_dir": direction_variance,
                        "neighborhood_id": neighborhood_id,
                        "geometry_id": reference.geometry_id,
                        "geometry_dir": str(geometry_dir),
                        "geometry_status": geometry_result.geometry_status,
                        "geometry_reason": geometry_result.geometry_reason,
                        "geometry_comparison_evaluable": bool(
                            geometry_result.evaluable
                        ),
                        "not_evaluable": not_evaluable,
                        "method": denoise_result.method,
                        "formula": denoise_result.formula,
                        "gradient_includes_logdet": bool(group == "E"),
                        "score_finite": True if group == "E" else None,
                        "fallback_kept": bool(denoise_result.fallback_kept),
                        "total": int(denoise_summary["total"]),
                        "counts": {
                            key: int(value)
                            for key, value in denoise_summary["counts"].items()
                        },
                        "fractions": {
                            key: float(value)
                            for key, value in denoise_summary["fractions"].items()
                        },
                        "reliable_count": int(denoise_summary["reliable_count"]),
                        "reliable_fraction": float(
                            denoise_summary["reliable_fraction"]
                        ),
                        "unreliable_count": int(denoise_summary["unreliable_count"]),
                        "unreliable_fraction": float(
                            denoise_summary["unreliable_fraction"]
                        ),
                        "fallback_count": int(denoise_summary["unreliable_count"]),
                        "fallback_fraction": float(
                            denoise_summary["unreliable_fraction"]
                        ),
                        "fallback_counts": {
                            key: int(value)
                            for key, value in denoise_summary["counts"].items()
                        },
                        "fallback_fractions": {
                            key: float(value)
                            for key, value in denoise_summary["fractions"].items()
                        },
                        "fallback": fallback_block,
                        "update_mean_norm": float(denoise_summary["update_mean_norm"]),
                        "update_max_abs": float(denoise_summary["update_max_abs"]),
                        "reasons": list(denoise_summary["reasons"]),
                        "geometry": geometry_summary,
                        "timings": timings,
                        "finite": True,
                        "config_hash": ctx.config_hash,
                    }
                    ctx.write_json_artifact(
                        "denoise_metrics", "denoise_metrics.json", denoise_doc
                    )
                update_delta = result.y.astype(np.float64) - result.raw_y.astype(
                    np.float64
                )
                update_energy = float(np.mean(np.sum(update_delta**2, axis=1)))
                update_tangent_max = None
                if group == "E":
                    assert denoise_result is not None
                    reliable_mask = np.asarray(geometry_result.reliable, dtype=bool)
                    if np.any(reliable_mask):
                        tangent_component = np.asarray(
                            tangent_project(
                                update_delta[reliable_mask],
                                np.asarray(geometry_result.tangent_basis)[
                                    reliable_mask
                                ],
                            ),
                            dtype=np.float64,
                        )
                        update_tangent_max = float(np.max(np.abs(tangent_component)))
                perturbation_doc: dict[str, Any] = {
                    "stage": "sample",
                    "dataset": dataset,
                    "D": latent_dim,
                    "seed": seed,
                    "group": group,
                    "inflation": "nid",
                    "match_mode": match_mode,
                    "sig2_ref": sig2_ref_flow,
                    "sig2_actual": sig2_actual,
                    "direction_variance": direction_variance,
                    "alpha": alpha,
                    "flow_id": flow_id,
                    "y_batch_id": y_batch_id,
                    "base_batch_id": base_batch_id,
                    "codec_id": codec_artifacts.codec_id,
                    **geometry_metadata_fields,
                    "training_noise": {
                        "noise_mode": "nid",
                        "match_mode": match_mode,
                        "sig2_ref": sig2_ref_flow,
                        "sig2_actual": sig2_actual,
                        "directional_variance": float(
                            flow_metadata.get(
                                "actual_directional_variance", sig2_actual
                            )
                        ),
                        "noise_seed": flow_metadata.get("noise_seed"),
                        "noise_train_seed": flow_metadata.get("noise_train_seed"),
                        "noise_val_seed": flow_metadata.get("noise_val_seed"),
                        "empirical_mean_squared_perturbation": flow_metadata.get(
                            "empirical_mean_squared_perturbation"
                        ),
                        "expected_mean_squared_perturbation": flow_metadata.get(
                            "expected_mean_squared_perturbation"
                        ),
                        "val_empirical_mean_squared_perturbation": (
                            flow_metadata.get("val_empirical_mean_squared_perturbation")
                        ),
                        "val_expected_mean_squared_perturbation": flow_metadata.get(
                            "val_expected_mean_squared_perturbation"
                        ),
                        "empirical_variance_per_dim": flow_metadata.get(
                            "empirical_variance_per_dim"
                        ),
                        "empirical_directional_variance": flow_metadata.get(
                            "empirical_directional_variance"
                        ),
                        "tangent_component_max_abs": flow_metadata.get(
                            "tangent_component_max_abs"
                        ),
                        "tangent_mean_squared_perturbation": flow_metadata.get(
                            "tangent_mean_squared_perturbation"
                        ),
                        "target_distribution": flow_metadata.get("target_distribution"),
                    },
                    "sample_update": (
                        None
                        if group == "D"
                        else {
                            "method": denoise_result.method,
                            "formula": denoise_result.formula,
                            "alpha": alpha,
                            "sigma2_dir": (sig2_actual if group == "E" else None),
                            "update_mean_squared_perturbation": update_energy,
                            "update_mean_squared_norm": update_energy,
                            "update_mean_norm": (
                                None
                                if denoise_summary is None
                                else float(denoise_summary["update_mean_norm"])
                            ),
                            "update_max_abs": (
                                None
                                if denoise_summary is None
                                else float(denoise_summary["update_max_abs"])
                            ),
                            "tangent_component_max_abs": update_tangent_max,
                            "fallback_kept": bool(denoise_result.fallback_kept),
                        }
                    ),
                    "fallback": fallback_block,
                    "timings": {
                        "train_s": flow_train_s,
                        "retrieval_s": timings["retrieval_s"],
                        "score_s": timings["score_s"],
                        "update_s": timings["update_s"],
                        "e2e_s": timings["e2e_s"],
                    },
                    "finite": True,
                    "config_hash": ctx.config_hash,
                }
                ctx.write_json_artifact(
                    "perturbation_stats",
                    "perturbation_stats.json",
                    perturbation_doc,
                )

                metrics_doc = {
                    "dataset": dataset,
                    "D": latent_dim,
                    "seed": seed,
                    "group": group,
                    "inflation": "nid",
                    "match_mode": match_mode,
                    "sig2_ref": sig2_ref_flow,
                    "sig2_actual": sig2_actual,
                    "direction_variance": direction_variance,
                    "sigma2_dir": direction_variance,
                    "alpha": alpha,
                    "split": split,
                    "sample_seed": sample_seed,
                    "seeds": seeds,
                    "n_samples": n_samples,
                    "n_reconstruction_samples": len(recon_ids),
                    "codec_id": codec_artifacts.codec_id,
                    "normalization_id": codec_artifacts.normalization_id,
                    "split_id": codec_artifacts.split_id,
                    "flow_id": flow_id,
                    "flow_model_id": flow_metadata.get("model_id"),
                    "model_id": flow_metadata.get("model_id"),
                    "flow_weights_hash": loaded_flow.weights_hash,
                    "codec_weights_hash": codec_artifacts.weights_hash,
                    "base_batch_id": base_batch_id,
                    "base_batch_sha256": base_batch_sha256,
                    "y_batch_id": y_batch_id,
                    "shared_y_dir": str(shared_y_dir),
                    "shared_y_sha256": (
                        None if shared_meta is None else shared_meta.get("raw_y_sha256")
                    ),
                    "artifact_id": target["artifact_id"],
                    **geometry_metadata_fields,
                    **noise_fields,
                    "sample_ids": generated_ids.tolist(),
                    "reconstruction_sample_ids": recon_ids.tolist(),
                    "generated": generated_stats,
                    "reconstruction": recon_stats,
                    "latent_update": latent_update,
                    "paired_groups": paired_groups,
                    "paired_array_keys": paired_array_keys,
                    "score_finite": True if group == "E" else None,
                    "tweedie": None,
                    "fallback": fallback_block,
                    "fallback_count": (
                        None if fallback_block is None else int(fallback_block["count"])
                    ),
                    "fallback_fraction": (
                        None
                        if fallback_block is None
                        else float(fallback_block["fraction"])
                    ),
                    "fallback_counts": (
                        None if fallback_block is None else fallback_block["counts"]
                    ),
                    "fallback_fractions": (
                        None if fallback_block is None else fallback_block["fractions"]
                    ),
                    "reliable_count": (
                        None
                        if fallback_block is None
                        else int(fallback_block["reliable_count"])
                    ),
                    "reliable_fraction": (
                        None
                        if fallback_block is None
                        else float(fallback_block["reliable_fraction"])
                    ),
                    "total": (
                        None if fallback_block is None else int(fallback_block["total"])
                    ),
                    "finite": True,
                    "timings": timings,
                    "config_hash": ctx.config_hash,
                }
                ctx.write_json_artifact(
                    "sample_metrics", "sample_metrics.json", metrics_doc
                )
                manifest_fields = {
                    "dataset": dataset,
                    "D": latent_dim,
                    "seed": seed,
                    "group": group,
                    "inflation": "nid",
                    "requested_inflation": requested_inflation,
                    "match_mode": match_mode,
                    "sig2_ref": sig2_ref_flow,
                    "sig2_actual": sig2_actual,
                    "direction_variance": direction_variance,
                    "sigma2_dir": direction_variance,
                    "alpha": alpha,
                    "flow_id": flow_id,
                    "flow_model_id": flow_metadata.get("model_id"),
                    "model_id": flow_metadata.get("model_id"),
                    "codec_id": codec_artifacts.codec_id,
                    "normalization_id": codec_artifacts.normalization_id,
                    "split_id": codec_artifacts.split_id,
                    "base_batch_id": base_batch_id,
                    "base_batch_sha256": base_batch_sha256,
                    "y_batch_id": y_batch_id,
                    "split": split,
                    "sample_seed": sample_seed,
                    "n_samples": n_samples,
                    "n_reconstruction_samples": len(recon_ids),
                    "sample_ids": generated_ids.tolist(),
                    "reconstruction_sample_ids": recon_ids.tolist(),
                    "codec_weights_hash": codec_artifacts.weights_hash,
                    "flow_weights_hash": loaded_flow.weights_hash,
                    "flow_train_s": flow_train_s,
                    "codec_dir": str(codec_dir),
                    "flow_dir": str(flow_dir),
                    "shared_y_dir": str(shared_y_dir),
                    "shared_y_sha256": (
                        None if shared_meta is None else shared_meta.get("raw_y_sha256")
                    ),
                    "artifact_id": target["artifact_id"],
                    "seeds": seeds,
                    "latent_update": latent_update,
                    "paired_groups": paired_groups,
                    "paired_array_keys": paired_array_keys,
                    "fallback": fallback_block,
                    "fallback_count": (
                        None if fallback_block is None else int(fallback_block["count"])
                    ),
                    "fallback_fraction": (
                        None
                        if fallback_block is None
                        else float(fallback_block["fraction"])
                    ),
                    "fallback_counts": (
                        None if fallback_block is None else fallback_block["counts"]
                    ),
                    "fallback_fractions": (
                        None if fallback_block is None else fallback_block["fractions"]
                    ),
                    "reliable_count": (
                        None
                        if fallback_block is None
                        else int(fallback_block["reliable_count"])
                    ),
                    "reliable_fraction": (
                        None
                        if fallback_block is None
                        else float(fallback_block["reliable_fraction"])
                    ),
                    "total": (
                        None if fallback_block is None else int(fallback_block["total"])
                    ),
                    "e2e_s": e2e_seconds,
                    "timings": timings,
                    **geometry_metadata_fields,
                    **noise_fields,
                }
                ctx.update_manifest(**manifest_fields)
                not_evaluable = bool(
                    group in ("E", "pca_D")
                    and geometry_result is not None
                    and not geometry_result.evaluable
                )
                if not_evaluable:
                    ctx.set_status(
                        STATUS_NOT_EVALUABLE,
                        reason=(
                            f"geometry not evaluable: {geometry_result.geometry_reason}"
                        ),
                        exit_code=0,
                    )
                    status_label = STATUS_NOT_EVALUABLE
                else:
                    ctx.set_status(STATUS_OK, exit_code=0)
                    status_label = STATUS_OK
            except Exception as exc:
                raise RuntimeError(
                    f"sample run {run_id} at {run_dir} failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        print(f"sample {run_id} status={status_label} run_dir={run_dir}")
    return 0


def _handle_sample(args: argparse.Namespace) -> int:
    if str(args.group) in ("F", "pca_B"):
        return _handle_geometric_sample(args)
    if str(args.group) in ("D", "E", "pca_D"):
        return _handle_nid_sample(args)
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
            paired_bundles = _collect_paired_groups(
                layout,
                dataset=dataset,
                latent_dim=latent_dim,
                seed=seed,
                group=group,
                alpha=None,
                flow_id=flow_id,
                base_batch_id=base_batch_id,
                base_batch_sha256=base_batch_sha256,
                current_run_dir=run_dir,
                current_images=result.images,
                current_latents=result.y,
                expected_sig2_ref=(float(sig2_actual) if inflation == "iid" else None),
            )
            paired_groups, paired_array_keys = _write_paired_artifacts(
                ctx,
                run_dir,
                paired_bundles,
                sample_ids=generated_ids,
                max_images=int(args.png_max_images),
                context=f"paired samples {run_id}",
            )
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
                "paired_array_keys": paired_array_keys,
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
        help=(
            "training variance sigma^2 for IID groups B/C/F or reference "
            "isotropic sigma2_ref for NID groups D/E/pca_D"
        ),
    )
    parser.add_argument(
        "--match-mode",
        default=None,
        help=(
            "NID variance matching mode (matched_energy or matched_variance); "
            "default matched_energy"
        ),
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
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Denoising strength for groups E/F (single value)",
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        default=None,
        help="Batch of denoising strengths for groups E/F (comma or space separated)",
    )
    parser.add_argument(
        "--geometry-dir",
        default=None,
        help="Frozen geometry run directory (default: auto resolve_geometry_dir)",
    )
    parser.add_argument(
        "--geometry-id",
        default=None,
        help="Geometry run id under Layout geometry root",
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--logs-root", default=str(DEFAULT_LOGS_ROOT))
    parser.add_argument("--job-tag", default=None)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--device", default="auto")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--force", action="store_true")
    existing.add_argument("--skip-existing", action="store_true")
    parser.set_defaults(handler=_handle_sample)
