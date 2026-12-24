"""Synthetic geometry fixtures for ticket #17 denoising tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from image_generation.artifacts import Layout, RunContext
from image_generation.flows import load_codec_artifacts
from image_generation.latent_geometry import LatentBank, make_geometry_id


def codec_binding(
    codec_dir: Path, *, dataset: str = "mnist", dim: int = 4
) -> dict[str, Any]:
    """Return the validated frozen-codec binding fields for fixture geometry."""
    artifacts = load_codec_artifacts(
        codec_dir, device="cpu", expected_dim=dim, expected_dataset=dataset
    )
    return {
        "codec_dir": str(codec_dir),
        "codec_id": artifacts.codec_id,
        "codec_weights_hash": artifacts.weights_hash,
        "dataset": dataset,
        "latent_dim": int(dim),
        "normalization_id": artifacts.normalization_id,
        "normalization_scale": float(artifacts.normalization.scale),
        "normalization_s2": float(artifacts.normalization.s2),
        "split_id": artifacts.split_id,
        "split_seed": artifacts.split_seed,
        "train_ids": artifacts.ids["train"].copy(),
        "train_latents": artifacts.normalized_latents["train"].copy(),
    }


def planar_latents(
    count: int, dim: int, *, seed: int = 0, scale: float = 0.5
) -> np.ndarray:
    """Points spanning only the first two ambient dimensions."""
    rng = np.random.default_rng(seed)
    latents = np.zeros((count, dim), dtype=np.float32)
    latents[:, : min(2, dim)] = scale * rng.normal(size=(count, min(2, dim)))
    return latents


def write_geometry_run(
    output_root: Path,
    codec_dir: Path,
    *,
    dataset: str = "mnist",
    dim: int = 4,
    seed: int = 0,
    tangent_dim: int = 2,
    k_values: tuple[int, ...] = (8,),
    reference_k: int = 8,
    max_kth_distance: float = 10.0,
    max_direction_change_degrees: float = 180.0,
    relative_tolerance: float = 1e-6,
    bank_latents: np.ndarray | None = None,
    bank_ids: np.ndarray | None = None,
    status: str = "ok",
    reason: str = "",
    logs_root: Path | None = None,
    force_binding: dict[str, Any] | None = None,
) -> tuple[Path, str, LatentBank]:
    """Write a minimal complete geometry run that downstream tickets can load."""
    binding = codec_binding(codec_dir, dataset=dataset, dim=dim)
    if force_binding:
        binding.update(force_binding)
    train_ids = np.asarray(binding.pop("train_ids"), dtype=np.int64)
    np.asarray(binding.pop("train_latents"), dtype=np.float32)
    if bank_ids is None:
        bank_ids = train_ids.copy()
    else:
        bank_ids = np.asarray(bank_ids, dtype=np.int64)
    if bank_latents is None:
        bank_latents = planar_latents(len(bank_ids), dim, seed=seed)
    else:
        bank_latents = np.asarray(bank_latents, dtype=np.float32)
    if len(bank_ids) != len(bank_latents):
        raise ValueError("bank_ids and bank_latents must have the same length")

    config: dict[str, Any] = {
        "stage": "geometry",
        "dataset": dataset,
        "latent_dim": int(dim),
        "seed": int(seed),
        "codec_dir": str(codec_dir),
        "k_values": [int(k) for k in k_values],
        "reference_k": int(reference_k),
        "rounding_rule": "round",
        "val_quantile": 0.95,
        "relative_tolerance": float(relative_tolerance),
        "twonn_bootstrap": 0,
        "timing_max_queries": 0,
        "n_example_neighbors": 1,
        "n_examples": 1,
        "n_far_cases": 0,
        "max_train_samples": None,
        "max_val_samples": None,
        "preprocessing": "fixture geometry",
        "codec_id": binding["codec_id"],
        "codec_weights_hash": binding["codec_weights_hash"],
        "normalization_id": binding["normalization_id"],
        "normalization_scale": binding["normalization_scale"],
        "normalization_s2": binding["normalization_s2"],
        "split_id": binding["split_id"],
        "split_seed": binding["split_seed"],
    }
    geometry_id = make_geometry_id(dataset, dim, seed, config)
    config["geometry_id"] = geometry_id
    layout = Layout(output_root)
    run_dir = layout.geometry_dir(dataset, dim, seed, geometry_id)
    thresholds_doc = {
        "split": "val",
        "n_queries": 0,
        "val_quantile": 0.95,
        "reference_k": int(reference_k),
        "max_kth_distance": float(max_kth_distance),
        "max_direction_change_degrees": float(max_direction_change_degrees),
        "rank_required": int(tangent_dim),
        "ambient_dim": int(dim),
        "k_values": [int(k) for k in k_values],
        "per_scale": {},
    }
    not_evaluable = status != "ok"
    reliability_doc = {
        "geometry_status": status,
        "reason": reason,
        "not_evaluable": not_evaluable,
        "not_evaluable_reason": reason if not_evaluable else "",
        "tangent_dim": int(tangent_dim),
        "ambient_dim": int(dim),
        "thresholds": thresholds_doc,
        "validation": {"total": 0, "counts": {}, "fractions": {}},
        "constructed": {"not_evaluable": not_evaluable, "reason": reason},
    }
    geometry_doc = {
        "geometry_id": geometry_id,
        "status": status,
        "reason": reason,
        "not_evaluable": not_evaluable,
        "dataset": dataset,
        "latent_dim": int(dim),
        "D": int(dim),
        "seed": int(seed),
        "evaluation_tangent_dim": int(tangent_dim),
        "tangent_dim": int(tangent_dim),
        "reference_k": int(reference_k),
        "k_values": [int(k) for k in k_values],
        "relative_tolerance": float(relative_tolerance),
        "val_quantile": 0.95,
        "binding": binding,
        "thresholds": thresholds_doc,
        "neighborhood_config": {
            "k_values": [int(k) for k in k_values],
            "reference_k": int(reference_k),
            "relative_tolerance": float(relative_tolerance),
        },
        "bank": {
            "n_samples": len(bank_ids),
            "latent_dim": int(dim),
            "files": {
                "latent_bank": "latent_bank.npy",
                "latent_ids": "latent_ids.npy",
                "latent_index": "latent_index.pkl",
            },
        },
    }
    with RunContext(
        run_dir,
        stage="geometry",
        run_id=geometry_id,
        config=config,
        inputs={"codec_dir": str(codec_dir)},
        logs_root=logs_root,
        job_tag="fixture_geometry",
        device="cpu",
        force=True,
    ) as ctx:
        bank = LatentBank(bank_latents, bank_ids)
        storage = bank.save(run_dir)
        ctx.record("latent_bank", storage.latent_path)
        ctx.record("latent_ids", storage.ids_path)
        ctx.record("latent_index", storage.index_path)
        ctx.write_json_artifact("thresholds_json", "thresholds.json", thresholds_doc)
        ctx.write_json_artifact("reliability_json", "reliability.json", reliability_doc)
        ctx.write_json_artifact("geometry_json", "geometry.json", geometry_doc)
        ctx.update_manifest(
            dataset=dataset,
            D=int(dim),
            seed=int(seed),
            geometry_id=geometry_id,
            codec_id=binding["codec_id"],
            codec_weights_hash=binding["codec_weights_hash"],
            normalization_id=binding["normalization_id"],
            split_id=binding["split_id"],
            geometry_status=status,
            geometry_reason=reason,
            tangent_dim=int(tangent_dim),
            reference_k=int(reference_k),
            k_values=[int(k) for k in k_values],
            codec_dir=str(codec_dir),
            n_bank=len(bank),
            bank_bytes=int(storage.bank_bytes),
            bank_file_bytes=int(storage.bank_file_bytes),
            index_bytes=int(storage.index_bytes),
            index_file_bytes=int(storage.index_file_bytes),
            latent_bank_path=str(storage.latent_path),
            latent_index_path=str(storage.index_path),
        )
        if not_evaluable:
            ctx.set_status(
                "not_evaluable", reason=reason or "not evaluable", exit_code=0
            )
        else:
            ctx.set_status("ok", exit_code=0)
    loaded_bank = LatentBank.load(run_dir)
    return run_dir, geometry_id, loaded_bank


def write_geometry_copy(
    output_root: Path,
    codec_dir: Path,
    *,
    geometry_id: str,
    **kwargs: Any,
) -> tuple[Path, str, LatentBank]:
    """Convenience wrapper allowing tests to pin a geometry id via k_values."""
    run_dir, resolved_id, bank = write_geometry_run(output_root, codec_dir, **kwargs)
    return run_dir, resolved_id, bank


def snapshot_flow_files(flow_dir: Path) -> dict[str, tuple[int, str, int]]:
    import hashlib

    snapshot: dict[str, tuple[int, str, int]] = {}
    for path in sorted(flow_dir.rglob("*")):
        if path.is_file():
            snapshot[str(path.relative_to(flow_dir))] = (
                path.stat().st_size,
                path.stat().st_mtime_ns,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
    return snapshot
