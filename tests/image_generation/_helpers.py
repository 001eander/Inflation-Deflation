"""Shared fixture helpers for image-generation unittest modules."""

from __future__ import annotations

import io
import json
import struct
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from image_generation.cli import main
from image_generation.codec import (
    AutoencoderConfig,
    compute_normalization,
    encode_images,
    save_codec,
    save_normalization,
    train_autoencoder,
)


def run_main(args: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(args)
    return code, stdout.getvalue(), stderr.getvalue()


def write_idx_images(path: Path, images: np.ndarray) -> None:
    n, rows, cols = images.shape
    header = struct.pack(">IIII", 0x00000803, n, rows, cols)
    path.write_bytes(header + np.ascontiguousarray(images, dtype=np.uint8).tobytes())


def write_idx_labels(path: Path, labels: np.ndarray) -> None:
    n = len(labels)
    header = struct.pack(">II", 0x00000801, n)
    path.write_bytes(header + np.ascontiguousarray(labels, dtype=np.uint8).tobytes())


def write_synthetic_mnist(
    data_root: Path, *, n_train: int = 60, n_test: int = 12, seed: int = 0
) -> None:
    rng = np.random.default_rng(seed)
    raw = data_root / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    write_idx_images(
        raw / "train-images-idx3-ubyte",
        rng.integers(0, 256, size=(n_train, 28, 28), dtype=np.uint8),
    )
    write_idx_labels(
        raw / "train-labels-idx1-ubyte",
        np.arange(n_train, dtype=np.uint8) % 10,
    )
    write_idx_images(
        raw / "t10k-images-idx3-ubyte",
        rng.integers(0, 256, size=(n_test, 28, 28), dtype=np.uint8),
    )
    write_idx_labels(
        raw / "t10k-labels-idx1-ubyte",
        np.arange(n_test, dtype=np.uint8) % 10,
    )


def write_fake_codec_artifacts(
    codec_dir: Path,
    *,
    dataset: str = "mnist",
    dim: int = 4,
    seed: int = 0,
    n_train: int = 12,
    n_val: int = 4,
    n_test: int = 5,
    data_root: str | None = None,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    train_images = rng.random((n_train, 1, 28, 28), dtype=np.float32)
    val_images = rng.random((n_val, 1, 28, 28), dtype=np.float32)
    test_images = rng.random((n_test, 1, 28, 28), dtype=np.float32)
    config = AutoencoderConfig(
        dataset=dataset,
        input_shape=(1, 28, 28),
        latent_dim=dim,
        hidden_dims=(8, 4),
    )
    result = train_autoencoder(
        train_images,
        val_images,
        config,
        device="cpu",
        epochs=1,
        batch_size=4,
        learning_rate=1e-2,
        seed=seed,
        split_id="unit_split",
    )
    codec_dir.mkdir(parents=True, exist_ok=True)
    save_codec(codec_dir / "codec.pt", result.model, result.metadata)
    (codec_dir / "codec.json").write_text(json.dumps(result.metadata), encoding="utf-8")
    latents = {
        "train": encode_images(result.model, train_images),
        "val": encode_images(result.model, val_images),
        "test": encode_images(result.model, test_images),
    }
    stats = compute_normalization(latents["train"], split_id="unit_split")
    save_normalization(codec_dir / "normalization.npz", stats)
    ids = {
        "train": np.arange(n_train, dtype=np.int64),
        "val": np.arange(n_train, n_train + n_val, dtype=np.int64),
        "test": np.arange(n_train + n_val, n_train + n_val + n_test, dtype=np.int64),
    }
    splits = {
        "dataset": dataset,
        "split_id": "unit_split",
        "split_seed": 1224,
        "val_fraction": 0.1,
        "counts": {name: len(latents[name]) for name in ("train", "val", "test")},
        "max_samples": {"train": None, "val": None, "test": None},
        "splits": {
            name: {"count": len(latents[name]), "ids": ids[name].tolist()}
            for name in ("train", "val", "test")
        },
        "source": {"data_root": data_root or str(codec_dir.parent)},
    }
    (codec_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    for name in ("train", "val", "test"):
        np.save(codec_dir / f"{name}_latents.npy", latents[name])
        np.save(
            codec_dir / f"{name}_latents_normalized.npy",
            stats.normalize(latents[name]).astype(np.float32),
        )
        np.save(codec_dir / f"{name}_ids.npy", ids[name])
    return {
        "metadata": result.metadata,
        "stats": stats,
        "latents": latents,
        "ids": ids,
        "images": {
            "train": train_images,
            "val": val_images,
            "test": test_images,
        },
    }
