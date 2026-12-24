"""Tests for MNIST data splits, the deterministic codec and codec CLI."""

from __future__ import annotations

import io
import json
import pickle
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from image_generation.artifacts import (
    Layout,
    load_artifacts,
    load_manifest,
    read_manifest_tsv,
    verify_run,
)
from image_generation.cli import main
from image_generation.codec import (
    AutoencoderConfig,
    CodecError,
    check_normalization,
    compute_normalization,
    decode_latents,
    encode_images,
    load_codec,
    load_normalization,
    reconstruction_metrics,
    save_codec,
    save_normalization,
    save_reconstruction_pairs,
    train_autoencoder,
)
from image_generation.data import load_dataset


def _synthetic_images(n: int, *, seed: int = 0, channels: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shape = (n, channels, 28, 28) if channels == 1 else (n, channels, 32, 32)
    return rng.random(shape, dtype=np.float32)


def _small_config(latent_dim: int = 4) -> AutoencoderConfig:
    return AutoencoderConfig(
        dataset="mnist",
        input_shape=(1, 28, 28),
        latent_dim=latent_dim,
        hidden_dims=(16, 8),
    )


def _write_idx_images(path: Path, images: np.ndarray) -> None:
    """Write an IDX3 ubyte image file from an (N, H, W) uint8 array."""
    if images.ndim != 3:
        raise ValueError("images must be (N, H, W)")
    n, rows, cols = images.shape
    header = struct.pack(">IIII", 0x00000803, n, rows, cols)
    path.write_bytes(header + np.ascontiguousarray(images, dtype=np.uint8).tobytes())


def _write_idx_labels(path: Path, labels: np.ndarray) -> None:
    """Write an IDX1 ubyte label file from an (N,) integer array."""
    n = len(labels)
    header = struct.pack(">II", 0x00000801, n)
    path.write_bytes(header + np.ascontiguousarray(labels, dtype=np.uint8).tobytes())


def _write_synthetic_mnist(
    data_root: Path,
    *,
    n_train: int = 40,
    n_test: int = 10,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Create deterministic synthetic MNIST IDX files under data_root/MNIST/raw."""
    rng = np.random.default_rng(seed)
    raw = data_root / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    train_images = rng.integers(0, 256, size=(n_train, 28, 28), dtype=np.uint8)
    test_images = rng.integers(0, 256, size=(n_test, 28, 28), dtype=np.uint8)
    train_labels = np.arange(n_train, dtype=np.uint8) % 10
    test_labels = np.arange(n_test, dtype=np.uint8) % 10
    _write_idx_images(raw / "train-images-idx3-ubyte", train_images)
    _write_idx_labels(raw / "train-labels-idx1-ubyte", train_labels)
    _write_idx_images(raw / "t10k-images-idx3-ubyte", test_images)
    _write_idx_labels(raw / "t10k-labels-idx1-ubyte", test_labels)
    return {
        "raw": raw,
        "train_images": train_images,
        "train_labels": train_labels,
        "test_images": test_images,
        "test_labels": test_labels,
    }


class DataSplitTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.data_root = self.tmp / "data"
        self.raw = _write_synthetic_mnist(self.data_root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_mnist_split_is_deterministic_disjoint_and_traceable(self) -> None:
        split = load_dataset(
            "mnist", data_root=self.data_root, split_seed=1224, val_fraction=0.1
        )
        self.assertEqual(split.dataset, "mnist")
        self.assertEqual(split.image_shape, (1, 28, 28))
        self.assertEqual(split.num_classes, 10)
        self.assertEqual(split.split_seed, 1224)
        self.assertEqual(len(split.train.images), 36)
        self.assertEqual(len(split.val.images), 4)
        self.assertEqual(len(split.test.images), 10)
        for part in (split.train, split.val, split.test):
            self.assertEqual(part.images.dtype, np.float32)
            self.assertEqual(part.images.shape[1:], (1, 28, 28))
            self.assertEqual(part.sample_ids.dtype, np.int64)
            self.assertTrue(np.all(np.isfinite(part.images)))
            self.assertGreaterEqual(float(part.images.min()), 0.0)
            self.assertLessEqual(float(part.images.max()), 1.0)

        train_ids = set(split.train.sample_ids.tolist())
        val_ids = set(split.val.sample_ids.tolist())
        test_ids = set(split.test.sample_ids.tolist())
        self.assertFalse(train_ids & val_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(val_ids & test_ids)
        self.assertEqual(train_ids | val_ids, set(range(40)))
        self.assertEqual(test_ids, set(range(40, 50)))

        # Pixel values keep the official index mapping through source_indices.
        np.testing.assert_array_equal(
            split.train.source_indices, split.train.sample_ids
        )
        np.testing.assert_array_equal(split.val.source_indices, split.val.sample_ids)
        np.testing.assert_array_equal(
            split.test.sample_ids, split.test.source_indices + 40
        )
        for part_name, part in (
            ("train", split.train),
            ("val", split.val),
            ("test", split.test),
        ):
            if part_name == "test":
                expected_images = self.raw["test_images"][part.source_indices]
                expected_labels = self.raw["test_labels"][part.source_indices]
            else:
                expected_images = self.raw["train_images"][part.source_indices]
                expected_labels = self.raw["train_labels"][part.source_indices]
            np.testing.assert_array_equal(part.labels, expected_labels)
            np.testing.assert_allclose(
                part.images[:, 0],
                expected_images.astype(np.float32) / 255.0,
                atol=0.0,
            )

        # The same seed reproduces the same split exactly.
        repeat = load_dataset(
            "mnist", data_root=self.data_root, split_seed=1224, val_fraction=0.1
        )
        np.testing.assert_array_equal(split.train.sample_ids, repeat.train.sample_ids)
        np.testing.assert_array_equal(split.val.sample_ids, repeat.val.sample_ids)
        np.testing.assert_array_equal(split.test.sample_ids, repeat.test.sample_ids)

        other = load_dataset(
            "mnist", data_root=self.data_root, split_seed=7, val_fraction=0.1
        )
        self.assertFalse(
            set(other.val.sample_ids.tolist()) == set(split.val.sample_ids.tolist())
        )

        metadata = split.metadata()
        self.assertEqual(metadata["dataset"], "mnist")
        self.assertEqual(metadata["split_seed"], 1224)
        self.assertEqual(metadata["val_fraction"], 0.1)
        self.assertIn("1224", metadata["split_id"])
        self.assertEqual(
            metadata["splits"]["train"]["ids"], split.train.sample_ids.tolist()
        )
        self.assertEqual(
            metadata["splits"]["val"]["ids"], split.val.sample_ids.tolist()
        )
        self.assertEqual(
            metadata["splits"]["test"]["ids"], split.test.sample_ids.tolist()
        )
        self.assertEqual(metadata["splits"]["test"]["id_offset"], 40)

    def test_max_samples_subsets_are_deterministic_and_disjoint(self) -> None:
        full = load_dataset(
            "mnist", data_root=self.data_root, split_seed=1224, val_fraction=0.1
        )
        subset = load_dataset(
            "mnist",
            data_root=self.data_root,
            split_seed=1224,
            val_fraction=0.1,
            max_train_samples=7,
            max_val_samples=2,
            max_test_samples=3,
        )
        self.assertEqual(len(subset.train.images), 7)
        self.assertEqual(len(subset.val.images), 2)
        self.assertEqual(len(subset.test.images), 3)
        self.assertTrue(
            set(subset.train.sample_ids.tolist()) <= set(full.train.sample_ids.tolist())
        )
        self.assertTrue(
            set(subset.val.sample_ids.tolist()) <= set(full.val.sample_ids.tolist())
        )
        self.assertTrue(
            set(subset.test.sample_ids.tolist()) <= set(full.test.sample_ids.tolist())
        )
        all_ids = np.concatenate(
            [
                subset.train.sample_ids,
                subset.val.sample_ids,
                subset.test.sample_ids,
            ]
        )
        self.assertEqual(len(all_ids), len(set(all_ids.tolist())))

        repeat = load_dataset(
            "mnist",
            data_root=self.data_root,
            split_seed=1224,
            val_fraction=0.1,
            max_train_samples=7,
            max_val_samples=2,
            max_test_samples=3,
        )
        np.testing.assert_array_equal(subset.train.sample_ids, repeat.train.sample_ids)
        np.testing.assert_array_equal(subset.val.sample_ids, repeat.val.sample_ids)
        np.testing.assert_array_equal(subset.test.sample_ids, repeat.test.sample_ids)
        metadata = subset.metadata()
        self.assertEqual(metadata["max_samples"], {"train": 7, "val": 2, "test": 3})

        # Requesting more than available keeps all canonical samples.
        clamped = load_dataset(
            "mnist",
            data_root=self.data_root,
            split_seed=1224,
            val_fraction=0.1,
            max_train_samples=1000,
        )
        np.testing.assert_array_equal(clamped.train.sample_ids, full.train.sample_ids)

    def test_loads_directly_from_raw_directory_and_reports_missing_data(self) -> None:
        split = load_dataset("mnist", data_root=self.raw["raw"])
        self.assertEqual(split.metadata()["splits"]["test"]["count"], 10)
        missing = self.tmp / "does_not_exist"
        with self.assertRaises(FileNotFoundError) as raised:
            load_dataset("mnist", data_root=missing)
        self.assertIn(str(missing), str(raised.exception))

    def test_cifar10_pickle_loader_and_split_are_supported(self) -> None:
        cifar_root = self.tmp / "cifar"
        batches_dir = cifar_root / "cifar-10-batches-py"
        batches_dir.mkdir(parents=True)
        rng = np.random.default_rng(13)
        for index in range(1, 6):
            data = rng.integers(0, 256, size=(4, 3 * 32 * 32), dtype=np.uint8)
            labels = [index % 10] * 4
            with (batches_dir / f"data_batch_{index}").open("wb") as handle:
                pickle.dump({b"data": data, b"labels": labels}, handle)
        test_data = rng.integers(0, 256, size=(3, 3 * 32 * 32), dtype=np.uint8)
        with (batches_dir / "test_batch").open("wb") as handle:
            pickle.dump({b"data": test_data, b"labels": [0, 1, 2]}, handle)
        split = load_dataset(
            "cifar10", data_root=cifar_root, split_seed=1224, val_fraction=0.1
        )
        self.assertEqual(split.image_shape, (3, 32, 32))
        self.assertEqual(len(split.train.images), 18)
        self.assertEqual(len(split.val.images), 2)
        self.assertEqual(len(split.test.images), 3)
        self.assertEqual(split.train.images.dtype, np.float32)
        self.assertEqual(split.train.images.shape[1:], (3, 32, 32))
        self.assertEqual(split.test.sample_ids.tolist(), [20, 21, 22])
        self.assertEqual(split.metadata()["splits"]["test"]["count"], 3)


class CodecCoreTest(unittest.TestCase):
    def test_train_save_load_and_encode_decode_roundtrip(self) -> None:
        train_images = _synthetic_images(12, seed=1)
        val_images = _synthetic_images(4, seed=2)
        config = _small_config()
        result = train_autoencoder(
            train_images,
            val_images,
            config,
            device="cpu",
            epochs=2,
            batch_size=4,
            learning_rate=1e-2,
            seed=0,
            split_id="unit_split",
        )
        self.assertEqual(len(result.history), 2)
        self.assertIn(result.best_epoch, (1, 2))
        self.assertGreaterEqual(result.train_seconds, 0.0)
        self.assertIn("model_id", result.metadata)
        self.assertEqual(len(result.metadata["weights_hash"]), 64)
        self.assertEqual(result.metadata["split_id"], "unit_split")
        self.assertTrue(np.isfinite(result.best_val_loss))

        latents = encode_images(result.model, train_images, context="fixed input")
        self.assertEqual(latents.shape, (12, 4))
        self.assertEqual(latents.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(latents)))
        reconstructions = decode_latents(result.model, latents, context="fixed input")
        self.assertEqual(reconstructions.shape, train_images.shape)
        self.assertEqual(reconstructions.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(reconstructions)))
        self.assertGreaterEqual(float(reconstructions.min()), -1e-5)
        self.assertLessEqual(float(reconstructions.max()), 1.0 + 1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "codec.pt"
            save_codec(path, result.model, result.metadata)
            self.assertTrue(path.is_file())
            loaded = load_codec(path, device="cpu")
            self.assertEqual(loaded.metadata["model_id"], result.metadata["model_id"])
            self.assertEqual(
                loaded.metadata["weights_hash"], result.metadata["weights_hash"]
            )
            np.testing.assert_allclose(
                loaded.encode(train_images), latents, rtol=0.0, atol=1e-6
            )
            np.testing.assert_allclose(
                loaded.decode(latents), reconstructions, rtol=0.0, atol=1e-6
            )
            # Loading via the containing directory also works.
            loaded_from_dir = load_codec(Path(tmp), device="cpu")
            np.testing.assert_allclose(
                loaded_from_dir.encode(train_images), latents, rtol=0.0, atol=1e-6
            )

        repeat = train_autoencoder(
            train_images,
            val_images,
            config,
            device="cpu",
            epochs=2,
            batch_size=4,
            learning_rate=1e-2,
            seed=0,
            split_id="unit_split",
        )
        self.assertEqual(
            repeat.metadata["weights_hash"], result.metadata["weights_hash"]
        )
        self.assertEqual(repeat.metadata["model_id"], result.metadata["model_id"])

    def test_train_only_normalization_and_denormalized_decode(self) -> None:
        train_images = _synthetic_images(10, seed=3)
        val_images = _synthetic_images(4, seed=4)
        result = train_autoencoder(
            train_images,
            val_images,
            _small_config(latent_dim=4),
            device="cpu",
            epochs=1,
            batch_size=4,
            seed=1,
        )
        z_train = encode_images(result.model, train_images, context="train")
        z_val = encode_images(result.model, val_images, context="val")
        stats = compute_normalization(z_train, split_id="unit_split", context="train")

        np.testing.assert_allclose(
            stats.mu, z_train.astype(np.float64).mean(axis=0), rtol=0.0, atol=1e-12
        )
        centered = z_train.astype(np.float64) - stats.mu
        expected_s2 = float(np.mean(np.sum(centered**2, axis=1)) / z_train.shape[1])
        self.assertAlmostEqual(stats.s2, expected_s2, places=12)
        self.assertAlmostEqual(stats.scale, float(np.sqrt(expected_s2)), places=12)
        self.assertEqual(stats.latent_dim, 4)
        self.assertEqual(stats.n_train, len(z_train))

        normalized = stats.normalize(z_train)
        mean_squared_per_dim = float(
            np.mean(np.sum(normalized.astype(np.float64) ** 2, axis=1))
            / z_train.shape[1]
        )
        self.assertAlmostEqual(mean_squared_per_dim, 1.0, places=5)
        check = check_normalization(z_train, stats, context="train")
        self.assertTrue(check["ok"])
        self.assertLess(check["abs_error"], 1e-4)
        self.assertAlmostEqual(check["mean_squared_per_dim"], 1.0, places=5)

        restored = stats.denormalize(normalized)
        np.testing.assert_allclose(restored, z_train, rtol=0.0, atol=1e-4)

        direct_decode = decode_latents(result.model, z_val, context="direct")
        restored_decode = decode_latents(
            result.model,
            stats.denormalize(stats.normalize(z_val)),
            context="restored",
        )
        np.testing.assert_allclose(restored_decode, direct_decode, rtol=0.0, atol=1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "normalization.npz"
            save_normalization(path, stats)
            loaded = load_normalization(path, expected_dim=4)
            self.assertEqual(loaded.split_id, "unit_split")
            self.assertAlmostEqual(loaded.s2, stats.s2, places=12)
            np.testing.assert_allclose(loaded.mu, stats.mu, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(
                loaded.normalize(z_train), normalized, rtol=0.0, atol=0.0
            )
            self.assertEqual(loaded.stats_hash(), stats.stats_hash())


class ReconstructionMetricsTest(unittest.TestCase):
    def test_reconstruction_metrics_match_known_values(self) -> None:
        images = np.zeros((2, 1, 4, 4), dtype=np.float32)
        reconstructions = np.full((2, 1, 4, 4), 0.5, dtype=np.float32)
        metrics = reconstruction_metrics(images, reconstructions, context="unit metric")
        self.assertEqual(metrics["n_samples"], 2)
        self.assertAlmostEqual(metrics["mse"], 0.25, places=12)
        self.assertAlmostEqual(metrics["rmse"], 0.5, places=12)
        self.assertAlmostEqual(metrics["mae"], 0.5, places=12)
        self.assertAlmostEqual(metrics["max_abs_error"], 0.5, places=12)
        self.assertAlmostEqual(
            metrics["psnr_db"], float(10.0 * np.log10(1.0 / 0.25)), places=9
        )
        self.assertTrue(metrics["finite"])

        with self.assertRaises(CodecError):
            reconstruction_metrics(
                images, reconstructions[:, :, :2, :], context="bad shape"
            )
        bad = reconstructions.copy()
        bad[0, 0, 0, 0] = np.nan
        with self.assertRaises(CodecError) as raised:
            reconstruction_metrics(images, bad, context="bad metric input")
        self.assertIn("bad metric input", str(raised.exception))

    def test_paired_reconstruction_png_has_expected_layout(self) -> None:
        from PIL import Image

        images = _synthetic_images(5, seed=7)
        reconstructions = (1.0 - images).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.png"
            saved = save_reconstruction_pairs(
                images,
                reconstructions,
                path,
                max_pairs=3,
                pixel_scale=1,
                gap=0,
                context="unit png",
            )
            self.assertEqual(Path(saved), path)
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)
            with Image.open(path) as image:
                self.assertEqual(image.size, (3 * 28, 2 * 28))
                self.assertEqual(image.mode, "L")
                pixel = np.asarray(image)
            expected_top_left = int(
                np.clip(np.rint(images[0, 0, 0, 0] * 255.0), 0, 255)
            )
            expected_bottom_left = int(
                np.clip(np.rint(reconstructions[0, 0, 0, 0] * 255.0), 0, 255)
            )
            self.assertEqual(int(pixel[0, 0]), expected_top_left)
            self.assertEqual(int(pixel[28, 0]), expected_bottom_left)

        bad = reconstructions.copy()
        bad[1, 0, 0, 0] = np.inf
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(CodecError) as raised:
                save_reconstruction_pairs(
                    images,
                    bad,
                    Path(tmp) / "bad.png",
                    context="bad png input",
                )
            self.assertIn("bad png input", str(raised.exception))


class CodecFailureTest(unittest.TestCase):
    def _trained_result(self):
        return train_autoencoder(
            _synthetic_images(8, seed=11),
            _synthetic_images(2, seed=12),
            _small_config(latent_dim=4),
            device="cpu",
            epochs=1,
            batch_size=4,
            seed=0,
        )

    def test_missing_and_corrupt_weights_are_localized(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            missing = directory / "missing_codec.pt"
            with self.assertRaises(CodecError) as raised:
                load_codec(missing)
            self.assertIn(str(missing), str(raised.exception))
            self.assertIn("missing codec weights", str(raised.exception))

            empty_dir = directory / "empty_dir"
            empty_dir.mkdir()
            with self.assertRaises(CodecError) as raised:
                load_codec(empty_dir)
            self.assertIn(str(empty_dir / "codec.pt"), str(raised.exception))

            result = self._trained_result()
            good_path = directory / "codec.pt"
            save_codec(good_path, result.model, result.metadata)
            payload = torch.load(good_path, map_location="cpu", weights_only=True)
            tensor_key = min(payload["state_dict"])
            corrupt = torch.load(good_path, map_location="cpu", weights_only=True)
            corrupt["state_dict"][tensor_key] = corrupt["state_dict"][
                tensor_key
            ].clone()
            corrupt["state_dict"][tensor_key].view(-1)[0] = float("nan")
            bad_path = directory / "bad_nonfinite.pt"
            torch.save(corrupt, bad_path)
            with self.assertRaises(CodecError) as raised:
                load_codec(bad_path)
            self.assertIn(str(bad_path), str(raised.exception))
            self.assertIn("non-finite codec weights", str(raised.exception))
            self.assertIn(tensor_key, str(raised.exception))

            tampered = torch.load(good_path, map_location="cpu", weights_only=True)
            tampered["state_dict"][tensor_key] = (
                tampered["state_dict"][tensor_key] + 1.0
            )
            tampered_path = directory / "tampered.pt"
            torch.save(tampered, tampered_path)
            with self.assertRaises(CodecError) as raised:
                load_codec(tampered_path)
            self.assertIn(str(tampered_path), str(raised.exception))
            self.assertIn("hash mismatch", str(raised.exception))

            with torch.no_grad():
                next(result.model.parameters()).view(-1)[0] = float("nan")
            bad_save_path = directory / "refused.pt"
            with self.assertRaises(CodecError) as raised:
                save_codec(bad_save_path, result.model, None)
            self.assertIn(str(bad_save_path), str(raised.exception))
            self.assertIn("non-finite codec weights", str(raised.exception))
            self.assertFalse(bad_save_path.exists())

    def test_degenerate_and_nonfinite_normalization_fail(self) -> None:
        with self.assertRaises(CodecError) as raised:
            compute_normalization(
                np.ones((10, 4), dtype=np.float32), context="constant latents"
            )
        self.assertIn("constant latents", str(raised.exception))
        self.assertIn("degenerate normalization scale", str(raised.exception))

        non_finite = np.zeros((10, 4), dtype=np.float32)
        non_finite[0, 0] = np.nan
        with self.assertRaises(CodecError) as raised:
            compute_normalization(non_finite, context="nan latents")
        self.assertIn("non-finite train latents", str(raised.exception))
        self.assertIn("nan latents", str(raised.exception))

        rng = np.random.default_rng(5)
        stats = compute_normalization(
            rng.normal(size=(20, 4)).astype(np.float32), context="good"
        )
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            good_path = directory / "normalization.npz"
            save_normalization(good_path, stats)
            self.assertTrue(good_path.is_file())
            variants = {
                "zero": (
                    {"mu": stats.mu, "s2": np.float64(0.0)},
                    "degenerate normalization scale",
                ),
                "negative": (
                    {"mu": stats.mu, "s2": np.float64(-1.0)},
                    "degenerate normalization scale",
                ),
                "nan_s2": (
                    {"mu": stats.mu, "s2": np.float64(np.nan)},
                    "degenerate normalization scale",
                ),
                "nan_mu": (
                    {"mu": np.full_like(stats.mu, np.nan), "s2": stats.s2},
                    "non-finite normalization mean",
                ),
            }
            for name, (payload, expected) in variants.items():
                bad_path = directory / f"bad_{name}.npz"
                np.savez(bad_path, **payload)
                with self.assertRaises(CodecError) as raised:
                    load_normalization(bad_path)
                message = str(raised.exception)
                self.assertIn(str(bad_path), message)
                self.assertIn(expected, message)

            missing_path = directory / "absent.npz"
            with self.assertRaises(CodecError) as raised:
                load_normalization(missing_path)
            self.assertIn(str(missing_path), str(raised.exception))

    def test_nonfinite_inputs_and_shapes_are_rejected_with_context(self) -> None:
        result = self._trained_result()
        images = _synthetic_images(4, seed=21)
        bad_images = images.copy()
        bad_images[0, 0, 0, 0] = np.nan
        with self.assertRaises(CodecError) as raised:
            encode_images(result.model, bad_images, context="encode unit input")
        self.assertIn("encode unit input", str(raised.exception))
        self.assertIn("non-finite", str(raised.exception))

        latents = encode_images(result.model, images, context="encode")
        bad_latents = latents.copy()
        bad_latents[0, 0] = np.inf
        with self.assertRaises(CodecError) as raised:
            decode_latents(result.model, bad_latents, context="decode unit input")
        self.assertIn("decode unit input", str(raised.exception))
        self.assertIn("non-finite", str(raised.exception))

        with self.assertRaises(CodecError) as raised:
            encode_images(
                result.model, images[:, :, :10, :], context="wrong spatial shape"
            )
        self.assertIn("wrong spatial shape", str(raised.exception))
        with self.assertRaises(CodecError) as raised:
            decode_latents(result.model, latents[:, :2], context="wrong latent dim")
        self.assertIn("wrong latent dim", str(raised.exception))

        bad_val = _synthetic_images(2, seed=22)
        bad_val[0, 0, 0, 0] = np.nan
        with self.assertRaises(CodecError) as raised:
            train_autoencoder(
                images,
                bad_val,
                _small_config(latent_dim=4),
                device="cpu",
                epochs=1,
                batch_size=2,
            )
        self.assertIn("non-finite", str(raised.exception))
        self.assertIn("val images", str(raised.exception))


class CodecCliTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.data_root = self.tmp / "data"
        self.raw = _write_synthetic_mnist(self.data_root, n_train=40, n_test=10)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _args(
        self,
        *,
        output_root: Path,
        logs_root: Path,
        job_tag: str,
        extra: list[str] | None = None,
    ) -> list[str]:
        args = [
            "train-codec",
            "--dataset",
            "mnist",
            "--latent-dim",
            "4",
            "--hidden-dims",
            "16,8",
            "--seed",
            "0",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--learning-rate",
            "0.01",
            "--split-seed",
            "1224",
            "--val-fraction",
            "0.1",
            "--max-train-samples",
            "12",
            "--max-val-samples",
            "3",
            "--max-test-samples",
            "5",
            "--data-root",
            str(self.data_root),
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            job_tag,
            "--device",
            "cpu",
        ]
        if extra:
            args.extend(extra)
        return args

    def _run_main(self, args: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_cli_train_codec_writes_auditable_isolated_artifacts(self) -> None:
        from PIL import Image

        output_root = self.tmp / "outputs"
        logs_root = self.tmp / "logs"
        code, stdout, stderr = self._run_main(
            self._args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="codec_cli_job",
            )
        )
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn("codec_mnist_D4_seed0", stdout)
        run_dir = Layout(output_root).codec_dir("mnist", 4, 0)
        self.assertEqual(run_dir, output_root / "codecs" / "mnist" / "D_4" / "seed_0")
        self.assertFalse((output_root / "sphere_correlated").exists())
        self.assertTrue((run_dir / "manifest.json").is_file())
        self.assertTrue((run_dir / "walltime.txt").is_file())
        report = verify_run(run_dir)
        self.assertTrue(report["ok"], msg=str(report["problems"]))

        expected_files = [
            "codec.pt",
            "codec.json",
            "normalization.npz",
            "splits.json",
            "training_history.json",
            "reconstruction_metrics.json",
            "reconstruction.png",
            "train_latents.npy",
            "val_latents.npy",
            "test_latents.npy",
            "train_latents_normalized.npy",
            "val_latents_normalized.npy",
            "test_latents_normalized.npy",
            "train_ids.npy",
            "val_ids.npy",
            "test_ids.npy",
        ]
        for name in expected_files:
            self.assertTrue((run_dir / name).is_file(), msg=f"missing {name}")
        self.assertGreater((run_dir / "reconstruction.png").stat().st_size, 0)
        with Image.open(run_dir / "reconstruction.png") as image:
            self.assertGreater(image.size[0], 0)
            self.assertGreater(image.size[1], 0)
        self.assertIn("status=ok", (run_dir / "walltime.txt").read_text())

        manifest = load_manifest(run_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["exit_code"], 0)
        self.assertEqual(manifest["stage"], "codec")
        self.assertEqual(manifest["run_id"], "codec_mnist_D4_seed0")
        self.assertEqual(manifest["dataset"], "mnist")
        self.assertEqual(manifest["D"], 4)
        self.assertEqual(manifest["seed"], 0)
        self.assertEqual(manifest["n_train"], 12)
        self.assertEqual(manifest["n_val"], 3)
        self.assertEqual(manifest["n_test"], 5)
        self.assertTrue(manifest["trained"])
        self.assertTrue(str(manifest["codec_id"]).startswith("codec_mnist_D4_"))
        for timing in ("train_s", "encode_s", "decode_s", "eval_s"):
            self.assertIn(timing, manifest["timings"])
            self.assertGreaterEqual(manifest["timings"][timing], 0.0)

        config_doc = json.loads((run_dir / "config.json").read_text())
        config = config_doc["config"]
        self.assertEqual(config["dataset"], "mnist")
        self.assertEqual(config["latent_dim"], 4)
        self.assertEqual(config["split_seed"], 1224)
        self.assertEqual(config["ae_seed"], 0)
        for key in ("flow_seed", "noise_seed", "sample_seed", "eval_seed"):
            self.assertIn(key, config)
        self.assertEqual(config["val_fraction"], 0.1)
        self.assertEqual(config["max_train_samples"], 12)
        self.assertEqual(config["max_val_samples"], 3)
        self.assertEqual(config["max_test_samples"], 5)
        self.assertEqual(config["epochs"], 1)
        self.assertEqual(config_doc["stage"], "codec")

        splits_doc = json.loads((run_dir / "splits.json").read_text())
        self.assertEqual(splits_doc["split_seed"], 1224)
        self.assertIn("1224", splits_doc["split_id"])
        self.assertEqual(splits_doc["counts"], {"train": 12, "val": 3, "test": 5})
        self.assertEqual(splits_doc["max_samples"], {"train": 12, "val": 3, "test": 5})
        self.assertEqual(splits_doc["preprocessing"]["shape"], [1, 28, 28])
        split_ids = {}
        for split_name, expected_n in (("train", 12), ("val", 3), ("test", 5)):
            ids = np.load(run_dir / f"{split_name}_ids.npy")
            self.assertEqual(ids.dtype, np.int64)
            self.assertEqual(ids.tolist(), splits_doc["splits"][split_name]["ids"])
            self.assertEqual(len(ids), expected_n)
            split_ids[split_name] = set(ids.tolist())
            latents = np.load(run_dir / f"{split_name}_latents.npy")
            self.assertEqual(latents.shape, (expected_n, 4))
            self.assertEqual(latents.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(latents)))
            normalized = np.load(run_dir / f"{split_name}_latents_normalized.npy")
            self.assertEqual(normalized.shape, (expected_n, 4))
            self.assertEqual(normalized.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(normalized)))
        self.assertFalse(split_ids["train"] & split_ids["val"])
        self.assertFalse(split_ids["train"] & split_ids["test"])
        self.assertFalse(split_ids["val"] & split_ids["test"])

        loaded = load_codec(run_dir, device="cpu")
        codec_doc = json.loads((run_dir / "codec.json").read_text())
        self.assertEqual(loaded.metadata["model_id"], codec_doc["model_id"])
        self.assertEqual(manifest["codec_id"], codec_doc["model_id"])
        self.assertEqual(loaded.metadata["weights_hash"], codec_doc["weights_hash"])
        self.assertEqual(loaded.config.latent_dim, 4)
        self.assertEqual(loaded.config.input_shape, (1, 28, 28))
        self.assertEqual(codec_doc["architecture"]["hidden_dims"], [16, 8])

        train_latents = np.load(run_dir / "train_latents.npy")
        stats = load_normalization(run_dir / "normalization.npz", expected_dim=4)
        recomputed = compute_normalization(train_latents, context="cli train")
        np.testing.assert_allclose(stats.mu, recomputed.mu, rtol=0.0, atol=1e-12)
        self.assertAlmostEqual(stats.s2, recomputed.s2, places=12)
        normalized_train = np.load(run_dir / "train_latents_normalized.npy")
        np.testing.assert_allclose(
            normalized_train,
            stats.normalize(train_latents).astype(np.float32),
            rtol=0.0,
            atol=1e-5,
        )
        mean_squared_per_dim = float(
            np.mean(np.sum(normalized_train.astype(np.float64) ** 2, axis=1)) / 4
        )
        self.assertAlmostEqual(mean_squared_per_dim, 1.0, places=4)
        self.assertEqual(manifest["normalization_id"], stats.normalization_id)

        metrics_doc = json.loads((run_dir / "reconstruction_metrics.json").read_text())
        self.assertTrue(metrics_doc["normalization_check"]["ok"])
        self.assertAlmostEqual(
            metrics_doc["normalization_check"]["mean_squared_per_dim"],
            1.0,
            places=4,
        )
        self.assertTrue(metrics_doc["normalized_roundtrip"]["ok"])
        for split_name, expected_n in (("train", 12), ("val", 3), ("test", 5)):
            entry = metrics_doc["reconstruction"][split_name]
            self.assertEqual(entry["n_samples"], expected_n)
            self.assertTrue(entry["finite"])
            self.assertTrue(np.isfinite(entry["mse"]))
            self.assertTrue(np.isfinite(entry["psnr_db"]))
        for timing in ("train_s", "encode_s", "decode_s", "eval_s"):
            self.assertIn(timing, metrics_doc["timings"])
        self.assertGreaterEqual(metrics_doc["timings"]["train_s"], 0.0)

        history = json.loads((run_dir / "training_history.json").read_text())
        self.assertTrue(history["trained"])
        self.assertEqual(len(history["history"]), 1)
        self.assertEqual(history["best_epoch"], 1)
        self.assertGreaterEqual(history["train_seconds"], 0.0)
        self.assertTrue(np.isfinite(history["best_val_loss"]))

        artifacts = load_artifacts(run_dir)
        roles = {entry["role"] for entry in artifacts["outputs"]}
        for role in (
            "codec_weights",
            "codec_metadata",
            "normalization",
            "splits",
            "reconstruction_metrics",
            "reconstruction_image",
            "training_history",
            "train_latents",
            "test_latents",
        ):
            self.assertIn(role, roles)

        rows = read_manifest_tsv(logs_root / "codec_cli_job" / "manifest.tsv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_id"], "codec_mnist_D4_seed0")
        self.assertEqual(rows[0]["status"], "ok")
        self.assertEqual(rows[0]["exit_code"], "0")
        self.assertEqual(rows[0]["stage"], "codec")
        self.assertEqual(rows[0]["dataset"], "mnist")
        self.assertEqual(rows[0]["D"], "4")
        self.assertEqual(rows[0]["seed"], "0")
        self.assertEqual(rows[0]["codec_id"], manifest["codec_id"])
        self.assertEqual(rows[0]["run_dir"], str(run_dir))

        # Existing completed run: skip-existing leaves it untouched, a plain
        # rerun fails, and --force rewrites it.
        manifest_before = (run_dir / "manifest.json").read_text()
        skip_code, skip_out, skip_err = self._run_main(
            self._args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="codec_cli_job",
                extra=["--skip-existing"],
            )
        )
        self.assertEqual(skip_code, 0, msg=skip_err)
        self.assertIn("skipping", skip_out)
        self.assertEqual((run_dir / "manifest.json").read_text(), manifest_before)
        self.assertEqual(
            len(read_manifest_tsv(logs_root / "codec_cli_job" / "manifest.tsv")),
            1,
        )
        rerun_code, _, rerun_err = self._run_main(
            self._args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="codec_cli_job",
            )
        )
        self.assertNotEqual(rerun_code, 0)
        self.assertIn(str(run_dir), rerun_err)
        force_code, _, force_err = self._run_main(
            self._args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="codec_cli_job",
                extra=["--force"],
            )
        )
        self.assertEqual(force_code, 0, msg=force_err)
        self.assertEqual(load_manifest(run_dir)["status"], "ok")
        self.assertEqual(
            len(read_manifest_tsv(logs_root / "codec_cli_job" / "manifest.tsv")),
            2,
        )

    def test_cli_load_codec_reuses_frozen_weights(self) -> None:
        base_out = self.tmp / "base_outputs"
        base_logs = self.tmp / "base_logs"
        code, _, stderr = self._run_main(
            self._args(
                output_root=base_out,
                logs_root=base_logs,
                job_tag="base_job",
            )
        )
        self.assertEqual(code, 0, msg=stderr)
        base_run = Layout(base_out).codec_dir("mnist", 4, 0)
        base_manifest = load_manifest(base_run)
        base_latents = np.load(base_run / "train_latents.npy")

        load_out = self.tmp / "load_outputs"
        load_logs = self.tmp / "load_logs"
        code, _, stderr = self._run_main(
            self._args(
                output_root=load_out,
                logs_root=load_logs,
                job_tag="load_job",
                extra=["--load-codec", str(base_run)],
            )
        )
        self.assertEqual(code, 0, msg=stderr)
        load_run = Layout(load_out).codec_dir("mnist", 4, 0)
        manifest = load_manifest(load_run)
        self.assertEqual(manifest["status"], "ok")
        self.assertFalse(manifest["trained"])
        self.assertEqual(manifest["codec_id"], base_manifest["codec_id"])
        self.assertEqual(manifest["timings"]["train_s"], 0.0)
        self.assertEqual(manifest["load_codec"], str(base_run))
        self.assertTrue((load_run / "codec.pt").is_file())
        self.assertEqual(
            load_codec(load_run).metadata["weights_hash"],
            base_manifest["codec_weights_hash"],
        )
        np.testing.assert_allclose(
            np.load(load_run / "train_latents.npy"), base_latents, atol=1e-6
        )
        history = json.loads((load_run / "training_history.json").read_text())
        self.assertFalse(history["trained"])
        config = json.loads((load_run / "config.json").read_text())["config"]
        self.assertEqual(config["load_codec"], str(base_run))
        rows = read_manifest_tsv(load_logs / "load_job" / "manifest.tsv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "ok")

    def test_cli_failures_are_localized_in_manifest_and_stderr(self) -> None:
        import torch

        base_out = self.tmp / "base_outputs"
        base_logs = self.tmp / "base_logs"
        code, _, stderr = self._run_main(
            self._args(
                output_root=base_out,
                logs_root=base_logs,
                job_tag="base_job",
            )
        )
        self.assertEqual(code, 0, msg=stderr)
        base_run = Layout(base_out).codec_dir("mnist", 4, 0)

        missing_dir = self.tmp / "missing_codec_dir"
        missing_dir.mkdir()
        (missing_dir / "normalization.npz").write_bytes(
            (base_run / "normalization.npz").read_bytes()
        )

        nonfinite_dir = self.tmp / "nonfinite_codec_dir"
        nonfinite_dir.mkdir()
        (nonfinite_dir / "normalization.npz").write_bytes(
            (base_run / "normalization.npz").read_bytes()
        )
        payload = torch.load(
            base_run / "codec.pt", map_location="cpu", weights_only=True
        )
        tensor_key = min(payload["state_dict"])
        payload["state_dict"][tensor_key] = payload["state_dict"][tensor_key].clone()
        payload["state_dict"][tensor_key].view(-1)[0] = float("nan")
        torch.save(payload, nonfinite_dir / "codec.pt")

        degenerate_dir = self.tmp / "degenerate_codec_dir"
        degenerate_dir.mkdir()
        (degenerate_dir / "codec.pt").write_bytes((base_run / "codec.pt").read_bytes())
        stats = load_normalization(base_run / "normalization.npz", expected_dim=4)
        np.savez(
            degenerate_dir / "normalization.npz",
            mu=stats.mu,
            s2=np.float64(0.0),
        )

        scenarios = [
            (
                "missing",
                missing_dir,
                str(missing_dir / "codec.pt"),
                "missing codec weights",
            ),
            (
                "nonfinite",
                nonfinite_dir,
                str(nonfinite_dir / "codec.pt"),
                "non-finite codec weights",
            ),
            (
                "degenerate",
                degenerate_dir,
                str(degenerate_dir / "normalization.npz"),
                "degenerate normalization scale",
            ),
        ]
        for name, source_dir, expected_path, expected_message in scenarios:
            with self.subTest(scenario=name):
                output_root = self.tmp / f"fail_outputs_{name}"
                logs_root = self.tmp / f"fail_logs_{name}"
                job_tag = f"fail_{name}"
                code, _, stderr = self._run_main(
                    self._args(
                        output_root=output_root,
                        logs_root=logs_root,
                        job_tag=job_tag,
                        extra=["--load-codec", str(source_dir)],
                    )
                )
                self.assertNotEqual(code, 0)
                run_dir = Layout(output_root).codec_dir("mnist", 4, 0)
                self.assertTrue((run_dir / "manifest.json").is_file())
                manifest = load_manifest(run_dir)
                self.assertEqual(manifest["status"], "failed")
                self.assertEqual(manifest["exit_code"], 1)
                self.assertIn(str(run_dir), manifest["reason"])
                self.assertIn(expected_path, manifest["reason"])
                self.assertIn(expected_message, manifest["reason"])
                self.assertIn(str(run_dir), stderr)
                self.assertIn(expected_path, stderr)
                self.assertIn(expected_message, stderr)
                self.assertIn("status=failed", (run_dir / "walltime.txt").read_text())
                self.assertTrue(verify_run(run_dir)["ok"])
                rows = read_manifest_tsv(logs_root / job_tag / "manifest.tsv")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["status"], "failed")
                self.assertEqual(rows[0]["exit_code"], "1")
                self.assertIn(expected_path, rows[0]["reason"])
                self.assertFalse((output_root / "sphere_correlated").exists())


if __name__ == "__main__":
    unittest.main()
