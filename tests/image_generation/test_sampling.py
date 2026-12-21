"""Tests for deterministic base sampling, flow inversion and decoding."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from image_generation.codec import (
    AutoencoderConfig,
    compute_normalization,
    encode_images,
    load_codec,
    save_codec,
    train_autoencoder,
)
from image_generation.flows import CodecArtifacts, FlowError, train_flow
from image_generation.sampling import (
    decode_normalized_latents,
    generate_base_epsilon,
    image_batch_statistics,
    inverse_to_raw_y,
    load_base_batch,
    load_latent_batch,
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
    reconstruct_real_samples,
    sample_images,
    save_base_batch,
    save_image_grid,
    save_latent_batch,
)


def _gaussian_latents(
    n: int, *, dim: int = 4, seed: int = 0, scale: float = 1.5
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (scale * rng.normal(size=(n, dim))).astype(np.float32)


class SamplingFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        train_images = rng.random((12, 1, 28, 28), dtype=np.float32)
        val_images = rng.random((4, 1, 28, 28), dtype=np.float32)
        config = AutoencoderConfig(
            dataset="mnist",
            input_shape=(1, 28, 28),
            latent_dim=4,
            hidden_dims=(8, 4),
        )
        codec_result = train_autoencoder(
            train_images,
            val_images,
            config,
            device="cpu",
            epochs=1,
            batch_size=4,
            learning_rate=1e-2,
            seed=0,
            split_id="unit_split",
        )
        codec_path = Path(cls._tmp.name) / "codec.pt"
        save_codec(codec_path, codec_result.model, codec_result.metadata)
        cls.codec = load_codec(codec_path, device="cpu")
        train_latents = encode_images(codec_result.model, train_images)
        val_latents = encode_images(codec_result.model, val_images)
        test_images = rng.random((3, 1, 28, 28), dtype=np.float32)
        test_latents = encode_images(codec_result.model, test_images)
        cls.normalization = compute_normalization(train_latents, split_id="unit_split")
        cls.artifacts = CodecArtifacts(
            codec_dir=Path(cls._tmp.name),
            codec=cls.codec,
            config=cls.codec.config,
            metadata=dict(cls.codec.metadata),
            codec_json={},
            normalization=cls.normalization,
            splits={"split_id": "unit_split", "split_seed": 1224},
            raw_latents={"val": val_latents, "test": test_latents},
            normalized_latents={
                "val": cls.normalization.normalize(val_latents).astype(np.float32),
                "test": cls.normalization.normalize(test_latents).astype(np.float32),
            },
            ids={
                "val": np.array([12, 13, 14, 15], dtype=np.int64),
                "test": np.array([112, 113, 114], dtype=np.int64),
            },
        )
        cls.valid_images = rng.random((4, 1, 28, 28), dtype=np.float32)
        cls.flow = train_flow(
            _gaussian_latents(48, dim=4, seed=0),
            _gaussian_latents(12, dim=4, seed=1),
            epochs=4,
            batch_size=8,
            learning_rate=5e-3,
            n_layers=2,
            hidden_dim=8,
            seed=0,
            device="cpu",
        ).model

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()


class BaseGaussianTest(unittest.TestCase):
    def test_generate_base_epsilon_is_standard_gaussian_and_deterministic(self):
        first = generate_base_epsilon(2000, 4, sample_seed=11)
        second = generate_base_epsilon(2000, 4, sample_seed=11)
        other = generate_base_epsilon(2000, 4, sample_seed=12)
        self.assertEqual(first.shape, (2000, 4))
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(first)))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other))
        self.assertLess(abs(float(first.mean())), 0.1)
        self.assertLess(abs(float(first.std()) - 1.0), 0.1)
        self.assertTrue(np.all(np.abs(first.mean(axis=0)) < 0.15))
        self.assertTrue(np.all(np.abs(first.std(axis=0) - 1.0) < 0.15))
        with self.assertRaises(FlowError):
            generate_base_epsilon(0, 4, sample_seed=0)
        with self.assertRaises(FlowError):
            generate_base_epsilon(4, 0, sample_seed=0)


class InverseAndDecodeTest(SamplingFixture):
    def test_inverse_to_raw_y_matches_model_and_rejects_bad_input(self):
        epsilon = generate_base_epsilon(5, 4, sample_seed=3)
        raw_y = inverse_to_raw_y(self.flow, epsilon, batch_size=2, context="unit")
        with torch.no_grad():
            expected, _ = self.flow.inverse(torch.from_numpy(epsilon))
        np.testing.assert_allclose(
            raw_y, expected.detach().numpy(), rtol=0.0, atol=1e-6
        )
        self.assertEqual(raw_y.shape, (5, 4))
        self.assertTrue(np.all(np.isfinite(raw_y)))
        np.testing.assert_array_equal(
            raw_y, inverse_to_raw_y(self.flow, epsilon, batch_size=2, context="unit")
        )
        bad = epsilon.copy()
        bad[0, 1] = np.nan
        with self.assertRaises(FlowError) as raised:
            inverse_to_raw_y(self.flow, bad, context="bad inverse")
        self.assertIn("non-finite", str(raised.exception))
        self.assertIn("bad inverse", str(raised.exception))
        with self.assertRaises(FlowError):
            inverse_to_raw_y(self.flow, epsilon[:, :3], context="wrong dim")

    def test_decode_normalized_latents_restores_scale_and_decodes(self):
        y = _gaussian_latents(4, dim=4, seed=7)
        images = decode_normalized_latents(
            self.codec, self.normalization, y, context="unit decode"
        )
        restored = self.normalization.denormalize(y)
        expected = self.codec.decode(restored)
        self.assertEqual(images.shape, (4, 1, 28, 28))
        self.assertEqual(images.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(images)))
        np.testing.assert_allclose(images, expected, rtol=0.0, atol=1e-6)

        bad = y.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(FlowError) as raised:
            decode_normalized_latents(
                self.codec, self.normalization, bad, context="bad decode"
            )
        self.assertIn("non-finite", str(raised.exception))
        with self.assertRaises(FlowError):
            decode_normalized_latents(
                self.codec, self.normalization, y[:, :3], context="wrong dim"
            )


class SampleImagesTest(SamplingFixture):
    def test_sample_images_pipeline_is_deterministic_and_finite(self):
        epsilon = generate_base_epsilon(5, 4, sample_seed=9)
        result = sample_images(
            self.flow,
            self.codec,
            self.normalization,
            epsilon,
            batch_size=2,
            context="unit sample",
        )
        np.testing.assert_array_equal(result.epsilon, epsilon)
        self.assertEqual(result.raw_y.shape, (5, 4))
        self.assertEqual(result.y.shape, (5, 4))
        np.testing.assert_array_equal(result.y, result.raw_y)
        np.testing.assert_allclose(
            result.restored_latents,
            self.normalization.denormalize(result.raw_y),
            rtol=0.0,
            atol=1e-6,
        )
        expected_images = self.codec.decode(
            self.normalization.denormalize(result.raw_y)
        )
        self.assertEqual(result.images.shape, (5, 1, 28, 28))
        self.assertTrue(np.all(np.isfinite(result.images)))
        np.testing.assert_allclose(result.images, expected_images, rtol=0.0, atol=1e-6)
        for key in ("inverse_s", "update_s", "denormalize_s", "decode_s"):
            self.assertIn(key, result.timings)
            self.assertGreaterEqual(result.timings[key], 0.0)

        repeat = sample_images(
            self.flow,
            self.codec,
            self.normalization,
            epsilon,
            batch_size=2,
            context="unit sample",
        )
        np.testing.assert_array_equal(repeat.raw_y, result.raw_y)
        np.testing.assert_array_equal(repeat.images, result.images)

    def test_sample_images_reuses_raw_y_cache_and_transform_hook(self):
        epsilon = generate_base_epsilon(5, 4, sample_seed=9)
        first = sample_images(self.flow, self.codec, self.normalization, epsilon)
        cached = sample_images(
            self.flow,
            self.codec,
            self.normalization,
            raw_y=first.raw_y,
            context="cached raw y",
        )
        np.testing.assert_array_equal(cached.raw_y, first.raw_y)
        np.testing.assert_array_equal(cached.y, first.raw_y)
        np.testing.assert_array_equal(cached.images, first.images)
        self.assertEqual(cached.timings["inverse_s"], 0.0)

        updated = sample_images(
            self.flow,
            self.codec,
            self.normalization,
            raw_y=first.raw_y,
            transform_y=lambda y: y + 0.25,
            context="hooked update",
        )
        np.testing.assert_array_equal(updated.raw_y, first.raw_y)
        np.testing.assert_allclose(updated.y, first.raw_y + 0.25, atol=1e-6)
        self.assertFalse(np.allclose(updated.images, first.images))

        with self.assertRaises(FlowError) as raised:
            sample_images(
                self.flow,
                self.codec,
                self.normalization,
                raw_y=first.raw_y,
                transform_y=lambda y: y * np.nan,
                context="bad update",
            )
        self.assertIn("non-finite", str(raised.exception))
        with self.assertRaises(FlowError):
            sample_images(
                self.flow,
                self.codec,
                self.normalization,
                context="missing inputs",
            )
        with self.assertRaises(FlowError):
            sample_images(
                self.flow,
                self.codec,
                self.normalization,
                generate_base_epsilon(5, 3, sample_seed=1),
                context="wrong dim",
            )


class ArtifactHelpersTest(SamplingFixture):
    def test_image_grid_png_layout_and_validation(self):
        from PIL import Image

        images = np.zeros((3, 1, 4, 4), dtype=np.float32)
        images[1] = 0.5
        images[2] = 1.0
        with tempfile.TemporaryDirectory() as tmp:
            path = save_image_grid(
                images,
                Path(tmp) / "grid.png",
                max_images=3,
                columns=2,
                pixel_scale=1,
                gap=0,
                context="unit grid",
            )
            self.assertTrue(path.is_file())
            with Image.open(path) as image:
                self.assertEqual(image.size, (8, 8))
                self.assertEqual(image.mode, "L")
                pixels = np.asarray(image)
            self.assertEqual(int(pixels[0, 0]), 0)
            self.assertEqual(int(pixels[0, 4]), 128)
            self.assertEqual(int(pixels[4, 0]), 255)

            rgb = np.zeros((1, 3, 2, 2), dtype=np.float32)
            rgb[0, 0] = 0.25
            rgb[0, 1] = 0.75
            rgb[0, 2] = 1.0
            rgb_path = save_image_grid(
                rgb,
                Path(tmp) / "rgb.png",
                max_images=1,
                columns=1,
                pixel_scale=2,
                gap=1,
                context="unit rgb grid",
            )
            with Image.open(rgb_path) as image:
                self.assertEqual(image.size, (4, 4))
                self.assertEqual(image.mode, "RGB")
                pixel = tuple(int(v) for v in np.asarray(image)[0, 0])
            self.assertEqual(pixel, (64, 191, 255))

            bad = images.copy()
            bad[0, 0, 0, 0] = np.nan
            with self.assertRaises(FlowError) as raised:
                save_image_grid(
                    bad,
                    Path(tmp) / "bad.png",
                    context="bad grid input",
                )
            self.assertIn("non-finite", str(raised.exception))
            self.assertIn("bad grid input", str(raised.exception))
            with self.assertRaises(FlowError):
                save_image_grid(images[:0], Path(tmp) / "empty.png")

    def test_base_batch_and_latent_cache_roundtrip_and_validation(self):
        epsilon = generate_base_epsilon(4, 4, sample_seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "base.npy"
            saved = save_base_batch(base_path, epsilon)
            self.assertEqual(saved, base_path)
            np.testing.assert_array_equal(
                load_base_batch(base_path, expected_dim=4, expected_n_samples=4),
                epsilon,
            )
            raw_y = _gaussian_latents(3, dim=4, seed=8)
            raw_path = Path(tmp) / "raw_y.npy"
            save_latent_batch(raw_path, raw_y, role="raw_y")
            np.testing.assert_array_equal(
                load_latent_batch(
                    raw_path,
                    role="raw_y",
                    expected_dim=4,
                    expected_n_samples=3,
                ),
                raw_y,
            )
            with self.assertRaises(FlowError) as raised:
                load_base_batch(Path(tmp) / "absent.npy")
            self.assertIn("missing base_epsilon file", str(raised.exception))
            with self.assertRaises(FlowError) as raised:
                load_base_batch(base_path, expected_dim=8, expected_n_samples=4)
            self.assertIn("dimension mismatch", str(raised.exception))
            with self.assertRaises(FlowError):
                load_base_batch(base_path, expected_dim=4, expected_n_samples=9)
            bad = epsilon.copy()
            bad[0, 0] = np.inf
            with self.assertRaises(FlowError) as raised:
                save_base_batch(Path(tmp) / "bad.npy", bad)
            self.assertIn("non-finite", str(raised.exception))
            self.assertFalse((Path(tmp) / "bad.npy").exists())

        self.assertEqual(make_base_batch_id(4, 5, 7), "base_D4_seed7_n5")
        self.assertEqual(
            make_y_batch_id("flow_A_mnist_D4_seed0", "base_D4_seed7_n5"),
            "y_flow_A_mnist_D4_seed0_base_D4_seed7_n5",
        )
        self.assertEqual(make_sample_artifact_id("A", "val"), "group_A_split_val")
        self.assertEqual(
            make_sample_artifact_id("C", "test", alpha=0.5),
            "group_C_split_test_alpha_0.5",
        )
        self.assertEqual(
            make_sample_artifact_id("E", "val", alpha=0.0),
            "group_E_split_val_alpha_0",
        )

    def test_image_statistics_and_real_reconstruction(self):
        stats = image_batch_statistics(self.valid_images, context="unit images")
        self.assertEqual(stats["n_samples"], 4)
        self.assertEqual(stats["shape"], [4, 1, 28, 28])
        self.assertTrue(stats["finite"])
        self.assertGreaterEqual(stats["min"], 0.0)
        self.assertLessEqual(stats["max"], 1.0)

        bad = self.valid_images.copy()
        bad[0, 0, 0, 0] = np.inf
        with self.assertRaises(FlowError) as raised:
            image_batch_statistics(bad, context="bad stats")
        self.assertIn("non-finite", str(raised.exception))
        with self.assertRaises(FlowError):
            image_batch_statistics(self.valid_images[0], context="not 4d")

        images, sample_ids = reconstruct_real_samples(
            self.artifacts, "val", n_samples=2, context="unit reconstruction"
        )
        self.assertEqual(images.shape, (2, 1, 28, 28))
        self.assertTrue(np.all(np.isfinite(images)))
        self.assertEqual(sample_ids.tolist(), [12, 13])
        expected = self.codec.decode(self.artifacts.raw_latents["val"][:2])
        np.testing.assert_allclose(images, expected, rtol=0.0, atol=1e-6)

        clamped, clamped_ids = reconstruct_real_samples(
            self.artifacts, "test", n_samples=99
        )
        self.assertEqual(clamped.shape, (3, 1, 28, 28))
        self.assertEqual(clamped_ids.tolist(), [112, 113, 114])
        with self.assertRaises(FlowError):
            reconstruct_real_samples(self.artifacts, "missing", n_samples=1)
        with self.assertRaises(FlowError):
            reconstruct_real_samples(self.artifacts, "val", n_samples=0)


if __name__ == "__main__":
    unittest.main()
