"""Tests for the latent-space RealNVP flow training wrapper."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from image_generation.codec import (
    AutoencoderConfig,
    compute_normalization,
    encode_images,
    save_codec,
    save_normalization,
    train_autoencoder,
)
from image_generation.flows import (
    FlowError,
    default_flow_id,
    flow_nll_per_dim,
    flow_score,
    load_codec_artifacts,
    load_flow,
    save_flow_checkpoint,
    train_flow,
)
from image_generation.realnvp import RealNVP


def _gaussian_latents(
    n: int, *, dim: int = 4, seed: int = 0, scale: float = 1.5
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (scale * rng.normal(size=(n, dim))).astype(np.float32)


def _write_fake_codec_artifacts(
    codec_dir: Path,
    *,
    dataset: str = "mnist",
    dim: int = 4,
    seed: int = 0,
) -> dict[str, object]:
    """Create a complete frozen-codec directory using the public codec API."""
    rng = np.random.default_rng(seed)
    train_images = rng.random((12, 1, 28, 28), dtype=np.float32)
    val_images = rng.random((4, 1, 28, 28), dtype=np.float32)
    test_images = rng.random((5, 1, 28, 28), dtype=np.float32)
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
        "train": np.arange(12, dtype=np.int64),
        "val": np.arange(12, 16, dtype=np.int64),
        "test": np.arange(112, 117, dtype=np.int64),
    }
    splits = {
        "dataset": dataset,
        "split_id": "unit_split",
        "split_seed": 1224,
        "val_fraction": 0.1,
        "counts": {"train": 12, "val": 4, "test": 5},
        "splits": {
            name: {"count": len(latents[name]), "ids": ids[name].tolist()}
            for name in ("train", "val", "test")
        },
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
        "splits": splits,
    }


class CodecArtifactsTest(unittest.TestCase):
    def test_load_codec_artifacts_validates_and_exposes_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            codec_dir = Path(tmp) / "codec"
            expected = _write_fake_codec_artifacts(codec_dir, seed=4)
            artifacts = load_codec_artifacts(
                codec_dir, expected_dim=4, expected_dataset="mnist"
            )
            self.assertEqual(artifacts.codec_dir, codec_dir)
            self.assertEqual(artifacts.dataset, "mnist")
            self.assertEqual(artifacts.latent_dim, 4)
            self.assertEqual(artifacts.split_id, "unit_split")
            self.assertEqual(artifacts.split_seed, 1224)
            self.assertEqual(artifacts.ae_seed, 4)
            self.assertEqual(artifacts.codec_id, expected["metadata"]["model_id"])
            self.assertEqual(
                artifacts.weights_hash, expected["metadata"]["weights_hash"]
            )
            self.assertEqual(
                artifacts.normalization_id,
                expected["stats"].normalization_id,
            )
            self.assertEqual(artifacts.input_shape, (1, 28, 28))
            self.assertEqual(artifacts.normalized_latents["train"].shape, (12, 4))
            self.assertEqual(artifacts.raw_latents["test"].shape, (5, 4))
            self.assertEqual(artifacts.ids["test"].tolist(), [112, 113, 114, 115, 116])
            self.assertTrue(np.all(np.isfinite(artifacts.normalized_latents["train"])))
            np.testing.assert_allclose(
                artifacts.normalized_latents["train"],
                expected["stats"]
                .normalize(expected["latents"]["train"])
                .astype(np.float32),
                rtol=0.0,
                atol=1e-5,
            )
            with self.assertRaises(FlowError) as raised:
                load_codec_artifacts(codec_dir, expected_dim=8)
            self.assertIn("latent_dim mismatch", str(raised.exception))
            with self.assertRaises(FlowError) as raised:
                load_codec_artifacts(codec_dir, expected_dataset="cifar10")
            self.assertIn("dataset mismatch", str(raised.exception))

    def test_load_codec_artifacts_reports_missing_corrupt_and_mismatched_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "absent"
            with self.assertRaises(FlowError) as raised:
                load_codec_artifacts(missing_dir)
            self.assertIn(str(missing_dir), str(raised.exception))
            self.assertIn("missing codec directory", str(raised.exception))

            codec_dir = Path(tmp) / "codec"
            _write_fake_codec_artifacts(codec_dir, seed=5)
            target = codec_dir / "train_latents_normalized.npy"
            normalized = np.load(target)
            normalized[0, 0] = np.nan
            np.save(target, normalized)
            with self.assertRaises(FlowError) as raised:
                load_codec_artifacts(codec_dir)
            message = str(raised.exception)
            self.assertIn("non-finite", message)
            self.assertIn(str(target), message)

            _write_fake_codec_artifacts(codec_dir, seed=5)
            splits_path = codec_dir / "splits.json"
            splits = json.loads(splits_path.read_text(encoding="utf-8"))
            splits["splits"]["val"]["count"] = 99
            splits_path.write_text(json.dumps(splits), encoding="utf-8")
            with self.assertRaises(FlowError) as raised:
                load_codec_artifacts(codec_dir)
            self.assertIn("split count mismatch", str(raised.exception))
            self.assertIn(str(splits_path), str(raised.exception))

            _write_fake_codec_artifacts(codec_dir, seed=5)
            codec_json = codec_dir / "codec.json"
            payload = json.loads(codec_json.read_text(encoding="utf-8"))
            payload["model_id"] = "codec_tampered"
            codec_json.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(FlowError) as raised:
                load_codec_artifacts(codec_dir)
            self.assertIn("codec metadata id mismatch", str(raised.exception))
            self.assertIn(str(codec_json), str(raised.exception))

            (codec_dir / "test_ids.npy").unlink()
            with self.assertRaises(FlowError) as raised:
                load_codec_artifacts(codec_dir)
            self.assertIn("missing codec artifact", str(raised.exception))
            self.assertIn(str(codec_dir / "test_ids.npy"), str(raised.exception))


class FlowTrainingTest(unittest.TestCase):
    def test_train_flow_records_finite_curve_and_selects_best_val_checkpoint(self):
        train_data = _gaussian_latents(128, dim=4, seed=0)
        val_data = _gaussian_latents(32, dim=4, seed=1, scale=1.6)
        result = train_flow(
            train_data,
            val_data,
            epochs=20,
            batch_size=16,
            learning_rate=5e-3,
            n_layers=2,
            hidden_dim=8,
            seed=0,
            device="cpu",
        )
        self.assertEqual(result.model.dim, 4)
        self.assertEqual(result.model.n_layers, 2)
        self.assertEqual(result.model.hidden_dim, 8)
        self.assertEqual(len(result.history), 20)
        self.assertGreaterEqual(result.train_seconds, 0.0)
        self.assertGreater(result.metadata["n_params"], 0)
        self.assertEqual(len(result.metadata["weights_hash"]), 64)
        self.assertEqual(result.metadata["best_epoch"], result.best_epoch)
        self.assertAlmostEqual(
            result.metadata["best_val_nll_per_dim"],
            result.best_val_nll_per_dim,
            places=12,
        )
        self.assertIn("architecture", result.metadata)
        self.assertEqual(result.metadata["inflation"], "none")
        for entry in result.history:
            self.assertTrue(np.isfinite(entry["train_nll_per_dim"]))
            self.assertTrue(np.isfinite(entry["val_nll_per_dim"]))
            self.assertGreaterEqual(entry["epoch_seconds"], 0.0)
            self.assertGreaterEqual(entry["steps"], 1)
        first_val = result.history[0]["val_nll_per_dim"]
        best_val = min(entry["val_nll_per_dim"] for entry in result.history)
        self.assertAlmostEqual(best_val, result.best_val_nll_per_dim, places=12)
        self.assertLessEqual(result.best_val_nll_per_dim, first_val)
        self.assertLess(result.best_val_nll_per_dim, first_val)
        first_train = result.history[0]["train_nll_per_dim"]
        last_train = result.history[-1]["train_nll_per_dim"]
        self.assertTrue(np.isfinite(first_train) and np.isfinite(last_train))
        self.assertLess(last_train, first_train)

    def test_train_flow_is_deterministic_and_supports_max_steps(self):
        train_data = _gaussian_latents(64, dim=4, seed=2)
        val_data = _gaussian_latents(16, dim=4, seed=3)
        kwargs = {
            "epochs": 5,
            "batch_size": 8,
            "learning_rate": 5e-3,
            "n_layers": 2,
            "hidden_dim": 8,
            "seed": 7,
            "device": "cpu",
        }
        first = train_flow(train_data, val_data, **kwargs)
        second = train_flow(train_data, val_data, **kwargs)
        self.assertEqual(
            first.metadata["weights_hash"], second.metadata["weights_hash"]
        )
        self.assertEqual(first.best_epoch, second.best_epoch)
        self.assertEqual(
            [entry["val_nll_per_dim"] for entry in first.history],
            [entry["val_nll_per_dim"] for entry in second.history],
        )
        other = train_flow(train_data, val_data, **{**kwargs, "seed": 8})
        self.assertNotEqual(
            first.metadata["weights_hash"], other.metadata["weights_hash"]
        )

        limited = train_flow(
            train_data,
            val_data,
            epochs=10,
            max_steps=3,
            batch_size=8,
            learning_rate=5e-3,
            n_layers=2,
            hidden_dim=8,
            seed=7,
            device="cpu",
        )
        self.assertEqual(limited.steps, 3)
        self.assertEqual(limited.metadata["steps"], 3)
        self.assertEqual(len(limited.history), 1)
        self.assertEqual(limited.history[0]["steps"], 3)

    def test_train_flow_rejects_nonfinite_invalid_and_unsupported_inputs(self):
        train_data = _gaussian_latents(16, dim=4, seed=4)
        val_data = _gaussian_latents(8, dim=4, seed=5)
        bad_train = train_data.copy()
        bad_train[0, 0] = np.nan
        with self.assertRaises(FlowError) as raised:
            train_flow(bad_train, val_data, epochs=1, batch_size=4, device="cpu")
        self.assertIn("non-finite", str(raised.exception))
        self.assertIn("train_data", str(raised.exception))

        bad_val = val_data.copy()
        bad_val[0, 0] = np.inf
        with self.assertRaises(FlowError) as raised:
            train_flow(train_data, bad_val, epochs=1, batch_size=4, device="cpu")
        self.assertIn("non-finite", str(raised.exception))
        self.assertIn("val_data", str(raised.exception))

        with self.assertRaises(FlowError):
            train_flow(
                train_data,
                val_data,
                dim=3,
                epochs=1,
                batch_size=4,
                device="cpu",
            )
        with self.assertRaises(FlowError):
            train_flow(train_data[:0], val_data, epochs=1, batch_size=4, device="cpu")
        with self.assertRaises(FlowError) as raised:
            train_flow(
                train_data,
                val_data,
                epochs=1,
                batch_size=4,
                device="cpu",
                inflation="iid",
            )
        self.assertIn("sig2", str(raised.exception))
        with self.assertRaises(FlowError) as raised:
            train_flow(
                train_data,
                val_data,
                epochs=1,
                batch_size=4,
                device="cpu",
                inflation="nid",
                sig2=1e-3,
            )
        self.assertIn("tangent_basis", str(raised.exception))
        with self.assertRaises(FlowError):
            train_flow(
                train_data,
                val_data,
                epochs=0,
                batch_size=4,
                device="cpu",
            )
        with self.assertRaises(FlowError):
            train_flow(
                train_data,
                val_data,
                epochs=1,
                batch_size=4,
                learning_rate=float("nan"),
                device="cpu",
            )
        huge = np.full((8, 4), 1e38, dtype=np.float32)
        with self.assertRaises(FlowError) as raised:
            train_flow(
                huge,
                huge,
                epochs=1,
                batch_size=4,
                n_layers=2,
                hidden_dim=8,
                seed=0,
                device="cpu",
            )
        self.assertIn("non-finite", str(raised.exception))


class FlowEvaluationAndCheckpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_data = _gaussian_latents(96, dim=4, seed=10)
        cls.val_data = _gaussian_latents(24, dim=4, seed=11)
        cls.result = train_flow(
            cls.train_data,
            cls.val_data,
            epochs=6,
            batch_size=16,
            learning_rate=5e-3,
            n_layers=2,
            hidden_dim=8,
            seed=3,
            device="cpu",
        )

    def test_flow_nll_per_dim_matches_direct_log_prob(self):
        data = self.val_data[:12]
        model = self.result.model
        with torch.no_grad():
            expected = float(
                -model.log_prob(torch.from_numpy(data)).mean().item() / model.dim
            )
        actual = flow_nll_per_dim(model, data, batch_size=5, context="direct check")
        self.assertAlmostEqual(actual, expected, places=6)
        self.assertTrue(np.isfinite(actual))
        with tempfile.TemporaryDirectory() as tmp:
            path = save_flow_checkpoint(
                Path(tmp) / "checkpoint_best.pt",
                model,
                self.result.metadata,
            )
            loaded = load_flow(path)
        self.assertAlmostEqual(
            flow_nll_per_dim(loaded, data, batch_size=5, context="loaded check"),
            actual,
            places=12,
        )
        single = flow_nll_per_dim(model, data[0], context="single sample")
        self.assertTrue(np.isfinite(single))

        bad = data.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(FlowError) as raised:
            flow_nll_per_dim(model, bad, context="bad nll input")
        self.assertIn("non-finite", str(raised.exception))
        self.assertIn("bad nll input", str(raised.exception))
        with self.assertRaises(FlowError):
            flow_nll_per_dim(model, _gaussian_latents(4, dim=3), context="dim")

    def test_flow_score_matches_model_score_and_rejects_nonfinite(self):
        data = self.val_data[:6]
        model = self.result.model
        expected = model.score(torch.from_numpy(data)).detach().numpy()
        actual = flow_score(model, data, batch_size=2, context="score check")
        self.assertEqual(actual.shape, data.shape)
        self.assertTrue(np.all(np.isfinite(actual)))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-6)

        single = flow_score(model, data[0], context="score single")
        self.assertEqual(single.shape, (model.dim,))
        self.assertTrue(np.all(np.isfinite(single)))
        np.testing.assert_allclose(single, expected[0], rtol=0.0, atol=1e-6)

        bad = data.copy()
        bad[1, 2] = np.inf
        with self.assertRaises(FlowError) as raised:
            flow_score(model, bad, context="bad score input")
        self.assertIn("non-finite", str(raised.exception))

        broken = RealNVP(dim=4, n_layers=2, hidden_dim=8, seed=1)
        with torch.no_grad():
            for parameter in broken.parameters():
                parameter.fill_(float("nan"))
        with self.assertRaises(FlowError):
            flow_nll_per_dim(broken, data, context="broken weights nll")
        with self.assertRaises(FlowError):
            flow_score(broken, data, context="broken weights score")

    def test_checkpoint_save_load_reproduces_outputs_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = save_flow_checkpoint(
                directory / "checkpoint_best.pt",
                self.result.model,
                {
                    **self.result.metadata,
                    "flow_id": "flow_test_A",
                    "dataset": "mnist",
                    "custom_lineage": {"codec_id": "codec_x"},
                },
            )
            loaded = load_flow(path)
            loaded_from_dir = load_flow(directory)
            self.assertEqual(loaded.config, self.result.model.config)
            self.assertEqual(loaded.weights_hash, self.result.metadata["weights_hash"])
            self.assertEqual(loaded.weights_path, path)
            self.assertEqual(loaded.flow_id, "flow_test_A")
            self.assertEqual(loaded.metadata["dataset"], "mnist")
            self.assertEqual(loaded.metadata["custom_lineage"], {"codec_id": "codec_x"})
            self.assertEqual(loaded_from_dir.weights_hash, loaded.weights_hash)
            self.assertEqual(
                loaded.metadata["n_params"], self.result.metadata["n_params"]
            )
            batch = self.val_data[:8]
            z_a, logdet_a = self.result.model.forward(batch)
            z_b, logdet_b = loaded.model.forward(batch)
            self.assertTrue(torch.equal(z_a, z_b))
            self.assertTrue(torch.equal(logdet_a, logdet_b))
            self.assertTrue(
                np.array_equal(
                    flow_score(self.result.model, batch),
                    flow_score(loaded, batch),
                )
            )
            self.assertTrue(
                np.array_equal(
                    self.result.model.sample(5, seed=17).detach().numpy(),
                    loaded.model.sample(5, seed=17).detach().numpy(),
                )
            )

    def test_checkpoint_failures_are_localized(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            good_path = save_flow_checkpoint(
                directory / "checkpoint_best.pt",
                self.result.model,
                self.result.metadata,
            )
            payload = torch.load(good_path, map_location="cpu", weights_only=True)
            tensor_key = min(payload["state_dict"])
            corrupt = torch.load(good_path, map_location="cpu", weights_only=True)
            corrupt["state_dict"][tensor_key] = corrupt["state_dict"][
                tensor_key
            ].clone()
            corrupt["state_dict"][tensor_key].view(-1)[0] = float("nan")
            bad_path = directory / "nonfinite.pt"
            torch.save(corrupt, bad_path)
            with self.assertRaises(FlowError) as raised:
                load_flow(bad_path)
            message = str(raised.exception)
            self.assertIn(str(bad_path), message)
            self.assertIn("non-finite flow weights", message)
            self.assertIn(tensor_key, message)

            tampered = torch.load(good_path, map_location="cpu", weights_only=True)
            tampered["state_dict"][tensor_key] = (
                tampered["state_dict"][tensor_key] + 1.0
            )
            tampered_path = directory / "tampered.pt"
            torch.save(tampered, tampered_path)
            with self.assertRaises(FlowError) as raised:
                load_flow(tampered_path)
            self.assertIn(str(tampered_path), str(raised.exception))
            self.assertIn("hash mismatch", str(raised.exception))

            missing = directory / "missing.pt"
            with self.assertRaises(FlowError) as raised:
                load_flow(missing)
            self.assertIn(str(missing), str(raised.exception))
            self.assertIn("missing flow checkpoint", str(raised.exception))

            with torch.no_grad():
                next(self.result.model.parameters()).view(-1)[0] = float("nan")
            refused = directory / "refused.pt"
            with self.assertRaises(FlowError) as raised:
                save_flow_checkpoint(refused, self.result.model, None)
            self.assertIn(str(refused), str(raised.exception))
            self.assertIn("non-finite flow weights", str(raised.exception))
            self.assertFalse(refused.exists())

            # Restore the shared model for later tests.
            self.result.model.load_state_dict(
                torch.load(good_path, map_location="cpu", weights_only=True)[
                    "state_dict"
                ]
            )

    def test_default_flow_id_is_readable_and_scoped(self):
        self.assertEqual(default_flow_id("mnist", 32, 0), "flow_A_mnist_D32_seed0")
        self.assertEqual(
            default_flow_id("cifar-10", 128, 2),
            "flow_A_cifar10_D128_seed2",
        )
        self.assertEqual(
            default_flow_id("mnist", 32, 0, inflation="nid", sig2=1e-2),
            "flow_D_mnist_D32_seed0_nid_sig2_0.01",
        )
        with self.assertRaises(FlowError):
            default_flow_id("mnist", 32, 0, inflation="nid")


if __name__ == "__main__":
    unittest.main()
