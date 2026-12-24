"""Tests for IID-inflated flows, group B/C sampling and paired artifacts."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from image_generation.artifacts import (
    Layout,
    load_manifest,
    read_manifest_tsv,
    verify_run,
)
from image_generation.cli import main
from image_generation.codec import (
    AutoencoderConfig,
    compute_normalization,
    encode_images,
    save_codec,
    save_normalization,
    train_autoencoder,
)
from image_generation.common import config_hash, sha256_file
from image_generation.flows import (
    FlowError,
    default_flow_id,
    flow_nll_per_dim,
    iid_val_noise_seed,
    inflate_iid_latents,
    load_flow,
    make_iid_noise,
    train_flow,
)
from image_generation.updates import (
    empirical_mean_squared_perturbation,
    expected_mean_squared_perturbation,
    isotropic_inflation,
)


def _gaussian_latents(
    n: int, *, dim: int = 4, seed: int = 0, scale: float = 1.5
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (scale * rng.normal(size=(n, dim))).astype(np.float32)


class IidFlowIdAndNoiseTest(unittest.TestCase):
    def test_default_flow_id_distinguishes_a_and_b_and_zero_variance(self):
        self.assertEqual(default_flow_id("mnist", 32, 0), "flow_A_mnist_D32_seed0")
        self.assertEqual(
            default_flow_id("mnist", 32, 0, inflation="none"),
            "flow_A_mnist_D32_seed0",
        )
        flow_b = default_flow_id("mnist", 32, 0, inflation="iid", sig2=1e-4)
        self.assertEqual(flow_b, "flow_B_mnist_D32_seed0_iid_sig2_0.0001")
        self.assertNotEqual(flow_b, default_flow_id("mnist", 32, 0))
        self.assertEqual(
            default_flow_id("cifar-10", 128, 2, inflation="iid", sig2=1e-2),
            "flow_B_cifar10_D128_seed2_iid_sig2_0.01",
        )
        # Zero variance is defined to reuse the group-A flow.
        self.assertEqual(
            default_flow_id("mnist", 32, 0, inflation="iid", sig2=0.0),
            "flow_A_mnist_D32_seed0",
        )
        with self.assertRaises(FlowError):
            default_flow_id("mnist", 32, 0, inflation="iid")
        with self.assertRaises(FlowError):
            default_flow_id("mnist", 32, 0, inflation="iid", sig2=-1e-3)
        with self.assertRaises(FlowError):
            default_flow_id("mnist", 32, 0, inflation="iid", sig2=float("nan"))
        with self.assertRaises(FlowError):
            default_flow_id("mnist", 32, 0, inflation="none", sig2=1e-2)
        self.assertEqual(
            default_flow_id("mnist", 32, 0, inflation="nid", sig2=1e-2),
            "flow_D_mnist_D32_seed0_nid_sig2_0.01",
        )
        self.assertEqual(
            default_flow_id("mnist", 32, 0, inflation="nid", sig2=0.0),
            "flow_A_mnist_D32_seed0",
        )

    def test_noise_helpers_are_deterministic_and_match_isotropic_inflation(self):
        n, dim, sig2 = 512, 4, 1e-2
        noise = make_iid_noise(n, dim, noise_seed=7)
        self.assertEqual(noise.shape, (n, dim))
        self.assertEqual(noise.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(noise)))
        np.testing.assert_array_equal(noise, make_iid_noise(n, dim, noise_seed=7))
        self.assertFalse(np.array_equal(noise, make_iid_noise(n, dim, noise_seed=8)))
        latents = _gaussian_latents(n, dim=dim, seed=3)
        inflated = inflate_iid_latents(latents, sig2=sig2, noise_seed=7)
        expected = isotropic_inflation(latents, noise, sig2)
        np.testing.assert_allclose(inflated, expected, rtol=0.0, atol=1e-6)
        self.assertEqual(inflated.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(inflated)))

        perturbation = isotropic_inflation(np.zeros_like(latents), noise, sig2)
        energy = empirical_mean_squared_perturbation(perturbation)
        expected_energy = expected_mean_squared_perturbation(dim, 0, sig2, "iid")
        tolerance = 5.0 * np.sqrt(2.0 * dim / n) * sig2
        self.assertLess(abs(energy - expected_energy), tolerance)
        empirical_variance = float(np.mean(perturbation.astype(np.float64) ** 2))
        self.assertLess(abs(empirical_variance - sig2), 5.0 * np.sqrt(2.0 / n) * sig2)

        self.assertEqual(iid_val_noise_seed(7), 8)
        self.assertNotEqual(iid_val_noise_seed(7), 7)
        with self.assertRaises(FlowError):
            make_iid_noise(0, dim, noise_seed=7)
        with self.assertRaises(FlowError):
            inflate_iid_latents(latents, sig2=0.0, noise_seed=7)
        with self.assertRaises(FlowError):
            inflate_iid_latents(latents, sig2=float("nan"), noise_seed=7)


class IidFlowTrainingTest(unittest.TestCase):
    def test_train_flow_iid_records_statistics_and_is_deterministic(self):
        train_data = _gaussian_latents(128, dim=4, seed=0)
        val_data = _gaussian_latents(32, dim=4, seed=1)
        kwargs = {
            "epochs": 4,
            "batch_size": 16,
            "learning_rate": 5e-3,
            "n_layers": 2,
            "hidden_dim": 8,
            "seed": 2,
            "device": "cpu",
            "inflation": "iid",
            "sig2": 0.01,
            "noise_seed": 11,
            "flow_id": "flow_B_mnist_D4_seed2_iid_sig2_0.01",
        }
        first = train_flow(train_data, val_data, **kwargs)
        meta = first.metadata
        self.assertEqual(meta["inflation"], "iid")
        self.assertEqual(meta["group"], "B")
        self.assertEqual(meta["flow_id"], kwargs["flow_id"])
        self.assertEqual(meta["sig2_ref"], 0.01)
        self.assertEqual(meta["sig2_actual"], 0.01)
        self.assertEqual(meta["actual_directional_variance"], 0.01)
        self.assertEqual(meta["noise_seed"], 11)
        self.assertEqual(meta["noise_train_seed"], 11)
        self.assertEqual(meta["noise_val_seed"], iid_val_noise_seed(11))
        self.assertTrue(meta["noise_applied"])
        self.assertIn("sig2_0.01", meta["target_distribution"])
        expected_energy = expected_mean_squared_perturbation(4, 0, 0.01, "iid")
        self.assertAlmostEqual(
            meta["expected_mean_squared_perturbation"], expected_energy
        )
        self.assertTrue(np.isfinite(meta["empirical_mean_squared_perturbation"]))
        tolerance = 5.0 * np.sqrt(2.0 * 4 / 128) * 0.01
        self.assertLess(
            abs(meta["empirical_mean_squared_perturbation"] - expected_energy),
            tolerance,
        )
        self.assertLess(
            abs(meta["empirical_variance_per_dim"] - 0.01),
            5.0 * np.sqrt(2.0 / 128) * 0.01,
        )
        self.assertTrue(np.isfinite(meta["val_empirical_mean_squared_perturbation"]))
        self.assertAlmostEqual(
            meta["val_expected_mean_squared_perturbation"],
            expected_energy,
        )
        self.assertEqual(len(meta["training_config_hash"]), 16)
        self.assertEqual(meta["training_config_hash"], meta["config_hash"])
        self.assertEqual(
            meta["training_config_hash"], config_hash(meta["training_config"])
        )
        self.assertIn(kwargs["flow_id"], meta["model_id"])
        self.assertIn(meta["weights_hash"][:8], meta["model_id"])
        self.assertEqual(len(first.history), 4)
        for entry in first.history:
            self.assertTrue(np.isfinite(entry["train_nll_per_dim"]))
            self.assertTrue(np.isfinite(entry["val_nll_per_dim"]))

        second = train_flow(train_data, val_data, **kwargs)
        self.assertEqual(first.weights_hash, second.weights_hash)
        self.assertEqual(meta["model_id"], second.metadata["model_id"])
        self.assertEqual(
            meta["empirical_mean_squared_perturbation"],
            second.metadata["empirical_mean_squared_perturbation"],
        )
        other_noise = train_flow(train_data, val_data, **{**kwargs, "noise_seed": 12})
        self.assertEqual(other_noise.metadata["noise_seed"], 12)
        self.assertEqual(other_noise.metadata["noise_train_seed"], 12)
        self.assertNotEqual(first.weights_hash, other_noise.weights_hash)
        other_sigma = train_flow(
            train_data,
            val_data,
            **{
                **kwargs,
                "sig2": 0.001,
                "flow_id": "flow_B_mnist_D4_seed2_iid_sig2_0.001",
            },
        )
        self.assertEqual(other_sigma.metadata["sig2_ref"], 0.001)
        self.assertNotEqual(first.weights_hash, other_sigma.weights_hash)

    def test_train_flow_iid_rejects_bad_parameters_and_keeps_group_a(self):
        train_data = _gaussian_latents(16, dim=4, seed=4)
        val_data = _gaussian_latents(8, dim=4, seed=5)
        base = {
            "epochs": 1,
            "batch_size": 4,
            "n_layers": 2,
            "hidden_dim": 8,
            "seed": 0,
            "device": "cpu",
        }
        with self.assertRaises(FlowError) as raised:
            train_flow(train_data, val_data, inflation="iid", **base)
        self.assertIn("sig2", str(raised.exception))
        for bad_sig2 in (0.0, -1e-3, float("nan"), float("inf")):
            with self.assertRaises(FlowError):
                train_flow(
                    train_data,
                    val_data,
                    inflation="iid",
                    sig2=bad_sig2,
                    **base,
                )
        train_flow(train_data, val_data, inflation="none", **base)
        with self.assertRaises(FlowError) as raised:
            train_flow(train_data, val_data, inflation="none", sig2=0.01, **base)
        self.assertIn("sig2", str(raised.exception))
        with self.assertRaises(FlowError) as raised:
            train_flow(train_data, val_data, inflation="nid", sig2=0.01, **base)
        self.assertIn("tangent_basis", str(raised.exception))

        clean = train_flow(train_data, val_data, inflation="none", **base)
        meta = clean.metadata
        self.assertEqual(meta["inflation"], "none")
        self.assertEqual(meta["group"], "A")
        self.assertEqual(meta["sig2_ref"], 0.0)
        self.assertEqual(meta["sig2_actual"], 0.0)
        self.assertFalse(meta["noise_applied"])
        self.assertEqual(meta["training_config_hash"], meta["config_hash"])
        self.assertEqual(
            meta["training_config_hash"], config_hash(meta["training_config"])
        )
        self.assertIn(meta["weights_hash"][:8], meta["model_id"])
        self.assertEqual(meta["noise_train_seed"], None)
        self.assertEqual(meta["noise_val_seed"], None)


def _run_main(args: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(args)
    return code, stdout.getvalue(), stderr.getvalue()


def _write_fake_codec_artifacts(
    codec_dir: Path,
    *,
    dataset: str = "mnist",
    dim: int = 4,
    seed: int = 0,
) -> dict[str, object]:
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
        "max_samples": {"train": None, "val": None, "test": None},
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
    return {"metadata": result.metadata, "stats": stats}


class FlowCliInflationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.output_root = cls.tmp / "outputs"
        cls.logs_root = cls.tmp / "logs"
        cls.codec_dir = cls.tmp / "codec"
        _write_fake_codec_artifacts(cls.codec_dir, dim=4, seed=0)
        cls.flow_a_id = default_flow_id("mnist", 4, 0)
        cls.args = [
            "train-flow",
            "--dataset",
            "mnist",
            "--latent-dim",
            "4",
            "--seed",
            "0",
            "--epochs",
            "2",
            "--max-steps",
            "2",
            "--batch-size",
            "4",
            "--hidden-dim",
            "8",
            "--n-layers",
            "2",
            "--lr",
            "0.01",
            "--max-train-samples",
            "8",
            "--codec-dir",
            str(cls.codec_dir),
            "--output-root",
            str(cls.output_root),
            "--logs-root",
            str(cls.logs_root),
            "--job-tag",
            "flow_iid_job",
            "--device",
            "cpu",
        ]
        code, _, err = _run_main([*cls.args, "--inflation", "none"])
        if code != 0:
            raise RuntimeError(f"A flow setup failed: {err}")
        cls.flow_a_dir = Layout(cls.output_root).flow_dir("mnist", 4, 0, cls.flow_a_id)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_train_flow_cli_iid_statistics_reuse_and_invalid_args(self):
        flow_b_id = default_flow_id("mnist", 4, 0, inflation="iid", sig2=1e-3)
        self.assertEqual(flow_b_id, "flow_B_mnist_D4_seed0_iid_sig2_0.001")
        code, stdout, stderr = _run_main(
            [
                *self.args,
                "--inflation",
                "iid",
                "--variance",
                "0.001",
                "--noise-seed",
                "5",
            ]
        )
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn(flow_b_id, stdout)
        flow_b_dir = Layout(self.output_root).flow_dir("mnist", 4, 0, flow_b_id)
        self.assertTrue(verify_run(flow_b_dir)["ok"])
        manifest = load_manifest(flow_b_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["group"], "B")
        self.assertEqual(manifest["inflation"], "iid")
        self.assertEqual(manifest["sig2_ref"], 0.001)
        self.assertEqual(manifest["sig2_actual"], 0.001)
        self.assertEqual(manifest["noise_seed"], 5)
        self.assertEqual(manifest["noise_train_seed"], 5)
        self.assertEqual(manifest["noise_val_seed"], 6)
        self.assertIn("model_id", manifest)
        self.assertEqual(len(manifest["training_config_hash"]), 16)
        self.assertIn("sig2_0.001", manifest["target_distribution"])
        self.assertTrue(np.isfinite(manifest["empirical_mean_squared_perturbation"]))
        self.assertGreater(manifest["empirical_mean_squared_perturbation"], 0.0)
        self.assertAlmostEqual(
            manifest["expected_mean_squared_perturbation"], 4 * 0.001
        )
        self.assertTrue(np.isfinite(manifest["empirical_variance_per_dim"]))
        self.assertAlmostEqual(
            manifest["empirical_variance_per_dim"], 0.001, delta=0.01
        )
        self.assertTrue(manifest["checkpoint_reload"]["ok"])

        config_doc = json.loads(
            (flow_b_dir / "config.json").read_text(encoding="utf-8")
        )
        config = config_doc["config"]
        self.assertEqual(config["group"], "B")
        self.assertEqual(config["inflation"], "iid")
        self.assertEqual(config["flow_id"], flow_b_id)
        self.assertEqual(config["sig2_ref"], 0.001)
        self.assertEqual(config["sig2_actual"], 0.001)
        self.assertEqual(config["seeds"]["flow_seed"], 0)
        self.assertEqual(config["seeds"]["val_seed"], 0)
        self.assertEqual(config["seeds"]["validation_seed"], 0)
        self.assertEqual(config["seeds"]["noise_seed"], 5)
        self.assertEqual(config["seeds"]["noise_train_seed"], 5)
        self.assertEqual(config["seeds"]["noise_val_seed"], 6)
        self.assertEqual(config["seeds"]["sample_seed"], 0)
        self.assertEqual(config["seeds"]["eval_seed"], 0)
        self.assertEqual(config_doc["config_hash"], manifest["config_hash"])

        metadata_doc = json.loads(
            (flow_b_dir / "flow_metadata.json").read_text(encoding="utf-8")
        )
        for key in (
            "sig2_ref",
            "sig2_actual",
            "actual_directional_variance",
            "empirical_variance_per_dim",
            "empirical_mean_squared_perturbation",
            "expected_mean_squared_perturbation",
            "noise_seed",
            "noise_train_seed",
            "noise_val_seed",
            "target_distribution",
            "training_config_hash",
            "model_id",
        ):
            self.assertIn(key, metadata_doc)
        self.assertEqual(metadata_doc["model_id"], manifest["model_id"])
        self.assertEqual(
            metadata_doc["training_config_hash"], manifest["training_config_hash"]
        )

        metrics_doc = json.loads(
            (flow_b_dir / "flow_metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metrics_doc["group"], "B")
        self.assertEqual(metrics_doc["inflation"], "iid")
        self.assertEqual(metrics_doc["sig2_ref"], 0.001)
        self.assertEqual(metrics_doc["sig2_actual"], 0.001)
        self.assertTrue(metrics_doc["finite"])
        self.assertTrue(metrics_doc["checkpoint_reload"]["ok"])
        self.assertEqual(
            metrics_doc["training_config_hash"], manifest["training_config_hash"]
        )

        # Verify reloaded NLL matches validation NLL on the same IID val target.
        loaded = load_flow(flow_b_dir, device="cpu")
        val_data = np.load(self.codec_dir / "val_latents_normalized.npy").astype(
            np.float32
        )
        val_inflated = inflate_iid_latents(val_data, sig2=0.001, noise_seed=6)
        reloaded_nll = flow_nll_per_dim(loaded, val_inflated)
        self.assertAlmostEqual(
            reloaded_nll, manifest["best_val_nll_per_dim"], places=12
        )

        rows = read_manifest_tsv(self.logs_root / "flow_iid_job" / "manifest.tsv")
        b_rows = [row for row in rows if row["flow_id"] == flow_b_id]
        self.assertEqual(len(b_rows), 1)
        self.assertEqual(b_rows[0]["group"], "B")
        self.assertEqual(b_rows[0]["inflation"], "iid")
        self.assertAlmostEqual(float(b_rows[0]["sig2_ref"]), 0.001)
        self.assertAlmostEqual(float(b_rows[0]["sig2_actual"]), 0.001)

        # Same variance: skip-existing reuses without retraining.
        b_manifest_before = (flow_b_dir / "manifest.json").read_text(encoding="utf-8")
        b_weights_before = sha256_file(flow_b_dir / "checkpoint_best.pt")
        skip_code, skip_out, skip_err = _run_main(
            [
                *self.args,
                "--inflation",
                "iid",
                "--variance",
                "0.001",
                "--noise-seed",
                "5",
                "--skip-existing",
            ]
        )
        self.assertEqual(skip_code, 0, msg=skip_err)
        self.assertIn("skipping", skip_out)
        self.assertEqual(
            (flow_b_dir / "manifest.json").read_text(encoding="utf-8"),
            b_manifest_before,
        )
        self.assertEqual(
            sha256_file(flow_b_dir / "checkpoint_best.pt"), b_weights_before
        )

        # sigma2=0 always reuses the existing group-A flow and never retrains it.
        a_manifest_before = (self.flow_a_dir / "manifest.json").read_text(
            encoding="utf-8"
        )
        a_weights_path = self.flow_a_dir / "checkpoint_best.pt"
        a_weights_before = sha256_file(a_weights_path)
        a_mtime_before = a_weights_path.stat().st_mtime_ns
        rows_before = len(
            read_manifest_tsv(self.logs_root / "flow_iid_job" / "manifest.tsv")
        )
        zero_code, zero_out, zero_err = _run_main(
            [
                "train-flow",
                "--dataset",
                "mnist",
                "--latent-dim",
                "4",
                "--seed",
                "0",
                "--inflation",
                "iid",
                "--variance",
                "0",
                "--output-root",
                str(self.output_root),
                "--logs-root",
                str(self.logs_root),
                "--job-tag",
                "flow_iid_job",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(zero_code, 0, msg=zero_err)
        self.assertIn("skipping", zero_out)
        self.assertIn("variance 0", zero_out)
        self.assertEqual(
            (self.flow_a_dir / "manifest.json").read_text(encoding="utf-8"),
            a_manifest_before,
        )
        self.assertEqual(sha256_file(a_weights_path), a_weights_before)
        self.assertEqual(a_weights_path.stat().st_mtime_ns, a_mtime_before)
        self.assertEqual(
            len(read_manifest_tsv(self.logs_root / "flow_iid_job" / "manifest.tsv")),
            rows_before,
        )
        flow_root = self.output_root / "flows" / "mnist" / "D_4" / "seed_0"
        self.assertEqual(
            {path.name for path in flow_root.iterdir()},
            {self.flow_a_id, flow_b_id},
        )

        for bad_args, expected in (
            (["--inflation", "iid"], "sig2"),
            (["--inflation", "iid", "--variance", "-1"], "non-negative"),
            (["--inflation", "none", "--variance", "0.01"], "inflation='none'"),
            (["--inflation", "bogus", "--variance", "0.01"], "unsupported"),
        ):
            code, _, stderr = _run_main(
                [
                    "train-flow",
                    "--dataset",
                    "mnist",
                    "--latent-dim",
                    "4",
                    "--seed",
                    "0",
                    "--output-root",
                    str(self.tmp / "bad_outputs"),
                    "--logs-root",
                    str(self.tmp / "bad_logs"),
                    "--job-tag",
                    "bad_flow_job",
                    "--device",
                    "cpu",
                    "--codec-dir",
                    str(self.codec_dir),
                    *bad_args,
                ]
            )
            self.assertNotEqual(code, 0)
            self.assertIn(expected, stderr)


if __name__ == "__main__":
    unittest.main()
