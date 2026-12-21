"""End-to-end CLI tests for train-flow and sample commands."""

from __future__ import annotations

import io
import json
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
from image_generation.flows import (
    load_codec_artifacts,
    load_flow,
)
from image_generation.sampling import (
    generate_base_epsilon,
    inverse_to_raw_y,
    load_base_batch,
    load_latent_batch,
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
)


def _run_main(args: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(args)
    return code, stdout.getvalue(), stderr.getvalue()


def _write_idx_images(path: Path, images: np.ndarray) -> None:
    n, rows, cols = images.shape
    header = struct.pack(">IIII", 0x00000803, n, rows, cols)
    path.write_bytes(header + np.ascontiguousarray(images, dtype=np.uint8).tobytes())


def _write_idx_labels(path: Path, labels: np.ndarray) -> None:
    n = len(labels)
    header = struct.pack(">II", 0x00000801, n)
    path.write_bytes(header + np.ascontiguousarray(labels, dtype=np.uint8).tobytes())


def _write_synthetic_mnist(
    data_root: Path,
    *,
    n_train: int = 40,
    n_test: int = 10,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    raw = data_root / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    _write_idx_images(
        raw / "train-images-idx3-ubyte",
        rng.integers(0, 256, size=(n_train, 28, 28), dtype=np.uint8),
    )
    _write_idx_labels(
        raw / "train-labels-idx1-ubyte",
        np.arange(n_train, dtype=np.uint8) % 10,
    )
    _write_idx_images(
        raw / "t10k-images-idx3-ubyte",
        rng.integers(0, 256, size=(n_test, 28, 28), dtype=np.uint8),
    )
    _write_idx_labels(
        raw / "t10k-labels-idx1-ubyte",
        np.arange(n_test, dtype=np.uint8) % 10,
    )


class FlowSampleCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data_root = cls.tmp / "data"
        _write_synthetic_mnist(cls.data_root)
        cls.base_out = cls.tmp / "base_outputs"
        cls.base_logs = cls.tmp / "base_logs"
        codec_code, _, codec_err = _run_main(
            [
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
                str(cls.data_root),
                "--output-root",
                str(cls.base_out),
                "--logs-root",
                str(cls.base_logs),
                "--job-tag",
                "codec_job",
                "--device",
                "cpu",
            ]
        )
        if codec_code != 0:
            raise RuntimeError(f"codec setup failed: {codec_err}")
        cls.codec_dir = Layout(cls.base_out).codec_dir("mnist", 4, 0)
        cls.flow_id = "flow_A_mnist_D4_seed0"
        flow_code, _, flow_err = _run_main(
            [
                "train-flow",
                "--dataset",
                "mnist",
                "--latent-dim",
                "4",
                "--seed",
                "0",
                "--inflation",
                "none",
                "--epochs",
                "2",
                "--max-steps",
                "3",
                "--batch-size",
                "8",
                "--hidden-dim",
                "8",
                "--n-layers",
                "2",
                "--lr",
                "0.01",
                "--max-train-samples",
                "10",
                "--output-root",
                str(cls.base_out),
                "--logs-root",
                str(cls.base_logs),
                "--job-tag",
                "flow_job",
                "--device",
                "cpu",
            ]
        )
        if flow_code != 0:
            raise RuntimeError(f"flow setup failed: {flow_err}")
        cls.flow_dir = Layout(cls.base_out).flow_dir("mnist", 4, 0, cls.flow_id)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _sample_args(
        self,
        *,
        output_root: Path,
        logs_root: Path,
        job_tag: str,
        extra: list[str] | None = None,
    ) -> list[str]:
        args = [
            "sample",
            "--dataset",
            "mnist",
            "--latent-dim",
            "4",
            "--seed",
            "0",
            "--group",
            "A",
            "--n-samples",
            "4",
            "--sample-seed",
            "3",
            "--split",
            "val",
            "--batch-size",
            "2",
            "--png-max-images",
            "4",
            "--codec-dir",
            str(self.codec_dir),
            "--flow-dir",
            str(self.flow_dir),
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

    def test_flow_cli_artifacts_lineage_timings_and_rerun_policy(self):
        flow_dir = self.flow_dir
        self.assertTrue((flow_dir / "manifest.json").is_file())
        self.assertTrue((flow_dir / "walltime.txt").is_file())
        report = verify_run(flow_dir)
        self.assertTrue(report["ok"], msg=str(report["problems"]))
        for name in (
            "checkpoint_best.pt",
            "flow_metadata.json",
            "training_history.json",
            "flow_metrics.json",
        ):
            self.assertTrue((flow_dir / name).is_file(), msg=f"missing {name}")

        manifest = load_manifest(flow_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["exit_code"], 0)
        self.assertEqual(manifest["stage"], "flow")
        self.assertEqual(manifest["run_id"], self.flow_id)
        self.assertEqual(manifest["dataset"], "mnist")
        self.assertEqual(manifest["D"], 4)
        self.assertEqual(manifest["seed"], 0)
        self.assertEqual(manifest["group"], "A")
        self.assertEqual(manifest["inflation"], "none")
        self.assertEqual(manifest["flow_id"], self.flow_id)
        codec_doc = json.loads(
            (self.codec_dir / "codec.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["codec_id"], codec_doc["model_id"])
        self.assertEqual(manifest["n_train"], 10)
        self.assertEqual(manifest["n_val"], 3)
        self.assertEqual(manifest["steps"], 3)
        self.assertEqual(manifest["best_epoch"], 2)
        self.assertGreater(manifest["n_params"], 0)
        self.assertEqual(len(manifest["flow_weights_hash"]), 64)
        self.assertEqual(manifest["flow_weights_hash"], manifest["weights_hash"])
        self.assertEqual(manifest["codec_weights_hash"], codec_doc["weights_hash"])
        self.assertTrue(np.isfinite(manifest["best_val_nll_per_dim"]))
        for key in ("train_s", "save_s", "reload_check_s", "e2e_s"):
            self.assertIn(key, manifest["timings"])
            self.assertGreaterEqual(manifest["timings"][key], 0.0)

        config_doc = json.loads((flow_dir / "config.json").read_text(encoding="utf-8"))
        config = config_doc["config"]
        self.assertEqual(config_doc["stage"], "flow")
        self.assertEqual(config["dataset"], "mnist")
        self.assertEqual(config["latent_dim"], 4)
        self.assertEqual(config["seed"], 0)
        self.assertEqual(config["inflation"], "none")
        self.assertEqual(config["flow_id"], self.flow_id)
        self.assertEqual(config["codec_id"], codec_doc["model_id"])
        self.assertEqual(config["epochs"], 2)
        self.assertEqual(config["max_steps"], 3)
        self.assertEqual(config["max_train_samples"], 10)
        self.assertEqual(config["hidden_dim"], 8)
        self.assertEqual(config["n_layers"], 2)
        self.assertEqual(config["learning_rate"], 0.01)
        self.assertEqual(config["seeds"]["split_seed"], 1224)
        self.assertEqual(config["seeds"]["ae_seed"], 0)
        self.assertEqual(config["seeds"]["flow_seed"], 0)
        self.assertIn("noise_seed", config["seeds"])
        self.assertIn("sample_seed", config["seeds"])
        self.assertIn("eval_seed", config["seeds"])

        metadata_doc = json.loads(
            (flow_dir / "flow_metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metadata_doc["weights_hash"], manifest["flow_weights_hash"])
        self.assertEqual(metadata_doc["n_params"], manifest["n_params"])
        self.assertEqual(metadata_doc["architecture"]["n_layers"], 2)
        self.assertEqual(metadata_doc["codec_id"], manifest["codec_id"])
        history_doc = json.loads(
            (flow_dir / "training_history.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(history_doc["history"]), 2)
        self.assertEqual(history_doc["best_epoch"], manifest["best_epoch"])
        self.assertEqual(history_doc["steps"], 3)
        self.assertTrue(np.isfinite(history_doc["best_val_nll_per_dim"]))
        for entry in history_doc["history"]:
            self.assertTrue(np.isfinite(entry["train_nll_per_dim"]))
            self.assertTrue(np.isfinite(entry["val_nll_per_dim"]))
        metrics_doc = json.loads(
            (flow_dir / "flow_metrics.json").read_text(encoding="utf-8")
        )
        self.assertTrue(metrics_doc["finite"])
        self.assertTrue(metrics_doc["checkpoint_reload"]["ok"])
        self.assertTrue(metrics_doc["checkpoint_reload"]["weights_hash_match"])
        for key in ("train_s", "save_s", "reload_check_s", "e2e_s"):
            self.assertIn(key, metrics_doc["timings"])
            self.assertGreaterEqual(metrics_doc["timings"][key], 0.0)

        artifacts = load_artifacts(flow_dir)
        roles = {entry["role"] for entry in artifacts["outputs"]}
        for role in (
            "flow_checkpoint",
            "flow_metadata",
            "training_history",
            "flow_metrics",
        ):
            self.assertIn(role, roles)
        rows = read_manifest_tsv(self.base_logs / "flow_job" / "manifest.tsv")
        self.assertEqual(len(rows), 1)
        flow_rows = [row for row in rows if row["stage"] == "flow"]
        self.assertEqual(len(flow_rows), 1)
        row = flow_rows[0]
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["exit_code"], "0")
        self.assertEqual(row["dataset"], "mnist")
        self.assertEqual(row["D"], "4")
        self.assertEqual(row["seed"], "0")
        self.assertEqual(row["group"], "A")
        self.assertEqual(row["inflation"], "none")
        self.assertEqual(row["flow_id"], self.flow_id)
        self.assertEqual(row["codec_id"], manifest["codec_id"])
        self.assertEqual(row["run_id"], self.flow_id)
        self.assertEqual(row["run_dir"], str(flow_dir))

        # skip-existing leaves the completed run and manifest row untouched.
        manifest_before = (flow_dir / "manifest.json").read_text(encoding="utf-8")
        rows_before = len(
            read_manifest_tsv(self.base_logs / "flow_job" / "manifest.tsv")
        )
        skip_code, skip_out, skip_err = _run_main(
            [
                "train-flow",
                "--dataset",
                "mnist",
                "--latent-dim",
                "4",
                "--seed",
                "0",
                "--inflation",
                "none",
                "--epochs",
                "2",
                "--max-steps",
                "3",
                "--batch-size",
                "8",
                "--hidden-dim",
                "8",
                "--n-layers",
                "2",
                "--lr",
                "0.01",
                "--max-train-samples",
                "10",
                "--output-root",
                str(self.base_out),
                "--logs-root",
                str(self.base_logs),
                "--job-tag",
                "flow_job",
                "--device",
                "cpu",
                "--skip-existing",
            ]
        )
        self.assertEqual(skip_code, 0, msg=skip_err)
        self.assertIn("skipping", skip_out)
        self.assertEqual(
            (flow_dir / "manifest.json").read_text(encoding="utf-8"),
            manifest_before,
        )
        self.assertEqual(
            len(read_manifest_tsv(self.base_logs / "flow_job" / "manifest.tsv")),
            rows_before,
        )
        # Plain rerun fails; --force rewrites and appends a new row.  Use a
        # separate output root so the shared base flow stays untouched.
        force_out = self.tmp / "flow_force_outputs"
        force_logs = self.tmp / "flow_force_logs"
        base_force_args = [
            "train-flow",
            "--dataset",
            "mnist",
            "--latent-dim",
            "4",
            "--seed",
            "0",
            "--inflation",
            "none",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--hidden-dim",
            "8",
            "--n-layers",
            "2",
            "--lr",
            "0.01",
            "--codec-dir",
            str(self.codec_dir),
            "--output-root",
            str(force_out),
            "--logs-root",
            str(force_logs),
            "--job-tag",
            "force_flow_job",
            "--device",
            "cpu",
        ]
        first_code, _, first_err = _run_main(base_force_args)
        self.assertEqual(first_code, 0, msg=first_err)
        force_run_dir = Layout(force_out).flow_dir("mnist", 4, 0, self.flow_id)
        rerun_code, _, rerun_err = _run_main(base_force_args)
        self.assertNotEqual(rerun_code, 0)
        self.assertIn(str(force_run_dir), rerun_err)
        force_code, _, force_err = _run_main([*base_force_args, "--force"])
        self.assertEqual(force_code, 0, msg=force_err)
        self.assertEqual(load_manifest(force_run_dir)["status"], "ok")
        self.assertEqual(
            len(read_manifest_tsv(force_logs / "force_flow_job" / "manifest.tsv")),
            2,
        )

    def test_sample_cli_outputs_are_reproducible_auditable_and_separated(self):
        from PIL import Image

        sample_out = self.tmp / "sample_outputs"
        sample_logs = self.tmp / "sample_logs"
        code, stdout, stderr = _run_main(
            self._sample_args(
                output_root=sample_out,
                logs_root=sample_logs,
                job_tag="sample_job",
            )
        )
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn("sample_", stdout)
        base_batch_id = make_base_batch_id(4, 4, 3)
        y_batch_id = make_y_batch_id(self.flow_id, base_batch_id)
        artifact_id = make_sample_artifact_id("A", "val")
        run_dir = Layout(sample_out).sample_dir(
            "mnist", 4, 0, self.flow_id, y_batch_id, artifact_id
        )
        self.assertTrue((run_dir / "manifest.json").is_file())
        self.assertFalse((sample_out / "codecs").exists())
        self.assertFalse((sample_out / "flows").exists())
        self.assertFalse((sample_out / "sphere_correlated").exists())
        self.assertTrue(verify_run(run_dir)["ok"])
        for name in (
            "base_epsilon.npy",
            "raw_y.npy",
            "restored_latents.npy",
            "sample_ids.npy",
            "generated_images.npy",
            "reconstructed_images.npy",
            "reconstruction_sample_ids.npy",
            "generated_samples.png",
            "reconstruction_samples.png",
            "sample_metrics.json",
        ):
            self.assertTrue((run_dir / name).is_file(), msg=f"missing {name}")

        manifest = load_manifest(run_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["exit_code"], 0)
        self.assertEqual(manifest["stage"], "sample")
        self.assertEqual(manifest["dataset"], "mnist")
        self.assertEqual(manifest["D"], 4)
        self.assertEqual(manifest["seed"], 0)
        self.assertEqual(manifest["group"], "A")
        self.assertEqual(manifest["inflation"], "none")
        self.assertEqual(manifest["flow_id"], self.flow_id)
        codec_doc = json.loads(
            (self.codec_dir / "codec.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["codec_id"], codec_doc["model_id"])
        self.assertEqual(manifest["split"], "val")
        self.assertEqual(manifest["sample_seed"], 3)
        self.assertEqual(manifest["base_batch_id"], base_batch_id)
        self.assertEqual(manifest["y_batch_id"], y_batch_id)
        self.assertEqual(manifest["artifact_id"], artifact_id)
        self.assertEqual(manifest["n_samples"], 4)
        self.assertEqual(manifest["n_reconstruction_samples"], 3)
        self.assertEqual(manifest["sample_ids"], [0, 1, 2, 3])
        val_ids = np.load(self.codec_dir / "val_ids.npy").tolist()
        self.assertEqual(manifest["reconstruction_sample_ids"], val_ids)
        self.assertEqual(len(manifest["flow_weights_hash"]), 64)
        self.assertEqual(manifest["codec_weights_hash"], codec_doc["weights_hash"])
        for key in (
            "sample_s",
            "inverse_s",
            "denormalize_s",
            "decode_s",
            "e2e_s",
            "sampling_pipeline_s",
            "reconstruction_s",
            "render_generated_s",
            "render_reconstruction_s",
        ):
            self.assertIn(key, manifest["timings"])
            self.assertGreaterEqual(manifest["timings"][key], 0.0)

        config_doc = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        config = config_doc["config"]
        self.assertEqual(config_doc["stage"], "sample")
        self.assertEqual(config["dataset"], "mnist")
        self.assertEqual(config["latent_dim"], 4)
        self.assertEqual(config["flow_id"], self.flow_id)
        self.assertEqual(config["codec_id"], codec_doc["model_id"])
        self.assertEqual(config["split"], "val")
        self.assertEqual(config["sample_seed"], 3)
        self.assertEqual(config["base_batch_id"], base_batch_id)
        self.assertEqual(config["y_batch_id"], y_batch_id)
        self.assertEqual(config["seeds"]["split_seed"], 1224)
        self.assertEqual(config["seeds"]["ae_seed"], 0)
        self.assertEqual(config["seeds"]["flow_seed"], 0)
        self.assertEqual(config["seeds"]["sample_seed"], 3)
        self.assertIn("noise_seed", config["seeds"])
        self.assertIn("eval_seed", config["seeds"])
        self.assertEqual(config["latent_update"], "identity (group A)")

        artifacts_doc = load_artifacts(run_dir)
        roles = {entry["role"] for entry in artifacts_doc["outputs"]}
        for role in (
            "base_batch",
            "raw_y",
            "restored_latents",
            "sample_ids",
            "generated_images",
            "generated_image",
            "reconstructed_images",
            "reconstruction_image",
            "reconstruction_sample_ids",
            "sample_metrics",
        ):
            self.assertIn(role, roles)
        self.assertIn("flow_checkpoint", artifacts_doc["inputs"])
        self.assertIn("reconstruction_latents", artifacts_doc["inputs"])

        epsilon = load_base_batch(
            run_dir / "base_epsilon.npy", expected_dim=4, expected_n_samples=4
        )
        expected_epsilon = generate_base_epsilon(4, 4, sample_seed=3)
        np.testing.assert_array_equal(epsilon, expected_epsilon)
        raw_y = load_latent_batch(
            run_dir / "raw_y.npy",
            role="raw_y",
            expected_dim=4,
            expected_n_samples=4,
        )
        restored = np.load(run_dir / "restored_latents.npy")
        generated = np.load(run_dir / "generated_images.npy")
        reconstructed = np.load(run_dir / "reconstructed_images.npy")
        sample_ids = np.load(run_dir / "sample_ids.npy")
        recon_ids = np.load(run_dir / "reconstruction_sample_ids.npy")
        self.assertEqual(epsilon.shape, (4, 4))
        self.assertEqual(raw_y.shape, (4, 4))
        self.assertEqual(restored.shape, (4, 4))
        self.assertEqual(generated.shape, (4, 1, 28, 28))
        self.assertEqual(reconstructed.shape, (3, 1, 28, 28))
        for array in (epsilon, raw_y, restored, generated, reconstructed):
            self.assertTrue(np.all(np.isfinite(array)))
        self.assertEqual(sample_ids.tolist(), [0, 1, 2, 3])
        self.assertEqual(recon_ids.tolist(), val_ids)

        # Recompute with the public library API from reloaded frozen files.
        loaded_flow = load_flow(self.flow_dir, device="cpu")
        codec_artifacts = load_codec_artifacts(
            self.codec_dir, device="cpu", expected_dim=4, expected_dataset="mnist"
        )
        expected_raw_y = inverse_to_raw_y(loaded_flow, expected_epsilon)
        np.testing.assert_allclose(raw_y, expected_raw_y, rtol=0.0, atol=1e-6)
        expected_restored = codec_artifacts.normalization.denormalize(raw_y)
        np.testing.assert_allclose(
            restored, expected_restored.astype(np.float32), rtol=0.0, atol=1e-5
        )
        expected_images = codec_artifacts.codec.decode(expected_restored)
        np.testing.assert_allclose(generated, expected_images, rtol=0.0, atol=1e-5)
        expected_recon = codec_artifacts.codec.decode(
            codec_artifacts.raw_latents["val"][:3]
        )
        np.testing.assert_allclose(reconstructed, expected_recon, rtol=0.0, atol=1e-5)
        with Image.open(run_dir / "generated_samples.png") as image:
            self.assertGreater(image.size[0], 0)
            self.assertGreater(image.size[1], 0)
            self.assertEqual(image.mode, "L")
        with Image.open(run_dir / "reconstruction_samples.png") as image:
            self.assertGreater(image.size[0], 0)
            self.assertGreater(image.size[1], 0)
            self.assertEqual(image.mode, "L")
        self.assertNotEqual(
            (run_dir / "generated_samples.png").read_bytes(),
            (run_dir / "reconstruction_samples.png").read_bytes(),
        )
        metrics_doc = json.loads(
            (run_dir / "sample_metrics.json").read_text(encoding="utf-8")
        )
        self.assertTrue(metrics_doc["finite"])
        self.assertEqual(metrics_doc["n_samples"], 4)
        self.assertEqual(metrics_doc["n_reconstruction_samples"], 3)
        self.assertEqual(metrics_doc["sample_ids"], [0, 1, 2, 3])
        self.assertEqual(metrics_doc["reconstruction_sample_ids"], val_ids)
        self.assertEqual(metrics_doc["generated"]["shape"], [4, 1, 28, 28])
        self.assertEqual(metrics_doc["reconstruction"]["shape"], [3, 1, 28, 28])
        self.assertEqual(metrics_doc["base_batch_id"], base_batch_id)

        rows = read_manifest_tsv(sample_logs / "sample_job" / "manifest.tsv")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["exit_code"], "0")
        self.assertEqual(row["stage"], "sample")
        self.assertEqual(row["dataset"], "mnist")
        self.assertEqual(row["D"], "4")
        self.assertEqual(row["seed"], "0")
        self.assertEqual(row["group"], "A")
        self.assertEqual(row["split"], "val")
        self.assertEqual(row["flow_id"], self.flow_id)
        self.assertEqual(row["codec_id"], manifest["codec_id"])
        self.assertEqual(row["base_batch_id"], base_batch_id)
        self.assertEqual(row["y_batch_id"], y_batch_id)
        self.assertEqual(row["run_dir"], str(run_dir))

        # Same frozen model and sample seed reproduce the exact same arrays.
        repeat_out = self.tmp / "sample_outputs_repeat"
        repeat_logs = self.tmp / "sample_logs_repeat"
        repeat_code, _, repeat_err = _run_main(
            self._sample_args(
                output_root=repeat_out,
                logs_root=repeat_logs,
                job_tag="sample_job_repeat",
            )
        )
        self.assertEqual(repeat_code, 0, msg=repeat_err)
        repeat_run = Layout(repeat_out).sample_dir(
            "mnist", 4, 0, self.flow_id, y_batch_id, artifact_id
        )
        for name in (
            "base_epsilon.npy",
            "raw_y.npy",
            "restored_latents.npy",
            "generated_images.npy",
            "reconstructed_images.npy",
            "reconstruction_sample_ids.npy",
        ):
            np.testing.assert_array_equal(
                np.load(run_dir / name), np.load(repeat_run / name)
            )

        # skip-existing, plain rerun and --force policy on the sample run.
        manifest_before = (run_dir / "manifest.json").read_text(encoding="utf-8")
        skip_code, skip_out, skip_err = _run_main(
            self._sample_args(
                output_root=sample_out,
                logs_root=sample_logs,
                job_tag="sample_job",
                extra=["--skip-existing"],
            )
        )
        self.assertEqual(skip_code, 0, msg=skip_err)
        self.assertIn("skipping", skip_out)
        self.assertEqual(
            (run_dir / "manifest.json").read_text(encoding="utf-8"),
            manifest_before,
        )
        self.assertEqual(
            len(read_manifest_tsv(sample_logs / "sample_job" / "manifest.tsv")),
            1,
        )
        rerun_code, _, rerun_err = _run_main(
            self._sample_args(
                output_root=sample_out,
                logs_root=sample_logs,
                job_tag="sample_job",
            )
        )
        self.assertNotEqual(rerun_code, 0)
        self.assertIn(str(run_dir), rerun_err)
        force_code, _, force_err = _run_main(
            self._sample_args(
                output_root=sample_out,
                logs_root=sample_logs,
                job_tag="sample_job",
                extra=["--force"],
            )
        )
        self.assertEqual(force_code, 0, msg=force_err)
        self.assertEqual(load_manifest(run_dir)["status"], "ok")
        self.assertEqual(
            len(read_manifest_tsv(sample_logs / "sample_job" / "manifest.tsv")),
            2,
        )

    def test_sample_cli_supports_test_split_reconstruction(self):
        test_out = self.tmp / "sample_test_split"
        test_logs = self.tmp / "sample_test_split_logs"
        args = self._sample_args(
            output_root=test_out,
            logs_root=test_logs,
            job_tag="sample_test_job",
        )
        split_index = args.index("--split")
        args[split_index + 1] = "test"
        n_index = args.index("--n-samples")
        args[n_index + 1] = "2"
        code, _, stderr = _run_main(args)
        self.assertEqual(code, 0, msg=stderr)
        base_batch_id = make_base_batch_id(4, 2, 3)
        y_batch_id = make_y_batch_id(self.flow_id, base_batch_id)
        artifact_id = make_sample_artifact_id("A", "test")
        run_dir = Layout(test_out).sample_dir(
            "mnist", 4, 0, self.flow_id, y_batch_id, artifact_id
        )
        manifest = load_manifest(run_dir)
        self.assertEqual(manifest["split"], "test")
        self.assertEqual(manifest["n_samples"], 2)
        test_ids = np.load(self.codec_dir / "test_ids.npy").tolist()[:2]
        self.assertEqual(manifest["reconstruction_sample_ids"], test_ids)
        self.assertEqual(
            np.load(run_dir / "reconstruction_sample_ids.npy").tolist(),
            test_ids,
        )

    def test_cli_failures_are_localized_and_marked_failed(self):
        missing_codec = self.tmp / "missing_codec"
        missing_codec.mkdir()
        failure_out = self.tmp / "flow_failure_outputs"
        failure_logs = self.tmp / "flow_failure_logs"
        code, _, stderr = _run_main(
            [
                "train-flow",
                "--dataset",
                "mnist",
                "--latent-dim",
                "4",
                "--seed",
                "0",
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--hidden-dim",
                "8",
                "--n-layers",
                "2",
                "--codec-dir",
                str(missing_codec),
                "--output-root",
                str(failure_out),
                "--logs-root",
                str(failure_logs),
                "--job-tag",
                "flow_fail_job",
                "--device",
                "cpu",
            ]
        )
        self.assertNotEqual(code, 0)
        flow_run_dir = Layout(failure_out).flow_dir("mnist", 4, 0, self.flow_id)
        self.assertTrue((flow_run_dir / "manifest.json").is_file())
        manifest = load_manifest(flow_run_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["exit_code"], 1)
        self.assertIn(str(flow_run_dir), manifest["reason"])
        self.assertIn(str(missing_codec / "codec.pt"), manifest["reason"])
        self.assertIn("missing codec artifact", manifest["reason"])
        self.assertIn(str(flow_run_dir), stderr)
        self.assertIn("status=failed", (flow_run_dir / "walltime.txt").read_text())
        self.assertTrue(verify_run(flow_run_dir)["ok"])
        rows = read_manifest_tsv(failure_logs / "flow_fail_job" / "manifest.tsv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "failed")
        self.assertEqual(rows[0]["exit_code"], "1")

        bad_flow = self.tmp / "bad_flow"
        bad_flow.mkdir()
        sample_failure_out = self.tmp / "sample_failure_outputs"
        sample_failure_logs = self.tmp / "sample_failure_logs"
        code, _, stderr = _run_main(
            [
                "sample",
                "--dataset",
                "mnist",
                "--latent-dim",
                "4",
                "--seed",
                "0",
                "--group",
                "A",
                "--n-samples",
                "2",
                "--sample-seed",
                "3",
                "--split",
                "val",
                "--flow-dir",
                str(bad_flow),
                "--codec-dir",
                str(self.codec_dir),
                "--output-root",
                str(sample_failure_out),
                "--logs-root",
                str(sample_failure_logs),
                "--job-tag",
                "sample_fail_job",
                "--device",
                "cpu",
            ]
        )
        self.assertNotEqual(code, 0)
        base_batch_id = make_base_batch_id(4, 2, 3)
        y_batch_id = make_y_batch_id(self.flow_id, base_batch_id)
        artifact_id = make_sample_artifact_id("A", "val")
        sample_run_dir = Layout(sample_failure_out).sample_dir(
            "mnist", 4, 0, self.flow_id, y_batch_id, artifact_id
        )
        self.assertTrue((sample_run_dir / "manifest.json").is_file())
        manifest = load_manifest(sample_run_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["exit_code"], 1)
        self.assertIn(str(sample_run_dir), manifest["reason"])
        self.assertIn(str(bad_flow / "checkpoint_best.pt"), manifest["reason"])
        self.assertIn("missing flow checkpoint", manifest["reason"])
        self.assertIn(str(sample_run_dir), stderr)
        self.assertIn(str(bad_flow / "checkpoint_best.pt"), stderr)
        self.assertTrue(verify_run(sample_run_dir)["ok"])
        rows = read_manifest_tsv(
            sample_failure_logs / "sample_fail_job" / "manifest.tsv"
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "failed")
        self.assertEqual(rows[0]["exit_code"], "1")


if __name__ == "__main__":
    unittest.main()
