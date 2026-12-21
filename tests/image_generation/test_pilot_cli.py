"""End-to-end tests for evaluate, MNIST pilot orchestration and read-only summary."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from image_generation.artifacts import (
    Layout,
    RunContext,
    load_manifest,
    read_manifest_tsv,
    verify_run,
)
from image_generation.common import sha256_file
from image_generation.data import load_dataset
from image_generation.features import MNIST_EXTRACTOR_ID, load_extractor
from image_generation.flows import default_flow_id
from image_generation.metrics import distribution_metrics
from image_generation.sampling import (
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
)
from tests.image_generation._helpers import run_main, write_synthetic_mnist


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    snapshot: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(root))
            snapshot[rel] = (path.stat().st_mtime_ns, sha256_file(path))
    return snapshot


class PilotAndEvaluateCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data_root = cls.tmp / "data"
        cls.output_root = cls.tmp / "outputs"
        cls.logs_root = cls.tmp / "logs"
        cls.analysis_root = cls.tmp / "analysis"
        cls.variances = (0.0, 0.001, 0.01)
        cls.dim = 4
        cls.seed = 0
        cls.n_samples = 4
        cls.sample_seed = 3
        write_synthetic_mnist(cls.data_root, n_train=60, n_test=10)
        pilot_args = [
            "run",
            "--preset",
            "mnist-pilot",
            "--latent-dim",
            str(cls.dim),
            "--seed",
            str(cls.seed),
            "--variances",
            "0,0.001,0.01",
            "--n-samples",
            str(cls.n_samples),
            "--sample-seed",
            str(cls.sample_seed),
            "--max-train-samples",
            "12",
            "--max-val-samples",
            "6",
            "--max-test-samples",
            "4",
            "--data-root",
            str(cls.data_root),
            "--extractor-epochs",
            "1",
            "--extractor-batch-size",
            "4",
            "--extractor-learning-rate",
            "0.01",
            "--codec-epochs",
            "1",
            "--codec-batch-size",
            "8",
            "--codec-learning-rate",
            "0.01",
            "--codec-hidden-dims",
            "8,4",
            "--flow-epochs",
            "1",
            "--flow-max-steps",
            "1",
            "--flow-batch-size",
            "8",
            "--flow-hidden-dim",
            "8",
            "--flow-n-layers",
            "2",
            "--flow-learning-rate",
            "0.01",
            "--flow-max-train-samples",
            "10",
            "--flow-max-val-samples",
            "6",
            "--noise-seed",
            "5",
            "--sample-batch-size",
            "6",
            "--png-max-images",
            "4",
            "--pr-k",
            "3",
            "--chunk-size",
            "4",
            "--eval-batch-size",
            "4",
            "--output-root",
            str(cls.output_root),
            "--logs-root",
            str(cls.logs_root),
            "--analysis-root",
            str(cls.analysis_root),
            "--job-tag",
            "pilot_job",
            "--device",
            "cpu",
        ]
        code, stdout, stderr = run_main(pilot_args)
        if code != 0:
            raise RuntimeError(
                f"pilot setup failed: code={code}\nstdout={stdout}\nstderr={stderr}"
            )
        cls.pilot_stdout = stdout
        cls.layout = Layout(cls.output_root)
        cls.codec_dir = cls.layout.codec_dir("mnist", cls.dim, cls.seed)
        cls.extractor_dir = cls.layout.extractor_dir(MNIST_EXTRACTOR_ID)
        cls.flow_a_id = default_flow_id("mnist", cls.dim, cls.seed)
        cls.flow_a_dir = cls.layout.flow_dir("mnist", cls.dim, cls.seed, cls.flow_a_id)
        cls.flow_b_ids = {
            variance: default_flow_id(
                "mnist", cls.dim, cls.seed, inflation="iid", sig2=variance
            )
            for variance in cls.variances
            if variance > 0.0
        }

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _sample_dir(
        self,
        group: str,
        variance: float,
        *,
        split: str = "val",
        layout: Layout | None = None,
    ) -> Path:
        target_layout = layout or self.layout
        flow_id = (
            self.flow_a_id
            if group == "A"
            else default_flow_id(
                "mnist", self.dim, self.seed, inflation="iid", sig2=variance
            )
        )
        base_batch_id = make_base_batch_id(self.dim, self.n_samples, self.sample_seed)
        y_batch_id = make_y_batch_id(flow_id, base_batch_id)
        artifact_id = make_sample_artifact_id(group, split)
        return target_layout.sample_dir(
            "mnist", self.dim, self.seed, flow_id, y_batch_id, artifact_id
        )

    def _pilot_args(self, *, overrides: dict[str, str] | None = None) -> list[str]:
        args = [
            "run",
            "--preset",
            "mnist-pilot",
            "--latent-dim",
            str(self.dim),
            "--seed",
            str(self.seed),
            "--variances",
            "0,0.001,0.01",
            "--n-samples",
            str(self.n_samples),
            "--sample-seed",
            str(self.sample_seed),
            "--max-train-samples",
            "12",
            "--max-val-samples",
            "6",
            "--max-test-samples",
            "4",
            "--data-root",
            str(self.data_root),
            "--extractor-epochs",
            "1",
            "--extractor-batch-size",
            "4",
            "--extractor-learning-rate",
            "0.01",
            "--codec-epochs",
            "1",
            "--codec-batch-size",
            "8",
            "--codec-learning-rate",
            "0.01",
            "--codec-hidden-dims",
            "8,4",
            "--flow-epochs",
            "1",
            "--flow-max-steps",
            "1",
            "--flow-batch-size",
            "8",
            "--flow-hidden-dim",
            "8",
            "--flow-n-layers",
            "2",
            "--flow-learning-rate",
            "0.01",
            "--flow-max-train-samples",
            "10",
            "--flow-max-val-samples",
            "6",
            "--noise-seed",
            "5",
            "--sample-batch-size",
            "6",
            "--png-max-images",
            "4",
            "--pr-k",
            "3",
            "--chunk-size",
            "4",
            "--eval-batch-size",
            "4",
            "--output-root",
            str(self.output_root),
            "--logs-root",
            str(self.logs_root),
            "--analysis-root",
            str(self.analysis_root),
            "--job-tag",
            "pilot_job",
            "--device",
            "cpu",
        ]
        if overrides:
            for flag, value in overrides.items():
                index = args.index(flag)
                args[index + 1] = value
        return args

    def test_01_pilot_orchestration_artifacts_tables_and_recommendation(self):
        self.assertTrue(verify_run(self.extractor_dir)["ok"])
        self.assertTrue(verify_run(self.codec_dir)["ok"])
        flow_root = (
            self.output_root
            / "flows"
            / "mnist"
            / f"D_{self.dim}"
            / (f"seed_{self.seed}")
        )
        expected_flow_ids = {self.flow_a_id, *self.flow_b_ids.values()}
        self.assertEqual({path.name for path in flow_root.iterdir()}, expected_flow_ids)
        for flow_id in expected_flow_ids:
            flow_dir = flow_root / flow_id
            self.assertTrue(verify_run(flow_dir)["ok"])
            manifest = load_manifest(flow_dir)
            self.assertEqual(manifest["status"], "ok")
        self.assertEqual(load_manifest(flow_root / self.flow_a_id)["group"], "A")
        for variance, flow_id in self.flow_b_ids.items():
            manifest = load_manifest(flow_root / flow_id)
            self.assertEqual(manifest["group"], "B")
            self.assertEqual(manifest["inflation"], "iid")
            self.assertAlmostEqual(manifest["sig2_ref"], variance)
            self.assertAlmostEqual(manifest["sig2_actual"], variance)

        # Sampling: A baseline once plus B/C for each positive variance.
        sample_dirs = [
            self._sample_dir("A", 0.0),
            self._sample_dir("B", 0.001),
            self._sample_dir("C", 0.001),
            self._sample_dir("B", 0.01),
            self._sample_dir("C", 0.01),
        ]
        base_batch_id = make_base_batch_id(self.dim, self.n_samples, self.sample_seed)
        base_shas = set()
        manifests = {}
        for run_dir in sample_dirs:
            self.assertTrue(run_dir.is_dir(), msg=str(run_dir))
            self.assertTrue(verify_run(run_dir)["ok"], msg=str(run_dir))
            manifest = load_manifest(run_dir)
            manifests[(manifest["group"], manifest["sig2_ref"])] = manifest
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["base_batch_id"], base_batch_id)
            base_shas.add(manifest["base_batch_sha256"])
        self.assertEqual(len(base_shas), 1)
        for variance in (0.001, 0.01):
            b_manifest = manifests[("B", variance)]
            c_manifest = manifests[("C", variance)]
            self.assertEqual(b_manifest["flow_id"], c_manifest["flow_id"])
            self.assertEqual(b_manifest["y_batch_id"], c_manifest["y_batch_id"])
            self.assertEqual(b_manifest["flow_id"], self.flow_b_ids[variance])
            self.assertNotEqual(
                load_manifest(self._sample_dir("A", 0.0))["flow_id"],
                b_manifest["flow_id"],
            )

        eval_root = (
            self.output_root
            / "evaluation"
            / "mnist"
            / (f"D_{self.dim}")
            / f"seed_{self.seed}"
        )
        evaluation_dirs = sorted(path for path in eval_root.iterdir() if path.is_dir())
        self.assertEqual(len(evaluation_dirs), 5)
        for eval_dir in evaluation_dirs:
            self.assertTrue(verify_run(eval_dir)["ok"], msg=str(eval_dir))
            manifest = load_manifest(eval_dir)
            self.assertEqual(manifest["status"], "ok")
            metrics = json.loads(
                (eval_dir / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertTrue(metrics["finite"])
            self.assertEqual(metrics["extractor_id"], MNIST_EXTRACTOR_ID)
            self.assertIn("frechet_distance", metrics)
            self.assertIn("reconstruction_frechet_distance", metrics)

        report_tag = f"pilot_mnist_D{self.dim}_seed{self.seed}"
        report_dir = self.analysis_root / report_tag
        summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["preset"], "mnist-pilot")
        self.assertEqual(summary["dataset"], "mnist")
        self.assertEqual(summary["D"], self.dim)
        self.assertEqual(summary["seed"], self.seed)
        self.assertEqual(summary["split"], "val")
        self.assertEqual(len(summary["rows"]), 5)
        row_keys = {(row["group"], row["sig2_ref"]) for row in summary["rows"]}
        self.assertEqual(
            row_keys,
            {
                ("A", 0.0),
                ("B", 0.001),
                ("C", 0.001),
                ("B", 0.01),
                ("C", 0.01),
            },
        )
        for row in summary["rows"]:
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
                "nll_per_dim",
                "target_distribution",
                "timings",
            ):
                self.assertIn(key, row)
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
            ):
                self.assertTrue(np.isfinite(row[key]))
            self.assertTrue(np.isfinite(row["nll_per_dim"]))
            for key in ("train_s", "gradient_s", "e2e_s"):
                self.assertIn(key, row["timings"])
                self.assertGreaterEqual(row["timings"][key], 0.0)
        self.assertEqual(summary["anomalies"], [])
        self.assertFalse(summary["nll_policy"]["cross_variance_nll_ranking"])
        self.assertTrue(
            summary["nll_policy"]["comparable_only_within_same_target_distribution"]
        )
        recommendation = summary["recommendation"]
        self.assertIn(recommendation["recommended_group"], ("B", "C"))
        self.assertTrue(recommendation["recommended_positive_variances"])
        for variance in recommendation["recommended_positive_variances"]:
            self.assertIn(variance, (0.001, 0.01))
        variance_range = recommendation["recommended_variance_range"]
        self.assertLessEqual(variance_range["min"], variance_range["max"])
        self.assertIn(variance_range["min"], (0.001, 0.01))
        sample_rec = recommendation["recommended_sample_size"]
        self.assertEqual(sample_rec["pilot_n_samples"], self.n_samples)
        self.assertGreaterEqual(sample_rec["recommended_n_samples"], self.n_samples)
        self.assertTrue(np.isfinite(sample_rec["estimated_sampling_seconds"]))
        self.assertTrue(recommendation["rationale"])
        self.assertIsInstance(recommendation["negative_results"], list)

        self.assertGreaterEqual(len(summary["paired_grids"]), 2)
        for rel_path in summary["paired_grids"]:
            path = report_dir / rel_path
            self.assertTrue(path.is_file(), msg=str(path))
            self.assertGreater(path.stat().st_size, 0)
        self.assertTrue((report_dir / "metrics_table.csv").is_file())
        csv_lines = (
            (report_dir / "metrics_table.csv")
            .read_text(encoding="utf-8")
            .strip()
            .splitlines()
        )
        self.assertEqual(len(csv_lines), 6)

        rows = read_manifest_tsv(self.logs_root / "pilot_job" / "manifest.tsv")
        stages = [row["stage"] for row in rows]
        for stage in ("extractor", "codec", "flow", "sample", "evaluate"):
            self.assertIn(stage, stages)
        self.assertGreaterEqual(stages.count("flow"), 3)
        self.assertGreaterEqual(stages.count("sample"), 5)
        self.assertGreaterEqual(stages.count("evaluate"), 5)

    def test_02_summary_is_read_only_idempotent_and_reports_anomalies(self):
        report_tag = f"pilot_mnist_D{self.dim}_seed{self.seed}"
        report_dir = self.analysis_root / report_tag
        summary_args = [
            "summary",
            "--dataset",
            "mnist",
            "--latent-dim",
            str(self.dim),
            "--seed",
            str(self.seed),
            "--split",
            "val",
            "--png-max-images",
            "4",
            "--output-root",
            str(self.output_root),
            "--analysis-root",
            str(self.analysis_root),
        ]
        before = _snapshot_tree(self.output_root)
        code, stdout, stderr = run_main(summary_args)
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn(report_tag, stdout)
        after_first = _snapshot_tree(self.output_root)
        if after_first != before:
            # The pilot run itself already produced paired grids; summary must
            # not touch anything in the diagnostics output tree.
            changed = sorted(
                key
                for key in set(before) | set(after_first)
                if before.get(key) != after_first.get(key)
            )
            self.fail(f"summary modified output tree: {changed[:10]}")
        first_files = {
            str(path.relative_to(report_dir)): path.read_bytes()
            for path in sorted(report_dir.rglob("*"))
            if path.is_file()
        }
        code, stdout, stderr = run_main(summary_args)
        self.assertEqual(code, 0, msg=stderr)
        after_second = _snapshot_tree(self.output_root)
        self.assertEqual(after_second, before)
        second_files = {
            str(path.relative_to(report_dir)): path.read_bytes()
            for path in sorted(report_dir.rglob("*"))
            if path.is_file()
        }
        self.assertEqual(set(first_files), set(second_files))
        for rel_path, content in first_files.items():
            self.assertEqual(second_files[rel_path], content, msg=rel_path)

        # Anomaly reporting in an independent copy: failed flow run plus
        # non-finite evaluation metrics must be localized and retained.
        anomaly_root = self.tmp / "anomaly_outputs"
        shutil.copytree(self.output_root, anomaly_root)
        anomaly_layout = Layout(anomaly_root)
        failed_flow_id = "flow_B_mnist_D4_seed0_iid_sig2_0.1"
        failed_flow_dir = anomaly_layout.flow_dir(
            "mnist", self.dim, self.seed, failed_flow_id
        )
        with RunContext(
            failed_flow_dir,
            stage="flow",
            run_id=failed_flow_id,
            config={"dataset": "mnist", "latent_dim": self.dim, "seed": self.seed},
            force=True,
        ) as ctx:
            ctx.set_status("failed", reason="synthetic failure", exit_code=1)
            ctx.update_manifest(
                dataset="mnist",
                D=self.dim,
                seed=self.seed,
                group="B",
                inflation="iid",
                sig2_ref=0.1,
                flow_id=failed_flow_id,
            )
        fake_eval_id = "eval_fake_nonfinite"
        fake_eval_dir = anomaly_layout.evaluation_dir(
            "mnist", self.dim, self.seed, fake_eval_id
        )
        with RunContext(
            fake_eval_dir,
            stage="evaluate",
            run_id=fake_eval_id,
            config={"dataset": "mnist", "latent_dim": self.dim, "seed": self.seed},
            force=True,
        ) as ctx:
            ctx.write_json_artifact(
                "metrics",
                "metrics.json",
                {
                    "split": "val",
                    "extractor_id": MNIST_EXTRACTOR_ID,
                    "frechet_distance": float("nan"),
                    "precision": 0.5,
                    "recall": 0.5,
                    "coverage": 0.5,
                    "reconstruction_frechet_distance": 0.1,
                },
            )
            ctx.update_manifest(
                dataset="mnist",
                D=self.dim,
                seed=self.seed,
                split="val",
                extractor_id=MNIST_EXTRACTOR_ID,
            )
        anomaly_snapshot = _snapshot_tree(anomaly_root)
        anomaly_analysis = self.tmp / "anomaly_analysis"
        code, _, stderr = run_main(
            [
                "summary",
                "--dataset",
                "mnist",
                "--latent-dim",
                str(self.dim),
                "--seed",
                str(self.seed),
                "--split",
                "val",
                "--output-root",
                str(anomaly_root),
                "--analysis-root",
                str(anomaly_analysis),
            ]
        )
        self.assertEqual(code, 0, msg=stderr)
        self.assertEqual(_snapshot_tree(anomaly_root), anomaly_snapshot)
        anomaly_summary = json.loads(
            (
                anomaly_analysis
                / f"pilot_mnist_D{self.dim}_seed{self.seed}"
                / "summary.json"
            ).read_text(encoding="utf-8")
        )
        anomalies = anomaly_summary["anomalies"]
        self.assertGreaterEqual(len(anomalies), 2)
        failed_entries = [
            entry
            for entry in anomalies
            if entry.get("run_id") == failed_flow_id
            or failed_flow_id in str(entry.get("run_dir", ""))
        ]
        self.assertTrue(failed_entries, msg=str(anomalies))
        self.assertTrue(
            any(
                "synthetic failure" in str(entry.get("reason", ""))
                for entry in failed_entries
            )
        )
        nonfinite_entries = [
            entry
            for entry in anomalies
            if entry.get("run_id") == fake_eval_id
            or fake_eval_id in str(entry.get("run_dir", ""))
        ]
        self.assertTrue(nonfinite_entries, msg=str(anomalies))
        self.assertTrue(
            any(
                "non-finite" in str(entry.get("reason", "")).lower()
                or "nonfinite" in str(entry.get("kind", "")).lower()
                for entry in nonfinite_entries
            )
        )

    def test_03_evaluate_cli_by_coordinates_rundir_recompute_and_failures(self):
        group, variance = "C", 0.01
        sample_dir = self._sample_dir(group, variance)
        sample_manifest = load_manifest(sample_dir)
        sample_metrics = json.loads(
            (sample_dir / "sample_metrics.json").read_text(encoding="utf-8")
        )

        coords_args = [
            "evaluate",
            "--dataset",
            "mnist",
            "--latent-dim",
            str(self.dim),
            "--seed",
            str(self.seed),
            "--group",
            group,
            "--inflation",
            "iid",
            "--variance",
            str(variance),
            "--n-samples",
            str(self.n_samples),
            "--sample-seed",
            str(self.sample_seed),
            "--split",
            "val",
            "--eval-id",
            "eval_coords",
            "--pr-k",
            "3",
            "--chunk-size",
            "4",
            "--batch-size",
            "5",
            "--output-root",
            str(self.output_root),
            "--logs-root",
            str(self.logs_root),
            "--job-tag",
            "eval_job",
            "--device",
            "cpu",
        ]
        code, _, stderr = run_main(coords_args)
        self.assertEqual(code, 0, msg=stderr)
        eval_dir = self.layout.evaluation_dir(
            "mnist", self.dim, self.seed, "eval_coords"
        )
        self.assertTrue(verify_run(eval_dir)["ok"])
        for name in (
            "config.json",
            "manifest.json",
            "artifacts.json",
            "walltime.txt",
            "metrics.json",
        ):
            self.assertTrue((eval_dir / name).is_file(), msg=name)
        manifest = load_manifest(eval_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["stage"], "evaluate")
        self.assertEqual(manifest["group"], group)
        self.assertEqual(manifest["split"], "val")
        self.assertEqual(manifest["sample_run_id"], sample_manifest["run_id"])
        self.assertEqual(manifest["extractor_id"], MNIST_EXTRACTOR_ID)
        metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["split"], "val")
        self.assertEqual(metrics["extractor_id"], MNIST_EXTRACTOR_ID)
        self.assertIn("extractor_version", metrics)
        self.assertEqual(metrics["n_samples"], self.n_samples)
        self.assertEqual(metrics["n_reference_samples"], 6)
        self.assertEqual(metrics["n_reconstruction_samples"], 4)
        self.assertEqual(metrics["reference"]["split"], "val")
        self.assertEqual(metrics["reference"]["n_samples"], 6)
        self.assertTrue(metrics["finite"])
        self.assertTrue(metrics["metrics_finite"])
        for key in (
            "frechet_distance",
            "precision",
            "recall",
            "coverage",
            "reconstruction_frechet_distance",
        ):
            self.assertTrue(np.isfinite(metrics[key]), msg=key)
        self.assertEqual(metrics["recall"], metrics["coverage"])
        self.assertGreaterEqual(metrics["precision"], 0.0)
        self.assertLessEqual(metrics["precision"], 1.0)
        self.assertGreaterEqual(metrics["recall"], 0.0)
        self.assertLessEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["pr_k"], 3)
        self.assertEqual(metrics["feature_dim"], 128)

        # Recompute the metrics independently through the public modules.
        extractor = load_extractor(self.extractor_dir, device="cpu")
        splits_doc = json.loads(
            (self.codec_dir / "splits.json").read_text(encoding="utf-8")
        )
        splits = load_dataset(
            "mnist",
            data_root=splits_doc["source"]["data_root"],
            split_seed=splits_doc["split_seed"],
            val_fraction=splits_doc["val_fraction"],
            max_train_samples=splits_doc["max_samples"]["train"],
            max_val_samples=splits_doc["max_samples"]["val"],
            max_test_samples=splits_doc["max_samples"]["test"],
        )
        generated = np.load(sample_dir / "generated_images.npy")
        reconstructed = np.load(sample_dir / "reconstructed_images.npy")
        recon_ids = np.load(sample_dir / "reconstruction_sample_ids.npy")
        reference_images = splits.val.images
        id_to_index = {
            int(sample_id): index
            for index, sample_id in enumerate(splits.val.sample_ids)
        }
        recon_real = reference_images[
            [id_to_index[int(sample_id)] for sample_id in recon_ids]
        ]
        recomputed = distribution_metrics(
            extractor.extract(generated),
            extractor.extract(reference_images),
            reconstruction_features=extractor.extract(reconstructed),
            reconstruction_reference_features=extractor.extract(recon_real),
            k=3,
            chunk_size=4,
        )
        for key in (
            "frechet_distance",
            "precision",
            "recall",
            "coverage",
            "reconstruction_frechet_distance",
        ):
            self.assertAlmostEqual(metrics[key], recomputed[key], places=6, msg=key)
        for name in (
            "generated_features.npy",
            "reference_features.npy",
            "reconstruction_features.npy",
            "reconstruction_reference_features.npy",
        ):
            self.assertTrue((eval_dir / name).is_file(), msg=name)
        self.assertEqual(sample_metrics["group"], group)

        rundir_code, _, rundir_err = run_main(
            [
                "evaluate",
                "--run-dir",
                str(sample_dir),
                "--eval-id",
                "eval_rundir",
                "--pr-k",
                "3",
                "--chunk-size",
                "4",
                "--batch-size",
                "5",
                "--output-root",
                str(self.output_root),
                "--logs-root",
                str(self.logs_root),
                "--job-tag",
                "eval_job",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(rundir_code, 0, msg=rundir_err)
        rundir_eval = self.layout.evaluation_dir(
            "mnist", self.dim, self.seed, "eval_rundir"
        )
        rundir_metrics = json.loads(
            (rundir_eval / "metrics.json").read_text(encoding="utf-8")
        )
        for key in (
            "frechet_distance",
            "precision",
            "recall",
            "coverage",
            "reconstruction_frechet_distance",
        ):
            self.assertAlmostEqual(rundir_metrics[key], metrics[key], places=6, msg=key)
        self.assertEqual(rundir_metrics["sample_run_id"], sample_manifest["run_id"])

        # Coordinates evaluation with a missing sample run fails and locates it.
        missing_root = self.tmp / "missing_sample_outputs"
        code, _, stderr = run_main(
            [
                "evaluate",
                "--dataset",
                "mnist",
                "--latent-dim",
                str(self.dim),
                "--seed",
                str(self.seed),
                "--group",
                "B",
                "--inflation",
                "iid",
                "--variance",
                "0.001",
                "--n-samples",
                str(self.n_samples),
                "--sample-seed",
                str(self.sample_seed),
                "--split",
                "val",
                "--eval-id",
                "eval_missing_sample",
                "--output-root",
                str(missing_root),
                "--logs-root",
                str(self.tmp / "missing_sample_logs"),
                "--job-tag",
                "eval_fail_job",
                "--device",
                "cpu",
            ]
        )
        self.assertNotEqual(code, 0)
        missing_eval_dir = Layout(missing_root).evaluation_dir(
            "mnist", self.dim, self.seed, "eval_missing_sample"
        )
        self.assertTrue((missing_eval_dir / "manifest.json").is_file())
        missing_manifest = load_manifest(missing_eval_dir)
        self.assertEqual(missing_manifest["status"], "failed")
        expected_sample = self._sample_dir("B", 0.001, layout=Layout(missing_root))
        self.assertIn(str(expected_sample), missing_manifest["reason"])
        self.assertIn(str(missing_eval_dir), missing_manifest["reason"])
        self.assertTrue(verify_run(missing_eval_dir)["ok"])

        # Corrupt flow checkpoint is localized to the sample/flow run ids.
        failure_root = self.tmp / "eval_failure_outputs"
        a_sample_dir = self._sample_dir("A", 0.0)
        a_flow_checkpoint = self.flow_a_dir / "checkpoint_best.pt"
        backup = a_flow_checkpoint.with_suffix(".pt.bak")
        a_flow_checkpoint.rename(backup)
        try:
            code, _, stderr = run_main(
                [
                    "evaluate",
                    "--run-dir",
                    str(a_sample_dir),
                    "--eval-id",
                    "eval_missing_model",
                    "--output-root",
                    str(failure_root),
                    "--logs-root",
                    str(self.tmp / "eval_failure_logs"),
                    "--job-tag",
                    "eval_fail_job",
                    "--device",
                    "cpu",
                ]
            )
            self.assertNotEqual(code, 0)
            failed_dir = Layout(failure_root).evaluation_dir(
                "mnist", self.dim, self.seed, "eval_missing_model"
            )
            failed_manifest = load_manifest(failed_dir)
            self.assertEqual(failed_manifest["status"], "failed")
            self.assertIn(str(failed_dir), failed_manifest["reason"])
            self.assertIn(str(a_sample_dir), failed_manifest["reason"])
            self.assertIn(self.flow_a_id, failed_manifest["reason"])
            self.assertIn(str(a_flow_checkpoint), failed_manifest["reason"])
            self.assertTrue(verify_run(failed_dir)["ok"])
            self.assertIn(str(failed_dir), stderr)
        finally:
            backup.rename(a_flow_checkpoint)

        # Missing extractor is likewise localized.
        empty_extractor = self.tmp / "empty_extractor"
        empty_extractor.mkdir()
        code, _, stderr = run_main(
            [
                "evaluate",
                "--run-dir",
                str(a_sample_dir),
                "--eval-id",
                "eval_missing_extractor",
                "--extractor-dir",
                str(empty_extractor),
                "--output-root",
                str(failure_root),
                "--logs-root",
                str(self.tmp / "eval_failure_logs"),
                "--job-tag",
                "eval_fail_job",
                "--device",
                "cpu",
            ]
        )
        self.assertNotEqual(code, 0)
        failed_dir = Layout(failure_root).evaluation_dir(
            "mnist", self.dim, self.seed, "eval_missing_extractor"
        )
        failed_manifest = load_manifest(failed_dir)
        self.assertEqual(failed_manifest["status"], "failed")
        self.assertIn(str(failed_dir), failed_manifest["reason"])
        self.assertIn(str(empty_extractor), failed_manifest["reason"])
        self.assertTrue(verify_run(failed_dir)["ok"])

        # Test-split evaluation is supported when the sample run uses test.
        split_out = self.tmp / "split_test_outputs"
        split_logs = self.tmp / "split_test_logs"
        split_code, _, split_err = run_main(
            [
                "sample",
                "--dataset",
                "mnist",
                "--latent-dim",
                str(self.dim),
                "--seed",
                str(self.seed),
                "--group",
                "A",
                "--n-samples",
                str(self.n_samples),
                "--sample-seed",
                str(self.sample_seed),
                "--split",
                "test",
                "--batch-size",
                "6",
                "--png-max-images",
                "4",
                "--codec-dir",
                str(self.codec_dir),
                "--flow-dir",
                str(self.flow_a_dir),
                "--output-root",
                str(split_out),
                "--logs-root",
                str(split_logs),
                "--job-tag",
                "split_test_job",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(split_code, 0, msg=split_err)
        split_layout = Layout(split_out)
        test_sample_dir = self._sample_dir("A", 0.0, split="test", layout=split_layout)
        eval_code, _, eval_err = run_main(
            [
                "evaluate",
                "--run-dir",
                str(test_sample_dir),
                "--eval-id",
                "eval_test_split",
                "--pr-k",
                "3",
                "--chunk-size",
                "4",
                "--extractor-dir",
                str(self.extractor_dir),
                "--output-root",
                str(split_out),
                "--logs-root",
                str(split_logs),
                "--job-tag",
                "split_test_job",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(eval_code, 0, msg=eval_err)
        test_eval_dir = split_layout.evaluation_dir(
            "mnist", self.dim, self.seed, "eval_test_split"
        )
        test_metrics = json.loads(
            (test_eval_dir / "metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(test_metrics["split"], "test")
        self.assertEqual(test_metrics["n_reference_samples"], 4)
        self.assertEqual(test_metrics["reference"]["split"], "test")
        self.assertTrue(test_metrics["finite"])


if __name__ == "__main__":
    unittest.main()
