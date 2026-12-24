"""End-to-end tests for the MNIST full preset, read-only summary and check audit."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from image_generation.artifacts import (
    Layout,
    load_manifest,
    read_manifest_tsv,
    verify_run,
)
from image_generation.common import sha256_file
from image_generation.features import MNIST_EXTRACTOR_ID
from image_generation.flows import default_flow_id, load_flow
from image_generation.full_summary import (
    aggregate_full_rows,
    aggregate_paired_differences,
)
from image_generation.protocol import (
    PROTOCOL_NAME,
    load_protocol,
    make_full_eval_id,
)
from image_generation.sampling import (
    make_base_batch_id,
    make_sample_artifact_id,
    make_sample_run_id,
    make_y_batch_id,
)
from tests.image_generation._f_fixture import write_geometry_run
from tests.image_generation._helpers import run_main, write_synthetic_mnist


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    snapshot: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(root))
            snapshot[rel] = (path.stat().st_mtime_ns, sha256_file(path))
    return snapshot


class MnistFullOrchestrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data_root = cls.tmp / "data"
        cls.output_root = cls.tmp / "outputs"
        cls.logs_root = cls.tmp / "logs"
        cls.analysis_root = cls.tmp / "analysis"
        write_synthetic_mnist(cls.data_root, n_train=60, n_test=10)
        cls.dim = 4
        cls.seed = 0
        cls.n_samples = 4
        cls.sample_seed = 3
        cls.variances = (0.0, 0.001)
        cls.alphas = (0.0, 1.0)
        cls.job_tag = "full_job"
        cls.layout = Layout(cls.output_root)
        cls.codec_dir = cls.layout.codec_dir("mnist", cls.dim, cls.seed)
        codec_args = [
            "train-codec",
            "--dataset",
            "mnist",
            "--latent-dim",
            str(cls.dim),
            "--seed",
            str(cls.seed),
            "--split-seed",
            "1224",
            "--val-fraction",
            "0.1",
            "--max-train-samples",
            "30",
            "--max-val-samples",
            "6",
            "--max-test-samples",
            "4",
            "--data-root",
            str(cls.data_root),
            "--hidden-dims",
            "8,4",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--learning-rate",
            "0.01",
            "--output-root",
            str(cls.output_root),
            "--logs-root",
            str(cls.logs_root),
            "--job-tag",
            "fixture_codec",
            "--device",
            "cpu",
        ]
        code, _, err = run_main(codec_args)
        if code != 0:
            raise RuntimeError(f"fixture codec setup failed: {err}")
        cls.geometry_dir, cls.geometry_id, _ = write_geometry_run(
            cls.output_root,
            cls.codec_dir,
            dataset="mnist",
            dim=cls.dim,
            seed=cls.seed,
            tangent_dim=2,
            k_values=(6, 12),
            reference_k=12,
            max_kth_distance=1e-9,
            max_direction_change_degrees=180.0,
        )
        cls.full_args = cls._make_full_args()
        code, stdout, stderr = run_main(cls.full_args)
        if code != 0:
            raise RuntimeError(
                f"full run setup failed: code={code}\nstdout={stdout}\nstderr={stderr}"
            )
        cls.full_stdout = stdout

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @classmethod
    def _make_full_args(
        cls,
        *,
        overrides: dict[str, str] | None = None,
        extra: list[str] | None = None,
        output_root: Path | None = None,
        analysis_root: Path | None = None,
        logs_root: Path | None = None,
    ) -> list[str]:
        args = [
            "run",
            "--preset",
            "mnist-full",
            "--dataset",
            "mnist",
            "--dims",
            str(cls.dim),
            "--seeds",
            str(cls.seed),
            "--variances",
            "0,0.001",
            "--match-modes",
            "matched_energy,matched_variance",
            "--alphas",
            "0,1",
            "--n-samples",
            str(cls.n_samples),
            "--sample-seed",
            str(cls.sample_seed),
            "--split-seed",
            "1224",
            "--val-fraction",
            "0.1",
            "--max-train-samples",
            "30",
            "--max-val-samples",
            "6",
            "--max-test-samples",
            "4",
            "--data-root",
            str(cls.data_root),
            "--geometry-dir",
            str(cls.geometry_dir),
            "--extractor-epochs",
            "1",
            "--extractor-batch-size",
            "4",
            "--extractor-learning-rate",
            "0.01",
            "--codec-hidden-dims",
            "8,4",
            "--codec-epochs",
            "1",
            "--codec-batch-size",
            "8",
            "--codec-learning-rate",
            "0.01",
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
            str(output_root or cls.output_root),
            "--logs-root",
            str(logs_root or cls.logs_root),
            "--analysis-root",
            str(analysis_root or cls.analysis_root),
            "--job-tag",
            cls.job_tag,
            "--device",
            "cpu",
            "--skip-summary",
        ]
        if overrides:
            for flag, value in overrides.items():
                if flag in args:
                    args[args.index(flag) + 1] = value
                else:
                    args.extend([flag, value])
        if extra:
            args.extend(extra)
        return args

    def _flow_dir(self, flow_id: str) -> Path:
        return self.layout.flow_dir("mnist", self.dim, self.seed, flow_id)

    def _sample_dir(
        self,
        group: str,
        *,
        flow_id: str,
        variance: float,
        alpha: float | None = None,
        match_mode: str | None = None,
    ) -> Path:
        base_batch_id = make_base_batch_id(self.dim, self.n_samples, self.sample_seed)
        y_batch_id = make_y_batch_id(flow_id, base_batch_id)
        artifact_alpha = alpha if group in ("F", "E") else None
        artifact_id = make_sample_artifact_id(group, "val", alpha=artifact_alpha)
        return self.layout.sample_dir(
            "mnist", self.dim, self.seed, flow_id, y_batch_id, artifact_id
        )

    def test_00_full_eval_args_enable_memory_check_by_default(self) -> None:
        from image_generation.experiments import build_full_eval_args

        protocol = load_protocol(self.layout.protocol_path(PROTOCOL_NAME))
        args = build_full_eval_args(
            sample_dir=self.tmp / "sample",
            eval_id="eval_memory_args",
            evaluation_cfg=protocol["evaluation"],
            training=protocol["training"],
            data_root=str(self.data_root),
            remote_args=["--output-root", str(self.output_root)],
            reuse_flag="--skip-existing",
            extractor_dir_arg=None,
            extractor_dir=Path(self.tmp / "extractor"),
            extractor_id=MNIST_EXTRACTOR_ID,
        )
        self.assertNotIn("--no-memory-check", args)
        self.assertIn("--memory-quantile", args)
        self.assertIn("--memory-max-cases", args)
        if protocol["evaluation"].get("memory_train_samples") is not None:
            self.assertIn("--memory-train-samples", args)
        disabled = build_full_eval_args(
            sample_dir=self.tmp / "sample",
            eval_id="eval_no_memory_args",
            evaluation_cfg={"memory_check": False, "pr_k": 3, "chunk_size": 4},
            training=protocol["training"],
            data_root=str(self.data_root),
            remote_args=[],
            reuse_flag="--skip-existing",
            extractor_dir_arg=None,
            extractor_dir=Path(self.tmp / "extractor"),
            extractor_id=MNIST_EXTRACTOR_ID,
        )
        self.assertIn("--no-memory-check", disabled)
        self.assertNotIn("--memory-quantile", disabled)

    def test_01_full_matrix_flows_samples_evals_and_manifest(self) -> None:
        protocol_path = self.layout.protocol_path(PROTOCOL_NAME)
        self.assertTrue(protocol_path.is_file())
        protocol = load_protocol(protocol_path)
        self.assertEqual(protocol["dims"], [self.dim])
        self.assertEqual(protocol["seeds"], [self.seed])
        self.assertEqual(protocol["variances"], [0.0, 0.001])
        self.assertEqual(
            protocol["match_modes"], ["matched_energy", "matched_variance"]
        )
        self.assertEqual(protocol["alphas"], [0.0, 1.0])
        self.assertEqual(protocol["evaluation"]["n_samples"], self.n_samples)
        self.assertEqual(
            protocol["runtime_overrides"]["geometry_dir"], str(self.geometry_dir)
        )
        self.assertTrue(protocol["evaluation"]["memory_check"])
        self.assertTrue(protocol["training"]["eval_memory_check"])
        self.assertAlmostEqual(protocol["evaluation"]["memory_quantile"], 0.05)

        flow_a = default_flow_id("mnist", self.dim, self.seed)
        flow_b = default_flow_id(
            "mnist", self.dim, self.seed, inflation="iid", sig2=0.001
        )
        flow_d_energy = default_flow_id(
            "mnist", self.dim, self.seed, inflation="nid", sig2=0.002
        )
        flow_d_variance = default_flow_id(
            "mnist", self.dim, self.seed, inflation="nid", sig2=0.001
        )
        flow_root = (
            self.output_root / "flows" / "mnist" / f"D_{self.dim}" / f"seed_{self.seed}"
        )
        expected_flow_ids = {flow_a, flow_b, flow_d_energy, flow_d_variance}
        self.assertEqual({path.name for path in flow_root.iterdir()}, expected_flow_ids)
        for flow_id in expected_flow_ids:
            flow_dir = self._flow_dir(flow_id)
            report = verify_run(flow_dir)
            self.assertTrue(report["ok"], msg=f"{flow_id}: {report['problems']}")
            manifest = load_manifest(flow_dir)
            self.assertEqual(manifest["status"], "ok", msg=flow_id)
        flow_a_manifest = load_manifest(self._flow_dir(flow_a))
        self.assertEqual(flow_a_manifest["group"], "A")
        self.assertEqual(flow_a_manifest["inflation"], "none")
        flow_b_manifest = load_manifest(self._flow_dir(flow_b))
        self.assertEqual(flow_b_manifest["group"], "B")
        self.assertAlmostEqual(flow_b_manifest["sig2_actual"], 0.001)
        energy_manifest = load_manifest(self._flow_dir(flow_d_energy))
        self.assertEqual(energy_manifest["group"], "D")
        self.assertEqual(energy_manifest["inflation"], "nid")
        self.assertEqual(energy_manifest["match_mode"], "matched_energy")
        self.assertAlmostEqual(energy_manifest["sig2_ref"], 0.001)
        self.assertAlmostEqual(energy_manifest["sig2_actual"], 0.002)
        self.assertEqual(energy_manifest["d_used"], 2)
        self.assertEqual(energy_manifest["relative_codim"], 0.5)
        variance_manifest = load_manifest(self._flow_dir(flow_d_variance))
        self.assertEqual(variance_manifest["match_mode"], "matched_variance")
        self.assertAlmostEqual(variance_manifest["sig2_ref"], 0.001)
        self.assertAlmostEqual(variance_manifest["sig2_actual"], 0.001)
        for manifest in (energy_manifest, variance_manifest):
            self.assertEqual(manifest["geometry_id"], self.geometry_id)
            self.assertTrue(manifest["geometry_comparison_evaluable"])
            self.assertGreater(manifest["empirical_mean_squared_perturbation"], 0.0)

        base_batch_id = make_base_batch_id(self.dim, self.n_samples, self.sample_seed)
        sample_root = (
            self.output_root
            / "samples"
            / "mnist"
            / f"D_{self.dim}"
            / f"seed_{self.seed}"
        )
        sample_dirs = sorted(path.parent for path in sample_root.rglob("manifest.json"))
        expected_sample_dirs = {
            self._sample_dir("A", flow_id=flow_a, variance=0.0),
            self._sample_dir("B", flow_id=flow_b, variance=0.001),
            self._sample_dir("C", flow_id=flow_b, variance=0.001),
            self._sample_dir("F", flow_id=flow_b, variance=0.001, alpha=0.0),
            self._sample_dir("F", flow_id=flow_b, variance=0.001, alpha=1.0),
            self._sample_dir("pca_B", flow_id=flow_b, variance=0.001, alpha=1.0),
        }
        for flow_id in (flow_d_energy, flow_d_variance):
            expected_sample_dirs.add(
                self._sample_dir("D", flow_id=flow_id, variance=0.001)
            )
            for alpha in self.alphas:
                expected_sample_dirs.add(
                    self._sample_dir("E", flow_id=flow_id, variance=0.001, alpha=alpha)
                )
            expected_sample_dirs.add(
                self._sample_dir("pca_D", flow_id=flow_id, variance=0.001, alpha=1.0)
            )
        self.assertEqual(set(sample_dirs), expected_sample_dirs)
        self.assertEqual(len(sample_dirs), 14)

        base_shas = set()
        manifests: dict[str, dict] = {}
        for run_dir in sample_dirs:
            report = verify_run(run_dir)
            self.assertTrue(report["ok"], msg=f"{run_dir}: {report['problems']}")
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["base_batch_id"], base_batch_id)
            self.assertEqual(manifest["n_samples"], self.n_samples)
            self.assertEqual(manifest["sample_seed"], self.sample_seed)
            base_shas.add(manifest["base_batch_sha256"])
            manifests[str(run_dir)] = manifest
            if manifest["group"] in ("F", "E", "pca_B", "pca_D"):
                self.assertTrue(manifest["geometry_comparison_evaluable"])
                self.assertEqual(manifest["fallback_count"], self.n_samples)
                self.assertEqual(manifest["fallback_fraction"], 1.0)
                self.assertEqual(manifest["fallback_counts"]["too_far"], self.n_samples)
        self.assertEqual(len(base_shas), 1)
        self.assertEqual(len(base_shas.pop()), 64)
        # Shared flow/y batches for IID family and NID family.
        iid_y = make_y_batch_id(flow_b, base_batch_id)
        for group, alpha in (
            ("B", None),
            ("C", None),
            ("F", 0.0),
            ("F", 1.0),
            ("pca_B", None),
        ):
            artifact_alpha = alpha if group == "F" else None
            run_dir = self._sample_dir(
                group, flow_id=flow_b, variance=0.001, alpha=artifact_alpha
            )
            manifest = manifests[str(run_dir)]
            self.assertEqual(manifest["flow_id"], flow_b)
            self.assertEqual(manifest["y_batch_id"], iid_y)
        for flow_id in (flow_d_energy, flow_d_variance):
            nid_y = make_y_batch_id(flow_id, base_batch_id)
            family = [
                str(self._sample_dir("D", flow_id=flow_id, variance=0.001)),
                *[
                    str(
                        self._sample_dir(
                            "E", flow_id=flow_id, variance=0.001, alpha=alpha
                        )
                    )
                    for alpha in self.alphas
                ],
                str(
                    self._sample_dir(
                        "pca_D", flow_id=flow_id, variance=0.001, alpha=1.0
                    )
                ),
            ]
            flow_hashes = set()
            for path in family:
                manifest = manifests[path]
                self.assertEqual(manifest["flow_id"], flow_id)
                self.assertEqual(manifest["y_batch_id"], nid_y)
                flow_hashes.add(manifest["flow_weights_hash"])
            self.assertEqual(len(flow_hashes), 1)
        # alpha=0 reproduces direct decode (fallback keeps raw y for all samples).
        for flow_id, base_group in (
            (flow_b, "B"),
            (flow_d_energy, "D"),
            (flow_d_variance, "D"),
        ):
            base_dir = self._sample_dir(base_group, flow_id=flow_id, variance=0.001)
            alpha_dir = self._sample_dir(
                "F" if base_group == "B" else "E",
                flow_id=flow_id,
                variance=0.001,
                alpha=0.0,
            )
            np.testing.assert_array_equal(
                np.load(base_dir / "generated_images.npy"),
                np.load(alpha_dir / "generated_images.npy"),
            )
        # Flow weights unchanged by sampling/alpha switching.
        for flow_id in expected_flow_ids:
            loaded = load_flow(self._flow_dir(flow_id), device="cpu")
            self.assertTrue(loaded.weights_hash)

        eval_root = (
            self.output_root
            / "evaluation"
            / "mnist"
            / f"D_{self.dim}"
            / f"seed_{self.seed}"
        )
        eval_dirs = sorted(path for path in eval_root.iterdir() if path.is_dir())
        self.assertEqual(len(eval_dirs), len(expected_sample_dirs))
        eval_sample_dirs = set()
        cache_status_counts: dict[str, int] = {}
        cache_dirs: set[str] = set()
        for eval_dir in eval_dirs:
            report = verify_run(eval_dir)
            self.assertTrue(report["ok"], msg=f"{eval_dir}: {report['problems']}")
            manifest = load_manifest(eval_dir)
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["stage"], "evaluate")
            self.assertEqual(manifest["extractor_id"], MNIST_EXTRACTOR_ID)
            metrics = json.loads(
                (eval_dir / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertTrue(metrics["finite"])
            self.assertEqual(metrics["extractor_id"], MNIST_EXTRACTOR_ID)
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
            ):
                self.assertTrue(np.isfinite(metrics[key]), msg=f"{eval_dir}:{key}")
            memory = metrics["memory"]
            self.assertIsInstance(memory, dict, msg=str(eval_dir))
            self.assertEqual(memory["extractor"]["extractor_id"], MNIST_EXTRACTOR_ID)
            self.assertEqual(memory["neighbor_k"], 1)
            group_label = memory["sample_group"]
            self.assertIn(group_label, memory["groups"])
            self.assertIn("distance_stats", memory["groups"][group_label])
            self.assertIn("memory", memory["groups"][group_label])
            self.assertGreaterEqual(metrics["timings"]["memory_s"], 0.0)
            for rel_name in (
                "memory.json",
                "memory_distances.npz",
                "memory_distances.png",
                "memory_examples.png",
                "library_verification.json",
            ):
                path = eval_dir / rel_name
                self.assertTrue(path.is_file(), msg=str(path))
                self.assertGreater(path.stat().st_size, 0)
            reference_cache = memory["reference_cache"]
            cache_status = reference_cache["cache_status"]
            self.assertIn(cache_status, ("created", "rebuilt", "hit"))
            cache_status_counts[cache_status] = (
                cache_status_counts.get(cache_status, 0) + 1
            )
            cache_dirs.add(reference_cache["cache_dir"])
            self.assertTrue(Path(reference_cache["cache_dir"]).is_dir())
            self.assertTrue(
                str(reference_cache["cache_dir"]).startswith(
                    str(self.output_root / "cache" / "memory" / "mnist")
                )
            )
            self.assertTrue(reference_cache["files"]["train_features"]["sha256"])
            self.assertTrue(reference_cache["heldout_distances_sha256"])
            eval_sample_dirs.add(str(metrics["sample_run_dir"]))
        self.assertEqual(len(cache_dirs), 1)
        self.assertEqual(cache_status_counts.get("created", 0), 1)
        self.assertEqual(cache_status_counts.get("hit", 0), len(eval_dirs) - 1)
        self.assertEqual(eval_sample_dirs, {str(path) for path in sample_dirs})
        self.assertEqual(
            {eval_dir.name for eval_dir in eval_dirs},
            {
                make_full_eval_id(
                    dataset="mnist",
                    dim=self.dim,
                    seed=self.seed,
                    flow_id=manifest["flow_id"],
                    group=manifest["group"],
                    alpha=manifest.get("alpha")
                    if manifest["group"] in ("F", "E")
                    else None,
                    sample_seed=self.sample_seed,
                    n_samples=self.n_samples,
                    split="val",
                )
                for manifest in manifests.values()
            },
        )

        manifest_rows = read_manifest_tsv(
            self.logs_root / self.job_tag / "manifest.tsv"
        )
        stages = [row["stage"] for row in manifest_rows]
        self.assertIn("extractor", stages)
        self.assertGreaterEqual(stages.count("flow"), 4)
        self.assertGreaterEqual(stages.count("sample"), 14)
        self.assertGreaterEqual(stages.count("evaluate"), 14)
        for row in manifest_rows:
            self.assertEqual(row["job_tag"], self.job_tag)
            self.assertTrue(row["worker"])
            self.assertTrue(row["worker"].startswith("0"))

        # Resume skips existing training/sampling/evaluation without touching files.
        flow_snapshot = {
            flow_id: _snapshot_tree(self._flow_dir(flow_id))
            for flow_id in expected_flow_ids
        }
        sample_snapshot = {
            str(run_dir): _snapshot_tree(run_dir) for run_dir in sample_dirs
        }
        eval_snapshot = {str(run_dir): _snapshot_tree(run_dir) for run_dir in eval_dirs}
        cache_root = next(iter(cache_dirs))
        cache_snapshot = _snapshot_tree(Path(cache_root))
        protocol_bytes = protocol_path.read_bytes()
        protocol_mtime = protocol_path.stat().st_mtime_ns
        code, stdout, stderr = run_main(self.full_args)
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        for flow_id, snapshot in flow_snapshot.items():
            self.assertEqual(
                _snapshot_tree(self._flow_dir(flow_id)),
                snapshot,
                msg=f"flow retrained on resume: {flow_id}",
            )
        for path, snapshot in sample_snapshot.items():
            self.assertEqual(_snapshot_tree(Path(path)), snapshot, msg=path)
        for path, snapshot in eval_snapshot.items():
            self.assertEqual(_snapshot_tree(Path(path)), snapshot, msg=path)
        self.assertEqual(_snapshot_tree(Path(cache_root)), cache_snapshot)
        self.assertEqual(protocol_path.read_bytes(), protocol_bytes)
        self.assertEqual(protocol_path.stat().st_mtime_ns, protocol_mtime)

    def test_03_read_only_full_summary_tables_pairs_aggregates_and_figures(
        self,
    ) -> None:
        summary_args = [
            "summary",
            "--preset",
            "mnist-full",
            "--output-root",
            str(self.output_root),
            "--analysis-root",
            str(self.analysis_root),
            "--split",
            "val",
            "--png-max-images",
            "4",
        ]
        before = _snapshot_tree(self.output_root)
        code, stdout, stderr = run_main(summary_args)
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        self.assertIn("preset=mnist-full", stdout)
        self.assertIn("mnist_full", stdout)
        after_first = _snapshot_tree(self.output_root)
        if after_first != before:
            changed = sorted(
                key
                for key in set(before) | set(after_first)
                if before.get(key) != after_first.get(key)
            )
            self.fail(f"summary modified output tree: {changed[:10]}")
        report_dir = self.analysis_root / "mnist_full"
        first_files = {
            str(path.relative_to(report_dir)): path.read_bytes()
            for path in sorted(report_dir.rglob("*"))
            if path.is_file()
        }
        code, stdout, stderr = run_main(summary_args)
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        self.assertEqual(_snapshot_tree(self.output_root), before)
        second_files = {
            str(path.relative_to(report_dir)): path.read_bytes()
            for path in sorted(report_dir.rglob("*"))
            if path.is_file()
        }
        self.assertEqual(set(first_files), set(second_files))
        for rel_path, content in first_files.items():
            self.assertEqual(second_files[rel_path], content, msg=rel_path)

        summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["preset"], "mnist-full")
        self.assertEqual(summary["dataset"], "mnist")
        self.assertEqual(summary["split"], "val")
        self.assertEqual(summary["protocol"]["dims"], [self.dim])
        self.assertFalse(summary["nll_policy"]["cross_configuration_nll_ranking"])
        for name in (
            "summary.json",
            "metrics_table.csv",
            "paired_differences.csv",
            "paired_differences_alpha1.csv",
            "paired_aggregates.csv",
            "paired_primary_aggregates.csv",
            "fallback_summary.csv",
            "resources.csv",
            "codec_reconstruction.csv",
            "shared_id_checks.csv",
            "paired_fid_differences.png",
        ):
            path = report_dir / name
            self.assertTrue(path.is_file(), msg=name)
            self.assertGreater(path.stat().st_size, 0, msg=name)
        self.assertGreaterEqual(len(summary["paired_grids"]), 3)
        for rel_path in summary["paired_grids"]:
            self.assertTrue((report_dir / rel_path).is_file(), msg=rel_path)
        self.assertEqual(summary["anomalies"], [])
        self.assertEqual(summary["missing"], [])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(summary["not_evaluable"], [])
        self.assertEqual(summary["paired_fid_plot"], "paired_fid_differences.png")

        rows = summary["rows"]
        self.assertEqual(len(rows), 14)
        row_keys = {
            (row["group"], row["variance"], row["match_mode"], row["alpha"])
            for row in rows
        }
        self.assertEqual(
            row_keys,
            {
                ("A", 0.0, None, None),
                ("B", 0.001, None, None),
                ("C", 0.001, None, None),
                ("F", 0.001, None, 0.0),
                ("F", 0.001, None, 1.0),
                ("pca_B", 0.001, None, 1.0),
                ("D", 0.001, "matched_energy", None),
                ("E", 0.001, "matched_energy", 0.0),
                ("E", 0.001, "matched_energy", 1.0),
                ("pca_D", 0.001, "matched_energy", 1.0),
                ("D", 0.001, "matched_variance", None),
                ("E", 0.001, "matched_variance", 0.0),
                ("E", 0.001, "matched_variance", 1.0),
                ("pca_D", 0.001, "matched_variance", 1.0),
            },
        )
        for row in rows:
            self.assertTrue(row["finite"], msg=str(row))
            for metric in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
            ):
                self.assertTrue(
                    np.isfinite(row[metric]), msg=f"{row['group']}:{metric}"
                )
            self.assertEqual(row["d_used"], 2)
            self.assertAlmostEqual(row["relative_codim"], 0.5)
            self.assertEqual(row["rounding_rule"], "round")
            self.assertEqual(row["extractor_id"], MNIST_EXTRACTOR_ID)
            self.assertTrue(row["sample_run_id"])
            self.assertTrue(row["evaluation_run_id"])
            self.assertTrue(row["timings"])
        self.assertAlmostEqual(
            next(
                row
                for row in rows
                if row["group"] == "D" and row["match_mode"] == "matched_energy"
            )["actual_directional_variance"],
            0.002,
        )
        self.assertAlmostEqual(
            next(
                row
                for row in rows
                if row["group"] == "D" and row["match_mode"] == "matched_variance"
            )["actual_directional_variance"],
            0.001,
        )
        for row in rows:
            if row["group"] in ("F", "E", "pca_B", "pca_D"):
                self.assertEqual(row["fallback_count"], self.n_samples)
                self.assertEqual(row["fallback_fraction"], 1.0)
                self.assertEqual(row["fallback_counts"]["too_far"], self.n_samples)

        # Paired differences: verify formulas directly from rows.
        lookup = {
            (row["group"], row["variance"], row["match_mode"], row["alpha"]): row
            for row in rows
        }
        paired = summary["paired_differences"]
        self.assertEqual(len(paired), 17)
        expected_pairs = {
            "B-A",
            "C-B",
            "C-A",
            "D-B",
            "E-F",
            "E-D",
            "F-C",
            "F-B",
        }
        self.assertEqual({entry["pair"] for entry in paired}, expected_pairs)
        for entry in paired:
            self.assertEqual(entry["status"], "ok", msg=str(entry))
            left_key = (
                entry["group_left"],
                entry["variance"] if entry["group_left"] != "A" else 0.0,
                entry["match_mode"]
                if entry["group_left"] in ("D", "E", "pca_D")
                else None,
                entry["alpha"] if entry["group_left"] in ("E", "F") else None,
            )
            right_key = (
                entry["group_right"],
                entry["variance"] if entry["group_right"] != "A" else 0.0,
                entry["match_mode"]
                if entry["group_right"] in ("D", "E", "pca_D")
                else None,
                entry["alpha"] if entry["group_right"] in ("E", "F") else None,
            )
            left_row = lookup[left_key]
            right_row = lookup[right_key]
            for metric in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
            ):
                self.assertAlmostEqual(
                    entry[f"diff_{metric}"],
                    float(left_row[metric]) - float(right_row[metric]),
                    places=10,
                    msg=f"{entry['pair']}:{metric}",
                )
        # Fallback keeps samples: E(alpha=0)==D and F(alpha=0)==B => 0 deltas.
        for entry in paired:
            if entry["pair"] in ("E-D", "F-B") and entry["alpha"] == 0.0:
                self.assertAlmostEqual(entry["diff_frechet_distance"], 0.0, places=10)
                self.assertAlmostEqual(entry["diff_precision"], 0.0, places=10)
        primary = summary["paired_primary_differences"]
        self.assertEqual(len(primary), 11)
        self.assertTrue(all(entry["primary"] for entry in primary))
        for entry in primary:
            if entry["pair"] in ("E-F", "E-D", "F-C", "F-B"):
                self.assertEqual(entry["alpha"], 1.0)
        self.assertEqual({entry["pair"] for entry in primary}, expected_pairs)

        # Aggregated statistics and paired aggregates.
        aggregates = summary["aggregate_statistics"]
        b_agg = next(
            entry
            for entry in aggregates
            if entry["group"] == "B"
            and entry["D"] == self.dim
            and entry["variance"] == 0.001
        )
        b_row = lookup[("B", 0.001, None, None)]
        self.assertEqual(b_agg["n_seeds"], 1)
        self.assertEqual(b_agg["sd"]["frechet_distance"], 0.0)
        self.assertAlmostEqual(
            b_agg["mean"]["frechet_distance"], b_row["frechet_distance"]
        )
        self.assertAlmostEqual(b_agg["mean"]["precision"], b_row["precision"])
        paired_aggs = summary["paired_aggregates"]
        self.assertTrue(paired_aggs)
        for entry in paired_aggs:
            self.assertIn("frechet_distance", entry["metrics"])
            self.assertGreaterEqual(entry["n_seeds"], 1)

        fallback = summary["fallback_summary"]
        e_fallback = next(
            entry
            for entry in fallback
            if entry["group"] == "E"
            and entry["match_mode"] == "matched_energy"
            and entry["alpha"] == 1.0
        )
        self.assertEqual(e_fallback["fallback_count"], self.n_samples)
        self.assertEqual(e_fallback["total_samples"], self.n_samples)
        self.assertEqual(e_fallback["too_far_count"], self.n_samples)
        self.assertAlmostEqual(e_fallback["too_far_fraction"], 1.0)
        self.assertAlmostEqual(e_fallback["fallback_fraction_mean"], 1.0)
        b_fallback = next(
            entry
            for entry in fallback
            if entry["group"] == "B" and entry["variance"] == 0.001
        )
        self.assertEqual(b_fallback["fallback_count"], 0)
        self.assertEqual(b_fallback["total_samples"], self.n_samples)

        checks = summary["shared_id_checks"]
        self.assertTrue(checks)
        self.assertTrue(all(check["ok"] for check in checks), msg=str(checks))
        self.assertEqual(summary["shared_id_violations"], [])
        self.assertTrue(summary["codec_reconstruction"])
        self.assertTrue(summary["resources"])
        self.assertTrue(summary["resource_summary"])
        inventory_stages = {item["stage"] for item in summary["run_inventory"]}
        self.assertTrue(
            {"extractor", "codec", "geometry", "flow", "sample", "evaluate"}
            <= inventory_stages
        )
        self.assertEqual(summary["status_summary"]["failed"], 0)
        self.assertEqual(summary["status_summary"]["missing"], 0)

    def test_04_aggregate_helpers_multi_seed_mean_and_sd(self) -> None:
        rows = []
        for seed, fid, precision, fallback_fraction in (
            (0, 1.0, 0.2, 0.1),
            (1, 3.0, 0.4, 0.3),
        ):
            rows.append(
                {
                    "D": 4,
                    "seed": seed,
                    "variance": 0.001,
                    "match_mode": None,
                    "group": "B",
                    "alpha": None,
                    "finite": True,
                    "frechet_distance": fid,
                    "precision": precision,
                    "recall": 0.5,
                    "coverage": 0.5,
                    "reconstruction_frechet_distance": 0.2,
                    "fallback_fraction": fallback_fraction,
                    "actual_directional_variance": 0.001,
                    "sig2_actual": 0.001,
                    "expected_mean_squared_perturbation": 0.004,
                    "empirical_mean_squared_perturbation": 0.004,
                    "empirical_directional_variance": 0.001,
                    "relative_codim": 0.5,
                    "sample_status": "ok",
                    "evaluation_status": "ok",
                }
            )
        aggregates = aggregate_full_rows(rows, seeds=[0, 1, 2])
        self.assertEqual(len(aggregates), 1)
        entry = aggregates[0]
        self.assertEqual(entry["seeds"], [0, 1])
        self.assertEqual(entry["missing_seeds"], [2])
        self.assertEqual(entry["n_seeds"], 2)
        self.assertAlmostEqual(entry["mean"]["frechet_distance"], 2.0)
        self.assertAlmostEqual(entry["sd"]["frechet_distance"], float(np.sqrt(2.0)))
        self.assertAlmostEqual(entry["mean"]["precision"], 0.3)
        self.assertAlmostEqual(entry["sd"]["precision"], float(np.sqrt(0.02)))
        self.assertAlmostEqual(entry["mean"]["fallback_fraction"], 0.2)
        self.assertEqual(
            entry["metrics"]["frechet_distance"]["by_seed"][0],
            {"seed": 0, "value": 1.0},
        )
        differences = [
            {
                "D": 4,
                "seed": seed,
                "split": "val",
                "variance": 0.001,
                "match_mode": None,
                "pair": "B-A",
                "alpha": None,
                "status": "ok",
                "diff_frechet_distance": value,
                "diff_precision": value / 10.0,
                "diff_recall": 0.0,
                "diff_coverage": 0.0,
                "diff_reconstruction_frechet_distance": 0.0,
            }
            for seed, value in ((0, -1.0), (1, -3.0))
        ]
        paired = aggregate_paired_differences(differences, split="val")
        self.assertEqual(len(paired), 1)
        self.assertAlmostEqual(paired[0]["metrics"]["frechet_distance"]["mean"], -2.0)
        self.assertAlmostEqual(
            paired[0]["metrics"]["frechet_distance"]["sd"], float(np.sqrt(2.0))
        )
        self.assertEqual(paired[0]["seeds"], [0, 1])

    def test_02_dry_run_sharding_and_test_split_guard(self) -> None:
        dry_root = self.tmp / "dry_outputs"
        dry_logs = self.tmp / "dry_logs"
        dry_analysis = self.tmp / "dry_analysis"
        base = [
            "run",
            "--preset",
            "mnist-full",
            "--dataset",
            "mnist",
            "--dims",
            "4,6",
            "--seeds",
            "0,1",
            "--variances",
            "0,0.001",
            "--dry-run",
            "--output-root",
            str(dry_root),
            "--logs-root",
            str(dry_logs),
            "--analysis-root",
            str(dry_analysis),
            "--device",
            "cpu",
        ]
        code0, out0, err0 = run_main(
            [*base, "--worker-index", "0", "--num-workers", "2"]
        )
        code1, out1, err1 = run_main(
            [*base, "--worker-index", "1", "--num-workers", "2"]
        )
        self.assertEqual(code0, 0, msg=err0)
        self.assertEqual(code1, 0, msg=err1)
        self.assertIn("dry_run", out0)
        self.assertIn("D=4 seed=0", out0)
        self.assertIn("D=6 seed=0", out0)
        self.assertNotIn("D=4 seed=1", out0)
        self.assertIn("D=4 seed=1", out1)
        self.assertIn("D=6 seed=1", out1)
        self.assertNotIn("D=4 seed=0", out1)
        self.assertFalse(dry_root.exists())

        bad_root = self.tmp / "bad_split_outputs"
        bad_logs = self.tmp / "bad_split_logs"
        bad_analysis = self.tmp / "bad_split_analysis"
        code, stdout, stderr = run_main(
            [
                *self._make_full_args(
                    overrides={"--split": "test"},
                    output_root=bad_root,
                    logs_root=bad_logs,
                    analysis_root=bad_analysis,
                )
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("evaluate-test", stdout + stderr)
        self.assertFalse((bad_root / "protocols" / f"{PROTOCOL_NAME}.json").exists())

    def test_05_evaluate_test_stage_is_explicit_final_evaluation(self) -> None:
        test_root = self.tmp / "test_split_outputs"
        test_logs = self.tmp / "test_split_logs"
        test_analysis = self.tmp / "test_split_analysis"
        extractor_dir = self.layout.extractor_dir(MNIST_EXTRACTOR_ID)
        args = self._make_full_args(
            overrides={
                "--variances": "0",
                "--match-modes": "matched_energy",
                "--alphas": "0,1",
                "--codec-dir": str(self.codec_dir),
                "--extractor-dir": str(extractor_dir),
                "--output-root": str(test_root),
                "--logs-root": str(test_logs),
                "--analysis-root": str(test_analysis),
                "--job-tag": "split_test_job",
            },
            extra=["--evaluate-test"],
        )
        if "--skip-summary" in args:
            args.remove("--skip-summary")
        code, stdout, stderr = run_main(args)
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        test_layout = Layout(test_root)
        test_protocol = load_protocol(test_layout.protocol_path(PROTOCOL_NAME))
        self.assertEqual(test_protocol["split"]["selection_split"], "val")
        self.assertTrue(test_protocol["split"]["test_only_final"])
        self.assertEqual(
            test_protocol["split"]["test_evaluation_flag"], "--evaluate-test"
        )
        self.assertEqual(
            test_protocol["runtime_overrides"]["codec_dir"], str(self.codec_dir)
        )
        flow_a = default_flow_id("mnist", self.dim, self.seed)
        base_id = make_base_batch_id(self.dim, self.n_samples, self.sample_seed)
        y_id = make_y_batch_id(flow_a, base_id)
        sample_dirs = {}
        for split_name in ("val", "test"):
            sample_dir = test_layout.sample_dir(
                "mnist",
                self.dim,
                self.seed,
                flow_a,
                y_id,
                make_sample_artifact_id("A", split_name),
            )
            report = verify_run(sample_dir)
            self.assertTrue(report["ok"], msg=str(report["problems"]))
            manifest = load_manifest(sample_dir)
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["split"], split_name)
            sample_dirs[split_name] = sample_dir
        eval_root = (
            test_layout.root
            / "evaluation"
            / "mnist"
            / f"D_{self.dim}"
            / f"seed_{self.seed}"
        )
        eval_dirs = sorted(path for path in eval_root.iterdir() if path.is_dir())
        self.assertEqual(len(eval_dirs), 2)
        eval_splits = {}
        for eval_dir in eval_dirs:
            self.assertTrue(verify_run(eval_dir)["ok"])
            metrics = json.loads(
                (eval_dir / "metrics.json").read_text(encoding="utf-8")
            )
            eval_splits[metrics["split"]] = metrics
            self.assertEqual(
                eval_dir.name,
                make_full_eval_id(
                    dataset="mnist",
                    dim=self.dim,
                    seed=self.seed,
                    flow_id=flow_a,
                    group="A",
                    alpha=None,
                    sample_seed=self.sample_seed,
                    n_samples=self.n_samples,
                    split=metrics["split"],
                ),
            )
        self.assertEqual(set(eval_splits), {"val", "test"})
        self.assertEqual(eval_splits["val"]["n_reference_samples"], 6)
        self.assertEqual(eval_splits["test"]["n_reference_samples"], 4)
        val_summary = json.loads(
            (test_analysis / "mnist_full" / "summary.json").read_text(encoding="utf-8")
        )
        test_summary = json.loads(
            (test_analysis / "mnist_full_test" / "summary.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(val_summary["split"], "val")
        self.assertEqual(test_summary["split"], "test")
        self.assertEqual(len(val_summary["rows"]), 1)
        self.assertEqual(len(test_summary["rows"]), 1)
        self.assertEqual(val_summary["anomalies"], [])
        self.assertEqual(test_summary["anomalies"], [])
        self.assertEqual(val_summary["protocol"]["selection"]["selection_split"], "val")
        self.assertEqual(
            test_summary["protocol"]["selection"]["selection_split"], "val"
        )
        self.assertTrue(all(item["split"] == "test" for item in test_summary["rows"]))

    def test_06_not_evaluable_geometry_keeps_abc_and_reports_reasons(self) -> None:
        output_root = self.tmp / "noeval_outputs"
        logs_root = self.tmp / "noeval_logs"
        analysis_root = self.tmp / "noeval_analysis"
        geometry_dir, geometry_id, _ = write_geometry_run(
            output_root,
            self.codec_dir,
            dataset="mnist",
            dim=self.dim,
            seed=self.seed,
            tangent_dim=self.dim,
            k_values=(6, 12),
            reference_k=12,
            status="not_evaluable",
            reason="intrinsic dimension equals ambient dimension",
        )
        extractor_dir = self.layout.extractor_dir(MNIST_EXTRACTOR_ID)
        args = self._make_full_args(
            overrides={
                "--variances": "0,0.001",
                "--codec-dir": str(self.codec_dir),
                "--extractor-dir": str(extractor_dir),
                "--geometry-dir": str(geometry_dir),
                "--output-root": str(output_root),
                "--logs-root": str(logs_root),
                "--analysis-root": str(analysis_root),
                "--job-tag": "noeval_job",
            }
        )
        if "--skip-summary" in args:
            args.remove("--skip-summary")
        code, stdout, stderr = run_main(args)
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        layout = Layout(output_root)
        flow_root = (
            layout.root / "flows" / "mnist" / f"D_{self.dim}" / f"seed_{self.seed}"
        )
        flow_ids = {path.name for path in flow_root.iterdir()}
        self.assertEqual(
            flow_ids,
            {
                default_flow_id("mnist", self.dim, self.seed),
                default_flow_id(
                    "mnist", self.dim, self.seed, inflation="iid", sig2=0.001
                ),
            },
        )
        sample_root = (
            layout.root / "samples" / "mnist" / f"D_{self.dim}" / f"seed_{self.seed}"
        )
        sample_dirs = sorted(path.parent for path in sample_root.rglob("manifest.json"))
        self.assertEqual(len(sample_dirs), 3)
        groups = {load_manifest(path)["group"] for path in sample_dirs}
        self.assertEqual(groups, {"A", "B", "C"})
        eval_root = (
            layout.root / "evaluation" / "mnist" / f"D_{self.dim}" / f"seed_{self.seed}"
        )
        self.assertEqual(
            len([path for path in eval_root.iterdir() if path.is_dir()]), 3
        )
        report_dir = analysis_root / "mnist_full"
        summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual({row["group"] for row in summary["rows"]}, {"A", "B", "C"})
        self.assertEqual(summary["anomalies"], [])
        self.assertEqual(summary["missing"], [])
        self.assertEqual(summary["failed"], [])
        self.assertGreaterEqual(len(summary["not_evaluable"]), 5)
        skipped_groups = {
            entry["group"]
            for entry in summary["not_evaluable"]
            if entry.get("kind") == "skipped_group"
        }
        self.assertEqual(skipped_groups, {"F", "pca_B", "D", "E", "pca_D"})
        for entry in summary["not_evaluable"]:
            self.assertIn(
                "intrinsic dimension equals ambient dimension", entry["reason"]
            )
        geometry_entries = [
            entry
            for entry in summary["not_evaluable"]
            if entry.get("kind") == "geometry"
        ]
        self.assertTrue(geometry_entries)
        self.assertEqual(geometry_entries[0]["run_id"], geometry_id)
        paired = summary["paired_differences"]
        status_by_pair = {
            entry["pair"]: entry["status"]
            for entry in paired
            if entry["alpha"] in (None, 1.0)
        }
        self.assertEqual(status_by_pair["B-A"], "ok")
        self.assertEqual(status_by_pair["C-B"], "ok")
        self.assertEqual(status_by_pair["C-A"], "ok")
        self.assertEqual(status_by_pair["F-C"], "not_evaluable")
        self.assertEqual(status_by_pair["F-B"], "not_evaluable")
        self.assertEqual(status_by_pair["E-F"], "not_evaluable")
        self.assertEqual(status_by_pair["E-D"], "not_evaluable")
        self.assertEqual(status_by_pair["D-B"], "not_evaluable")
        self.assertEqual(
            summary["status_summary"]["not_evaluable_expected"],
            len(summary["not_evaluable"]),
        )
        # check reports not_evaluable without silently calling it ok.
        check_report_path = self.tmp / "noeval_check.json"
        code, stdout, stderr = run_main(
            [
                "check",
                "--output-root",
                str(output_root),
                "--report-path",
                str(check_report_path),
            ]
        )
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        self.assertIn("status=not_evaluable", stdout)
        self.assertIn("not_evaluable", stdout)
        check_report = json.loads(check_report_path.read_text(encoding="utf-8"))
        self.assertEqual(check_report["status"], "not_evaluable")
        self.assertTrue(check_report["ok"])
        self.assertFalse(check_report["clean"])
        self.assertEqual(check_report["problems"], [])
        self.assertTrue(check_report["not_evaluable"])
        strict_code, strict_stdout, _strict_stderr = run_main(
            [
                "check",
                "--output-root",
                str(output_root),
                "--strict",
            ]
        )
        self.assertNotEqual(strict_code, 0)
        self.assertIn("status=not_evaluable", strict_stdout)

    def test_07_check_and_summary_localize_missing_corrupt_and_shared_id(self) -> None:
        healthy_report = self.tmp / "healthy_check.json"
        code, stdout, stderr = run_main(
            [
                "check",
                "--output-root",
                str(self.output_root),
                "--report-path",
                str(healthy_report),
                "--strict",
            ]
        )
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        healthy = json.loads(healthy_report.read_text(encoding="utf-8"))
        self.assertEqual(healthy["status"], "ok")
        self.assertTrue(healthy["ok"])
        self.assertTrue(healthy["clean"])
        self.assertEqual(healthy["problems"], [])
        self.assertEqual(healthy["not_evaluable"], [])

        faulty_root = self.tmp / "faulty_outputs"
        shutil.copytree(self.output_root, faulty_root)
        faulty_layout = Layout(faulty_root)
        flow_b = default_flow_id(
            "mnist", self.dim, self.seed, inflation="iid", sig2=0.001
        )
        flow_d_energy = default_flow_id(
            "mnist", self.dim, self.seed, inflation="nid", sig2=0.002
        )
        base_id = make_base_batch_id(self.dim, self.n_samples, self.sample_seed)
        sample_a_dir = faulty_layout.sample_dir(
            "mnist",
            self.dim,
            self.seed,
            default_flow_id("mnist", self.dim, self.seed),
            make_y_batch_id(default_flow_id("mnist", self.dim, self.seed), base_id),
            make_sample_artifact_id("A", "val"),
        )
        sample_c_dir = faulty_layout.sample_dir(
            "mnist",
            self.dim,
            self.seed,
            flow_b,
            make_y_batch_id(flow_b, base_id),
            make_sample_artifact_id("C", "val"),
        )
        sample_pca_b_dir = faulty_layout.sample_dir(
            "mnist",
            self.dim,
            self.seed,
            flow_b,
            make_y_batch_id(flow_b, base_id),
            make_sample_artifact_id("pca_B", "val"),
        )
        flow_checkpoint = (
            faulty_layout.flow_dir("mnist", self.dim, self.seed, flow_d_energy)
            / "checkpoint_best.pt"
        )
        self.assertTrue(flow_checkpoint.is_file())
        flow_checkpoint.unlink()
        corrupt_image_path = sample_a_dir / "generated_images.npy"
        corrupt_image_path.write_bytes(b"corrupted")
        shutil.rmtree(sample_pca_b_dir)
        # Shared y-batch violation on sample C.
        config_path = sample_c_dir / "config.json"
        config_doc = json.loads(config_path.read_text(encoding="utf-8"))
        config_doc["config"]["y_batch_id"] = "y_bad_batch"
        config_path.write_text(json.dumps(config_doc), encoding="utf-8")
        manifest_path = sample_c_dir / "manifest.json"
        manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_doc["y_batch_id"] = "y_bad_batch"
        manifest_path.write_text(json.dumps(manifest_doc), encoding="utf-8")

        faulty_analysis = self.tmp / "faulty_analysis"
        before = _snapshot_tree(faulty_root)
        code, stdout, stderr = run_main(
            [
                "summary",
                "--preset",
                "mnist-full",
                "--output-root",
                str(faulty_root),
                "--analysis-root",
                str(faulty_analysis),
                "--png-max-images",
                "4",
            ]
        )
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        self.assertEqual(_snapshot_tree(faulty_root), before)
        summary = json.loads(
            (faulty_analysis / "mnist_full" / "summary.json").read_text(
                encoding="utf-8"
            )
        )
        anomalies = summary["anomalies"]
        self.assertTrue(anomalies)
        self.assertTrue(summary["missing"])
        self.assertTrue(summary["invalid"])
        flow_problems = [
            item
            for item in anomalies
            if item.get("run_id") == flow_d_energy
            and any(
                str(problem.get("path")) == str(flow_checkpoint)
                for problem in (item.get("problems") or [])
            )
        ]
        self.assertTrue(flow_problems, msg=str(anomalies))
        corrupt_sample_run_id = "sample_A_mnist_D4_seed0_sample_seed3_n4_val"
        corrupt_problems = [
            item
            for item in anomalies
            if item.get("run_id") == corrupt_sample_run_id
            and item.get("run_dir") == str(sample_a_dir)
            and any(
                "generated_images.npy" in str(problem.get("path"))
                for problem in (item.get("problems") or [])
            )
        ]
        self.assertTrue(corrupt_problems, msg=str(anomalies))
        missing_problems = [
            item
            for item in anomalies
            if item.get("kind") == "missing_sample"
            and item.get("run_dir") == str(sample_pca_b_dir)
        ]
        self.assertTrue(missing_problems, msg=str(anomalies))
        shared_problems = [
            item
            for item in anomalies
            if item.get("kind") == "shared_id_violation"
            and item.get("run_dir") == str(sample_c_dir)
        ]
        self.assertTrue(shared_problems, msg=str(anomalies))
        self.assertTrue(
            any(check.get("ok") is False for check in summary["shared_id_checks"])
        )
        self.assertTrue(
            any(
                not row["finite"] and row["sample_run_dir"] == str(sample_a_dir)
                for row in summary["rows"]
            )
        )

        faulty_check_path = self.tmp / "faulty_check.json"
        code, stdout, stderr = run_main(
            [
                "check",
                "--output-root",
                str(faulty_root),
                "--report-path",
                str(faulty_check_path),
                "--strict",
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("problem", stdout)
        self.assertIn(flow_d_energy, stdout)
        self.assertIn(corrupt_sample_run_id, stdout)
        report = json.loads(faulty_check_path.read_text(encoding="utf-8"))
        self.assertFalse(report["ok"])
        self.assertFalse(report["clean"])
        self.assertTrue(report["problems"])
        self.assertTrue(report["missing"])
        self.assertTrue(report["shared_id_violations"])
        localized_flow = [
            item
            for item in report["problems"]
            if item.get("run_id") == flow_d_energy
            and any(
                str(problem.get("path")) == str(flow_checkpoint)
                for problem in (item.get("problems") or [])
            )
        ]
        self.assertTrue(localized_flow, msg=str(report["problems"]))
        localized_corrupt = [
            item
            for item in report["problems"]
            if item.get("run_id") == corrupt_sample_run_id
            and any(
                "generated_images.npy" in str(problem.get("path"))
                for problem in (item.get("problems") or [])
            )
        ]
        self.assertTrue(localized_corrupt, msg=str(report["problems"]))
        localized_missing = [
            item
            for item in report["problems"]
            if item.get("kind") == "missing_sample"
            and item.get("run_dir") == str(sample_pca_b_dir)
            and item.get("run_id")
            == make_sample_run_id(
                "pca_B",
                "mnist",
                self.dim,
                self.seed,
                self.sample_seed,
                self.n_samples,
                "val",
            )
        ]
        self.assertTrue(localized_missing, msg=str(report["problems"]))
        localized_shared = [
            item
            for item in report["problems"]
            if item.get("kind") == "shared_id_violation"
            and item.get("run_dir") == str(sample_c_dir)
        ]
        self.assertTrue(localized_shared, msg=str(report["problems"]))
        self.assertTrue(report["failed"] or report["missing"] or report["invalid"])

    def test_08_missing_protocol_is_reported_not_silent(self) -> None:
        empty_root = self.tmp / "empty_outputs"
        empty_root.mkdir()
        report_path = self.tmp / "empty_check.json"
        code, stdout, _stderr = run_main(
            [
                "check",
                "--output-root",
                str(empty_root),
                "--report-path",
                str(report_path),
                "--strict",
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("missing_protocol", stdout)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertFalse(report["ok"])
        self.assertEqual(report["status"], "failed")
        self.assertTrue(
            any(problem["kind"] == "missing_protocol" for problem in report["problems"])
        )


class LsfScriptTest(unittest.TestCase):
    def test_script_syntax_bsub_directives_and_dry_run(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        script = repo_root / "scripts" / "image_generation" / "run_mnist_full.sh"
        self.assertTrue(script.is_file())
        content = script.read_text(encoding="utf-8")
        self.assertIn("#BSUB -q gpu", content)
        self.assertIn('#BSUB -gpu "num=1', content)
        self.assertIn("#BSUB -oo logs/lsf/", content)
        self.assertIn("#BSUB -eo logs/lsf/", content)
        for excluded in ("gpu09", "gpu10", "gpu14", "gpu15", "gpu16", "gpu17", "gpu18"):
            self.assertIn(excluded, content)
        helper = (
            repo_root / "scripts" / "image_generation" / "full_experiment_common.sh"
        )
        self.assertTrue(helper.is_file())
        self.assertIn("full_experiment_common.sh", content)
        helper_content = helper.read_text(encoding="utf-8")
        self.assertIn("w${worker_index}.log", helper_content)
        self.assertIn("w${worker_index}_check.log", helper_content)
        self.assertIn("w${worker_index}_check.json", helper_content)
        self.assertNotIn("_mnist_full.log", helper_content)
        for syntax_script in (script, helper):
            syntax = subprocess.run(
                ["bash", "-n", str(syntax_script)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(syntax.returncode, 0, msg=syntax.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                **__import__("os").environ,
                "OUTPUT_ROOT": str(root / "out"),
                "ANALYSIS_ROOT": str(root / "analysis"),
                "LOGS_ROOT": str(root / "logs"),
                "PYTHON_BIN": "/bin/true",
            }
            result = subprocess.run(
                [
                    "bash",
                    str(script),
                    "--dry-run",
                    "--worker-index",
                    "1",
                    "--worker-count",
                    "3",
                    "--variances",
                    "0,0.001",
                ],
                capture_output=True,
                text=True,
                env=env,
                cwd=str(repo_root),
                check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("dry_run", result.stdout)
            self.assertIn("mnist-full", result.stdout)
            self.assertIn("--worker-index 1", result.stdout)
            self.assertIn("--num-workers 3", result.stdout)
            self.assertIn("--skip-existing", result.stdout)
            self.assertIn("--variances 0,0.001", result.stdout)
            self.assertFalse((root / "out").exists())
            self.assertFalse((root / "analysis").exists())
            self.assertFalse((root / "logs").exists())

            # Non-dry-run writes the AGENTS-compliant worker log name.
            fake_repo = root / "fake_repo"
            fake_repo.mkdir()
            run_env = {
                **env,
                "REPO_ROOT": str(fake_repo),
                "LSB_JOBNAME": "mnist_script_test",
                "LSB_JOBID": "4242",
                "RUN_CHECK": "0",
            }
            run = subprocess.run(
                [
                    "bash",
                    str(script),
                    "--worker-index",
                    "0",
                    "--worker-count",
                    "1",
                ],
                capture_output=True,
                text=True,
                env=run_env,
                cwd=str(repo_root),
                check=False,
            )
            self.assertEqual(run.returncode, 0, msg=run.stderr + run.stdout)
            job_log_dir = root / "logs" / "mnist_script_test_4242"
            self.assertTrue((job_log_dir / "w0.log").is_file())
            self.assertFalse((job_log_dir / "w0_mnist_full.log").exists())


if __name__ == "__main__":
    unittest.main()
