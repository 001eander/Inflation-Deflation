"""Tests for the CIFAR-10 full preset: protocol, orchestration, summary and audit."""

from __future__ import annotations

import json
import os
import pickle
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
from image_generation.data import DEFAULT_DATA_ROOT
from image_generation.features import (
    CIFAR10_INCEPTION_EXTRACTOR_ID,
    DEFAULT_INCEPTION_WEIGHTS_PATH,
    INCEPTION_FEATURE_DIM,
    INCEPTION_WEIGHTS_SHA256,
    validate_inception_weights,
)
from image_generation.flows import default_flow_id
from image_generation.protocol import (
    CIFAR10_FULL_ALPHAS,
    CIFAR10_FULL_DIMS,
    CIFAR10_FULL_INITIAL_VARIANCES,
    CIFAR10_FULL_MATCH_MODES,
    CIFAR10_FULL_SEEDS,
    PROTOCOL_NAME_CIFAR10_FULL,
    ProtocolError,
    build_cifar10_full_plan,
    build_cifar10_protocol,
    ensure_cifar10_protocol,
    load_protocol,
    write_protocol,
)
from image_generation.sampling import (
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
)
from tests.image_generation._f_fixture import write_geometry_run
from tests.image_generation._fake_extractor import (
    fake_extractor_dispatch,
    save_fake_rgb_extractor,
)
from tests.image_generation._helpers import run_main


def _write_synthetic_cifar10(
    data_root: Path,
    *,
    n_train: int = 60,
    n_test: int = 10,
    seed: int = 0,
) -> None:
    if n_train % 5 != 0:
        raise ValueError("n_train must be divisible by 5 for balanced batches")
    rng = np.random.default_rng(seed)
    batches_dir = data_root / "cifar-10-batches-py"
    batches_dir.mkdir(parents=True, exist_ok=True)
    per_batch = n_train // 5
    for index in range(1, 6):
        labels = (np.arange(per_batch) + (index - 1) * per_batch) % 10
        images = np.empty((per_batch, 3, 32, 32), dtype=np.uint8)
        for row, label in enumerate(labels):
            base = np.array(
                [
                    (label * 25) % 256,
                    (label * 50 + 20) % 256,
                    (label * 75 + 40) % 256,
                ],
                dtype=np.float32,
            )
            noise = rng.normal(scale=12.0, size=(3, 32, 32))
            images[row] = np.clip(base[:, None, None] + noise, 0.0, 255.0).astype(
                np.uint8
            )
        with (batches_dir / f"data_batch_{index}").open("wb") as handle:
            pickle.dump(
                {
                    b"batch_label": f"training batch {index} of 5".encode(),
                    b"labels": labels.tolist(),
                    b"data": images.reshape(per_batch, 3 * 32 * 32),
                    b"filenames": [
                        f"batch{index}_{i}.png".encode() for i in range(per_batch)
                    ],
                },
                handle,
            )
    test_labels = np.arange(n_test, dtype=np.int64) % 10
    test_images = np.empty((n_test, 3, 32, 32), dtype=np.uint8)
    for row, label in enumerate(test_labels):
        base = np.array(
            [
                (label * 25) % 256,
                (label * 50 + 20) % 256,
                (label * 75 + 40) % 256,
            ],
            dtype=np.float32,
        )
        noise = rng.normal(scale=12.0, size=(3, 32, 32))
        test_images[row] = np.clip(base[:, None, None] + noise, 0.0, 255.0).astype(
            np.uint8
        )
    with (batches_dir / "test_batch").open("wb") as handle:
        pickle.dump(
            {
                b"batch_label": b"testing batch 1 of 1",
                b"labels": test_labels.tolist(),
                b"data": test_images.reshape(n_test, 3 * 32 * 32),
                b"filenames": [f"test_{i}.png".encode() for i in range(n_test)],
            },
            handle,
        )
    with (batches_dir / "batches.meta").open("wb") as handle:
        pickle.dump(
            {
                b"label_names": [
                    b"airplane",
                    b"automobile",
                    b"bird",
                    b"cat",
                    b"deer",
                    b"dog",
                    b"frog",
                    b"horse",
                    b"ship",
                    b"truck",
                ],
                b"num_cases_per_batch": per_batch,
                b"num_vis": 3 * 32 * 32,
            },
            handle,
        )


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    snapshot: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(root))
            snapshot[rel] = (path.stat().st_mtime_ns, sha256_file(path))
    return snapshot


class CifarFullOrchestrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data_root = cls.tmp / "data"
        cls.output_root = cls.tmp / "outputs"
        cls.logs_root = cls.tmp / "logs"
        cls.analysis_root = cls.tmp / "analysis"
        _write_synthetic_cifar10(cls.data_root, n_train=60, n_test=10, seed=11)
        cls._fake_dispatch = fake_extractor_dispatch()
        cls._fake_dispatch.__enter__()
        cls.fake_extractor_dir = cls.tmp / "fake_rgb_v1"
        cls.fake_meta = save_fake_rgb_extractor(
            cls.fake_extractor_dir,
            extractor_id="fake_rgb_v1",
            feature_dim=16,
            seed=3,
        )
        cls.dim = 4
        cls.seed = 0
        cls.n_samples = 4
        cls.sample_seed = 3
        cls.variances = (0.0, 0.001)
        cls.alphas = (0.0, 1.0)
        cls.job_tag = "cifar_full_job"
        cls.layout = Layout(cls.output_root)
        cls.codec_dir = cls.layout.codec_dir("cifar10", cls.dim, cls.seed)
        codec_args = [
            "train-codec",
            "--dataset",
            "cifar10",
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
            dataset="cifar10",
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
                f"cifar full run setup failed: code={code}\n"
                f"stdout={stdout}\nstderr={stderr}"
            )
        cls.full_stdout = stdout

    @classmethod
    def tearDownClass(cls) -> None:
        cls._fake_dispatch.__exit__(None, None, None)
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
        skip_summary: bool = True,
    ) -> list[str]:
        args = [
            "run",
            "--preset",
            "cifar10-full",
            "--dataset",
            "cifar10",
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
            "--extractor-dir",
            str(cls.fake_extractor_dir),
            "--geometry-dir",
            str(cls.geometry_dir),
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
        ]
        if skip_summary:
            args.append("--skip-summary")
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
        return self.layout.flow_dir("cifar10", self.dim, self.seed, flow_id)

    def _sample_dir(
        self,
        group: str,
        *,
        flow_id: str,
        variance: float,
        alpha: float | None = None,
    ) -> Path:
        base_batch_id = make_base_batch_id(self.dim, self.n_samples, self.sample_seed)
        y_batch_id = make_y_batch_id(flow_id, base_batch_id)
        artifact_alpha = alpha if group in ("F", "E") else None
        artifact_id = make_sample_artifact_id(group, "val", alpha=artifact_alpha)
        return self.layout.sample_dir(
            "cifar10", self.dim, self.seed, flow_id, y_batch_id, artifact_id
        )

    def test_01_cifar_matrix_shared_ids_memory_library_and_resume(self) -> None:
        protocol_path = self.layout.protocol_path(PROTOCOL_NAME_CIFAR10_FULL)
        self.assertTrue(protocol_path.is_file())
        protocol = load_protocol(protocol_path)
        self.assertEqual(protocol["dataset"], "cifar10")
        self.assertEqual(protocol["preset"], "cifar10-full")
        self.assertEqual(protocol["dims"], [self.dim])
        self.assertEqual(protocol["seeds"], [self.seed])
        self.assertEqual(protocol["variances"], list(self.variances))
        self.assertEqual(
            protocol["match_modes"], ["matched_energy", "matched_variance"]
        )
        self.assertEqual(protocol["alphas"], list(self.alphas))
        self.assertEqual(protocol["evaluation"]["n_samples"], self.n_samples)
        self.assertTrue(protocol["evaluation"]["memory_check"])
        self.assertTrue(protocol["training"]["eval_memory_check"])
        extractor = protocol["extractor"]
        self.assertEqual(extractor["id"], CIFAR10_INCEPTION_EXTRACTOR_ID)
        self.assertEqual(extractor["weights_sha256"], INCEPTION_WEIGHTS_SHA256)
        self.assertTrue(extractor["weights_path"])
        self.assertTrue(extractor["torch_fidelity_version"])
        self.assertIn("torch_fidelity", extractor["library"])
        self.assertIn("clip", extractor["preprocessing"]["conversion"]["formula"])
        self.assertEqual(
            protocol["runtime_overrides"]["extractor_dir"],
            str(self.fake_extractor_dir),
        )
        self.assertEqual(
            protocol["runtime_overrides"]["geometry_dir"], str(self.geometry_dir)
        )

        flow_a = default_flow_id("cifar10", self.dim, self.seed)
        flow_b = default_flow_id(
            "cifar10", self.dim, self.seed, inflation="iid", sig2=0.001
        )
        flow_d_energy = default_flow_id(
            "cifar10", self.dim, self.seed, inflation="nid", sig2=0.002
        )
        flow_d_variance = default_flow_id(
            "cifar10", self.dim, self.seed, inflation="nid", sig2=0.001
        )
        flow_root = (
            self.output_root
            / "flows"
            / "cifar10"
            / f"D_{self.dim}"
            / f"seed_{self.seed}"
        )
        expected_flow_ids = {flow_a, flow_b, flow_d_energy, flow_d_variance}
        self.assertEqual({path.name for path in flow_root.iterdir()}, expected_flow_ids)
        for flow_id in expected_flow_ids:
            flow_dir = self._flow_dir(flow_id)
            report = verify_run(flow_dir)
            self.assertTrue(report["ok"], msg=f"{flow_id}: {report['problems']}")
            manifest = load_manifest(flow_dir)
            self.assertEqual(manifest["status"], "ok", msg=flow_id)
            self.assertEqual(manifest["dataset"], "cifar10")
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
            / "cifar10"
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
            self.assertEqual(manifest["dataset"], "cifar10")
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
            if manifest["group"] == "A":
                self.assertEqual(manifest["flow_id"], flow_a)
        self.assertEqual(len(base_shas), 1)
        self.assertEqual(len(base_shas.pop()), 64)

        iid_y = make_y_batch_id(flow_b, base_batch_id)
        for run_dir in sample_dirs:
            manifest = manifests[str(run_dir)]
            if manifest["flow_id"] == flow_b:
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

        eval_root = (
            self.output_root
            / "evaluation"
            / "cifar10"
            / f"D_{self.dim}"
            / f"seed_{self.seed}"
        )
        eval_dirs = sorted(path for path in eval_root.iterdir() if path.is_dir())
        self.assertEqual(len(eval_dirs), len(expected_sample_dirs))
        eval_sample_dirs = set()
        memory_checked = 0
        cache_status_counts: dict[str, int] = {}
        cache_dirs: set[str] = set()
        for eval_dir in eval_dirs:
            report = verify_run(eval_dir)
            self.assertTrue(report["ok"], msg=f"{eval_dir}: {report['problems']}")
            manifest = load_manifest(eval_dir)
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["stage"], "evaluate")
            self.assertEqual(manifest["dataset"], "cifar10")
            self.assertEqual(manifest["extractor_id"], "fake_rgb_v1")
            metrics = json.loads(
                (eval_dir / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertTrue(metrics["finite"])
            self.assertEqual(metrics["extractor_id"], "fake_rgb_v1")
            self.assertEqual(
                metrics["extractor_weights_sha256"],
                self.fake_meta["weights_sha256"],
            )
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
                "fid",
                "reconstruction_fid",
            ):
                self.assertTrue(np.isfinite(metrics[key]), msg=f"{eval_dir}:{key}")
            self.assertEqual(metrics["fid"], metrics["frechet_distance"])
            self.assertEqual(
                metrics["reconstruction_fid"],
                metrics["reconstruction_frechet_distance"],
            )
            memory = metrics["memory"]
            self.assertIsInstance(memory, dict)
            self.assertEqual(memory["extractor"]["extractor_id"], "fake_rgb_v1")
            self.assertEqual(memory["neighbor_k"], 1)
            group_label = memory["sample_group"]
            group_doc = memory["groups"][group_label]
            self.assertIn("distance_stats", group_doc)
            self.assertIn("memory", group_doc)
            self.assertIn("case_ids", group_doc["memory"])
            self.assertIn("ks_statistic", group_doc)
            self.assertGreaterEqual(metrics["timings"]["memory_s"], 0.0)
            reference_cache = memory["reference_cache"]
            cache_status = reference_cache["cache_status"]
            self.assertIn(cache_status, ("created", "rebuilt", "hit"))
            cache_status_counts[cache_status] = (
                cache_status_counts.get(cache_status, 0) + 1
            )
            cache_dirs.add(reference_cache["cache_dir"])
            self.assertTrue(Path(reference_cache["cache_dir"]).is_dir())
            self.assertTrue(reference_cache["heldout_distances_sha256"])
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
            library_doc = metrics["library_verification"]
            self.assertTrue(library_doc["ok"])
            feature_lib = library_doc["feature_library"]
            self.assertTrue(feature_lib["subset_of_train"])
            self.assertEqual(feature_lib["val_overlap"], 0)
            self.assertEqual(feature_lib["test_overlap"], 0)
            geometry_lib = library_doc["geometry_library"]
            self.assertTrue(geometry_lib["ok"])
            if geometry_lib["applicable"]:
                self.assertEqual(geometry_lib["val_overlap"], 0)
                self.assertEqual(geometry_lib["test_overlap"], 0)
            self.assertEqual(manifest["library_verification_ok"], True)
            self.assertIn("memory_flagged_count", manifest)
            memory_checked += 1
            eval_sample_dirs.add(str(metrics["sample_run_dir"]))
        self.assertEqual(memory_checked, 14)
        self.assertEqual(len(cache_dirs), 1)
        self.assertEqual(cache_status_counts.get("created", 0), 1)
        self.assertEqual(cache_status_counts.get("hit", 0), 13)
        self.assertEqual(eval_sample_dirs, {str(path) for path in sample_dirs})

        manifest_rows = read_manifest_tsv(
            self.logs_root / self.job_tag / "manifest.tsv"
        )
        stages = [row["stage"] for row in manifest_rows]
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
        self.assertEqual(protocol_path.read_bytes(), protocol_bytes)
        self.assertEqual(protocol_path.stat().st_mtime_ns, protocol_mtime)

    def test_02_dry_run_sharding_and_test_split_guard(self) -> None:
        dry_root = self.tmp / "dry_outputs"
        dry_logs = self.tmp / "dry_logs"
        dry_analysis = self.tmp / "dry_analysis"
        base = [
            "run",
            "--preset",
            "cifar10-full",
            "--dataset",
            "cifar10",
            "--dims",
            "32,128",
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
        self.assertIn("cifar10-full", out0)
        self.assertIn("prepare-extractor --dataset cifar10", out0)
        self.assertIn("D=32 seed=0", out0)
        self.assertIn("D=128 seed=0", out0)
        self.assertNotIn("D=32 seed=1", out0)
        self.assertIn("D=32 seed=1", out1)
        self.assertIn("D=128 seed=1", out1)
        self.assertNotIn("D=32 seed=0", out1)
        self.assertFalse(dry_root.exists())
        self.assertFalse(dry_analysis.exists())
        self.assertFalse(dry_logs.exists())

        bad_root = self.tmp / "bad_split_outputs"
        bad_logs = self.tmp / "bad_split_logs"
        bad_analysis = self.tmp / "bad_split_analysis"
        code, stdout, stderr = run_main(
            [
                "run",
                "--preset",
                "cifar10-full",
                "--dataset",
                "cifar10",
                "--dims",
                "4",
                "--seeds",
                "0",
                "--variances",
                "0",
                "--split",
                "test",
                "--output-root",
                str(bad_root),
                "--logs-root",
                str(bad_logs),
                "--analysis-root",
                str(bad_analysis),
                "--device",
                "cpu",
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("evaluate-test", stdout + stderr)
        self.assertFalse(
            (bad_root / "protocols" / f"{PROTOCOL_NAME_CIFAR10_FULL}.json").exists()
        )
        self.assertFalse((self.tmp / "outputs" / "sphere_correlated").exists())

    def test_03_read_only_summary_tables_memory_and_check(self) -> None:
        summary_args = [
            "summary",
            "--preset",
            "cifar10-full",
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
        self.assertIn("preset=cifar10-full", stdout)
        self.assertIn("cifar10_full", stdout)
        after_first = _snapshot_tree(self.output_root)
        if after_first != before:
            changed = sorted(
                key
                for key in set(before) | set(after_first)
                if before.get(key) != after_first.get(key)
            )
            self.fail(f"summary modified output tree: {changed[:10]}")
        report_dir = self.analysis_root / "cifar10_full"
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
        self.assertEqual(summary["preset"], "cifar10-full")
        self.assertEqual(summary["dataset"], "cifar10")
        self.assertEqual(summary["split"], "val")
        self.assertEqual(summary["protocol"]["dims"], [self.dim])
        self.assertTrue(summary["protocol"]["evaluation"]["memory_check"])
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
            "memory_summary.csv",
            "library_verification.csv",
            "paired_fid_differences.png",
        ):
            path = report_dir / name
            self.assertTrue(path.is_file(), msg=name)
            self.assertGreater(path.stat().st_size, 0, msg=name)
        self.assertGreaterEqual(len(summary["paired_grids"]), 3)
        for rel_path in summary["paired_grids"]:
            self.assertTrue((report_dir / rel_path).is_file(), msg=rel_path)
        self.assertTrue(summary["paired_fid_plot"])
        self.assertEqual(summary["anomalies"], [])
        self.assertEqual(summary["missing"], [])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(summary["not_evaluable"], [])
        self.assertEqual(summary["extractor"]["extractor_id"], "fake_rgb_v1")
        self.assertEqual(
            summary["extractor"]["weights_sha256"], self.fake_meta["weights_sha256"]
        )
        self.assertEqual(
            summary["extractor"]["protocol_extractor_id"],
            CIFAR10_INCEPTION_EXTRACTOR_ID,
        )

        rows = summary["rows"]
        self.assertEqual(len(rows), 14)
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
            self.assertEqual(row["extractor_id"], "fake_rgb_v1")
            self.assertEqual(
                row["extractor_weights_sha256"], self.fake_meta["weights_sha256"]
            )
            self.assertTrue(row["memory_check"])
            self.assertIsNotNone(row["memory_flagged_count"])
            self.assertTrue(row["library_verification_ok"])
            self.assertIn("n_bank", row)
            self.assertIn("bank_bytes", row)
            self.assertIn("index_bytes", row)
            self.assertIn("memory_s", row["timings"])
            self.assertIn("e2e_s", row["timings"])
            if row["group"] in ("F", "E", "pca_B", "pca_D"):
                self.assertIn("retrieval_s", row["timings"])
            if row["group"] in ("F", "E", "pca_B", "pca_D"):
                self.assertEqual(row["fallback_count"], self.n_samples)
                self.assertEqual(row["fallback_fraction"], 1.0)
                self.assertEqual(row["fallback_counts"]["too_far"], self.n_samples)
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

        memory = summary["memory"]
        self.assertTrue(memory["enabled"])
        self.assertEqual(len(memory["rows"]), 14)
        self.assertTrue(memory["library_verification"])
        self.assertTrue(all(item["ok"] for item in memory["library_verification"]))
        for item in memory["library_verification"]:
            self.assertTrue(item["feature_subset_of_train"])
            self.assertEqual(item["feature_val_overlap"], 0)
            self.assertEqual(item["feature_test_overlap"], 0)
            if item["geometry_applicable"]:
                self.assertEqual(item["geometry_val_overlap"], 0)
                self.assertEqual(item["geometry_test_overlap"], 0)
        self.assertTrue(
            any(item["geometry_applicable"] for item in memory["library_verification"])
        )
        self.assertTrue(memory["figures"])
        for rel_path in memory["figures"]:
            self.assertTrue((report_dir / rel_path).is_file(), msg=rel_path)
        self.assertEqual(
            summary["library_verification"], memory["library_verification"]
        )
        for row in memory["rows"]:
            self.assertIn("threshold_distance", row)
            self.assertIn("case_ids", row)
            self.assertIn("generated_median_distance", row)
            self.assertIn("heldout_median_distance", row)
        self.assertEqual(
            memory["flagged_total"],
            sum(int(item["flagged_count"] or 0) for item in memory["rows"]),
        )

        lookup = {
            (row["group"], row["variance"], row["match_mode"], row["alpha"]): row
            for row in rows
        }
        paired = summary["paired_differences"]
        self.assertEqual(len(paired), 17)
        self.assertEqual(
            {entry["pair"] for entry in paired},
            {"B-A", "C-B", "C-A", "D-B", "E-F", "E-D", "F-C", "F-B"},
        )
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
            for metric in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
            ):
                self.assertAlmostEqual(
                    entry[f"diff_{metric}"],
                    float(lookup[left_key][metric]) - float(lookup[right_key][metric]),
                    places=10,
                    msg=f"{entry['pair']}:{metric}",
                )
            if entry["pair"] in ("E-D", "F-B") and entry["alpha"] == 0.0:
                self.assertAlmostEqual(entry["diff_frechet_distance"], 0.0, places=10)
        self.assertEqual(len(summary["paired_primary_differences"]), 11)
        self.assertTrue(summary["aggregate_statistics"])
        self.assertTrue(summary["shared_id_checks"])
        self.assertTrue(all(check["ok"] for check in summary["shared_id_checks"]))
        self.assertTrue(summary["resources"])
        self.assertTrue(summary["resource_summary"])
        stages = {item["stage"] for item in summary["run_inventory"]}
        self.assertIn("extractor", stages)
        self.assertTrue({"codec", "geometry", "flow", "sample", "evaluate"} <= stages)
        self.assertEqual(summary["status_summary"]["failed"], 0)
        self.assertEqual(summary["status_summary"]["missing"], 0)

        check_report = self.tmp / "cifar_check.json"
        code, stdout, stderr = run_main(
            [
                "check",
                "--preset",
                "cifar10-full",
                "--output-root",
                str(self.output_root),
                "--report-path",
                str(check_report),
                "--strict",
            ]
        )
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        self.assertIn("preset=cifar10-full", stdout)
        report = json.loads(check_report.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["ok"])
        self.assertTrue(report["clean"])
        self.assertEqual(report["problems"], [])
        self.assertEqual(report["not_evaluable"], [])
        self.assertEqual(report["dataset"], "cifar10")
        self.assertEqual(_snapshot_tree(self.output_root), before)

    def test_04_geometry_not_evaluable_keeps_abc_cifar_and_reports_reason(self) -> None:
        output_root = self.tmp / "noeval_outputs"
        logs_root = self.tmp / "noeval_logs"
        analysis_root = self.tmp / "noeval_analysis"
        geometry_dir, geometry_id, _ = write_geometry_run(
            output_root,
            self.codec_dir,
            dataset="cifar10",
            dim=self.dim,
            seed=self.seed,
            tangent_dim=self.dim,
            k_values=(6, 12),
            reference_k=12,
            status="not_evaluable",
            reason="intrinsic dimension equals ambient dimension",
        )
        args = self._make_full_args(
            overrides={
                "--codec-dir": str(self.codec_dir),
                "--geometry-dir": str(geometry_dir),
                "--output-root": str(output_root),
                "--logs-root": str(logs_root),
                "--analysis-root": str(analysis_root),
                "--job-tag": "cifar_noeval_job",
            },
            skip_summary=False,
        )
        code, stdout, stderr = run_main(args)
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        layout = Layout(output_root)
        flow_root = (
            layout.root / "flows" / "cifar10" / f"D_{self.dim}" / f"seed_{self.seed}"
        )
        self.assertEqual(
            {path.name for path in flow_root.iterdir()},
            {
                default_flow_id("cifar10", self.dim, self.seed),
                default_flow_id(
                    "cifar10", self.dim, self.seed, inflation="iid", sig2=0.001
                ),
            },
        )
        sample_root = (
            layout.root / "samples" / "cifar10" / f"D_{self.dim}" / f"seed_{self.seed}"
        )
        sample_dirs = sorted(path.parent for path in sample_root.rglob("manifest.json"))
        self.assertEqual(len(sample_dirs), 3)
        self.assertEqual(
            {load_manifest(path)["group"] for path in sample_dirs}, {"A", "B", "C"}
        )
        eval_root = (
            layout.root
            / "evaluation"
            / "cifar10"
            / f"D_{self.dim}"
            / f"seed_{self.seed}"
        )
        self.assertEqual(
            len([path for path in eval_root.iterdir() if path.is_dir()]), 3
        )
        summary = json.loads(
            (analysis_root / "cifar10_full" / "summary.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual({row["group"] for row in summary["rows"]}, {"A", "B", "C"})
        self.assertEqual(summary["anomalies"], [])
        self.assertTrue(summary["missing"] == [])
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
        status_by_pair = {
            entry["pair"]: entry["status"]
            for entry in summary["paired_differences"]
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
        check_report_path = self.tmp / "cifar_noeval_check.json"
        code, stdout, stderr = run_main(
            [
                "check",
                "--preset",
                "cifar10-full",
                "--output-root",
                str(output_root),
                "--report-path",
                str(check_report_path),
            ]
        )
        self.assertEqual(code, 0, msg=f"{stdout}\n{stderr}")
        report = json.loads(check_report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "not_evaluable")
        self.assertTrue(report["ok"])
        self.assertFalse(report["clean"])
        self.assertEqual(report["problems"], [])
        strict_code, _, _ = run_main(
            [
                "check",
                "--preset",
                "cifar10-full",
                "--output-root",
                str(output_root),
                "--strict",
            ]
        )
        self.assertNotEqual(strict_code, 0)

    def test_05_check_localizes_missing_weights_corrupt_artifacts_and_protocol(
        self,
    ) -> None:
        faulty_root = self.tmp / "faulty_outputs"
        shutil.copytree(self.output_root, faulty_root)
        faulty_layout = Layout(faulty_root)
        faulty_extractor = self.tmp / "faulty_fake_extractor"
        shutil.copytree(self.fake_extractor_dir, faulty_extractor)
        copied_meta_path = faulty_extractor / "meta.json"
        copied_meta = json.loads(copied_meta_path.read_text(encoding="utf-8"))
        copied_weights = faulty_extractor / "weights.pt"
        copied_meta["weights_path"] = str(copied_weights)
        copied_meta_path.write_text(json.dumps(copied_meta), encoding="utf-8")
        protocol_path = faulty_layout.protocol_path(PROTOCOL_NAME_CIFAR10_FULL)
        protocol_doc = json.loads(protocol_path.read_text(encoding="utf-8"))
        protocol_doc["runtime_overrides"]["extractor_dir"] = str(faulty_extractor)
        protocol_path.write_text(json.dumps(protocol_doc), encoding="utf-8")
        copied_weights.unlink()

        flow_d_energy = default_flow_id(
            "cifar10", self.dim, self.seed, inflation="nid", sig2=0.002
        )
        flow_checkpoint = (
            faulty_layout.flow_dir("cifar10", self.dim, self.seed, flow_d_energy)
            / "checkpoint_best.pt"
        )
        self.assertTrue(flow_checkpoint.is_file())
        flow_checkpoint.unlink()
        sample_a_dir = faulty_layout.sample_dir(
            "cifar10",
            self.dim,
            self.seed,
            default_flow_id("cifar10", self.dim, self.seed),
            make_y_batch_id(
                default_flow_id("cifar10", self.dim, self.seed),
                make_base_batch_id(self.dim, self.n_samples, self.sample_seed),
            ),
            make_sample_artifact_id("A", "val"),
        )
        corrupt_image_path = sample_a_dir / "generated_images.npy"
        corrupt_image_path.write_bytes(b"corrupted")

        faulty_analysis = self.tmp / "faulty_analysis"
        before = _snapshot_tree(faulty_root)
        code, stdout, stderr = run_main(
            [
                "summary",
                "--preset",
                "cifar10-full",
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
            (faulty_analysis / "cifar10_full" / "summary.json").read_text(
                encoding="utf-8"
            )
        )
        anomalies = summary["anomalies"]
        self.assertTrue(anomalies)
        self.assertTrue(summary["missing"])
        self.assertTrue(summary["invalid"])
        corrupt_sample_run_id = f"sample_A_cifar10_D{self.dim}_seed{self.seed}_sample_seed{self.sample_seed}_n{self.n_samples}_val"
        localized_flow = [
            item
            for item in anomalies
            if item.get("run_id") == flow_d_energy
            and any(
                str(problem.get("path")) == str(flow_checkpoint)
                for problem in (item.get("problems") or [])
            )
        ]
        self.assertTrue(localized_flow, msg=str(anomalies))
        localized_corrupt = [
            item
            for item in anomalies
            if item.get("run_id") == corrupt_sample_run_id
            and item.get("run_dir") == str(sample_a_dir)
            and any(
                "generated_images.npy" in str(problem.get("path"))
                for problem in (item.get("problems") or [])
            )
        ]
        self.assertTrue(localized_corrupt, msg=str(anomalies))
        localized_weights = [
            item
            for item in anomalies
            if str(copied_weights) in str(item.get("path") or item.get("run_dir") or "")
            or any(
                str(problem.get("path")) == str(copied_weights)
                for problem in (item.get("problems") or [])
            )
        ]
        self.assertTrue(localized_weights, msg=str(anomalies))

        faulty_check_path = self.tmp / "faulty_cifar_check.json"
        code, stdout, stderr = run_main(
            [
                "check",
                "--preset",
                "cifar10-full",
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
        self.assertIn("fake_rgb_v1", stdout)
        report = json.loads(faulty_check_path.read_text(encoding="utf-8"))
        self.assertFalse(report["ok"])
        self.assertFalse(report["clean"])
        self.assertTrue(report["problems"])
        self.assertTrue(report["missing"])
        self.assertTrue(report["invalid"])
        problem_kinds = {problem.get("kind") for problem in report["problems"]}
        self.assertIn("missing_weights", problem_kinds)
        localized_missing_weights = [
            item
            for item in report["problems"]
            if item.get("kind") == "missing_weights"
            and item.get("path") == str(copied_weights)
        ]
        self.assertTrue(localized_missing_weights, msg=str(report["problems"]))
        localized_missing_flow = [
            item
            for item in report["problems"]
            if item.get("run_id") == flow_d_energy
            and any(
                str(problem.get("path")) == str(flow_checkpoint)
                for problem in (item.get("problems") or [])
            )
        ]
        self.assertTrue(localized_missing_flow, msg=str(report["problems"]))

        empty_root = self.tmp / "empty_cifar_outputs"
        empty_root.mkdir()
        empty_report_path = self.tmp / "empty_cifar_check.json"
        code, stdout, _ = run_main(
            [
                "check",
                "--preset",
                "cifar10-full",
                "--output-root",
                str(empty_root),
                "--report-path",
                str(empty_report_path),
                "--strict",
            ]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("missing_protocol", stdout)
        empty_report = json.loads(empty_report_path.read_text(encoding="utf-8"))
        self.assertFalse(empty_report["ok"])
        self.assertEqual(empty_report["dataset"], "cifar10")
        self.assertTrue(
            any(
                problem["kind"] == "missing_protocol"
                for problem in empty_report["problems"]
            )
        )


class CifarFullInceptionContractTest(unittest.TestCase):
    def test_fixed_inception_contract_matches_local_weights_when_available(
        self,
    ) -> None:
        protocol = build_cifar10_protocol()
        extractor = protocol["extractor"]
        self.assertEqual(extractor["id"], CIFAR10_INCEPTION_EXTRACTOR_ID)
        self.assertEqual(extractor["weights_sha256"], INCEPTION_WEIGHTS_SHA256)
        self.assertEqual(extractor["feature_dim"], INCEPTION_FEATURE_DIM)
        self.assertTrue(extractor["torch_fidelity_version"])
        if not DEFAULT_INCEPTION_WEIGHTS_PATH.is_file():
            self.skipTest(
                f"missing Inception weights cache: {DEFAULT_INCEPTION_WEIGHTS_PATH}"
            )
        path, sha256 = validate_inception_weights(DEFAULT_INCEPTION_WEIGHTS_PATH)
        self.assertEqual(Path(str(extractor["weights_path"])), path)
        self.assertEqual(sha256, extractor["weights_sha256"])
        self.assertEqual(sha256, INCEPTION_WEIGHTS_SHA256)
        self.assertIn("torch_fidelity", extractor["library"])
        self.assertIn("clip", extractor["preprocessing"]["conversion"]["formula"])


class CifarFullLsfScriptTest(unittest.TestCase):
    def test_script_syntax_bsub_directives_and_dry_run(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        script = repo_root / "scripts" / "image_generation" / "run_cifar10_full.sh"
        self.assertTrue(script.is_file())
        content = script.read_text(encoding="utf-8")
        self.assertIn("#BSUB -q gpu", content)
        self.assertIn('#BSUB -gpu "num=1', content)
        self.assertIn("exclusive_process", content)
        self.assertIn("#BSUB -oo logs/lsf/", content)
        self.assertIn("#BSUB -eo logs/lsf/", content)
        self.assertIn("cifar10_full", content)
        for excluded in ("gpu09", "gpu10", "gpu14", "gpu15", "gpu16", "gpu17", "gpu18"):
            self.assertIn(excluded, content)
        helper = (
            repo_root / "scripts" / "image_generation" / "full_experiment_common.sh"
        )
        self.assertTrue(helper.is_file())
        self.assertIn("full_experiment_common.sh", content)
        helper_content = helper.read_text(encoding="utf-8")
        self.assertIn("w${worker_index}.log", helper_content)
        self.assertNotIn("_cifar10_full.log", helper_content)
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
                **os.environ,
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
            self.assertIn("cifar10-full", result.stdout)
            self.assertIn("--dataset cifar10", result.stdout)
            self.assertIn("--worker-index 1", result.stdout)
            self.assertIn("--num-workers 3", result.stdout)
            self.assertIn("--skip-existing", result.stdout)
            self.assertIn("--variances 0,0.001", result.stdout)
            self.assertFalse((root / "out").exists())
            self.assertFalse((root / "analysis").exists())
            self.assertFalse((root / "logs").exists())

            fake_repo = root / "fake_repo"
            fake_repo.mkdir()
            run_env = {
                **env,
                "REPO_ROOT": str(fake_repo),
                "LSB_JOBNAME": "cifar_script_test",
                "LSB_JOBID": "5252",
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
            job_log_dir = root / "logs" / "cifar_script_test_5252"
            self.assertTrue((job_log_dir / "w0.log").is_file())
            self.assertFalse((job_log_dir / "w0_cifar10_full.log").exists())


class CifarFullProtocolTest(unittest.TestCase):
    def test_default_protocol_locks_cifar_parameters_and_inception_contract(self):
        protocol = build_cifar10_protocol()
        self.assertEqual(protocol["schema_version"], 1)
        self.assertEqual(protocol["protocol_name"], PROTOCOL_NAME_CIFAR10_FULL)
        self.assertEqual(protocol["protocol_name"], "cifar10_full")
        self.assertEqual(protocol["preset"], "cifar10-full")
        self.assertEqual(protocol["dataset"], "cifar10")
        self.assertEqual(protocol["dims"], list(CIFAR10_FULL_DIMS))
        self.assertEqual(protocol["seeds"], list(CIFAR10_FULL_SEEDS))
        self.assertEqual(protocol["variances"], list(CIFAR10_FULL_INITIAL_VARIANCES))
        self.assertEqual(protocol["match_modes"], list(CIFAR10_FULL_MATCH_MODES))
        self.assertEqual(protocol["alphas"], list(CIFAR10_FULL_ALPHAS))
        self.assertEqual(protocol["alphas"], [0.0, 0.25, 0.5, 1.0])
        self.assertEqual(protocol["variances_source"]["source"], "initial_grid")
        self.assertEqual(
            protocol["evaluation"]["n_samples_source"]["source"],
            "protocol_default",
        )
        self.assertEqual(protocol["evaluation"]["n_samples"], 1024)
        self.assertEqual(protocol["evaluation"]["reference_split"], "val")
        self.assertTrue(protocol["evaluation"]["memory_check"])
        self.assertEqual(
            protocol["evaluation"]["fallback_policy"],
            "keep_fallback_samples_in_total",
        )
        self.assertEqual(str(protocol["data_root"]), str(DEFAULT_DATA_ROOT))

        # Fixed CIFAR-10 Inception extractor contract.
        extractor = protocol["extractor"]
        self.assertEqual(extractor["id"], CIFAR10_INCEPTION_EXTRACTOR_ID)
        self.assertEqual(extractor["feature_dim"], INCEPTION_FEATURE_DIM)
        self.assertEqual(extractor["feature_dim"], 2048)
        self.assertEqual(extractor["model_name"], "inception-v3")
        self.assertEqual(extractor["backend"], "torch-fidelity")
        self.assertEqual(extractor["weights_sha256"], INCEPTION_WEIGHTS_SHA256)
        self.assertTrue(extractor["weights_path"])
        self.assertTrue(extractor["torch_fidelity_version"])
        self.assertIn("torch_fidelity_version", extractor)
        self.assertIn("library", extractor)
        self.assertIn("torch_fidelity", extractor["library"])
        preprocessing = extractor["preprocessing"]
        self.assertEqual(preprocessing["shape"], [3, 32, 32])
        self.assertIn("clip", preprocessing["conversion"]["formula"].lower())
        self.assertIn("rint", preprocessing["conversion"]["formula"].lower())
        self.assertIn("uint8", preprocessing["conversion"]["output_dtype"])
        self.assertTrue(extractor["local_weights_only"])
        self.assertFalse(extractor["allow_auto_download"])

        split = protocol["split"]
        self.assertEqual(split["split_seed"], 1224)
        self.assertAlmostEqual(split["val_fraction"], 0.1)
        self.assertEqual(split["selection_split"], "val")
        self.assertEqual(split["final_evaluation_split"], "test")
        self.assertTrue(split["test_only_final"])
        self.assertEqual(split["test_evaluation_flag"], "--evaluate-test")

        geometry = protocol["geometry"]
        self.assertEqual(geometry["rounding_rule"], "round")
        self.assertEqual(geometry["k_values"], [16, 32, 64])
        self.assertEqual(geometry["reference_k"], 64)
        self.assertAlmostEqual(geometry["val_quantile"], 0.95)
        self.assertAlmostEqual(geometry["relative_tolerance"], 1e-6)
        self.assertTrue(geometry["exclude_self_by_sample_id"])
        self.assertEqual(geometry["latent_bank_split"], "train")
        fallback = geometry["fallback_rules"]
        self.assertEqual(
            fallback["reasons"],
            ["too_far", "rank_deficient", "unstable", "no_normal_space"],
        )
        self.assertEqual(fallback["action"], "keep_raw_y")
        self.assertTrue(fallback["counted_in_total"])
        self.assertEqual(fallback["threshold_split"], "val")
        self.assertEqual(
            fallback["not_evaluable_policy"],
            "keep_A_to_C_and_skip_geometry_groups",
        )

        self.assertEqual(protocol["training"]["flow_epochs"], 10)
        self.assertEqual(protocol["training"]["codec_epochs"], 10)
        self.assertTrue(protocol["training"]["eval_memory_check"])
        self.assertTrue(protocol["selection"]["git_commit"])
        self.assertTrue(protocol["selection"]["locked_at"])
        self.assertIsNone(protocol["selection"]["pilot_reference"])
        self.assertTrue(protocol["selection"]["rationale"])
        self.assertEqual(
            protocol["selection"]["variances_source"], protocol["variances_source"]
        )

    def test_pilot_recommendation_and_explicit_overrides_are_traceable(self):
        with tempfile.TemporaryDirectory() as tmp:
            analysis_root = Path(tmp) / "analysis"
            # A MNIST pilot must not be adopted by the CIFAR protocol.
            mnist_dir = analysis_root / "pilot_mnist_D32_seed0"
            mnist_dir.mkdir(parents=True)
            (mnist_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "preset": "mnist-pilot",
                        "dataset": "mnist",
                        "recommendation": {
                            "recommended_positive_variances": [0.5],
                            "recommended_sample_size": {"recommended_n_samples": 77},
                        },
                    }
                ),
                encoding="utf-8",
            )
            default = build_cifar10_protocol(analysis_root=analysis_root)
            self.assertIsNone(default["selection"]["pilot_reference"])
            self.assertEqual(default["variances"], list(CIFAR10_FULL_INITIAL_VARIANCES))

            pilot_dir = analysis_root / "pilot_cifar10_D32_seed0"
            pilot_dir.mkdir(parents=True)
            pilot_summary = {
                "preset": "cifar10-pilot",
                "dataset": "cifar10",
                "D": 32,
                "seed": 0,
                "split": "val",
                "recommendation": {
                    "recommended_variance": 0.001,
                    "recommended_group": "C",
                    "recommended_positive_variances": [0.0001, 0.001],
                    "recommended_sample_size": {
                        "pilot_n_samples": 256,
                        "recommended_n_samples": 2048,
                    },
                    "negative_results": [],
                },
            }
            pilot_path = pilot_dir / "summary.json"
            pilot_path.write_text(json.dumps(pilot_summary), encoding="utf-8")
            protocol = build_cifar10_protocol(analysis_root=analysis_root)
            self.assertEqual(protocol["variances"], [0.0, 0.0001, 0.001])
            self.assertEqual(
                protocol["variances_source"]["source"], "pilot_recommendation"
            )
            self.assertEqual(
                protocol["variances_source"]["pilot_summary"], str(pilot_path)
            )
            self.assertEqual(
                protocol["variances_source"]["pilot_sha256"],
                sha256_file(pilot_path),
            )
            self.assertEqual(protocol["evaluation"]["n_samples"], 2048)
            self.assertEqual(
                protocol["evaluation"]["n_samples_source"]["source"],
                "pilot_recommendation",
            )
            reference = protocol["selection"]["pilot_reference"]
            self.assertEqual(reference["path"], str(pilot_path))
            self.assertEqual(reference["sha256"], sha256_file(pilot_path))
            self.assertEqual(reference["recommended_variance"], 0.001)

            override = build_cifar10_protocol(
                analysis_root=analysis_root,
                dims="4",
                seeds=[0],
                variances="0,0.01",
                match_modes="matched_energy",
                alphas="0,1",
                n_samples=8,
                geometry_k_values="6,12",
                geometry_reference_k=6,
                runtime_overrides={"max_train_samples": 12},
            )
            self.assertEqual(override["dims"], [4])
            self.assertEqual(override["seeds"], [0])
            self.assertEqual(override["variances"], [0.0, 0.01])
            self.assertEqual(override["match_modes"], ["matched_energy"])
            self.assertEqual(override["alphas"], [0.0, 1.0])
            self.assertEqual(override["evaluation"]["n_samples"], 8)
            self.assertEqual(override["geometry"]["k_values"], [6, 12])
            self.assertEqual(override["geometry"]["reference_k"], 6)
            self.assertEqual(override["runtime_overrides"], {"max_train_samples": 12})
            for key in (
                "dims_source",
                "seeds_source",
                "variances_source",
                "match_modes_source",
                "alphas_source",
                "geometry_source",
            ):
                self.assertEqual(override[key]["source"], "cli_override", msg=key)
            self.assertEqual(
                override["evaluation"]["n_samples_source"]["source"], "cli_override"
            )
            self.assertIsNotNone(override["selection"]["pilot_reference"])
            path = Path(tmp) / "protocol.json"
            write_protocol(path, override)
            self.assertEqual(load_protocol(path), override)

    def test_protocol_lock_rejects_conflicts_and_invalid_cross_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(Path(tmp) / "outputs")
            protocol = build_cifar10_protocol(dims="4", seeds=[0], variances="0,0.01")
            stored, created = ensure_cifar10_protocol(layout, protocol)
            self.assertTrue(created)
            path = layout.protocol_path(PROTOCOL_NAME_CIFAR10_FULL)
            self.assertTrue(path.is_file())
            before = path.read_bytes()
            mtime = path.stat().st_mtime_ns
            again = build_cifar10_protocol(dims="4", seeds=[0], variances="0,0.01")
            stored_again, created_again = ensure_cifar10_protocol(layout, again)
            self.assertFalse(created_again)
            self.assertEqual(
                stored_again["selection"]["locked_at"], stored["selection"]["locked_at"]
            )
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(path.stat().st_mtime_ns, mtime)
            mismatch = build_cifar10_protocol(dims="4", seeds=[0], variances="0,0.02")
            with self.assertRaises(ProtocolError):
                ensure_cifar10_protocol(layout, mismatch)

            bad = dict(protocol)
            bad["dataset"] = "mnist"
            bad_path = Path(tmp) / "bad.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ProtocolError):
                load_protocol(bad_path)
            with self.assertRaises(ProtocolError):
                build_cifar10_protocol(
                    geometry_k_values="6,12", geometry_reference_k=99
                )

    def test_plan_expands_cifar_matrix_dedups_and_shares_ids(self):
        protocol = build_cifar10_protocol(
            dims="4",
            seeds=[0],
            variances="0,0.001,0.002",
            match_modes="matched_energy,matched_variance",
            alphas="0,1",
            n_samples=4,
            runtime_overrides={"sample_seed": 3},
        )
        geometry = {
            (4, 0): {
                "geometry_id": "geo_cifar10_D4_seed0_fixture",
                "geometry_dir": "/tmp/geo_cifar10_D4_seed0_fixture",
                "status": "ok",
                "reason": "",
                "d_est": 2.0,
                "d_used": 2,
                "relative_codim": 0.5,
                "rounding_rule": "round",
                "k_values": [6, 12],
                "reference_k": 12,
            }
        }
        plan = build_cifar10_full_plan(protocol, geometry_by_pair=geometry, split="val")
        self.assertEqual(plan["dataset"], "cifar10")
        self.assertEqual(plan["split"], "val")
        self.assertEqual(plan["n_samples"], 4)
        base_id = make_base_batch_id(4, 4, 3)

        flows = plan["flow_runs"]
        flow_ids = [flow["flow_id"] for flow in flows]
        self.assertEqual(len(flow_ids), len(set(flow_ids)))
        a_id = default_flow_id("cifar10", 4, 0)
        b_ids = {
            v: default_flow_id("cifar10", 4, 0, inflation="iid", sig2=v)
            for v in (0.001, 0.002)
        }
        d_ids = {
            v: default_flow_id("cifar10", 4, 0, inflation="nid", sig2=v)
            for v in (0.001, 0.002, 0.004)
        }
        self.assertEqual(set(flow_ids), {a_id, *b_ids.values(), *d_ids.values()})
        self.assertEqual(len(flows), 6)
        shared = next(flow for flow in flows if flow["flow_id"] == d_ids[0.002])
        self.assertEqual(len(shared["configurations"]), 2)
        self.assertEqual(shared["group"], "D")
        self.assertAlmostEqual(shared["sig2_actual"], 0.002)
        self.assertEqual(
            shared["canonical_config"],
            {"variance": 0.001, "match_mode": "matched_energy"},
        )
        self.assertFalse(
            any(flow["sig2_ref"] == 0.0 and flow["group"] != "A" for flow in flows)
        )

        sample_runs = plan["sample_runs"]
        by_dir: dict[str, list[dict]] = {}
        for entry in sample_runs:
            by_dir.setdefault(entry["sample_run_dir"], []).append(entry)
            self.assertEqual(entry["dataset"], "cifar10")
            self.assertEqual(entry["split"], "val")
            self.assertEqual(entry["base_batch_id"], base_id)
            if entry["sample_run_dir"] is not None:
                self.assertIn("samples/cifar10/", entry["sample_run_dir"])
        shared_entries = [
            entry for entry in sample_runs if entry["flow_id"] == d_ids[0.002]
        ]
        self.assertTrue(shared_entries)
        self.assertEqual(len({entry["sample_run_dir"] for entry in shared_entries}), 4)
        canonical_dirs = {
            entry["sample_run_dir"] for entry in shared_entries if entry["is_canonical"]
        }
        self.assertEqual(len(canonical_dirs), 4)
        # 23 unique directories: A + 2*5 IID + 3*4 NID.
        self.assertEqual(len(by_dir), 23)

        a_entry = next(entry for entry in sample_runs if entry["group"] == "A")
        self.assertEqual(a_entry["flow_id"], a_id)
        self.assertEqual(a_entry["y_batch_id"], make_y_batch_id(a_id, base_id))
        self.assertEqual(a_entry["artifact_id"], make_sample_artifact_id("A", "val"))
        for v, b_id in b_ids.items():
            family = [
                entry
                for entry in sample_runs
                if entry["flow_id"] == b_id and entry["variance"] == v
            ]
            labels = {(entry["group"], entry["alpha"]) for entry in family}
            self.assertEqual(
                labels,
                {
                    ("B", None),
                    ("C", None),
                    ("F", 0.0),
                    ("F", 1.0),
                    ("pca_B", 1.0),
                },
            )
            y_id = make_y_batch_id(b_id, base_id)
            for entry in family:
                self.assertEqual(entry["y_batch_id"], y_id)
                expected_alpha = entry["alpha"] if entry["group"] == "F" else None
                self.assertEqual(
                    entry["artifact_id"],
                    make_sample_artifact_id(
                        entry["group"], "val", alpha=expected_alpha
                    ),
                )
        for actual, d_id in d_ids.items():
            family = [
                entry
                for entry in sample_runs
                if entry["flow_id"] == d_id and entry["is_canonical"]
            ]
            labels = {(entry["group"], entry["alpha"]) for entry in family}
            self.assertEqual(
                labels,
                {
                    ("D", None),
                    ("E", 0.0),
                    ("E", 1.0),
                    ("pca_D", 1.0),
                },
            )
            for entry in family:
                self.assertEqual(entry["y_batch_id"], make_y_batch_id(d_id, base_id))
                self.assertAlmostEqual(entry["sig2_actual"], actual)
        self.assertEqual(plan["not_evaluable"], [])

    def test_plan_geometry_not_evaluable_keeps_abc_and_records_reason(self):
        protocol = build_cifar10_protocol(
            dims="4",
            seeds=[0],
            variances="0,0.001",
            match_modes="matched_energy,matched_variance",
            alphas="0,1",
            n_samples=4,
        )
        geometry = {
            (4, 0): {
                "geometry_id": "geo_cifar_no_normals",
                "geometry_dir": "/tmp/geo_cifar_no_normals",
                "status": "not_evaluable",
                "reason": "d_used_ge_D_no_normal_space",
                "d_est": 4.0,
                "d_used": 4,
                "relative_codim": 0.0,
                "rounding_rule": "round",
                "k_values": [6, 12],
                "reference_k": 12,
            }
        }
        plan = build_cifar10_full_plan(protocol, geometry_by_pair=geometry, split="val")
        self.assertEqual({flow["group"] for flow in plan["flow_runs"]}, {"A", "B"})
        planned_groups = {
            entry["group"]
            for entry in plan["sample_runs"]
            if entry["status"] == "planned"
        }
        self.assertEqual(planned_groups, {"A", "B", "C"})
        skipped_groups = {entry["group"] for entry in plan["not_evaluable"]}
        self.assertEqual(skipped_groups, {"D", "E", "pca_D", "F", "pca_B"})
        for entry in plan["not_evaluable"]:
            self.assertEqual(entry["status"], "not_evaluable")
            self.assertIn("d_used_ge_D_no_normal_space", entry["reason"])


if __name__ == "__main__":
    unittest.main()
