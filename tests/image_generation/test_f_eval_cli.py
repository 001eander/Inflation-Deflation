"""CLI tests for paired F/pca_B evaluation, metrics and memory diagnostics."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from image_generation.artifacts import Layout, load_manifest, verify_run
from image_generation.features import MNIST_EXTRACTOR_ID
from image_generation.flows import default_flow_id
from image_generation.sampling import (
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
)
from tests.image_generation._f_fixture import write_geometry_run
from tests.image_generation._helpers import run_main, write_synthetic_mnist


class GroupFEvaluationCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data_root = cls.tmp / "data"
        cls.output_root = cls.tmp / "outputs"
        cls.logs_root = cls.tmp / "logs"
        write_synthetic_mnist(cls.data_root, n_train=60, n_test=12, seed=0)
        cls.dim = 4
        cls.seed = 0
        cls.n_samples = 4
        cls.sample_seed = 3
        cls.sig2 = 0.001
        common = [
            "--dataset",
            "mnist",
            "--seed",
            str(cls.seed),
            "--split-seed",
            "1224",
            "--val-fraction",
            "0.1",
            "--max-train-samples",
            "30",
            "--max-val-samples",
            "8",
            "--max-test-samples",
            "6",
            "--data-root",
            str(cls.data_root),
            "--output-root",
            str(cls.output_root),
            "--logs-root",
            str(cls.logs_root),
            "--job-tag",
            "f_eval_setup",
            "--device",
            "cpu",
        ]
        codec_args = [
            "train-codec",
            "--latent-dim",
            str(cls.dim),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--learning-rate",
            "0.01",
            "--hidden-dims",
            "8,4",
            *common,
        ]
        code, _, err = run_main(codec_args)
        if code != 0:
            raise RuntimeError(f"codec setup failed: {err}")
        extractor_args = [
            "prepare-extractor",
            "--name",
            MNIST_EXTRACTOR_ID,
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--learning-rate",
            "0.01",
            *common,
        ]
        code, _, err = run_main(extractor_args)
        if code != 0:
            raise RuntimeError(f"extractor setup failed: {err}")
        cls.layout = Layout(cls.output_root)
        cls.codec_dir = cls.layout.codec_dir("mnist", cls.dim, cls.seed)
        cls.extractor_dir = cls.layout.extractor_dir(MNIST_EXTRACTOR_ID)
        flow_args = [
            "train-flow",
            "--dataset",
            "mnist",
            "--latent-dim",
            str(cls.dim),
            "--seed",
            str(cls.seed),
            "--epochs",
            "1",
            "--max-steps",
            "1",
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
            "f_eval_flow_setup",
            "--device",
            "cpu",
            "--inflation",
            "iid",
            "--variance",
            str(cls.sig2),
            "--noise-seed",
            "4",
        ]
        code, _, err = run_main(flow_args)
        if code != 0:
            raise RuntimeError(f"B flow setup failed: {err}")
        cls.flow_id = default_flow_id(
            "mnist", cls.dim, cls.seed, inflation="iid", sig2=cls.sig2
        )
        cls.flow_dir = cls.layout.flow_dir("mnist", cls.dim, cls.seed, cls.flow_id)
        cls.geometry_dir, cls.geometry_id, _ = write_geometry_run(
            cls.output_root,
            cls.codec_dir,
            dataset="mnist",
            dim=cls.dim,
            seed=cls.seed,
            tangent_dim=2,
            k_values=(6, 12),
            reference_k=12,
            max_kth_distance=100.0,
            max_direction_change_degrees=180.0,
        )
        cls.base_batch_id = make_base_batch_id(cls.dim, cls.n_samples, cls.sample_seed)
        cls.y_batch_id = make_y_batch_id(cls.flow_id, cls.base_batch_id)
        for group, extra in (
            ("B", None),
            ("C", None),
            ("F", ["--alphas", "0,1"]),
            ("pca_B", ["--geometry-id", cls.geometry_id]),
        ):
            sample_args = [
                "sample",
                "--dataset",
                "mnist",
                "--latent-dim",
                str(cls.dim),
                "--seed",
                str(cls.seed),
                "--group",
                group,
                "--n-samples",
                str(cls.n_samples),
                "--sample-seed",
                str(cls.sample_seed),
                "--split",
                "val",
                "--batch-size",
                "2",
                "--png-max-images",
                "4",
                "--codec-dir",
                str(cls.codec_dir),
                "--flow-dir",
                str(cls.flow_dir),
                "--output-root",
                str(cls.output_root),
                "--logs-root",
                str(cls.logs_root),
                "--job-tag",
                f"f_eval_sample_{group}",
                "--device",
                "cpu",
                "--inflation",
                "iid",
                "--variance",
                str(cls.sig2),
            ]
            if extra:
                sample_args.extend(extra)
            code, _, err = run_main(sample_args)
            if code != 0:
                raise RuntimeError(f"{group} sample setup failed: {err}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _eval_paired_args(
        self,
        *,
        output_root: Path,
        logs_root: Path,
        eval_id: str | None = None,
        extra: list[str] | None = None,
    ) -> list[str]:
        args = [
            "evaluate-paired",
            "--dataset",
            "mnist",
            "--latent-dim",
            str(self.dim),
            "--seed",
            str(self.seed),
            "--variance",
            str(self.sig2),
            "--n-samples",
            str(self.n_samples),
            "--sample-seed",
            str(self.sample_seed),
            "--split",
            "val",
            "--alphas",
            "0,1",
            "--codec-dir",
            str(self.codec_dir),
            "--extractor-dir",
            str(self.extractor_dir),
            "--data-root",
            str(self.data_root),
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            "f_eval_paired_job",
            "--device",
            "cpu",
            "--pr-k",
            "2",
            "--chunk-size",
            "4",
            "--batch-size",
            "4",
            "--png-max-images",
            "4",
            "--memory-quantile",
            "0.25",
            "--memory-max-cases",
            "2",
        ]
        if eval_id is not None:
            args.extend(["--eval-id", eval_id])
        if extra:
            args.extend(extra)
        return args

    def _sample_dir(
        self, group: str, *, alpha=None, layout: Layout | None = None
    ) -> Path:
        target = layout or self.layout
        artifact_id = (
            make_sample_artifact_id("F", "val", alpha=float(alpha))
            if group == "F"
            else make_sample_artifact_id(group, "val")
        )
        return target.sample_dir(
            "mnist", self.dim, self.seed, self.flow_id, self.y_batch_id, artifact_id
        )

    def test_01_paired_evaluation_metrics_memory_and_arrays(self) -> None:
        code, stdout, err = run_main(
            self._eval_paired_args(
                output_root=self.output_root,
                logs_root=self.logs_root,
                eval_id="eval_paired_full",
            )
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("evaluate-paired eval_paired_full status=ok", stdout)
        layout = Layout(self.output_root)
        eval_dir = layout.evaluation_dir(
            "mnist", self.dim, self.seed, "eval_paired_full"
        )
        report = verify_run(eval_dir)
        self.assertTrue(report["ok"], msg=str(report["problems"]))
        manifest = load_manifest(eval_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["stage"], "evaluate-paired")
        self.assertEqual(manifest["geometry_id"], self.geometry_id)
        self.assertTrue(manifest["geometry_comparison_evaluable"])
        self.assertTrue(manifest["library_verification_ok"])

        expected_labels = {"B", "C", "F_alpha_0", "F_alpha_1", "pca_B"}
        metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertTrue(metrics["finite"])
        self.assertEqual(set(metrics["labels"]), expected_labels)
        self.assertEqual(set(metrics["groups"]), expected_labels)
        self.assertEqual(metrics["extractor_id"], MNIST_EXTRACTOR_ID)
        self.assertEqual(metrics["geometry_id"], self.geometry_id)
        self.assertTrue(metrics["geometry_comparison_evaluable"])
        self.assertFalse(metrics["not_evaluable"])
        for label, group_doc in metrics["groups"].items():
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
            ):
                self.assertTrue(np.isfinite(group_doc[key]), msg=f"{label}:{key}")
            self.assertGreaterEqual(group_doc["precision"], 0.0)
            self.assertLessEqual(group_doc["precision"], 1.0)
            self.assertGreaterEqual(group_doc["recall"], 0.0)
            self.assertLessEqual(group_doc["recall"], 1.0)
            if group_doc["group"] in ("F", "pca_B"):
                self.assertEqual(group_doc["geometry_id"], self.geometry_id)
                self.assertEqual(
                    group_doc["neighborhood_id"], metrics["neighborhood_id"]
                )
                self.assertTrue(group_doc["geometry_comparison_evaluable"])
            for key in (
                "retrieval_s",
                "local_pca_s",
                "gradient_s",
                "score_s",
                "update_s",
                "decode_s",
                "sampling_pipeline_s",
                "sample_e2e_s",
            ):
                self.assertIn(key, group_doc["timings"])
                self.assertGreaterEqual(group_doc["timings"][key], 0.0)
            if group_doc["group"] in ("F", "pca_B"):
                self.assertEqual(group_doc["reliable_count"], self.n_samples)
                self.assertEqual(group_doc["fallback_count"], 0)
            for key in (
                "codec_load_s",
                "memory_split_load_s",
                "feature_extraction_s",
                "metrics_s",
                "memory_s",
                "e2e_s",
            ):
                self.assertIn(key, metrics["timings"])
                self.assertGreaterEqual(metrics["timings"][key], 0.0)

        # Paired sample PNG and aligned arrays.
        self.assertTrue((eval_dir / "paired_samples.png").is_file())
        self.assertGreater((eval_dir / "paired_samples.png").stat().st_size, 0)
        with Image.open(eval_dir / "paired_samples.png") as image:
            self.assertGreater(image.size[0], 0)
        paired = np.load(eval_dir / "paired_arrays.npz", allow_pickle=False)
        keys = metrics["paired"]["array_keys"]
        self.assertEqual(set(keys), expected_labels)
        b_dir = self._sample_dir("B")
        np.testing.assert_array_equal(
            paired["sample_ids"], np.load(b_dir / "sample_ids.npy")
        )
        for label, mapping in keys.items():
            if label == "F_alpha_0":
                run_dir = self._sample_dir("F", alpha=0.0)
            elif label == "F_alpha_1":
                run_dir = self._sample_dir("F", alpha=1.0)
            else:
                run_dir = self._sample_dir(label)
            np.testing.assert_array_equal(
                paired[mapping["images"]],
                np.load(run_dir / "generated_images.npy"),
                err_msg=label,
            )
            np.testing.assert_array_equal(
                paired[mapping["latents"]],
                np.load(run_dir / "y_latents.npy"),
                err_msg=label,
            )

        # CSV table rows and timing columns.
        with (eval_dir / "paired_metrics.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), len(expected_labels))
        self.assertEqual({row["label"] for row in rows}, expected_labels)
        for row in rows:
            self.assertTrue(np.isfinite(float(row["frechet_distance"])))
            self.assertTrue(np.isfinite(float(row["coverage"])))
            self.assertGreaterEqual(
                float(row["e2e_s"] if "e2e_s" in row else row["evaluation_e2e_s"]), 0.0
            )

        # Memory diagnostics in extracted feature space.
        memory = json.loads((eval_dir / "memory.json").read_text(encoding="utf-8"))
        self.assertEqual(memory["extractor"]["extractor_id"], MNIST_EXTRACTOR_ID)
        self.assertEqual(memory["neighbor_k"], 1)
        self.assertEqual(memory["distance_metric"], "euclidean")
        self.assertEqual(set(memory["groups"]), expected_labels)
        self.assertEqual(memory["thresholds"]["quantile"], 0.25)
        distances = np.load(eval_dir / "memory_distances.npz", allow_pickle=False)
        heldout_distances = distances["heldout_distances"].astype(np.float64)
        self.assertEqual(len(heldout_distances), memory["n_heldout"])
        expected_threshold = float(np.quantile(heldout_distances, 0.25))
        self.assertAlmostEqual(
            memory["thresholds"]["heldout_quantile_distance"],
            expected_threshold,
            places=5,
        )
        self.assertAlmostEqual(
            memory["thresholds"]["heldout_min_distance"],
            float(np.min(heldout_distances)),
            places=5,
        )
        self.assertEqual(memory["examples_group"], memory["examples_group"])
        for label, group_doc in memory["groups"].items():
            array_key = memory["array_keys"][label]
            gen_distances = distances[array_key["generated_distances"]].astype(
                np.float64
            )
            gen_ids = distances[array_key["generated_sample_ids"]]
            self.assertEqual(len(gen_distances), self.n_samples)
            self.assertEqual(
                group_doc["memory"]["flagged_count"],
                int(np.sum(gen_distances <= expected_threshold)),
            )
            expected_case_ids = [
                int(gen_ids[index])
                for index in np.lexsort((gen_ids, gen_distances))[
                    gen_distances[np.lexsort((gen_ids, gen_distances))]
                    <= expected_threshold
                ]
            ]
            self.assertEqual(group_doc["memory"]["case_ids"], expected_case_ids)
            for case in group_doc["memory"]["cases"]:
                self.assertIn(case["sample_id"], expected_case_ids)
                self.assertLessEqual(case["distance"], expected_threshold + 1e-5)
                self.assertIn("nearest_train_id", case)
            self.assertIn("distance_stats", group_doc)
            self.assertTrue(np.isfinite(group_doc["ks_statistic"]))
        for name in (
            "memory_distances.png",
            "memory_examples.png",
            "library_verification.json",
        ):
            path = eval_dir / name
            self.assertTrue(path.is_file(), msg=name)
            self.assertGreater(path.stat().st_size, 0, msg=name)
        with Image.open(eval_dir / "memory_examples.png") as image:
            self.assertGreater(image.size[0], 0)

        library_doc = metrics["library_verification"]
        self.assertTrue(library_doc["ok"])
        feature_library = library_doc["feature_library"]
        self.assertTrue(feature_library["ok"])
        self.assertTrue(feature_library["subset_of_train"])
        self.assertEqual(feature_library["val_overlap"], 0)
        self.assertEqual(feature_library["test_overlap"], 0)
        geometry_library = library_doc["geometry_library"]
        self.assertTrue(geometry_library["ok"])
        self.assertTrue(geometry_library["applicable"])
        self.assertEqual(geometry_library["val_overlap"], 0)
        self.assertEqual(geometry_library["test_overlap"], 0)
        self.assertTrue(geometry_library["subset_of_train"])

    def test_02_evaluate_single_f_run_computes_memory_and_coordinates(self) -> None:
        layout = Layout(self.output_root)
        f1_dir = self._sample_dir("F", alpha=1.0)
        eval_id = "eval_f1_memory"
        code, _, err = run_main(
            [
                "evaluate",
                "--run-dir",
                str(f1_dir),
                "--extractor-dir",
                str(self.extractor_dir),
                "--data-root",
                str(self.data_root),
                "--output-root",
                str(self.output_root),
                "--logs-root",
                str(self.logs_root),
                "--job-tag",
                "f_eval_single_job",
                "--device",
                "cpu",
                "--pr-k",
                "2",
                "--chunk-size",
                "4",
                "--batch-size",
                "4",
                "--png-max-images",
                "4",
                "--memory-quantile",
                "0.25",
                "--memory-max-cases",
                "2",
                "--eval-id",
                eval_id,
            ]
        )
        self.assertEqual(code, 0, msg=err)
        eval_dir = layout.evaluation_dir("mnist", self.dim, self.seed, eval_id)
        self.assertTrue(verify_run(eval_dir)["ok"])
        metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["group"], "F")
        self.assertEqual(metrics["alpha"], 1.0)
        self.assertEqual(metrics["geometry_id"], self.geometry_id)
        self.assertEqual(metrics["neighborhood_id"], metrics["neighborhood_id"])
        self.assertTrue(metrics["finite"])
        self.assertIn("memory", metrics)
        self.assertIsNotNone(metrics["memory"])
        self.assertEqual(
            metrics["memory"]["extractor"]["extractor_id"], MNIST_EXTRACTOR_ID
        )
        self.assertEqual(
            metrics["memory"]["groups"]["F_alpha_1"]["n_samples"], self.n_samples
        )
        self.assertTrue(metrics["library_verification"]["ok"])
        self.assertTrue(
            metrics["library_verification"]["geometry_library"]["applicable"]
        )
        for name in (
            "memory.json",
            "memory_distances.npz",
            "memory_distances.png",
            "memory_examples.png",
        ):
            self.assertTrue((eval_dir / name).is_file(), msg=name)
        self.assertGreaterEqual(metrics["timings"]["memory_s"], 0.0)
        self.assertTrue(metrics["fallback_counts"]["ok"] == self.n_samples)

        # Coordinate-based evaluate (without --run-dir) resolves the F run id.
        code, _, err = run_main(
            [
                "evaluate",
                "--dataset",
                "mnist",
                "--latent-dim",
                str(self.dim),
                "--seed",
                str(self.seed),
                "--group",
                "F",
                "--inflation",
                "iid",
                "--variance",
                str(self.sig2),
                "--alpha",
                "1",
                "--n-samples",
                str(self.n_samples),
                "--sample-seed",
                str(self.sample_seed),
                "--split",
                "val",
                "--flow-id",
                self.flow_id,
                "--extractor-dir",
                str(self.extractor_dir),
                "--data-root",
                str(self.data_root),
                "--output-root",
                str(self.output_root),
                "--logs-root",
                str(self.logs_root),
                "--job-tag",
                "f_eval_coord_job",
                "--device",
                "cpu",
                "--pr-k",
                "2",
                "--chunk-size",
                "4",
                "--batch-size",
                "4",
                "--png-max-images",
                "4",
                "--no-memory-check",
                "--eval-id",
                "eval_f1_coords",
            ]
        )
        self.assertEqual(code, 0, msg=err)
        coord_dir = layout.evaluation_dir(
            "mnist", self.dim, self.seed, "eval_f1_coords"
        )
        coord_metrics = json.loads(
            (coord_dir / "metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(coord_metrics["group"], "F")
        self.assertEqual(coord_metrics["alpha"], 1.0)
        self.assertEqual(
            coord_metrics["sample_run_id"], load_manifest(f1_dir)["run_id"]
        )
        self.assertIsNone(coord_metrics["memory"])
        self.assertTrue(verify_run(coord_dir)["ok"])

    def test_03_corrupt_sample_artifact_failure_is_localized(self) -> None:
        corrupt_root = self.tmp / "corrupt_outputs"
        corrupt_logs = self.tmp / "corrupt_logs"
        shutil.copytree(self.output_root, corrupt_root)
        f1_dir = self._sample_dir("F", alpha=1.0, layout=Layout(corrupt_root))
        target_file = f1_dir / "generated_images.npy"
        self.assertTrue(target_file.is_file())
        target_file.unlink()
        code, _, stderr = run_main(
            self._eval_paired_args(
                output_root=corrupt_root,
                logs_root=corrupt_logs,
                eval_id="eval_paired_corrupt",
            )
        )
        self.assertNotEqual(code, 0)
        eval_dir = Layout(corrupt_root).evaluation_dir(
            "mnist", self.dim, self.seed, "eval_paired_corrupt"
        )
        manifest = load_manifest(eval_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["exit_code"], 1)
        self.assertIn(str(eval_dir), manifest["reason"])
        self.assertIn(str(f1_dir), manifest["reason"])
        self.assertIn(load_manifest(f1_dir)["run_id"], manifest["reason"])
        self.assertIn(str(eval_dir), stderr)
        self.assertTrue(verify_run(eval_dir)["ok"])


if __name__ == "__main__":
    unittest.main()
