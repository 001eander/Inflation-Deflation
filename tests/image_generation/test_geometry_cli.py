"""CLI tests for latent-geometry diagnostics and failure localization."""

from __future__ import annotations

import csv
import io
import json
import shutil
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
from image_generation.codec import load_normalization
from image_generation.latent_geometry import (
    LatentBank,
    find_geometry_runs,
    load_geometry_diagnostics,
    make_geometry_id,
    resolve_geometry_dir,
)


def _write_idx_images(path: Path, images: np.ndarray) -> None:
    n, rows, cols = images.shape
    header = struct.pack(">IIII", 0x00000803, n, rows, cols)
    path.write_bytes(header + np.ascontiguousarray(images, dtype=np.uint8).tobytes())


def _write_idx_labels(path: Path, labels: np.ndarray) -> None:
    n = len(labels)
    header = struct.pack(">II", 0x00000801, n)
    path.write_bytes(header + np.ascontiguousarray(labels, dtype=np.uint8).tobytes())


def _write_lowdim_mnist(
    data_root: Path, *, n_train: int = 100, n_test: int = 10, seed: int = 0
) -> None:
    """Synthetic MNIST images lying on a 2-D affine pixel manifold."""
    rng = np.random.default_rng(seed)
    pattern_a = rng.normal(size=(28, 28))
    pattern_a /= float(np.max(np.abs(pattern_a)))
    pattern_b = rng.normal(size=(28, 28))
    pattern_b /= float(np.max(np.abs(pattern_b)))

    def _make(count: int, offset: int) -> np.ndarray:
        local = np.random.default_rng(seed + offset)
        a = local.uniform(-0.35, 0.35, size=count)
        b = local.uniform(-0.35, 0.35, size=count)
        values = 0.5 + 0.5 * (
            a[:, None, None] * pattern_a[None, :, :]
            + b[:, None, None] * pattern_b[None, :, :]
        )
        return np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8)

    raw = data_root / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    train_images = _make(n_train, 11)
    test_images = _make(n_test, 97)
    _write_idx_images(raw / "train-images-idx3-ubyte", train_images)
    _write_idx_labels(
        raw / "train-labels-idx1-ubyte",
        np.arange(n_train, dtype=np.uint8) % 10,
    )
    _write_idx_images(raw / "t10k-images-idx3-ubyte", test_images)
    _write_idx_labels(
        raw / "t10k-labels-idx1-ubyte",
        np.arange(n_test, dtype=np.uint8) % 10,
    )


class GeometryCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data_root = cls.tmp / "data"
        _write_lowdim_mnist(cls.data_root)
        cls.codec_output = cls.tmp / "codec_outputs"
        cls.codec_logs = cls.tmp / "codec_logs"
        args = [
            "train-codec",
            "--dataset",
            "mnist",
            "--latent-dim",
            "8",
            "--hidden-dims",
            "16,8",
            "--seed",
            "0",
            "--epochs",
            "2",
            "--batch-size",
            "16",
            "--learning-rate",
            "0.01",
            "--split-seed",
            "1224",
            "--val-fraction",
            "0.1",
            "--max-train-samples",
            "80",
            "--max-val-samples",
            "8",
            "--max-test-samples",
            "6",
            "--data-root",
            str(cls.data_root),
            "--output-root",
            str(cls.codec_output),
            "--logs-root",
            str(cls.codec_logs),
            "--job-tag",
            "codec_setup",
            "--device",
            "cpu",
        ]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(args)
        if code != 0:
            raise RuntimeError(
                f"failed to build test codec: code={code} stderr={stderr.getvalue()}"
            )
        cls.codec_dir = Layout(cls.codec_output).codec_dir("mnist", 8, 0)
        cls.codec_manifest = load_manifest(cls.codec_dir)
        cls.codec_doc = json.loads((cls.codec_dir / "codec.json").read_text())
        cls.splits_doc = json.loads((cls.codec_dir / "splits.json").read_text())
        cls.norm = load_normalization(
            cls.codec_dir / "normalization.npz", expected_dim=8
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @staticmethod
    def _run_main(args: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def _geometry_args(
        self,
        *,
        output_root: Path,
        logs_root: Path,
        job_tag: str,
        codec_dir: Path | None = None,
        extra: list[str] | None = None,
    ) -> list[str]:
        args = [
            "geometry",
            "--dataset",
            "mnist",
            "--latent-dim",
            "8",
            "--seed",
            "0",
            "--codec-dir",
            str(codec_dir if codec_dir is not None else self.codec_dir),
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            job_tag,
            "--worker",
            "0",
            "--device",
            "cpu",
            "--k-list",
            "6",
            "12",
            "--reference-k",
            "12",
            "--rounding-rule",
            "round",
            "--val-quantile",
            "0.9",
            "--n-example-neighbors",
            "3",
            "--n-examples",
            "3",
            "--max-train-samples",
            "50",
            "--max-val-samples",
            "6",
            "--twonn-bootstrap",
            "20",
            "--timing-max-queries",
            "3",
            "--n-far-cases",
            "2",
        ]
        if extra:
            args.extend(extra)
        return args

    def test_geometry_cli_artifacts_reproducibility_and_lookup(self) -> None:
        from PIL import Image

        output_root = self.tmp / "geometry_outputs"
        logs_root = self.tmp / "geometry_logs"
        code, stdout, stderr = self._run_main(
            self._geometry_args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="geometry_cli_job",
            )
        )
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn("geometry geo_mnist_D8_seed0_", stdout)
        self.assertIn("status=ok", stdout)
        self.assertFalse((output_root / "sphere_correlated").exists())

        seed_root = output_root / "geometry" / "mnist" / "D_8" / "seed_0"
        dirs = sorted(path for path in seed_root.iterdir() if path.is_dir())
        self.assertEqual(len(dirs), 1)
        geometry_dir = dirs[0]
        self.assertTrue(geometry_dir.name.startswith("geo_mnist_D8_seed0_"))
        report = verify_run(geometry_dir)
        self.assertTrue(report["ok"], msg=str(report["problems"]))

        expected_files = [
            "config.json",
            "manifest.json",
            "artifacts.json",
            "walltime.txt",
            "geometry.json",
            "twonn.json",
            "thresholds.json",
            "reliability.json",
            "reliability.csv",
            "multiscale.csv",
            "queries.csv",
            "latent_bank.npy",
            "latent_ids.npy",
            "latent_index.pkl",
            "neighbors.npz",
            "examples.json",
            "examples.png",
        ]
        for name in expected_files:
            self.assertTrue((geometry_dir / name).is_file(), msg=f"missing {name}")
        self.assertGreater((geometry_dir / "examples.png").stat().st_size, 0)
        with Image.open(geometry_dir / "examples.png") as image:
            self.assertGreater(image.size[0], 0)
            self.assertGreater(image.size[1], 0)

        manifest = load_manifest(geometry_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["exit_code"], 0)
        self.assertEqual(manifest["stage"], "geometry")
        self.assertEqual(manifest["dataset"], "mnist")
        self.assertEqual(manifest["D"], 8)
        self.assertEqual(manifest["seed"], 0)
        self.assertEqual(manifest["geometry_id"], geometry_dir.name)
        self.assertEqual(manifest["codec_id"], self.codec_doc["model_id"])
        self.assertEqual(manifest["normalization_id"], self.norm.normalization_id)
        self.assertEqual(manifest["split_id"], self.splits_doc["split_id"])
        self.assertEqual(manifest["geometry_status"], "ok")
        self.assertEqual(manifest["n_bank"], 50)
        self.assertEqual(manifest["n_val_queries"], 6)
        self.assertGreaterEqual(manifest["d_used"], 1)
        self.assertLess(manifest["d_used"], 8)
        self.assertAlmostEqual(
            manifest["relative_codim"], (8 - manifest["d_used"]) / 8.0
        )
        self.assertGreater(manifest["bank_bytes"], 0)
        self.assertEqual(manifest["bank_bytes"], 50 * 8 * 4 + 50 * 8)
        self.assertGreater(manifest["index_bytes"], 0)
        self.assertEqual(
            manifest["index_bytes"],
            (geometry_dir / "latent_index.pkl").stat().st_size,
        )
        self.assertEqual(
            manifest["bank_file_bytes"],
            (geometry_dir / "latent_bank.npy").stat().st_size
            + (geometry_dir / "latent_ids.npy").stat().st_size,
        )
        for key in (
            "twonn_s",
            "multiscale_val_s",
            "calibration_s",
            "constructed_s",
            "examples_s",
            "artifact_load_s",
            "bank_build_s",
            "bank_save_s",
            "examples_render_s",
            "geometry_total_s",
            "retrieval_ms_per_query_mean",
            "retrieval_ms_per_query_median",
            "local_pca_ms_per_query_mean",
            "local_pca_ms_per_query_median",
        ):
            self.assertIn(key, manifest["timings"])
            self.assertGreaterEqual(manifest["timings"][key], 0.0)
        latency = manifest["query_latency"]
        self.assertEqual(latency["timed_query_count"], 3)
        for part in ("retrieval_ms", "local_pca_ms"):
            for field in (
                "per_query_scale_mean",
                "per_query_scale_median",
                "per_query_all_scales_mean",
                "per_query_all_scales_median",
            ):
                self.assertIn(field, latency[part])
                self.assertGreaterEqual(latency[part][field], 0.0)

        config_doc = json.loads((geometry_dir / "config.json").read_text())
        config = config_doc["config"]
        self.assertEqual(config_doc["stage"], "geometry")
        self.assertEqual(config["geometry_id"], geometry_dir.name)
        self.assertEqual(config["codec_id"], self.codec_doc["model_id"])
        self.assertEqual(config["normalization_id"], self.norm.normalization_id)
        self.assertEqual(config["split_id"], self.splits_doc["split_id"])
        self.assertEqual(config["k_values"], [6, 12])
        self.assertEqual(config["reference_k"], 12)
        self.assertEqual(config["rounding_rule"], "round")
        self.assertAlmostEqual(config["val_quantile"], 0.9)
        self.assertEqual(config["max_train_samples"], 50)
        self.assertEqual(config["max_val_samples"], 6)
        self.assertEqual(make_geometry_id("mnist", 8, 0, config), geometry_dir.name)
        changed = dict(config)
        changed["rounding_rule"] = "floor"
        self.assertNotEqual(make_geometry_id("mnist", 8, 0, changed), geometry_dir.name)

        artifacts = load_artifacts(geometry_dir)
        roles = {entry["role"] for entry in artifacts["outputs"]}
        for role in (
            "latent_bank",
            "latent_ids",
            "latent_index",
            "twonn_json",
            "thresholds_json",
            "reliability_json",
            "reliability_csv",
            "multiscale_csv",
            "queries_csv",
            "neighbors_npz",
            "examples_json",
            "examples_png",
            "geometry_json",
        ):
            self.assertIn(role, roles)

        lookup = find_geometry_runs(
            Layout(output_root),
            "mnist",
            8,
            0,
            codec_id=self.codec_doc["model_id"],
            normalization_id=self.norm.normalization_id,
            split_id=self.splits_doc["split_id"],
        )
        self.assertEqual(lookup, [geometry_dir])
        self.assertEqual(
            resolve_geometry_dir(
                Layout(output_root),
                "mnist",
                8,
                0,
                codec_id=self.codec_doc["model_id"],
                normalization_id=self.norm.normalization_id,
                split_id=self.splits_doc["split_id"],
            ),
            geometry_dir,
        )
        self.assertEqual(
            resolve_geometry_dir(
                Layout(output_root),
                "mnist",
                8,
                0,
                geometry_id=geometry_dir.name,
            ),
            geometry_dir,
        )
        self.assertEqual(
            find_geometry_runs(Layout(output_root), "mnist", 8, 0, codec_id="wrong_id"),
            [],
        )
        with self.assertRaises(FileNotFoundError):
            resolve_geometry_dir(
                Layout(output_root), "mnist", 8, 0, codec_id="wrong_id"
            )
        loaded_diag = load_geometry_diagnostics(geometry_dir)
        self.assertEqual(loaded_diag["geometry_id"], geometry_dir.name)
        self.assertEqual(loaded_diag["geometry"]["status"], "ok")
        self.assertEqual(loaded_diag["manifest"]["status"], "ok")

        twonn_doc = json.loads((geometry_dir / "twonn.json").read_text())
        self.assertEqual(twonn_doc["status"], "ok")
        self.assertEqual(twonn_doc["estimator"], "twonn")
        self.assertEqual(twonn_doc["d_used"], manifest["d_used"])
        self.assertAlmostEqual(twonn_doc["d_est"], manifest["d_est"])
        self.assertEqual(twonn_doc["rounding_rule"], "round")
        self.assertIn("bootstrap_std", twonn_doc)
        self.assertIn("duplicate_effect", twonn_doc)
        self.assertAlmostEqual(
            twonn_doc["relative_codimension"], (8 - twonn_doc["d_used"]) / 8.0
        )

        thresholds_doc = json.loads((geometry_dir / "thresholds.json").read_text())
        self.assertEqual(thresholds_doc["split"], "val")
        self.assertEqual(thresholds_doc["reference_k"], 12)
        self.assertEqual(thresholds_doc["n_queries"], 6)
        self.assertAlmostEqual(thresholds_doc["val_quantile"], 0.9)
        self.assertGreater(thresholds_doc["max_kth_distance"], 0.0)
        self.assertGreaterEqual(thresholds_doc["max_direction_change_degrees"], 0.0)
        self.assertIn("6", thresholds_doc["per_scale"])
        self.assertIn("12", thresholds_doc["per_scale"])

        reliability_doc = json.loads((geometry_dir / "reliability.json").read_text())
        self.assertFalse(reliability_doc["not_evaluable"])
        validation = reliability_doc["validation"]
        self.assertEqual(validation["total"], 6)
        self.assertEqual(sum(validation["counts"].values()), 6)
        self.assertAlmostEqual(
            validation["reliable_fraction"] + validation["unreliable_fraction"],
            1.0,
        )
        constructed = reliability_doc["constructed"]
        self.assertGreater(constructed["count"], 0)
        self.assertEqual(sum(constructed["counts"].values()), constructed["count"])
        self.assertEqual(
            set(constructed["by_target"]), {"far", "rank_deficient", "unstable"}
        )
        self.assertGreaterEqual(
            constructed["by_target"]["rank_deficient"]["counts"]["rank_deficient"],
            1,
        )
        self.assertGreaterEqual(
            constructed["by_target"]["unstable"]["counts"]["unstable"], 1
        )
        self.assertEqual(constructed["by_target"]["far"]["counts"]["too_far"], 2)

        with (geometry_dir / "queries.csv").open() as handle:
            query_rows = list(csv.DictReader(handle))
        self.assertEqual(len(query_rows), 6 + constructed["count"])
        self.assertEqual(
            sum(1 for row in query_rows if row["case_set"] == "validation"), 6
        )
        self.assertTrue(
            all(
                row["case_set"] == "validation"
                for row in query_rows
                if row["scope"] == "val"
            )
        )
        with (geometry_dir / "multiscale.csv").open() as handle:
            multiscale_rows = list(csv.DictReader(handle))
        self.assertEqual(len(multiscale_rows), 2)
        self.assertEqual([row["k"] for row in multiscale_rows], ["6", "12"])
        self.assertEqual(
            [row["is_reference_k"] for row in multiscale_rows], ["False", "True"]
        )
        self.assertTrue(
            all(int(row["numerical_rank_max"]) <= 8 for row in multiscale_rows)
        )
        with (geometry_dir / "reliability.csv").open() as handle:
            reliability_rows = list(csv.DictReader(handle))
        scopes = [row["scope"] for row in reliability_rows]
        self.assertIn("validation", scopes)
        self.assertIn("constructed", scopes)
        self.assertIn("constructed_far", scopes)
        self.assertIn("constructed_rank_deficient", scopes)
        self.assertIn("constructed_unstable", scopes)

        bank_ids = np.load(geometry_dir / "latent_ids.npy", allow_pickle=False)
        bank_latents = np.load(geometry_dir / "latent_bank.npy", allow_pickle=False)
        train_ids = np.load(self.codec_dir / "train_ids.npy", allow_pickle=False)
        val_ids = np.load(self.codec_dir / "val_ids.npy", allow_pickle=False)
        test_ids = np.load(self.codec_dir / "test_ids.npy", allow_pickle=False)
        self.assertEqual(bank_latents.shape, (50, 8))
        self.assertEqual(bank_latents.dtype, np.float32)
        self.assertEqual(bank_ids.dtype, np.int64)
        self.assertEqual(len(bank_ids), 50)
        self.assertTrue(set(bank_ids.tolist()) <= set(train_ids.tolist()))
        self.assertFalse(set(bank_ids.tolist()) & set(val_ids.tolist()))
        self.assertFalse(set(bank_ids.tolist()) & set(test_ids.tolist()))
        self.assertEqual(len(set(bank_ids.tolist())), 50)
        bank = LatentBank.load(geometry_dir)
        np.testing.assert_array_equal(bank.ids, bank_ids)
        np.testing.assert_allclose(bank.latents, bank_latents)
        excluded = bank.query(
            bank.points[:2],
            k=4,
            query_ids=bank.ids[:2],
            exclude_self=True,
        )
        for row_index in range(2):
            neighbor_ids = bank.ids[excluded.indices[row_index]]
            self.assertNotIn(int(bank.ids[row_index]), neighbor_ids.tolist())

        geometry_doc = json.loads((geometry_dir / "geometry.json").read_text())
        self.assertEqual(geometry_doc["status"], "ok")
        self.assertEqual(geometry_doc["geometry_id"], geometry_dir.name)
        self.assertEqual(
            geometry_doc["binding"]["codec_id"], self.codec_doc["model_id"]
        )
        self.assertEqual(
            geometry_doc["binding"]["normalization_id"], self.norm.normalization_id
        )
        self.assertEqual(
            geometry_doc["binding"]["split_id"], self.splits_doc["split_id"]
        )
        self.assertAlmostEqual(
            geometry_doc["binding"]["normalization_scale"], self.norm.scale
        )
        self.assertEqual(geometry_doc["k_values"], [6, 12])
        self.assertEqual(geometry_doc["reference_k"], 12)
        self.assertEqual(
            geometry_doc["neighborhood_config"]["exclude_self_by_sample_id"], True
        )
        self.assertTrue(geometry_doc["self_exclusion"]["ok"])
        self.assertEqual(geometry_doc["self_exclusion"]["checked_queries"], 3)
        self.assertEqual(
            geometry_doc["bank"]["training_only_validation"]["val_overlap"], 0
        )
        self.assertEqual(
            geometry_doc["bank"]["training_only_validation"]["test_overlap"], 0
        )
        self.assertTrue(
            geometry_doc["bank"]["training_only_validation"]["bank_ids_subset_of_train"]
        )
        self.assertEqual(geometry_doc["bank"]["bank_bytes"], manifest["bank_bytes"])
        self.assertEqual(geometry_doc["bank"]["index_bytes"], manifest["index_bytes"])
        self.assertEqual(geometry_doc["examples"]["n_neighbors"], 3)
        self.assertEqual(geometry_doc["examples"]["n_examples"], 3)
        self.assertIn("query_latency", geometry_doc["timings"])
        self.assertIn("examples_render_s", geometry_doc["timings"])

        examples_doc = json.loads((geometry_dir / "examples.json").read_text())
        self.assertEqual(examples_doc["n_examples"], 3)
        self.assertEqual(examples_doc["n_neighbors"], 3)
        self.assertEqual(len(examples_doc["examples"]), 3)
        for example in examples_doc["examples"]:
            self.assertEqual(len(example["point"]), 8)
            self.assertEqual(len(example["neighbor_ids"]), 3)
            self.assertEqual(len(example["neighbor_distances"]), 3)
            self.assertEqual(len(example["neighbor_points"]), 3)
            self.assertTrue(set(example["neighbor_ids"]) <= set(bank_ids.tolist()))
        with np.load(geometry_dir / "neighbors.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["query_points"].shape, (3, 8))
            self.assertEqual(archive["query_ids"].shape, (3,))
            self.assertEqual(archive["neighbor_indices"].shape, (3, 3))
            self.assertEqual(archive["neighbor_distances"].shape, (3, 3))
            self.assertEqual(archive["neighbor_points"].shape, (3, 3, 8))
            self.assertEqual(archive["neighbor_ids"].shape, (3, 3))
            self.assertEqual(archive["example_names"].shape, (3,))
            self.assertEqual(archive["example_reasons"].shape, (3,))
            self.assertTrue(np.all(np.isin(archive["neighbor_ids"], bank_ids)))
            self.assertTrue(np.issubdtype(archive["query_ids"].dtype, np.integer))
            self.assertFalse(
                np.any(
                    np.isin(
                        archive["query_ids"],
                        bank_ids,
                    )
                )
            )

        rows = read_manifest_tsv(logs_root / "geometry_cli_job" / "manifest.tsv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "ok")
        self.assertEqual(rows[0]["exit_code"], "0")
        self.assertEqual(rows[0]["stage"], "geometry")
        self.assertEqual(rows[0]["geometry_id"], geometry_dir.name)
        self.assertEqual(rows[0]["run_dir"], str(geometry_dir))

        # Deterministic content snapshots before reruns.
        deterministic_files = (
            "twonn.json",
            "thresholds.json",
            "reliability.json",
            "reliability.csv",
            "multiscale.csv",
            "queries.csv",
            "examples.json",
            "latent_bank.npy",
            "latent_ids.npy",
        )
        snapshots = {
            name: (geometry_dir / name).read_bytes() for name in deterministic_files
        }
        geometry_before = json.loads((geometry_dir / "geometry.json").read_text())
        geometry_before.pop("timings", None)
        geometry_before.pop("config_hash", None)
        manifestation_before = (geometry_dir / "manifest.json").read_text()

        # --skip-existing leaves the completed run untouched.
        skip_code, skip_out, skip_err = self._run_main(
            self._geometry_args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="geometry_cli_job",
                extra=["--skip-existing"],
            )
        )
        self.assertEqual(skip_code, 0, msg=skip_err)
        self.assertIn("skipping", skip_out)
        self.assertEqual(
            (geometry_dir / "manifest.json").read_text(), manifestation_before
        )
        self.assertEqual(
            len(read_manifest_tsv(logs_root / "geometry_cli_job" / "manifest.tsv")),
            1,
        )

        # A plain rerun is rejected without touching the completed run.
        rerun_code, _, rerun_err = self._run_main(
            self._geometry_args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="geometry_cli_job",
            )
        )
        self.assertNotEqual(rerun_code, 0)
        self.assertIn(str(geometry_dir), rerun_err)
        self.assertIn("completed", rerun_err)
        self.assertEqual(
            (geometry_dir / "manifest.json").read_text(), manifestation_before
        )

        # --force reruns with the same geometry_id and reproducible statistics.
        force_code, force_out, force_err = self._run_main(
            self._geometry_args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="geometry_cli_job",
                extra=["--force"],
            )
        )
        self.assertEqual(force_code, 0, msg=force_err)
        self.assertIn(geometry_dir.name, force_out)
        self.assertEqual(load_manifest(geometry_dir)["status"], "ok")
        # The same geometry directory is reused; no new directory is created.
        self.assertEqual(
            sorted(path.name for path in seed_root.iterdir() if path.is_dir()),
            [geometry_dir.name],
        )
        for name in deterministic_files:
            self.assertEqual(
                (geometry_dir / name).read_bytes(),
                snapshots[name],
                msg=f"non-deterministic artifact {name}",
            )
        geometry_after = json.loads((geometry_dir / "geometry.json").read_text())
        geometry_after.pop("timings", None)
        geometry_after.pop("config_hash", None)
        self.assertEqual(geometry_after, geometry_before)
        with np.load(geometry_dir / "neighbors.npz", allow_pickle=False) as archive:
            self.assertTrue(np.all(np.isfinite(archive["neighbor_distances"])))
        rows = read_manifest_tsv(logs_root / "geometry_cli_job" / "manifest.tsv")
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["status"] == "ok" for row in rows))
        self.assertTrue(all(row["geometry_id"] == geometry_dir.name for row in rows))

    def test_geometry_cli_marks_no_normal_space_not_evaluable(self) -> None:
        # A 1-D latent codec cannot have a nonzero normal space (d >= D).
        codec_out = self.tmp / "codec1_outputs"
        codec_logs = self.tmp / "codec1_logs"
        train_args = [
            "train-codec",
            "--dataset",
            "mnist",
            "--latent-dim",
            "1",
            "--hidden-dims",
            "8",
            "--seed",
            "0",
            "--epochs",
            "1",
            "--batch-size",
            "16",
            "--learning-rate",
            "0.01",
            "--split-seed",
            "1224",
            "--val-fraction",
            "0.1",
            "--max-train-samples",
            "30",
            "--max-val-samples",
            "4",
            "--max-test-samples",
            "4",
            "--data-root",
            str(self.data_root),
            "--output-root",
            str(codec_out),
            "--logs-root",
            str(codec_logs),
            "--job-tag",
            "codec1_setup",
            "--device",
            "cpu",
        ]
        code, _, stderr = self._run_main(train_args)
        self.assertEqual(code, 0, msg=stderr)
        codec1_dir = Layout(codec_out).codec_dir("mnist", 1, 0)
        output_root = self.tmp / "geometry1_outputs"
        logs_root = self.tmp / "geometry1_logs"
        args = [
            "geometry",
            "--dataset",
            "mnist",
            "--latent-dim",
            "1",
            "--seed",
            "0",
            "--codec-dir",
            str(codec1_dir),
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            "geometry1_job",
            "--device",
            "cpu",
            "--k-list",
            "4",
            "8",
            "--reference-k",
            "8",
            "--val-quantile",
            "0.9",
            "--n-example-neighbors",
            "2",
            "--n-examples",
            "2",
            "--max-train-samples",
            "25",
            "--max-val-samples",
            "4",
            "--twonn-bootstrap",
            "5",
            "--timing-max-queries",
            "2",
            "--n-far-cases",
            "1",
        ]
        code, stdout, stderr = self._run_main(args)
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn("status=not_evaluable", stdout)
        seed_root = output_root / "geometry" / "mnist" / "D_1" / "seed_0"
        geometry_dir = next(path for path in seed_root.iterdir() if path.is_dir())
        manifest = load_manifest(geometry_dir)
        self.assertEqual(manifest["status"], "not_evaluable")
        self.assertEqual(manifest["exit_code"], 0)
        self.assertEqual(manifest["geometry_status"], "not_evaluable")
        self.assertTrue(verify_run(geometry_dir)["ok"])
        twonn_doc = json.loads((geometry_dir / "twonn.json").read_text())
        self.assertEqual(twonn_doc["status"], "not_evaluable")
        self.assertFalse(twonn_doc["has_normal_space"])
        geometry_doc = json.loads((geometry_dir / "geometry.json").read_text())
        self.assertEqual(geometry_doc["status"], "not_evaluable")
        self.assertTrue(geometry_doc["not_evaluable"])
        self.assertEqual(geometry_doc["reason"], manifest["geometry_reason"])
        self.assertEqual(geometry_doc["evaluation_tangent_dim"], 1)
        reliability_doc = json.loads((geometry_dir / "reliability.json").read_text())
        self.assertTrue(reliability_doc["not_evaluable"])
        self.assertEqual(
            reliability_doc["validation"]["counts"]["no_normal_space"],
            reliability_doc["validation"]["total"],
        )
        self.assertTrue(reliability_doc["constructed"]["not_evaluable"])
        self.assertEqual(reliability_doc["constructed"]["count"], 0)
        with (geometry_dir / "queries.csv").open() as handle:
            query_rows = list(csv.DictReader(handle))
        self.assertTrue(query_rows)
        self.assertTrue(all(row["reason"] == "no_normal_space" for row in query_rows))
        examples_doc = json.loads((geometry_dir / "examples.json").read_text())
        self.assertTrue(
            all(
                item["reason"] == "no_normal_space" for item in examples_doc["examples"]
            )
        )
        self.assertEqual(
            find_geometry_runs(
                Layout(output_root),
                "mnist",
                1,
                0,
                codec_id=manifest["codec_id"],
            ),
            [geometry_dir],
        )
        skip_code, skip_out, skip_err = self._run_main(args + ["--skip-existing"])
        self.assertEqual(skip_code, 0, msg=skip_err)
        self.assertIn("skipping", skip_out)
        rerun_code, _, rerun_err = self._run_main(args)
        self.assertNotEqual(rerun_code, 0)
        self.assertIn(str(geometry_dir), rerun_err)

    def test_geometry_cli_failures_are_localized(self) -> None:
        scenarios: list[tuple[str, Path, str]] = []

        missing_weights = self.tmp / "bad_missing_weights"
        shutil.copytree(self.codec_dir, missing_weights)
        (missing_weights / "codec.pt").unlink()
        scenarios.append(
            (
                "missing_weights",
                missing_weights,
                str(missing_weights / "codec.pt"),
            )
        )

        corrupt_weights = self.tmp / "bad_corrupt_weights"
        shutil.copytree(self.codec_dir, corrupt_weights)
        (corrupt_weights / "codec.pt").write_bytes(b"not a torch checkpoint")
        scenarios.append(
            (
                "corrupt_weights",
                corrupt_weights,
                str(corrupt_weights / "codec.pt"),
            )
        )

        corrupt_norm = self.tmp / "bad_corrupt_norm"
        shutil.copytree(self.codec_dir, corrupt_norm)
        for name in ("manifest.json", "artifacts.json"):
            path = corrupt_norm / name
            if path.exists():
                path.unlink()
        np.savez(
            corrupt_norm / "normalization.npz",
            mu=np.zeros(8, dtype=np.float64),
            s2=np.float64(0.0),
        )
        scenarios.append(
            (
                "corrupt_normalization",
                corrupt_norm,
                str(corrupt_norm / "normalization.npz"),
            )
        )

        corrupt_latents = self.tmp / "bad_corrupt_latents"
        shutil.copytree(self.codec_dir, corrupt_latents)
        for name in ("manifest.json", "artifacts.json"):
            path = corrupt_latents / name
            if path.exists():
                path.unlink()
        (corrupt_latents / "val_latents_normalized.npy").write_bytes(
            b"not a numpy array"
        )
        scenarios.append(
            (
                "corrupt_latents",
                corrupt_latents,
                str(corrupt_latents / "val_latents_normalized.npy"),
            )
        )

        for name, source_dir, expected_path in scenarios:
            with self.subTest(scenario=name):
                output_root = self.tmp / f"fail_outputs_{name}"
                logs_root = self.tmp / f"fail_logs_{name}"
                job_tag = f"fail_geometry_{name}"
                code, _, stderr = self._run_main(
                    self._geometry_args(
                        output_root=output_root,
                        logs_root=logs_root,
                        job_tag=job_tag,
                        codec_dir=source_dir,
                    )
                )
                self.assertNotEqual(code, 0)
                seed_root = output_root / "geometry" / "mnist" / "D_8" / "seed_0"
                failure_dirs = (
                    sorted(path for path in seed_root.iterdir() if path.is_dir())
                    if seed_root.is_dir()
                    else []
                )
                self.assertEqual(len(failure_dirs), 1)
                run_dir = failure_dirs[0]
                manifest = load_manifest(run_dir)
                self.assertEqual(manifest["status"], "failed")
                self.assertEqual(manifest["exit_code"], 1)
                self.assertIn(str(run_dir), manifest["reason"])
                self.assertIn(expected_path, manifest["reason"])
                self.assertIn(str(run_dir), stderr)
                self.assertIn(expected_path, stderr)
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
