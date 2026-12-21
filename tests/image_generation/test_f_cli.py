"""CLI tests for group F normal-score denoising and pca_B projection baselines."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from image_generation.artifacts import Layout, load_manifest, verify_run
from image_generation.denoise import (
    check_f_vs_c_normal_projection,
    check_normal_update_tangent,
)
from image_generation.flows import (
    default_flow_id,
    flow_score,
    load_flow,
)
from image_generation.sampling import (
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
)
from tests.image_generation._f_fixture import (
    snapshot_flow_files,
    write_geometry_run,
)
from tests.image_generation._helpers import (
    run_main,
    write_fake_codec_artifacts,
)


class GroupFCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.codec_dir = cls.tmp / "codec"
        write_fake_codec_artifacts(
            cls.codec_dir, dim=4, seed=0, n_train=40, n_val=6, n_test=6
        )
        cls.output_root = cls.tmp / "outputs"
        cls.logs_root = cls.tmp / "logs"
        flow_args = [
            "train-flow",
            "--dataset",
            "mnist",
            "--latent-dim",
            "4",
            "--seed",
            "0",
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
            "f_flow_setup",
            "--device",
            "cpu",
            "--inflation",
            "iid",
            "--variance",
            "0.001",
            "--noise-seed",
            "4",
        ]
        code, _, err = run_main(flow_args)
        if code != 0:
            raise RuntimeError(f"B flow setup failed: {err}")
        cls.layout = Layout(cls.output_root)
        cls.flow_b_id = default_flow_id("mnist", 4, 0, inflation="iid", sig2=0.001)
        cls.flow_b_dir = cls.layout.flow_dir("mnist", 4, 0, cls.flow_b_id)
        cls.geometry_dir, cls.geometry_id, _ = write_geometry_run(
            cls.output_root,
            cls.codec_dir,
            dataset="mnist",
            dim=4,
            seed=0,
            tangent_dim=2,
            k_values=(6, 12),
            reference_k=12,
            max_kth_distance=5.0,
            max_direction_change_degrees=30.0,
        )
        cls.batch_size = 4
        cls.sample_seed = 3
        cls.base_batch_id = make_base_batch_id(4, cls.batch_size, cls.sample_seed)
        cls.y_batch_id = make_y_batch_id(cls.flow_b_id, cls.base_batch_id)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _sample_args(
        self,
        group: str,
        *,
        output_root: Path,
        logs_root: Path,
        job_tag: str,
        extra: list[str] | None = None,
        flow_dir: Path | None = None,
        variance: float | None = 0.001,
        inflation: str = "iid",
        geometry_dir: Path | None = None,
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
            group,
            "--n-samples",
            str(self.batch_size),
            "--sample-seed",
            str(self.sample_seed),
            "--split",
            "val",
            "--batch-size",
            "2",
            "--png-max-images",
            "4",
            "--codec-dir",
            str(self.codec_dir),
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            job_tag,
            "--device",
            "cpu",
            "--inflation",
            inflation,
        ]
        if variance is not None:
            args.extend(["--variance", str(variance)])
        if flow_dir is None:
            flow_dir = self.flow_b_dir
        args.extend(["--flow-dir", str(flow_dir)])
        if geometry_dir is not None:
            args.extend(["--geometry-dir", str(geometry_dir)])
        if extra:
            args.extend(extra)
        return args

    def _run_dir(self, group: str, *, layout: Layout | None = None, alpha=None) -> Path:
        target_layout = layout or self.layout
        if group == "F":
            artifact_id = make_sample_artifact_id("F", "val", alpha=float(alpha))
        else:
            artifact_id = make_sample_artifact_id(group, "val")
        return target_layout.sample_dir(
            "mnist", 4, 0, self.flow_b_id, self.y_batch_id, artifact_id
        )

    def test_01_f_alphas_and_pca_b_reuse_b_geometry_and_pair_arrays(self) -> None:
        flow_before = snapshot_flow_files(self.flow_b_dir)
        code, _, err = run_main(
            self._sample_args(
                "B",
                output_root=self.output_root,
                logs_root=self.logs_root,
                job_tag="f_b_job",
            )
        )
        self.assertEqual(code, 0, msg=err)
        code, _, err = run_main(
            self._sample_args(
                "C",
                output_root=self.output_root,
                logs_root=self.logs_root,
                job_tag="f_c_job",
            )
        )
        self.assertEqual(code, 0, msg=err)
        alphas = [0.0, 0.25, 0.5, 1.0]
        code, stdout, err = run_main(
            self._sample_args(
                "F",
                output_root=self.output_root,
                logs_root=self.logs_root,
                job_tag="f_alphas_job",
                extra=["--alphas", "0,0.25,0.5,1"],
            )
        )
        self.assertEqual(code, 0, msg=err)
        self.assertGreaterEqual(stdout.count("sample sample_F_"), 4)
        code, _, err = run_main(
            self._sample_args(
                "pca_B",
                output_root=self.output_root,
                logs_root=self.logs_root,
                job_tag="f_pca_job",
                extra=["--geometry-id", self.geometry_id],
            )
        )
        self.assertEqual(code, 0, msg=err)
        # Geometry resolution/auto-discovery did not alter frozen flow weights.
        self.assertEqual(snapshot_flow_files(self.flow_b_dir), flow_before)

        b_dir = self._run_dir("B")
        c_dir = self._run_dir("C")
        pca_dir = self._run_dir("pca_B")
        f_dirs = {alpha: self._run_dir("F", alpha=alpha) for alpha in alphas}
        for run_dir in [b_dir, c_dir, pca_dir, *f_dirs.values()]:
            report = verify_run(run_dir)
            self.assertTrue(report["ok"], msg=f"{run_dir}: {report['problems']}")

        b_manifest = load_manifest(b_dir)
        load_manifest(c_dir)
        pca_manifest = load_manifest(pca_dir)
        shared_raw = np.load(b_dir / "raw_y.npy")
        b_images = np.load(b_dir / "generated_images.npy")
        neighborhood_ids = {pca_manifest["neighborhood_id"]}
        self.assertEqual(pca_manifest["group"], "pca_B")
        self.assertEqual(pca_manifest["alpha"], 1.0)
        self.assertAlmostEqual(pca_manifest["sig2_actual"], 0.001)
        self.assertEqual(pca_manifest["flow_id"], self.flow_b_id)
        self.assertEqual(pca_manifest["y_batch_id"], self.y_batch_id)
        self.assertEqual(pca_manifest["base_batch_id"], self.base_batch_id)
        self.assertEqual(pca_manifest["geometry_id"], self.geometry_id)
        self.assertEqual(
            pca_manifest["flow_weights_hash"], b_manifest["flow_weights_hash"]
        )
        for alpha, run_dir in f_dirs.items():
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["status"], "ok", msg=str(alpha))
            self.assertEqual(manifest["group"], "F")
            self.assertAlmostEqual(manifest["alpha"], alpha)
            self.assertEqual(manifest["flow_id"], self.flow_b_id)
            self.assertEqual(manifest["y_batch_id"], self.y_batch_id)
            self.assertEqual(manifest["base_batch_id"], self.base_batch_id)
            self.assertEqual(manifest["geometry_id"], self.geometry_id)
            self.assertEqual(
                manifest["flow_weights_hash"], b_manifest["flow_weights_hash"]
            )
            self.assertTrue(manifest["geometry_comparison_evaluable"])
            self.assertFalse(manifest["geometry_not_evaluable"])
            self.assertEqual(manifest["fallback_counts"]["ok"], self.batch_size)
            self.assertEqual(manifest["fallback_count"], 0)
            self.assertEqual(
                manifest["neighborhood_id"], pca_manifest["neighborhood_id"]
            )
            neighborhood_ids.add(manifest["neighborhood_id"])
            for key in (
                "retrieval_s",
                "local_pca_s",
                "gradient_s",
                "score_s",
                "update_s",
                "denormalize_s",
                "decode_s",
                "e2e_s",
                "inverse_s",
            ):
                self.assertIn(key, manifest["timings"])
                self.assertGreaterEqual(manifest["timings"][key], 0.0)
            self.assertEqual(manifest["timings"]["inverse_s"], 0.0)
            self.assertEqual(manifest["direction_variance"], manifest["sig2_actual"])
            raw_f = np.load(run_dir / "raw_y.npy")
            np.testing.assert_array_equal(raw_f, shared_raw)
            np.testing.assert_array_equal(
                np.load(run_dir / "base_epsilon.npy"),
                np.load(b_dir / "base_epsilon.npy"),
            )
            np.testing.assert_array_equal(
                np.load(run_dir / "sample_ids.npy"),
                np.load(b_dir / "sample_ids.npy"),
            )
        self.assertEqual(len(neighborhood_ids), 1)

        # alpha=0 is exactly B (latents and images).
        zero_dir = f_dirs[0.0]
        np.testing.assert_array_equal(np.load(zero_dir / "y_latents.npy"), shared_raw)
        np.testing.assert_array_equal(
            np.load(zero_dir / "generated_images.npy"), b_images
        )
        zero_metrics = json.loads(
            (zero_dir / "denoise_metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(zero_metrics["alpha"], 0.0)
        self.assertEqual(zero_metrics["update_max_abs"], 0.0)
        self.assertEqual(zero_metrics["counts"]["ok"], self.batch_size)
        self.assertAlmostEqual(zero_metrics["sigma2_dir"], 0.001)
        # Positive alphas update reliable samples and stay finite.
        for alpha in (0.25, 0.5, 1.0):
            run_dir = f_dirs[alpha]
            y = np.load(run_dir / "y_latents.npy")
            images = np.load(run_dir / "generated_images.npy")
            self.assertEqual(y.shape, shared_raw.shape)
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertTrue(np.all(np.isfinite(images)))
            metrics = json.loads(
                (run_dir / "denoise_metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metrics["alpha"], alpha)
            self.assertEqual(metrics["counts"]["ok"], self.batch_size)
            self.assertTrue(metrics["fallback_kept"])
            self.assertGreater(metrics["update_mean_norm"], 0.0)
            for name in (
                "score.npy",
                "normal_score.npy",
                "neighborhood_means.npy",
                "tangent_basis.npy",
                "normal_basis.npy",
                "neighbor_ids.npy",
                "neighbor_distances.npy",
                "kth_distance.npy",
                "numerical_rank.npy",
                "direction_change_degrees.npy",
                "reliable.npy",
            ):
                self.assertTrue((run_dir / name).is_file(), msg=f"{alpha}:{name}")

        # F(alpha=1) differs from C only by the normal-space projection.
        f1_dir = f_dirs[1.0]
        raw_b = np.load(b_dir / "raw_y.npy")
        y_c = np.load(c_dir / "y_latents.npy")
        y_f1 = np.load(f1_dir / "y_latents.npy")
        tangent_basis = np.load(f1_dir / "tangent_basis.npy")
        reliable = np.load(f1_dir / "reliable.npy")
        fc = check_f_vs_c_normal_projection(
            raw_b, y_c, y_f1, tangent_basis, reliable, atol=2e-4, rtol=1e-4
        )
        self.assertTrue(fc["ok"], msg=str(fc))
        loaded_flow = load_flow(self.flow_b_dir, device="cpu")
        expected_score = flow_score(loaded_flow, raw_b, batch_size=2)
        np.testing.assert_allclose(
            np.load(f1_dir / "score.npy"), expected_score, rtol=0.0, atol=1e-5
        )
        tangent_check = check_normal_update_tangent(
            raw_b, y_f1, tangent_basis, reliable, atol=2e-4, rtol=1e-4
        )
        self.assertTrue(tangent_check["ok"], msg=str(tangent_check))

        # pca_B uses the same neighborhood and the local affine projection.
        pca_y = np.load(pca_dir / "y_latents.npy")
        pca_means = np.load(pca_dir / "neighborhood_means.npy")
        pca_basis = np.load(pca_dir / "tangent_basis.npy")
        pca_reliable = np.load(pca_dir / "reliable.npy")
        np.testing.assert_array_equal(
            np.load(pca_dir / "neighbor_ids.npy"),
            np.load(f1_dir / "neighbor_ids.npy"),
        )
        for row in np.flatnonzero(pca_reliable):
            centered = raw_b[row].astype(np.float64) - pca_means[row]
            expected = pca_means[row] + pca_basis[row] @ (pca_basis[row].T @ centered)
            np.testing.assert_allclose(pca_y[row], expected, rtol=0.0, atol=2e-5)
        pca_metrics = json.loads(
            (pca_dir / "denoise_metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(pca_metrics["method"], "local_pca_projection")
        self.assertEqual(pca_metrics["alpha"], 1.0)
        self.assertEqual(pca_metrics["counts"]["ok"], self.batch_size)

        # The final paired run contains aligned arrays for every group.
        self.assertTrue((pca_dir / "paired_samples.png").is_file())
        self.assertGreater((pca_dir / "paired_samples.png").stat().st_size, 0)
        paired = np.load(pca_dir / "paired_arrays.npz", allow_pickle=False)
        pca_metrics_json = json.loads(
            (pca_dir / "sample_metrics.json").read_text(encoding="utf-8")
        )
        keys = pca_metrics_json["paired_array_keys"]
        np.testing.assert_array_equal(
            paired["sample_ids"], np.load(b_dir / "sample_ids.npy")
        )
        expected_labels = {
            "B",
            "C",
            "F_alpha_0",
            "F_alpha_0.25",
            "F_alpha_0.5",
            "F_alpha_1",
            "pca_B",
        }
        self.assertEqual(set(keys), expected_labels)
        self.assertEqual(set(pca_metrics_json["paired_groups"]), expected_labels)
        for label, mapping in keys.items():
            np.testing.assert_array_equal(
                paired[mapping["images"]],
                np.load(pca_dir / "generated_images.npy")
                if label == "pca_B"
                else np.load(
                    self._run_dir(
                        "B" if label == "B" else "C" if label == "C" else "F",
                        alpha=(
                            float(label.split("_alpha_")[1])
                            if label.startswith("F_")
                            else None
                        ),
                    )
                    / "generated_images.npy"
                ),
                err_msg=label,
            )

        # Manifest TSV records group x alpha expansion and geometry binding.
        from image_generation.artifacts import read_manifest_tsv

        rows = read_manifest_tsv(self.logs_root / "f_alphas_job" / "manifest.tsv")
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["group"] for row in rows}, {"F"})
        self.assertEqual({row["alpha"] for row in rows}, {"0.0", "0.25", "0.5", "1.0"})
        for row in rows:
            self.assertEqual(row["geometry_id"], self.geometry_id)
            self.assertEqual(row["flow_id"], self.flow_b_id)
            self.assertEqual(row["y_batch_id"], self.y_batch_id)

    def test_02_geometry_not_evaluable_marks_fallback_and_keeps_b(self) -> None:
        output_root = self.tmp / "noeval_outputs"
        logs_root = self.tmp / "noeval_logs"
        code, _, err = run_main(
            self._sample_args(
                "B",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="noeval_b_job",
            )
        )
        self.assertEqual(code, 0, msg=err)
        noeval_geom_dir, noeval_geom_id, _ = write_geometry_run(
            output_root,
            self.codec_dir,
            dataset="mnist",
            dim=4,
            seed=0,
            tangent_dim=4,
            k_values=(6, 12),
            reference_k=12,
            status="not_evaluable",
            reason="intrinsic dimension equals ambient dimension",
        )
        layout = Layout(output_root)
        code, stdout, err = run_main(
            self._sample_args(
                "F",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="noeval_f_job",
                extra=["--alphas", "0,1"],
            )
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("status=not_evaluable", stdout)
        b_dir = self._run_dir("B", layout=layout)
        b_images = np.load(b_dir / "generated_images.npy")
        self.assertEqual(load_manifest(b_dir)["status"], "ok")
        for alpha in (0.0, 1.0):
            run_dir = self._run_dir("F", layout=layout, alpha=alpha)
            report = verify_run(run_dir)
            self.assertTrue(report["ok"], msg=str(report["problems"]))
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["status"], "not_evaluable")
            self.assertEqual(manifest["exit_code"], 0)
            self.assertFalse(manifest["geometry_comparison_evaluable"])
            self.assertTrue(manifest["geometry_not_evaluable"])
            self.assertEqual(manifest["geometry_status"], "not_evaluable")
            self.assertEqual(manifest["geometry_id"], noeval_geom_id)
            self.assertIn("intrinsic dimension", manifest["reason"])
            self.assertEqual(
                manifest["fallback_counts"]["no_normal_space"], self.batch_size
            )
            self.assertEqual(manifest["reliable_count"], 0)
            self.assertAlmostEqual(manifest["fallback_fraction"], 1.0)
            np.testing.assert_array_equal(
                np.load(run_dir / "y_latents.npy"),
                np.load(run_dir / "raw_y.npy"),
            )
            np.testing.assert_array_equal(
                np.load(run_dir / "generated_images.npy"), b_images
            )
            metrics = json.loads(
                (run_dir / "denoise_metrics.json").read_text(encoding="utf-8")
            )
            self.assertTrue(metrics["not_evaluable"])
            self.assertEqual(metrics["counts"]["no_normal_space"], self.batch_size)
        code, _, err = run_main(
            self._sample_args(
                "pca_B",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="noeval_pca_job",
                extra=["--geometry-dir", str(noeval_geom_dir)],
            )
        )
        self.assertEqual(code, 0, msg=err)
        pca_dir = self._run_dir("pca_B", layout=layout)
        pca_manifest = load_manifest(pca_dir)
        self.assertEqual(pca_manifest["status"], "not_evaluable")
        self.assertEqual(pca_manifest["fallback_count"], self.batch_size)
        np.testing.assert_array_equal(
            np.load(pca_dir / "y_latents.npy"),
            np.load(pca_dir / "raw_y.npy"),
        )
        np.testing.assert_array_equal(
            np.load(pca_dir / "generated_images.npy"), b_images
        )

    def test_03_missing_and_corrupt_geometry_fail_localized_and_alpha_args(
        self,
    ) -> None:
        output_root = self.tmp / "missing_geom_outputs"
        logs_root = self.tmp / "missing_geom_logs"
        code, _, err = run_main(
            self._sample_args(
                "B",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="missing_geom_b_job",
            )
        )
        self.assertEqual(code, 0, msg=err)
        layout = Layout(output_root)

        code, _, stderr = run_main(
            self._sample_args(
                "F",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="missing_geom_f_job",
                extra=["--alpha", "0.5"],
            )
        )
        self.assertNotEqual(code, 0)
        fail_dir = self._run_dir("F", layout=layout, alpha=0.5)
        manifest = load_manifest(fail_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["exit_code"], 1)
        self.assertIn(str(fail_dir), manifest["reason"])
        self.assertIn(str(fail_dir), stderr)
        self.assertIn("geometry", manifest["reason"].lower())
        self.assertTrue(verify_run(fail_dir)["ok"])

        # Corrupt geometry run passed explicitly fails localized to run dir.
        corrupt_dir = self.tmp / "corrupt_geometry"
        corrupt_dir.mkdir()
        for name in (
            "config.json",
            "manifest.json",
            "artifacts.json",
            "walltime.txt",
            "geometry.json",
            "thresholds.json",
            "reliability.json",
            "latent_bank.npy",
            "latent_ids.npy",
            "latent_index.pkl",
        ):
            source = (
                self.geometry_dir / name
                if self.geometry_dir.name != corrupt_dir.name
                else None
            )
            if source is not None and source.is_file():
                (corrupt_dir / name).write_bytes(source.read_bytes())
        (corrupt_dir / "geometry.json").write_text("{not valid json", encoding="utf-8")
        corrupt_out = self.tmp / "corrupt_outputs"
        corrupt_logs = self.tmp / "corrupt_logs"
        code, _, err = run_main(
            self._sample_args(
                "B",
                output_root=corrupt_out,
                logs_root=corrupt_logs,
                job_tag="corrupt_b_job",
            )
        )
        self.assertEqual(code, 0, msg=err)
        code, _, stderr = run_main(
            self._sample_args(
                "F",
                output_root=corrupt_out,
                logs_root=corrupt_logs,
                job_tag="corrupt_f_job",
                extra=["--alpha", "1"],
                geometry_dir=corrupt_dir,
            )
        )
        self.assertNotEqual(code, 0)
        corrupt_run_dir = self._run_dir("F", layout=Layout(corrupt_out), alpha=1.0)
        manifest = load_manifest(corrupt_run_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertIn(str(corrupt_run_dir), manifest["reason"])
        self.assertIn(str(corrupt_dir), manifest["reason"])
        self.assertIn(str(corrupt_run_dir), stderr)

        # Invalid alpha/group argument combinations fail before writing runs.
        invalid_root = self.tmp / "invalid_f"
        for extra, token in (
            (["--group", "F", "--alpha", "nan"], "alpha"),
            (["--group", "F", "--alpha", "0.5", "--alphas", "0,1"], "alpha"),
            (["--group", "F", "--alphas", "0,0"], "duplicate"),
            (["--group", "pca_B", "--alpha", "0.5"], "pca_b"),
        ):
            args = [
                "sample",
                "--dataset",
                "mnist",
                "--latent-dim",
                "4",
                "--seed",
                "0",
                "--n-samples",
                "4",
                "--sample-seed",
                "3",
                "--codec-dir",
                str(self.codec_dir),
                "--flow-dir",
                str(self.flow_b_dir),
                "--output-root",
                str(invalid_root),
                "--logs-root",
                str(self.tmp / "invalid_f_logs"),
                "--job-tag",
                "invalid_f_job",
                "--device",
                "cpu",
                "--inflation",
                "iid",
                "--variance",
                "0.001",
                *extra,
            ]
            code, _, stderr = run_main(args)
            self.assertNotEqual(code, 0, msg=str(extra))
            self.assertIn(token, stderr.lower(), msg=f"{extra}: {stderr}")


if __name__ == "__main__":
    unittest.main()
