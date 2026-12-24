"""CLI tests for NID sampling: D direct decode, E normal-score denoise, pca_D."""

from __future__ import annotations

import json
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
from image_generation.denoise import check_normal_update_tangent
from image_generation.flows import (
    default_flow_id,
    flow_score,
    load_flow,
)
from image_generation.sampling import (
    generate_base_epsilon,
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
)
from tests.image_generation._f_fixture import (
    snapshot_flow_files,
    write_geometry_run,
)
from tests.image_generation._helpers import run_main, write_fake_codec_artifacts


class NidSamplingCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.codec_dir = cls.tmp / "codec"
        write_fake_codec_artifacts(
            cls.codec_dir, dim=4, seed=0, n_train=60, n_val=8, n_test=6
        )
        cls.output_root = cls.tmp / "outputs"
        cls.logs_root = cls.tmp / "logs"
        cls.geometry_dir, cls.geometry_id, _ = write_geometry_run(
            cls.output_root,
            cls.codec_dir,
            dataset="mnist",
            dim=4,
            seed=0,
            tangent_dim=2,
            k_values=(6, 12),
            reference_k=12,
            max_kth_distance=1000.0,
            max_direction_change_degrees=180.0,
        )
        flow_args = [
            "train-flow",
            "--dataset",
            "mnist",
            "--latent-dim",
            "4",
            "--seed",
            "0",
            "--inflation",
            "nid",
            "--variance",
            "0.01",
            "--match-mode",
            "matched_energy",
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
            "16",
            "--max-val-samples",
            "4",
            "--noise-seed",
            "7",
            "--codec-dir",
            str(cls.codec_dir),
            "--geometry-id",
            cls.geometry_id,
            "--output-root",
            str(cls.output_root),
            "--logs-root",
            str(cls.logs_root),
            "--job-tag",
            "de_flow_setup",
            "--device",
            "cpu",
        ]
        code, _, err = run_main(flow_args)
        if code != 0:
            raise RuntimeError(f"D flow setup failed: {err}")
        cls.sig2_ref = 0.01
        cls.sig2_actual = 4 * cls.sig2_ref / (4 - 2)
        cls.flow_id = default_flow_id(
            "mnist", 4, 0, inflation="nid", sig2=cls.sig2_actual
        )
        cls.layout = Layout(cls.output_root)
        cls.flow_dir = cls.layout.flow_dir("mnist", 4, 0, cls.flow_id)
        cls.n_samples = 4
        cls.sample_seed = 3
        cls.base_batch_id = make_base_batch_id(4, cls.n_samples, cls.sample_seed)
        cls.y_batch_id = make_y_batch_id(cls.flow_id, cls.base_batch_id)
        cls.noeval_dir, cls.noeval_id, _ = write_geometry_run(
            cls.tmp / "noeval_geom_outputs",
            cls.codec_dir,
            dataset="mnist",
            dim=4,
            seed=0,
            tangent_dim=4,
            k_values=(6, 12),
            reference_k=12,
            status="not_evaluable",
            reason="intrinsic dimension equals ambient dimension",
        )
        cls.unreliable_dir, cls.unreliable_id, _ = write_geometry_run(
            cls.tmp / "unreliable_geom_outputs",
            cls.codec_dir,
            dataset="mnist",
            dim=4,
            seed=0,
            tangent_dim=2,
            k_values=(6, 12),
            reference_k=12,
            max_kth_distance=1e-9,
            max_direction_change_degrees=180.0,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _args(
        self,
        group: str,
        *,
        output_root: Path | None = None,
        logs_root: Path | None = None,
        job_tag: str = "de_sample_job",
        flow_dir: Path | None = None,
        flow_id: str | None = None,
        geometry_dir: Path | None = None,
        geometry_id: str | None = None,
        variance: str | None = "0.01",
        match_mode: str | None = "matched_energy",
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
            group,
            "--inflation",
            "nid",
            "--n-samples",
            str(self.n_samples),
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
            str(output_root if output_root is not None else self.output_root),
            "--logs-root",
            str(logs_root if logs_root is not None else self.logs_root),
            "--job-tag",
            job_tag,
            "--device",
            "cpu",
        ]
        if flow_dir is not None:
            args.extend(["--flow-dir", str(flow_dir)])
        if flow_id is not None:
            args.extend(["--flow-id", flow_id])
        if geometry_dir is not None:
            args.extend(["--geometry-dir", str(geometry_dir)])
        elif geometry_id is not None:
            args.extend(["--geometry-id", geometry_id])
        if variance is not None:
            args.extend(["--variance", variance])
        if match_mode is not None:
            args.extend(["--match-mode", match_mode])
        if extra:
            args.extend(extra)
        return args

    def _run_dir(
        self,
        group: str,
        *,
        layout: Layout | None = None,
        alpha: float | None = None,
    ) -> Path:
        target = layout or self.layout
        if group == "E":
            artifact_id = make_sample_artifact_id("E", "val", alpha=float(alpha))
        else:
            artifact_id = make_sample_artifact_id(group, "val")
        return target.sample_dir(
            "mnist", 4, 0, self.flow_id, self.y_batch_id, artifact_id
        )

    def test_01_d_e_pca_d_shared_batches_formula_and_artifacts(self) -> None:
        flow_before = snapshot_flow_files(self.flow_dir)
        code, stdout, err = run_main(
            self._args(
                "D",
                job_tag="de_d_job",
                geometry_dir=self.geometry_dir,
            )
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("sample sample_D_", stdout)
        d_dir = self._run_dir("D")
        report = verify_run(d_dir)
        self.assertTrue(report["ok"], msg=str(report["problems"]))
        d_manifest = load_manifest(d_dir)
        self.assertEqual(d_manifest["status"], "ok")
        self.assertEqual(d_manifest["group"], "D")
        self.assertEqual(d_manifest["inflation"], "nid")
        self.assertEqual(d_manifest["match_mode"], "matched_energy")
        self.assertAlmostEqual(d_manifest["sig2_ref"], self.sig2_ref)
        self.assertAlmostEqual(d_manifest["sig2_actual"], self.sig2_actual)
        self.assertAlmostEqual(
            d_manifest["actual_directional_variance"], self.sig2_actual
        )
        self.assertEqual(d_manifest["d_used"], 2)
        self.assertEqual(d_manifest["d_est"], 2)
        self.assertEqual(d_manifest["relative_codim"], 0.5)
        self.assertEqual(d_manifest["geometry_id"], self.geometry_id)
        self.assertEqual(d_manifest["flow_id"], self.flow_id)
        self.assertEqual(d_manifest["y_batch_id"], self.y_batch_id)
        self.assertEqual(d_manifest["base_batch_id"], self.base_batch_id)
        self.assertIn("empirical_mean_squared_perturbation", d_manifest)
        self.assertIn("expected_mean_squared_perturbation", d_manifest)
        self.assertIn("target_distribution", d_manifest)
        for key in ("train_s", "inverse_s", "e2e_s", "decode_s"):
            self.assertIn(key, d_manifest["timings"])
            self.assertGreaterEqual(d_manifest["timings"][key], 0.0)
        d_raw = np.load(d_dir / "raw_y.npy")
        d_y = np.load(d_dir / "y_latents.npy")
        d_images = np.load(d_dir / "generated_images.npy")
        d_base = np.load(d_dir / "base_epsilon.npy")
        np.testing.assert_array_equal(d_y, d_raw)
        np.testing.assert_array_equal(
            d_base,
            generate_base_epsilon(self.n_samples, 4, sample_seed=self.sample_seed),
        )
        self.assertEqual(d_images.shape, (self.n_samples, 1, 28, 28))
        self.assertTrue(np.all(np.isfinite(d_images)))
        np.testing.assert_array_equal(
            np.load(d_dir / "sample_ids.npy"), np.arange(self.n_samples)
        )
        shared_dir = self.layout.y_batch_dir(
            "mnist", 4, 0, self.flow_id, self.y_batch_id
        )
        self.assertTrue((shared_dir / "raw_y.npy").is_file())
        shared_meta = json.loads(
            (shared_dir / "y_batch.json").read_text(encoding="utf-8")
        )
        self.assertEqual(shared_meta["flow_id"], self.flow_id)
        self.assertEqual(shared_meta["flow_group"], "D")
        self.assertEqual(shared_meta["inflation"], "nid")
        self.assertEqual(shared_meta["match_mode"], "matched_energy")
        self.assertAlmostEqual(shared_meta["sig2_actual"], self.sig2_actual)
        np.testing.assert_array_equal(np.load(shared_dir / "raw_y.npy"), d_raw)
        config_doc = json.loads((d_dir / "config.json").read_text(encoding="utf-8"))
        d_config = config_doc["config"]
        self.assertEqual(d_config["group"], "D")
        self.assertEqual(d_config["match_mode"], "matched_energy")
        self.assertEqual(d_config["d_used"], 2)
        self.assertEqual(d_config["relative_codim"], 0.5)
        self.assertEqual(d_config["geometry_id"], self.geometry_id)
        self.assertIn("seeds", d_config)
        for key in (
            "split_seed",
            "ae_seed",
            "flow_seed",
            "noise_seed",
            "noise_train_seed",
            "noise_val_seed",
            "sample_seed",
            "eval_seed",
        ):
            self.assertIn(key, d_config["seeds"])
        self.assertTrue((d_dir / "perturbation_stats.json").is_file())

        alphas = [0.0, 0.25, 0.5, 1.0]
        code, stdout, err = run_main(
            self._args(
                "E",
                job_tag="de_e_job",
                geometry_dir=self.geometry_dir,
                extra=["--alphas", "0,0.25,0.5,1"],
            )
        )
        self.assertEqual(code, 0, msg=err)
        self.assertGreaterEqual(stdout.count("sample sample_E_"), 4)
        e_dirs = {alpha: self._run_dir("E", alpha=alpha) for alpha in alphas}
        loaded_flow = load_flow(self.flow_dir, device="cpu")
        expected_score = flow_score(loaded_flow, d_raw, batch_size=2)
        score_neighborhood = None
        for alpha, run_dir in e_dirs.items():
            report = verify_run(run_dir)
            self.assertTrue(report["ok"], msg=f"{alpha}: {report['problems']}")
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["group"], "E")
            self.assertEqual(manifest["inflation"], "nid")
            self.assertEqual(manifest["match_mode"], "matched_energy")
            self.assertAlmostEqual(manifest["alpha"], alpha)
            self.assertAlmostEqual(manifest["sig2_ref"], self.sig2_ref)
            self.assertAlmostEqual(manifest["sig2_actual"], self.sig2_actual)
            self.assertAlmostEqual(manifest["direction_variance"], self.sig2_actual)
            self.assertAlmostEqual(manifest["sigma2_dir"], self.sig2_actual)
            self.assertEqual(manifest["flow_id"], self.flow_id)
            self.assertEqual(manifest["y_batch_id"], self.y_batch_id)
            self.assertEqual(manifest["base_batch_id"], self.base_batch_id)
            self.assertEqual(manifest["geometry_id"], self.geometry_id)
            self.assertTrue(manifest["geometry_comparison_evaluable"])
            self.assertFalse(manifest["geometry_not_evaluable"])
            self.assertEqual(manifest["d_used"], 2)
            self.assertEqual(manifest["relative_codim"], 0.5)
            self.assertEqual(manifest["fallback_counts"]["ok"], self.n_samples)
            self.assertEqual(manifest["fallback_count"], 0)
            self.assertEqual(manifest["timings"]["inverse_s"], 0.0)
            for key in (
                "train_s",
                "retrieval_s",
                "local_pca_s",
                "score_s",
                "gradient_s",
                "update_s",
                "e2e_s",
            ):
                self.assertIn(key, manifest["timings"])
                self.assertGreaterEqual(manifest["timings"][key], 0.0)
            np.testing.assert_array_equal(np.load(run_dir / "raw_y.npy"), d_raw)
            np.testing.assert_array_equal(np.load(run_dir / "base_epsilon.npy"), d_base)
            np.testing.assert_array_equal(
                np.load(run_dir / "sample_ids.npy"), np.arange(self.n_samples)
            )
            np.testing.assert_allclose(
                np.load(run_dir / "score.npy"), expected_score, rtol=0.0, atol=1e-5
            )
            y = np.load(run_dir / "y_latents.npy")
            self.assertEqual(y.shape, d_raw.shape)
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertTrue((run_dir / "perturbation_stats.json").is_file())
            self.assertTrue((run_dir / "denoise_metrics.json").is_file())
            if score_neighborhood is None:
                score_neighborhood = np.load(run_dir / "neighbor_ids.npy")
            else:
                np.testing.assert_array_equal(
                    np.load(run_dir / "neighbor_ids.npy"), score_neighborhood
                )
            tangent_basis = np.load(run_dir / "tangent_basis.npy")
            reliable = np.load(run_dir / "reliable.npy")
            check = check_normal_update_tangent(
                d_raw, y, tangent_basis, reliable, atol=2e-4, rtol=1e-4
            )
            self.assertTrue(check["ok"], msg=f"{alpha}: {check}")
            if alpha == 0.0:
                np.testing.assert_array_equal(y, d_raw)
                np.testing.assert_array_equal(
                    np.load(run_dir / "generated_images.npy"), d_images
                )
                metrics = json.loads(
                    (run_dir / "denoise_metrics.json").read_text(encoding="utf-8")
                )
                self.assertEqual(metrics["alpha"], 0.0)
                self.assertEqual(metrics["update_max_abs"], 0.0)
                self.assertAlmostEqual(metrics["sigma2_dir"], self.sig2_actual)
            else:
                metrics = json.loads(
                    (run_dir / "denoise_metrics.json").read_text(encoding="utf-8")
                )
                self.assertGreater(metrics["update_mean_norm"], 0.0)
                projected = np.load(run_dir / "normal_score.npy")
                for row in np.flatnonzero(reliable):
                    basis = tangent_basis[row]
                    expected = d_raw[row].astype(np.float64) + (
                        alpha
                        * self.sig2_actual
                        * (
                            expected_score[row]
                            - basis @ (basis.T @ expected_score[row])
                        )
                    )
                    np.testing.assert_allclose(y[row], expected, rtol=0.0, atol=2e-5)
                perturbation = json.loads(
                    (run_dir / "perturbation_stats.json").read_text(encoding="utf-8")
                )
                self.assertEqual(perturbation["group"], "E")
                self.assertAlmostEqual(perturbation["alpha"], alpha)
                self.assertAlmostEqual(
                    perturbation["sample_update"]["sigma2_dir"], self.sig2_actual
                )
                self.assertIn(
                    "update_mean_squared_perturbation",
                    perturbation["sample_update"],
                )
                self.assertTrue(np.all(np.isfinite(projected)))

        # pca_D uses the same neighborhood and local affine projection.
        code, stdout, err = run_main(
            self._args(
                "pca_D",
                job_tag="de_pca_job",
                geometry_dir=self.geometry_dir,
            )
        )
        self.assertEqual(code, 0, msg=err)
        pca_dir = self._run_dir("pca_D")
        report = verify_run(pca_dir)
        self.assertTrue(report["ok"], msg=str(report["problems"]))
        pca_manifest = load_manifest(pca_dir)
        self.assertEqual(pca_manifest["status"], "ok")
        self.assertEqual(pca_manifest["group"], "pca_D")
        self.assertEqual(pca_manifest["alpha"], 1.0)
        self.assertEqual(pca_manifest["flow_id"], self.flow_id)
        self.assertEqual(pca_manifest["y_batch_id"], self.y_batch_id)
        self.assertEqual(pca_manifest["base_batch_id"], self.base_batch_id)
        self.assertEqual(pca_manifest["geometry_id"], self.geometry_id)
        self.assertEqual(pca_manifest["fallback_count"], 0)
        for key in ("retrieval_s", "local_pca_s", "update_s", "e2e_s", "train_s"):
            self.assertIn(key, pca_manifest["timings"])
        np.testing.assert_array_equal(np.load(pca_dir / "raw_y.npy"), d_raw)
        pca_y = np.load(pca_dir / "y_latents.npy")
        pca_means = np.load(pca_dir / "neighborhood_means.npy")
        pca_basis = np.load(pca_dir / "tangent_basis.npy")
        pca_reliable = np.load(pca_dir / "reliable.npy")
        for row in np.flatnonzero(pca_reliable):
            centered = d_raw[row].astype(np.float64) - pca_means[row]
            expected = pca_means[row] + pca_basis[row] @ (pca_basis[row].T @ centered)
            np.testing.assert_allclose(pca_y[row], expected, rtol=0.0, atol=2e-5)
        pca_metrics = json.loads(
            (pca_dir / "denoise_metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(pca_metrics["method"], "local_pca_projection")
        self.assertEqual(pca_metrics["alpha"], 1.0)
        self.assertTrue((pca_dir / "perturbation_stats.json").is_file())

        # Flow weights/mtime did not change across alpha switching or sampling.
        self.assertEqual(snapshot_flow_files(self.flow_dir), flow_before)

        # Final paired artifacts align D, E(alphas) and pca_D.
        self.assertTrue((pca_dir / "paired_samples.png").is_file())
        self.assertGreater((pca_dir / "paired_samples.png").stat().st_size, 0)
        paired = np.load(pca_dir / "paired_arrays.npz", allow_pickle=False)
        pca_metrics_json = json.loads(
            (pca_dir / "sample_metrics.json").read_text(encoding="utf-8")
        )
        keys = pca_metrics_json["paired_array_keys"]
        expected_labels = {
            "D",
            "E_alpha_0",
            "E_alpha_0.25",
            "E_alpha_0.5",
            "E_alpha_1",
            "pca_D",
        }
        self.assertEqual(set(keys), expected_labels)
        self.assertEqual(set(pca_metrics_json["paired_groups"]), expected_labels)
        np.testing.assert_array_equal(
            paired["sample_ids"], np.load(d_dir / "sample_ids.npy")
        )
        for label, mapping in keys.items():
            if label.startswith("E_alpha_"):
                alpha = float(label.split("_alpha_")[1])
                source_dir = e_dirs[alpha]
            elif label == "pca_D":
                source_dir = pca_dir
            else:
                source_dir = d_dir
            np.testing.assert_array_equal(
                paired[mapping["images"]],
                np.load(source_dir / "generated_images.npy"),
                err_msg=label,
            )
            np.testing.assert_array_equal(
                paired[mapping["latents"]],
                np.load(source_dir / "y_latents.npy"),
                err_msg=label,
            )
        rows = read_manifest_tsv(self.logs_root / "de_e_job" / "manifest.tsv")
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["group"] for row in rows}, {"E"})
        self.assertEqual({row["alpha"] for row in rows}, {"0.0", "0.25", "0.5", "1.0"})
        for row in rows:
            self.assertEqual(row["geometry_id"], self.geometry_id)
            self.assertEqual(row["flow_id"], self.flow_id)
            self.assertEqual(row["y_batch_id"], self.y_batch_id)
            self.assertEqual(row["inflation"], "nid")
            self.assertEqual(row["match_mode"], "matched_energy")
            self.assertEqual(row["sig2_actual"], "0.02")

    def test_02_unreliable_neighborhoods_keep_input_and_count_fallbacks(self) -> None:
        output_root = self.tmp / "fallback_outputs"
        logs_root = self.tmp / "fallback_logs"
        code, _, err = run_main(
            self._args(
                "D",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="fb_d_job",
                flow_dir=self.flow_dir,
                geometry_dir=self.geometry_dir,
            )
        )
        self.assertEqual(code, 0, msg=err)
        layout = Layout(output_root)
        d_dir = self._run_dir("D", layout=layout)
        d_raw = np.load(d_dir / "raw_y.npy")
        d_images = np.load(d_dir / "generated_images.npy")
        code, _, err = run_main(
            self._args(
                "E",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="fb_e_job",
                flow_dir=self.flow_dir,
                geometry_dir=self.unreliable_dir,
                extra=["--alphas", "0,0.5,1"],
            )
        )
        self.assertEqual(code, 0, msg=err)
        for alpha in (0.0, 0.5, 1.0):
            run_dir = self._run_dir("E", layout=layout, alpha=alpha)
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["fallback_count"], self.n_samples)
            self.assertAlmostEqual(manifest["fallback_fraction"], 1.0)
            self.assertEqual(manifest["fallback_counts"]["too_far"], self.n_samples)
            self.assertEqual(manifest["reliable_count"], 0)
            self.assertEqual(manifest["total"], self.n_samples)
            np.testing.assert_array_equal(np.load(run_dir / "y_latents.npy"), d_raw)
            np.testing.assert_array_equal(
                np.load(run_dir / "generated_images.npy"), d_images
            )
            perturb = json.loads(
                (run_dir / "perturbation_stats.json").read_text(encoding="utf-8")
            )
            self.assertEqual(perturb["fallback"]["total"], self.n_samples)
            self.assertEqual(perturb["fallback"]["counts"]["too_far"], self.n_samples)
        code, _, err = run_main(
            self._args(
                "pca_D",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="fb_pca_job",
                flow_dir=self.flow_dir,
                geometry_dir=self.unreliable_dir,
            )
        )
        self.assertEqual(code, 0, msg=err)
        pca_dir = self._run_dir("pca_D", layout=layout)
        pca_manifest = load_manifest(pca_dir)
        self.assertEqual(pca_manifest["fallback_count"], self.n_samples)
        self.assertEqual(pca_manifest["fallback_counts"]["too_far"], self.n_samples)
        np.testing.assert_array_equal(np.load(pca_dir / "y_latents.npy"), d_raw)
        np.testing.assert_array_equal(
            np.load(pca_dir / "generated_images.npy"), d_images
        )

    def test_03_not_evaluable_geometry_keeps_d_working_and_e_pca_keep_input(
        self,
    ) -> None:
        output_root = self.tmp / "noeval_outputs"
        logs_root = self.tmp / "noeval_logs"
        code, _, err = run_main(
            self._args(
                "D",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="noeval_d_job",
                flow_dir=self.flow_dir,
                geometry_dir=self.noeval_dir,
            )
        )
        self.assertEqual(code, 0, msg=err)
        layout = Layout(output_root)
        d_dir = self._run_dir("D", layout=layout)
        d_manifest = load_manifest(d_dir)
        self.assertEqual(d_manifest["status"], "ok")
        self.assertEqual(d_manifest["group"], "D")
        d_raw = np.load(d_dir / "raw_y.npy")
        d_images = np.load(d_dir / "generated_images.npy")
        code, stdout, err = run_main(
            self._args(
                "E",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="noeval_e_job",
                flow_dir=self.flow_dir,
                geometry_dir=self.noeval_dir,
                extra=["--alphas", "0,1"],
            )
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("status=not_evaluable", stdout)
        for alpha in (0.0, 1.0):
            run_dir = self._run_dir("E", layout=layout, alpha=alpha)
            report = verify_run(run_dir)
            self.assertTrue(report["ok"], msg=str(report["problems"]))
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["status"], "not_evaluable")
            self.assertEqual(manifest["exit_code"], 0)
            self.assertFalse(manifest["geometry_comparison_evaluable"])
            self.assertTrue(manifest["geometry_not_evaluable"])
            self.assertEqual(manifest["geometry_status"], "not_evaluable")
            self.assertIn("intrinsic dimension", manifest["reason"])
            self.assertEqual(
                manifest["fallback_counts"]["no_normal_space"], self.n_samples
            )
            self.assertEqual(manifest["reliable_count"], 0)
            self.assertAlmostEqual(manifest["fallback_fraction"], 1.0)
            np.testing.assert_array_equal(np.load(run_dir / "raw_y.npy"), d_raw)
            np.testing.assert_array_equal(np.load(run_dir / "y_latents.npy"), d_raw)
            np.testing.assert_array_equal(
                np.load(run_dir / "generated_images.npy"), d_images
            )
            metrics = json.loads(
                (run_dir / "denoise_metrics.json").read_text(encoding="utf-8")
            )
            self.assertTrue(metrics["not_evaluable"])
            self.assertEqual(metrics["counts"]["no_normal_space"], self.n_samples)
            perturb = json.loads(
                (run_dir / "perturbation_stats.json").read_text(encoding="utf-8")
            )
            self.assertTrue(perturb["geometry_not_evaluable"])
        code, stdout, err = run_main(
            self._args(
                "pca_D",
                output_root=output_root,
                logs_root=logs_root,
                job_tag="noeval_pca_job",
                flow_dir=self.flow_dir,
                geometry_dir=self.noeval_dir,
            )
        )
        self.assertEqual(code, 0, msg=err)
        pca_dir = self._run_dir("pca_D", layout=layout)
        pca_manifest = load_manifest(pca_dir)
        self.assertEqual(pca_manifest["status"], "not_evaluable")
        self.assertEqual(pca_manifest["fallback_count"], self.n_samples)
        np.testing.assert_array_equal(np.load(pca_dir / "y_latents.npy"), d_raw)
        np.testing.assert_array_equal(
            np.load(pca_dir / "generated_images.npy"), d_images
        )

    def test_04_missing_shared_y_flow_and_corrupt_geometry_are_localized(self) -> None:
        # E without D's shared raw_y fails localized to the E run dir.
        no_y_output = self.tmp / "no_y_outputs"
        no_y_logs = self.tmp / "no_y_logs"
        code, _, stderr = run_main(
            self._args(
                "E",
                output_root=no_y_output,
                logs_root=no_y_logs,
                job_tag="no_y_e_job",
                flow_dir=self.flow_dir,
                geometry_dir=self.geometry_dir,
                extra=["--alpha", "1"],
            )
        )
        self.assertNotEqual(code, 0)
        layout = Layout(no_y_output)
        e_fail_dir = self._run_dir("E", layout=layout, alpha=1.0)
        manifest = load_manifest(e_fail_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["exit_code"], 1)
        self.assertIn(str(e_fail_dir), manifest["reason"])
        shared_dir = layout.y_batch_dir("mnist", 4, 0, self.flow_id, self.y_batch_id)
        self.assertIn(str(shared_dir), manifest["reason"])
        self.assertIn("missing", manifest["reason"].lower())
        self.assertIn(str(e_fail_dir), stderr)
        self.assertTrue(verify_run(e_fail_dir)["ok"])

        # Missing flow checkpoint for D fails localized.
        missing_flow = self.tmp / "missing_flow"
        missing_flow.mkdir()
        missing_root = self.tmp / "missing_flow_outputs"
        missing_logs = self.tmp / "missing_flow_logs"
        code, _, stderr = run_main(
            self._args(
                "D",
                output_root=missing_root,
                logs_root=missing_logs,
                job_tag="missing_flow_d_job",
                flow_dir=missing_flow,
                flow_id=self.flow_id,
                geometry_dir=self.geometry_dir,
            )
        )
        self.assertNotEqual(code, 0)
        d_fail_dir = self._run_dir("D", layout=Layout(missing_root))
        manifest = load_manifest(d_fail_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertIn(str(d_fail_dir), manifest["reason"])
        self.assertIn(str(missing_flow), manifest["reason"])
        self.assertIn(str(d_fail_dir), stderr)
        self.assertTrue(verify_run(d_fail_dir)["ok"])

        # Corrupt geometry fails E localized and preserves the run dir.
        corrupt_root = self.tmp / "corrupt_geom_de_outputs"
        corrupt_logs = self.tmp / "corrupt_geom_de_logs"
        code, _, err = run_main(
            self._args(
                "D",
                output_root=corrupt_root,
                logs_root=corrupt_logs,
                job_tag="corrupt_geom_d_job",
                flow_dir=self.flow_dir,
                geometry_dir=self.geometry_dir,
            )
        )
        self.assertEqual(code, 0, msg=err)
        corrupt_dir = self.tmp / "corrupt_geometry_de"
        corrupt_dir.mkdir()
        for source in self.geometry_dir.iterdir():
            if source.is_file():
                target = corrupt_dir / source.name
                if source.name == "geometry.json":
                    target.write_text("{not valid json", encoding="utf-8")
                else:
                    target.write_bytes(source.read_bytes())
        code, _, stderr = run_main(
            self._args(
                "E",
                output_root=corrupt_root,
                logs_root=corrupt_logs,
                job_tag="corrupt_geom_e_job",
                flow_dir=self.flow_dir,
                geometry_dir=corrupt_dir,
                extra=["--alpha", "1"],
            )
        )
        self.assertNotEqual(code, 0)
        fail_dir = self._run_dir("E", layout=Layout(corrupt_root), alpha=1.0)
        manifest = load_manifest(fail_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertIn(str(fail_dir), manifest["reason"])
        self.assertIn(str(corrupt_dir), manifest["reason"])
        self.assertIn(str(fail_dir), stderr)
        self.assertTrue(verify_run(fail_dir)["ok"])

    def test_05_invalid_de_arguments_fail_before_writing_runs(self) -> None:
        invalid_root = self.tmp / "invalid_de_outputs"
        invalid_logs = self.tmp / "invalid_de_logs"
        base = [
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
            str(self.flow_dir),
            "--output-root",
            str(invalid_root),
            "--logs-root",
            str(invalid_logs),
            "--job-tag",
            "invalid_de_job",
            "--device",
            "cpu",
            "--inflation",
            "nid",
            "--variance",
            "0.01",
            "--geometry-id",
            self.geometry_id,
        ]
        for extra, token in (
            (["--group", "E", "--alphas", "0,0"], "duplicate"),
            (["--group", "E", "--alpha", "0.5", "--alphas", "0,1"], "alpha"),
            (["--group", "E", "--alpha", "nan"], "alpha"),
            (["--group", "pca_D", "--alpha", "0.5"], "alpha"),
            (["--group", "D", "--alpha", "0.5"], "alpha"),
            (["--group", "D", "--variance", "0"], "variance"),
            (["--group", "D", "--inflation", "iid"], "nid"),
        ):
            args = list(base)
            # Replace base inflation/variance for D inflation mismatch case later.
            if "--inflation" in extra and "iid" in extra:
                idx = args.index("--inflation")
                args[idx + 1] = "iid"
                extra_clean = ["--group", "D"]
            else:
                extra_clean = extra
            code, _, stderr = run_main([*args, *extra_clean])
            self.assertNotEqual(code, 0, msg=str(extra))
            self.assertIn(token.lower(), stderr.lower(), msg=f"{extra}: {stderr}")
        self.assertFalse(invalid_root.exists())


if __name__ == "__main__":
    unittest.main()


class NidEvaluationCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from image_generation.features import MNIST_EXTRACTOR_ID
        from tests.image_generation._helpers import write_synthetic_mnist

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
        cls.sig2_ref = 0.01
        cls.sig2_actual = 0.02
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
            "nid_eval_setup",
            "--device",
            "cpu",
        ]
        code, _, err = run_main(
            [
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
        )
        if code != 0:
            raise RuntimeError(f"codec setup failed: {err}")
        code, _, err = run_main(
            [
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
        )
        if code != 0:
            raise RuntimeError(f"extractor setup failed: {err}")
        cls.layout = Layout(cls.output_root)
        cls.codec_dir = cls.layout.codec_dir("mnist", cls.dim, cls.seed)
        cls.extractor_dir = cls.layout.extractor_dir(MNIST_EXTRACTOR_ID)
        cls.geometry_dir, cls.geometry_id, _ = write_geometry_run(
            cls.output_root,
            cls.codec_dir,
            dataset="mnist",
            dim=cls.dim,
            seed=cls.seed,
            tangent_dim=2,
            k_values=(6, 12),
            reference_k=12,
            max_kth_distance=1000.0,
            max_direction_change_degrees=180.0,
        )
        code, _, err = run_main(
            [
                "train-flow",
                "--dataset",
                "mnist",
                "--latent-dim",
                str(cls.dim),
                "--seed",
                str(cls.seed),
                "--inflation",
                "nid",
                "--variance",
                str(cls.sig2_ref),
                "--match-mode",
                "matched_energy",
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
                "16",
                "--max-val-samples",
                "4",
                "--noise-seed",
                "7",
                "--codec-dir",
                str(cls.codec_dir),
                "--geometry-id",
                cls.geometry_id,
                "--output-root",
                str(cls.output_root),
                "--logs-root",
                str(cls.logs_root),
                "--job-tag",
                "nid_eval_flow",
                "--device",
                "cpu",
            ]
        )
        if code != 0:
            raise RuntimeError(f"D flow setup failed: {err}")
        cls.flow_id = default_flow_id(
            "mnist", cls.dim, cls.seed, inflation="nid", sig2=cls.sig2_actual
        )
        cls.flow_dir = cls.layout.flow_dir("mnist", cls.dim, cls.seed, cls.flow_id)
        cls.base_batch_id = make_base_batch_id(cls.dim, cls.n_samples, cls.sample_seed)
        cls.y_batch_id = make_y_batch_id(cls.flow_id, cls.base_batch_id)
        for group, extra, variance in (
            ("D", ["--geometry-id", cls.geometry_id], str(cls.sig2_ref)),
            (
                "E",
                ["--geometry-id", cls.geometry_id, "--alphas", "0,1"],
                str(cls.sig2_ref),
            ),
            ("pca_D", ["--geometry-id", cls.geometry_id], str(cls.sig2_ref)),
        ):
            code, _, err = run_main(
                [
                    "sample",
                    "--dataset",
                    "mnist",
                    "--latent-dim",
                    str(cls.dim),
                    "--seed",
                    str(cls.seed),
                    "--group",
                    group,
                    "--inflation",
                    "nid",
                    "--variance",
                    variance,
                    "--match-mode",
                    "matched_energy",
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
                    f"nid_eval_sample_{group}",
                    "--device",
                    "cpu",
                    *extra,
                ]
            )
            if code != 0:
                raise RuntimeError(f"{group} sample setup failed: {err}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _sample_dir(self, group: str, *, alpha: float | None = None) -> Path:
        artifact_id = (
            make_sample_artifact_id(group, "val", alpha=alpha)
            if group == "E"
            else make_sample_artifact_id(group, "val")
        )
        return self.layout.sample_dir(
            "mnist", self.dim, self.seed, self.flow_id, self.y_batch_id, artifact_id
        )

    def _eval_paired_args(
        self,
        *,
        eval_id: str | None = None,
        output_root: Path | None = None,
        logs_root: Path | None = None,
        args_list: list[str] | None = None,
    ) -> list[str]:
        args = [
            "evaluate-paired",
            "--dataset",
            "mnist",
            "--latent-dim",
            str(self.dim),
            "--seed",
            str(self.seed),
            "--inflation",
            "nid",
            "--match-mode",
            "matched_energy",
            "--variance",
            str(self.sig2_ref),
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
            str(output_root if output_root is not None else self.output_root),
            "--logs-root",
            str(logs_root if logs_root is not None else self.logs_root),
            "--job-tag",
            "nid_eval_paired_job",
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
        if args_list:
            args.extend(args_list)
        return args

    def test_01_evaluate_single_d_e_pca_runs_and_coordinates(self) -> None:
        from image_generation.features import MNIST_EXTRACTOR_ID

        for group, alpha, eval_id in (
            ("D", None, "eval_nid_d"),
            ("E", 1.0, "eval_nid_e1"),
            ("pca_D", 1.0, "eval_nid_pcad"),
        ):
            args = [
                "evaluate",
                "--run-dir",
                str(self._sample_dir(group, alpha=alpha)),
                "--extractor-dir",
                str(self.extractor_dir),
                "--data-root",
                str(self.data_root),
                "--output-root",
                str(self.output_root),
                "--logs-root",
                str(self.logs_root),
                "--job-tag",
                "nid_eval_single_job",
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
            code, _, err = run_main(args)
            self.assertEqual(code, 0, msg=f"{group}: {err}")
            eval_dir = self.layout.evaluation_dir("mnist", self.dim, self.seed, eval_id)
            self.assertTrue(verify_run(eval_dir)["ok"])
            metrics = json.loads(
                (eval_dir / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metrics["group"], group)
            self.assertEqual(metrics["inflation"], "nid")
            self.assertEqual(metrics["match_mode"], "matched_energy")
            self.assertAlmostEqual(metrics["sig2_ref"], self.sig2_ref)
            self.assertAlmostEqual(metrics["sig2_actual"], self.sig2_actual)
            self.assertEqual(metrics["geometry_id"], self.geometry_id)
            self.assertEqual(metrics["extractor_id"], MNIST_EXTRACTOR_ID)
            self.assertTrue(np.isfinite(metrics["frechet_distance"]))
            self.assertIsNotNone(metrics["memory"])
            label = (
                "D"
                if group == "D"
                else ("pca_D" if group == "pca_D" else f"E_alpha_{alpha:g}")
            )
            self.assertIn(label, metrics["memory"]["groups"])
            if group != "D":
                self.assertEqual(metrics["fallback_counts"]["ok"], self.n_samples)
            else:
                self.assertIsNone(metrics["fallback_counts"])
            if group == "E":
                self.assertEqual(metrics["alpha"], 1.0)
                self.assertAlmostEqual(metrics["direction_variance"], self.sig2_actual)

        # Coordinate-based evaluation resolves the NID sample run without --run-dir.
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
                "E",
                "--inflation",
                "nid",
                "--match-mode",
                "matched_energy",
                "--variance",
                str(self.sig2_ref),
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
                "nid_eval_coord_job",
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
                "eval_nid_e_coords",
            ]
        )
        self.assertEqual(code, 0, msg=err)
        coord_dir = self.layout.evaluation_dir(
            "mnist", self.dim, self.seed, "eval_nid_e_coords"
        )
        coord_metrics = json.loads(
            (coord_dir / "metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(coord_metrics["group"], "E")
        self.assertEqual(coord_metrics["alpha"], 1.0)
        self.assertEqual(coord_metrics["match_mode"], "matched_energy")
        self.assertEqual(
            coord_metrics["sample_run_id"],
            load_manifest(self._sample_dir("E", alpha=1.0))["run_id"],
        )
        self.assertIsNone(coord_metrics["memory"])
        self.assertTrue(verify_run(coord_dir)["ok"])

    def test_02_evaluate_paired_nid_metrics_and_arrays(self) -> None:
        import csv

        from PIL import Image

        code, stdout, err = run_main(
            self._eval_paired_args(eval_id="eval_nid_paired_full")
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("evaluate-paired eval_nid_paired_full status=ok", stdout)
        eval_dir = self.layout.evaluation_dir(
            "mnist", self.dim, self.seed, "eval_nid_paired_full"
        )
        report = verify_run(eval_dir)
        self.assertTrue(report["ok"], msg=str(report["problems"]))
        manifest = load_manifest(eval_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["stage"], "evaluate-paired")
        self.assertEqual(manifest["inflation"], "nid")
        self.assertEqual(manifest["match_mode"], "matched_energy")
        self.assertAlmostEqual(manifest["sig2_ref"], self.sig2_ref)
        self.assertAlmostEqual(manifest["sig2_actual"], self.sig2_actual)
        self.assertEqual(manifest["geometry_id"], self.geometry_id)
        self.assertEqual(manifest["flow_id"], self.flow_id)
        expected_labels = {"D", "E_alpha_0", "E_alpha_1", "pca_D"}
        metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertTrue(metrics["finite"])
        self.assertEqual(set(metrics["labels"]), expected_labels)
        self.assertEqual(set(metrics["groups"]), expected_labels)
        self.assertEqual(metrics["flow_id"], self.flow_id)
        self.assertEqual(metrics["geometry_id"], self.geometry_id)
        for label, doc in metrics["groups"].items():
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
            ):
                self.assertTrue(np.isfinite(doc[key]), msg=f"{label}:{key}")
            self.assertIn(doc["group"], ("D", "E", "pca_D"))
            if doc["group"] in ("E", "pca_D"):
                self.assertEqual(doc["geometry_id"], self.geometry_id)
                self.assertTrue(doc["geometry_comparison_evaluable"])
                self.assertEqual(doc["reliable_count"], self.n_samples)
                self.assertEqual(doc["fallback_count"], 0)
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
                self.assertIn(key, doc["timings"])
                self.assertGreaterEqual(doc["timings"][key], 0.0)
        self.assertTrue((eval_dir / "paired_samples.png").is_file())
        with Image.open(eval_dir / "paired_samples.png") as image:
            self.assertGreater(image.size[0], 0)
        paired = np.load(eval_dir / "paired_arrays.npz", allow_pickle=False)
        keys = metrics["paired"]["array_keys"]
        self.assertEqual(set(keys), expected_labels)
        d_dir = self._sample_dir("D")
        np.testing.assert_array_equal(
            paired["sample_ids"], np.load(d_dir / "sample_ids.npy")
        )
        for label, mapping in keys.items():
            if label.startswith("E_alpha_"):
                alpha = float(label.split("_alpha_")[1])
                run_dir = self._sample_dir("E", alpha=alpha)
            elif label == "pca_D":
                run_dir = self._sample_dir("pca_D")
            else:
                run_dir = d_dir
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
        with (eval_dir / "paired_metrics.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual({row["label"] for row in rows}, expected_labels)
        for row in rows:
            self.assertTrue(np.isfinite(float(row["frechet_distance"])))
            self.assertTrue(np.isfinite(float(row["coverage"])))


if __name__ == "__main__":
    unittest.main()
