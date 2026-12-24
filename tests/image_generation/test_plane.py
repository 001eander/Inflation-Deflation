"""Tests for the analytic affine-plane diagnostics."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from image_generation.artifacts import (
    load_artifacts,
    load_manifest,
    read_manifest_tsv,
    verify_run,
)
from image_generation.cli import main
from image_generation.plane import (
    learned_score_error,
    make_affine_plane,
    plane_noise_statistics,
    run_plane_diagnostics,
    sample_inflated_plane_points,
    sample_plane_points,
    train_plane_flow,
    true_gaussian_score,
    true_normal_score,
    verify_true_normal_score_update,
    verify_zero_alpha_reproduction,
)
from image_generation.realnvp import RealNVP
from image_generation.updates import (
    matched_energy_variance,
    normal_project,
    normal_score_update,
)


class AffinePlaneGeometryTest(unittest.TestCase):
    def test_plane_geometry_is_deterministic_and_orthonormal(self):
        plane = make_affine_plane(dim=4, intrinsic_dim=2, seed=7)
        self.assertEqual(plane.dim, 4)
        self.assertEqual(plane.intrinsic_dim, 2)
        self.assertEqual(plane.normal_dim, 2)
        self.assertEqual(plane.mean.shape, (4,))
        self.assertEqual(plane.tangent_basis.shape, (4, 2))
        gram = plane.tangent_basis.T @ plane.tangent_basis
        np.testing.assert_allclose(gram, np.eye(2), atol=1e-12)
        for column in range(plane.intrinsic_dim):
            np.testing.assert_allclose(
                plane.project_normal(plane.tangent_basis[:, column]),
                0.0,
                atol=1e-12,
            )
        projector = plane.normal_projector
        np.testing.assert_allclose(projector @ projector, projector, atol=1e-12)
        np.testing.assert_allclose(projector @ plane.tangent_basis, 0.0, atol=1e-12)

        repeated = make_affine_plane(dim=4, intrinsic_dim=2, seed=7)
        np.testing.assert_array_equal(plane.mean, repeated.mean)
        np.testing.assert_array_equal(plane.tangent_basis, repeated.tangent_basis)
        different = make_affine_plane(dim=4, intrinsic_dim=2, seed=8)
        self.assertFalse(np.allclose(plane.tangent_basis, different.tangent_basis))

    def test_sampled_points_lie_on_affine_plane_with_fixed_seed(self):
        plane = make_affine_plane(dim=4, intrinsic_dim=2, seed=7)
        first = sample_plane_points(plane, 32, seed=5, tangent_std=0.7)
        second = sample_plane_points(plane, 32, seed=5, tangent_std=0.7)
        third = sample_plane_points(plane, 32, seed=6, tangent_std=0.7)
        self.assertEqual(first.shape, (32, 4))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.allclose(first, third))
        np.testing.assert_allclose(
            plane.project_normal(first - plane.mean), 0.0, atol=1e-12
        )


class MatchedEnergyNoiseTest(unittest.TestCase):
    def test_iid_and_matched_energy_nid_agree_within_sampling_error(self):
        plane = make_affine_plane(dim=4, intrinsic_dim=2, seed=7)
        sigma2_iid = 1e-2
        stats = plane_noise_statistics(
            plane,
            n_samples=20000,
            sigma2_iid=sigma2_iid,
            seed=3,
            tangent_std=0.8,
            tolerance_sigmas=5.0,
        )
        expected_nid = matched_energy_variance(
            sigma2_iid, plane.dim, plane.intrinsic_dim
        )
        self.assertAlmostEqual(stats["sigma2_iid"], sigma2_iid)
        self.assertAlmostEqual(stats["sigma2_nid_matched"], expected_nid)
        self.assertAlmostEqual(stats["expected_energy"]["iid"], plane.dim * sigma2_iid)
        self.assertAlmostEqual(
            stats["expected_energy"]["nid"],
            plane.normal_dim * expected_nid,
        )
        self.assertAlmostEqual(
            stats["expected_energy"]["iid"], stats["expected_energy"]["nid"]
        )
        self.assertTrue(stats["within_tolerance"])
        self.assertLessEqual(abs(stats["energy_difference"]), stats["tolerance"])
        direction = stats["direction_variance"]
        self.assertAlmostEqual(direction["iid_expected"], sigma2_iid)
        self.assertAlmostEqual(direction["nid_normal_expected"], expected_nid)
        self.assertAlmostEqual(direction["nid_tangent_expected"], 0.0)
        self.assertLess(direction["nid_tangent_empirical"], 1e-12)
        self.assertGreater(direction["iid_tangent_empirical"], 0.0)
        self.assertGreater(direction["iid_normal_empirical"], 0.0)
        self.assertGreater(direction["nid_normal_empirical"], 0.0)

        repeated = plane_noise_statistics(
            plane,
            n_samples=20000,
            sigma2_iid=sigma2_iid,
            seed=3,
            tangent_std=0.8,
            tolerance_sigmas=5.0,
        )
        self.assertEqual(stats, repeated)


class AnalyticNormalScoreUpdateTest(unittest.TestCase):
    def test_alpha_zero_preserves_input_and_alpha_one_removes_normal_residual(self):
        plane = make_affine_plane(dim=4, intrinsic_dim=2, seed=7)
        sigma2_dir = 0.25
        y = sample_inflated_plane_points(
            plane,
            64,
            mode="nid",
            sigma2_dir=sigma2_dir,
            seed=9,
            tangent_std=1.0,
        )
        centered = y - plane.mean
        normal_residual = normal_project(centered, plane.tangent_basis)
        self.assertGreater(float(np.max(np.abs(normal_residual))), 1e-3)

        score = true_normal_score(y, plane, normal_variance=sigma2_dir)
        expected_score = -normal_residual / sigma2_dir
        np.testing.assert_allclose(score, expected_score, atol=1e-12)
        full_score = true_gaussian_score(
            y, plane, tangent_variance=1.0, normal_variance=sigma2_dir
        )
        np.testing.assert_allclose(
            normal_project(full_score, plane.tangent_basis), score, atol=1e-12
        )

        report = verify_true_normal_score_update(
            plane, y, sigma2_dir=sigma2_dir, tolerance=1e-10
        )
        self.assertTrue(report["ok"])
        self.assertTrue(report["alpha_zero"]["exact_equal"])
        self.assertEqual(report["alpha_zero"]["max_abs_diff"], 0.0)
        self.assertLess(report["alpha_one"]["normal_residual_before_max_abs"], 100.0)
        self.assertGreater(report["alpha_one"]["normal_residual_before_max_abs"], 1e-3)
        self.assertLess(report["alpha_one"]["normal_residual_after_max_abs"], 1e-10)
        self.assertLess(report["alpha_one"]["tangent_component_change_max_abs"], 1e-10)
        self.assertLess(report["alpha_one"]["pca_projection_max_abs_diff"], 1e-10)

        zero = normal_score_update(y, score, plane.tangent_basis, sigma2_dir, alpha=0.0)
        np.testing.assert_array_equal(zero, y)


class PlaneFlowDiagnosticsTest(unittest.TestCase):
    def test_train_plane_flow_is_deterministic_and_reports_loss(self):
        plane = make_affine_plane(dim=3, intrinsic_dim=2, seed=4)
        samples = sample_inflated_plane_points(
            plane,
            128,
            mode="nid",
            sigma2_dir=0.1,
            seed=2,
            tangent_std=1.0,
        )
        model_a, history_a = train_plane_flow(
            samples,
            seed=5,
            n_layers=2,
            hidden_dim=16,
            max_steps=25,
            learning_rate=5e-3,
            device="cpu",
            dtype=torch.float64,
        )
        model_b, history_b = train_plane_flow(
            samples,
            seed=5,
            n_layers=2,
            hidden_dim=16,
            max_steps=25,
            learning_rate=5e-3,
            device="cpu",
            dtype=torch.float64,
        )
        self.assertEqual(history_a, history_b)
        self.assertEqual(history_a["completed_steps"], 25)
        self.assertTrue(history_a["finite"])
        self.assertTrue(np.isfinite(history_a["initial_loss"]))
        self.assertTrue(np.isfinite(history_a["final_loss"]))
        sample_tensor = torch.as_tensor(samples, dtype=torch.float64)
        self.assertTrue(
            torch.equal(
                model_a.log_prob(sample_tensor), model_b.log_prob(sample_tensor)
            )
        )
        self.assertEqual(len(model_a.log_prob(sample_tensor)), len(samples))
        self.assertTrue(torch.isfinite(model_a.score(sample_tensor)).all())

    def test_learned_score_error_is_zero_for_identical_score_and_finite_for_gaussian(
        self,
    ):
        plane = make_affine_plane(dim=3, intrinsic_dim=2, seed=4)
        y = sample_inflated_plane_points(plane, 32, mode="nid", sigma2_dir=0.2, seed=8)
        model = RealNVP(dim=3, n_layers=2, hidden_dim=12, seed=3, dtype=torch.float64)
        model_score = model.score(y).detach().cpu().numpy()
        exact = learned_score_error(model, y, model_score, plane)
        self.assertTrue(exact["all_finite"])
        self.assertAlmostEqual(exact["full_score_rmse"], 0.0)
        self.assertAlmostEqual(exact["normal_score_rmse"], 0.0)
        self.assertAlmostEqual(exact["relative_error"], 0.0)

        analytic_score = true_gaussian_score(
            y, plane, tangent_variance=1.0, normal_variance=0.2
        )
        error = learned_score_error(model, y, analytic_score, plane)
        self.assertTrue(error["all_finite"])
        self.assertGreater(error["full_score_rmse"], 0.0)
        self.assertGreater(error["normal_score_rmse"], 0.0)
        self.assertLessEqual(
            error["normal_score_rmse"], error["full_score_rmse"] + 1e-12
        )
        self.assertGreaterEqual(error["relative_error"], 0.0)
        self.assertGreaterEqual(error["normal_relative_error"], 0.0)

    def test_zero_alpha_reproduces_d_and_b_inverse_samples(self):
        plane = make_affine_plane(dim=3, intrinsic_dim=2, seed=4)
        model_d = RealNVP(dim=3, n_layers=2, hidden_dim=8, seed=1, dtype=torch.float64)
        model_b = RealNVP(dim=3, n_layers=2, hidden_dim=8, seed=2, dtype=torch.float64)
        generator = torch.Generator(device="cpu").manual_seed(9)
        base_eps = torch.randn((16, 3), generator=generator, dtype=torch.float64)
        report = verify_zero_alpha_reproduction(
            model_d,
            model_b,
            plane,
            base_eps=base_eps,
            sigma2_nid=0.2,
            sigma2_iid=0.05,
            tolerance=0.0,
        )
        self.assertTrue(report["ok"])
        self.assertTrue(report["all_finite"])
        self.assertTrue(report["e_exactly_equals_d"])
        self.assertTrue(report["f_exactly_equals_b"])
        self.assertEqual(report["e_versus_d_max_abs_diff"], 0.0)
        self.assertEqual(report["f_versus_b_max_abs_diff"], 0.0)
        self.assertEqual(report["alpha"], 0.0)

    def test_run_plane_diagnostics_reports_analytic_and_flow_checks(self):
        config = {
            "dim": 3,
            "intrinsic_dim": 2,
            "seed": 4,
            "energy_samples": 8000,
            "train_samples": 64,
            "test_samples": 32,
            "flow_steps": 15,
            "flow_layers": 2,
            "flow_hidden_dim": 16,
            "flow_learning_rate": 5e-3,
            "base_samples": 16,
            "fd_step": 1e-5,
            "fd_tolerance": 1e-5,
            "analytic_tolerance": 1e-8,
            "roundtrip_tolerance": 1e-6,
        }
        summary = run_plane_diagnostics(config, device="cpu")
        self.assertTrue(summary["ok"], summary.get("failures"))
        self.assertEqual(summary["suite"], "plane")
        self.assertEqual(summary["seed"], 4)
        self.assertTrue(summary["noise_energy"]["within_tolerance"])
        analytic = summary["analytic_normal_score"]
        self.assertTrue(analytic["update"]["ok"])
        self.assertTrue(analytic["update"]["alpha_zero"]["exact_equal"])
        self.assertEqual(analytic["update"]["alpha_zero"]["max_abs_diff"], 0.0)
        self.assertLess(
            analytic["update"]["alpha_one"]["normal_residual_after_max_abs"],
            1e-8,
        )
        d_model = summary["models"]["d_nid"]
        b_model = summary["models"]["b_iid"]
        for model_summary in (d_model, b_model):
            self.assertTrue(model_summary["roundtrip"]["ok"])
            self.assertTrue(model_summary["finite_difference"]["ok"])
            self.assertTrue(model_summary["learned_score_error"]["all_finite"])
            self.assertTrue(model_summary["sampling"]["finite"])
            self.assertLess(model_summary["finite_difference"]["max_abs_error"], 1e-5)
        zero_alpha = summary["zero_alpha_reproduction"]
        self.assertTrue(zero_alpha["ok"])
        self.assertTrue(zero_alpha["e_exactly_equals_d"])
        self.assertTrue(zero_alpha["f_exactly_equals_b"])
        self.assertIn("tangent_basis", summary["geometry"])
        repeated = run_plane_diagnostics(config, device="cpu")
        self.assertEqual(summary, repeated)


class DiagnosePlaneCommandTest(unittest.TestCase):
    def _small_plane_args(self) -> list[str]:
        return [
            "--plane-dim",
            "3",
            "--plane-intrinsic-dim",
            "2",
            "--plane-energy-samples",
            "8000",
            "--plane-train-samples",
            "64",
            "--plane-test-samples",
            "32",
            "--plane-flow-steps",
            "12",
            "--plane-flow-layers",
            "2",
            "--plane-flow-hidden-dim",
            "16",
            "--plane-base-samples",
            "16",
            "--plane-analytic-tolerance",
            "1e-8",
            "--roundtrip-tolerance",
            "1e-6",
            "--fd-step",
            "1e-5",
            "--fd-tolerance",
            "1e-5",
        ]

    def test_plane_cli_writes_geometry_summary_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            logs = Path(tmp) / "logs"
            code = main(
                [
                    "diagnose",
                    "--suite",
                    "plane",
                    "--output-root",
                    str(root),
                    "--logs-root",
                    str(logs),
                    "--job-tag",
                    "test_job_plane",
                    "--seed",
                    "4",
                    "--force",
                    "--device",
                    "cpu",
                    *self._small_plane_args(),
                ]
            )
            self.assertEqual(code, 0)
            manifests = list((root / "diagnostics" / "plane").glob("*/manifest.json"))
            self.assertEqual(len(manifests), 1)
            run_dir = manifests[0].parent
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["seed"], 4)
            summary = json.loads((run_dir / "diagnostics.json").read_text("utf-8"))
            self.assertEqual(summary["suite"], "plane")
            self.assertTrue(summary["ok"], summary.get("failures"))
            self.assertTrue(summary["noise_energy"]["within_tolerance"])
            self.assertTrue(summary["analytic_normal_score"]["update"]["ok"])
            self.assertTrue(summary["zero_alpha_reproduction"]["ok"])
            artifacts = load_artifacts(run_dir)
            roles = {item["role"] for item in artifacts["outputs"]}
            self.assertIn("diagnostics", roles)
            self.assertIn("plane_geometry", roles)
            with np.load(run_dir / "plane_geometry.npz", allow_pickle=False) as archive:
                self.assertEqual(archive["mean"].shape, (3,))
                self.assertEqual(archive["tangent_basis"].shape, (3, 2))
            self.assertTrue(verify_run(run_dir)["ok"])
            rows = read_manifest_tsv(logs / "test_job_plane" / "manifest.tsv")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "ok")
            self.assertFalse((root / "sphere_correlated").exists())
            self.assertFalse((root / "diagnostics" / "realnvp").exists())

    def test_diagnose_default_suite_all_runs_all_suites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            logs = Path(tmp) / "logs"
            code = main(
                [
                    "diagnose",
                    "--output-root",
                    str(root),
                    "--logs-root",
                    str(logs),
                    "--job-tag",
                    "test_job_all",
                    "--seed",
                    "2",
                    "--force",
                    "--device",
                    "cpu",
                    "--realnvp-layers",
                    "2",
                    "--realnvp-hidden-dim",
                    "16",
                    "--realnvp-samples",
                    "8",
                    "--realnvp-sample-count",
                    "4",
                    "--roundtrip-tolerance",
                    "1e-8",
                    "--manifold-library-samples",
                    "100",
                    "--manifold-query-samples",
                    "10",
                    "--manifold-k",
                    "5",
                    "10",
                    "--manifold-energy-samples",
                    "512",
                    "--manifold-energy-tolerance-sigmas",
                    "6",
                    "--manifold-max-direction-change-degrees",
                    "60",
                    "--manifold-distance-threshold-factor",
                    "3",
                    "--manifold-flow-train-samples",
                    "48",
                    "--manifold-flow-steps",
                    "5",
                    "--manifold-flow-layers",
                    "2",
                    "--manifold-flow-hidden-dim",
                    "8",
                    "--manifold-flow-samples",
                    "8",
                    *self._small_plane_args(),
                ]
            )
            self.assertEqual(code, 0)
            suite_manifests = {
                suite: list((root / "diagnostics" / suite).glob("*/manifest.json"))
                for suite in ("realnvp", "plane", "sphere", "swiss_roll")
            }
            for suite, manifests in suite_manifests.items():
                self.assertEqual(len(manifests), 1, suite)
                run_dir = manifests[0].parent
                manifest = load_manifest(run_dir)
                self.assertEqual(manifest["status"], "ok")
                self.assertTrue(verify_run(run_dir)["ok"])
                summary = json.loads((run_dir / "diagnostics.json").read_text("utf-8"))
                self.assertTrue(summary["ok"])
            rows = read_manifest_tsv(logs / "test_job_all" / "manifest.tsv")
            self.assertEqual(len(rows), 4)
            self.assertEqual({row["status"] for row in rows}, {"ok"})


if __name__ == "__main__":
    unittest.main()
