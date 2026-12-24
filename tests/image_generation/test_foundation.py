"""Tests for the shared run-artifact and update foundations."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from image_generation.artifacts import (
    Layout,
    RunContext,
    artifact_path,
    load_artifacts,
    load_manifest,
    read_manifest_tsv,
    verify_run,
)
from image_generation.common import (
    atomic_save_npy,
    config_hash,
    format_problems,
    is_completed_run,
    json_safe,
    positive_int,
    seed_value,
)
from image_generation.updates import (
    empirical_mean_squared_perturbation,
    expected_mean_squared_perturbation,
    isotropic_inflation,
    local_pca_projection,
    matched_energy_variance,
    normal_inflation,
    normal_project,
    normal_score_update,
    tweedie_update,
)


class ArtifactFoundationTest(unittest.TestCase):
    def test_layout_paths_are_stable(self):
        layout = Layout("/tmp/outputs")
        self.assertEqual(
            layout.codec_dir("mnist", 32, 0),
            Path("/tmp/outputs/codecs/mnist/D_32/seed_0"),
        )
        self.assertEqual(
            layout.flow_dir("cifar10", 128, 2, "iid_sig2_1e-02"),
            Path("/tmp/outputs/flows/cifar10/D_128/seed_2/iid_sig2_1e-02"),
        )
        self.assertEqual(
            layout.diagnostics_dir("plane", "plane_seed0"),
            Path("/tmp/outputs/diagnostics/plane/plane_seed0"),
        )

    def test_run_context_writes_auditable_directory_and_manifest_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            logs = Path(tmp) / "logs"
            run_dir = root / "flows" / "mnist" / "D_32" / "seed_0" / "run1"
            array_path = run_dir / "latents.npy"
            with RunContext(
                run_dir,
                stage="flow",
                run_id="flow_mnist_D32_seed0",
                config={"dataset": "mnist", "D": 32, "seed": 0},
                inputs={"codec_id": "codec_abc"},
                logs_root=logs,
                job_tag="test_job_1",
                worker=0,
                force=True,
            ) as ctx:
                atomic_save_npy(
                    array_path, np.arange(6, dtype=np.float32).reshape(2, 3)
                )
                ctx.record("latents", array_path)
                ctx.add_timing("train_s", 1.25)
                ctx.update_manifest(
                    dataset="mnist", D=32, seed=0, group="A", flow_id="flow_x"
                )
            manifest = load_manifest(run_dir)
            artifacts = load_artifacts(run_dir)
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(
                manifest["config_hash"],
                config_hash({"dataset": "mnist", "D": 32, "seed": 0}),
            )
            self.assertEqual(manifest["flow_id"], "flow_x")
            digest = artifacts["outputs"][0]["sha256"]
            self.assertEqual(len(digest), 64)
            self.assertEqual(artifacts["inputs"]["codec_id"], "codec_abc")
            self.assertEqual(
                artifact_path(run_dir, artifacts["outputs"][0]), array_path
            )
            self.assertTrue((run_dir / "walltime.txt").is_file())
            rows = read_manifest_tsv(logs / "test_job_1" / "manifest.tsv")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["run_id"], "flow_mnist_D32_seed0")
            self.assertEqual(rows[0]["status"], "ok")
            self.assertTrue(verify_run(run_dir)["ok"])

    def test_failed_run_records_failure_and_verify_detects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with (
                self.assertRaises(RuntimeError),
                RunContext(run_dir, stage="diagnose", run_id="bad_run", force=True),
            ):
                raise RuntimeError("boom")
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["status"], "failed")
            self.assertTrue(manifest["reason"].startswith("RuntimeError"))
            self.assertTrue(verify_run(run_dir)["ok"])

            artifact = run_dir / "table.json"
            with RunContext(
                run_dir, stage="diagnose", run_id="good_run", force=True
            ) as ctx:
                ctx.write_json_artifact("table", "table.json", {"a": 1})
            self.assertTrue(verify_run(run_dir)["ok"])
            artifact.write_text("{}", encoding="utf-8")
            report = verify_run(run_dir)
            self.assertFalse(report["ok"])
            self.assertEqual(report["problems"][0]["kind"], "sha256_mismatch")

    def test_verify_run_reports_missing_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with RunContext(run_dir, stage="diagnose", run_id="r", force=True) as ctx:
                path = run_dir / "x.json"
                ctx.write_json_artifact("x", "x.json", {"a": 1})
            self.assertTrue(path.is_file())
            path.unlink()
            report = verify_run(run_dir)
            self.assertFalse(report["ok"])
            self.assertEqual(report["problems"][0]["kind"], "missing_artifact")

    def test_existing_completed_run_is_not_overwritten_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with RunContext(run_dir, stage="diagnose", run_id="r", force=True):
                pass
            with (
                self.assertRaises(FileExistsError),
                RunContext(run_dir, stage="diagnose", run_id="r"),
            ):
                pass


class UpdateMathTest(unittest.TestCase):
    def setUp(self):
        # A 2-D plane embedded in R^4.
        tangent = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=np.float64)
        self.tangent = tangent
        self.rng = np.random.default_rng(0)
        self.y = self.rng.normal(size=(8, 4))
        self.tangent_offset = np.array([0.5, -0.25, 0.0, 0.0])
        self.mean = np.array([0.0, 0.0, 0.5, -1.0])

    def test_normal_project_removes_tangent_component(self):
        projected = normal_project(self.y, self.tangent)
        tangent_component = projected @ self.tangent
        np.testing.assert_allclose(tangent_component, 0.0, atol=1e-12)
        remaining = self.y - projected
        np.testing.assert_allclose(
            remaining, self.y @ self.tangent @ self.tangent.T, atol=1e-12
        )

    def test_normal_score_update_removes_normal_residual_and_preserves_tangent(self):
        # True Gaussian normal score on the plane: -P_N(y - mean) / sigma^2.
        sigma2 = 0.25
        score = -normal_project(self.y - self.mean, self.tangent) / sigma2
        tangent_before = (self.y - self.mean) @ self.tangent
        updated = normal_score_update(self.y, score, self.tangent, sigma2, alpha=1.0)
        np.testing.assert_allclose(
            normal_project(updated - self.mean, self.tangent), 0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            updated @ self.tangent, self.y @ self.tangent, atol=1e-12
        )
        np.testing.assert_allclose(
            (updated - self.mean) @ self.tangent, tangent_before, atol=1e-12
        )
        zero = normal_score_update(self.y, score, self.tangent, sigma2, alpha=0.0)
        np.testing.assert_allclose(zero, self.y, atol=0.0)

    def test_normal_update_equals_local_pca_projection_with_true_normal_score(self):
        sigma2 = 0.5
        normal_score = -normal_project(self.y - self.mean, self.tangent) / sigma2
        updated = normal_score_update(
            self.y, normal_score, self.tangent, sigma2, alpha=1.0
        )
        projected = local_pca_projection(self.y, self.mean, self.tangent)
        np.testing.assert_allclose(updated, projected, atol=1e-12)

        # Tweedie with the full conditional-mean gradient contracts the
        # tangential component as well, so it differs from the PCA projection.
        full_score = -(self.y - self.mean) / sigma2
        tweedie = tweedie_update(self.y, full_score, sigma2)
        np.testing.assert_allclose(
            tweedie, np.broadcast_to(self.mean, self.y.shape), atol=1e-12
        )

    def test_matched_energy_variance_and_noise_energy(self):
        D, d, sig2 = 10, 4, 1e-3
        nid_sig2 = matched_energy_variance(sig2, D, d)
        self.assertAlmostEqual(nid_sig2, D * sig2 / (D - d))
        self.assertAlmostEqual(
            expected_mean_squared_perturbation(D, d, sig2, "iid"),
            expected_mean_squared_perturbation(D, d, nid_sig2, "nid"),
        )
        with self.assertRaises(ValueError):
            matched_energy_variance(sig2, D, D)

        rng = np.random.default_rng(1)
        eps = rng.normal(size=(50000, D))
        noise_iid = np.sqrt(sig2) * eps
        noise_nid = np.sqrt(nid_sig2) * normal_project(eps, self._full_tangent(D, d))
        energy_iid = empirical_mean_squared_perturbation(noise_iid)
        energy_nid = empirical_mean_squared_perturbation(noise_nid)
        # Sampling standard error is sqrt(2*D/N)*sig2 for the IID estimator.
        tolerance = 5.0 * np.sqrt(2.0 * D / len(eps)) * sig2
        self.assertLess(abs(energy_iid - energy_nid), tolerance)

    @staticmethod
    def _full_tangent(D, d):
        u, _ = np.linalg.qr(np.ones((D, d)) + np.eye(D, d))
        return u

    def test_inflation_shapes_and_torch_compatibility(self):
        sigma2 = 1e-2
        eps = self.rng.normal(size=self.y.shape)
        inflated = isotropic_inflation(self.y, eps, sigma2)
        np.testing.assert_allclose(inflated - self.y, np.sqrt(sigma2) * eps)
        normal = normal_inflation(self.y, eps, self.tangent, sigma2)
        np.testing.assert_allclose(
            normal_project(normal - self.y, self.tangent), normal - self.y, atol=1e-12
        )
        y_t = torch.from_numpy(self.y)
        torch.from_numpy(eps)
        tangent_t = torch.from_numpy(self.tangent)
        score_t = (
            -torch.as_tensor(normal_project(self.y - self.mean, self.tangent)) / 0.25
        )
        updated = normal_score_update(y_t, score_t, tangent_t, 0.25, alpha=1.0)
        self.assertIsInstance(updated, torch.Tensor)
        self.assertTrue(torch.isfinite(updated).all())

    def test_local_pca_projection_formula(self):
        projected = local_pca_projection(self.y, self.mean, self.tangent)
        expected = self.mean + (self.y - self.mean) @ self.tangent @ self.tangent.T
        np.testing.assert_allclose(projected, expected, atol=1e-12)

    def test_normal_project_with_per_sample_bases(self):
        bases = np.stack(
            [
                self.tangent
                if idx % 2 == 0
                else np.array([[0, 0], [1, 0], [0, 1], [0, 0]], dtype=np.float64)
                for idx in range(len(self.y))
            ]
        )
        projected = normal_project(self.y, bases)
        for idx, basis in enumerate(bases):
            self.assertAlmostEqual(
                float(np.linalg.norm(projected[idx] @ basis)), 0.0, places=10
            )


class CommonHelperTest(unittest.TestCase):
    def test_shared_helpers_preserve_behaviour(self) -> None:
        self.assertEqual(
            format_problems(
                [
                    {"kind": "missing", "path": "/tmp/a"},
                    {"kind": "corrupt", "artifact_id": "metrics"},
                    {"kind": "plain"},
                ]
            ),
            "missing:/tmp/a; corrupt:metrics; plain",
        )
        self.assertEqual(format_problems([]), "unknown")
        self.assertEqual(positive_int(3, "n"), 3)
        with self.assertRaises(ValueError):
            positive_int(0, "n")
        with self.assertRaises(ValueError):
            positive_int(-1, "n")
        self.assertEqual(positive_int(0, "n", allow_zero=True), 0)
        with self.assertRaises(TypeError):
            positive_int(1.5, "n", require_int_type=True)
        with self.assertRaises(ValueError):
            positive_int(0, "n", require_int_type=True)
        self.assertEqual(
            positive_int(0, "n", allow_zero=True, require_int_type=True), 0
        )
        self.assertEqual(seed_value(7, 3), 10)
        self.assertEqual(seed_value((2**32) - 1, 2), 1)
        self.assertEqual(json_safe({"a": np.int64(2), "b": None}), {"a": 2, "b": None})
        self.assertIsNone(json_safe(float("nan"), non_finite_none=True))
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            self.assertFalse(is_completed_run(run_dir))
            run_dir.mkdir()
            (run_dir / "manifest.json").write_text('{"status": "ok"}', encoding="utf-8")
            self.assertTrue(is_completed_run(run_dir))
            self.assertFalse(
                is_completed_run(run_dir, allowed_statuses=("not_evaluable",))
            )
            (run_dir / "manifest.json").write_text("{corrupt", encoding="utf-8")
            self.assertFalse(is_completed_run(run_dir))


if __name__ == "__main__":
    unittest.main()
