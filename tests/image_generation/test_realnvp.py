"""Tests for the generic D-dimensional RealNVP flow."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from image_generation.artifacts import (
    load_artifacts,
    load_manifest,
    read_manifest_tsv,
    verify_run,
)
from image_generation.cli import main
from image_generation.realnvp import (
    RealNVP,
    check_roundtrip,
    check_score_directional_derivative,
)


def _unit_directions(count: int, dim: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    directions = torch.randn((count, dim), generator=generator, dtype=torch.float64)
    return directions / directions.norm(dim=-1, keepdim=True)


class RealNVPCoreTest(unittest.TestCase):
    def setUp(self):
        self.dim = 4
        self.model = RealNVP(
            dim=self.dim,
            n_layers=3,
            hidden_dim=16,
            activation="silu",
            seed=11,
            dtype=torch.float64,
        )
        generator = torch.Generator(device="cpu").manual_seed(0)
        self.x = torch.randn((16, self.dim), generator=generator, dtype=torch.float64)

    def test_forward_inverse_roundtrip_and_logdet_cancellation(self):
        z, logdet = self.model.forward(self.x)
        x_recovered, inverse_logdet = self.model.inverse(z)
        self.assertTrue(torch.allclose(x_recovered, self.x, atol=1e-12, rtol=1e-12))
        self.assertTrue(
            torch.allclose(
                logdet + inverse_logdet,
                torch.zeros_like(logdet),
                atol=1e-12,
                rtol=1e-12,
            )
        )
        z_again, logdet_again = self.model.forward(x_recovered)
        self.assertTrue(torch.allclose(z_again, z, atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.allclose(logdet_again, logdet, atol=1e-12, rtol=1e-12))

        # Independent check of the change-of-variables sign and value through
        # the Jacobian determinant of the forward map.
        single = self.x[0]
        jacobian = torch.autograd.functional.jacobian(
            lambda v: self.model.forward(v)[0], single
        )
        _, expected_logdet = torch.linalg.slogdet(jacobian)
        _, actual_logdet = self.model.forward(single)
        self.assertTrue(
            torch.allclose(actual_logdet, expected_logdet, atol=1e-10, rtol=1e-10)
        )
        self.assertGreater(float(torch.abs(logdet).max()), 1e-6)

    def test_log_prob_includes_logdet_and_matches_change_of_variables(self):
        z, logdet = self.model.forward(self.x)
        base_log_prob = -0.5 * (z**2).sum(dim=-1) - 0.5 * self.dim * math.log(
            2.0 * math.pi
        )
        expected = base_log_prob + logdet
        actual = self.model.log_prob(self.x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-12, rtol=1e-12))

    def test_score_matches_central_difference_of_log_prob(self):
        directions = _unit_directions(len(self.x), self.dim, seed=3)
        step = 1e-5
        numeric = (
            self.model.log_prob(self.x + step * directions)
            - self.model.log_prob(self.x - step * directions)
        ) / (2.0 * step)
        analytic = (self.model.score(self.x) * directions).sum(dim=-1)
        self.assertTrue(torch.allclose(numeric, analytic, atol=1e-6, rtol=1e-6))
        # The score must not collapse to the bare base-Gaussian gradient -x.
        self.assertGreater(
            float(torch.abs(self.model.score(self.x) + self.x).max()), 1e-6
        )

    def test_batch_and_single_input_shapes(self):
        single = self.x[0]
        z, logdet = self.model.forward(single)
        self.assertEqual(tuple(z.shape), (self.dim,))
        self.assertEqual(tuple(logdet.shape), ())
        self.assertEqual(tuple(self.model.log_prob(single).shape), ())
        self.assertEqual(tuple(self.model.score(single).shape), (self.dim,))

    def test_activation_choices_and_construction_validation(self):
        gelu_model = RealNVP(dim=3, n_layers=2, hidden_dim=8, activation="gelu", seed=2)
        x = torch.randn(4, 3)
        self.assertTrue(torch.isfinite(gelu_model.log_prob(x)).all())
        with self.assertRaises(ValueError):
            RealNVP(dim=4, activation="relu")
        with self.assertRaises(ValueError):
            RealNVP(dim=1, n_layers=2, hidden_dim=8)

    def test_seeded_construction_and_sampling_are_deterministic(self):
        model_a = RealNVP(dim=4, n_layers=2, hidden_dim=12, seed=5, dtype=torch.float64)
        model_b = RealNVP(dim=4, n_layers=2, hidden_dim=12, seed=5, dtype=torch.float64)
        model_c = RealNVP(dim=4, n_layers=2, hidden_dim=12, seed=6, dtype=torch.float64)
        self.assertTrue(torch.equal(model_a.log_prob(self.x), model_b.log_prob(self.x)))
        self.assertFalse(
            torch.allclose(model_a.log_prob(self.x), model_c.log_prob(self.x))
        )

        sample_a = model_a.sample(10, seed=123)
        sample_b = model_a.sample(10, seed=123)
        sample_c = model_a.sample(10, seed=124)
        self.assertEqual(tuple(sample_a.shape), (10, 4))
        self.assertTrue(torch.isfinite(sample_a).all())
        self.assertTrue(torch.equal(sample_a, sample_b))
        self.assertFalse(torch.allclose(sample_a, sample_c))

        generator = torch.Generator(device="cpu").manual_seed(123)
        eps = torch.randn((10, 4), generator=generator, dtype=torch.float64)
        reconstructed, _ = model_a.inverse(eps)
        self.assertTrue(torch.equal(sample_a, reconstructed))

    def test_save_and_load_reproduces_outputs_and_samples(self):
        x = self.x
        sample = self.model.sample(8, seed=77)
        with tempfile.TemporaryDirectory() as tmp:
            path = self.model.save(Path(tmp) / "checkpoint.pt")
            loaded = RealNVP.load(path)

        self.assertEqual(loaded.config, self.model.config)
        self.assertEqual(next(loaded.parameters()).dtype, torch.float64)
        for left, right in zip(
            self.model.state_dict().values(), loaded.state_dict().values()
        ):
            self.assertTrue(torch.equal(left, right))

        z_a, logdet_a = self.model.forward(x)
        z_b, logdet_b = loaded.forward(x)
        self.assertTrue(torch.equal(z_a, z_b))
        self.assertTrue(torch.equal(logdet_a, logdet_b))
        self.assertTrue(torch.equal(self.model.log_prob(x), loaded.log_prob(x)))
        self.assertTrue(torch.equal(self.model.score(x), loaded.score(x)))
        self.assertTrue(torch.equal(sample, loaded.sample(8, seed=77)))
        self.assertTrue(torch.equal(self.model.inverse(z_a)[0], loaded.inverse(z_b)[0]))


class RealNVPDiagnosticHelpersTest(unittest.TestCase):
    def setUp(self):
        self.model = RealNVP(
            dim=4,
            n_layers=3,
            hidden_dim=16,
            activation="silu",
            seed=11,
            dtype=torch.float64,
        )
        generator = torch.Generator(device="cpu").manual_seed(0)
        self.x = torch.randn((16, 4), generator=generator, dtype=torch.float64)

    def test_roundtrip_report_is_finite_and_within_tolerance(self):
        report = check_roundtrip(self.model, self.x, tolerance=1e-10)
        self.assertTrue(report["all_finite"])
        self.assertTrue(report["ok"])
        self.assertEqual(report["reason"], "")
        self.assertEqual(report["precision"], "float64")
        self.assertEqual(report["n_samples"], 16)
        self.assertLess(report["max_roundtrip_error"], 1e-10)
        self.assertLess(report["max_abs_logdet_sum"], 1e-10)
        self.assertLess(report["max_inverse_roundtrip_error"], 1e-10)
        self.assertGreater(report["max_abs_forward_logdet"], 1e-6)

    def test_roundtrip_report_flags_tolerance_exceeded(self):
        report = check_roundtrip(self.model, self.x, tolerance=0.0)
        self.assertTrue(report["all_finite"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["reason"], "tolerance_exceeded")

    def test_directional_derivative_check_accepts_valid_model(self):
        report = check_score_directional_derivative(
            self.model, self.x, step=1e-5, tolerance=1e-5, seed=1
        )
        self.assertTrue(report["all_finite"])
        self.assertTrue(report["ok"])
        self.assertEqual(report["reason"], "")
        self.assertEqual(report["precision"], "float64")
        self.assertEqual(report["step"], 1e-5)
        self.assertEqual(report["tolerance"], 1e-5)
        self.assertEqual(report["n_samples"], 16)
        self.assertIsNotNone(report["max_abs_error"])
        self.assertLess(report["max_abs_error"], 1e-5)

    def test_directional_derivative_check_fails_on_tolerance_exceeded(self):
        report = check_score_directional_derivative(
            self.model, self.x, step=1e-2, tolerance=0.0, seed=1
        )
        self.assertTrue(report["all_finite"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["reason"], "tolerance_exceeded")
        self.assertGreater(report["max_abs_error"], 0.0)

    def test_directional_derivative_check_fails_on_non_finite_values(self):
        broken = RealNVP(dim=4, n_layers=2, hidden_dim=8, seed=1, dtype=torch.float64)
        with torch.no_grad():
            for parameter in broken.parameters():
                parameter.fill_(float("nan"))
        report = check_score_directional_derivative(
            broken, self.x, step=1e-5, tolerance=1.0, seed=1
        )
        self.assertFalse(report["all_finite"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["reason"], "non_finite")
        self.assertIsNone(report["max_abs_error"])
        self.assertGreater(report["non_finite_count"], 0)


class DiagnoseRealNVPCommandTest(unittest.TestCase):
    def _argv(self, root: Path, logs: Path, *extra: str) -> list[str]:
        return [
            "diagnose",
            "--suite",
            "realnvp",
            "--output-root",
            str(root),
            "--logs-root",
            str(logs),
            "--job-tag",
            "test_job_realnvp",
            "--seed",
            "5",
            "--force",
            "--device",
            "cpu",
            "--realnvp-dim",
            "4",
            "--realnvp-layers",
            "2",
            "--realnvp-hidden-dim",
            "16",
            "--realnvp-samples",
            "16",
            "--realnvp-sample-count",
            "8",
            "--roundtrip-tolerance",
            "1e-8",
            *extra,
        ]

    def test_realnvp_cli_writes_run_artifacts_isolated_from_sphere_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            logs = Path(tmp) / "logs"
            code = main(
                self._argv(root, logs, "--fd-step", "1e-5", "--fd-tolerance", "1e-5")
            )
            self.assertEqual(code, 0)
            manifests = list((root / "diagnostics" / "realnvp").glob("*/manifest.json"))
            self.assertEqual(len(manifests), 1)
            run_dir = manifests[0].parent
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["stage"], "diagnose")
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["exit_code"], 0)
            self.assertEqual(manifest["seed"], 5)
            self.assertTrue((run_dir / "config.json").is_file())
            self.assertTrue((run_dir / "walltime.txt").is_file())
            artifacts = load_artifacts(run_dir)
            roles = {item["role"] for item in artifacts["outputs"]}
            self.assertIn("diagnostics", roles)
            self.assertIn("realnvp_checkpoint", roles)
            summary = json.loads((run_dir / "diagnostics.json").read_text("utf-8"))
            self.assertEqual(summary["suite"], "realnvp")
            self.assertTrue(summary["ok"])
            self.assertTrue(summary["roundtrip"]["ok"])
            self.assertLess(summary["roundtrip"]["max_roundtrip_error"], 1e-8)
            self.assertLess(summary["roundtrip"]["max_abs_logdet_sum"], 1e-8)
            self.assertTrue(summary["finite_difference"]["ok"])
            self.assertEqual(summary["finite_difference"]["precision"], "float64")
            self.assertEqual(summary["finite_difference"]["tolerance"], 1e-5)
            self.assertLessEqual(summary["finite_difference"]["max_abs_error"], 1e-5)
            self.assertTrue(summary["checkpoint_reload"]["ok"])
            self.assertTrue(summary["checkpoint_reload"]["sample_finite"])
            self.assertEqual(
                summary["checkpoint_reload"]["diffs"]["sample_max_abs_diff"], 0.0
            )
            self.assertTrue(verify_run(run_dir)["ok"])
            rows = read_manifest_tsv(logs / "test_job_realnvp" / "manifest.tsv")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "ok")
            self.assertEqual(rows[0]["run_id"], run_dir.name)
            self.assertEqual(rows[0]["exit_code"], "0")
            self.assertFalse((root / "sphere_correlated").exists())
            self.assertFalse((root / "diagnostics" / "plane").exists())

            # Re-running without --force skips the completed run.
            skip_argv = [arg for arg in self._argv(root, logs) if arg != "--force"]
            skip_argv.extend(["--fd-step", "1e-5", "--fd-tolerance", "1e-5"])
            self.assertEqual(main(skip_argv), 0)
            self.assertEqual(
                json.loads((run_dir / "diagnostics.json").read_text("utf-8")),
                summary,
            )
            self.assertEqual(
                len(read_manifest_tsv(logs / "test_job_realnvp" / "manifest.tsv")),
                1,
            )

    def test_realnvp_cli_returns_nonzero_and_marks_failed_on_fd_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            logs = Path(tmp) / "logs"
            code = main(
                self._argv(root, logs, "--fd-step", "1e-2", "--fd-tolerance", "0.0")
            )
            self.assertEqual(code, 1)
            manifests = list((root / "diagnostics" / "realnvp").glob("*/manifest.json"))
            self.assertEqual(len(manifests), 1)
            run_dir = manifests[0].parent
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["exit_code"], 1)
            self.assertIn("finite_difference", manifest["reason"])
            summary = json.loads((run_dir / "diagnostics.json").read_text("utf-8"))
            self.assertFalse(summary["ok"])
            self.assertFalse(summary["finite_difference"]["ok"])
            self.assertEqual(
                summary["finite_difference"]["reason"], "tolerance_exceeded"
            )
            self.assertTrue(verify_run(run_dir)["ok"])
            rows = read_manifest_tsv(logs / "test_job_realnvp" / "manifest.tsv")
            self.assertEqual(rows[0]["status"], "failed")
            self.assertEqual(rows[0]["exit_code"], "1")

    def test_realnvp_cli_marks_failed_on_non_finite_central_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            logs = Path(tmp) / "logs"
            code = main(
                self._argv(root, logs, "--fd-step", "0.0", "--fd-tolerance", "1e-5")
            )
            self.assertEqual(code, 1)
            run_dir = next(
                (root / "diagnostics" / "realnvp").glob("*/manifest.json")
            ).parent
            manifest = load_manifest(run_dir)
            self.assertEqual(manifest["status"], "failed")
            summary = json.loads((run_dir / "diagnostics.json").read_text("utf-8"))
            self.assertFalse(summary["finite_difference"]["ok"])
            self.assertEqual(summary["finite_difference"]["reason"], "non_finite")
            self.assertFalse(summary["finite_difference"]["all_finite"])


if __name__ == "__main__":
    unittest.main()
