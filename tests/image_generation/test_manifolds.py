"""Tests for analytic Sphere/Swiss Roll geometry and manifold diagnostics."""

from __future__ import annotations

import unittest

import numpy as np

from image_generation.manifolds import (
    Sphere,
    SwissRoll,
    audit_legacy_swiss_roll,
    compare_inflation_modes,
    cross_layer_mask,
    run_manifold_diagnostics,
    sphere_distribution_bias,
    swiss_roll_distribution_bias,
    swiss_roll_t_from_points,
    verify_manifold_geometry,
)


class SphereGeometryTest(unittest.TestCase):
    def test_parameterization_tangents_and_normals(self):
        theta = np.array([0.0, 0.4, 1.2, np.pi / 2, np.pi])
        phi = np.array([0.3, 1.0, 2.5, 4.0, 5.5])
        sphere = Sphere()
        points = sphere.points(theta, phi)
        normals = sphere.normals(theta, phi)
        e_theta, dx_dphi = sphere.tangent_derivatives(theta, phi)
        basis = sphere.tangent_basis(theta, phi)

        np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(normals, points, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(e_theta, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.norm(dx_dphi, axis=1), np.abs(np.sin(theta)), atol=1e-12
        )
        # Normal is orthogonal to both parameter derivatives.
        np.testing.assert_allclose(np.sum(normals * e_theta, axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.sum(normals * dx_dphi, axis=1), 0.0, atol=1e-12)
        # Local orthonormal tangent basis exists even at the poles.
        self.assertEqual(basis.shape, (5, 3, 2))
        np.testing.assert_allclose(
            np.einsum("ndk,ndl->nkl", basis, basis),
            np.broadcast_to(np.eye(2), (5, 2, 2)),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.einsum("nd,ndk->nk", normals, basis), 0.0, atol=1e-12
        )
        self.assertTrue(np.all(np.isfinite(basis)))

        recovered_theta, recovered_phi = sphere.parameters_from_points(points)
        np.testing.assert_allclose(recovered_theta, theta, atol=1e-10)
        # phi is arbitrary at the poles; otherwise it round-trips modulo 2*pi.
        non_poles = np.abs(np.sin(theta)) > 1e-8
        np.testing.assert_allclose(
            np.cos(recovered_phi[non_poles] - phi[non_poles]), 1.0, atol=1e-10
        )
        np.testing.assert_allclose(
            np.sin(recovered_phi[non_poles] - phi[non_poles]), 0.0, atol=1e-10
        )

        with self.assertRaises(ValueError):
            sphere.parameters_from_points(np.zeros((1, 3)))

    def test_sampling_is_deterministic_and_lies_on_unit_sphere(self):
        sphere = Sphere()
        first = sphere.sample(64, seed=5)
        second = sphere.sample(64, seed=5)
        third = sphere.sample(64, seed=6)
        np.testing.assert_array_equal(first.points, second.points)
        np.testing.assert_array_equal(first.params, second.params)
        self.assertFalse(np.allclose(first.points, third.points))
        self.assertEqual(first.points.shape, (64, 3))
        self.assertEqual(first.params.shape, (64, 2))
        self.assertEqual(first.normals.shape, (64, 3))
        self.assertEqual(first.tangent_basis.shape, (64, 3, 2))
        np.testing.assert_allclose(
            np.linalg.norm(first.points, axis=1), 1.0, atol=1e-12
        )
        np.testing.assert_allclose(first.normals, first.points, atol=1e-12)
        np.testing.assert_allclose(
            np.sum(first.normals * first.tangent_basis[:, :, 0], axis=1),
            0.0,
            atol=1e-12,
        )
        with self.assertRaises(ValueError):
            sphere.sample(4, seed=0, distribution="unknown")

    def test_verify_manifold_geometry_reports_small_errors(self):
        report = verify_manifold_geometry(Sphere())
        self.assertEqual(report["manifold"], "sphere")
        self.assertTrue(report["ok"])
        self.assertLess(report["normal_unit_max_abs_error"], 1e-12)
        self.assertLess(report["tangent_basis_unit_max_abs_error"], 1e-12)
        self.assertLess(report["tangent_basis_orthogonality_max_abs_dot"], 1e-12)
        self.assertLess(report["normal_tangent_orthogonality_max_abs_dot"], 1e-12)


class SwissRollGeometryTest(unittest.TestCase):
    def test_parameterization_tangents_and_normals(self):
        u = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        v = np.array([0.0, 1.0 / 6.0, 0.5, 5.0 / 6.0, 1.0])
        roll = SwissRoll()
        points = roll.points(u, v)
        t = 1.5 * np.pi * (1.0 + 2.0 * v)
        expected = np.stack([t * np.cos(t), 21.0 * u, t * np.sin(t)], axis=1)
        np.testing.assert_allclose(points, expected, atol=1e-12)

        normals = roll.normals(u, v)
        dx_du, dx_dv = roll.tangent_derivatives(u, v)
        basis = roll.tangent_basis(u, v)
        np.testing.assert_allclose(
            dx_du, np.broadcast_to([0.0, 21.0, 0.0], (5, 3)), atol=1e-12
        )
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.sum(normals * dx_du, axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.sum(normals * dx_dv, axis=1), 0.0, atol=1e-12)
        self.assertEqual(basis.shape, (5, 3, 2))
        np.testing.assert_allclose(
            np.einsum("ndk,ndl->nkl", basis, basis),
            np.broadcast_to(np.eye(2), (5, 2, 2)),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.einsum("nd,ndk->nk", normals, basis), 0.0, atol=1e-12
        )
        # Normals depend only on t, not on u.
        normals_u0 = roll.normals(np.zeros_like(u), v)
        np.testing.assert_allclose(normals, normals_u0, atol=1e-12)

        recovered_u, recovered_v = roll.parameters_from_points(points)
        np.testing.assert_allclose(recovered_u, u, atol=1e-12)
        np.testing.assert_allclose(recovered_v, v, atol=1e-10)

    def test_distance_to_manifold_is_small_on_surface_and_exact_off_width(self):
        roll = SwissRoll()
        samples = roll.sample(20, seed=3)
        distances = roll.distance_to_manifold(samples.points)
        self.assertLess(float(distances.max()), 1e-4)

        u = np.array([0.5])
        v = np.array([0.4])
        point = roll.points(u, v)
        normal = roll.normals(u, v)[0]
        shifted = point + 0.5 * normal[None, :]
        offset = roll.distance_to_manifold(shifted)
        self.assertAlmostEqual(float(offset[0]), 0.5, delta=0.05)
        outside_width = point + np.array([[0.0, 20.0, 0.0]])
        self.assertGreater(float(roll.distance_to_manifold(outside_width)[0]), 9.0)

    def test_sampling_and_geometry_verification(self):
        roll = SwissRoll()
        first = roll.sample(48, seed=4)
        second = roll.sample(48, seed=4)
        np.testing.assert_array_equal(first.points, second.points)
        self.assertEqual(first.points.shape, (48, 3))
        self.assertEqual(first.params.shape, (48, 2))
        self.assertEqual(first.normals.shape, (48, 3))
        self.assertEqual(first.tangent_basis.shape, (48, 3, 2))
        self.assertTrue(np.all(first.params >= 0.0) and np.all(first.params <= 1.0))
        report = verify_manifold_geometry(roll)
        self.assertEqual(report["manifold"], "swiss_roll")
        self.assertTrue(report["ok"])
        self.assertLess(report["normal_unit_max_abs_error"], 1e-12)
        self.assertLess(report["normal_tangent_orthogonality_max_abs_dot"], 1e-12)
        self.assertAlmostEqual(
            report["cross_product_normal_abs_cos_min"], 1.0, places=10
        )

    def test_legacy_swiss_roll_normal_audit_matches_spec_range(self):
        audit = audit_legacy_swiss_roll()
        self.assertEqual(len(audit["v_values"]), 5)
        self.assertEqual(len(audit["abs_dot_tangent"]), 5)
        tangent_dots = np.asarray(audit["abs_dot_tangent"])
        self.assertGreaterEqual(float(tangent_dots.min()), 0.093)
        self.assertLessEqual(float(tangent_dots.min()), 0.096)
        self.assertGreaterEqual(float(tangent_dots.max()), 0.275)
        self.assertLessEqual(float(tangent_dots.max()), 0.278)
        analytic_dots = np.asarray(audit["abs_dot_analytic_normal"])
        self.assertTrue(np.all(analytic_dots > 0.95))
        self.assertTrue(np.all(analytic_dots <= 1.0))
        self.assertTrue(audit["mutates_input_in_place_detected"])
        self.assertTrue(audit["caller_array_preserved"])
        self.assertEqual(audit["latent_distribution"], "correlated")
        self.assertEqual(audit["noise_type"], "normal")
        repeated = audit_legacy_swiss_roll()
        self.assertEqual(audit, repeated)


class CrossLayerTest(unittest.TestCase):
    def test_cross_layer_mask_and_t_from_points(self):
        u = np.array([0.1, 0.5])
        v = np.array([0.2, 0.8])
        roll = SwissRoll()
        points = roll.points(u, v)
        t = swiss_roll_t_from_points(points)
        expected_t = 1.5 * np.pi * (1.0 + 2.0 * v)
        np.testing.assert_allclose(t, expected_t, atol=1e-10)

        query_t = np.array([5.0, 5.0])
        neighbor_t = np.array([[5.1, 5.2, 11.5], [4.8, 12.0, 12.5]])
        mask = cross_layer_mask(query_t, neighbor_t, threshold_t=np.pi)
        np.testing.assert_array_equal(mask, [[False, False, True], [False, True, True]])
        same_shape = cross_layer_mask(
            np.array([5.0, 5.0]), np.array([5.1, 11.5]), threshold_t=np.pi
        )
        np.testing.assert_array_equal(same_shape, [False, True])
        with self.assertRaises(ValueError):
            cross_layer_mask(query_t, neighbor_t, threshold_t=0.0)


class InflationComparisonTest(unittest.TestCase):
    def test_matched_energy_and_matched_variance_tangent_components(self):
        sphere = Sphere()
        samples = sphere.sample(4096, seed=11)
        sigma2 = 1e-2
        first = compare_inflation_modes(
            sphere,
            samples,
            sigma2_iid=sigma2,
            seed=7,
            tolerance_sigmas=5.0,
        )
        self.assertEqual(first["dim"], 3)
        self.assertEqual(first["intrinsic_dim"], 2)
        self.assertEqual(first["normal_dim"], 1)
        self.assertEqual(first["n_samples"], 4096)

        same_energy = first["same_energy"]
        self.assertAlmostEqual(same_energy["sigma2_iid"], sigma2)
        self.assertAlmostEqual(same_energy["sigma2_nid"], 3.0 * sigma2)
        self.assertAlmostEqual(
            same_energy["expected_energy"]["iid"],
            same_energy["expected_energy"]["nid"],
        )
        self.assertTrue(same_energy["within_expected_tolerance"])
        self.assertGreater(same_energy["empirical_energy"]["iid"], 0.0)
        self.assertGreater(same_energy["empirical_energy"]["nid"], 0.0)
        self.assertLess(same_energy["empirical_tangent_fraction"]["nid"], 1e-12)
        self.assertAlmostEqual(
            same_energy["empirical_tangent_fraction"]["iid"],
            2.0 / 3.0,
            delta=0.05,
        )
        self.assertAlmostEqual(
            same_energy["directional_variance"]["nid_tangent_expected"], 0.0
        )
        self.assertAlmostEqual(
            same_energy["directional_variance"]["nid_normal_expected"],
            3.0 * sigma2,
        )
        self.assertLess(
            same_energy["directional_variance"]["nid_tangent_empirical"],
            1e-12,
        )
        self.assertGreater(same_energy["empirical_tangent_energy"]["iid"], 0.0)

        same_variance = first["same_variance"]
        self.assertAlmostEqual(same_variance["sigma2_nid"], sigma2)
        self.assertAlmostEqual(same_variance["expected_energy"]["iid"], 3.0 * sigma2)
        self.assertAlmostEqual(same_variance["expected_energy"]["nid"], 1.0 * sigma2)
        self.assertTrue(same_variance["within_expected_tolerance"])
        self.assertLess(same_variance["empirical_tangent_fraction"]["nid"], 1e-12)
        self.assertLess(
            same_variance["empirical_energy"]["nid"],
            same_variance["empirical_energy"]["iid"],
        )
        self.assertGreater(same_variance["empirical_energy_difference"], 0.0)
        self.assertAlmostEqual(
            same_variance["expected_energy_difference"],
            2.0 * sigma2,
        )
        repeated = compare_inflation_modes(
            sphere,
            samples,
            sigma2_iid=sigma2,
            seed=7,
            tolerance_sigmas=5.0,
        )
        self.assertEqual(first, repeated)


class DistributionBiasTest(unittest.TestCase):
    def test_sphere_grid_total_variation_detects_bias(self):
        sphere = Sphere()
        samples = sphere.sample(2000, seed=13)
        unbiased = sphere_distribution_bias(samples.points)
        self.assertEqual(unbiased["n_samples"], 2000)
        self.assertLess(unbiased["grid_total_variation"], 0.25)
        self.assertGreaterEqual(unbiased["grid_total_variation"], 0.0)

        theta = np.full(2000, 0.15)
        phi = np.linspace(0.0, 1.5 * np.pi, 2000)
        biased = sphere_distribution_bias(sphere.points(theta, phi))
        self.assertGreater(biased["grid_total_variation"], 0.5)

        with self.assertRaises(ValueError):
            sphere_distribution_bias(np.zeros((2, 3)))

    def test_swiss_roll_grid_total_variation_and_bounds(self):
        roll = SwissRoll()
        samples = roll.sample(2000, seed=14)
        unbiased = swiss_roll_distribution_bias(samples.points)
        self.assertLess(unbiased["grid_total_variation"], 0.25)
        self.assertEqual(unbiased["out_of_bounds_fraction"], 0.0)

        u = np.full(2000, 0.05)
        v = np.linspace(0.0, 1.0, 2000)
        biased = swiss_roll_distribution_bias(roll.points(u, v))
        self.assertGreater(biased["grid_total_variation"], 0.5)

        shifted = roll.points(np.full(10, 0.5), np.full(10, 0.5))
        shifted[:, 1] = -5.0
        out = swiss_roll_distribution_bias(shifted)
        self.assertEqual(out["out_of_bounds_fraction"], 1.0)


class ManifoldDiagnosticsTest(unittest.TestCase):
    @staticmethod
    def _small_config(**overrides):
        config = {
            "seed": 3,
            "library_samples": 120,
            "query_samples": 16,
            "k_values": [6, 12],
            "recovery_k": 12,
            "relative_tolerance": 1e-6,
            "sigma2_iid": 1e-2,
            "energy_samples": 1024,
            "energy_tolerance_sigmas": 5.0,
            "max_direction_change_degrees": 45.0,
            "distance_threshold_factor": 3.0,
            "flow_enabled": True,
            "flow_train_samples": 64,
            "flow_steps": 6,
            "flow_layers": 2,
            "flow_hidden_dim": 8,
            "flow_learning_rate": 5e-3,
            "flow_batch_size": None,
            "flow_samples": 12,
            "flow_activation": "silu",
            "flow_scale_limit": 2.0,
            "flow_grad_clip": 10.0,
            "dtype": "float64",
        }
        config.update(overrides)
        return config

    def test_sphere_diagnostics_separates_geometry_inflation_recovery_and_flow(self):
        summary = run_manifold_diagnostics(
            self._small_config(), manifold="sphere", device="cpu"
        )
        self.assertEqual(summary["suite"], "sphere")
        self.assertTrue(summary["ok"], summary.get("failures"))
        self.assertEqual(summary["failures"], [])
        self.assertEqual(summary["config"]["manifold"], "sphere")
        self.assertTrue(summary["analytic_geometry"]["ok"])
        self.assertTrue(
            summary["legacy_simulator_audit"]["noise_radial_tangent_leak_max_abs"]
            < 1e-12
        )

        multiscale = summary["multiscale_normals"]
        self.assertEqual(multiscale["k_values"], [6, 12])
        for condition in ("clean", "noisy"):
            rows = multiscale[condition]["rows"]
            self.assertEqual(len(rows), 16 * 2)
            self.assertEqual({row["k"] for row in rows}, {6, 12})
            self.assertTrue(all(row["reliable"] in (True, False) for row in rows))
            self.assertTrue(all(row["reason"] != "" for row in rows))
            by_scale = multiscale[condition]["by_scale"]
            self.assertEqual(len(by_scale), 2)
            for entry in by_scale:
                self.assertIn("normal_angle_degrees", entry)
                self.assertIn("numerical_rank", entry)
                self.assertIn("reliability", entry)
                self.assertGreater(entry["normal_angle_degrees"]["count"], 0)
                self.assertTrue(np.isfinite(entry["normal_angle_degrees"]["median"]))
        clean_angles = [
            row["normal_angle_degrees"] for row in multiscale["clean"]["rows"]
        ]
        self.assertLess(float(np.median(clean_angles)), 25.0)
        self.assertTrue(
            all(
                0 <= row["query_sample_id"] < 120 for row in multiscale["clean"]["rows"]
            )
        )

        inflation = summary["inflation_comparison"]
        self.assertTrue(inflation["same_energy"]["within_expected_tolerance"])
        self.assertTrue(inflation["same_variance"]["within_expected_tolerance"])
        self.assertLess(
            inflation["same_energy"]["empirical_tangent_fraction"]["nid"],
            1e-10,
        )
        self.assertGreater(
            inflation["same_variance"]["empirical_energy_difference"], 0.0
        )

        paired = summary["paired_recovery"]
        self.assertEqual(paired["recovery_k"], 12)
        settings = paired["noise_settings"]
        self.assertEqual(set(settings), {"iid", "nid_same_variance", "nid_same_energy"})
        iid = settings["iid"]
        nid_energy = settings["nid_same_energy"]
        self.assertAlmostEqual(nid_energy["sigma2_dir"], 3.0 * 1e-2)
        self.assertAlmostEqual(settings["nid_same_variance"]["sigma2_dir"], 1e-2)
        analytic_nid = nid_energy["methods"]["analytic"]
        self.assertLess(analytic_nid["recovery_error"]["mean"], 1e-12)
        self.assertLess(analytic_nid["tangent_offset"]["mean"], 1e-12)
        analytic_iid = iid["methods"]["analytic"]
        self.assertGreater(analytic_iid["tangent_offset"]["mean"], 1e-3)
        self.assertGreater(analytic_iid["recovery_error"]["mean"], 1e-3)
        estimated_iid = iid["methods"]["estimated_pca"]
        self.assertIn("radial_error_abs", estimated_iid)
        self.assertIn("tangent_offset", estimated_iid)
        self.assertIn("normal_angle_degrees", estimated_iid)
        self.assertIn("reliability", estimated_iid)
        self.assertIn("radial_error_signed", iid["noisy"])
        self.assertIn("radial_error_abs", iid["noisy"])
        self.assertGreater(iid["noisy"]["radial_error_abs"]["mean"], 0.0)

        free = summary["free_generation"]
        self.assertTrue(free["enabled"])
        self.assertTrue(free["all_finite"])
        self.assertIn("distance_to_manifold", free["geometry_bias"])
        self.assertIn("grid_total_variation", free["distribution_bias"])
        self.assertEqual(free["n_samples"], 12)
        for forbidden in (
            "recovery_error",
            "tangent_offset",
            "paired_recovery",
            "cross_layer",
        ):
            self.assertNotIn(forbidden, free)
        for setting in settings.values():
            self.assertNotIn("free_generation", setting)
            self.assertNotIn("flow", setting["methods"]["estimated_pca"])

        repeated = run_manifold_diagnostics(
            self._small_config(), manifold="sphere", device="cpu"
        )
        self.assertEqual(summary, repeated)

    def test_swiss_roll_diagnostics_reports_cross_layer_cases_and_separation(self):
        summary = run_manifold_diagnostics(
            self._small_config(), manifold="swiss_roll", device="cpu"
        )
        self.assertEqual(summary["suite"], "swiss_roll")
        self.assertTrue(summary["ok"], summary.get("failures"))
        self.assertTrue(summary["analytic_geometry"]["ok"])
        audit = summary["legacy_simulator_audit"]
        self.assertGreaterEqual(min(audit["abs_dot_tangent"]), 0.093)
        self.assertLessEqual(max(audit["abs_dot_tangent"]), 0.278)

        paired = summary["paired_recovery"]
        self.assertEqual(
            set(paired["noise_settings"]),
            {"iid", "nid_same_variance", "nid_same_energy"},
        )
        for setting in paired["noise_settings"].values():
            self.assertIn("analytic", setting["methods"])
            estimated = setting["methods"]["estimated_pca"]
            self.assertIn("tangent_offset", estimated)
            self.assertIn("recovery_error", estimated)
            self.assertIn("cross_layer", estimated)
            cross_layer = estimated["cross_layer"]
            self.assertIn("threshold_t", cross_layer)
            self.assertIn("affected_query_count", cross_layer)
            self.assertIn("neighbor_cross_layer_fraction", cross_layer)
            self.assertIn("examples", cross_layer)
            self.assertGreaterEqual(cross_layer["affected_query_count"], 0)
            self.assertLessEqual(cross_layer["affected_query_count"], 16)
            self.assertIsInstance(cross_layer["examples"], list)

        free = summary["free_generation"]
        self.assertTrue(free["enabled"])
        self.assertTrue(free["all_finite"])
        self.assertIn("distance_to_manifold", free["geometry_bias"])
        self.assertIn("grid_total_variation", free["distribution_bias"])
        self.assertIn("out_of_bounds_fraction", free["distribution_bias"])
        self.assertNotIn("recovery_error", free)
        self.assertNotIn("tangent_offset", free)

    def test_flow_can_be_disabled_without_changing_other_sections(self):
        summary = run_manifold_diagnostics(
            self._small_config(flow_enabled=False, k_values=[6, 12]),
            manifold="sphere",
            device="cpu",
        )
        self.assertTrue(summary["ok"], summary.get("failures"))
        self.assertEqual(summary["free_generation"], {"enabled": False})
        self.assertIn("paired_recovery", summary)
        self.assertIn("inflation_comparison", summary)


if __name__ == "__main__":
    unittest.main()
