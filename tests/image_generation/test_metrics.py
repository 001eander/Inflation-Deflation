"""Tests for generic feature-distribution metrics (FID, precision/recall)."""

from __future__ import annotations

import unittest

import numpy as np

from image_generation.metrics import (
    MetricError,
    distribution_metrics,
    frechet_distance,
    improved_precision_recall,
    validate_metric_values,
)


def _brute_force_pr(
    generated: np.ndarray, reference: np.ndarray, k: int
) -> tuple[float, float]:
    """Independent reference implementation used to cross-check chunking."""

    def radii(points: np.ndarray) -> np.ndarray:
        diff = points[:, None, :] - points[None, :, :]
        distances = np.sqrt(np.sum(diff**2, axis=-1))
        np.fill_diagonal(distances, np.inf)
        return np.sort(distances, axis=1)[:, k - 1]

    def coverage(queries: np.ndarray, manifold: np.ndarray) -> float:
        manifold_radii = radii(manifold)
        covered = 0
        for query in queries:
            distances = np.sqrt(np.sum((manifold - query) ** 2, axis=1))
            if np.any(distances <= manifold_radii + 1e-12):
                covered += 1
        return covered / len(queries)

    precision = coverage(generated, reference)
    recall = coverage(reference, generated)
    return precision, recall


class FrechetDistanceTest(unittest.TestCase):
    def test_identical_sets_zero_and_analytic_shift(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(40, 3))
        self.assertLess(abs(frechet_distance(features, features.copy())), 1e-6)
        shifted = features + 1.0
        # Mean difference is +1 in each of 3 dims; covariances match exactly.
        self.assertAlmostEqual(frechet_distance(features, shifted), 3.0, places=6)

        one_dim = np.array([[0.0], [1.0], [2.0], [3.0]])
        self.assertAlmostEqual(frechet_distance(one_dim, one_dim + 2.0), 4.0, places=6)

    def test_singular_covariance_high_dim_and_asymmetric_counts(self):
        rng = np.random.default_rng(1)
        # n < d => rank-deficient covariances; eigenvalues must be clipped safely.
        a = rng.normal(size=(5, 12))
        b = rng.normal(size=(7, 12)) + 0.5
        distance = frechet_distance(a, b)
        self.assertTrue(np.isfinite(distance))
        self.assertGreaterEqual(distance, 0.0)
        self.assertLess(abs(frechet_distance(a, a.copy())), 1e-5)

    def test_rejects_nonfinite_mismatched_and_too_small_inputs(self):
        rng = np.random.default_rng(2)
        good = rng.normal(size=(8, 4))
        bad = good.copy()
        bad[0, 1] = np.nan
        with self.assertRaises(MetricError) as raised:
            frechet_distance(bad, good, context="unit fid")
        self.assertIn("non-finite", str(raised.exception))
        self.assertIn("unit fid", str(raised.exception))

        with self.assertRaises(MetricError):
            frechet_distance(good, rng.normal(size=(8, 3)))
        with self.assertRaises(MetricError):
            frechet_distance(good[:1], good[:2])
        with self.assertRaises(MetricError):
            frechet_distance(good[:0], good)
        with self.assertRaises(MetricError):
            frechet_distance(good[:, 0], good[:, 0])


class PrecisionRecallTest(unittest.TestCase):
    def test_identical_sets_have_full_precision_and_recall(self):
        rng = np.random.default_rng(3)
        features = rng.normal(size=(24, 4))
        result = improved_precision_recall(features, features.copy(), k=3, chunk_size=5)
        self.assertAlmostEqual(result["precision"], 1.0)
        self.assertAlmostEqual(result["recall"], 1.0)
        self.assertEqual(result["coverage"], result["recall"])
        self.assertEqual(result["k"], 3)
        self.assertEqual(result["n_generated"], 24)
        self.assertEqual(result["n_reference"], 24)
        self.assertEqual(result["feature_dim"], 4)
        self.assertTrue(result["finite"])

    def test_disjoint_far_clusters_have_zero_precision_and_recall(self):
        rng = np.random.default_rng(4)
        generated = rng.normal(size=(20, 4))
        reference = rng.normal(size=(20, 4)) + 100.0
        result = improved_precision_recall(generated, reference, k=2)
        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["coverage"], 0.0)

    def test_known_partial_coverage_values(self):
        reference = np.array(
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float64
        )
        generated = np.vstack([reference, [[100.0, 0.0]]])
        result = improved_precision_recall(generated, reference, k=1)
        # Four generated points coincide with reference; the far one is outside.
        self.assertAlmostEqual(result["precision"], 0.8)
        # Every reference point lies in some generated unit ball (including
        # its own coincident generated point).
        self.assertAlmostEqual(result["recall"], 1.0)
        self.assertEqual(result["coverage"], result["recall"])

    def test_chunked_matches_direct_bruteforce_calculation(self):
        rng = np.random.default_rng(5)
        generated = rng.normal(size=(17, 5))
        reference = rng.normal(size=(13, 5)) + 0.25
        expected_precision, expected_recall = _brute_force_pr(generated, reference, k=3)
        chunked = improved_precision_recall(generated, reference, k=3, chunk_size=3)
        direct = improved_precision_recall(generated, reference, k=3, chunk_size=1000)
        for result in (chunked, direct):
            self.assertAlmostEqual(result["precision"], expected_precision, places=12)
            self.assertAlmostEqual(result["recall"], expected_recall, places=12)
            self.assertTrue(result["finite"])
        for key in (
            "precision",
            "recall",
            "coverage",
            "k",
            "n_generated",
            "n_reference",
            "feature_dim",
            "covered_generated",
            "covered_reference",
        ):
            self.assertEqual(chunked[key], direct[key], msg=key)

    def test_rejects_nonfinite_and_too_few_samples(self):
        rng = np.random.default_rng(6)
        good = rng.normal(size=(8, 4))
        bad = good.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(MetricError) as raised:
            improved_precision_recall(bad, good, k=3, context="unit pr")
        self.assertIn("non-finite", str(raised.exception))
        self.assertIn("unit pr", str(raised.exception))
        with self.assertRaises(MetricError) as raised:
            improved_precision_recall(good[:3], good, k=3)
        message = str(raised.exception)
        self.assertIn("k", message)
        self.assertIn("at least", message)
        with self.assertRaises(MetricError):
            improved_precision_recall(good[:, :3], good)
        with self.assertRaises(MetricError):
            improved_precision_recall(good, good, k=0)
        with self.assertRaises(MetricError):
            improved_precision_recall(good, good, k=3, chunk_size=0)


class DistributionMetricsTest(unittest.TestCase):
    def test_distribution_metrics_reports_finite_named_fields(self):
        rng = np.random.default_rng(7)
        reference = rng.normal(size=(30, 8))
        generated = reference[:24] + 0.05 * rng.normal(size=(24, 8))
        reconstruction = reference[:24] + 0.01 * rng.normal(size=(24, 8))
        result = distribution_metrics(
            generated,
            reference,
            reconstruction_features=reconstruction,
            reconstruction_reference_features=reference[:24],
            k=3,
            chunk_size=7,
        )
        for key in (
            "frechet_distance",
            "precision",
            "recall",
            "coverage",
            "reconstruction_frechet_distance",
        ):
            self.assertIn(key, result)
            self.assertTrue(np.isfinite(result[key]))
            self.assertGreaterEqual(result[key], 0.0)
        self.assertLessEqual(result["precision"], 1.0)
        self.assertLessEqual(result["recall"], 1.0)
        self.assertEqual(result["n_generated"], 24)
        self.assertEqual(result["n_reference"], 30)
        self.assertEqual(result["n_reconstruction"], 24)
        self.assertEqual(result["k"], 3)
        self.assertTrue(result["finite"])
        validate_metric_values(result, context="unit distribution metrics")

        ideal = distribution_metrics(
            reference,
            reference,
            reconstruction_features=reference,
            reconstruction_reference_features=reference,
            k=3,
        )
        self.assertLess(abs(ideal["frechet_distance"]), 1e-6)
        self.assertLess(abs(ideal["reconstruction_frechet_distance"]), 1e-6)
        self.assertAlmostEqual(ideal["precision"], 1.0)
        self.assertAlmostEqual(ideal["recall"], 1.0)

        without_recon = distribution_metrics(generated, reference, k=3)
        self.assertIsNone(without_recon["reconstruction_frechet_distance"])
        validate_metric_values(without_recon)

    def test_distribution_metrics_and_validator_reject_nonfinite(self):
        rng = np.random.default_rng(8)
        reference = rng.normal(size=(10, 4))
        generated = rng.normal(size=(10, 4))
        bad = reference.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(MetricError):
            distribution_metrics(generated, bad, k=2)
        with self.assertRaises(MetricError):
            distribution_metrics(
                generated,
                reference,
                reconstruction_features=bad,
                reconstruction_reference_features=reference,
                k=2,
            )
        with self.assertRaises(MetricError) as raised:
            validate_metric_values(
                {"frechet_distance": float("nan"), "precision": 0.5},
                context="bad metrics",
            )
        self.assertIn("non-finite", str(raised.exception))
        self.assertIn("bad metrics", str(raised.exception))
        with self.assertRaises(MetricError):
            validate_metric_values({"precision": float("inf")})


if __name__ == "__main__":
    unittest.main()
