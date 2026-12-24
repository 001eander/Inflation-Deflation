"""Tests for TwoNN, latent bank, latent geometry diagnostics and the CLI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from image_generation.latent_geometry import (
    CodecLatentArtifacts,
    LatentBank,
    LatentGeometryError,
    build_latent_bank_from_artifacts,
    calibrate_reliability_thresholds,
    classify_queries,
    construct_case_queries,
    diagnose_latent_geometry,
    estimate_twonn,
    evaluate_multiscale_query_geometry,
    summarize_reliability,
    validate_training_bank,
)


def _planar_points(
    n: int, dim: int, seed: int = 0, dim_intrinsic: int = 2
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coefficients = rng.normal(size=(n, dim_intrinsic))
    basis, _ = np.linalg.qr(rng.normal(size=(dim, dim_intrinsic)))
    return coefficients @ basis.T


class TwoNNTest(unittest.TestCase):
    def test_estimates_known_planar_intrinsic_dimension_and_codimension(self):
        points = _planar_points(500, dim=6, seed=1)
        result = estimate_twonn(points, rounding_rule="round")
        self.assertEqual(result.ambient_dim, 6)
        self.assertEqual(result.n_samples, 500)
        self.assertEqual(result.rounding_rule, "round")
        self.assertEqual(result.n_unique_coordinates, 500)
        self.assertEqual(result.duplicate_count, 0)
        self.assertEqual(result.duplicate_fraction, 0.0)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reason, "")
        self.assertTrue(result.has_normal_space)
        self.assertAlmostEqual(result.d_est, 2.0, delta=0.35)
        self.assertEqual(result.d_used, 2)
        self.assertAlmostEqual(result.relative_codimension, (6 - 2) / 6)
        self.assertAlmostEqual(result.relative_codimension_est, (6 - result.d_est) / 6)
        self.assertIsNotNone(result.bootstrap_std)
        self.assertGreaterEqual(result.bootstrap_std, 0.0)
        self.assertIsNotNone(result.bootstrap_ci_low)
        self.assertIsNotNone(result.bootstrap_ci_high)
        self.assertLessEqual(result.bootstrap_ci_low, result.bootstrap_ci_high)
        self.assertIsNone(result.duplicate_effect)
        payload = result.to_dict()
        self.assertEqual(payload["d_used"], 2)
        self.assertEqual(payload["status"], "ok")

        floor = estimate_twonn(points, rounding_rule="floor", bootstrap=0)
        ceil = estimate_twonn(points, rounding_rule="ceil", bootstrap=0)
        self.assertEqual(floor.d_used, int(np.floor(result.d_est)))
        self.assertEqual(ceil.d_used, int(np.ceil(result.d_est)))
        self.assertIsNone(floor.bootstrap_std)
        with self.assertRaises(ValueError):
            estimate_twonn(points, rounding_rule="nearest")

    def test_reports_duplicates_and_effect_on_estimate(self):
        base = _planar_points(120, dim=5, seed=4)
        duplicated = np.concatenate([base, base[:15]], axis=0)
        result = estimate_twonn(duplicated, bootstrap=50, seed=7)
        self.assertEqual(result.ambient_dim, 5)
        self.assertEqual(result.n_samples, 135)
        self.assertEqual(result.n_unique_coordinates, 120)
        # Both the original and its copy have a zero nearest-neighbor distance.
        self.assertEqual(result.duplicate_count, 30)
        self.assertAlmostEqual(result.duplicate_fraction, 30 / 135)
        self.assertEqual(result.n_valid_ratios, 135 - 30)
        self.assertEqual(result.status, "ok")
        self.assertAlmostEqual(result.d_est, 2.0, delta=0.45)
        self.assertIsNotNone(result.d_est_deduplicated)
        self.assertAlmostEqual(result.d_est_deduplicated, 2.0, delta=0.45)
        self.assertIsNotNone(result.duplicate_effect)
        self.assertAlmostEqual(
            result.duplicate_effect, result.d_est - result.d_est_deduplicated
        )
        self.assertGreater(result.bootstrap_std, 0.0)

        all_duplicate = np.ones((12, 4))
        degenerate = estimate_twonn(all_duplicate)
        self.assertEqual(degenerate.status, "not_evaluable")
        self.assertIn("ratio", degenerate.reason)
        self.assertEqual(degenerate.duplicate_count, 12)
        self.assertIsNone(degenerate.d_est)
        self.assertIsNone(degenerate.d_used)
        self.assertFalse(degenerate.has_normal_space)

        too_few = estimate_twonn(np.array([[0.0, 0.0], [1.0, 0.0]]))
        self.assertEqual(too_few.status, "not_evaluable")
        self.assertIsNone(too_few.d_est)

    def test_d_at_or_above_ambient_dimension_is_not_evaluable(self):
        rng = np.random.default_rng(11)
        full = rng.normal(size=(200, 2))
        result = estimate_twonn(full, rounding_rule="round")
        self.assertAlmostEqual(result.d_est, 2.0, delta=0.35)
        self.assertEqual(result.d_used, 2)
        self.assertEqual(result.status, "not_evaluable")
        self.assertFalse(result.has_normal_space)
        self.assertIn("no_normal_space", result.reason)
        self.assertLessEqual(result.relative_codimension, 0.0)

        plane = _planar_points(300, dim=4, seed=5)
        plane_round = estimate_twonn(plane, rounding_rule="floor")
        ceiled = estimate_twonn(plane, rounding_rule="ceil")
        self.assertEqual(ceiled.d_used, int(np.ceil(plane_round.d_est)))
        self.assertEqual(plane_round.d_used, int(np.floor(plane_round.d_est)))
        self.assertEqual(ceiled.status, "ok")
        full_ceil = estimate_twonn(full, rounding_rule="ceil")
        self.assertGreaterEqual(full_ceil.d_used, 2)
        self.assertEqual(full_ceil.status, "not_evaluable")
        self.assertFalse(full_ceil.has_normal_space)


class LatentBankTest(unittest.TestCase):
    @staticmethod
    def _bank() -> LatentBank:
        latents = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [2.0, 2.0],
            ],
            dtype=np.float32,
        )
        ids = np.array([10, 11, 12, 13, 14], dtype=np.int64)
        return LatentBank(latents, ids)

    @staticmethod
    def _artifacts() -> CodecLatentArtifacts:
        train = np.arange(24, dtype=np.float32).reshape(12, 2) / 10.0
        val = np.arange(24, 32, dtype=np.float32).reshape(4, 2) / 10.0
        test = np.arange(32, 40, dtype=np.float32).reshape(4, 2) / 10.0
        return CodecLatentArtifacts(
            codec_dir=Path("/tmp/fake_codec"),
            codec_id="codec_test_D2_abcd1234_efgh5678",
            weights_hash="e" * 64,
            dataset="mnist",
            latent_dim=2,
            normalization_id="norm_" + "a" * 16,
            normalization_scale=1.5,
            normalization_s2=2.25,
            split_id="mnist_split_seed1224_val0.1",
            split_seed=1224,
            counts={"train": 12, "val": 4, "test": 4},
            max_samples={"train": None, "val": None, "test": None},
            train_latents=train,
            train_ids=np.arange(12, dtype=np.int64),
            val_latents=val,
            val_ids=np.arange(100, 104, dtype=np.int64),
            test_latents=test,
            test_ids=np.arange(200, 204, dtype=np.int64),
        )

    def test_query_excludes_self_by_sample_id_and_keeps_duplicate_coordinates(self):
        bank = self._bank()
        self.assertEqual(bank.latents.shape, (5, 2))
        self.assertEqual(bank.latents.dtype, np.float32)
        self.assertEqual(bank.ids.tolist(), [10, 11, 12, 13, 14])
        self.assertEqual(int(bank.bank_bytes), 5 * 2 * 4 + 5 * 8)

        neighborhoods = bank.query(
            np.array([[0.0, 0.0], [2.0, 2.0]]),
            k=2,
            query_ids=np.array([10, 14]),
            exclude_self=True,
        )
        # Query id 10 excludes row 0 by ID; the duplicate coordinate at row 1
        # (id 11) stays eligible at distance zero.
        self.assertNotIn(0, neighborhoods.indices[0])
        self.assertEqual(neighborhoods.indices[0].tolist(), [1, 2])
        np.testing.assert_allclose(neighborhoods.distances[0], [0.0, 1.0])
        self.assertNotIn(4, neighborhoods.indices[1])
        neighbor_ids = bank.ids[neighborhoods.indices]
        self.assertNotIn(10, neighbor_ids[0].tolist())
        self.assertNotIn(14, neighbor_ids[1].tolist())
        with self.assertRaises(ValueError):
            bank.query(bank.latents[:1], k=1, exclude_self=True)

    def test_save_load_reports_sizes_and_detects_corrupt_index(self):
        bank = self._bank()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "bank"
            storage = bank.save(directory)
            self.assertTrue(storage.latent_path.is_file())
            self.assertTrue(storage.ids_path.is_file())
            self.assertTrue(storage.index_path.is_file())
            self.assertEqual(storage.latent_path.name, "latent_bank.npy")
            self.assertEqual(storage.ids_path.name, "latent_ids.npy")
            self.assertEqual(storage.index_path.name, "latent_index.pkl")
            self.assertEqual(
                storage.bank_bytes, int(bank.latents.nbytes + bank.ids.nbytes)
            )
            self.assertGreater(storage.index_bytes, 0)
            self.assertEqual(storage.index_bytes, storage.index_path.stat().st_size)
            self.assertGreaterEqual(storage.bank_file_bytes, storage.bank_bytes)

            loaded = LatentBank.load(directory)
            np.testing.assert_array_equal(loaded.latents, bank.latents)
            np.testing.assert_array_equal(loaded.ids, bank.ids)
            np.testing.assert_allclose(loaded.points, bank.points)
            first = bank.query(
                bank.latents[:2], k=2, query_ids=bank.ids[:2], exclude_self=True
            )
            second = loaded.query(
                loaded.latents[:2], k=2, query_ids=loaded.ids[:2], exclude_self=True
            )
            np.testing.assert_array_equal(first.indices, second.indices)
            np.testing.assert_allclose(first.distances, second.distances)

            storage.index_path.write_bytes(b"not a pickle")
            with self.assertRaises(LatentGeometryError) as raised:
                LatentBank.load(directory)
            self.assertIn(str(storage.index_path), str(raised.exception))
            rebuilt = LatentBank.load(directory, rebuild_index=True)
            np.testing.assert_array_equal(rebuilt.ids, bank.ids)
            np.testing.assert_array_equal(
                rebuilt.index.query(bank.points[:1], k=1)[1],
                bank.index.query(bank.points[:1], k=1)[1],
            )
            storage.index_path.unlink()
            with self.assertRaises(LatentGeometryError) as raised:
                LatentBank.load(directory)
            self.assertIn(str(storage.index_path), str(raised.exception))

    def test_training_bank_uses_only_train_rows_and_rejects_leakage(self):
        artifacts = self._artifacts()
        bank = build_latent_bank_from_artifacts(artifacts, max_train_samples=7, seed=3)
        self.assertEqual(len(bank.ids), 7)
        self.assertTrue(set(bank.ids.tolist()) <= set(artifacts.train_ids.tolist()))
        self.assertFalse(set(bank.ids.tolist()) & set(artifacts.val_ids.tolist()))
        self.assertFalse(set(bank.ids.tolist()) & set(artifacts.test_ids.tolist()))
        repeat = build_latent_bank_from_artifacts(
            artifacts, max_train_samples=7, seed=3
        )
        np.testing.assert_array_equal(bank.ids, repeat.ids)
        np.testing.assert_array_equal(bank.latents, repeat.latents)

        validation = validate_training_bank(bank, artifacts)
        self.assertTrue(validation["bank_ids_subset_of_train"])
        self.assertEqual(validation["val_overlap"], 0)
        self.assertEqual(validation["test_overlap"], 0)
        self.assertEqual(validation["n_bank"], 7)

        leaked = LatentBank(
            artifacts.train_latents[:2], np.array([0, 100], dtype=np.int64)
        )
        with self.assertRaises(LatentGeometryError) as raised:
            validate_training_bank(leaked, artifacts)
        self.assertIn("val", str(raised.exception).lower())
        self.assertIn("100", str(raised.exception))

        with self.assertRaises(ValueError):
            LatentBank(artifacts.train_latents[:2], np.array([5, 5], dtype=np.int64))


class MultiscaleAndReliabilityTest(unittest.TestCase):
    @staticmethod
    def _bank_and_val(seed: int = 0) -> tuple[LatentBank, np.ndarray, np.ndarray]:
        bank_points = _planar_points(180, dim=4, seed=seed + 1)
        bank = LatentBank(
            bank_points,
            np.arange(1000, 1180, dtype=np.int64),
        )
        val_points = _planar_points(24, dim=4, seed=seed + 2)
        val_ids = np.arange(5000, 5024, dtype=np.int64)
        return bank, val_points, val_ids

    def test_multiscale_geometry_reports_ranks_distances_stability_and_timings(self):
        bank = LatentBank(_planar_points(200, dim=5, seed=21), np.arange(200))
        query_ids = bank.ids[:4]
        queries = bank.latents[:4]
        result = evaluate_multiscale_query_geometry(
            bank.points,
            queries,
            [6, 12, 24],
            tangent_dim=2,
            library_ids=bank.ids,
            query_ids=query_ids,
            exclude_self=True,
            index=bank.index,
            relative_tolerance=1e-6,
            time_queries=True,
            timing_max_queries=3,
        )
        self.assertEqual(result.k_values, (6, 12, 24))
        self.assertEqual(result.query_count, 4)
        self.assertEqual(result.tangent_dim, 2)
        self.assertEqual(result.ambient_dim, 5)
        ranks_by_k = {scale.k: scale.numerical_rank for scale in result.scales}
        self.assertTrue(np.all(ranks_by_k[6] == 2))
        self.assertTrue(np.all(ranks_by_k[12] == 2))
        self.assertTrue(np.all(ranks_by_k[24] == 2))
        self.assertFalse(np.any(result.scale(24).rank_deficient))
        for scale in result.scales:
            self.assertEqual(scale.neighbor_indices.shape, (4, scale.k))
            self.assertEqual(scale.neighbor_distances.shape, (4, scale.k))
            self.assertEqual(scale.kth_distance.shape, (4,))
            for row in range(4):
                self.assertNotIn(row, scale.neighbor_indices[row].tolist())
            self.assertTrue(np.all(np.isfinite(scale.kth_distance)))
            self.assertEqual(scale.tangent_basis.shape, (4, 5, 2))
            self.assertEqual(scale.normal_basis.shape, (4, 5, 3))
        median_small = float(np.median(result.scale(12).kth_distance))
        median_large = float(np.median(result.scale(24).kth_distance))
        self.assertGreater(median_large, median_small)
        self.assertEqual(result.tangent_cross_scale_degrees.shape, (4, 3, 3))
        self.assertEqual(result.normal_cross_scale_degrees.shape, (4, 3, 3))
        self.assertEqual(result.direction_change_degrees.shape, (4,))
        self.assertTrue(np.all(np.isfinite(result.direction_change_degrees)))
        self.assertLess(float(np.max(result.direction_change_degrees)), 5.0)
        self.assertIsNotNone(result.retrieval_ms)
        self.assertIsNotNone(result.local_pca_ms)
        self.assertEqual(result.timing_query_count, 3)
        self.assertEqual(result.retrieval_ms.shape, (3, 3))
        self.assertEqual(result.local_pca_ms.shape, (3, 3))
        self.assertTrue(np.all(result.retrieval_ms >= 0.0))
        self.assertTrue(np.all(result.local_pca_ms >= 0.0))

        rank_check = evaluate_multiscale_query_geometry(
            bank.points,
            queries,
            [2, 12],
            tangent_dim=2,
            library_ids=bank.ids,
            query_ids=query_ids,
            exclude_self=True,
            index=bank.index,
        )
        self.assertTrue(np.all(rank_check.scale(2).numerical_rank <= 1))
        self.assertTrue(np.all(rank_check.scale(2).rank_deficient))
        self.assertTrue(np.all(rank_check.scale(12).numerical_rank == 2))
        self.assertFalse(np.any(rank_check.scale(12).rank_deficient))
        with self.assertRaises(KeyError):
            result.scale(7)

    def test_validation_threshold_calibration_and_constructed_case_classification(self):
        bank, val_points, val_ids = self._bank_and_val(seed=3)
        k_values = [6, 12]
        val_geometry = evaluate_multiscale_query_geometry(
            bank.points,
            val_points,
            k_values,
            tangent_dim=2,
            library_ids=bank.ids,
            query_ids=val_ids,
            exclude_self=True,
            index=bank.index,
            time_queries=True,
            timing_max_queries=4,
        )
        thresholds = calibrate_reliability_thresholds(
            val_geometry, reference_k=12, val_quantile=0.9
        )
        self.assertEqual(thresholds["split"], "val")
        self.assertEqual(thresholds["reference_k"], 12)
        self.assertEqual(thresholds["val_quantile"], 0.9)
        self.assertEqual(thresholds["n_queries"], 24)
        self.assertEqual(
            thresholds["max_kth_distance"],
            float(np.quantile(val_geometry.scale(12).kth_distance, 0.9)),
        )
        self.assertEqual(
            thresholds["max_direction_change_degrees"],
            float(np.quantile(val_geometry.direction_change_degrees, 0.9)),
        )
        self.assertGreater(thresholds["max_kth_distance"], 0.0)
        self.assertGreaterEqual(thresholds["max_direction_change_degrees"], 0.0)
        self.assertIn("per_scale", thresholds)
        self.assertIn("6", thresholds["per_scale"])
        self.assertIn("12", thresholds["per_scale"])

        report = classify_queries(
            val_geometry,
            reference_k=12,
            tangent_dim=2,
            thresholds=thresholds,
        )
        summary = summarize_reliability(report)
        self.assertEqual(summary["total"], 24)
        self.assertEqual(sum(summary["counts"].values()), 24)
        self.assertEqual(summary["reliable_count"] + summary["unreliable_count"], 24)
        self.assertAlmostEqual(
            summary["reliable_fraction"] + summary["unreliable_fraction"], 1.0
        )
        self.assertGreaterEqual(summary["counts"]["too_far"], 1)
        self.assertEqual(summary["fractions"]["ok"], summary["reliable_fraction"])

        batches = construct_case_queries(
            bank,
            val_points,
            val_ids,
            k_values=k_values,
            tangent_dim=2,
            max_kth_distance=thresholds["max_kth_distance"],
            seed=0,
            n_far=2,
        )
        self.assertEqual(
            [batch.name for batch in batches], ["far", "rank_deficient", "unstable"]
        )
        for batch in batches:
            library = bank.points if batch.library is None else batch.library
            query_geometry = evaluate_multiscale_query_geometry(
                library,
                batch.queries,
                k_values,
                tangent_dim=2,
                index=bank.index if batch.library is None else None,
            )
            case_report = classify_queries(
                query_geometry,
                reference_k=12,
                tangent_dim=2,
                thresholds=thresholds,
            )
            if batch.name == "far":
                self.assertEqual(batch.scope, "real_bank")
                self.assertEqual(case_report.counts["too_far"], 2)
            elif batch.name == "rank_deficient":
                self.assertEqual(batch.scope, "synthetic_probe")
                self.assertEqual(case_report.counts["rank_deficient"], 2)
            else:
                self.assertEqual(batch.scope, "synthetic_probe")
                self.assertEqual(case_report.counts["unstable"], 2)

    def test_diagnose_latent_geometry_and_no_normal_space_marker(self):
        bank, val_points, val_ids = self._bank_and_val(seed=5)
        result = diagnose_latent_geometry(
            bank,
            val_points,
            val_ids,
            k_values=[6, 12],
            seed=0,
            val_quantile=0.9,
            n_example_neighbors=3,
            n_examples=3,
            twonn_bootstrap=25,
            timing_max_queries=4,
            n_far_cases=2,
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reason, "")
        self.assertEqual(result.d_used, 2)
        self.assertEqual(result.evaluation_tangent_dim, 2)
        self.assertEqual(result.ambient_dim, 4)
        self.assertAlmostEqual(result.relative_codimension, 0.5)
        self.assertEqual(result.twonn.status, "ok")
        self.assertEqual(result.reference_k, 12)
        self.assertEqual(result.k_values, (6, 12))
        self.assertEqual(
            result.val_reliability.counts["ok"]
            + result.val_reliability.counts["too_far"]
            + result.val_reliability.counts["rank_deficient"]
            + result.val_reliability.counts["unstable"]
            + result.val_reliability.counts["no_normal_space"],
            24,
        )
        self.assertEqual(len(result.query_rows), 24 + len(result.constructed_rows))
        self.assertTrue(result.constructed_rows)
        self.assertEqual(
            {row["target"] for row in result.constructed_rows},
            {"far", "rank_deficient", "unstable"},
        )
        self.assertEqual(result.reliability["validation"]["total"], 24)
        self.assertEqual(
            result.reliability["constructed"]["count"], len(result.constructed_rows)
        )
        self.assertFalse(result.reliability["not_evaluable"])
        self.assertEqual(len(result.examples), 3)
        for example in result.examples:
            self.assertEqual(example.point.shape, (4,))
            self.assertEqual(example.neighbor_ids.shape, (3,))
            self.assertEqual(example.neighbor_points.shape, (3, 4))
            self.assertTrue(np.all(np.isfinite(example.neighbor_distances)))
            self.assertIn(
                example.reason,
                {"", "rank_deficient", "too_far", "unstable", "no_normal_space"},
            )
        self.assertTrue(result.self_exclusion["ok"])
        self.assertEqual(result.self_exclusion["checked_queries"], 3)
        self.assertEqual(result.bank_bytes, bank.bank_bytes)
        self.assertGreater(result.index_bytes, 0)
        self.assertGreaterEqual(len(result.multiscale_rows), 2)
        for timing in (
            "twonn_s",
            "multiscale_val_s",
            "calibration_s",
            "constructed_s",
            "examples_s",
        ):
            self.assertIn(timing, result.timings)
            self.assertGreaterEqual(result.timings[timing], 0.0)
        latency = result.timings["query_latency"]
        for part in ("retrieval_ms", "local_pca_ms"):
            for field in (
                "per_query_scale_mean",
                "per_query_scale_median",
                "per_query_all_scales_mean",
                "per_query_all_scales_median",
            ):
                self.assertIn(field, latency[part])
                self.assertGreaterEqual(latency[part][field], 0.0)
            self.assertGreaterEqual(latency[part]["total_s"], 0.0)
        self.assertEqual(latency["timed_query_count"], 4)

        rng = np.random.default_rng(77)
        full_bank = LatentBank(rng.normal(size=(120, 2)), np.arange(120))
        full_val = rng.normal(size=(12, 2))
        full_val_ids = np.arange(500, 512)
        not_eval = diagnose_latent_geometry(
            full_bank,
            full_val,
            full_val_ids,
            k_values=[4, 8],
            seed=0,
            n_example_neighbors=2,
            n_examples=2,
            twonn_bootstrap=10,
            timing_max_queries=2,
            n_far_cases=1,
        )
        self.assertEqual(not_eval.twonn.status, "not_evaluable")
        self.assertIn("no_normal_space", not_eval.twonn.reason)
        self.assertEqual(not_eval.status, "not_evaluable")
        self.assertEqual(not_eval.evaluation_tangent_dim, 2)
        self.assertTrue(not_eval.reliability["not_evaluable"])
        self.assertEqual(not_eval.val_reliability.counts["no_normal_space"], 12)
        self.assertEqual(not_eval.constructed_rows, [])
        self.assertTrue(not_eval.reliability["constructed"]["not_evaluable"])
        for example in not_eval.examples:
            self.assertEqual(example.reason, "no_normal_space")
            self.assertFalse(example.reliable)


if __name__ == "__main__":
    unittest.main()
