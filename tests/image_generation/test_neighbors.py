"""Unit tests for feature-space neighbor/memory analysis and library checks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from image_generation.neighbors import (
    MemoryDistanceResult,
    NeighborError,
    analyze_memory,
    build_neighbor_index,
    detect_memory_cases,
    ks_distance,
    memory_check_from_features,
    nearest_neighbor_distance_stats,
    nearest_neighbor_search,
    query_neighbor_index,
    render_memory_distance_plot,
    render_memory_examples_png,
    verify_id_library,
)


class NeighborsUnitTest(unittest.TestCase):
    def test_nearest_neighbor_search_and_stats(self) -> None:
        library = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]], dtype=np.float64)
        queries = np.array([[1.0, 0.0], [18.0, 0.0], [30.0, 0.0]], dtype=np.float64)
        result = nearest_neighbor_search(queries, library, k=2, context="unit nn")
        np.testing.assert_allclose(
            result["distances"], [[1.0, 9.0], [2.0, 8.0], [10.0, 20.0]], atol=1e-12
        )
        np.testing.assert_array_equal(result["indices"], [[0, 1], [2, 1], [2, 1]])
        chunked = nearest_neighbor_search(
            queries, library, k=2, chunk_size=1, context="chunked nn"
        )
        np.testing.assert_array_equal(chunked["distances"], result["distances"])
        np.testing.assert_array_equal(chunked["indices"], result["indices"])
        index = build_neighbor_index(library, context="indexed nn")
        indexed = query_neighbor_index(
            index, queries, k=2, chunk_size=2, context="indexed nn"
        )
        np.testing.assert_array_equal(indexed["distances"], result["distances"])
        np.testing.assert_array_equal(indexed["indices"], result["indices"])
        with self.assertRaises(NeighborError):
            nearest_neighbor_search(queries, library, k=2, chunk_size=0)
        with self.assertRaises(NeighborError):
            query_neighbor_index(index, queries, k=0)
        stats = nearest_neighbor_distance_stats(result["distances"][:, 0])
        self.assertEqual(stats["count"], 3)
        self.assertAlmostEqual(stats["min"], 1.0)
        self.assertAlmostEqual(stats["median"], 2.0)
        self.assertAlmostEqual(stats["max"], 10.0)
        self.assertAlmostEqual(stats["mean"], 13.0 / 3.0)
        self.assertTrue(stats["finite"])
        with self.assertRaises(NeighborError):
            nearest_neighbor_search(queries, library, k=0)
        with self.assertRaises(NeighborError):
            nearest_neighbor_search(queries, library, k=4)
        bad = queries.copy()
        bad[0, 0] = float("nan")
        with self.assertRaises(NeighborError):
            nearest_neighbor_search(bad, library)
        with self.assertRaises(NeighborError):
            nearest_neighbor_distance_stats(np.array([], dtype=float))

    def test_ks_distance_known_values(self) -> None:
        self.assertAlmostEqual(ks_distance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 0.0)
        self.assertAlmostEqual(ks_distance([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]), 1.0)
        value = ks_distance([0.0, 0.0, 0.0, 1.0], [0.0, 1.0])
        self.assertGreater(value, 0.0)
        self.assertLessEqual(value, 1.0)
        with self.assertRaises(NeighborError):
            ks_distance([], [1.0])

    def test_detect_memory_cases_and_thresholds(self) -> None:
        distances = np.array([0.5, 30.0, 12.0, 100.0, 11.5], dtype=np.float64)
        sample_ids = np.array([101, 102, 103, 104, 105], dtype=np.int64)
        neighbor_ids = np.array([0, 1, 2, 3, 0], dtype=np.int64)
        result = detect_memory_cases(
            distances,
            sample_ids=sample_ids,
            nearest_train_ids=neighbor_ids,
            threshold=12.0,
            extreme_threshold=10.0,
            max_cases=2,
        )
        self.assertEqual(result["flagged_count"], 3)
        self.assertEqual(result["case_ids"], [101, 105, 103])
        self.assertEqual(result["cases"][0]["sample_id"], 101)
        self.assertAlmostEqual(result["cases"][0]["distance"], 0.5)
        self.assertEqual(result["cases"][0]["nearest_train_id"], 0)
        self.assertEqual(result["cases"][0]["severity"], "extreme")
        self.assertEqual(result["cases"][1]["severity"], "near")
        self.assertEqual(len(result["cases"]), 2)
        self.assertEqual(result["cases_total"], 3)
        self.assertAlmostEqual(result["flagged_fraction"], 3 / 5)
        with self.assertRaises(NeighborError):
            detect_memory_cases(
                distances,
                sample_ids=sample_ids[:-1],
                nearest_train_ids=neighbor_ids,
                threshold=1.0,
            )
        with self.assertRaises(NeighborError):
            detect_memory_cases(
                distances,
                sample_ids=sample_ids,
                nearest_train_ids=neighbor_ids,
                threshold=float("nan"),
            )

    def test_analyze_memory_and_plots(self) -> None:
        train_features = np.array(
            [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]], dtype=np.float64
        )
        heldout_features = np.array(
            [[10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0], [50.0, 0.0]],
            dtype=np.float64,
        )
        generated_features = {
            "G1": np.array(
                [[0.5, 0.0], [87.0, 0.0], [250.0, 0.0], [400.0, 0.0], [500.0, 0.0]],
                dtype=np.float64,
            )
        }
        train_ids = np.array([0, 1, 2, 3], dtype=np.int64)
        heldout_ids = np.array([10, 11, 12, 13, 14], dtype=np.int64)
        generated_ids = {"G1": np.array([100, 101, 102, 103, 104], dtype=np.int64)}
        extractor_info = {
            "extractor_id": "fake_extractor",
            "version": "1",
            "weights_hash": "abc",
        }
        analysis = analyze_memory(
            generated_features,
            heldout_features,
            train_features,
            train_ids=train_ids,
            heldout_ids=heldout_ids,
            generated_sample_ids=generated_ids,
            memory_quantile=0.05,
            max_cases=3,
            extractor_info=extractor_info,
        )
        report = analysis.report
        self.assertEqual(report["extractor"]["extractor_id"], "fake_extractor")
        self.assertEqual(report["distance_metric"], "euclidean")
        self.assertEqual(report["neighbor_k"], 1)
        self.assertEqual(report["n_train_library"], 4)
        self.assertEqual(report["n_heldout"], 5)
        self.assertEqual(report["heldout"]["distance_stats"]["median"], 30.0)
        expected_threshold = float(np.quantile([10, 20, 30, 40, 50], 0.05))
        self.assertAlmostEqual(
            report["thresholds"]["heldout_quantile_distance"], expected_threshold
        )
        self.assertAlmostEqual(report["thresholds"]["heldout_min_distance"], 10.0)
        group = report["groups"]["G1"]
        self.assertEqual(group["n_samples"], 5)
        self.assertEqual(group["memory"]["flagged_count"], 1)
        self.assertEqual(group["memory"]["case_ids"], [100])
        self.assertEqual(group["memory"]["cases"][0]["nearest_train_id"], 0)
        self.assertEqual(group["memory"]["cases"][0]["severity"], "extreme")
        self.assertGreaterEqual(group["ks_statistic"], 0.0)
        self.assertLessEqual(group["ks_statistic"], 1.0)
        self.assertIn("median_ratio", group)
        self.assertEqual(group["closer_than_heldout_min_count"], 1)
        self.assertTrue(report["finite"])
        self.assertEqual(
            memory_check_from_features(
                generated_features,
                heldout_features,
                train_features,
                train_ids=train_ids,
                heldout_ids=heldout_ids,
                generated_sample_ids=generated_ids,
                memory_quantile=0.05,
                max_cases=3,
                extractor_info=extractor_info,
            ),
            report,
        )

        rng = np.random.default_rng(0)
        generated_images = {"G1": rng.random((5, 1, 4, 4), dtype=np.float32)}
        heldout_images = rng.random((5, 1, 4, 4), dtype=np.float32)
        train_images = rng.random((4, 1, 4, 4), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            plot_path = render_memory_distance_plot(analysis, directory / "dist.png")
            self.assertTrue(plot_path.is_file())
            self.assertGreater(plot_path.stat().st_size, 0)
            with Image.open(plot_path) as image:
                self.assertGreater(image.size[0], 0)
                self.assertGreater(image.size[1], 0)
            examples_path = render_memory_examples_png(
                analysis,
                generated_images_by_group=generated_images,
                heldout_images=heldout_images,
                train_images=train_images,
                path=directory / "examples.png",
                group="G1",
                max_examples=3,
            )
            self.assertTrue(examples_path.is_file())
            self.assertGreater(examples_path.stat().st_size, 0)
            with Image.open(examples_path) as image:
                # 4 rows x 3 columns of 4x4 images scaled 2x with gap 2.
                self.assertEqual(image.size, (3 * 8 + 2 * 2, 4 * 8 + 3 * 2))

        with self.assertRaises(NeighborError):
            analyze_memory(
                generated_features,
                heldout_features,
                train_features,
                train_ids=train_ids,
                heldout_ids=heldout_ids,
                memory_quantile=1.5,
            )
        with self.assertRaises(NeighborError):
            analyze_memory(
                generated_features,
                heldout_features,
                train_features,
                train_ids=train_ids[:-1],
                heldout_ids=heldout_ids,
            )
        # Reusing precomputed held-out neighbors and a shared k-d tree yields
        # bit-identical reports, and invalid cached references are rejected.
        heldout_nn = nearest_neighbor_search(heldout_features, train_features, k=1)
        cached_heldout = MemoryDistanceResult(
            distances=heldout_nn["distances"][:, 0],
            neighbor_indices=heldout_nn["indices"][:, 0],
            neighbor_ids=train_ids[heldout_nn["indices"][:, 0]],
        )
        cached_analysis = analyze_memory(
            generated_features,
            heldout_features,
            train_features,
            train_ids=train_ids,
            heldout_ids=heldout_ids,
            generated_sample_ids=generated_ids,
            memory_quantile=0.05,
            max_cases=3,
            extractor_info=extractor_info,
            train_index=build_neighbor_index(train_features),
            heldout_result=cached_heldout,
            chunk_size=2,
        )
        self.assertEqual(cached_analysis.report, report)
        with self.assertRaises(NeighborError):
            analyze_memory(
                generated_features,
                heldout_features,
                train_features,
                train_ids=train_ids,
                heldout_ids=heldout_ids,
                heldout_result=MemoryDistanceResult(
                    distances=cached_heldout.distances[:-1],
                    neighbor_indices=cached_heldout.neighbor_indices,
                    neighbor_ids=cached_heldout.neighbor_ids,
                ),
            )
        with self.assertRaises(NeighborError):
            analyze_memory(
                {"G1": generated_features["G1"][:, :1]},
                heldout_features,
                train_features,
                train_ids=train_ids,
                heldout_ids=heldout_ids,
            )

    def test_verify_id_library_reports_and_rejects_leakage(self) -> None:
        train_ids = np.arange(5, dtype=np.int64)
        val_ids = np.array([5, 6], dtype=np.int64)
        test_ids = np.array([7, 8], dtype=np.int64)
        report = verify_id_library(
            np.array([0, 1, 2], dtype=np.int64),
            train_ids=train_ids,
            val_ids=val_ids,
            test_ids=test_ids,
            library_name="geometry_bank",
        )
        self.assertTrue(report["ok"])
        self.assertEqual(report["library"], "geometry_bank")
        self.assertEqual(report["n_ids"], 3)
        self.assertEqual(report["val_overlap"], 0)
        self.assertEqual(report["test_overlap"], 0)
        self.assertEqual(report["extra_ids"], 0)
        self.assertTrue(report["subset_of_train"])
        with self.assertRaises(NeighborError) as raised:
            verify_id_library(
                np.array([0, 5], dtype=np.int64),
                train_ids=train_ids,
                val_ids=val_ids,
                test_ids=test_ids,
                library_name="geometry_bank",
            )
        self.assertIn("geometry_bank", str(raised.exception))
        self.assertIn("val", str(raised.exception).lower())
        with self.assertRaises(NeighborError):
            verify_id_library(
                np.array([0, 8], dtype=np.int64),
                train_ids=train_ids,
                val_ids=val_ids,
                test_ids=test_ids,
            )
        with self.assertRaises(NeighborError):
            verify_id_library(
                np.array([0, 99], dtype=np.int64),
                train_ids=train_ids,
                val_ids=val_ids,
                test_ids=test_ids,
            )
        with self.assertRaises(NeighborError):
            verify_id_library(
                np.array([0.5, 1.0]),
                train_ids=train_ids,
                val_ids=val_ids,
                test_ids=test_ids,
            )


if __name__ == "__main__":
    unittest.main()
