"""Tests for neighborhood search, local PCA and multi-scale manifold geometry."""

from __future__ import annotations

import unittest

import numpy as np

from image_generation import geometry
from image_generation.updates import normal_project, tangent_project


class NeighborhoodSearchTest(unittest.TestCase):
    def test_sample_ids_exclude_self_but_keep_duplicate_coordinates(self):
        library = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        library_ids = ["a", "b", "c", "d"]
        queries = np.array([[0.0, 0.0], [0.0, 2.0]])
        query_ids = ["a", "x"]  # "x" is not in the library

        neighborhoods = geometry.find_neighborhoods(
            library,
            queries,
            k=2,
            library_ids=library_ids,
            query_ids=query_ids,
            exclude_self=True,
        )
        self.assertEqual(neighborhoods.indices.shape, (2, 2))
        self.assertEqual(neighborhoods.distances.shape, (2, 2))
        # Query "a": its own row is excluded, the duplicate point with id "b"
        # remains at distance 0 and is followed by the tied nearest point at 1.
        self.assertNotIn(0, neighborhoods.indices[0])
        self.assertEqual(neighborhoods.indices[0, 0], 1)
        self.assertEqual(neighborhoods.indices[0, 1], 2)
        self.assertAlmostEqual(neighborhoods.distances[0, 0], 0.0)
        self.assertAlmostEqual(neighborhoods.distances[0, 1], 1.0)
        # Query "x" is not in the library, so nothing is excluded.
        np.testing.assert_array_equal(neighborhoods.indices[1], [3, 0])
        np.testing.assert_allclose(neighborhoods.distances[1], [1.0, 2.0])
        np.testing.assert_allclose(neighborhoods.kth_distance, [1.0, 2.0])
        alias = geometry.find_neighborhoods(
            library,
            queries,
            k=2,
            sample_ids=library_ids,
            query_ids=query_ids,
            exclude_self=True,
        )
        np.testing.assert_array_equal(alias.indices, neighborhoods.indices)
        np.testing.assert_allclose(alias.distances, neighborhoods.distances)
        with self.assertRaises(ValueError):
            geometry.find_neighborhoods(
                library,
                queries,
                k=2,
                library_ids=library_ids,
                sample_ids=library_ids,
                query_ids=query_ids,
                exclude_self=True,
            )

    def test_query_library_indices_and_explicit_no_self_exclusion(self):
        library = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 0.0],
            ]
        )
        query = library[:1]
        excluded = geometry.find_neighborhoods(
            library,
            query,
            k=2,
            query_library_indices=[0],
            exclude_self=True,
        )
        self.assertNotIn(0, excluded.indices[0])
        self.assertEqual(excluded.indices.shape, (1, 2))

        plain = geometry.find_neighborhoods(library, query, k=2, exclude_self=False)
        self.assertEqual(plain.indices[0, 0], 0)
        self.assertAlmostEqual(plain.distances[0, 0], 0.0)

        with self.assertRaises(ValueError):
            geometry.find_neighborhoods(library, query, k=4, exclude_self=True)

    def test_invalid_inputs_raise(self):
        library = np.zeros((3, 2))
        with self.assertRaises(ValueError):
            geometry.find_neighborhoods(
                library,
                library[:1],
                k=2,
                exclude_self=True,
            )
        with self.assertRaises(ValueError):
            geometry.find_neighborhoods(library, library[:1], k=0)
        with self.assertRaises(ValueError):
            geometry.find_neighborhoods(np.array([[np.nan, 0.0]]), library[:1], k=1)
        with self.assertRaises(ValueError):
            geometry.find_neighborhoods(
                library,
                library[:1],
                k=1,
                library_ids=[1, 2],
                query_ids=[1],
                exclude_self=True,
            )
        with self.assertRaises(ValueError):
            geometry.find_neighborhoods(
                library,
                library[:1],
                k=1,
                library_ids=[1, 1, 2],
                query_ids=[1],
                exclude_self=True,
            )


class LocalPCATest(unittest.TestCase):
    def test_planar_patch_recovers_tangent_basis_and_rank(self):
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.5, 0.25, 0.0],
            ]
        )
        result = geometry.local_pca(
            points,
            tangent_dim=2,
            relative_tolerance=1e-8,
            kth_distance=0.75,
        )
        self.assertEqual(result.numerical_rank, 2)
        self.assertEqual(result.tangent_basis.shape, (3, 2))
        self.assertEqual(result.normal_basis.shape, (3, 1))
        self.assertEqual(result.eigenvalues.shape, (3,))
        self.assertFalse(result.rank_deficient)
        self.assertEqual(result.num_neighbors, 5)
        self.assertAlmostEqual(result.kth_distance, 0.75)
        np.testing.assert_allclose(
            result.tangent_basis.T @ result.tangent_basis, np.eye(2), atol=1e-12
        )
        np.testing.assert_allclose(
            result.tangent_basis.T @ result.normal_basis, 0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            np.abs(result.normal_basis[:, 0]), [0.0, 0.0, 1.0], atol=1e-12
        )
        self.assertGreater(result.eigenvalues[0], 0.0)
        self.assertGreaterEqual(result.eigenvalues[0], result.eigenvalues[1])
        self.assertGreaterEqual(result.eigenvalues[1], result.eigenvalues[2])
        self.assertLessEqual(result.eigenvalues[2], result.eigenvalue_threshold + 1e-15)
        np.testing.assert_allclose(result.mean, points.mean(axis=0), atol=1e-12)
        # Deterministic eigenvector signs.
        repeated = geometry.local_pca(
            points, tangent_dim=2, relative_tolerance=1e-8, kth_distance=0.75
        )
        np.testing.assert_array_equal(result.tangent_basis, repeated.tangent_basis)
        np.testing.assert_array_equal(result.eigenvalues, repeated.eigenvalues)

    def test_duplicate_and_collinear_points_are_rank_deficient_without_nan(self):
        duplicates = np.ones((4, 3))
        degenerate = geometry.local_pca(duplicates)
        self.assertEqual(degenerate.numerical_rank, 0)
        np.testing.assert_array_equal(degenerate.eigenvalues, 0.0)
        self.assertEqual(degenerate.tangent_basis.shape, (3, 0))
        self.assertEqual(degenerate.normal_basis.shape, (3, 3))
        np.testing.assert_allclose(
            degenerate.normal_basis.T @ degenerate.normal_basis,
            np.eye(3),
            atol=1e-12,
        )
        self.assertTrue(np.all(np.isfinite(degenerate.normal_basis)))

        requested = geometry.local_pca(duplicates, tangent_dim=2)
        self.assertTrue(requested.rank_deficient)
        self.assertEqual(requested.tangent_basis.shape, (3, 2))

        collinear = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
        line = geometry.local_pca(collinear, tangent_dim=2)
        self.assertEqual(line.numerical_rank, 1)
        self.assertTrue(line.rank_deficient)
        self.assertEqual(line.tangent_basis.shape, (2, 2))
        np.testing.assert_allclose(
            line.tangent_basis.T @ line.tangent_basis, np.eye(2), atol=1e-12
        )

    def test_centered_rank_cannot_exceed_neighbors_minus_one(self):
        rng = np.random.default_rng(3)
        cloud = rng.normal(size=(5, 4))
        result = geometry.local_pca(cloud, neighbor_indices=[0, 2], tangent_dim=None)
        self.assertEqual(result.num_neighbors, 2)
        self.assertLessEqual(result.numerical_rank, 1)
        self.assertEqual(result.tangent_basis.shape, (4, result.numerical_rank))

        explicit = geometry.local_pca(cloud[[0, 2]])
        np.testing.assert_array_equal(result.tangent_basis, explicit.tangent_basis)
        with self.assertRaises(ValueError):
            geometry.local_pca(cloud, neighbor_indices=[0, 2], k=3)
        with self.assertRaises(ValueError):
            geometry.local_pca(cloud, neighbor_indices=[0.0, 2.0])
        with self.assertRaises(ValueError):
            geometry.local_pca(cloud, relative_tolerance=-1.0)
        with self.assertRaises(ValueError):
            geometry.local_pca(np.array([[np.inf, 0.0]]))


if __name__ == "__main__":
    unittest.main()


class AngleAndSubspaceTest(unittest.TestCase):
    def test_normal_angle_is_sign_flip_invariant(self):
        reference = np.array([1.0, 0.0, 0.0])
        same = geometry.normal_angle_degrees(reference, reference)
        flipped = geometry.normal_angle_degrees(reference, -reference)
        self.assertAlmostEqual(float(same), 0.0, places=8)
        self.assertAlmostEqual(float(flipped), 0.0, places=8)
        right = geometry.normal_angle_degrees(reference, [0.0, 1.0, 0.0])
        self.assertAlmostEqual(float(right), 90.0, places=8)
        diagonal = geometry.normal_angle_degrees([1.0, 0.0], [1.0, 1.0])
        self.assertAlmostEqual(float(diagonal), 45.0, places=8)

        angles = geometry.normal_angle_degrees(
            np.array([[1.0, 0.0], [1.0, 0.0]]),
            np.array([[1.0, 0.0], [-1.0, 0.0]]),
        )
        np.testing.assert_allclose(angles, [0.0, 0.0], atol=1e-8)
        with self.assertRaises(ValueError):
            geometry.normal_angle_degrees([0.0, 0.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            geometry.normal_angle_degrees([1.0, 0.0], [1.0, 0.0, 0.0])

    def test_principal_angles_and_subspace_overlap(self):
        basis_a = np.eye(4)[:, :2]
        basis_b = np.eye(4)[:, :2] @ np.array([[0.0, 1.0], [1.0, 0.0]])
        identical = geometry.principal_angles_degrees(basis_a, basis_b)
        np.testing.assert_allclose(identical, [0.0, 0.0], atol=1e-8)
        self.assertAlmostEqual(float(geometry.subspace_overlap(basis_a, basis_b)), 1.0)

        orthogonal = geometry.principal_angles_degrees(basis_a, np.eye(4)[:, 2:])
        np.testing.assert_allclose(orthogonal, [90.0, 90.0], atol=1e-8)
        self.assertAlmostEqual(
            float(geometry.subspace_overlap(basis_a, np.eye(4)[:, 2:])),
            0.0,
            places=8,
        )

        rotated = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        angles = geometry.principal_angles_degrees(basis_a, rotated)
        np.testing.assert_allclose(angles, [0.0, 90.0], atol=1e-8)
        self.assertAlmostEqual(float(geometry.subspace_overlap(basis_a, rotated)), 0.5)

        batched = geometry.principal_angles_degrees(
            np.stack([basis_a, basis_a]),
            np.stack([basis_b, np.eye(4)[:, 2:]]),
        )
        self.assertEqual(batched.shape, (2, 2))
        np.testing.assert_allclose(batched[0], [0.0, 0.0], atol=1e-8)
        np.testing.assert_allclose(batched[1], [90.0, 90.0], atol=1e-8)
        overlap = geometry.subspace_overlap(
            np.stack([basis_a, basis_a]),
            np.stack([basis_b, np.eye(4)[:, 2:]]),
        )
        np.testing.assert_allclose(overlap, [1.0, 0.0], atol=1e-8)

        with self.assertRaises(ValueError):
            geometry.principal_angles_degrees(
                np.array([[1.0, 1.0], [0.0, 0.0]]), basis_a[:2, :1]
            )

    def test_normal_space_angle_handles_codimension_one_and_higher(self):
        normal = np.array([[0.0], [0.0], [1.0]])
        self.assertAlmostEqual(
            float(geometry.normal_space_angle_degrees(normal, [0.0, 0.0, 1.0])),
            0.0,
            places=8,
        )
        self.assertAlmostEqual(
            float(geometry.normal_space_angle_degrees(normal, [0.0, 0.0, -1.0])),
            0.0,
            places=8,
        )
        self.assertAlmostEqual(
            float(geometry.normal_space_angle_degrees(normal, [0.0, 1.0, 0.0])),
            90.0,
            places=8,
        )

        plane_normal = np.eye(3)[:, 1:]
        inside = geometry.normal_space_angle_degrees(plane_normal, [0.0, 1.0, 0.0])
        self.assertAlmostEqual(float(inside), 0.0, places=8)
        outside = geometry.normal_space_angle_degrees(plane_normal, [1.0, 0.0, 0.0])
        self.assertAlmostEqual(float(outside), 90.0, places=8)

        batched_basis = np.stack([normal, normal])
        batched_angle = geometry.normal_space_angle_degrees(
            batched_basis,
            np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
        )
        np.testing.assert_allclose(batched_angle, [0.0, 90.0], atol=1e-8)


class ReliabilityAndMultiscaleTest(unittest.TestCase):
    def test_reliability_reasons_and_counts(self):
        report = geometry.assess_reliability(
            numerical_rank=[2, 1, 2, 2, 2],
            kth_distance=[0.1, 0.1, 5.0, 0.1, 0.1],
            ambient_dim=3,
            tangent_dim=2,
            direction_change_degrees=[5.0, 5.0, 5.0, 40.0, 5.0],
            max_kth_distance=2.0,
            max_direction_change_degrees=15.0,
        )
        self.assertEqual(
            list(report.reason),
            ["", "rank_deficient", "too_far", "unstable", ""],
        )
        self.assertEqual(list(report.reliable), [True, False, False, False, True])
        self.assertEqual(report.counts["ok"], 2)
        self.assertEqual(report.counts["rank_deficient"], 1)
        self.assertEqual(report.counts["too_far"], 1)
        self.assertEqual(report.counts["unstable"], 1)
        self.assertEqual(report.counts["no_normal_space"], 0)

        no_normal = geometry.assess_reliability(
            numerical_rank=[3, 3],
            kth_distance=[0.1, 0.1],
            ambient_dim=3,
            tangent_dim=3,
        )
        self.assertEqual(list(no_normal.reason), ["no_normal_space", "no_normal_space"])
        self.assertFalse(any(no_normal.reliable))

        with self.assertRaises(ValueError):
            geometry.assess_reliability(
                numerical_rank=[1],
                kth_distance=[0.1, 0.2],
                ambient_dim=3,
                tangent_dim=2,
            )

    @staticmethod
    def _sphere_sample(n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        z = rng.uniform(-1.0, 1.0, n)
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        theta = np.arccos(z)
        return np.stack(
            [
                np.sin(theta) * np.cos(phi),
                np.sin(theta) * np.sin(phi),
                np.cos(theta),
            ],
            axis=1,
        )

    def test_multiscale_geometry_excludes_self_and_is_sign_invariant(self):
        library = self._sphere_sample(200, seed=5)
        query_count = 6
        query_ids = np.arange(query_count)
        library_ids = np.arange(len(library))
        queries = library[:query_count]
        k_values = [8, 16]
        result = geometry.estimate_multiscale_geometry(
            library,
            queries,
            k_values,
            tangent_dim=2,
            library_ids=library_ids,
            query_ids=query_ids,
            exclude_self=True,
            true_normals=queries,
        )
        self.assertEqual(result.k_values, (8, 16))
        self.assertEqual(result.query_count, query_count)
        self.assertEqual(len(result.scales), 2)
        self.assertEqual(result.scale(8).k, 8)
        with self.assertRaises(KeyError):
            result.scale(7)

        for scale in result.scales:
            self.assertEqual(scale.neighbor_indices.shape, (query_count, scale.k))
            for row in range(query_count):
                self.assertNotIn(row, scale.neighbor_indices[row])
            self.assertEqual(scale.mean.shape, (query_count, 3))
            self.assertEqual(scale.tangent_basis.shape, (query_count, 3, 2))
            self.assertEqual(scale.normal_basis.shape, (query_count, 3, 1))
            self.assertEqual(scale.eigenvalues.shape, (query_count, 3))
            self.assertEqual(scale.numerical_rank.shape, (query_count,))
            self.assertLessEqual(int(scale.numerical_rank.max()), min(3, scale.k - 1))
            self.assertGreaterEqual(int(scale.numerical_rank.min()), 2)
            self.assertFalse(bool(np.any(scale.rank_deficient)))
            self.assertIsNotNone(scale.normal_angle_degrees)
            angles = scale.normal_angle_degrees
            self.assertEqual(angles.shape, (query_count,))
            self.assertTrue(np.all(np.isfinite(angles)))
            self.assertLess(float(angles.max()), 25.0)
            gram = np.einsum("mdr,mds->mrs", scale.tangent_basis, scale.tangent_basis)
            np.testing.assert_allclose(
                gram, np.broadcast_to(np.eye(2), gram.shape), atol=1e-10
            )

        self.assertEqual(result.tangent_cross_scale_degrees.shape, (query_count, 2, 2))
        np.testing.assert_allclose(
            result.tangent_cross_scale_degrees[:, 0, 0], 0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            result.tangent_cross_scale_degrees[:, 1, 1], 0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            result.tangent_cross_scale_degrees[:, 0, 1],
            result.tangent_cross_scale_degrees[:, 1, 0],
            atol=1e-12,
        )
        change = result.tangent_max_change_degrees()
        self.assertEqual(change.shape, (query_count, 2))
        self.assertLess(float(change.max()), 40.0)
        normal_change = result.normal_max_change_degrees()
        self.assertEqual(normal_change.shape, (query_count, 2))
        self.assertTrue(np.all(np.isfinite(normal_change)))

        flipped = geometry.estimate_multiscale_geometry(
            library,
            queries,
            k_values,
            tangent_dim=2,
            library_ids=library_ids,
            query_ids=query_ids,
            exclude_self=True,
            true_normals=-queries,
        )
        for scale_a, scale_b in zip(result.scales, flipped.scales):
            np.testing.assert_allclose(
                scale_a.normal_angle_degrees,
                scale_b.normal_angle_degrees,
                atol=1e-8,
            )
            np.testing.assert_allclose(
                scale_a.tangent_basis, scale_b.tangent_basis, atol=1e-12
            )

    def test_multiscale_reports_no_normal_space_without_crashing(self):
        library = self._sphere_sample(80, seed=9)
        queries = library[:4]
        result = geometry.estimate_multiscale_geometry(
            library,
            queries,
            [10],
            tangent_dim=3,
            query_library_indices=[0, 1, 2, 3],
            exclude_self=True,
            true_normals=queries,
        )
        scale = result.scales[0]
        self.assertEqual(scale.tangent_basis.shape, (4, 3, 3))
        self.assertEqual(scale.normal_basis.shape, (4, 3, 0))
        self.assertTrue(np.all(np.isnan(scale.normal_angle_degrees)))
        self.assertTrue(np.all(np.isnan(result.normal_cross_scale_degrees)))
        report = geometry.assess_reliability(
            scale.numerical_rank,
            scale.kth_distance,
            ambient_dim=3,
            tangent_dim=3,
        )
        self.assertEqual(set(report.reason), {"no_normal_space"})
        self.assertFalse(bool(np.any(report.reliable)))

    def test_projection_helpers_are_re_exported(self):
        tangent = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        vector = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(
            geometry.normal_project(vector, tangent),
            normal_project(vector, tangent),
        )
        np.testing.assert_allclose(
            geometry.tangent_project(vector, tangent),
            tangent_project(vector, tangent),
        )
        np.testing.assert_allclose(
            geometry.normal_projector_from_basis(tangent),
            np.diag([0.0, 0.0, 1.0]),
        )
