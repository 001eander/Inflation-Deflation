"""Unit tests for generic normal-space geometry estimation and denoising."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from image_generation.denoise import (
    DenoiseError,
    GeometryReference,
    check_f_vs_c_normal_projection,
    check_normal_update_tangent,
    estimate_generation_geometry,
    load_geometry_reference,
    local_pca_projection_denoise,
    make_neighborhood_id,
    normal_score_denoise,
    summarize_reasons,
)
from image_generation.flows import FlowError, flow_score, load_codec_artifacts
from image_generation.realnvp import RealNVP
from image_generation.sampling import (
    normal_score_step,
    pca_projection_step,
    sample_images,
    sample_normal_score,
    sample_pca_projection,
)
from tests.image_generation._f_fixture import (
    codec_binding,
    planar_latents,
    write_geometry_run,
)
from tests.image_generation._helpers import write_fake_codec_artifacts


class DenoiseGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.codec_dir = cls.tmp / "codec"
        write_fake_codec_artifacts(
            cls.codec_dir, dataset="mnist", dim=4, seed=0, n_train=40, n_val=6, n_test=6
        )
        cls.binding = codec_binding(cls.codec_dir, dataset="mnist", dim=4)
        cls.geometry_dir, cls.geometry_id, cls.bank = write_geometry_run(
            cls.tmp / "outputs",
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

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_load_geometry_reference_verifies_train_only_bank(self) -> None:
        reference = load_geometry_reference(
            self.geometry_dir,
            codec_dir=self.codec_dir,
            dataset="mnist",
            latent_dim=4,
        )
        self.assertIsInstance(reference, GeometryReference)
        self.assertEqual(reference.geometry_id, self.geometry_id)
        self.assertEqual(reference.status, "ok")
        self.assertFalse(reference.not_evaluable)
        self.assertTrue(reference.evaluable)
        self.assertEqual(reference.tangent_dim, 2)
        self.assertEqual(reference.ambient_dim, 4)
        self.assertEqual(reference.normal_dim, 2)
        self.assertEqual(reference.reference_k, 12)
        self.assertEqual(reference.k_values, (6, 12))
        self.assertAlmostEqual(reference.max_kth_distance, 5.0)
        self.assertAlmostEqual(reference.max_direction_change_degrees, 30.0)
        self.assertTrue(reference.library_verification["ok"])
        self.assertEqual(reference.library_verification["val_overlap"], 0)
        self.assertEqual(reference.library_verification["test_overlap"], 0)
        self.assertTrue(reference.library_verification["bank_ids_subset_of_train"])
        self.assertIsNotNone(reference.bank)
        np.testing.assert_array_equal(reference.bank.ids, self.bank.ids)
        self.assertEqual(
            make_neighborhood_id(self.geometry_id, 12),
            f"nb_{self.geometry_id}_refk12",
        )
        self.assertNotEqual(
            make_neighborhood_id(self.geometry_id, 12),
            make_neighborhood_id(self.geometry_id, 6),
        )

    def test_geometry_reference_rejects_leaked_val_id_and_bad_binding(self) -> None:
        binding = codec_binding(self.codec_dir, dataset="mnist", dim=4)
        train_ids = binding["train_ids"]
        val_ids = np.load(self.codec_dir / "val_ids.npy", allow_pickle=False)
        bad_ids = np.concatenate([train_ids[:10], val_ids[:1]])
        bad_latents = planar_latents(len(bad_ids), 4, seed=1)
        bad_dir, _, _ = write_geometry_run(
            self.tmp / "leak_outputs",
            self.codec_dir,
            dataset="mnist",
            dim=4,
            seed=0,
            tangent_dim=2,
            k_values=(6, 12),
            reference_k=12,
            bank_latents=bad_latents,
            bank_ids=bad_ids,
        )
        with self.assertRaises(DenoiseError) as raised:
            load_geometry_reference(bad_dir, codec_dir=self.codec_dir)
        self.assertIn("training-only", str(raised.exception).lower())

        with self.assertRaises(DenoiseError) as raised:
            load_geometry_reference(
                self.geometry_dir,
                codec_dir=self.codec_dir,
                expected_codec_id="some-other-codec",
            )
        self.assertIn("codec_id", str(raised.exception))

    def test_estimate_geometry_reliable_plane_queries(self) -> None:
        reference = load_geometry_reference(self.geometry_dir, codec_dir=self.codec_dir)
        rng = np.random.default_rng(11)
        queries = np.zeros((5, 4), dtype=np.float64)
        queries[:, :2] = 0.45 * rng.normal(size=(5, 2))
        result = estimate_generation_geometry(queries, reference)
        self.assertTrue(result.evaluable)
        self.assertFalse(result.not_evaluable)
        self.assertEqual(result.query_count, 5)
        self.assertEqual(result.tangent_dim, 2)
        self.assertEqual(result.normal_dim, 2)
        self.assertEqual(
            result.neighborhood_id, make_neighborhood_id(self.geometry_id, 12)
        )
        self.assertEqual(result.mean.shape, (5, 4))
        self.assertEqual(result.tangent_basis.shape, (5, 4, 2))
        self.assertEqual(result.normal_basis.shape, (5, 4, 2))
        self.assertEqual(result.neighbor_ids.shape, (5, 12))
        self.assertEqual(result.neighbor_distances.shape, (5, 12))
        self.assertTrue(np.all(result.reliable))
        self.assertTrue(np.all(result.reason == ""))
        self.assertEqual(result.counts["ok"], 5)
        self.assertEqual(result.unreliable_count, 0)
        self.assertAlmostEqual(result.reliable_fraction, 1.0)
        self.assertTrue(np.all(np.isfinite(result.kth_distance)))
        self.assertTrue(np.all(result.numerical_rank == 2))
        self.assertTrue(np.all(result.direction_change_degrees < 1e-3))
        # The plane spanned by coordinates 0 and 1 is the tangent space.
        for row in range(5):
            basis = result.tangent_basis[row]
            self.assertTrue(np.allclose(basis.T @ basis, np.eye(2), atol=1e-8))
            np.testing.assert_allclose(basis[2:, :], 0.0, atol=1e-7)
            self.assertTrue(
                set(result.neighbor_ids[row].tolist()) <= set(self.bank.ids.tolist())
            )
        for key in ("retrieval_s", "local_pca_s", "geometry_s"):
            self.assertIn(key, result.timings)
            self.assertGreaterEqual(result.timings[key], 0.0)
        summary = result.summary()
        self.assertEqual(summary["counts"]["ok"], 5)
        self.assertEqual(sum(summary["fractions"].values()), 1.0)
        self.assertEqual(summary["total"], 5)

    def _extra_geometry(self, name: str, **kwargs):
        params = {
            "dataset": "mnist",
            "dim": 4,
            "seed": 0,
            "k_values": (6,),
            "reference_k": 6,
            "max_kth_distance": 100.0,
            "max_direction_change_degrees": 180.0,
        }
        params.update(kwargs)
        return write_geometry_run(self.tmp / name, self.codec_dir, **params)

    def test_unreliable_reasons_and_not_evaluable_are_classified(self) -> None:
        reference = load_geometry_reference(self.geometry_dir, codec_dir=self.codec_dir)
        # Reliable planar query far from the bank and one well inside.
        queries = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [20.0, 20.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        result = estimate_generation_geometry(queries, reference)
        self.assertTrue(bool(result.reliable[0]))
        self.assertEqual(str(result.reason[0]), "")
        self.assertFalse(bool(result.reliable[1]))
        self.assertEqual(str(result.reason[1]), "too_far")
        self.assertEqual(result.counts["ok"], 1)
        self.assertEqual(result.counts["too_far"], 1)
        self.assertEqual(result.total, 2)
        self.assertEqual(result.unreliable_count, 1)
        self.assertAlmostEqual(result.unreliable_fraction, 0.5)
        self.assertAlmostEqual(sum(result.fractions.values()), 1.0)
        self.assertEqual(result.summary()["reasons"], ["", "too_far"])

        # Rank-deficient neighborhood: duplicate coordinates with unique IDs.
        train_ids = self.binding["train_ids"]
        plane = planar_latents(20, 4, seed=4)
        duplicates = np.tile(
            np.array([[10.0, 10.0, 0.0, 0.0]], dtype=np.float32), (8, 1)
        )
        rank_latents = np.concatenate([plane, duplicates], axis=0)
        rank_ids = train_ids[: len(rank_latents)]
        rank_dir, _, _ = self._extra_geometry(
            "rank_outputs",
            tangent_dim=2,
            bank_latents=rank_latents,
            bank_ids=rank_ids,
        )
        rank_ref = load_geometry_reference(rank_dir, codec_dir=self.codec_dir)
        rank_result = estimate_generation_geometry(
            np.array([[10.0, 10.0, 0.0, 0.0]]), rank_ref
        )
        self.assertFalse(bool(rank_result.reliable[0]))
        self.assertEqual(str(rank_result.reason[0]), "rank_deficient")
        self.assertEqual(rank_result.counts["rank_deficient"], 1)
        self.assertEqual(int(rank_result.numerical_rank[0]), 0)

        # Unstable cross-scale tangent/normal direction.
        x_axis = np.zeros((8, 4), dtype=np.float32)
        x_axis[:, 0] = np.linspace(-0.08, 0.08, 8, dtype=np.float32)
        y_axis = np.zeros((8, 4), dtype=np.float32)
        y_axis[:, 1] = np.linspace(1.0, 3.0, 8, dtype=np.float32)
        far = np.zeros((14, 4), dtype=np.float32)
        far[:, 0] = np.linspace(100.0, 113.0, 14, dtype=np.float32)
        far[:, 1] = 100.0
        unstable_latents = np.concatenate([x_axis, y_axis, far], axis=0)
        unstable_dir, _, _ = self._extra_geometry(
            "unstable_outputs",
            tangent_dim=1,
            k_values=(4, 12),
            reference_k=4,
            max_direction_change_degrees=5.0,
            bank_latents=unstable_latents,
            bank_ids=train_ids[: len(unstable_latents)],
        )
        unstable_ref = load_geometry_reference(unstable_dir, codec_dir=self.codec_dir)
        unstable_result = estimate_generation_geometry(
            np.array([[0.0, 0.0, 0.0, 0.0]]), unstable_ref
        )
        self.assertFalse(bool(unstable_result.reliable[0]))
        self.assertEqual(str(unstable_result.reason[0]), "unstable")
        self.assertEqual(unstable_result.counts["unstable"], 1)
        self.assertGreater(float(unstable_result.direction_change_degrees[0]), 5.0)

        # not_evaluable geometry -> every sample is no_normal_space fallback.
        noeval_dir, _, _ = self._extra_geometry(
            "noeval_outputs",
            tangent_dim=4,
            status="not_evaluable",
            reason="intrinsic dimension equals ambient dimension",
        )
        noeval_ref = load_geometry_reference(noeval_dir, codec_dir=self.codec_dir)
        self.assertTrue(noeval_ref.not_evaluable)
        self.assertFalse(noeval_ref.evaluable)
        noeval = estimate_generation_geometry(
            np.zeros((3, 4), dtype=np.float64), noeval_ref
        )
        self.assertFalse(noeval.evaluable)
        self.assertTrue(noeval.not_evaluable)
        self.assertEqual(noeval.geometry_status, "not_evaluable")
        self.assertEqual(
            noeval.geometry_reason, "intrinsic dimension equals ambient dimension"
        )
        self.assertTrue(np.all(~noeval.reliable))
        self.assertTrue(np.all(noeval.reason == "no_normal_space"))
        self.assertEqual(noeval.counts["no_normal_space"], 3)
        self.assertEqual(noeval.reliable_count, 0)
        self.assertAlmostEqual(noeval.unreliable_fraction, 1.0)
        self.assertEqual(noeval.neighbor_ids.shape, (3, 0))
        self.assertEqual(noeval.summary()["reasons"], ["no_normal_space"] * 3)

    def test_normal_score_update_formula_fallback_alpha_zero_and_checks(self) -> None:
        reference = load_geometry_reference(self.geometry_dir, codec_dir=self.codec_dir)
        rng = np.random.default_rng(5)
        raw = rng.normal(size=(6, 4)).astype(np.float32)
        raw[0, :2] *= 0.3
        raw.astype(np.float64)
        # Make the last sample intentionally far to exercise fallback.
        raw[-1] = np.array([50.0, 50.0, 0.0, 0.0], dtype=np.float32)
        geometry_result = estimate_generation_geometry(raw, reference)
        reliable = geometry_result.reliable.copy()
        self.assertTrue(np.all(reliable[:-1]))
        self.assertFalse(bool(reliable[-1]))
        score = rng.normal(size=(6, 4)).astype(np.float32)
        sigma2 = 0.02

        # alpha=0 exactly reproduces input including fallback samples.
        zero = normal_score_denoise(
            raw, score, geometry_result, sigma2_dir=sigma2, alpha=0.0
        )
        self.assertTrue(np.array_equal(zero.y, raw))
        self.assertTrue(np.all(zero.update == 0.0))
        self.assertEqual(zero.total, 6)
        self.assertEqual(zero.unreliable_count, 1)
        self.assertTrue(zero.fallback_kept)
        self.assertEqual(zero.counts["too_far"], 1)

        result = normal_score_denoise(
            raw, score, geometry_result, sigma2_dir=sigma2, alpha=0.5
        )
        self.assertEqual(result.total, 6)
        self.assertEqual(result.reliable_count, 5)
        self.assertEqual(result.unreliable_count, 1)
        self.assertEqual(result.counts["ok"], 5)
        self.assertEqual(result.counts["too_far"], 1)
        self.assertAlmostEqual(sum(result.fractions.values()), 1.0)
        self.assertTrue(result.fallback_kept)
        np.testing.assert_array_equal(result.y[-1], raw[-1])
        # Independent formula using explicit projection y + alpha*sigma2*P_N score.
        for row in range(5):
            basis = geometry_result.tangent_basis[row]
            projected = score[row] - basis @ (basis.T @ score[row])
            expected = raw[row].astype(np.float64) + 0.5 * sigma2 * projected
            np.testing.assert_allclose(result.y[row], expected, rtol=0.0, atol=2e-6)
        np.testing.assert_allclose(
            result.projected_score[:-1],
            np.stack(
                [
                    score[row]
                    - geometry_result.tangent_basis[row]
                    @ (geometry_result.tangent_basis[row].T @ score[row])
                    for row in range(5)
                ]
            ),
            rtol=0.0,
            atol=2e-6,
        )
        np.testing.assert_array_equal(result.projected_score[-1], np.zeros(4))

        tangent_check = check_normal_update_tangent(
            raw, result.y, geometry_result.tangent_basis, reliable, atol=1e-5
        )
        self.assertTrue(tangent_check["ok"], msg=str(tangent_check))
        self.assertEqual(tangent_check["checked_count"], 5)
        self.assertEqual(tangent_check["skipped_count"], 1)
        tampered = result.y.copy()
        tampered[0] += 0.1 * geometry_result.tangent_basis[0, :, 0]
        bad_check = check_normal_update_tangent(
            raw, tampered, geometry_result.tangent_basis, reliable, atol=1e-5
        )
        self.assertFalse(bad_check["ok"])
        self.assertGreater(bad_check["max_tangent_component"], 1e-3)

        # C is the full Tweedie update; F(alpha=1) differs only by tangent part.
        y_c = raw.astype(np.float64) + sigma2 * score.astype(np.float64)
        y_f = normal_score_denoise(
            raw, score, geometry_result, sigma2_dir=sigma2, alpha=1.0
        )
        fc = check_f_vs_c_normal_projection(
            raw, y_c, y_f.y, geometry_result.tangent_basis, reliable, atol=1e-5
        )
        self.assertTrue(fc["ok"], msg=str(fc))
        self.assertEqual(fc["checked_count"], 5)
        self.assertEqual(fc["skipped_count"], 1)
        tampered_f = y_f.y.astype(np.float64).copy()
        # Add a normal-space residual to a reliable F sample: should fail.
        normal_direction = geometry_result.normal_basis[0, :, 0]
        tampered_f[0] += 0.05 * normal_direction
        bad_fc = check_f_vs_c_normal_projection(
            raw, y_c, tampered_f, geometry_result.tangent_basis, reliable
        )
        self.assertFalse(bad_fc["ok"])
        self.assertGreater(bad_fc["max_error_norm"], 1e-3)

    def test_local_pca_projection_formula_fallback_and_alpha_zero_fallback(
        self,
    ) -> None:
        reference = load_geometry_reference(self.geometry_dir, codec_dir=self.codec_dir)
        raw = np.zeros((4, 4), dtype=np.float32)
        raw[:, :2] = np.array(
            [[0.1, 0.2], [0.2, -0.1], [-0.2, 0.3], [0.05, -0.05]],
            dtype=np.float32,
        )
        raw[-1] = np.array([50.0, 50.0, 0.0, 0.0], dtype=np.float32)
        geometry_result = estimate_generation_geometry(raw, reference)
        result = local_pca_projection_denoise(raw, geometry_result)
        self.assertEqual(result.method, "local_pca_projection")
        self.assertEqual(result.alpha, 1.0)
        self.assertIsNone(result.score)
        self.assertIsNone(result.sigma2_dir)
        self.assertEqual(result.total, 4)
        self.assertEqual(result.counts["ok"], 3)
        self.assertEqual(result.counts["too_far"], 1)
        np.testing.assert_array_equal(result.y[-1], raw[-1])
        for row in range(3):
            mean = geometry_result.mean[row]
            basis = geometry_result.tangent_basis[row]
            centered = raw[row].astype(np.float64) - mean
            expected = mean + basis @ (basis.T @ centered)
            np.testing.assert_allclose(result.y[row], expected, rtol=0.0, atol=2e-6)
        # no_normal_space geometry keeps every sample unchanged.
        noeval_dir, _, _ = self._extra_geometry(
            "pca_noeval_outputs",
            tangent_dim=4,
            status="not_evaluable",
            reason="no normal space",
        )
        noeval_ref = load_geometry_reference(noeval_dir, codec_dir=self.codec_dir)
        noeval_geom = estimate_generation_geometry(raw, noeval_ref)
        pca_fallback = local_pca_projection_denoise(raw, noeval_geom)
        self.assertTrue(np.array_equal(pca_fallback.y, raw))
        self.assertEqual(pca_fallback.unreliable_count, 4)
        self.assertEqual(pca_fallback.counts["no_normal_space"], 4)
        self.assertTrue(pca_fallback.fallback_kept)

    def test_nonfinite_and_invalid_inputs_fail_with_context(self) -> None:
        reference = load_geometry_reference(self.geometry_dir, codec_dir=self.codec_dir)
        raw = np.zeros((2, 4), dtype=np.float32)
        geometry_result = estimate_generation_geometry(raw, reference)
        score = np.zeros((2, 4), dtype=np.float32)
        with self.assertRaises(DenoiseError) as raised:
            normal_score_denoise(
                raw, score, geometry_result, sigma2_dir=1.0, context="unit bad alpha"
            ) if False else normal_score_denoise(
                raw,
                score,
                geometry_result,
                sigma2_dir=1.0,
                alpha=float("nan"),
                context="unit bad alpha",
            )
        self.assertIn("unit bad alpha", str(raised.exception))
        with self.assertRaises(DenoiseError):
            normal_score_denoise(raw, score, geometry_result, sigma2_dir=-1.0)
        bad_score = score.copy()
        bad_score[0, 0] = float("nan")
        with self.assertRaises(DenoiseError) as raised:
            normal_score_denoise(
                raw, bad_score, geometry_result, sigma2_dir=1.0, context="bad score"
            )
        self.assertIn("score", str(raised.exception))
        self.assertIn("bad score", str(raised.exception))
        bad_raw = raw.copy()
        bad_raw[0, 1] = float("inf")
        with self.assertRaises(DenoiseError):
            local_pca_projection_denoise(bad_raw, geometry_result)
        bad_geom = copy.deepcopy(geometry_result)
        bad_geom.mean[0, 0] = float("nan")
        with self.assertRaises(DenoiseError) as raised:
            normal_score_denoise(
                raw, score, bad_geom, sigma2_dir=1.0, context="bad geom"
            )
        self.assertIn("mean", str(raised.exception))
        with self.assertRaises(DenoiseError):
            normal_score_denoise(raw[:, :3], score, geometry_result, sigma2_dir=1.0)
        with self.assertRaises(DenoiseError):
            local_pca_projection_denoise(raw, bad_geom, context="bad pca geometry")
        with self.assertRaises(DenoiseError):
            load_geometry_reference(
                self.tmp / "missing_geometry_dir", codec_dir=self.codec_dir
            )

    def test_summarize_reasons_counts_all_fallbacks(self) -> None:
        summary = summarize_reasons(
            ["", "too_far", "too_far", "unstable", "no_normal_space", "rank_deficient"]
        )
        self.assertEqual(summary["total"], 6)
        self.assertEqual(summary["reliable_count"], 1)
        self.assertEqual(summary["unreliable_count"], 5)
        self.assertAlmostEqual(summary["reliable_fraction"], 1 / 6)
        self.assertEqual(summary["counts"]["too_far"], 2)
        self.assertEqual(summary["counts"]["rank_deficient"], 1)
        self.assertEqual(summary["counts"]["unstable"], 1)
        self.assertEqual(summary["counts"]["no_normal_space"], 1)
        self.assertEqual(summary["counts"]["ok"], 1)
        self.assertAlmostEqual(sum(summary["fractions"].values()), 1.0)
        empty = summarize_reasons([])
        self.assertEqual(empty["total"], 0)
        self.assertEqual(empty["reliable_fraction"], 0.0)
        self.assertEqual(empty["unreliable_fraction"], 0.0)


class GeometricSamplingLibraryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.codec_dir = cls.tmp / "codec"
        write_fake_codec_artifacts(
            cls.codec_dir, dataset="mnist", dim=4, seed=0, n_train=40, n_val=6, n_test=6
        )
        cls.codec_artifacts = load_codec_artifacts(
            cls.codec_dir, device="cpu", expected_dim=4, expected_dataset="mnist"
        )
        geometry_dir, _, _ = write_geometry_run(
            cls.tmp / "outputs",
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
        cls.reference = load_geometry_reference(geometry_dir, codec_dir=cls.codec_dir)
        cls.model = RealNVP(dim=4, n_layers=2, hidden_dim=8, seed=3)
        cls.model.eval()
        rng = np.random.default_rng(13)
        cls.raw_y = rng.normal(size=(4, 4)).astype(np.float32)
        cls.raw_y[-1] = np.array([40.0, 40.0, 0.0, 0.0], dtype=np.float32)
        cls.geometry = estimate_generation_geometry(cls.raw_y, cls.reference)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_normal_score_step_and_sample_reuse_score_and_decode(self) -> None:
        score = flow_score(self.model, self.raw_y, batch_size=2)
        step = normal_score_step(
            self.model,
            self.raw_y,
            self.geometry,
            sigma2_dir=0.01,
            alpha=0.25,
            score=score,
            context="unit step",
        )
        np.testing.assert_array_equal(step.raw_y, self.raw_y)
        np.testing.assert_allclose(step.score, score, rtol=0.0, atol=1e-6)
        expected = normal_score_denoise(
            self.raw_y, score, self.geometry, sigma2_dir=0.01, alpha=0.25
        )
        np.testing.assert_allclose(step.y, expected.y, rtol=0.0, atol=1e-6)
        self.assertEqual(step.denoise.total, 4)
        self.assertEqual(step.denoise.unreliable_count, 1)
        self.assertEqual(step.timings["score_s"], 0.0)
        self.assertEqual(step.timings["gradient_s"], 0.0)
        for key in ("update_s", "retrieval_s", "local_pca_s", "geometry_s"):
            self.assertIn(key, step.timings)
            self.assertGreaterEqual(step.timings[key], 0.0)

        # Computing the score on demand records gradient time and matches.
        step_auto = normal_score_step(
            self.model,
            self.raw_y,
            self.geometry,
            sigma2_dir=0.01,
            alpha=0.25,
            batch_size=2,
            context="unit step auto",
        )
        np.testing.assert_allclose(step_auto.score, score, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(step_auto.y, step.y, rtol=0.0, atol=1e-6)
        self.assertGreaterEqual(step_auto.timings["score_s"], 0.0)
        self.assertEqual(step_auto.timings["gradient_s"], step_auto.timings["score_s"])

        sampled = sample_normal_score(
            self.model,
            self.codec_artifacts.codec,
            self.codec_artifacts.normalization,
            self.raw_y,
            self.geometry,
            sigma2_dir=0.01,
            alpha=0.25,
            score=score,
            batch_size=2,
            context="unit sample normal",
        )
        np.testing.assert_allclose(sampled.y, step.y, rtol=0.0, atol=1e-6)
        self.assertEqual(sampled.denoise.method, "normal_score")
        self.assertIs(sampled.geometry, self.geometry)
        self.assertEqual(sampled.alpha, 0.25)
        self.assertEqual(sampled.score.shape, self.raw_y.shape)
        self.assertEqual(sampled.images.shape, (4, 1, 28, 28))
        self.assertTrue(np.all(np.isfinite(sampled.images)))
        restored = self.codec_artifacts.normalization.denormalize(sampled.y)
        np.testing.assert_allclose(
            sampled.restored_latents, restored, rtol=0.0, atol=1e-5
        )
        expected_images = self.codec_artifacts.codec.decode(restored)
        np.testing.assert_allclose(sampled.images, expected_images, rtol=0.0, atol=1e-5)
        for key in (
            "inverse_s",
            "score_s",
            "gradient_s",
            "update_s",
            "denormalize_s",
            "decode_s",
            "retrieval_s",
            "local_pca_s",
            "geometry_s",
        ):
            self.assertIn(key, sampled.timings)
            self.assertGreaterEqual(sampled.timings[key], 0.0)
        self.assertEqual(sampled.timings["inverse_s"], 0.0)

        # alpha=0 must exactly reproduce direct decoding of raw_y.
        direct = sample_images(
            self.model,
            self.codec_artifacts.codec,
            self.codec_artifacts.normalization,
            raw_y=self.raw_y,
            batch_size=2,
            context="unit direct",
        )
        zero = sample_normal_score(
            self.model,
            self.codec_artifacts.codec,
            self.codec_artifacts.normalization,
            self.raw_y,
            self.geometry,
            sigma2_dir=0.01,
            alpha=0.0,
            score=score,
            batch_size=2,
            context="unit sample zero",
        )
        np.testing.assert_array_equal(zero.y, self.raw_y)
        np.testing.assert_array_equal(zero.images, direct.images)

        with self.assertRaises(FlowError):
            normal_score_step(
                self.model,
                self.raw_y,
                self.geometry,
                sigma2_dir=-1.0,
            )
        bad_score = score.copy()
        bad_score[0, 0] = float("nan")
        with self.assertRaises(FlowError) as raised:
            normal_score_step(
                self.model,
                self.raw_y,
                self.geometry,
                sigma2_dir=0.01,
                score=bad_score,
                context="bad score step",
            )
        self.assertIn("bad score step", str(raised.exception))
        with self.assertRaises(FlowError):
            sample_normal_score(
                self.model,
                self.codec_artifacts.codec,
                self.codec_artifacts.normalization,
                self.raw_y,
                self.geometry,
                sigma2_dir=0.01,
                score=bad_score,
            )

    def test_pca_projection_step_and_sample(self) -> None:
        step = pca_projection_step(self.raw_y, self.geometry, context="unit pca")
        expected = local_pca_projection_denoise(self.raw_y, self.geometry)
        np.testing.assert_allclose(step.y, expected.y, rtol=0.0, atol=1e-6)
        np.testing.assert_array_equal(step.raw_y, self.raw_y)
        np.testing.assert_array_equal(step.y[-1], self.raw_y[-1])
        self.assertEqual(step.denoise.method, "local_pca_projection")
        self.assertEqual(step.denoise.total, 4)
        self.assertEqual(step.denoise.unreliable_count, 1)
        self.assertEqual(step.timings["score_s"], 0.0)
        for key in ("update_s", "retrieval_s", "local_pca_s", "geometry_s"):
            self.assertIn(key, step.timings)

        sampled = sample_pca_projection(
            self.model,
            self.codec_artifacts.codec,
            self.codec_artifacts.normalization,
            self.raw_y,
            self.geometry,
            batch_size=2,
            context="unit sample pca",
        )
        np.testing.assert_allclose(sampled.y, step.y, rtol=0.0, atol=1e-6)
        self.assertEqual(sampled.alpha, 1.0)
        self.assertIsNone(sampled.score)
        self.assertEqual(sampled.images.shape, (4, 1, 28, 28))
        self.assertTrue(np.all(np.isfinite(sampled.images)))
        for key in (
            "inverse_s",
            "score_s",
            "gradient_s",
            "update_s",
            "denormalize_s",
            "decode_s",
            "retrieval_s",
            "local_pca_s",
            "geometry_s",
        ):
            self.assertIn(key, sampled.timings)
            self.assertGreaterEqual(sampled.timings[key], 0.0)
        self.assertEqual(sampled.timings["inverse_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
