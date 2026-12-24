"""Unit and CLI tests for ticket #18: normal inflation training (D) and denoising (E)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from image_generation.artifacts import verify_run
from image_generation.denoise import (
    estimate_generation_geometry,
    load_geometry_reference,
)
from image_generation.flows import (
    FlowError,
    default_flow_id,
    inflate_nid_latents,
    make_iid_noise,
    normalize_match_mode,
    resolve_nid_variance,
    train_flow,
)
from image_generation.updates import (
    empirical_mean_squared_perturbation,
    expected_mean_squared_perturbation,
    matched_energy_variance,
    normal_project,
    tangent_project,
)
from tests.image_generation._f_fixture import write_geometry_run
from tests.image_generation._helpers import run_main, write_fake_codec_artifacts


def planar_basis(n: int, dim: int = 4, tangent_dim: int = 2) -> np.ndarray:
    basis = np.zeros((n, dim, tangent_dim), dtype=np.float32)
    for i in range(tangent_dim):
        basis[:, i, i] = 1.0
    return basis


class NidMathTest(unittest.TestCase):
    def test_default_flow_id_nid_and_zero_variance_alias(self) -> None:
        self.assertEqual(
            default_flow_id("mnist", 32, 0, inflation="nid", sig2=1e-2),
            "flow_D_mnist_D32_seed0_nid_sig2_0.01",
        )
        self.assertEqual(
            default_flow_id("cifar-10", 128, 2, inflation="nid", sig2=1e-4),
            "flow_D_cifar10_D128_seed2_nid_sig2_0.0001",
        )
        self.assertEqual(
            default_flow_id("mnist", 32, 0, inflation="nid", sig2=0.0),
            "flow_A_mnist_D32_seed0",
        )
        for bad in (None, -1e-3, float("nan"), float("inf")):
            with self.assertRaises(FlowError):
                default_flow_id("mnist", 32, 0, inflation="nid", sig2=bad)

    def test_match_mode_and_variance_resolution(self) -> None:
        self.assertEqual(normalize_match_mode(None), "matched_energy")
        self.assertEqual(normalize_match_mode("matched_energy"), "matched_energy")
        self.assertEqual(normalize_match_mode("matched_variance"), "matched_variance")
        self.assertEqual(normalize_match_mode("matched_var"), "matched_variance")
        with self.assertRaises(FlowError):
            normalize_match_mode("bogus")
        dim, d, sig2 = 8, 2, 0.01
        self.assertAlmostEqual(
            resolve_nid_variance(sig2, dim, d, "matched_energy"),
            matched_energy_variance(sig2, dim, d),
        )
        self.assertAlmostEqual(
            resolve_nid_variance(sig2, dim, d, "matched_variance"), sig2
        )
        self.assertAlmostEqual(
            resolve_nid_variance(sig2, dim, d, "matched_energy"),
            dim * sig2 / (dim - d),
        )
        with self.assertRaises(FlowError):
            resolve_nid_variance(sig2, dim, dim, "matched_energy")
        with self.assertRaises(FlowError):
            resolve_nid_variance(sig2, dim, dim + 1, "matched_variance")
        with self.assertRaises(FlowError):
            resolve_nid_variance(-1.0, dim, d, "matched_energy")
        with self.assertRaises(FlowError):
            resolve_nid_variance(float("nan"), dim, d, "matched_energy")

    def test_inflate_nid_latents_formula_tangent_zero_and_measured_energy(self) -> None:
        rng = np.random.default_rng(0)
        n, dim, d, sig2 = 4096, 4, 2, 0.03
        latents = rng.normal(size=(n, dim)).astype(np.float32)
        basis = planar_basis(n, dim, d)
        seed = 11
        inflated = inflate_nid_latents(
            latents, basis, sig2=sig2, noise_seed=seed, context="unit nid"
        )
        self.assertEqual(inflated.shape, latents.shape)
        self.assertEqual(inflated.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(inflated)))
        # Deterministic and exactly matches z + sqrt(sig2) * P_N(z) eps.
        repeat = inflate_nid_latents(
            latents, basis, sig2=sig2, noise_seed=seed, context="unit nid repeat"
        )
        np.testing.assert_array_equal(inflated, repeat)
        eps = make_iid_noise(n, dim, noise_seed=seed).astype(np.float64)
        projected = normal_project(eps, basis.astype(np.float64))
        expected = latents.astype(np.float64) + np.sqrt(sig2) * projected
        np.testing.assert_allclose(inflated, expected.astype(np.float32), atol=1e-6)
        perturbation = inflated.astype(np.float64) - latents.astype(np.float64)
        tangent = tangent_project(perturbation, basis.astype(np.float64))
        self.assertLess(float(np.max(np.abs(tangent))), 1e-5)
        self.assertLess(
            float(np.mean(np.sum(tangent**2, axis=1))),
            1e-10,
        )
        empirical = empirical_mean_squared_perturbation(perturbation)
        expected_energy = expected_mean_squared_perturbation(dim, d, sig2, "nid")
        self.assertAlmostEqual(expected_energy, (dim - d) * sig2)
        self.assertLess(abs(empirical - expected_energy) / expected_energy, 0.08)
        directional = empirical / (dim - d)
        self.assertLess(abs(directional - sig2) / sig2, 0.08)
        zero = inflate_nid_latents(latents, basis, sig2=0.0, noise_seed=seed)
        np.testing.assert_array_equal(zero, latents)
        bad = latents.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(FlowError):
            inflate_nid_latents(bad, basis, sig2=sig2, noise_seed=seed)
        bad_basis = basis.copy()
        bad_basis[0, 0, 0] = np.nan
        with self.assertRaises(FlowError):
            inflate_nid_latents(latents, bad_basis, sig2=sig2, noise_seed=seed)
        full_basis = np.eye(dim, dtype=np.float32)[None, :, :].repeat(n, axis=0)
        with self.assertRaises(FlowError):
            inflate_nid_latents(latents, full_basis, sig2=sig2, noise_seed=seed)
        with self.assertRaises(FlowError):
            inflate_nid_latents(latents, basis[:5], sig2=sig2, noise_seed=seed)


class NidTrainFlowTest(unittest.TestCase):
    def _data(self, n_train: int = 256, n_val: int = 32, dim: int = 4, seed: int = 0):
        rng = np.random.default_rng(seed)
        train = rng.normal(size=(n_train, dim)).astype(np.float32)
        val = rng.normal(size=(n_val, dim)).astype(np.float32)
        return train, val

    def test_train_flow_nid_matched_energy_and_variance_metadata(self) -> None:
        train, val = self._data()
        dim, d, sig2_ref = 4, 2, 0.02
        train_basis = planar_basis(len(train), dim, d)
        val_basis = planar_basis(len(val), dim, d)
        base = {
            "dim": dim,
            "epochs": 1,
            "max_steps": 1,
            "batch_size": 4,
            "hidden_dim": 8,
            "n_layers": 2,
            "learning_rate": 0.01,
            "device": "cpu",
            "seed": 0,
            "noise_seed": 5,
            "flow_id": "unit_nid_flow",
            "metadata": {"dataset": "mnist", "D": dim, "flow_id": "unit_nid_flow"},
        }
        energy = train_flow(
            train,
            val,
            inflation="nid",
            sig2=sig2_ref,
            match_mode="matched_energy",
            intrinsic_dim=d,
            train_tangent_basis=train_basis,
            val_tangent_basis=val_basis,
            geometry_id="geo_unit",
            **base,
        )
        meta = energy.metadata
        self.assertEqual(meta["inflation"], "nid")
        self.assertEqual(meta["group"], "D")
        self.assertEqual(meta["match_mode"], "matched_energy")
        self.assertEqual(meta["intrinsic_dim"], d)
        self.assertEqual(meta["d_used"], d)
        self.assertEqual(meta["normal_dim"], dim - d)
        self.assertAlmostEqual(meta["sig2_ref"], sig2_ref)
        expected_nid = matched_energy_variance(sig2_ref, dim, d)
        self.assertAlmostEqual(meta["sig2_actual"], expected_nid)
        self.assertAlmostEqual(meta["actual_directional_variance"], expected_nid)
        expected_energy = expected_mean_squared_perturbation(
            dim, d, expected_nid, "nid"
        )
        self.assertAlmostEqual(
            meta["expected_mean_squared_perturbation"], expected_energy
        )
        self.assertAlmostEqual(expected_energy, dim * sig2_ref)
        self.assertTrue(meta["noise_applied"])
        self.assertGreater(meta["empirical_mean_squared_perturbation"], 0.0)
        self.assertLess(
            abs(meta["empirical_mean_squared_perturbation"] - expected_energy)
            / expected_energy,
            0.2,
        )
        self.assertAlmostEqual(
            meta["empirical_directional_variance"],
            meta["empirical_mean_squared_perturbation"] / (dim - d),
        )
        self.assertLess(meta["tangent_component_max_abs"], 1e-4)
        self.assertIn("nid", meta["target_distribution"])
        self.assertIn("matched_energy", meta["target_distribution"])
        self.assertIn("sig2_ref_0.02", meta["target_distribution"])
        self.assertEqual(meta["noise_train_seed"], 5)
        self.assertEqual(meta["noise_val_seed"], 6)
        self.assertEqual(meta["geometry_id"], "geo_unit")
        self.assertIn(meta["training_config"]["match_mode"], ("matched_energy",))
        self.assertEqual(meta["training_config_hash"], meta["config_hash"])
        self.assertEqual(
            meta["training_config_hash"],
            __import__("image_generation.common", fromlist=["config_hash"]).config_hash(
                meta["training_config"]
            ),
        )
        self.assertIn(meta["weights_hash"][:8], meta["model_id"])
        self.assertTrue(
            np.all(np.isfinite(next(energy.model.parameters()).detach().numpy()))
        )

        variance = train_flow(
            train,
            val,
            inflation="nid",
            sig2=sig2_ref,
            match_mode="matched_variance",
            intrinsic_dim=d,
            train_tangent_basis=train_basis,
            val_tangent_basis=val_basis,
            **base,
        )
        vmeta = variance.metadata
        self.assertEqual(vmeta["match_mode"], "matched_variance")
        self.assertAlmostEqual(vmeta["sig2_actual"], sig2_ref)
        self.assertAlmostEqual(
            vmeta["expected_mean_squared_perturbation"], (dim - d) * sig2_ref
        )
        self.assertLess(
            abs(vmeta["empirical_mean_squared_perturbation"] - (dim - d) * sig2_ref)
            / ((dim - d) * sig2_ref),
            0.2,
        )
        ratio = (
            meta["empirical_mean_squared_perturbation"]
            / vmeta["empirical_mean_squared_perturbation"]
        )
        self.assertGreater(ratio, 1.5)
        self.assertLess(ratio, 2.5)
        self.assertNotEqual(meta["training_config_hash"], vmeta["training_config_hash"])

    def test_train_flow_nid_validation_failures(self) -> None:
        train, val = self._data()
        dim, d, sig2_ref = 4, 2, 0.02
        train_basis = planar_basis(len(train), dim, d)
        val_basis = planar_basis(len(val), dim, d)
        base = {
            "dim": dim,
            "epochs": 1,
            "max_steps": 1,
            "batch_size": 4,
            "hidden_dim": 8,
            "n_layers": 2,
            "device": "cpu",
        }
        with self.assertRaises(FlowError):
            train_flow(
                train,
                val,
                inflation="nid",
                sig2=sig2_ref,
                match_mode="matched_energy",
                **base,
            )
        with self.assertRaises(FlowError):
            train_flow(
                train,
                val,
                inflation="nid",
                sig2=sig2_ref,
                match_mode="matched_energy",
                intrinsic_dim=dim,
                train_tangent_basis=train_basis,
                val_tangent_basis=val_basis,
                **base,
            )
        bad_basis = train_basis.copy()
        bad_basis[0, 1, 0] = np.nan
        with self.assertRaises(FlowError):
            train_flow(
                train,
                val,
                inflation="nid",
                sig2=sig2_ref,
                match_mode="matched_energy",
                train_tangent_basis=bad_basis,
                val_tangent_basis=val_basis,
                **base,
            )
        bad_train = train.copy()
        bad_train[0, 0] = np.nan
        with self.assertRaises(FlowError):
            train_flow(
                bad_train,
                val,
                inflation="nid",
                sig2=sig2_ref,
                match_mode="matched_energy",
                train_tangent_basis=train_basis,
                val_tangent_basis=val_basis,
                **base,
            )
        with self.assertRaises(FlowError):
            train_flow(
                train,
                val,
                inflation="nid",
                sig2=0.0,
                match_mode="matched_energy",
                train_tangent_basis=train_basis,
                val_tangent_basis=val_basis,
                **base,
            )
        with self.assertRaises(FlowError):
            train_flow(
                train,
                val,
                inflation="nid",
                sig2=sig2_ref,
                match_mode="bogus",
                train_tangent_basis=train_basis,
                val_tangent_basis=val_basis,
                **base,
            )


class TrainingGeometrySelfExclusionTest(unittest.TestCase):
    def test_estimate_generation_geometry_excludes_self_by_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            codec_dir = tmp_path / "codec"
            write_fake_codec_artifacts(
                codec_dir, dim=4, seed=0, n_train=40, n_val=6, n_test=6
            )
            geometry_dir, _, bank = write_geometry_run(
                tmp_path / "outputs",
                codec_dir,
                dataset="mnist",
                dim=4,
                seed=0,
                tangent_dim=2,
                k_values=(6,),
                reference_k=6,
                max_kth_distance=10.0,
                max_direction_change_degrees=180.0,
            )
            reference = load_geometry_reference(
                geometry_dir, codec_dir=codec_dir, dataset="mnist", latent_dim=4
            )
            query = bank.latents[:3].astype(np.float64)
            query_ids = bank.ids[:3]
            excluded = estimate_generation_geometry(
                query, reference, query_ids=query_ids, exclude_self=True
            )
            self.assertTrue(excluded.evaluable)
            for row in range(3):
                self.assertNotIn(
                    int(query_ids[row]), excluded.neighbor_ids[row].tolist()
                )
                self.assertEqual(len(set(excluded.neighbor_ids[row].tolist())), 6)
                self.assertTrue(np.all(np.isfinite(excluded.tangent_basis[row])))
                basis = excluded.tangent_basis[row]
                self.assertTrue(np.allclose(basis.T @ basis, np.eye(2), atol=1e-8))
                np.testing.assert_allclose(basis[2:, :], 0.0, atol=1e-7)
            included = estimate_generation_geometry(query, reference)
            self.assertIn(int(query_ids[0]), included.neighbor_ids[0].tolist())


if __name__ == "__main__":
    unittest.main()


class NidTrainFlowCliTest(unittest.TestCase):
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
            max_kth_distance=10.0,
            max_direction_change_degrees=180.0,
        )
        cls.noeval_dir, cls.noeval_id, _ = write_geometry_run(
            cls.tmp / "noeval_outputs",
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
        cls.full_dim_dir, cls.full_dim_id, _ = write_geometry_run(
            cls.tmp / "full_dim_outputs",
            cls.codec_dir,
            dataset="mnist",
            dim=4,
            seed=0,
            tangent_dim=4,
            k_values=(6, 12),
            reference_k=12,
            status="ok",
            reason="",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _args(
        self,
        *,
        output_root: Path,
        logs_root: Path,
        job_tag: str,
        variance: str = "0.01",
        match_mode: str | None = "matched_energy",
        geometry_id: str | None = None,
        geometry_dir: Path | None = None,
        flow_id: str | None = None,
        extra: list[str] | None = None,
    ) -> list[str]:
        args = [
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
            variance,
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
            str(self.codec_dir),
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            job_tag,
            "--device",
            "cpu",
        ]
        if match_mode is not None:
            args.extend(["--match-mode", match_mode])
        if geometry_id is not None:
            args.extend(["--geometry-id", geometry_id])
        if geometry_dir is not None:
            args.extend(["--geometry-dir", str(geometry_dir)])
        if flow_id is not None:
            args.extend(["--flow-id", flow_id])
        if extra:
            args.extend(extra)
        return args

    def test_01_cli_trains_nid_flow_records_metadata_and_dedups(self) -> None:
        from image_generation.artifacts import Layout, load_manifest, read_manifest_tsv
        from image_generation.common import sha256_file
        from image_generation.flows import load_flow
        from image_generation.updates import expected_mean_squared_perturbation

        code, stdout, err = run_main(
            self._args(
                output_root=self.output_root,
                logs_root=self.logs_root,
                job_tag="nid_train_job",
                geometry_id=self.geometry_id,
            )
        )
        self.assertEqual(code, 0, msg=err)
        actual = 4 * 0.01 / (4 - 2)
        flow_id = default_flow_id("mnist", 4, 0, inflation="nid", sig2=actual)
        layout = Layout(self.output_root)
        flow_dir = layout.flow_dir("mnist", 4, 0, flow_id)
        self.assertIn(f"flow {flow_id}", stdout)
        report = verify_run(flow_dir)
        self.assertTrue(report["ok"], msg=str(report["problems"]))
        manifest = load_manifest(flow_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["group"], "D")
        self.assertEqual(manifest["inflation"], "nid")
        self.assertEqual(manifest["match_mode"], "matched_energy")
        self.assertAlmostEqual(manifest["sig2_ref"], 0.01)
        self.assertAlmostEqual(manifest["sig2_actual"], actual)
        self.assertAlmostEqual(manifest["actual_directional_variance"], actual)
        self.assertAlmostEqual(manifest["d_used"], 2)
        self.assertAlmostEqual(manifest["d_est"], 2)
        self.assertEqual(manifest["relative_codim"], 0.5)
        self.assertEqual(manifest["geometry_id"], self.geometry_id)
        expected_energy = expected_mean_squared_perturbation(4, 2, actual, "nid")
        self.assertAlmostEqual(
            manifest["expected_mean_squared_perturbation"], expected_energy
        )
        self.assertAlmostEqual(expected_energy, 4 * 0.01)
        self.assertGreater(manifest["empirical_mean_squared_perturbation"], 0.0)
        self.assertLess(manifest["tangent_component_max_abs"], 1e-4)
        self.assertIn("nid_inflated", manifest["target_distribution"])
        self.assertEqual(manifest["noise_seed"], 7)
        self.assertEqual(manifest["noise_train_seed"], 7)
        self.assertEqual(manifest["noise_val_seed"], 8)
        self.assertTrue((flow_dir / "checkpoint_best.pt").is_file())
        self.assertTrue((flow_dir / "flow_metadata.json").is_file())
        self.assertTrue((flow_dir / "training_history.json").is_file())
        self.assertTrue((flow_dir / "flow_metrics.json").is_file())
        config_doc = __import__("json").loads(
            (flow_dir / "config.json").read_text(encoding="utf-8")
        )
        config = config_doc["config"]
        self.assertEqual(config["group"], "D")
        self.assertEqual(config["inflation"], "nid")
        self.assertEqual(config["match_mode"], "matched_energy")
        self.assertAlmostEqual(config["sig2_ref"], 0.01)
        self.assertAlmostEqual(config["sig2_actual"], actual)
        self.assertEqual(config["d_used"], 2)
        self.assertEqual(config["geometry_id"], self.geometry_id)
        for key in (
            "split_seed",
            "ae_seed",
            "flow_seed",
            "val_seed",
            "noise_seed",
            "noise_train_seed",
            "noise_val_seed",
            "sample_seed",
            "eval_seed",
        ):
            self.assertIn(key, config)
        loaded = load_flow(flow_dir, device="cpu")
        self.assertEqual(loaded.metadata["inflation"], "nid")
        self.assertEqual(loaded.metadata["match_mode"], "matched_energy")
        self.assertAlmostEqual(loaded.metadata["sig2_actual"], actual)
        self.assertEqual(loaded.metadata["intrinsic_dim"], 2)
        rows = read_manifest_tsv(self.logs_root / "nid_train_job" / "manifest.tsv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["group"], "D")
        self.assertEqual(rows[0]["match_mode"], "matched_energy")
        self.assertEqual(rows[0]["geometry_id"], self.geometry_id)

        # Re-running the same actual variance reuses the model without retraining,
        # including a different match mode that resolves to the same actual variance.
        checkpoint = flow_dir / "checkpoint_best.pt"
        weight_hash = sha256_file(checkpoint)
        mtime = checkpoint.stat().st_mtime_ns
        manifest_text = (flow_dir / "manifest.json").read_text(encoding="utf-8")
        code, stdout, err = run_main(
            self._args(
                output_root=self.output_root,
                logs_root=self.logs_root,
                job_tag="nid_train_job_repeat",
                geometry_id=self.geometry_id,
            )
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("skipping", stdout.lower() + " " + "reusing")
        self.assertEqual(sha256_file(checkpoint), weight_hash)
        self.assertEqual(checkpoint.stat().st_mtime_ns, mtime)
        self.assertEqual(
            (flow_dir / "manifest.json").read_text(encoding="utf-8"), manifest_text
        )
        code, stdout, err = run_main(
            self._args(
                output_root=self.output_root,
                logs_root=self.logs_root,
                job_tag="nid_train_job_dedup",
                variance="0.02",
                match_mode="matched_variance",
                geometry_id=self.geometry_id,
            )
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("skipping", stdout.lower() + " " + "reusing")
        self.assertEqual(sha256_file(checkpoint), weight_hash)
        self.assertEqual(checkpoint.stat().st_mtime_ns, mtime)
        self.assertEqual(
            (flow_dir / "manifest.json").read_text(encoding="utf-8"), manifest_text
        )
        flows_root = self.output_root / "flows" / "mnist" / "D_4" / "seed_0"
        self.assertEqual({path.name for path in flows_root.iterdir()}, {flow_id})

        # A distinct actual variance trains a separate NID flow and the
        # matched_variance formula records the unscaled directional variance.
        code, _, err = run_main(
            self._args(
                output_root=self.output_root,
                logs_root=self.logs_root,
                job_tag="nid_train_job_var",
                variance="0.03",
                match_mode="matched_variance",
                geometry_id=self.geometry_id,
            )
        )
        self.assertEqual(code, 0, msg=err)
        var_id = default_flow_id("mnist", 4, 0, inflation="nid", sig2=0.03)
        var_dir = layout.flow_dir("mnist", 4, 0, var_id)
        var_manifest = load_manifest(var_dir)
        self.assertEqual(var_manifest["match_mode"], "matched_variance")
        self.assertAlmostEqual(var_manifest["sig2_ref"], 0.03)
        self.assertAlmostEqual(var_manifest["sig2_actual"], 0.03)
        self.assertAlmostEqual(
            var_manifest["expected_mean_squared_perturbation"], 2 * 0.03
        )
        self.assertEqual(
            {path.name for path in flows_root.iterdir()}, {flow_id, var_id}
        )

    def test_02_zero_reference_variance_reuses_group_a(self) -> None:
        from image_generation.artifacts import Layout, load_manifest

        output_root = self.tmp / "zero_outputs"
        logs_root = self.tmp / "zero_logs"
        code, stdout, err = run_main(
            self._args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="nid_zero_job",
                variance="0",
                geometry_id=self.geometry_id,
            )
        )
        self.assertEqual(code, 0, msg=err)
        a_id = default_flow_id("mnist", 4, 0)
        self.assertEqual(
            {
                path.name
                for path in (
                    output_root / "flows" / "mnist" / "D_4" / "seed_0"
                ).iterdir()
            },
            {a_id},
        )
        a_dir = Layout(output_root).flow_dir("mnist", 4, 0, a_id)
        a_manifest = load_manifest(a_dir)
        self.assertEqual(a_manifest["group"], "A")
        self.assertEqual(a_manifest["inflation"], "none")
        self.assertEqual(a_manifest["requested_inflation"], "nid")
        self.assertTrue(a_manifest["zero_variance_alias"])
        self.assertEqual(a_manifest["sig2_ref"], 0.0)
        from image_generation.common import sha256_file

        a_weight_hash = sha256_file(a_dir / "checkpoint_best.pt")
        a_mtime = (a_dir / "checkpoint_best.pt").stat().st_mtime_ns
        code, stdout, err = run_main(
            self._args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="nid_zero_job_repeat",
                variance="0",
                geometry_id=self.geometry_id,
            )
        )
        self.assertEqual(code, 0, msg=err)
        self.assertIn("skipping", stdout.lower())
        self.assertIn("variance 0", stdout)
        self.assertEqual(sha256_file(a_dir / "checkpoint_best.pt"), a_weight_hash)
        self.assertEqual((a_dir / "checkpoint_best.pt").stat().st_mtime_ns, a_mtime)

    def test_03_not_evaluable_d_ge_D_and_corrupt_geometry(self) -> None:
        from image_generation.artifacts import Layout, load_manifest

        for name, geometry_id, geometry_dir, expected_reason in (
            ("noeval", self.noeval_id, self.noeval_dir, "intrinsic dimension"),
        ):
            output_root = self.tmp / f"{name}_outputs"
            logs_root = self.tmp / f"{name}_logs"
            flow_id = "flow_D_not_evaluable_unit"
            code, stdout, err = run_main(
                self._args(
                    output_root=output_root,
                    logs_root=logs_root,
                    job_tag=f"nid_{name}_job",
                    geometry_dir=geometry_dir,
                    flow_id=flow_id,
                )
            )
            self.assertEqual(code, 0, msg=err)
            self.assertIn("status=not_evaluable", stdout)
            flow_dir = Layout(output_root).flow_dir("mnist", 4, 0, flow_id)
            report = verify_run(flow_dir)
            self.assertTrue(report["ok"], msg=str(report["problems"]))
            manifest = load_manifest(flow_dir)
            self.assertEqual(manifest["status"], "not_evaluable")
            self.assertEqual(manifest["exit_code"], 0)
            self.assertEqual(manifest["group"], "D")
            self.assertEqual(manifest["inflation"], "nid")
            self.assertEqual(manifest["match_mode"], "matched_energy")
            self.assertTrue(manifest["geometry_not_evaluable"])
            self.assertFalse(manifest["geometry_comparison_evaluable"])
            self.assertIn(expected_reason, manifest["reason"])
            self.assertFalse((flow_dir / "checkpoint_best.pt").exists())
            self.assertEqual(manifest["d_used"], 4)
            self.assertEqual(manifest["relative_codim"], 0.0)

        output_root = self.tmp / "geD_outputs"
        logs_root = self.tmp / "geD_logs"
        flow_id = "flow_D_d_ge_D_unit"
        code, stdout, err = run_main(
            self._args(
                output_root=output_root,
                logs_root=logs_root,
                job_tag="nid_geD_job",
                geometry_id=self.full_dim_id,
                geometry_dir=self.full_dim_dir,
                flow_id=flow_id,
            )
        )
        self.assertEqual(code, 0, msg=err)
        flow_dir = Layout(output_root).flow_dir("mnist", 4, 0, flow_id)
        manifest = load_manifest(flow_dir)
        self.assertEqual(manifest["status"], "not_evaluable")
        self.assertTrue(manifest["geometry_not_evaluable"])
        self.assertIn(
            "normal",
            manifest["reason"].lower() + " " + manifest["geometry_reason"].lower(),
        )
        self.assertFalse((flow_dir / "checkpoint_best.pt").exists())
        self.assertEqual(manifest["d_used"], 4)

        # Missing and corrupt geometry fail localized to the flow run dir.
        missing_root = self.tmp / "missing_geom_outputs"
        missing_flow_id = "flow_D_missing_geom"
        code, _, stderr = run_main(
            self._args(
                output_root=missing_root,
                logs_root=self.tmp / "missing_geom_logs",
                job_tag="nid_missing_geom_job",
                geometry_dir=self.tmp / "does_not_exist",
                flow_id=missing_flow_id,
            )
        )
        self.assertNotEqual(code, 0)
        fail_dir = Layout(missing_root).flow_dir("mnist", 4, 0, missing_flow_id)
        manifest = load_manifest(fail_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["exit_code"], 1)
        self.assertIn(str(fail_dir), manifest["reason"])
        self.assertIn(str(fail_dir), stderr)
        self.assertIn("geometry", manifest["reason"].lower())
        self.assertTrue(verify_run(fail_dir)["ok"])

        corrupt_dir = self.tmp / "corrupt_geometry"
        corrupt_dir.mkdir()
        for source in self.geometry_dir.iterdir():
            if source.is_file():
                target = corrupt_dir / source.name
                if source.name == "geometry.json":
                    target.write_text("{not valid json", encoding="utf-8")
                else:
                    target.write_bytes(source.read_bytes())
        corrupt_root = self.tmp / "corrupt_geom_outputs"
        corrupt_flow_id = "flow_D_corrupt_geom"
        code, _, stderr = run_main(
            self._args(
                output_root=corrupt_root,
                logs_root=self.tmp / "corrupt_geom_logs",
                job_tag="nid_corrupt_geom_job",
                geometry_dir=corrupt_dir,
                flow_id=corrupt_flow_id,
            )
        )
        self.assertNotEqual(code, 0)
        fail_dir = Layout(corrupt_root).flow_dir("mnist", 4, 0, corrupt_flow_id)
        manifest = load_manifest(fail_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertIn(str(fail_dir), manifest["reason"])
        self.assertIn(str(corrupt_dir), manifest["reason"])
        self.assertIn(str(fail_dir), stderr)
        self.assertTrue(verify_run(fail_dir)["ok"])

    def test_04_invalid_nid_cli_arguments(self) -> None:
        output_root = self.tmp / "invalid_outputs"
        logs_root = self.tmp / "invalid_logs"
        base = [
            "train-flow",
            "--dataset",
            "mnist",
            "--latent-dim",
            "4",
            "--seed",
            "0",
            "--inflation",
            "nid",
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            "invalid_nid_job",
            "--device",
            "cpu",
            "--codec-dir",
            str(self.codec_dir),
            "--geometry-id",
            self.geometry_id,
        ]
        for extra, token in (
            ([], "sig2"),
            (["--variance", "0.01", "--match-mode", "bogus"], "match_mode"),
            (["--variance", "-1"], "non-negative"),
        ):
            code, _, stderr = run_main([*base, *extra])
            self.assertNotEqual(code, 0, msg=str(extra))
            self.assertIn(token.lower(), stderr.lower(), msg=stderr)
