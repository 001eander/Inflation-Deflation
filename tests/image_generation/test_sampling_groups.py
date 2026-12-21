"""Tests for shared base/y batches, group B/C sampling CLI and paired grids."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from image_generation.artifacts import Layout, load_manifest, verify_run
from image_generation.codec import (
    AutoencoderConfig,
    compute_normalization,
    encode_images,
    load_codec,
    train_autoencoder,
)
from image_generation.flows import (
    FlowError,
    default_flow_id,
    flow_score,
    load_codec_artifacts,
    load_flow,
    train_flow,
)
from image_generation.realnvp import RealNVP
from image_generation.sampling import (
    generate_base_epsilon,
    inverse_to_raw_y,
    latent_batch_sha256,
    load_shared_y_batch,
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
    sample_tweedie,
    save_paired_image_grid,
    save_shared_y_batch,
    tweedie_step,
)
from image_generation.updates import tweedie_update
from tests.image_generation._helpers import (
    run_main,
    write_fake_codec_artifacts,
)


def _gaussian_latents(
    n: int, *, dim: int = 4, seed: int = 0, scale: float = 1.5
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (scale * rng.normal(size=(n, dim))).astype(np.float32)


class SamplingLibraryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        rng = np.random.default_rng(21)
        train_images = rng.random((16, 1, 28, 28), dtype=np.float32)
        val_images = rng.random((6, 1, 28, 28), dtype=np.float32)
        config = AutoencoderConfig(
            dataset="mnist",
            input_shape=(1, 28, 28),
            latent_dim=4,
            hidden_dims=(8, 4),
        )
        result = train_autoencoder(
            train_images,
            val_images,
            config,
            device="cpu",
            epochs=1,
            batch_size=4,
            learning_rate=1e-2,
            seed=0,
            split_id="unit_split",
        )
        codec_dir = cls.tmp / "codec"
        codec_dir.mkdir()
        from image_generation.codec import save_codec

        save_codec(codec_dir / "codec.pt", result.model, result.metadata)
        cls.codec = load_codec(codec_dir / "codec.pt", device="cpu")
        train_latents = encode_images(result.model, train_images)
        cls.normalization = compute_normalization(train_latents, split_id="unit_split")
        cls.flow = train_flow(
            _gaussian_latents(64, dim=4, seed=0),
            _gaussian_latents(16, dim=4, seed=1),
            epochs=3,
            batch_size=8,
            learning_rate=5e-3,
            n_layers=2,
            hidden_dim=8,
            seed=0,
            device="cpu",
            inflation="iid",
            sig2=0.01,
            noise_seed=5,
            flow_id="flow_B_mnist_D4_seed0_iid_sig2_0.01",
        ).model

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_tweedie_step_and_sample_follow_formula_and_validate_finite(self):
        epsilon = generate_base_epsilon(6, 4, sample_seed=3)
        raw = inverse_to_raw_y(self.flow, epsilon)
        step = tweedie_step(self.flow, raw, 0.01, batch_size=2, context="unit tweedie")
        expected_score = flow_score(self.flow, raw, batch_size=3)
        np.testing.assert_allclose(step.score, expected_score, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(step.raw_y, raw, rtol=0.0, atol=1e-6)
        expected_y = tweedie_update(raw, step.score, 0.01)
        np.testing.assert_allclose(step.y, expected_y, rtol=0.0, atol=1e-6)
        self.assertEqual(step.y.shape, raw.shape)
        self.assertEqual(step.y.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(step.y)))
        for key in ("score_s", "update_s"):
            self.assertIn(key, step.timings)
            self.assertGreaterEqual(step.timings[key], 0.0)
        repeat = tweedie_step(
            self.flow, raw, 0.01, batch_size=2, context="unit tweedie"
        )
        np.testing.assert_array_equal(step.score, repeat.score)
        np.testing.assert_array_equal(step.y, repeat.y)
        zero = tweedie_step(self.flow, raw, 0.0)
        np.testing.assert_array_equal(zero.y, raw)

        result = sample_tweedie(
            self.flow,
            self.codec,
            self.normalization,
            raw,
            0.01,
            batch_size=3,
            context="unit sample tweedie",
        )
        np.testing.assert_allclose(result.raw_y, raw, atol=1e-6)
        np.testing.assert_allclose(result.y, step.y, atol=1e-6)
        restored = self.normalization.denormalize(result.y)
        np.testing.assert_allclose(
            result.restored_latents, restored, rtol=0.0, atol=1e-5
        )
        expected_images = self.codec.decode(restored)
        self.assertEqual(result.images.shape, (6, 1, 28, 28))
        self.assertTrue(np.all(np.isfinite(result.images)))
        np.testing.assert_allclose(result.images, expected_images, rtol=0.0, atol=1e-5)
        for key in (
            "inverse_s",
            "score_s",
            "gradient_s",
            "update_s",
            "denormalize_s",
            "decode_s",
        ):
            self.assertIn(key, result.timings)
            self.assertGreaterEqual(result.timings[key], 0.0)
        self.assertEqual(result.timings["inverse_s"], 0.0)

        for bad_sigma in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(FlowError):
                tweedie_step(self.flow, raw, bad_sigma)
        bad = raw.copy()
        bad[0, 1] = np.nan
        with self.assertRaises(FlowError) as raised:
            tweedie_step(self.flow, bad, 0.01, context="bad raw y")
        self.assertIn("non-finite", str(raised.exception))
        self.assertIn("bad raw y", str(raised.exception))
        with self.assertRaises(FlowError):
            tweedie_step(self.flow, raw[:, :3], 0.01)
        broken = RealNVP(dim=4, n_layers=2, hidden_dim=8, seed=1)
        with np.errstate(all="ignore"):
            import torch

            with torch.no_grad():
                for parameter in broken.parameters():
                    parameter.fill_(float("nan"))
        with self.assertRaises(FlowError) as raised:
            tweedie_step(broken, raw, 0.01, context="broken score")
        self.assertIn("non-finite", str(raised.exception))
        with self.assertRaises(FlowError):
            sample_tweedie(
                broken,
                self.codec,
                self.normalization,
                raw,
                0.01,
                context="broken sample",
            )

    def test_shared_y_batch_roundtrip_validation_and_sha(self):
        rng = np.random.default_rng(4)
        epsilon = generate_base_epsilon(5, 4, sample_seed=1)
        raw = rng.normal(size=(5, 4)).astype(np.float32)
        base_sha = latent_batch_sha256(epsilon)
        expected_sha = hashlib.sha256(
            np.ascontiguousarray(epsilon, dtype=np.float32).tobytes()
        ).hexdigest()
        self.assertEqual(base_sha, expected_sha)
        with self.assertRaises(FlowError):
            latent_batch_sha256(np.ones(4, dtype=np.float32))
        bad = raw.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(FlowError):
            latent_batch_sha256(bad, role="raw_y", context="bad sha input")

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "y_batch"
            metadata = {
                "flow_id": "flow_B_mnist_D4_seed0_iid_sig2_0.01",
                "y_batch_id": "y_flow_B_example",
                "base_batch_id": "base_D4_seed1_n5",
                "base_batch_sha256": base_sha,
                "flow_weights_hash": "a" * 64,
                "model_id": "flow_B_model",
                "sig2_ref": 0.01,
                "sig2_actual": 0.01,
            }
            saved = save_shared_y_batch(directory, raw, metadata=metadata)
            self.assertTrue((directory / "raw_y.npy").is_file())
            self.assertTrue((directory / "y_batch.json").is_file())
            self.assertEqual(saved["raw_y_sha256"], latent_batch_sha256(raw))
            self.assertEqual(saved["n_samples"], 5)
            self.assertEqual(saved["dim"], 4)
            self.assertTrue(saved["finite"])
            loaded, meta = load_shared_y_batch(
                directory,
                expected_y_batch_id=metadata["y_batch_id"],
                expected_flow_id=metadata["flow_id"],
                expected_flow_weights_hash=metadata["flow_weights_hash"],
                expected_base_batch_id=metadata["base_batch_id"],
                expected_base_batch_sha256=base_sha,
                expected_dim=4,
                expected_n_samples=5,
            )
            np.testing.assert_array_equal(loaded, raw)
            self.assertEqual(meta["flow_id"], metadata["flow_id"])
            self.assertEqual(meta["base_batch_sha256"], base_sha)

            mismatch_cases = [
                ({"expected_y_batch_id": "other"}, "y_batch_id"),
                ({"expected_flow_id": "other"}, "flow_id"),
                ({"expected_flow_weights_hash": "b" * 64}, "flow_weights_hash"),
                ({"expected_base_batch_id": "other"}, "base_batch_id"),
                ({"expected_base_batch_sha256": "b" * 64}, "base_batch_sha256"),
                ({"expected_dim": 8}, "dim"),
                ({"expected_n_samples": 9}, "n_samples"),
            ]
            for kwargs, token in mismatch_cases:
                with self.assertRaises(FlowError) as raised:
                    load_shared_y_batch(directory, **kwargs)
                self.assertIn(token, str(raised.exception))

            np.save(directory / "raw_y.npy", raw + 1.0)
            with self.assertRaises(FlowError) as raised:
                load_shared_y_batch(directory)
            message = str(raised.exception)
            self.assertIn("sha256 mismatch", message)
            self.assertIn(str(directory / "raw_y.npy"), message)

            save_shared_y_batch(directory, raw, metadata=metadata)
            (directory / "y_batch.json").unlink()
            with self.assertRaises(FlowError) as raised:
                load_shared_y_batch(directory)
            self.assertIn("missing", str(raised.exception).lower())
            self.assertIn("y_batch.json", str(raised.exception))

            save_shared_y_batch(directory, raw, metadata=metadata)
            (directory / "raw_y.npy").unlink()
            with self.assertRaises(FlowError) as raised:
                load_shared_y_batch(directory)
            self.assertIn("missing", str(raised.exception).lower())
            self.assertIn("raw_y.npy", str(raised.exception))

            with self.assertRaises(FlowError):
                save_shared_y_batch(Path(tmp) / "bad", bad)
            self.assertFalse((Path(tmp) / "bad" / "raw_y.npy").exists())

    def test_paired_image_grid_layout_determinism_and_validation(self):
        from PIL import Image

        rng = np.random.default_rng(9)
        images = {
            "A": rng.random((4, 1, 8, 8), dtype=np.float32),
            "B": rng.random((4, 1, 8, 8), dtype=np.float32),
            "C": rng.random((4, 1, 8, 8), dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first = save_paired_image_grid(
                {"C": images["C"], "A": images["A"], "B": images["B"]},
                directory / "paired1.png",
                max_images=3,
                pixel_scale=2,
                gap=1,
                context="unit paired grid",
            )
            second = save_paired_image_grid(
                images,
                directory / "paired2.png",
                max_images=3,
                pixel_scale=2,
                gap=1,
                context="unit paired grid",
            )
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with Image.open(first) as image:
                self.assertEqual(image.mode, "L")
                # 3 groups x 3 samples, 8*2 tile, gap 1.
                self.assertEqual(image.size, (3 * 16 + 2, 3 * 16 + 2))

            rgb = {
                "A": rng.random((2, 3, 4, 4), dtype=np.float32),
                "B": rng.random((2, 3, 4, 4), dtype=np.float32),
            }
            rgb_path = save_paired_image_grid(
                rgb, directory / "rgb.png", max_images=1, pixel_scale=1, gap=0
            )
            with Image.open(rgb_path) as image:
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, (4, 8))

            with self.assertRaises(FlowError):
                save_paired_image_grid({}, directory / "empty.png")
            with self.assertRaises(FlowError):
                save_paired_image_grid(
                    {"A": images["A"], "B": images["B"][:3]},
                    directory / "shape.png",
                )
            bad = images["A"].copy()
            bad[0, 0, 0, 0] = np.nan
            with self.assertRaises(FlowError):
                save_paired_image_grid(
                    {"A": bad, "B": images["B"]}, directory / "nan.png"
                )
            with self.assertRaises(FlowError):
                save_paired_image_grid(
                    {"A": images["A"]}, directory / "cols.png", max_images=0
                )


class SamplingGroupsCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.codec_dir = cls.tmp / "codec"
        write_fake_codec_artifacts(cls.codec_dir, dim=4, seed=0)
        cls.output_root = cls.tmp / "outputs"
        cls.logs_root = cls.tmp / "logs"
        base_flow_args = [
            "train-flow",
            "--dataset",
            "mnist",
            "--latent-dim",
            "4",
            "--seed",
            "0",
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
            "8",
            "--codec-dir",
            str(cls.codec_dir),
            "--output-root",
            str(cls.output_root),
            "--logs-root",
            str(cls.logs_root),
            "--job-tag",
            "sample_flow_setup",
            "--device",
            "cpu",
        ]
        code, _, err = run_main([*base_flow_args, "--inflation", "none"])
        if code != 0:
            raise RuntimeError(f"A flow setup failed: {err}")
        code, _, err = run_main(
            [
                *base_flow_args,
                "--inflation",
                "iid",
                "--variance",
                "0.001",
                "--noise-seed",
                "4",
            ]
        )
        if code != 0:
            raise RuntimeError(f"B flow setup failed: {err}")
        layout = Layout(cls.output_root)
        cls.flow_a_id = default_flow_id("mnist", 4, 0)
        cls.flow_b_id = default_flow_id("mnist", 4, 0, inflation="iid", sig2=0.001)
        cls.flow_a_dir = layout.flow_dir("mnist", 4, 0, cls.flow_a_id)
        cls.flow_b_dir = layout.flow_dir("mnist", 4, 0, cls.flow_b_id)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _sample_args(
        self,
        group: str,
        *,
        output_root: Path,
        logs_root: Path,
        job_tag: str,
        variance: float | None = None,
        inflation: str | None = None,
        extra: list[str] | None = None,
        flow_dir: Path | None = None,
    ) -> list[str]:
        args = [
            "sample",
            "--dataset",
            "mnist",
            "--latent-dim",
            "4",
            "--seed",
            "0",
            "--group",
            group,
            "--n-samples",
            "4",
            "--sample-seed",
            "3",
            "--split",
            "val",
            "--batch-size",
            "2",
            "--png-max-images",
            "4",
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
        if inflation is not None:
            args.extend(["--inflation", inflation])
        if variance is not None:
            args.extend(["--variance", str(variance)])
        if flow_dir is None:
            flow_dir = self.flow_a_dir if group == "A" else self.flow_b_dir
        args.extend(["--flow-dir", str(flow_dir)])
        if extra:
            args.extend(extra)
        return args

    def test_sample_a_b_c_share_base_and_y_and_follow_tweedie_formula(self):
        layout = Layout(self.output_root)
        jobs = [
            ("A", None, "none"),
            ("B", 0.001, "iid"),
            ("C", 0.001, "iid"),
        ]
        for group, variance, inflation in jobs:
            code, stdout, stderr = run_main(
                self._sample_args(
                    group,
                    output_root=self.output_root,
                    logs_root=self.logs_root,
                    job_tag="sample_abc_job",
                    variance=variance,
                    inflation=inflation,
                )
            )
            self.assertEqual(code, 0, msg=f"{group}: {stderr}")
            self.assertIn("sample_", stdout)

        base_batch_id = make_base_batch_id(4, 4, 3)
        a_flow_id = default_flow_id("mnist", 4, 0)
        b_flow_id = default_flow_id("mnist", 4, 0, inflation="iid", sig2=0.001)
        a_y_id = make_y_batch_id(a_flow_id, base_batch_id)
        b_y_id = make_y_batch_id(b_flow_id, base_batch_id)
        run_dirs = {
            "A": layout.sample_dir(
                "mnist", 4, 0, a_flow_id, a_y_id, make_sample_artifact_id("A", "val")
            ),
            "B": layout.sample_dir(
                "mnist", 4, 0, b_flow_id, b_y_id, make_sample_artifact_id("B", "val")
            ),
            "C": layout.sample_dir(
                "mnist", 4, 0, b_flow_id, b_y_id, make_sample_artifact_id("C", "val")
            ),
        }
        manifests = {}
        for group, run_dir in run_dirs.items():
            self.assertTrue(verify_run(run_dir)["ok"], msg=group)
            manifests[group] = load_manifest(run_dir)
            self.assertEqual(manifests[group]["status"], "ok")
            self.assertEqual(manifests[group]["group"], group)
            self.assertEqual(manifests[group]["base_batch_id"], base_batch_id)
            self.assertEqual(manifests[group]["split"], "val")
            for name in (
                "base_epsilon.npy",
                "raw_y.npy",
                "y_latents.npy",
                "restored_latents.npy",
                "generated_images.npy",
                "reconstructed_images.npy",
                "generated_samples.png",
            ):
                self.assertTrue((run_dir / name).is_file(), msg=f"{group}: {name}")
        self.assertFalse((run_dirs["A"] / "paired_samples.png").exists())
        self.assertTrue((run_dirs["B"] / "paired_samples.png").is_file())
        self.assertTrue((run_dirs["C"] / "paired_samples.png").is_file())
        self.assertEqual(manifests["B"]["paired_groups"], ["A", "B"])
        self.assertEqual(manifests["C"]["paired_groups"], ["A", "B", "C"])

        self.assertEqual(manifests["A"]["flow_id"], a_flow_id)
        self.assertEqual(manifests["B"]["flow_id"], b_flow_id)
        self.assertEqual(manifests["C"]["flow_id"], b_flow_id)
        self.assertEqual(manifests["B"]["y_batch_id"], b_y_id)
        self.assertEqual(manifests["C"]["y_batch_id"], b_y_id)
        self.assertEqual(manifests["A"]["inflation"], "none")
        self.assertEqual(manifests["B"]["inflation"], "iid")
        self.assertEqual(manifests["C"]["inflation"], "iid")
        self.assertEqual(manifests["B"]["sig2_ref"], 0.001)
        self.assertEqual(manifests["C"]["sig2_ref"], 0.001)
        self.assertEqual(manifests["B"]["sig2_actual"], 0.001)
        self.assertEqual(manifests["C"]["sig2_actual"], 0.001)

        epsilon = generate_base_epsilon(4, 4, sample_seed=3)
        base_sha = latent_batch_sha256(epsilon)
        self.assertEqual(
            manifests["A"]["base_batch_sha256"], manifests["B"]["base_batch_sha256"]
        )
        self.assertEqual(
            manifests["B"]["base_batch_sha256"], manifests["C"]["base_batch_sha256"]
        )
        for group in ("A", "B", "C"):
            self.assertEqual(manifests[group]["base_batch_sha256"], base_sha)
            np.testing.assert_array_equal(
                np.load(run_dirs[group] / "base_epsilon.npy"), epsilon
            )

        raw_b = np.load(run_dirs["B"] / "raw_y.npy")
        raw_c = np.load(run_dirs["C"] / "raw_y.npy")
        np.testing.assert_array_equal(raw_b, raw_c)
        loaded_a = load_flow(self.flow_a_dir, device="cpu")
        loaded_b = load_flow(self.flow_b_dir, device="cpu")
        np.testing.assert_allclose(
            raw_b, inverse_to_raw_y(loaded_b, epsilon), rtol=0.0, atol=1e-6
        )
        raw_a = np.load(run_dirs["A"] / "raw_y.npy")
        np.testing.assert_allclose(
            raw_a, inverse_to_raw_y(loaded_a, epsilon), rtol=0.0, atol=1e-6
        )

        y_a = np.load(run_dirs["A"] / "y_latents.npy")
        y_b = np.load(run_dirs["B"] / "y_latents.npy")
        y_c = np.load(run_dirs["C"] / "y_latents.npy")
        np.testing.assert_array_equal(y_a, raw_a)
        np.testing.assert_array_equal(y_b, raw_b)
        score_c = np.load(run_dirs["C"] / "score.npy")
        expected_score = flow_score(loaded_b, raw_b, batch_size=2)
        np.testing.assert_allclose(score_c, expected_score, rtol=0.0, atol=1e-6)
        expected_y_c = tweedie_update(raw_b, score_c, 0.001)
        np.testing.assert_allclose(y_c, expected_y_c, rtol=0.0, atol=1e-6)

        codec_artifacts = load_codec_artifacts(
            self.codec_dir, device="cpu", expected_dim=4, expected_dataset="mnist"
        )
        restored_c = np.load(run_dirs["C"] / "restored_latents.npy")
        np.testing.assert_allclose(
            restored_c,
            codec_artifacts.normalization.denormalize(y_c),
            rtol=0.0,
            atol=1e-5,
        )
        generated_c = np.load(run_dirs["C"] / "generated_images.npy")
        expected_images_c = codec_artifacts.codec.decode(restored_c)
        np.testing.assert_allclose(generated_c, expected_images_c, rtol=0.0, atol=1e-5)
        self.assertEqual(generated_c.shape, (4, 1, 28, 28))
        self.assertTrue(np.all(np.isfinite(generated_c)))
        generated_a = np.load(run_dirs["A"] / "generated_images.npy")
        generated_b = np.load(run_dirs["B"] / "generated_images.npy")
        self.assertFalse(np.array_equal(generated_a, generated_c))
        self.assertFalse(np.array_equal(generated_b, generated_c))

        c_metrics = json.loads(
            (run_dirs["C"] / "sample_metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(c_metrics["group"], "C")
        self.assertEqual(c_metrics["inflation"], "iid")
        self.assertEqual(c_metrics["flow_id"], b_flow_id)
        self.assertEqual(c_metrics["y_batch_id"], b_y_id)
        self.assertEqual(c_metrics["base_batch_id"], base_batch_id)
        self.assertEqual(c_metrics["sig2_ref"], 0.001)
        self.assertEqual(c_metrics["sig2_actual"], 0.001)
        self.assertTrue(c_metrics["finite"])
        self.assertTrue(c_metrics["score_finite"])
        self.assertIn("tweedie", c_metrics["latent_update"])
        c_config = json.loads(
            (run_dirs["C"] / "config.json").read_text(encoding="utf-8")
        )["config"]
        self.assertEqual(c_config["group"], "C")
        self.assertEqual(c_config["inflation"], "iid")
        self.assertEqual(c_config["flow_id"], b_flow_id)
        self.assertEqual(c_config["y_batch_id"], b_y_id)
        self.assertEqual(c_config["sample_seed"], 3)
        for key in (
            "split_seed",
            "ae_seed",
            "flow_seed",
            "val_seed",
            "noise_seed",
            "sample_seed",
            "eval_seed",
        ):
            self.assertIn(key, c_config["seeds"])

        for group in ("A", "B", "C"):
            manifest = manifests[group]
            for key in (
                "sample_s",
                "inverse_s",
                "score_s",
                "gradient_s",
                "update_s",
                "denormalize_s",
                "decode_s",
                "sampling_pipeline_s",
                "train_s",
                "e2e_s",
            ):
                self.assertIn(key, manifest["timings"], msg=f"{group}: {key}")
                self.assertGreaterEqual(manifest["timings"][key], 0.0)
            self.assertGreaterEqual(manifest["timings"]["train_s"], 0.0)
        self.assertEqual(manifests["C"]["timings"]["inverse_s"], 0.0)
        self.assertGreaterEqual(manifests["C"]["timings"]["gradient_s"], 0.0)

        # B registers the shared y batch used verbatim by C.
        shared_dir = layout.y_batch_dir("mnist", 4, 0, b_flow_id, b_y_id)
        shared_raw, shared_meta = load_shared_y_batch(
            shared_dir,
            expected_y_batch_id=b_y_id,
            expected_flow_id=b_flow_id,
            expected_flow_weights_hash=manifests["B"]["flow_weights_hash"],
            expected_base_batch_id=base_batch_id,
            expected_base_batch_sha256=base_sha,
            expected_dim=4,
            expected_n_samples=4,
        )
        np.testing.assert_array_equal(shared_raw, raw_b)
        self.assertEqual(shared_meta["model_id"], manifests["B"]["model_id"])
        self.assertEqual(shared_meta["sig2_actual"], 0.001)
        self.assertEqual(shared_meta["created_by_run_id"], manifests["B"]["run_id"])

        # Reloaded models reproduce identical arrays and pair grids.
        step = tweedie_step(loaded_b, raw_b, shared_meta["sig2_actual"])
        reproduced_c = sample_tweedie(
            loaded_b,
            codec_artifacts.codec,
            codec_artifacts.normalization,
            raw_b,
            shared_meta["sig2_actual"],
            batch_size=2,
        )
        np.testing.assert_allclose(reproduced_c.y, y_c, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(step.score, score_c, rtol=0.0, atol=1e-6)

        paired = save_paired_image_grid(
            {
                "A": generated_a,
                "B": generated_b,
                "C": generated_c,
            },
            self.tmp / "paired_cli.png",
            max_images=4,
            context="unit paired cli",
        )
        paired_repeat = save_paired_image_grid(
            {
                "A": generated_a,
                "B": generated_b,
                "C": generated_c,
            },
            self.tmp / "paired_cli_repeat.png",
            max_images=4,
            context="unit paired cli",
        )
        self.assertEqual(paired.read_bytes(), paired_repeat.read_bytes())

        # Re-running in a fresh output root with reloaded frozen flows reproduces
        # exactly the same B/C paired outputs.
        repeat_out = self.tmp / "repeat_outputs"
        repeat_logs = self.tmp / "repeat_logs"
        for group, variance, inflation in jobs:
            code, _, stderr = run_main(
                self._sample_args(
                    group,
                    output_root=repeat_out,
                    logs_root=repeat_logs,
                    job_tag="repeat_abc_job",
                    variance=variance,
                    inflation=inflation,
                )
            )
            self.assertEqual(code, 0, msg=f"repeat {group}: {stderr}")
        repeat_layout = Layout(repeat_out)
        repeat_runs = {
            "A": repeat_layout.sample_dir(
                "mnist", 4, 0, a_flow_id, a_y_id, make_sample_artifact_id("A", "val")
            ),
            "B": repeat_layout.sample_dir(
                "mnist", 4, 0, b_flow_id, b_y_id, make_sample_artifact_id("B", "val")
            ),
            "C": repeat_layout.sample_dir(
                "mnist", 4, 0, b_flow_id, b_y_id, make_sample_artifact_id("C", "val")
            ),
        }
        for group in ("A", "B", "C"):
            for name in (
                "base_epsilon.npy",
                "raw_y.npy",
                "y_latents.npy",
                "restored_latents.npy",
                "generated_images.npy",
            ):
                np.testing.assert_array_equal(
                    np.load(run_dirs[group] / name),
                    np.load(repeat_runs[group] / name),
                    err_msg=f"{group}:{name}",
                )
        self.assertEqual(
            (run_dirs["C"] / "paired_samples.png").read_bytes(),
            (repeat_runs["C"] / "paired_samples.png").read_bytes(),
        )

    def test_sample_bc_failure_paths_are_localized(self):
        flow_id = default_flow_id("mnist", 4, 0, inflation="iid", sig2=0.001)
        base_id = make_base_batch_id(4, 4, 3)
        y_id = make_y_batch_id(flow_id, base_id)

        # C without B's shared y batch fails with a failed, localized manifest.
        no_y_out = self.tmp / "no_y_outputs"
        no_y_logs = self.tmp / "no_y_logs"
        code, _, stderr = run_main(
            self._sample_args(
                "C",
                output_root=no_y_out,
                logs_root=no_y_logs,
                job_tag="no_y_job",
                variance=0.001,
                inflation="iid",
            )
        )
        self.assertNotEqual(code, 0)
        c_fail_dir = Layout(no_y_out).sample_dir(
            "mnist", 4, 0, flow_id, y_id, make_sample_artifact_id("C", "val")
        )
        self.assertTrue((c_fail_dir / "manifest.json").is_file())
        manifest = load_manifest(c_fail_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["exit_code"], 1)
        self.assertIn(str(c_fail_dir), manifest["reason"])
        shared_dir = Layout(no_y_out).y_batch_dir("mnist", 4, 0, flow_id, y_id)
        self.assertIn(str(shared_dir), manifest["reason"])
        self.assertIn("missing", manifest["reason"].lower())
        self.assertIn(str(c_fail_dir), stderr)
        self.assertTrue(verify_run(c_fail_dir)["ok"])

        # Missing flow checkpoint for B is localized to the failing run dir.
        missing_flow = self.tmp / "missing_flow"
        missing_flow.mkdir()
        missing_out = self.tmp / "missing_flow_outputs"
        missing_logs = self.tmp / "missing_flow_logs"
        code, _, stderr = run_main(
            self._sample_args(
                "B",
                output_root=missing_out,
                logs_root=missing_logs,
                job_tag="missing_flow_job",
                variance=0.001,
                inflation="iid",
                flow_dir=missing_flow,
            )
        )
        self.assertNotEqual(code, 0)
        b_fail_dir = Layout(missing_out).sample_dir(
            "mnist", 4, 0, flow_id, y_id, make_sample_artifact_id("B", "val")
        )
        manifest = load_manifest(b_fail_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertIn(str(b_fail_dir), manifest["reason"])
        self.assertIn(str(missing_flow / "checkpoint_best.pt"), manifest["reason"])
        self.assertIn(str(b_fail_dir), stderr)

        for extra, token in (
            (["--group", "D"], "variance"),
            (["--group", "Z", "--variance", "0.001"], "unsupported"),
            (["--group", "B"], "variance"),
            (["--group", "B", "--variance", "0"], "variance 0"),
            (
                [
                    "--group",
                    "A",
                    "--inflation",
                    "iid",
                    "--variance",
                    "0.001",
                ],
                "group A",
            ),
        ):
            args = [
                "sample",
                "--dataset",
                "mnist",
                "--latent-dim",
                "4",
                "--seed",
                "0",
                "--codec-dir",
                str(self.codec_dir),
                "--output-root",
                str(self.tmp / "invalid_outputs"),
                "--logs-root",
                str(self.tmp / "invalid_logs"),
                "--job-tag",
                "invalid_sample_job",
                "--device",
                "cpu",
                *extra,
            ]
            code, _, stderr = run_main(args)
            self.assertNotEqual(code, 0)
            self.assertIn(token, stderr)


if __name__ == "__main__":
    unittest.main()
