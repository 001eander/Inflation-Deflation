"""Tests for the CIFAR-10 data, codec, Inception features, A-C pilot and summary."""

from __future__ import annotations

import io
import json
import os
import pickle
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import torch

# Keep CPU-only tests fast and stable on shared login nodes.
if torch.get_num_threads() > 1:
    torch.set_num_threads(1)

from image_generation.artifacts import (
    Layout,
    load_artifacts,
    load_manifest,
    read_manifest_tsv,
    verify_run,
)
from image_generation.cli import main
from image_generation.codec import (
    AutoencoderConfig,
    compute_normalization,
    encode_images,
    load_codec,
    load_normalization,
)
from image_generation.common import sha256_file
from image_generation.data import DatasetError, load_dataset
from image_generation.features import (
    CIFAR10_INCEPTION_EXTRACTOR_ID,
    CIFAR10_INPUT_SHAPE,
    DEFAULT_INCEPTION_WEIGHTS_PATH,
    INCEPTION_FEATURE_DIM,
    INCEPTION_WEIGHTS_ENV,
    INCEPTION_WEIGHTS_SHA256,
    ExtractorError,
    build_inception_metadata,
    default_inception_weights_path,
    extract_features,
    float_to_uint8_images,
    load_extractor,
    load_inception_extractor,
    prepare_inception_extractor,
)
from image_generation.flows import default_flow_id
from image_generation.metrics import distribution_metrics
from image_generation.sampling import (
    make_base_batch_id,
    make_sample_artifact_id,
    make_y_batch_id,
)
from tests.image_generation._fake_extractor import (
    fake_extractor_dispatch,
    load_fake_extractor,
    save_fake_rgb_extractor,
)


def _run_main(args: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(args)
    return code, stdout.getvalue(), stderr.getvalue()


def _write_synthetic_cifar10(
    data_root: Path,
    *,
    n_train: int = 60,
    n_test: int = 10,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Write deterministic CIFAR-10 pickle batches covering all ten classes."""
    if n_train % 5 != 0:
        raise ValueError("n_train must be divisible by 5 for balanced batches")
    rng = np.random.default_rng(seed)
    batches_dir = data_root / "cifar-10-batches-py"
    batches_dir.mkdir(parents=True, exist_ok=True)
    per_batch = n_train // 5
    train_images_parts = []
    train_labels_parts = []
    for index in range(1, 6):
        # Class-conditional pixel means keep classes distinguishable in tests.
        labels = (np.arange(per_batch) + (index - 1) * per_batch) % 10
        images = np.empty((per_batch, 3, 32, 32), dtype=np.uint8)
        for row, label in enumerate(labels):
            base = np.array(
                [(label * 25) % 256, (label * 50 + 20) % 256, (label * 75 + 40) % 256],
                dtype=np.float32,
            )
            noise = rng.normal(scale=12.0, size=(3, 32, 32))
            images[row] = np.clip(base[:, None, None] + noise, 0.0, 255.0).astype(
                np.uint8
            )
        train_images_parts.append(images)
        train_labels_parts.append(labels.astype(np.int64))
        with (batches_dir / f"data_batch_{index}").open("wb") as handle:
            pickle.dump(
                {
                    b"batch_label": f"training batch {index} of 5".encode(),
                    b"labels": labels.tolist(),
                    b"data": images.reshape(per_batch, 3 * 32 * 32),
                    b"filenames": [
                        f"batch{index}_{i}.png".encode() for i in range(per_batch)
                    ],
                },
                handle,
            )
    test_labels = np.arange(n_test, dtype=np.int64) % 10
    test_images = np.empty((n_test, 3, 32, 32), dtype=np.uint8)
    for row, label in enumerate(test_labels):
        base = np.array(
            [(label * 25) % 256, (label * 50 + 20) % 256, (label * 75 + 40) % 256],
            dtype=np.float32,
        )
        noise = rng.normal(scale=12.0, size=(3, 32, 32))
        test_images[row] = np.clip(base[:, None, None] + noise, 0.0, 255.0).astype(
            np.uint8
        )
    with (batches_dir / "test_batch").open("wb") as handle:
        pickle.dump(
            {
                b"batch_label": b"testing batch 1 of 1",
                b"labels": test_labels.tolist(),
                b"data": test_images.reshape(n_test, 3 * 32 * 32),
                b"filenames": [f"test_{i}.png".encode() for i in range(n_test)],
            },
            handle,
        )
    with (batches_dir / "batches.meta").open("wb") as handle:
        pickle.dump(
            {
                b"label_names": [
                    b"airplane",
                    b"automobile",
                    b"bird",
                    b"cat",
                    b"deer",
                    b"dog",
                    b"frog",
                    b"horse",
                    b"ship",
                    b"truck",
                ],
                b"num_cases_per_batch": per_batch,
                b"num_vis": 3 * 32 * 32,
            },
            handle,
        )
    return {
        "batches_dir": batches_dir,
        "train_images": np.concatenate(train_images_parts, axis=0),
        "train_labels": np.concatenate(train_labels_parts, axis=0),
        "test_images": test_images,
        "test_labels": test_labels,
    }


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    snapshot: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(root))
            snapshot[rel] = (path.stat().st_mtime_ns, sha256_file(path))
    return snapshot


class CifarDataTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.data_root = self.tmp / "data"
        self.raw = _write_synthetic_cifar10(
            self.data_root, n_train=60, n_test=10, seed=4
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cifar10_split_is_deterministic_disjoint_traceable_all_classes(self):
        split = load_dataset(
            "cifar10", data_root=self.data_root, split_seed=1224, val_fraction=0.1
        )
        self.assertEqual(split.dataset, "cifar10")
        self.assertEqual(split.image_shape, (3, 32, 32))
        self.assertEqual(split.num_classes, 10)
        self.assertEqual(split.split_seed, 1224)
        self.assertEqual(len(split.train.images), 54)
        self.assertEqual(len(split.val.images), 6)
        self.assertEqual(len(split.test.images), 10)
        for part in (split.train, split.val, split.test):
            self.assertEqual(part.images.dtype, np.float32)
            self.assertEqual(part.images.shape[1:], (3, 32, 32))
            self.assertEqual(part.labels.dtype, np.int64)
            self.assertTrue(np.all(np.isfinite(part.images)))
            self.assertGreaterEqual(float(part.images.min()), 0.0)
            self.assertLessEqual(float(part.images.max()), 1.0)
            self.assertTrue(np.all(part.labels >= 0))
            self.assertTrue(np.all(part.labels < 10))

        train_ids = set(split.train.sample_ids.tolist())
        val_ids = set(split.val.sample_ids.tolist())
        test_ids = set(split.test.sample_ids.tolist())
        self.assertFalse(train_ids & val_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(val_ids & test_ids)
        self.assertEqual(train_ids | val_ids, set(range(60)))
        self.assertEqual(test_ids, set(range(60, 70)))
        self.assertEqual(
            set(split.train.labels.tolist()) | set(split.val.labels.tolist()),
            set(range(10)),
        )
        self.assertEqual(set(split.test.labels.tolist()), set(range(10)))

        # Trace sample ids back to original pixels and labels.
        for part_name, part in (
            ("train", split.train),
            ("val", split.val),
            ("test", split.test),
        ):
            if part_name == "test":
                expected_images = self.raw["test_images"][part.source_indices]
                expected_labels = self.raw["test_labels"][part.source_indices]
            else:
                expected_images = self.raw["train_images"][part.source_indices]
                expected_labels = self.raw["train_labels"][part.source_indices]
            np.testing.assert_array_equal(part.labels, expected_labels)
            np.testing.assert_allclose(
                part.images,
                expected_images.astype(np.float32) / 255.0,
                atol=0.0,
            )
        np.testing.assert_array_equal(
            split.test.sample_ids, split.test.source_indices + 60
        )

        repeat = load_dataset(
            "cifar10", data_root=self.data_root, split_seed=1224, val_fraction=0.1
        )
        for name in ("train", "val", "test"):
            np.testing.assert_array_equal(
                getattr(split, name).sample_ids,
                getattr(repeat, name).sample_ids,
            )
        other = load_dataset(
            "cifar10", data_root=self.data_root, split_seed=7, val_fraction=0.1
        )
        self.assertNotEqual(
            split.val.sample_ids.tolist(), other.val.sample_ids.tolist()
        )

        metadata = split.metadata()
        self.assertEqual(metadata["dataset"], "cifar10")
        self.assertEqual(metadata["split_seed"], 1224)
        self.assertEqual(metadata["preprocessing"]["shape"], [3, 32, 32])
        self.assertEqual(metadata["splits"]["test"]["id_offset"], 60)
        self.assertEqual(metadata["splits"]["train"]["count"], 54)
        self.assertEqual(
            metadata["splits"]["val"]["label_counts"]["0"],
            int(np.sum(split.val.labels == 0)),
        )

    def test_cifar10_max_samples_subsets_are_deterministic_and_disjoint(self):
        full = load_dataset(
            "cifar10", data_root=self.data_root, split_seed=1224, val_fraction=0.1
        )
        subset = load_dataset(
            "cifar10",
            data_root=self.data_root,
            split_seed=1224,
            val_fraction=0.1,
            max_train_samples=17,
            max_val_samples=4,
            max_test_samples=5,
        )
        self.assertEqual(len(subset.train.images), 17)
        self.assertEqual(len(subset.val.images), 4)
        self.assertEqual(len(subset.test.images), 5)
        self.assertTrue(
            set(subset.train.sample_ids.tolist()) <= set(full.train.sample_ids.tolist())
        )
        self.assertTrue(
            set(subset.val.sample_ids.tolist()) <= set(full.val.sample_ids.tolist())
        )
        self.assertTrue(
            set(subset.test.sample_ids.tolist()) <= set(full.test.sample_ids.tolist())
        )
        all_ids = np.concatenate(
            [subset.train.sample_ids, subset.val.sample_ids, subset.test.sample_ids]
        )
        self.assertEqual(len(all_ids), len(set(all_ids.tolist())))
        repeat = load_dataset(
            "cifar10",
            data_root=self.data_root,
            split_seed=1224,
            val_fraction=0.1,
            max_train_samples=17,
            max_val_samples=4,
            max_test_samples=5,
        )
        for name in ("train", "val", "test"):
            np.testing.assert_array_equal(
                getattr(subset, name).sample_ids,
                getattr(repeat, name).sample_ids,
            )
        self.assertEqual(
            subset.metadata()["max_samples"],
            {"train": 17, "val": 4, "test": 5},
        )

    def test_cifar10_loader_rejects_malformed_labels_and_missing_files(self):
        bad_root = self.tmp / "bad_cifar"
        batches_dir = bad_root / "cifar-10-batches-py"
        batches_dir.mkdir(parents=True)
        for index in range(1, 6):
            with (batches_dir / f"data_batch_{index}").open("wb") as handle:
                pickle.dump(
                    {
                        b"data": np.zeros((4, 3 * 32 * 32), dtype=np.uint8),
                        b"labels": [0, 1, 2],
                    },
                    handle,
                )
        with (batches_dir / "test_batch").open("wb") as handle:
            pickle.dump(
                {
                    b"data": np.zeros((2, 3 * 32 * 32), dtype=np.uint8),
                    b"labels": [0, 1],
                },
                handle,
            )
        with self.assertRaises(DatasetError) as raised:
            load_dataset("cifar10", data_root=bad_root)
        self.assertIn("label", str(raised.exception).lower())
        self.assertIn(str(batches_dir), str(raised.exception))

        missing_root = self.tmp / "missing_cifar"
        with self.assertRaises(FileNotFoundError) as raised:
            load_dataset("cifar10", data_root=missing_root)
        self.assertIn(str(missing_root), str(raised.exception))


class CifarCodecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data_root = cls.tmp / "data"
        _write_synthetic_cifar10(cls.data_root, n_train=60, n_test=10, seed=7)
        cls.output_root = cls.tmp / "codec_outputs"
        cls.logs_root = cls.tmp / "codec_logs"
        cls.code, cls.stdout, cls.stderr = _run_main(
            cls._codec_args(
                extra=[],
                output_root=cls.output_root,
                logs_root=cls.logs_root,
                job_tag="cifar_codec_job",
            )
        )
        if cls.code != 0:
            raise RuntimeError(
                f"cifar codec setup failed: code={cls.code}\n"
                f"stdout={cls.stdout}\nstderr={cls.stderr}"
            )
        cls.layout = Layout(cls.output_root)
        cls.codec_dir = cls.layout.codec_dir("cifar10", 32, 0)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def _codec_args(
        cls,
        *,
        extra: list[str],
        output_root: Path,
        logs_root: Path,
        job_tag: str,
    ) -> list[str]:
        return [
            "train-codec",
            "--dataset",
            "cifar10",
            "--latent-dim",
            "32",
            "--hidden-dims",
            "8,4",
            "--seed",
            "0",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--learning-rate",
            "0.01",
            "--split-seed",
            "1224",
            "--val-fraction",
            "0.1",
            "--max-train-samples",
            "20",
            "--max-val-samples",
            "6",
            "--max-test-samples",
            "5",
            "--data-root",
            str(cls.data_root),
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            job_tag,
            "--device",
            "cpu",
            *extra,
        ]

    def test_codec_cli_writes_color_pairs_reload_consistent_and_train_only_scaling(
        self,
    ):
        from PIL import Image

        self.assertEqual(self.code, 0, msg=self.stderr)
        self.assertFalse((self.output_root / "sphere_correlated").exists())
        run_dir = self.codec_dir
        for name in (
            "codec.pt",
            "codec.json",
            "normalization.npz",
            "splits.json",
            "training_history.json",
            "reconstruction_metrics.json",
            "reconstruction.png",
            "train_latents.npy",
            "val_latents.npy",
            "test_latents.npy",
            "train_latents_normalized.npy",
            "val_latents_normalized.npy",
            "test_latents_normalized.npy",
            "train_ids.npy",
            "val_ids.npy",
            "test_ids.npy",
        ):
            self.assertTrue((run_dir / name).is_file(), msg=f"missing {name}")
        report = verify_run(run_dir)
        self.assertTrue(report["ok"], msg=str(report["problems"]))

        # The paired reconstruction PNG preserves three RGB channels.
        with Image.open(run_dir / "reconstruction.png") as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (5 * 64 + 4 * 2, 2 * 64 + 2))
        png_roles = {entry["role"] for entry in load_artifacts(run_dir)["outputs"]}
        self.assertIn("reconstruction_image", png_roles)
        self.assertIn("reconstruction_metrics", png_roles)
        self.assertIn("normalization", png_roles)

        manifest = load_manifest(run_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["dataset"], "cifar10")
        self.assertEqual(manifest["D"], 32)
        self.assertEqual(manifest["n_train"], 20)
        self.assertEqual(manifest["n_val"], 6)
        self.assertEqual(manifest["n_test"], 5)
        self.assertTrue(manifest["trained"])
        self.assertTrue(str(manifest["codec_id"]).startswith("codec_cifar10_D32_"))
        for timing in ("train_s", "encode_s", "decode_s", "eval_s"):
            self.assertIn(timing, manifest["timings"])
            self.assertGreaterEqual(manifest["timings"][timing], 0.0)

        splits = json.loads((run_dir / "splits.json").read_text(encoding="utf-8"))
        self.assertEqual(splits["dataset"], "cifar10")
        self.assertEqual(splits["preprocessing"]["shape"], [3, 32, 32])
        self.assertEqual(splits["counts"], {"train": 20, "val": 6, "test": 5})
        ids = {}
        for split_name, expected_n in (("train", 20), ("val", 6), ("test", 5)):
            split_ids = np.load(run_dir / f"{split_name}_ids.npy")
            self.assertEqual(split_ids.tolist(), splits["splits"][split_name]["ids"])
            ids[split_name] = set(split_ids.tolist())
            latents = np.load(run_dir / f"{split_name}_latents.npy")
            normalized = np.load(run_dir / f"{split_name}_latents_normalized.npy")
            self.assertEqual(latents.shape, (expected_n, 32))
            self.assertEqual(normalized.shape, (expected_n, 32))
            self.assertEqual(latents.dtype, np.float32)
            self.assertEqual(normalized.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(latents)))
            self.assertTrue(np.all(np.isfinite(normalized)))
        self.assertFalse(ids["train"] & ids["val"])
        self.assertFalse(ids["train"] & ids["test"])
        self.assertFalse(ids["val"] & ids["test"])
        self.assertTrue(ids["test"] <= set(range(60, 70)))

        # Reload reproduces latents and reconstructions exactly within tolerance.
        loaded = load_codec(run_dir, device="cpu")
        self.assertEqual(loaded.config.dataset, "cifar10")
        self.assertEqual(loaded.config.input_shape, (3, 32, 32))
        self.assertEqual(loaded.config.latent_dim, 32)
        train_latents = np.load(run_dir / "train_latents.npy")
        split = load_dataset(
            "cifar10",
            data_root=self.data_root,
            split_seed=int(splits["split_seed"]),
            val_fraction=float(splits["val_fraction"]),
            max_train_samples=splits["max_samples"]["train"],
            max_val_samples=splits["max_samples"]["val"],
            max_test_samples=splits["max_samples"]["test"],
        )
        encoded_train = loaded.encode(split.train.images, batch_size=7)
        np.testing.assert_allclose(encoded_train, train_latents, rtol=0.0, atol=1e-5)
        reconstructed_train = loaded.decode(train_latents, batch_size=7)
        metrics_doc = json.loads(
            (run_dir / "reconstruction_metrics.json").read_text(encoding="utf-8")
        )
        self.assertTrue(metrics_doc["normalization_check"]["ok"])
        self.assertTrue(metrics_doc["normalized_roundtrip"]["ok"])
        for split_name in ("train", "val", "test"):
            entry = metrics_doc["reconstruction"][split_name]
            self.assertTrue(entry["finite"])
            self.assertAlmostEqual(entry["n_samples"], len(ids[split_name]))
            self.assertTrue(np.isfinite(entry["mse"]))
        self.assertEqual(
            metrics_doc["reconstruction"]["train"]["shape"], [20, 3, 32, 32]
        )
        self.assertEqual(reconstructed_train.shape, (20, 3, 32, 32))

        stats = load_normalization(run_dir / "normalization.npz", expected_dim=32)
        recomputed = compute_normalization(train_latents, context="cifar test")
        np.testing.assert_allclose(stats.mu, recomputed.mu, rtol=0.0, atol=1e-12)
        self.assertAlmostEqual(stats.s2, recomputed.s2, places=12)
        self.assertEqual(stats.n_train, 20)
        # Train-only scaling is not computed from val/test latents.
        val_latents = np.load(run_dir / "val_latents.npy")
        self.assertGreater(
            float(
                np.max(np.abs(val_latents.astype(np.float64).mean(axis=0) - stats.mu))
            ),
            0.0,
        )

        rows = read_manifest_tsv(self.logs_root / "cifar_codec_job" / "manifest.tsv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["dataset"], "cifar10")
        self.assertEqual(rows[0]["status"], "ok")

    def test_codec_accepts_arbitrary_latent_dims_and_rejects_bad_numeric_paths(self):
        from image_generation.codec import Autoencoder

        for latent_dim in (32, 128, 512):
            config = AutoencoderConfig(
                dataset="cifar10",
                input_shape=(3, 32, 32),
                latent_dim=latent_dim,
                hidden_dims=(8, 4),
            )
            model = Autoencoder(config)
            images = np.zeros((2, 3, 32, 32), dtype=np.float32)
            latents = encode_images(model, images, device="cpu")
            self.assertEqual(latents.shape, (2, latent_dim))
            self.assertTrue(np.all(np.isfinite(latents)))

        missing_dir = self.tmp / "missing_codec_dir"
        missing_dir.mkdir()
        degenerate_dir = self.tmp / "degenerate_codec_dir"
        degenerate_dir.mkdir()
        (degenerate_dir / "codec.pt").write_bytes(
            (self.codec_dir / "codec.pt").read_bytes()
        )
        stats = load_normalization(
            self.codec_dir / "normalization.npz", expected_dim=32
        )
        np.savez(
            degenerate_dir / "normalization.npz",
            mu=stats.mu,
            s2=np.float64(0.0),
        )
        nonfinite_dir = self.tmp / "nonfinite_codec_dir"
        nonfinite_dir.mkdir()
        payload = torch.load(
            self.codec_dir / "codec.pt", map_location="cpu", weights_only=True
        )
        tensor_key = min(payload["state_dict"])
        payload["state_dict"][tensor_key] = payload["state_dict"][tensor_key].clone()
        payload["state_dict"][tensor_key].view(-1)[0] = float("nan")
        torch.save(payload, nonfinite_dir / "codec.pt")
        (nonfinite_dir / "normalization.npz").write_bytes(
            (self.codec_dir / "normalization.npz").read_bytes()
        )
        scenarios = [
            (
                "missing",
                missing_dir,
                str(missing_dir / "codec.pt"),
                "missing codec weights",
            ),
            (
                "nonfinite",
                nonfinite_dir,
                str(nonfinite_dir / "codec.pt"),
                "non-finite codec weights",
            ),
            (
                "degenerate",
                degenerate_dir,
                str(degenerate_dir / "normalization.npz"),
                "degenerate normalization scale",
            ),
        ]
        for name, source_dir, expected_path, expected_message in scenarios:
            with self.subTest(scenario=name):
                output_root = self.tmp / f"fail_out_{name}"
                logs_root = self.tmp / f"fail_logs_{name}"
                code, _, stderr = _run_main(
                    self._codec_args(
                        extra=["--load-codec", str(source_dir)],
                        output_root=output_root,
                        logs_root=logs_root,
                        job_tag=f"cifar_fail_{name}",
                    )
                )
                self.assertNotEqual(code, 0)
                run_dir = Layout(output_root).codec_dir("cifar10", 32, 0)
                manifest = load_manifest(run_dir)
                self.assertEqual(manifest["status"], "failed")
                self.assertIn(str(run_dir), manifest["reason"])
                self.assertIn(expected_path, manifest["reason"])
                self.assertIn(expected_message, manifest["reason"])
                self.assertIn(str(run_dir), stderr)
                self.assertIn(expected_path, stderr)
                self.assertTrue(verify_run(run_dir)["ok"])
                self.assertFalse((output_root / "sphere_correlated").exists())


def _deterministic_rgb_images(n: int, *, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((n, 3, 32, 32), dtype=np.float32)


class CifarInceptionFeaturesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_float_to_uint8_preprocessing_is_deterministic_clip_round(self):
        images = np.zeros((2, 3, 32, 32), dtype=np.float32)
        images[0, 0, 0, 0] = -0.2
        images[0, 1, 0, 0] = 0.0
        images[0, 2, 0, 0] = 0.5
        images[1, 0, 0, 0] = 1.0
        images[1, 1, 0, 0] = 1.2
        images[1, 2, 0, 0] = 127.5 / 255.0
        first = float_to_uint8_images(images)
        second = float_to_uint8_images(images)
        self.assertEqual(first.dtype, np.uint8)
        self.assertEqual(first.shape, images.shape)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(int(first[0, 0, 0, 0]), 0)
        self.assertEqual(int(first[0, 1, 0, 0]), 0)
        self.assertEqual(int(first[0, 2, 0, 0]), 128)
        self.assertEqual(int(first[1, 0, 0, 0]), 255)
        self.assertEqual(int(first[1, 1, 0, 0]), 255)
        self.assertEqual(int(first[1, 2, 0, 0]), 128)
        expected = np.rint(np.clip(images, 0.0, 1.0).astype(np.float64) * 255.0)
        np.testing.assert_array_equal(first, expected.astype(np.uint8))
        bad = images.copy()
        bad[0, 0, 0, 0] = np.nan
        with self.assertRaises(ExtractorError) as raised:
            float_to_uint8_images(bad, context="bad cifar preprocessing")
        self.assertIn("non-finite", str(raised.exception))
        self.assertIn("bad cifar preprocessing", str(raised.exception))
        with self.assertRaises(ExtractorError):
            float_to_uint8_images(images[:, :, :16, :], context="wrong shape")

    def test_inception_weights_missing_corrupt_and_env_override_fail_explicitly(self):
        missing = self.tmp / "missing_inception.pth"
        with self.assertRaises(ExtractorError) as raised:
            build_inception_metadata(weights_path=missing)
        message = str(raised.exception)
        self.assertIn(str(missing), message)
        self.assertIn("missing", message.lower())

        corrupt = self.tmp / "corrupt_inception.pth"
        corrupt.write_bytes(b"not a real inception checkpoint")
        with self.assertRaises(ExtractorError) as raised:
            build_inception_metadata(weights_path=corrupt)
        message = str(raised.exception)
        self.assertIn(str(corrupt), message)
        self.assertIn("sha256", message.lower())

        with mock.patch.dict(os.environ, {INCEPTION_WEIGHTS_ENV: str(missing)}):
            self.assertEqual(default_inception_weights_path(), missing)
            with self.assertRaises(ExtractorError) as raised:
                build_inception_metadata()
            self.assertIn(str(missing), str(raised.exception))
        self.assertEqual(
            default_inception_weights_path(), DEFAULT_INCEPTION_WEIGHTS_PATH
        )

    def test_inception_metadata_contract_without_loading_weights(self):
        # Build from the real file only when present; otherwise use the missing
        # path failure covered above and skip the cache-dependent assertions.
        if not DEFAULT_INCEPTION_WEIGHTS_PATH.is_file():
            self.skipTest(
                f"missing Inception weights cache: {DEFAULT_INCEPTION_WEIGHTS_PATH}"
            )
        metadata = build_inception_metadata()
        self.assertEqual(metadata["extractor_id"], CIFAR10_INCEPTION_EXTRACTOR_ID)
        self.assertEqual(metadata["extractor_type"], "inception_v3")
        self.assertEqual(metadata["dataset"], "cifar10")
        self.assertEqual(metadata["feature_dim"], INCEPTION_FEATURE_DIM)
        self.assertEqual(metadata["input_shape"], [3, 32, 32])
        self.assertEqual(metadata["model_name"], "inception-v3")
        self.assertEqual(metadata["features_list"], ["2048"])
        self.assertEqual(metadata["weights_path"], str(DEFAULT_INCEPTION_WEIGHTS_PATH))
        self.assertEqual(metadata["weights_sha256"], INCEPTION_WEIGHTS_SHA256)
        self.assertEqual(metadata["weights_hash"], INCEPTION_WEIGHTS_SHA256)
        self.assertTrue(metadata["frozen"])
        self.assertTrue(metadata["eval_mode"])
        self.assertIn("torch_fidelity", metadata["library"])
        self.assertIn("torch", metadata["library"])
        preprocessing = metadata["preprocessing"]
        self.assertEqual(preprocessing["shape"], [3, 32, 32])
        self.assertEqual(preprocessing["input_layout"], "NCHW")
        self.assertIn("clip", preprocessing["conversion"]["formula"].lower())
        self.assertIn("uint8", preprocessing["conversion"]["output_dtype"])
        self.assertEqual(metadata["reference_set"]["split"], "val")
        self.assertTrue(metadata["reference_set"]["test_reserved_for_final"])

    def test_load_inception_extractor_uses_local_weights_without_download(self):
        if not DEFAULT_INCEPTION_WEIGHTS_PATH.is_file():
            self.skipTest(
                f"missing Inception weights cache: {DEFAULT_INCEPTION_WEIGHTS_PATH}"
            )
        import torch_fidelity.feature_extractor_inceptionv3 as fi

        directory = self.tmp / "cifar10_inception_v3"
        metadata, check = prepare_inception_extractor(directory, verify_features=False)
        self.assertTrue((directory / "meta.json").is_file())
        self.assertFalse(check["verified"])
        self.assertTrue(check["ok"])
        on_disk = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["weights_sha256"], INCEPTION_WEIGHTS_SHA256)
        self.assertEqual(metadata["extractor_id"], CIFAR10_INCEPTION_EXTRACTOR_ID)

        images = _deterministic_rgb_images(1, seed=13)
        with (
            mock.patch.object(
                fi,
                "load_state_dict_from_url",
                side_effect=AssertionError("Inception auto-download is forbidden"),
            ),
            mock.patch.object(
                torch.hub,
                "load_state_dict_from_url",
                side_effect=AssertionError("Inception auto-download is forbidden"),
            ),
        ):
            loaded = load_inception_extractor(
                directory,
                device="cpu",
                expected_extractor_id=CIFAR10_INCEPTION_EXTRACTOR_ID,
                expected_dataset="cifar10",
            )
        self.assertEqual(loaded.extractor_id, CIFAR10_INCEPTION_EXTRACTOR_ID)
        self.assertEqual(loaded.dataset, "cifar10")
        self.assertEqual(loaded.feature_dim, INCEPTION_FEATURE_DIM)
        self.assertEqual(loaded.weights_sha256, INCEPTION_WEIGHTS_SHA256)
        self.assertEqual(loaded.weights_path, DEFAULT_INCEPTION_WEIGHTS_PATH)
        first = loaded.extract(images, batch_size=1, context="real inception unit")
        second = loaded.extract(images, batch_size=1, context="real inception unit")
        self.assertEqual(first.shape, (1, 2048))
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(first)))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(
            first, extract_features(loaded, images, batch_size=1)
        )

        # load_extractor dispatches CIFAR metadata to the Inception loader.
        dispatched = load_extractor(
            directory,
            device="cpu",
            expected_extractor_id=CIFAR10_INCEPTION_EXTRACTOR_ID,
            expected_dataset="cifar10",
        )
        self.assertEqual(dispatched.extractor_id, CIFAR10_INCEPTION_EXTRACTOR_ID)
        self.assertEqual(dispatched.weights_sha256, INCEPTION_WEIGHTS_SHA256)
        self.assertEqual(dispatched.preprocessing["shape"], [3, 32, 32])

    def test_load_inception_validates_meta_weights_path_and_hash(self):
        metadata = {
            "format_version": 1,
            "extractor_id": CIFAR10_INCEPTION_EXTRACTOR_ID,
            "extractor_type": "inception_v3",
            "version": "1.0",
            "dataset": "cifar10",
            "feature_dim": 2048,
            "input_shape": [3, 32, 32],
            "model_name": "inception-v3",
            "features_list": ["2048"],
            "weights_path": str(self.tmp / "missing.pth"),
            "weights_sha256": INCEPTION_WEIGHTS_SHA256,
            "weights_hash": INCEPTION_WEIGHTS_SHA256,
            "preprocessing": {},
        }
        directory = self.tmp / "meta_only"
        directory.mkdir()
        (directory / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(ExtractorError) as raised:
            load_extractor(directory, expected_dataset="cifar10")
        self.assertIn(str(self.tmp / "missing.pth"), str(raised.exception))
        with self.assertRaises(ExtractorError) as raised:
            load_extractor(directory, expected_extractor_id="wrong_extractor")
        self.assertIn("extractor_id mismatch", str(raised.exception))
        with self.assertRaises(ExtractorError) as raised:
            load_extractor(directory, expected_dataset="mnist")
        self.assertIn("dataset mismatch", str(raised.exception))

        bad_hash_dir = self.tmp / "bad_hash"
        bad_hash_dir.mkdir()
        corrupt = self.tmp / "corrupt.pth"
        corrupt.write_bytes(b"bad weights")
        metadata["weights_path"] = str(corrupt)
        (bad_hash_dir / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(ExtractorError) as raised:
            load_extractor(bad_hash_dir, expected_dataset="cifar10")
        message = str(raised.exception)
        self.assertIn(str(corrupt), message)
        self.assertIn("sha256", message.lower())


class PrepareExtractorCifarCliTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _args(
        self,
        *,
        output_root: Path,
        logs_root: Path,
        weights: Path | str | None = None,
        extra: list[str] | None = None,
    ) -> list[str]:
        args = [
            "prepare-extractor",
            "--dataset",
            "cifar10",
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            "cifar_extractor_job",
            "--device",
            "cpu",
        ]
        if weights is not None:
            args.extend(["--inception-weights", str(weights)])
        if extra:
            args.extend(extra)
        return args

    def test_prepare_extractor_missing_weights_fails_localized(self):
        missing = self.tmp / "not_here.pth"
        output_root = self.tmp / "outputs_missing"
        logs_root = self.tmp / "logs_missing"
        code, _, stderr = _run_main(
            self._args(
                output_root=output_root,
                logs_root=logs_root,
                weights=missing,
            )
        )
        self.assertNotEqual(code, 0)
        extractor_dir = Layout(output_root).extractor_dir(
            CIFAR10_INCEPTION_EXTRACTOR_ID
        )
        manifest = load_manifest(extractor_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["exit_code"], 1)
        self.assertIn(str(extractor_dir), manifest["reason"])
        self.assertIn(str(missing), manifest["reason"])
        self.assertIn("missing", manifest["reason"].lower())
        self.assertIn(str(extractor_dir), stderr)
        self.assertIn(str(missing), stderr)
        self.assertTrue(verify_run(extractor_dir)["ok"])
        self.assertFalse((output_root / "sphere_correlated").exists())
        rows = read_manifest_tsv(logs_root / "cifar_extractor_job" / "manifest.tsv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "failed")

    def test_prepare_extractor_env_override_missing_weights_fails_localized(self):
        missing = self.tmp / "env_missing_inception.pth"
        output_root = self.tmp / "outputs_env"
        logs_root = self.tmp / "logs_env"
        with mock.patch.dict(os.environ, {INCEPTION_WEIGHTS_ENV: str(missing)}):
            code, _, stderr = _run_main(
                self._args(output_root=output_root, logs_root=logs_root)
            )
        self.assertNotEqual(code, 0)
        extractor_dir = Layout(output_root).extractor_dir(
            CIFAR10_INCEPTION_EXTRACTOR_ID
        )
        manifest = load_manifest(extractor_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertIn(str(missing), manifest["reason"])
        self.assertIn(str(missing), stderr)
        self.assertTrue(verify_run(extractor_dir)["ok"])

    def test_prepare_extractor_cifar10_validates_and_writes_meta(self):
        if not DEFAULT_INCEPTION_WEIGHTS_PATH.is_file():
            self.skipTest(
                f"missing Inception weights cache: {DEFAULT_INCEPTION_WEIGHTS_PATH}"
            )
        output_root = self.tmp / "outputs"
        logs_root = self.tmp / "logs"
        code, stdout, stderr = _run_main(
            self._args(output_root=output_root, logs_root=logs_root)
        )
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn(CIFAR10_INCEPTION_EXTRACTOR_ID, stdout)
        extractor_dir = Layout(output_root).extractor_dir(
            CIFAR10_INCEPTION_EXTRACTOR_ID
        )
        for name in (
            "meta.json",
            "metrics.json",
            "config.json",
            "manifest.json",
            "artifacts.json",
            "walltime.txt",
        ):
            self.assertTrue((extractor_dir / name).is_file(), msg=f"missing {name}")
        report = verify_run(extractor_dir)
        self.assertTrue(report["ok"], msg=str(report["problems"]))
        manifest = load_manifest(extractor_dir)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["dataset"], "cifar10")
        self.assertEqual(manifest["extractor_id"], CIFAR10_INCEPTION_EXTRACTOR_ID)
        self.assertEqual(manifest["weights_sha256"], INCEPTION_WEIGHTS_SHA256)
        self.assertEqual(manifest["feature_dim"], INCEPTION_FEATURE_DIM)
        meta = json.loads((extractor_dir / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["weights_path"], str(DEFAULT_INCEPTION_WEIGHTS_PATH))
        self.assertEqual(meta["weights_sha256"], INCEPTION_WEIGHTS_SHA256)
        self.assertEqual(meta["reference_set"]["split"], "val")
        self.assertIn("torch_fidelity", meta["library"])
        metrics = json.loads(
            (extractor_dir / "metrics.json").read_text(encoding="utf-8")
        )
        self.assertTrue(metrics["finite"])
        self.assertTrue(metrics["check"]["ok"])
        self.assertEqual(metrics["check"]["feature_shape"], [1, 2048])
        self.assertTrue(metrics["check"]["features_finite"])
        self.assertTrue(metrics["check"]["reproducible"])
        roles = {entry["role"] for entry in load_artifacts(extractor_dir)["outputs"]}
        self.assertIn("extractor_meta", roles)
        self.assertIn("extractor_metrics", roles)

        manifest_before = (extractor_dir / "manifest.json").read_text(encoding="utf-8")
        skip_code, skip_out, skip_err = _run_main(
            self._args(
                output_root=output_root,
                logs_root=logs_root,
                extra=["--skip-existing"],
            )
        )
        self.assertEqual(skip_code, 0, msg=skip_err)
        self.assertIn("skipping", skip_out)
        self.assertEqual(
            (extractor_dir / "manifest.json").read_text(encoding="utf-8"),
            manifest_before,
        )
        rerun_code, _, rerun_err = _run_main(
            self._args(output_root=output_root, logs_root=logs_root)
        )
        self.assertNotEqual(rerun_code, 0)
        self.assertIn(str(extractor_dir), rerun_err)
        self.assertFalse((output_root / "sphere_correlated").exists())


class FakeRgbExtractorTest(unittest.TestCase):
    def test_fake_rgb_extractor_cli_smoke_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "fake_rgb_v1"
            metadata = save_fake_rgb_extractor(
                directory,
                extractor_id="fake_rgb_v1",
                feature_dim=12,
                seed=3,
            )
            self.assertEqual(metadata["extractor_type"], "fake_rgb_v1")
            self.assertEqual(metadata["dataset"], "cifar10")
            self.assertEqual(metadata["feature_dim"], 12)
            self.assertEqual(
                metadata["weights_sha256"], sha256_file(directory / "weights.pt")
            )
            loaded = load_fake_extractor(
                directory,
                device="cpu",
                expected_extractor_id="fake_rgb_v1",
                expected_dataset="cifar10",
            )
            images = _deterministic_rgb_images(4, seed=21)
            first = loaded.extract(images, batch_size=2)
            second = loaded.extract(images, batch_size=2)
            self.assertEqual(first.shape, (4, 12))
            self.assertTrue(np.all(np.isfinite(first)))
            np.testing.assert_array_equal(first, second)
            self.assertGreater(float(np.std(first)), 0.0)
            self.assertEqual(loaded.preprocessing["shape"], list(CIFAR10_INPUT_SHAPE))
            bad = images.copy()
            bad[0, 0, 0, 0] = np.inf
            with self.assertRaises(ExtractorError):
                loaded.extract(bad)
            with self.assertRaises(ExtractorError):
                load_fake_extractor(directory, expected_dataset="mnist")
            with self.assertRaises(ExtractorError):
                load_fake_extractor(directory, expected_extractor_id="other")
            # Production load_extractor never accepts test-only fake metadata.
            with self.assertRaises(ExtractorError) as raised:
                load_extractor(
                    directory,
                    expected_extractor_id="fake_rgb_v1",
                    expected_dataset="cifar10",
                )
            self.assertIn("unsupported extractor_type", str(raised.exception))
            import image_generation.features as features_module

            for removed in (
                "FAKE_RGB_EXTRACTOR_ID",
                "FAKE_RGB_EXTRACTOR_FORMAT",
                "LoadedFakeRGBExtractor",
                "save_fake_rgb_extractor",
            ):
                self.assertFalse(hasattr(features_module, removed), msg=removed)


class CifarPilotCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data_root = cls.tmp / "data"
        cls.output_root = cls.tmp / "outputs"
        cls.logs_root = cls.tmp / "logs"
        cls.analysis_root = cls.tmp / "analysis"
        cls.variances = (0.0, 0.001, 0.01)
        cls.dim = 4
        cls.seed = 0
        cls.n_samples = 4
        cls.sample_seed = 3
        _write_synthetic_cifar10(cls.data_root, n_train=60, n_test=10, seed=11)
        cls._fake_dispatch = fake_extractor_dispatch()
        cls._fake_dispatch.__enter__()
        cls.fake_extractor_dir = cls.tmp / "fake_rgb_v1"
        cls.fake_meta = save_fake_rgb_extractor(
            cls.fake_extractor_dir,
            extractor_id="fake_rgb_v1",
            feature_dim=16,
            seed=3,
        )
        args = [
            "run",
            "--preset",
            "cifar10-pilot",
            "--latent-dim",
            str(cls.dim),
            "--seed",
            str(cls.seed),
            "--variances",
            "0,0.001,0.01",
            "--n-samples",
            str(cls.n_samples),
            "--sample-seed",
            str(cls.sample_seed),
            "--max-train-samples",
            "12",
            "--max-val-samples",
            "6",
            "--max-test-samples",
            "4",
            "--data-root",
            str(cls.data_root),
            "--extractor-dir",
            str(cls.fake_extractor_dir),
            "--codec-hidden-dims",
            "8,4",
            "--codec-epochs",
            "1",
            "--codec-batch-size",
            "8",
            "--codec-learning-rate",
            "0.01",
            "--flow-epochs",
            "1",
            "--flow-max-steps",
            "1",
            "--flow-batch-size",
            "8",
            "--flow-hidden-dim",
            "8",
            "--flow-n-layers",
            "2",
            "--flow-learning-rate",
            "0.01",
            "--flow-max-train-samples",
            "10",
            "--flow-max-val-samples",
            "6",
            "--noise-seed",
            "5",
            "--sample-batch-size",
            "6",
            "--png-max-images",
            "4",
            "--pr-k",
            "3",
            "--chunk-size",
            "4",
            "--eval-batch-size",
            "4",
            "--output-root",
            str(cls.output_root),
            "--logs-root",
            str(cls.logs_root),
            "--analysis-root",
            str(cls.analysis_root),
            "--job-tag",
            "cifar_pilot_job",
            "--device",
            "cpu",
        ]
        cls.code, cls.stdout, cls.stderr = _run_main(args)
        if cls.code != 0:
            raise RuntimeError(
                f"cifar pilot setup failed: code={cls.code}\n"
                f"stdout={cls.stdout}\nstderr={cls.stderr}"
            )
        cls.layout = Layout(cls.output_root)
        cls.codec_dir = cls.layout.codec_dir("cifar10", cls.dim, cls.seed)
        cls.flow_a_id = default_flow_id("cifar10", cls.dim, cls.seed)
        cls.flow_b_ids = {
            variance: default_flow_id(
                "cifar10", cls.dim, cls.seed, inflation="iid", sig2=variance
            )
            for variance in cls.variances
            if variance > 0.0
        }

    @classmethod
    def tearDownClass(cls):
        cls._fake_dispatch.__exit__(None, None, None)
        cls._tmp.cleanup()

    def _sample_dir(
        self,
        group: str,
        variance: float,
        *,
        split: str = "val",
        layout: Layout | None = None,
    ) -> Path:
        target_layout = layout or self.layout
        flow_id = (
            self.flow_a_id
            if group == "A"
            else default_flow_id(
                "cifar10", self.dim, self.seed, inflation="iid", sig2=variance
            )
        )
        base_batch_id = make_base_batch_id(self.dim, self.n_samples, self.sample_seed)
        y_batch_id = make_y_batch_id(flow_id, base_batch_id)
        artifact_id = make_sample_artifact_id(group, split)
        return target_layout.sample_dir(
            "cifar10",
            self.dim,
            self.seed,
            flow_id,
            y_batch_id,
            artifact_id,
        )

    def test_01_pilot_runs_cifar_abc_shared_samples_and_color_images(self):
        from PIL import Image

        self.assertEqual(self.code, 0, msg=self.stderr)
        self.assertFalse((self.output_root / "sphere_correlated").exists())
        self.assertTrue(verify_run(self.codec_dir)["ok"])
        codec_manifest = load_manifest(self.codec_dir)
        self.assertEqual(codec_manifest["dataset"], "cifar10")
        self.assertEqual(codec_manifest["D"], self.dim)
        self.assertEqual(codec_manifest["n_train"], 12)
        self.assertEqual(codec_manifest["n_val"], 6)
        self.assertEqual(codec_manifest["n_test"], 4)
        splits = json.loads(
            (self.codec_dir / "splits.json").read_text(encoding="utf-8")
        )
        self.assertEqual(splits["preprocessing"]["shape"], [3, 32, 32])
        train_ids = set(
            json.loads((self.codec_dir / "splits.json").read_text())["splits"]["train"][
                "ids"
            ]
        )
        val_ids = set(splits["splits"]["val"]["ids"])
        test_ids = set(splits["splits"]["test"]["ids"])
        self.assertFalse(train_ids & val_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(val_ids & test_ids)
        with Image.open(self.codec_dir / "reconstruction.png") as image:
            self.assertEqual(image.mode, "RGB")

        flow_root = (
            self.output_root
            / "flows"
            / "cifar10"
            / f"D_{self.dim}"
            / f"seed_{self.seed}"
        )
        expected_flow_ids = {self.flow_a_id, *self.flow_b_ids.values()}
        self.assertEqual({path.name for path in flow_root.iterdir()}, expected_flow_ids)
        for flow_id in expected_flow_ids:
            flow_dir = flow_root / flow_id
            self.assertTrue(verify_run(flow_dir)["ok"], msg=str(flow_dir))
            manifest = load_manifest(flow_dir)
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["dataset"], "cifar10")
        self.assertEqual(load_manifest(flow_root / self.flow_a_id)["group"], "A")
        for variance, flow_id in self.flow_b_ids.items():
            manifest = load_manifest(flow_root / flow_id)
            self.assertEqual(manifest["group"], "B")
            self.assertEqual(manifest["inflation"], "iid")
            self.assertAlmostEqual(manifest["sig2_ref"], variance)
            self.assertAlmostEqual(manifest["sig2_actual"], variance)

        sample_dirs = [
            self._sample_dir("A", 0.0),
            self._sample_dir("B", 0.001),
            self._sample_dir("C", 0.001),
            self._sample_dir("B", 0.01),
            self._sample_dir("C", 0.01),
        ]
        base_batch_id = make_base_batch_id(self.dim, self.n_samples, self.sample_seed)
        base_shas = set()
        base_arrays = []
        manifests = {}
        for run_dir in sample_dirs:
            self.assertTrue(run_dir.is_dir(), msg=str(run_dir))
            report = verify_run(run_dir)
            self.assertTrue(report["ok"], msg=str(report["problems"]))
            manifest = load_manifest(run_dir)
            manifests[(manifest["group"], manifest["sig2_ref"])] = manifest
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["dataset"], "cifar10")
            self.assertEqual(manifest["base_batch_id"], base_batch_id)
            self.assertEqual(manifest["sample_seed"], self.sample_seed)
            self.assertEqual(manifest["n_samples"], self.n_samples)
            base_shas.add(manifest["base_batch_sha256"])
            base_arrays.append(np.load(run_dir / "base_epsilon.npy"))
            for key in (
                "sample_s",
                "inverse_s",
                "update_s",
                "denormalize_s",
                "decode_s",
                "sampling_pipeline_s",
                "e2e_s",
            ):
                self.assertIn(key, manifest["timings"])
                self.assertGreaterEqual(manifest["timings"][key], 0.0)
            metrics = json.loads(
                (run_dir / "sample_metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metrics["n_samples"], self.n_samples)
            self.assertEqual(
                metrics["generated"]["shape"],
                [self.n_samples, 3, 32, 32],
            )
            self.assertTrue(metrics["generated"]["finite"])
            for image_name in (
                "generated_samples.png",
                "reconstruction_samples.png",
            ):
                with Image.open(run_dir / image_name) as image:
                    self.assertEqual(image.mode, "RGB")
            generated = np.load(run_dir / "generated_images.npy")
            reconstruction = np.load(run_dir / "reconstructed_images.npy")
            self.assertEqual(generated.shape, (self.n_samples, 3, 32, 32))
            self.assertEqual(reconstruction.shape, (self.n_samples, 3, 32, 32))
            self.assertTrue(np.all(np.isfinite(generated)))
            self.assertTrue(np.all(np.isfinite(reconstruction)))
        self.assertEqual(len(base_shas), 1)
        for array in base_arrays[1:]:
            np.testing.assert_array_equal(array, base_arrays[0])

        for variance in (0.001, 0.01):
            b_manifest = manifests[("B", variance)]
            c_manifest = manifests[("C", variance)]
            self.assertEqual(b_manifest["flow_id"], c_manifest["flow_id"])
            self.assertEqual(b_manifest["y_batch_id"], c_manifest["y_batch_id"])
            self.assertEqual(b_manifest["flow_id"], self.flow_b_ids[variance])
            self.assertNotEqual(
                load_manifest(self._sample_dir("A", 0.0))["flow_id"],
                b_manifest["flow_id"],
            )
            b_dir = self._sample_dir("B", variance)
            c_dir = self._sample_dir("C", variance)
            b_raw = np.load(b_dir / "raw_y.npy")
            c_raw = np.load(c_dir / "raw_y.npy")
            np.testing.assert_array_equal(b_raw, c_raw)
            c_score = np.load(c_dir / "score.npy")
            c_y = np.load(c_dir / "y_latents.npy")
            c_manifest_metrics = json.loads(
                (c_dir / "sample_metrics.json").read_text(encoding="utf-8")
            )
            self.assertTrue(c_manifest_metrics["score_finite"])
            self.assertEqual(
                c_manifest_metrics["tweedie"]["formula"],
                "y_C = y_B + sigma_iid^2 * g_theta(y_B)",
            )
            np.testing.assert_allclose(
                c_y,
                c_raw + np.float32(variance) * c_score,
                rtol=0.0,
                atol=2e-6,
            )
            with Image.open(c_dir / "paired_samples.png") as image:
                self.assertEqual(image.mode, "RGB")

        eval_root = (
            self.output_root
            / "evaluation"
            / "cifar10"
            / f"D_{self.dim}"
            / f"seed_{self.seed}"
        )
        evaluation_dirs = sorted(path for path in eval_root.iterdir() if path.is_dir())
        self.assertEqual(len(evaluation_dirs), 5)
        expected_val_ids = sorted(val_ids)
        for eval_dir in evaluation_dirs:
            self.assertTrue(verify_run(eval_dir)["ok"], msg=str(eval_dir))
            manifest = load_manifest(eval_dir)
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["dataset"], "cifar10")
            metrics = json.loads(
                (eval_dir / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertTrue(metrics["finite"])
            self.assertTrue(metrics["metrics_finite"])
            self.assertEqual(metrics["dataset"], "cifar10")
            self.assertEqual(metrics["extractor_id"], "fake_rgb_v1")
            self.assertEqual(metrics["extractor_version"], "1.0")
            self.assertEqual(
                metrics["extractor_weights_sha256"],
                self.fake_meta["weights_sha256"],
            )
            self.assertEqual(metrics["feature_dim"], 16)
            self.assertEqual(metrics["split"], "val")
            self.assertEqual(metrics["n_samples"], self.n_samples)
            self.assertEqual(metrics["n_reference_samples"], 6)
            self.assertEqual(metrics["reference"]["split"], "val")
            self.assertEqual(metrics["reference"]["sample_ids"], expected_val_ids)
            self.assertEqual(metrics["preprocessing"]["shape"], [3, 32, 32])
            self.assertEqual(metrics["generated_shape"], [4, 3, 32, 32])
            self.assertEqual(metrics["reconstruction_shape"], [4, 3, 32, 32])
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
                "fid",
                "reconstruction_fid",
            ):
                self.assertTrue(np.isfinite(metrics[key]), msg=key)
            self.assertEqual(metrics["fid"], metrics["frechet_distance"])
            self.assertEqual(
                metrics["reconstruction_fid"],
                metrics["reconstruction_frechet_distance"],
            )
            self.assertEqual(metrics["recall"], metrics["coverage"])
            self.assertGreaterEqual(metrics["precision"], 0.0)
            self.assertLessEqual(metrics["precision"], 1.0)
            self.assertGreaterEqual(metrics["recall"], 0.0)
            self.assertLessEqual(metrics["recall"], 1.0)

            # Recompute the metrics from the saved feature arrays publicly.
            recomputed = distribution_metrics(
                np.load(eval_dir / "generated_features.npy"),
                np.load(eval_dir / "reference_features.npy"),
                reconstruction_features=np.load(
                    eval_dir / "reconstruction_features.npy"
                ),
                reconstruction_reference_features=np.load(
                    eval_dir / "reconstruction_reference_features.npy"
                ),
                k=3,
                chunk_size=4,
            )
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
            ):
                self.assertAlmostEqual(metrics[key], recomputed[key], places=6)

        rows = read_manifest_tsv(self.logs_root / "cifar_pilot_job" / "manifest.tsv")
        stages = [row["stage"] for row in rows]
        for stage in ("codec", "flow", "sample", "evaluate"):
            self.assertIn(stage, stages)
        self.assertNotIn("extractor", stages)
        self.assertGreaterEqual(stages.count("flow"), 3)
        self.assertGreaterEqual(stages.count("sample"), 5)
        self.assertGreaterEqual(stages.count("evaluate"), 5)

    def test_02_summary_is_read_only_idempotent_and_records_protocol_and_cost(self):
        from PIL import Image

        report_tag = f"pilot_cifar10_D{self.dim}_seed{self.seed}"
        report_dir = self.analysis_root / report_tag
        summary_args = [
            "summary",
            "--dataset",
            "cifar10",
            "--latent-dim",
            str(self.dim),
            "--seed",
            str(self.seed),
            "--split",
            "val",
            "--png-max-images",
            "4",
            "--output-root",
            str(self.output_root),
            "--analysis-root",
            str(self.analysis_root),
        ]
        before = _snapshot_tree(self.output_root)
        code, stdout, stderr = _run_main(summary_args)
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn(report_tag, stdout)
        after_first = _snapshot_tree(self.output_root)
        if after_first != before:
            changed = sorted(
                key
                for key in set(before) | set(after_first)
                if before.get(key) != after_first.get(key)
            )
            self.fail(f"summary modified output tree: {changed[:10]}")
        first_files = {
            str(path.relative_to(report_dir)): path.read_bytes()
            for path in sorted(report_dir.rglob("*"))
            if path.is_file()
        }
        code, _, stderr = _run_main(summary_args)
        self.assertEqual(code, 0, msg=stderr)
        self.assertEqual(_snapshot_tree(self.output_root), before)
        second_files = {
            str(path.relative_to(report_dir)): path.read_bytes()
            for path in sorted(report_dir.rglob("*"))
            if path.is_file()
        }
        self.assertEqual(set(first_files), set(second_files))
        for rel_path, content in first_files.items():
            self.assertEqual(second_files[rel_path], content, msg=rel_path)

        summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["preset"], "cifar10-pilot")
        self.assertEqual(summary["dataset"], "cifar10")
        self.assertEqual(summary["D"], self.dim)
        self.assertEqual(summary["seed"], self.seed)
        self.assertEqual(summary["split"], "val")
        self.assertEqual(len(summary["rows"]), 5)
        self.assertEqual(
            {(row["group"], row["sig2_ref"]) for row in summary["rows"]},
            {
                ("A", 0.0),
                ("B", 0.001),
                ("C", 0.001),
                ("B", 0.01),
                ("C", 0.01),
            },
        )
        for row in summary["rows"]:
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
                "fid",
                "reconstruction_fid",
                "nll_per_dim",
                "target_distribution",
                "timings",
                "extractor_id",
                "extractor_version",
                "extractor_weights_sha256",
                "n_reference_samples",
            ):
                self.assertIn(key, row, msg=key)
            for key in (
                "frechet_distance",
                "precision",
                "recall",
                "coverage",
                "reconstruction_frechet_distance",
                "fid",
                "reconstruction_fid",
            ):
                self.assertTrue(np.isfinite(row[key]), msg=key)
            self.assertEqual(row["extractor_id"], "fake_rgb_v1")
            self.assertEqual(
                row["extractor_weights_sha256"],
                self.fake_meta["weights_sha256"],
            )
            self.assertEqual(row["n_reference_samples"], 6)
            for key in ("train_s", "gradient_s", "e2e_s"):
                self.assertIn(key, row["timings"])
                self.assertGreaterEqual(row["timings"][key], 0.0)
        self.assertEqual(summary["anomalies"], [])
        protocol = summary["protocol"]
        self.assertEqual(protocol["dataset"], "cifar10")
        self.assertEqual(protocol["reference_split"], "val")
        self.assertTrue(protocol["test_reserved_for_final"])
        self.assertEqual(protocol["extractor_id"], "fake_rgb_v1")
        self.assertEqual(
            protocol["extractor_weights_sha256"], self.fake_meta["weights_sha256"]
        )
        self.assertEqual(protocol["preprocessing"]["shape"], [3, 32, 32])
        self.assertEqual(protocol["n_reference_samples"], 6)
        basis = summary["validation_selection_basis"]
        self.assertEqual(basis["primary_metric"], "frechet_distance")
        self.assertEqual(basis["split"], "val")
        self.assertEqual(basis["n_samples"], self.n_samples)
        self.assertEqual(basis["variances_tested"], [0.0, 0.001, 0.01])
        cost = summary["generation_cost_estimate"]
        self.assertEqual(cost["pilot_n_samples"], self.n_samples)
        self.assertGreaterEqual(cost["recommended_n_samples"], self.n_samples)
        self.assertGreaterEqual(cost["estimated_seconds_per_sample"], 0.0)
        self.assertTrue(np.isfinite(cost["estimated_sampling_seconds"]))
        self.assertIn(cost["basis"], ("sampling_pipeline_s", "e2e_s"))
        recommendation = summary["recommendation"]
        self.assertIn(recommendation["recommended_group"], ("B", "C"))
        self.assertTrue(recommendation["recommended_positive_variances"])
        self.assertIn("recommended_sample_size", recommendation)
        self.assertGreaterEqual(len(summary["paired_grids"]), 2)
        for rel_path in summary["paired_grids"]:
            path = report_dir / rel_path
            self.assertTrue(path.is_file(), msg=str(path))
            with Image.open(path) as image:
                self.assertEqual(image.mode, "RGB")
        self.assertTrue((report_dir / "metrics_table.csv").is_file())
        csv_lines = (
            (report_dir / "metrics_table.csv")
            .read_text(encoding="utf-8")
            .strip()
            .splitlines()
        )
        self.assertEqual(len(csv_lines), 6)

    def test_03_evaluate_is_reproducible_aliases_and_missing_default_localized(self):
        sample_dir = self._sample_dir("C", 0.01)
        eval_root = (
            self.output_root
            / "evaluation"
            / "cifar10"
            / f"D_{self.dim}"
            / f"seed_{self.seed}"
        )
        original_metrics = None
        for eval_dir in eval_root.iterdir():
            metrics = json.loads(
                (eval_dir / "metrics.json").read_text(encoding="utf-8")
            )
            if metrics["sample_run_dir"] == str(sample_dir):
                original_metrics = metrics
                break
        self.assertIsNotNone(original_metrics)
        eval_ids = ["eval_cifar_recompute_a", "eval_cifar_recompute_b"]
        recomputed_metrics = []
        for eval_id in eval_ids:
            code, _, stderr = _run_main(
                [
                    "evaluate",
                    "--run-dir",
                    str(sample_dir),
                    "--eval-id",
                    eval_id,
                    "--extractor-dir",
                    str(self.fake_extractor_dir),
                    "--pr-k",
                    "3",
                    "--chunk-size",
                    "4",
                    "--batch-size",
                    "4",
                    "--output-root",
                    str(self.output_root),
                    "--logs-root",
                    str(self.logs_root),
                    "--job-tag",
                    "cifar_eval_job",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(code, 0, msg=stderr)
            eval_dir = self.layout.evaluation_dir(
                "cifar10", self.dim, self.seed, eval_id
            )
            self.assertTrue(verify_run(eval_dir)["ok"])
            recomputed_metrics.append(
                json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
            )
        for key in (
            "frechet_distance",
            "precision",
            "recall",
            "coverage",
            "reconstruction_frechet_distance",
            "fid",
            "reconstruction_fid",
        ):
            self.assertEqual(
                recomputed_metrics[0][key], recomputed_metrics[1][key], msg=key
            )
            self.assertAlmostEqual(
                recomputed_metrics[0][key], original_metrics[key], places=6, msg=key
            )
        self.assertEqual(
            recomputed_metrics[0]["fid"],
            recomputed_metrics[0]["frechet_distance"],
        )
        self.assertEqual(
            recomputed_metrics[0]["reconstruction_fid"],
            recomputed_metrics[0]["reconstruction_frechet_distance"],
        )

        # CIFAR evaluate defaults to the fixed Inception extractor dir; when it
        # is absent the failure is localized to the evaluation run directory.
        missing_root = self.tmp / "missing_default_outputs"
        code, _, stderr = _run_main(
            [
                "evaluate",
                "--run-dir",
                str(sample_dir),
                "--eval-id",
                "eval_missing_cifar_extractor",
                "--output-root",
                str(missing_root),
                "--logs-root",
                str(self.tmp / "missing_default_logs"),
                "--job-tag",
                "cifar_missing_eval_job",
                "--device",
                "cpu",
            ]
        )
        self.assertNotEqual(code, 0)
        failed_dir = Layout(missing_root).evaluation_dir(
            "cifar10", self.dim, self.seed, "eval_missing_cifar_extractor"
        )
        failed_manifest = load_manifest(failed_dir)
        self.assertEqual(failed_manifest["status"], "failed")
        self.assertIn(str(failed_dir), failed_manifest["reason"])
        expected_extractor_dir = Layout(missing_root).extractor_dir(
            CIFAR10_INCEPTION_EXTRACTOR_ID
        )
        self.assertIn(str(expected_extractor_dir), failed_manifest["reason"])
        self.assertTrue(verify_run(failed_dir)["ok"])
        self.assertIn(str(failed_dir), stderr)


if __name__ == "__main__":
    unittest.main()
