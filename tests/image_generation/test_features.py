"""Tests for the frozen MNIST feature extractor and its CLI."""

from __future__ import annotations

import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch

from image_generation.artifacts import (
    Layout,
    load_manifest,
    read_manifest_tsv,
    verify_run,
)
from image_generation.cli import main
from image_generation.common import sha256_file
from image_generation.features import (
    EXTRACTOR_VERSION,
    MNIST_EXTRACTOR_ID,
    ExtractorError,
    MNISTCNNConfig,
    extract_features,
    load_extractor,
    save_extractor,
    train_mnist_extractor,
)


def _run_main(args: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(args)
    return code, stdout.getvalue(), stderr.getvalue()


def _write_idx_images(path: Path, images: np.ndarray) -> None:
    n, rows, cols = images.shape
    header = struct.pack(">IIII", 0x00000803, n, rows, cols)
    path.write_bytes(header + np.ascontiguousarray(images, dtype=np.uint8).tobytes())


def _write_idx_labels(path: Path, labels: np.ndarray) -> None:
    n = len(labels)
    header = struct.pack(">II", 0x00000801, n)
    path.write_bytes(header + np.ascontiguousarray(labels, dtype=np.uint8).tobytes())


def _write_synthetic_mnist(
    data_root: Path, *, n_train: int = 40, n_test: int = 12, seed: int = 0
) -> None:
    rng = np.random.default_rng(seed)
    raw = data_root / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    _write_idx_images(
        raw / "train-images-idx3-ubyte",
        rng.integers(0, 256, size=(n_train, 28, 28), dtype=np.uint8),
    )
    _write_idx_labels(
        raw / "train-labels-idx1-ubyte",
        np.arange(n_train, dtype=np.uint8) % 10,
    )
    _write_idx_images(
        raw / "t10k-images-idx3-ubyte",
        rng.integers(0, 256, size=(n_test, 28, 28), dtype=np.uint8),
    )
    _write_idx_labels(
        raw / "t10k-labels-idx1-ubyte",
        np.arange(n_test, dtype=np.uint8) % 10,
    )


def _synthetic_images(n: int, *, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((n, 1, 28, 28), dtype=np.float32)


class ExtractorLibraryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        cls.train_images = rng.random((24, 1, 28, 28), dtype=np.float32)
        cls.train_labels = np.arange(24, dtype=np.int64) % 10
        cls.val_images = rng.random((8, 1, 28, 28), dtype=np.float32)
        cls.val_labels = np.arange(8, dtype=np.int64) % 10
        cls.test_images = rng.random((6, 1, 28, 28), dtype=np.float32)
        cls.test_labels = np.arange(6, dtype=np.int64) % 10
        cls.trained = train_mnist_extractor(
            cls.train_images,
            cls.train_labels,
            cls.val_images,
            cls.val_labels,
            test_images=cls.test_images,
            test_labels=cls.test_labels,
            epochs=2,
            batch_size=8,
            learning_rate=1e-2,
            seed=3,
            device="cpu",
            split_id="unit_split",
        )

    def test_training_freezes_model_uses_validation_and_reports_test(self):
        result = self.trained
        self.assertEqual(result.model.config.feature_dim, 128)
        self.assertEqual(result.model.config.input_shape, (1, 28, 28))
        self.assertEqual(len(result.history), 2)
        self.assertFalse(result.model.training)
        for parameter in result.model.parameters():
            self.assertFalse(parameter.requires_grad)
        self.assertGreaterEqual(result.best_val_accuracy, 0.0)
        self.assertLessEqual(result.best_val_accuracy, 1.0)
        self.assertTrue(np.isfinite(result.best_val_loss))
        self.assertGreaterEqual(result.train_seconds, 0.0)
        meta = result.metadata
        self.assertEqual(meta["extractor_id"], MNIST_EXTRACTOR_ID)
        self.assertEqual(meta["version"], EXTRACTOR_VERSION)
        self.assertEqual(meta["dataset"], "mnist")
        self.assertEqual(meta["feature_dim"], 128)
        self.assertEqual(meta["best_epoch"], result.best_epoch)
        self.assertAlmostEqual(
            meta["val_accuracy"], result.best_val_accuracy, places=12
        )
        self.assertAlmostEqual(
            meta["best_val_accuracy"], result.best_val_accuracy, places=12
        )
        self.assertIn("test_accuracy", meta)
        self.assertIn("test_loss", meta)
        self.assertTrue(np.isfinite(meta["test_accuracy"]))
        self.assertTrue(np.isfinite(meta["test_loss"]))
        self.assertEqual(meta["n_train"], 24)
        self.assertEqual(meta["n_val"], 8)
        self.assertEqual(meta["n_test"], 6)
        self.assertEqual(meta["split_id"], "unit_split")
        self.assertEqual(meta["validation_metric"], "val_accuracy_then_val_loss")
        self.assertEqual(len(meta["weights_hash"]), 64)
        preprocessing = meta["preprocessing"]
        self.assertEqual(preprocessing["input_layout"], "NCHW")
        self.assertEqual(preprocessing["input_dtype"], "float32")
        self.assertEqual(preprocessing["input_range"], "[0, 1]")
        self.assertEqual(preprocessing["shape"], [1, 28, 28])
        self.assertIn("codec", preprocessing["input_convention"])
        self.assertEqual(preprocessing["normalization"]["mean"], [0.1307])
        self.assertEqual(preprocessing["normalization"]["std"], [0.3081])
        best_history = min(
            result.history,
            key=lambda entry: (
                -entry["val_accuracy"],
                entry["val_loss"],
                entry["epoch"],
            ),
        )
        self.assertEqual(best_history["epoch"], result.best_epoch)
        for entry in result.history:
            for key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy"):
                self.assertTrue(np.isfinite(entry[key]), msg=key)

    def test_save_load_extract_reproduces_features_and_validates_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "mnist_cnn_v1"
            metadata = save_extractor(
                directory, self.trained.model, self.trained.metadata
            )
            self.assertTrue((directory / "weights.pt").is_file())
            self.assertTrue((directory / "meta.json").is_file())
            self.assertEqual(
                metadata["weights_sha256"], sha256_file(directory / "weights.pt")
            )
            self.assertEqual(len(metadata["weights_sha256"]), 64)
            on_disk = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["extractor_id"], MNIST_EXTRACTOR_ID)
            self.assertEqual(on_disk["weights_sha256"], metadata["weights_sha256"])
            self.assertEqual(on_disk["preprocessing"]["shape"], [1, 28, 28])

            loaded = load_extractor(
                directory,
                device="cpu",
                expected_extractor_id=MNIST_EXTRACTOR_ID,
                expected_dataset="mnist",
            )
            self.assertEqual(loaded.extractor_id, MNIST_EXTRACTOR_ID)
            self.assertEqual(loaded.version, EXTRACTOR_VERSION)
            self.assertEqual(loaded.feature_dim, 128)
            self.assertEqual(loaded.weights_sha256, metadata["weights_sha256"])
            features = loaded.extract(self.val_images[:5], batch_size=2, context="unit")
            self.assertEqual(features.shape, (5, 128))
            self.assertEqual(features.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(features)))
            np.testing.assert_array_equal(
                features, extract_features(loaded, self.val_images[:5], batch_size=2)
            )

            mean = np.float32(0.1307)
            std = np.float32(0.3081)
            normalized = torch.from_numpy(
                ((self.val_images[:5] - mean) / std).astype(np.float32)
            )
            with torch.no_grad():
                direct = self.trained.model.features(normalized).numpy()
            np.testing.assert_allclose(features, direct, rtol=0.0, atol=1e-6)

            with self.assertRaises(ExtractorError):
                loaded.extract(self.val_images[:2, 0], context="bad rank")
            bad = self.val_images[:2].copy()
            bad[0, 0, 0, 0] = np.nan
            with self.assertRaises(ExtractorError) as raised:
                loaded.extract(bad, context="bad feature input")
            self.assertIn("non-finite", str(raised.exception))
            out_of_range = self.val_images[:1] * 255.0
            with self.assertRaises(ExtractorError):
                loaded.extract(out_of_range, context="out of range")

            with self.assertRaises(ExtractorError) as raised:
                load_extractor(directory, expected_extractor_id="other_extractor")
            self.assertIn("extractor_id mismatch", str(raised.exception))

    def test_generic_extract_features_accepts_custom_extractor(self):
        class FakeExtractor:
            def extract(self, images, *, batch_size=1, context="fake"):
                array = np.asarray(images)
                return np.full((len(array), 3), 0.5, dtype=np.float32)

        features = extract_features(FakeExtractor(), self.val_images[:4])
        self.assertEqual(features.shape, (4, 3))
        self.assertTrue(np.all(features == 0.5))

    def test_load_extractor_reports_missing_and_corrupt_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "absent"
            with self.assertRaises(ExtractorError) as raised:
                load_extractor(missing)
            self.assertIn(str(missing), str(raised.exception))

            directory = Path(tmp) / "extractor"
            save_extractor(directory, self.trained.model, self.trained.metadata)
            weights = directory / "weights.pt"
            meta_path = directory / "meta.json"

            meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ExtractorError) as raised:
                load_extractor(directory)
            self.assertIn(str(meta_path), str(raised.exception))
            meta_path.write_text(json.dumps(meta_payload), encoding="utf-8")

            original = weights.read_bytes()
            weights.write_bytes(original + b"corrupt")
            with self.assertRaises(ExtractorError) as raised:
                load_extractor(directory)
            message = str(raised.exception)
            self.assertIn(str(weights), message)
            self.assertIn("weights sha256 mismatch", message)

            weights.write_bytes(original)
            weights.unlink()
            with self.assertRaises(ExtractorError) as raised:
                load_extractor(directory)
            self.assertIn(str(weights), str(raised.exception))
            self.assertIn("missing", str(raised.exception).lower())

            # Recreate a checkpoint whose weights contain NaN but whose file
            # sha256 metadata was updated; the state dict finite check must catch it.
            save_extractor(directory, self.trained.model, self.trained.metadata)
            payload = torch.load(weights, map_location="cpu", weights_only=True)
            tensor_key = min(payload["state_dict"])
            payload["state_dict"][tensor_key] = payload["state_dict"][
                tensor_key
            ].clone()
            payload["state_dict"][tensor_key].view(-1)[0] = float("nan")
            torch.save(payload, weights)
            broken_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            broken_meta["weights_sha256"] = sha256_file(weights)
            meta_path.write_text(json.dumps(broken_meta), encoding="utf-8")
            with self.assertRaises(ExtractorError) as raised:
                load_extractor(directory)
            self.assertIn("non-finite", str(raised.exception))
            self.assertIn(tensor_key, str(raised.exception))

    def test_training_rejects_invalid_labels_and_inputs(self):
        with self.assertRaises(ExtractorError):
            train_mnist_extractor(
                self.train_images[:4],
                np.array([0, 1, 2, 99]),
                self.val_images[:4],
                self.val_labels[:4],
                epochs=1,
                batch_size=2,
                device="cpu",
            )
        with self.assertRaises(ExtractorError):
            train_mnist_extractor(
                self.train_images[:4],
                self.train_labels[:3],
                self.val_images[:4],
                self.val_labels[:4],
                epochs=1,
                batch_size=2,
                device="cpu",
            )
        bad_images = self.train_images[:4].copy()
        bad_images[0, 0, 0, 0] = np.nan
        with self.assertRaises(ExtractorError) as raised:
            train_mnist_extractor(
                bad_images,
                self.train_labels[:4],
                self.val_images[:4],
                self.val_labels[:4],
                epochs=1,
                batch_size=2,
                device="cpu",
            )
        self.assertIn("non-finite", str(raised.exception))
        with self.assertRaises(ExtractorError):
            train_mnist_extractor(
                self.train_images[:4],
                self.train_labels[:4],
                self.val_images[:4],
                self.val_labels[:4],
                config=MNISTCNNConfig(feature_dim=0),
                epochs=1,
                batch_size=2,
                device="cpu",
            )


class ExtractorCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.data_root = cls.tmp / "data"
        _write_synthetic_mnist(cls.data_root, n_train=40, n_test=8)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _args(self, output_root: Path, logs_root: Path, extra: list[str] | None = None):
        args = [
            "prepare-extractor",
            "--dataset",
            "mnist",
            "--seed",
            "0",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--learning-rate",
            "0.01",
            "--max-train-samples",
            "12",
            "--max-val-samples",
            "4",
            "--max-test-samples",
            "4",
            "--data-root",
            str(self.data_root),
            "--output-root",
            str(output_root),
            "--logs-root",
            str(logs_root),
            "--job-tag",
            "extractor_job",
            "--device",
            "cpu",
        ]
        if extra:
            args.extend(extra)
        return args

    def test_prepare_extractor_cli_writes_frozen_auditable_artifacts(self):
        output_root = self.tmp / "cli_outputs"
        logs_root = self.tmp / "cli_logs"
        code, stdout, stderr = _run_main(self._args(output_root, logs_root))
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn(MNIST_EXTRACTOR_ID, stdout)
        layout = Layout(output_root)
        extractor_dir = layout.extractor_dir(MNIST_EXTRACTOR_ID)
        for name in (
            "weights.pt",
            "meta.json",
            "metrics.json",
            "training_history.json",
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
        self.assertEqual(manifest["stage"], "extractor")
        self.assertEqual(manifest["extractor_id"], MNIST_EXTRACTOR_ID)
        self.assertEqual(manifest["dataset"], "mnist")
        self.assertEqual(manifest["run_id"], MNIST_EXTRACTOR_ID)
        self.assertEqual(manifest["n_train"], 12)
        self.assertEqual(manifest["n_val"], 4)
        self.assertEqual(manifest["n_test"], 4)
        for key in ("val_accuracy", "test_accuracy"):
            self.assertIn(key, manifest)
            self.assertTrue(np.isfinite(manifest[key]))
        self.assertEqual(len(manifest["weights_sha256"]), 64)
        rows = read_manifest_tsv(logs_root / "extractor_job" / "manifest.tsv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["stage"], "extractor")
        self.assertEqual(rows[0]["extractor_id"], MNIST_EXTRACTOR_ID)
        self.assertEqual(rows[0]["status"], "ok")

        meta = json.loads((extractor_dir / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["extractor_id"], MNIST_EXTRACTOR_ID)
        self.assertEqual(meta["version"], EXTRACTOR_VERSION)
        self.assertIn("val_accuracy", meta)
        self.assertIn("test_accuracy", meta)
        self.assertIn("preprocessing", meta)
        self.assertEqual(
            meta["weights_sha256"], sha256_file(extractor_dir / "weights.pt")
        )
        loaded = load_extractor(extractor_dir, device="cpu")
        images = _synthetic_images(3, seed=5)
        first = loaded.extract(images, batch_size=2)
        second = loaded.extract(images, batch_size=2)
        self.assertEqual(first.shape, (3, 128))
        self.assertTrue(np.all(np.isfinite(first)))
        np.testing.assert_array_equal(first, second)

        manifest_before = (extractor_dir / "manifest.json").read_text(encoding="utf-8")
        skip_code, skip_out, skip_err = _run_main(
            self._args(output_root, logs_root, extra=["--skip-existing"])
        )
        self.assertEqual(skip_code, 0, msg=skip_err)
        self.assertIn("skipping", skip_out)
        self.assertEqual(
            (extractor_dir / "manifest.json").read_text(encoding="utf-8"),
            manifest_before,
        )
        self.assertEqual(
            len(read_manifest_tsv(logs_root / "extractor_job" / "manifest.tsv")), 1
        )
        rerun_code, _, rerun_err = _run_main(self._args(output_root, logs_root))
        self.assertNotEqual(rerun_code, 0)
        self.assertIn(str(extractor_dir), rerun_err)

    def test_prepare_extractor_cli_failure_is_localized(self):
        missing_data = self.tmp / "no_data_here"
        output_root = self.tmp / "fail_outputs"
        logs_root = self.tmp / "fail_logs"
        args = self._args(output_root, logs_root)
        root_index = args.index("--data-root")
        args[root_index + 1] = str(missing_data)
        code, _, stderr = _run_main(args)
        self.assertNotEqual(code, 0)
        extractor_dir = Layout(output_root).extractor_dir(MNIST_EXTRACTOR_ID)
        manifest = load_manifest(extractor_dir)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["exit_code"], 1)
        self.assertIn(str(missing_data), manifest["reason"])
        self.assertIn(str(extractor_dir), manifest["reason"])
        self.assertIn(str(extractor_dir), stderr)
        self.assertTrue(verify_run(extractor_dir)["ok"])


if __name__ == "__main__":
    unittest.main()
