"""Tests for the cached memory-check training/held-out reference."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from image_generation.common import sha256_file
from image_generation.memory_cache import (
    MemoryCacheError,
    load_memory_reference_cache,
    load_or_build_memory_reference,
)
from image_generation.neighbors import nearest_neighbor_search
from tests.image_generation._fake_extractor import (
    load_fake_extractor,
    save_fake_rgb_extractor,
)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    snapshot: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(root))
            snapshot[rel] = (path.stat().st_mtime_ns, sha256_file(path))
    return snapshot


class CountingExtractor:
    def __init__(self, inner) -> None:
        self.inner = inner
        self.extract_calls = 0
        self.extracted_rows = 0

    @property
    def extractor_id(self) -> str:
        return self.inner.extractor_id

    @property
    def version(self) -> str:
        return self.inner.version

    @property
    def feature_dim(self) -> int:
        return int(self.inner.feature_dim)

    @property
    def preprocessing(self) -> dict:
        return dict(self.inner.preprocessing)

    @property
    def weights_hash(self) -> str:
        return self.inner.weights_hash

    @property
    def weights_sha256(self) -> str:
        return self.inner.weights_sha256

    def extract(self, images, *, batch_size: int = 256, context: str = ""):
        self.extract_calls += 1
        array = np.asarray(images)
        self.extracted_rows += len(array)
        return self.inner.extract(array, batch_size=batch_size, context=context)


class MemoryReferenceCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.output_root = self.tmp / "outputs"
        rng = np.random.default_rng(7)
        self.train_images = rng.random((10, 3, 8, 8), dtype=np.float32)
        self.heldout_images = rng.random((4, 3, 8, 8), dtype=np.float32)
        self.train_ids = np.arange(100, 110, dtype=np.int64)
        self.heldout_ids = np.arange(200, 204, dtype=np.int64)
        self.splits = {
            "train_images": self.train_images,
            "train_ids": self.train_ids,
            "heldout_images": self.heldout_images,
            "heldout_ids": self.heldout_ids,
            "split_id": "toy_split",
            "split_seed": 1224,
            "val_fraction": 0.1,
            "max_samples": {"train": None, "val": None, "test": None},
            "max_train_samples": None,
            "train_subset_seed": 3,
            "n_train_loaded": 10,
            "n_train_selected": 10,
            "n_heldout": 4,
            "data_root": str(self.tmp),
        }
        self.extractor_dir = self.tmp / "fake_rgb"
        self.meta = save_fake_rgb_extractor(
            self.extractor_dir,
            extractor_id="fake_rgb_v1",
            dataset="cifar10",
            feature_dim=5,
            seed=3,
            input_shape=(3, 8, 8),
        )
        self.inner = load_fake_extractor(
            self.extractor_dir,
            expected_extractor_id="fake_rgb_v1",
            expected_dataset="cifar10",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self, extractor: CountingExtractor, *, rebuild_corrupt: bool = True):
        return load_or_build_memory_reference(
            cache_root=self.output_root,
            dataset="cifar10",
            split="val",
            splits=self.splits,
            splits_metadata_sha256="splits-meta-sha",
            extractor=extractor,
            heldout_features=None,
            batch_size=3,
            chunk_size=2,
            rebuild_corrupt=rebuild_corrupt,
            context="unit memory cache",
        )

    def test_cache_created_reused_validated_and_matches_exact_results(self) -> None:
        first_extractor = CountingExtractor(self.inner)
        first = self._build(first_extractor)
        self.assertEqual(first.cache_status, "created")
        self.assertEqual(first_extractor.extract_calls, 2)
        self.assertEqual(first_extractor.extracted_rows, 14)
        self.assertTrue(
            str(first.cache_dir).startswith(
                str(self.output_root / "cache" / "memory" / "cifar10" / "fake_rgb_v1")
            )
        )
        self.assertTrue((first.cache_dir / "meta.json").is_file())
        metadata = json.loads(
            (first.cache_dir / "meta.json").read_text(encoding="utf-8")
        )
        for key in (
            "dataset",
            "split",
            "extractor_id",
            "extractor_weights_hash",
            "extractor_weights_sha256",
            "extractor_preprocessing_sha256",
            "splits_metadata_sha256",
            "max_train_samples",
            "train_subset_seed",
        ):
            self.assertIn(key, metadata["cache_key"])
        self.assertEqual(metadata["cache_key"]["dataset"], "cifar10")
        self.assertEqual(metadata["cache_key"]["extractor_id"], "fake_rgb_v1")
        self.assertEqual(metadata["cache_key"]["split"], "val")
        self.assertEqual(
            metadata["files"]["train_features"]["sha256"],
            sha256_file(first.cache_dir / "train_features.npy"),
        )
        self.assertEqual(metadata["n_train"], 10)
        self.assertEqual(metadata["n_heldout"], 4)

        expected_train = self.inner.extract(self.train_images, batch_size=3)
        expected_heldout = self.inner.extract(self.heldout_images, batch_size=3)
        np.testing.assert_array_equal(first.train_features, expected_train)
        np.testing.assert_array_equal(first.heldout_features, expected_heldout)
        expected_nn = nearest_neighbor_search(expected_heldout, expected_train, k=1)
        np.testing.assert_array_equal(
            first.heldout_distances, expected_nn["distances"][:, 0]
        )
        np.testing.assert_array_equal(
            first.heldout_neighbor_indices, expected_nn["indices"][:, 0]
        )
        np.testing.assert_array_equal(
            first.heldout_neighbor_ids,
            self.train_ids[expected_nn["indices"][:, 0]],
        )

        snapshot = _snapshot_tree(first.cache_dir)
        second_extractor = CountingExtractor(self.inner)
        second = self._build(second_extractor)
        self.assertEqual(second.cache_status, "hit")
        self.assertEqual(second_extractor.extract_calls, 0)
        self.assertEqual(second_extractor.extracted_rows, 0)
        self.assertEqual(second.cache_key_sha256, first.cache_key_sha256)
        np.testing.assert_array_equal(second.train_features, first.train_features)
        np.testing.assert_array_equal(second.heldout_features, first.heldout_features)
        np.testing.assert_array_equal(second.heldout_distances, first.heldout_distances)
        np.testing.assert_array_equal(
            second.heldout_neighbor_ids, first.heldout_neighbor_ids
        )
        self.assertEqual(_snapshot_tree(first.cache_dir), snapshot)

        # A different extractor weight hash gets a separate cache entry.
        other_dir = self.tmp / "fake_rgb_other"
        save_fake_rgb_extractor(
            other_dir,
            extractor_id="fake_rgb_v1",
            dataset="cifar10",
            feature_dim=5,
            seed=99,
            input_shape=(3, 8, 8),
        )
        other_inner = load_fake_extractor(
            other_dir,
            expected_extractor_id="fake_rgb_v1",
            expected_dataset="cifar10",
        )
        other = self._build(CountingExtractor(other_inner))
        self.assertEqual(other.cache_status, "created")
        self.assertNotEqual(other.cache_dir, first.cache_dir)
        self.assertEqual(other.metadata["cache_key"]["split"], "val")

    def test_corrupt_cache_is_detected_and_rebuilt(self) -> None:
        first = self._build(CountingExtractor(self.inner))
        train_path = first.cache_dir / "train_features.npy"
        train_path.write_bytes(b"corrupt cache payload")
        key_payload = first.metadata["cache_key"]
        with self.assertRaises(MemoryCacheError):
            load_memory_reference_cache(
                first.cache_dir,
                key_payload=key_payload,
                key_sha256=first.cache_key_sha256,
            )
        with self.assertRaises(MemoryCacheError):
            self._build(CountingExtractor(self.inner), rebuild_corrupt=False)
        rebuild_extractor = CountingExtractor(self.inner)
        rebuilt = self._build(rebuild_extractor)
        self.assertEqual(rebuilt.cache_status, "rebuilt")
        self.assertIsNotNone(rebuilt.cache_error)
        self.assertIn("sha256", str(rebuilt.cache_error))
        self.assertEqual(rebuild_extractor.extract_calls, 2)
        np.testing.assert_array_equal(rebuilt.train_features, first.train_features)
        np.testing.assert_array_equal(
            rebuilt.heldout_distances, first.heldout_distances
        )
        hit_extractor = CountingExtractor(self.inner)
        hit = self._build(hit_extractor)
        self.assertEqual(hit.cache_status, "hit")
        self.assertEqual(hit_extractor.extract_calls, 0)

        # Corrupt metadata and mismatched expected keys are also rejected.
        (first.cache_dir / "meta.json").write_text("{corrupt", encoding="utf-8")
        with self.assertRaises(MemoryCacheError):
            load_memory_reference_cache(
                first.cache_dir,
                key_payload=key_payload,
                key_sha256=first.cache_key_sha256,
            )
        rebuilt_meta = self._build(CountingExtractor(self.inner))
        self.assertEqual(rebuilt_meta.cache_status, "rebuilt")
        wrong_key = dict(key_payload)
        wrong_key["split"] = "test"
        with self.assertRaises(MemoryCacheError):
            load_memory_reference_cache(
                first.cache_dir,
                key_payload=wrong_key,
                key_sha256=first.cache_key_sha256,
            )


if __name__ == "__main__":
    unittest.main()
