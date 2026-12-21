"""Unit tests for the locked MNIST full protocol and matrix expansion."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from image_generation.artifacts import Layout
from image_generation.common import sha256_file
from image_generation.data import DEFAULT_DATA_ROOT
from image_generation.flows import default_flow_id
from image_generation.protocol import (
    MNIST_FULL_ALPHAS,
    MNIST_FULL_DIMS,
    MNIST_FULL_INITIAL_VARIANCES,
    MNIST_FULL_MATCH_MODES,
    MNIST_FULL_SEEDS,
    PROTOCOL_NAME,
    ProtocolError,
    build_mnist_full_plan,
    build_mnist_protocol,
    ensure_mnist_protocol,
    load_protocol,
    select_geometry_summary,
    shard_matrix_pairs,
    write_protocol,
)
from image_generation.sampling import (
    make_base_batch_id,
    make_sample_artifact_id,
    make_sample_run_id,
    make_y_batch_id,
)


class ProtocolLockTest(unittest.TestCase):
    def test_default_protocol_locks_ticket_parameters(self) -> None:
        protocol = build_mnist_protocol()
        self.assertEqual(protocol["schema_version"], 1)
        self.assertEqual(protocol["protocol_name"], PROTOCOL_NAME)
        self.assertEqual(protocol["preset"], "mnist-full")
        self.assertEqual(protocol["dataset"], "mnist")
        self.assertEqual(protocol["dims"], list(MNIST_FULL_DIMS))
        self.assertEqual(protocol["seeds"], list(MNIST_FULL_SEEDS))
        self.assertEqual(protocol["variances"], list(MNIST_FULL_INITIAL_VARIANCES))
        self.assertEqual(protocol["match_modes"], list(MNIST_FULL_MATCH_MODES))
        self.assertEqual(protocol["alphas"], list(MNIST_FULL_ALPHAS))
        self.assertEqual(protocol["variances_source"]["source"], "initial_grid")
        self.assertEqual(protocol["evaluation"]["n_samples"], 1024)
        self.assertEqual(
            protocol["evaluation"]["n_samples_source"]["source"],
            "protocol_default",
        )
        self.assertEqual(protocol["evaluation"]["pr_k"], 3)
        self.assertEqual(protocol["evaluation"]["reference_split"], "val")
        self.assertTrue(protocol["evaluation"]["memory_check"])
        self.assertTrue(protocol["training"]["eval_memory_check"])
        self.assertAlmostEqual(protocol["evaluation"]["memory_quantile"], 0.05)
        self.assertEqual(protocol["evaluation"]["memory_max_cases"], 10)
        self.assertIsNone(protocol["evaluation"]["memory_train_samples"])
        self.assertEqual(protocol["extractor"]["id"], "mnist_cnn_v1")
        self.assertIn("preprocessing", protocol["extractor"])
        self.assertTrue(protocol["extractor"]["preprocessing"])
        self.assertEqual(protocol["split"]["split_seed"], 1224)
        self.assertAlmostEqual(protocol["split"]["val_fraction"], 0.1)
        self.assertEqual(protocol["split"]["selection_split"], "val")
        self.assertEqual(protocol["split"]["final_evaluation_split"], "test")
        self.assertTrue(protocol["split"]["test_only_final"])
        self.assertEqual(protocol["split"]["test_evaluation_flag"], "--evaluate-test")
        self.assertEqual(protocol["geometry"]["rounding_rule"], "round")
        self.assertEqual(protocol["geometry"]["k_values"], [16, 32, 64])
        self.assertEqual(protocol["geometry"]["reference_k"], 64)
        self.assertAlmostEqual(protocol["geometry"]["val_quantile"], 0.95)
        self.assertAlmostEqual(protocol["geometry"]["relative_tolerance"], 1e-6)
        self.assertTrue(protocol["geometry"]["exclude_self_by_sample_id"])
        self.assertEqual(protocol["geometry"]["latent_bank_split"], "train")
        fallback = protocol["geometry"]["fallback_rules"]
        self.assertEqual(
            fallback["reasons"],
            ["too_far", "rank_deficient", "unstable", "no_normal_space"],
        )
        self.assertEqual(fallback["action"], "keep_raw_y")
        self.assertTrue(fallback["counted_in_total"])
        self.assertEqual(fallback["threshold_split"], "val")
        self.assertEqual(
            protocol["evaluation"]["fallback_policy"],
            "keep_fallback_samples_in_total",
        )
        self.assertEqual(str(protocol["data_root"]), str(DEFAULT_DATA_ROOT))
        self.assertEqual(protocol["training"]["flow_epochs"], 10)
        self.assertEqual(protocol["training"]["codec_epochs"], 10)
        self.assertEqual(protocol["training"]["extractor_epochs"], 10)
        self.assertTrue(protocol["selection"]["git_commit"])
        self.assertTrue(protocol["selection"]["locked_at"])
        self.assertIsNone(protocol["selection"]["pilot_reference"])
        self.assertTrue(protocol["selection"]["rationale"])
        self.assertEqual(
            protocol["selection"]["variances_source"], protocol["variances_source"]
        )

    def test_explicit_overrides_are_recorded_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            protocol = build_mnist_protocol(
                dims="4",
                seeds=[0],
                variances="0,0.01",
                match_modes="matched_energy",
                alphas="0,1",
                n_samples=8,
                geometry_k_values="6,12",
                geometry_reference_k=6,
                runtime_overrides={"max_train_samples": 12},
            )
            self.assertEqual(protocol["dims"], [4])
            self.assertEqual(protocol["seeds"], [0])
            self.assertEqual(protocol["variances"], [0.0, 0.01])
            self.assertEqual(protocol["match_modes"], ["matched_energy"])
            self.assertEqual(protocol["alphas"], [0.0, 1.0])
            self.assertEqual(protocol["evaluation"]["n_samples"], 8)
            self.assertEqual(protocol["geometry"]["k_values"], [6, 12])
            self.assertEqual(protocol["geometry"]["reference_k"], 6)
            self.assertEqual(protocol["runtime_overrides"], {"max_train_samples": 12})
            for key in (
                "dims_source",
                "seeds_source",
                "variances_source",
                "match_modes_source",
                "alphas_source",
                "geometry_source",
            ):
                self.assertEqual(protocol[key]["source"], "cli_override", msg=key)
            self.assertEqual(
                protocol["evaluation"]["n_samples_source"]["source"], "cli_override"
            )
            path = Path(tmp) / "protocol.json"
            write_protocol(path, protocol)
            loaded = load_protocol(path)
            self.assertEqual(loaded, protocol)
            with self.assertRaises(ProtocolError):
                build_mnist_protocol(geometry_k_values="6,12", geometry_reference_k=99)
            bad = dict(protocol)
            bad["dataset"] = "cifar10"
            bad_path = Path(tmp) / "bad.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ProtocolError):
                load_protocol(bad_path)
            with self.assertRaises(ProtocolError):
                load_protocol(Path(tmp) / "missing.json")

    def test_pilot_recommendation_is_referenced_and_traceable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            analysis_root = Path(tmp) / "analysis"
            pilot_dir = analysis_root / "pilot_mnist_D32_seed0"
            pilot_dir.mkdir(parents=True)
            pilot_summary = {
                "preset": "mnist-pilot",
                "dataset": "mnist",
                "D": 32,
                "seed": 0,
                "split": "val",
                "recommendation": {
                    "recommended_variance": 0.01,
                    "recommended_group": "C",
                    "recommended_positive_variances": [0.001, 0.01],
                    "recommended_sample_size": {
                        "pilot_n_samples": 256,
                        "recommended_n_samples": 512,
                    },
                    "negative_results": [],
                },
            }
            pilot_path = pilot_dir / "summary.json"
            pilot_path.write_text(json.dumps(pilot_summary), encoding="utf-8")
            protocol = build_mnist_protocol(analysis_root=analysis_root)
            self.assertEqual(protocol["variances"], [0.0, 0.001, 0.01])
            self.assertEqual(
                protocol["variances_source"]["source"], "pilot_recommendation"
            )
            self.assertEqual(
                protocol["variances_source"]["pilot_summary"], str(pilot_path)
            )
            self.assertEqual(
                protocol["variances_source"]["pilot_sha256"], sha256_file(pilot_path)
            )
            self.assertEqual(protocol["evaluation"]["n_samples"], 512)
            self.assertEqual(
                protocol["evaluation"]["n_samples_source"]["source"],
                "pilot_recommendation",
            )
            reference = protocol["selection"]["pilot_reference"]
            self.assertEqual(reference["path"], str(pilot_path))
            self.assertEqual(reference["sha256"], sha256_file(pilot_path))
            self.assertEqual(reference["recommended_variance"], 0.01)
            self.assertEqual(reference["recommended_group"], "C")

            override = build_mnist_protocol(
                analysis_root=analysis_root,
                variances="0,0.001,0.002",
                n_samples=16,
            )
            self.assertEqual(override["variances"], [0.0, 0.001, 0.002])
            self.assertEqual(override["variances_source"]["source"], "cli_override")
            self.assertEqual(override["evaluation"]["n_samples"], 16)
            self.assertEqual(
                override["evaluation"]["n_samples_source"]["source"], "cli_override"
            )
            # The pilot reference is still recorded for traceability.
            self.assertIsNotNone(override["selection"]["pilot_reference"])

    def test_ensure_protocol_locks_existing_file_and_rejects_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            layout = Layout(Path(tmp) / "outputs")
            protocol = build_mnist_protocol(dims="4", seeds=[0], variances="0,0.01")
            stored, created = ensure_mnist_protocol(layout, protocol)
            self.assertTrue(created)
            path = layout.protocol_path(PROTOCOL_NAME)
            self.assertTrue(path.is_file())
            before = path.read_bytes()
            mtime = path.stat().st_mtime_ns
            again = build_mnist_protocol(dims="4", seeds=[0], variances="0,0.01")
            stored_again, created_again = ensure_mnist_protocol(layout, again)
            self.assertFalse(created_again)
            self.assertEqual(
                stored_again["selection"]["locked_at"], stored["selection"]["locked_at"]
            )
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(path.stat().st_mtime_ns, mtime)
            mismatch = build_mnist_protocol(dims="4", seeds=[0], variances="0,0.02")
            with self.assertRaises(ProtocolError):
                ensure_mnist_protocol(layout, mismatch)

    def test_shard_matrix_pairs_is_disjoint_and_complete(self) -> None:
        protocol = build_mnist_protocol(dims="4,6", seeds=[0, 1], variances="0")
        all_pairs = shard_matrix_pairs(protocol, 0, 1)
        self.assertEqual(all_pairs, [(4, 0), (4, 1), (6, 0), (6, 1)])
        worker0 = shard_matrix_pairs(protocol, 0, 2)
        worker1 = shard_matrix_pairs(protocol, 1, 2)
        self.assertEqual(sorted(worker0 + worker1), sorted(all_pairs))
        self.assertFalse(set(worker0) & set(worker1))
        with self.assertRaises(ProtocolError):
            shard_matrix_pairs(protocol, 2, 2)
        with self.assertRaises(ProtocolError):
            shard_matrix_pairs(protocol, 0, 0)

    def test_plan_expands_dedups_and_shares_ids(self) -> None:
        protocol = build_mnist_protocol(
            dims="4",
            seeds=[0],
            variances="0,0.001,0.002",
            match_modes="matched_energy,matched_variance",
            alphas="0,1",
            n_samples=4,
            runtime_overrides={"sample_seed": 3},
        )
        geometry = {
            (4, 0): {
                "geometry_id": "geo_mnist_D4_seed0_fixture",
                "geometry_dir": "/tmp/geo_mnist_D4_seed0_fixture",
                "status": "ok",
                "reason": "",
                "d_est": 2.0,
                "d_used": 2,
                "relative_codim": 0.5,
                "rounding_rule": "round",
                "k_values": [6, 12],
                "reference_k": 12,
            }
        }
        plan = build_mnist_full_plan(protocol, geometry_by_pair=geometry, split="val")
        self.assertEqual(plan["split"], "val")
        self.assertEqual(plan["n_samples"], 4)
        base_id = make_base_batch_id(4, 4, 3)

        flows = plan["flow_runs"]
        flow_ids = [flow["flow_id"] for flow in flows]
        self.assertEqual(len(flow_ids), len(set(flow_ids)))
        a_id = default_flow_id("mnist", 4, 0)
        b_ids = {
            v: default_flow_id("mnist", 4, 0, inflation="iid", sig2=v)
            for v in (0.001, 0.002)
        }
        d_ids = {
            v: default_flow_id("mnist", 4, 0, inflation="nid", sig2=v)
            for v in (0.001, 0.002, 0.004)
        }
        self.assertEqual(set(flow_ids), {a_id, *b_ids.values(), *d_ids.values()})
        self.assertEqual(len(flows), 6)
        # matched_energy(0.001) -> 0.002 collides with matched_variance(0.002).
        shared = next(flow for flow in flows if flow["flow_id"] == d_ids[0.002])
        self.assertEqual(len(shared["configurations"]), 2)
        self.assertEqual(shared["group"], "D")
        self.assertAlmostEqual(shared["sig2_actual"], 0.002)
        self.assertEqual(
            shared["canonical_config"],
            {"variance": 0.001, "match_mode": "matched_energy"},
        )
        self.assertFalse(
            any(flow["sig2_ref"] == 0.0 and flow["group"] != "A" for flow in flows)
        )

        sample_runs = plan["sample_runs"]
        self.assertTrue(sample_runs)
        by_dir: dict[str, list[dict]] = {}
        for entry in sample_runs:
            by_dir.setdefault(entry["sample_run_dir"], []).append(entry)
            self.assertEqual(entry["split"], "val")
            self.assertEqual(entry["base_batch_id"], base_id)
        # Shared NID actual variance produces the same sample dir for aliases.
        shared_entries = [
            entry for entry in sample_runs if entry["flow_id"] == d_ids[0.002]
        ]
        self.assertTrue(shared_entries)
        self.assertEqual(len({entry["sample_run_dir"] for entry in shared_entries}), 4)
        canonical_dirs = {
            entry["sample_run_dir"] for entry in shared_entries if entry["is_canonical"]
        }
        self.assertEqual(len(canonical_dirs), 4)
        # 23 unique directories: A + 2*5 IID + 3*4 NID.
        self.assertEqual(len(by_dir), 23)

        a_entry = next(entry for entry in sample_runs if entry["group"] == "A")
        self.assertEqual(a_entry["flow_id"], a_id)
        base = make_y_batch_id(a_id, base_id)
        self.assertEqual(a_entry["y_batch_id"], base)
        self.assertEqual(a_entry["artifact_id"], make_sample_artifact_id("A", "val"))
        for v, b_id in b_ids.items():
            family = [
                entry
                for entry in sample_runs
                if entry["flow_id"] == b_id and entry["variance"] == v
            ]
            labels = {(entry["group"], entry["alpha"]) for entry in family}
            self.assertEqual(
                labels,
                {
                    ("B", None),
                    ("C", None),
                    ("F", 0.0),
                    ("F", 1.0),
                    ("pca_B", 1.0),
                },
            )
            y_id = make_y_batch_id(b_id, base_id)
            for entry in family:
                self.assertEqual(entry["y_batch_id"], y_id)
                expected_alpha = entry["alpha"] if entry["group"] == "F" else None
                self.assertEqual(
                    entry["artifact_id"],
                    make_sample_artifact_id(
                        entry["group"], "val", alpha=expected_alpha
                    ),
                )
                self.assertEqual(
                    entry["sample_run_id"],
                    make_sample_run_id(
                        entry["group"],
                        "mnist",
                        4,
                        0,
                        3,
                        4,
                        "val",
                        alpha=expected_alpha,
                    ),
                )
        for actual, d_id in d_ids.items():
            family = [
                entry
                for entry in sample_runs
                if entry["flow_id"] == d_id and entry["is_canonical"]
            ]
            labels = {(entry["group"], entry["alpha"]) for entry in family}
            self.assertEqual(
                labels,
                {
                    ("D", None),
                    ("E", 0.0),
                    ("E", 1.0),
                    ("pca_D", 1.0),
                },
            )
            y_id = make_y_batch_id(d_id, base_id)
            for entry in family:
                self.assertEqual(entry["y_batch_id"], y_id)
                self.assertAlmostEqual(entry["sig2_actual"], actual)
        self.assertEqual(plan["not_evaluable"], [])

    def test_plan_skips_geometry_groups_when_not_evaluable(self) -> None:
        protocol = build_mnist_protocol(
            dims="4",
            seeds=[0],
            variances="0,0.001",
            match_modes="matched_energy,matched_variance",
            alphas="0,1",
            n_samples=4,
        )
        geometry = {
            (4, 0): {
                "geometry_id": "geo_no_normals",
                "geometry_dir": "/tmp/geo_no_normals",
                "status": "not_evaluable",
                "reason": "d_used_ge_D_no_normal_space",
                "d_est": 4.0,
                "d_used": 4,
                "relative_codim": 0.0,
                "rounding_rule": "round",
                "k_values": [6, 12],
                "reference_k": 12,
            }
        }
        plan = build_mnist_full_plan(protocol, geometry_by_pair=geometry, split="val")
        self.assertEqual({flow["group"] for flow in plan["flow_runs"]}, {"A", "B"})
        planned_groups = {
            entry["group"]
            for entry in plan["sample_runs"]
            if entry["status"] == "planned"
        }
        self.assertEqual(planned_groups, {"A", "B", "C"})
        self.assertFalse(
            any(
                entry["group"] in {"D", "E", "pca_D", "F", "pca_B"}
                for entry in plan["sample_runs"]
                if entry["status"] == "planned"
            )
        )
        skipped = plan["not_evaluable"]
        skipped_groups = {entry["group"] for entry in skipped}
        self.assertEqual(skipped_groups, {"D", "E", "pca_D", "F", "pca_B"})
        for entry in skipped:
            self.assertEqual(entry["status"], "not_evaluable")
            self.assertIn("d_used_ge_D_no_normal_space", entry["reason"])


class GeometrySelectionTest(unittest.TestCase):
    def test_selection_prefers_referenced_geometry_and_binding(self) -> None:
        unused = {
            "geometry_id": "aaa_unused",
            "geometry_dir": "/tmp/aaa_unused",
            "status": "ok",
            "codec_id": "codec_a",
            "normalization_id": "norm_a",
            "split_id": "split_a",
        }
        used = {
            "geometry_id": "zzz_used",
            "geometry_dir": "/tmp/zzz_used",
            "status": "ok",
            "codec_id": "codec_b",
            "normalization_id": "norm_b",
            "split_id": "split_b",
        }
        selected = select_geometry_summary(
            [unused, used], referenced_ids={"zzz_used": 3}
        )
        self.assertEqual(selected["geometry_id"], "zzz_used")
        selected_binding = select_geometry_summary(
            [unused, used],
            codec_id="codec_b",
            normalization_id="norm_b",
            split_id="split_b",
        )
        self.assertEqual(selected_binding["geometry_id"], "zzz_used")
        selected_default = select_geometry_summary([unused, used])
        self.assertEqual(selected_default["geometry_id"], "aaa_unused")


if __name__ == "__main__":
    unittest.main()
