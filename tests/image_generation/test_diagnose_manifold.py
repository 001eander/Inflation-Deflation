"""CLI tests for the Sphere/Swiss Roll manifold diagnostics."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from image_generation.artifacts import (
    load_artifacts,
    load_manifest,
    read_manifest_tsv,
    verify_run,
)
from image_generation.cli import main

SMALL_MANIFOLD_ARGS = [
    "--manifold-library-samples",
    "100",
    "--manifold-query-samples",
    "12",
    "--manifold-k",
    "5",
    "10",
    "--manifold-recovery-k",
    "10",
    "--manifold-energy-samples",
    "512",
    "--manifold-energy-tolerance-sigmas",
    "6",
    "--manifold-max-direction-change-degrees",
    "60",
    "--manifold-distance-threshold-factor",
    "3",
    "--manifold-flow-train-samples",
    "48",
    "--manifold-flow-steps",
    "5",
    "--manifold-flow-layers",
    "2",
    "--manifold-flow-hidden-dim",
    "8",
    "--manifold-flow-samples",
    "8",
]

REQUIRED_SUITE_FILES = (
    "config.json",
    "manifest.json",
    "artifacts.json",
    "walltime.txt",
    "diagnostics.json",
    "multiscale_normals.csv",
    "inflation_comparison.csv",
    "paired_recovery.csv",
    "free_generation.csv",
    "legacy_audit.csv",
    "normal_angle_vs_k.png",
    "inflation_energy.png",
    "paired_recovery.png",
    "free_generation.png",
)


class DiagnoseManifoldCommandTest(unittest.TestCase):
    def _run_manifolds(self, root: Path, logs: Path, job_tag: str) -> int:
        return main(
            [
                "diagnose",
                "--suite",
                "manifolds",
                "--output-root",
                str(root),
                "--logs-root",
                str(logs),
                "--job-tag",
                job_tag,
                "--seed",
                "5",
                "--force",
                "--device",
                "cpu",
                *SMALL_MANIFOLD_ARGS,
            ]
        )

    def test_manifolds_cli_is_reproducible_and_writes_tables_plots_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root_first = base / "first" / "outputs"
            logs_first = base / "first" / "logs"
            root_second = base / "second" / "outputs"
            logs_second = base / "second" / "logs"
            self.assertEqual(
                self._run_manifolds(root_first, logs_first, "manifold_job_a"), 0
            )
            self.assertEqual(
                self._run_manifolds(root_second, logs_second, "manifold_job_b"), 0
            )
            for root, logs, job_tag in (
                (root_first, logs_first, "manifold_job_a"),
                (root_second, logs_second, "manifold_job_b"),
            ):
                manifests = {
                    suite: list((root / "diagnostics" / suite).glob("*/manifest.json"))
                    for suite in ("sphere", "swiss_roll")
                }
                self.assertEqual(len(manifests["sphere"]), 1)
                self.assertEqual(len(manifests["swiss_roll"]), 1)
                self.assertFalse((root / "sphere_correlated").exists())
                self.assertEqual(
                    [path.parent.name for path in manifests["realnvp"]]
                    if (root / "diagnostics" / "realnvp").exists()
                    else [],
                    [],
                )
                for suite, entries in manifests.items():
                    run_dir = entries[0].parent
                    self.assertTrue(run_dir.name.startswith(f"{suite}_seed5_"))
                    manifest = load_manifest(run_dir)
                    self.assertEqual(manifest["status"], "ok")
                    self.assertEqual(manifest["seed"], 5)
                    self.assertEqual(manifest["D"], 3)
                    self.assertTrue((run_dir / "walltime.txt").is_file())
                    required = list(REQUIRED_SUITE_FILES)
                    if suite == "swiss_roll":
                        required.append("cross_layer_cases.csv")
                    for name in required:
                        path = run_dir / name
                        self.assertTrue(path.is_file(), f"{suite}: {name}")
                        if name.endswith(".png"):
                            self.assertGreater(path.stat().st_size, 1000)
                    summary = json.loads(
                        (run_dir / "diagnostics.json").read_text("utf-8")
                    )
                    self.assertTrue(summary["ok"], summary.get("failures"))
                    self.assertEqual(summary["suite"], suite)
                    self.assertIn("legacy_simulator_audit", summary)
                    self.assertIn("multiscale_normals", summary)
                    self.assertIn("inflation_comparison", summary)
                    self.assertIn("paired_recovery", summary)
                    self.assertIn("free_generation", summary)
                    if suite == "sphere":
                        self.assertIn(
                            "radial_error_abs",
                            summary["paired_recovery"]["noise_settings"]["iid"][
                                "methods"
                            ]["estimated_pca"],
                        )
                    else:
                        cross = summary["paired_recovery"]["swiss_roll_cross_layer"]
                        self.assertIn("iid", cross)
                        self.assertGreaterEqual(cross["iid"]["affected_query_count"], 1)
                    artifacts = load_artifacts(run_dir)
                    roles = {item["role"] for item in artifacts["outputs"]}
                    self.assertIn("diagnostics", roles)
                    self.assertIn("multiscale_normals_csv", roles)
                    self.assertIn("inflation_comparison_csv", roles)
                    self.assertIn("paired_recovery_csv", roles)
                    self.assertIn("normal_angle_plot", roles)
                    self.assertIn("inflation_energy_plot", roles)
                    self.assertIn("paired_recovery_plot", roles)
                    self.assertIn("free_generation_plot", roles)
                    self.assertTrue(verify_run(run_dir)["ok"])
                rows = read_manifest_tsv(logs / job_tag / "manifest.tsv")
                self.assertEqual(len(rows), 2)
                self.assertEqual({row["status"] for row in rows}, {"ok"})

            # Same config and seed reproduce numeric tables and summaries.
            for suite in ("sphere", "swiss_roll"):
                run_first = next(
                    (root_first / "diagnostics" / suite).glob("*/manifest.json")
                ).parent
                run_second = next(
                    (root_second / "diagnostics" / suite).glob("*/manifest.json")
                ).parent
                for filename in (
                    "multiscale_normals.csv",
                    "inflation_comparison.csv",
                    "paired_recovery.csv",
                    "free_generation.csv",
                    "legacy_audit.csv",
                ):
                    self.assertEqual(
                        (run_first / filename).read_bytes(),
                        (run_second / filename).read_bytes(),
                        f"{suite}: {filename}",
                    )
                self.assertEqual(
                    json.loads((run_first / "diagnostics.json").read_text("utf-8")),
                    json.loads((run_second / "diagnostics.json").read_text("utf-8")),
                )
            sphere_csv = next(
                (root_first / "diagnostics" / "sphere").glob("*/multiscale_normals.csv")
            ).read_text("utf-8")
            header = sphere_csv.splitlines()[0].split(",")
            self.assertIn("normal_angle_degrees", header)
            self.assertIn("numerical_rank", header)
            self.assertIn("reliable", header)
            self.assertIn("reason", header)

    def test_sphere_suite_only_and_flow_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "outputs"
            logs = base / "logs"
            code = main(
                [
                    "diagnose",
                    "--suite",
                    "sphere",
                    "--output-root",
                    str(root),
                    "--logs-root",
                    str(logs),
                    "--job-tag",
                    "sphere_only",
                    "--seed",
                    "1",
                    "--force",
                    "--device",
                    "cpu",
                    "--manifold-no-flow",
                    *SMALL_MANIFOLD_ARGS,
                ]
            )
            self.assertEqual(code, 0)
            manifests = list((root / "diagnostics" / "sphere").glob("*/manifest.json"))
            self.assertEqual(len(manifests), 1)
            self.assertFalse((root / "diagnostics" / "swiss_roll").exists())
            run_dir = manifests[0].parent
            summary = json.loads((run_dir / "diagnostics.json").read_text("utf-8"))
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["free_generation"], {"enabled": False})
            self.assertTrue((run_dir / "free_generation.png").is_file())
            self.assertTrue(
                (run_dir / "free_generation.csv")
                .read_text("utf-8")
                .startswith("enabled,")
            )
            self.assertTrue(verify_run(run_dir)["ok"])
            rows = read_manifest_tsv(logs / "sphere_only" / "manifest.tsv")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
