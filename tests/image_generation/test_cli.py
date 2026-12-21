"""CLI discovery smoke test."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from image_generation.cli import build_parser, main
from tests.image_generation._helpers import run_main


class CliFoundationTest(unittest.TestCase):
    def test_help_lists_entrypoint(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer), self.assertRaises(SystemExit) as raised:
            main(["--help"])
        self.assertEqual(raised.exception.code, 0)
        self.assertIn("python -m image_generation", buffer.getvalue())

    def test_no_command_returns_usage_error(self):
        buffer = io.StringIO()
        with redirect_stderr(buffer):
            code = main([])
        self.assertEqual(code, 2)
        self.assertIn("<command>", buffer.getvalue())


class CheckDatasetFlagTest(unittest.TestCase):
    def test_check_dataset_selects_cifar_and_reports_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outputs"
            report_path = Path(tmp) / "check.json"
            code, stdout, stderr = run_main(
                [
                    "check",
                    "--dataset",
                    "cifar10",
                    "--output-root",
                    str(root),
                    "--report-path",
                    str(report_path),
                ]
            )
            self.assertNotEqual(code, 0, msg=stdout + stderr)
            self.assertIn("preset=cifar10-full dataset=cifar10", stdout)
            self.assertIn("missing_protocol", stdout)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["dataset"], "cifar10")
            self.assertEqual(report["preset"], "cifar10-full")
            self.assertTrue(
                str(report["problems"][0]["path"]).endswith("cifar10_full.json")
            )

            code, stdout, stderr = run_main(
                [
                    "check",
                    "--preset",
                    "mnist-full",
                    "--dataset",
                    "cifar10",
                    "--output-root",
                    str(root),
                ]
            )
            self.assertNotEqual(code, 0)
            self.assertIn("conflicting", stderr)

            code, stdout, stderr = run_main(
                [
                    "check",
                    "--preset",
                    "cifar10-full",
                    "--output-root",
                    str(root),
                ]
            )
            self.assertNotEqual(code, 0)
            self.assertIn("preset=cifar10-full dataset=cifar10", stdout)

            code, stdout, stderr = run_main(["check", "--output-root", str(root)])
            self.assertNotEqual(code, 0)
            self.assertIn("preset=mnist-full dataset=mnist", stdout)


class ReportFlagSurfaceTest(unittest.TestCase):
    def test_report_rejects_unused_logs_job_device_flags(self) -> None:
        parser = build_parser()
        for flag in ("--logs-root", "--job-tag", "--device"):
            with (
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                parser.parse_args(["report", flag, "x"])
            self.assertEqual(raised.exception.code, 2, msg=flag)


if __name__ == "__main__":
    unittest.main()
