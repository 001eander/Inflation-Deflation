"""CLI discovery smoke test."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from image_generation.cli import main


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


if __name__ == "__main__":
    unittest.main()
