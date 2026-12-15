"""Fresh-checkout runtime checks fail before installing dependencies."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_setup  # noqa: E402


class SetupRuntimeTests(unittest.TestCase):
    def test_python_312_is_accepted(self):
        self.assertIsNone(check_setup.python_problem("Python 3.12.15"))

    def test_other_python_versions_name_the_required_version(self):
        for version in ("Python 3.9.6", "Python 3.13.0", "Python 3.14.7"):
            with self.subTest(version=version):
                message = check_setup.python_problem(version)
                self.assertIn("Python 3.12", message)
                self.assertIn(version, message)

    def test_node_24_is_accepted(self):
        self.assertIsNone(check_setup.node_problem("v24.11.0"))

    def test_other_node_versions_name_the_required_version(self):
        for version in ("v20.19.0", "v22.23.4", "v26.13.1", ""):
            with self.subTest(version=version):
                message = check_setup.node_problem(version)
                self.assertIn("Node.js 24", message)

    def test_main_reports_every_problem_and_returns_nonzero(self):
        stderr = []
        with patch.object(check_setup, "_version", side_effect=["Python 3.9.6", "v26.13.1"]), \
                patch("sys.stderr.write", side_effect=stderr.append):
            result = check_setup.main(["--python", "python3", "--node", "node"])
        self.assertEqual(result, 1)
        output = "".join(stderr)
        self.assertIn("Python 3.12", output)
        self.assertIn("Node.js 24", output)

    def test_main_accepts_the_pinned_runtimes(self):
        stdout = []
        with patch.object(check_setup, "_version", side_effect=["Python 3.12.15", "v24.11.0"]), \
                patch("sys.stdout.write", side_effect=stdout.append):
            result = check_setup.main([])
        self.assertEqual(result, 0)
        self.assertIn("Local runtime check passed", "".join(stdout))


if __name__ == "__main__":
    unittest.main()
