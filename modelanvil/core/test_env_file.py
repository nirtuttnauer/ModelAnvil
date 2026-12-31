"""The gitignored .env loader: simple parsing, real environment wins, no values leak."""
from pathlib import Path
from tempfile import TemporaryDirectory

from django.test import SimpleTestCase

from modelanvil.core.env_file import load_env_file, parse_env_text


class EnvFileTests(SimpleTestCase):
    def test_parses_simple_pairs_quotes_export_and_comments(self):
        parsed = parse_env_text(
            "# comment\n"
            "A=one\n"
            "export B=two\n"
            "C = 'three words'\n"
            'D="quoted"\n'
            "EMPTY=\n"
            "BAD-NAME=nope\n"
            "NO_EQUALS\n"
            "WITH=EQUALS=INSIDE\n"
            "HASH=value # not a comment\n"
        )
        self.assertEqual(parsed, {"A": "one", "B": "two", "C": "three words", "D": "quoted",
                                  "EMPTY": "", "WITH": "EQUALS=INSIDE", "HASH": "value # not a comment"})

    def test_load_fills_unset_names_and_never_overrides_real_environment(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text("REAL=from-file\nUNSET=from-file\nEMPTY_REAL=from-file\nNEW_EMPTY=\n")
            env = {"REAL": "from-process", "EMPTY_REAL": ""}
            loaded = load_env_file(path, environ=env)
            self.assertEqual(env["REAL"], "from-process")
            self.assertEqual(env["UNSET"], "from-file")
            self.assertEqual(env["EMPTY_REAL"], "")
            self.assertEqual(env["NEW_EMPTY"], "")
            self.assertEqual(sorted(loaded), ["NEW_EMPTY", "UNSET"])
            # Values are returned by name only; the function result never carries secrets.
            self.assertNotIn("from-file", loaded)

    def test_missing_oversized_and_non_files_are_ignored(self):
        with TemporaryDirectory() as folder:
            self.assertEqual(load_env_file(Path(folder) / "missing.env", environ={}), [])
            big = Path(folder) / "big.env"
            big.write_text("A=1\n" + "B=" + "x" * (300 * 1024) + "\n")
            self.assertEqual(load_env_file(big, environ={}), [])
            self.assertEqual(parse_env_text("x" * (300 * 1024)), {})
            self.assertEqual(load_env_file(folder, environ={}), [])

    def test_repository_env_example_is_tracked_and_real_env_is_ignored(self):
        root = Path(__file__).resolve().parents[2]
        gitignore = (root / ".gitignore").read_text().splitlines()
        self.assertIn(".env", gitignore)
        self.assertIn("!.env.example", gitignore)
        example = (root / ".env.example").read_text()
        self.assertEqual(parse_env_text(example), {})
        self.assertNotIn("../../.env", (root / "deploy/production/compose.yaml").read_text())
        names = parse_env_text("\n".join(line.removeprefix("# ") for line in example.splitlines()))
        self.assertIn("DJANGO_SECRET_KEY", names)
        self.assertIn("NEBIUS_IAM_TOKEN", names)
        self.assertNotIn("NEBIUS_API_KEY", names)
        # The template holds names and blanks/placeholders only; no secret value is committed.
        for key in ("DJANGO_SECRET_KEY", "NEBIUS_IAM_TOKEN", "RUNPOD_API_KEY", "TOGETHER_API_KEY"):
            self.assertEqual(names.get(key), "")
