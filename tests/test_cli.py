import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent_memory.cli import main


class CliTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(directory)
        self.db = self.directory / "cache" / "memory.db"

    def run_main(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(list(args))
        return code, stdout.getvalue(), stderr.getvalue()

    def run_cli(self, *args, db=None):
        env = os.environ.copy()
        env["AGENT_MEMORY_DB"] = str(db if db is not None else self.db)
        return subprocess.run(
            [sys.executable, "-m", "agent_memory.cli", *args],
            cwd=self.directory,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def assert_json(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return json.loads(result.stdout)

    def test_subprocess_initializes_and_persists_records_across_commands(self):
        self.assertEqual(self.assert_json(self.run_cli("--json", "init")), {"db": str(self.db)})
        first_fact = self.assert_json(self.run_cli(
            "--json", "fact", "--subject", "atlas", "--attribute", "cache",
            "--value", "cedar", "--quote", "Use cedar.", "--source", "decision",
            "--confidence", "0.75",
        ))
        self.assertEqual(first_fact["source"], "decision")
        self.assertEqual(first_fact["confidence"], 0.75)
        next_fact = self.assert_json(self.run_cli(
            "fact", "--json", "--subject", "atlas", "--attribute", "cache",
            "--value", "birch", "--quote", "Use birch.",
        ))
        lesson = self.assert_json(self.run_cli(
            "--json", "lesson", "--project", "atlas", "--category", "cache",
            "--symptom", "timeout", "--root-cause", "cold cache", "--fix", "prewarm", "--unverified",
        ))
        self.assertIs(lesson["verified"], False)
        edge = self.assert_json(self.run_cli(
            "--json", "link", "--source", "atlas", "--relation", "uses", "--target", "birch",
            "--note", "cache backend",
        ))

        dossier = self.assert_json(self.run_cli("--json", "dossier", "atlas"))
        first_fact["superseded_by"] = next_fact["id"]
        self.assertEqual(dossier["active_facts"], [next_fact])
        self.assertEqual(dossier["historical_facts"], [first_fact])
        self.assertEqual(dossier["outgoing_edges"], [edge])

        stats = self.assert_json(self.run_cli("--json", "stats"))
        self.assertEqual(stats["active_facts"], 1)
        self.assertEqual(stats["superseded_facts"], 1)
        self.assertEqual(stats["lessons"], 1)
        self.assertEqual(stats["edges"], 1)
        self.assertGreater(stats["db_bytes"], 0)

        export = self.assert_json(self.run_cli("export"))
        self.assertEqual(export, {"facts": [first_fact, next_fact], "lessons": [lesson], "edges": [edge]})

    def test_recall_history_limit_and_text_formatters(self):
        for value in ("cedar", "birch"):
            code, _, error = self.run_main(
                "--db", str(self.db), "fact", "--subject", "atlas", "--attribute", "cache",
                "--value", value, "--quote", f"Use {value}."
            )
            self.assertEqual(code, 0, error)
        active = self.assert_json(self.run_cli("--json", "recall", "cedar"))
        self.assertNotIn(1, [hit["item_id"] for hit in active])
        hits = self.assert_json(self.run_cli(
            "--json", "recall", "cedar", "--include-superseded", "--limit", "1",
        ))
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["quote"], "Use cedar.")
        self.assertEqual(hits[0]["metadata"]["superseded_by"], 2)

        for command, args, expected in (
            ("recall", ["birch"], "[fact#2]"),
            ("dossier", ["atlas"], "# atlas (1 active facts)"),
            ("stats", [], "facts=1 lessons=0 edges=0"),
        ):
            with self.subTest(command=command):
                code, output, error = self.run_main("--db", str(self.db), command, *args)
                self.assertEqual((code, error), (0, ""))
                self.assertIn(expected, output)

    def test_path_supports_direction_depth_and_no_match(self):
        for source, target in (("app", "queue"), ("queue", "worker")):
            result = self.run_cli("link", "--source", source, "--relation", "uses", "--target", target)
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(self.assert_json(self.run_cli("--json", "path", "worker", "app")))
        self.assertEqual(
            self.assert_json(self.run_cli("--json", "path", "worker", "app", "--undirected")),
            ["worker", "queue", "app"],
        )
        self.assertIsNone(self.assert_json(self.run_cli("--json", "path", "app", "worker", "--max-depth", "1")))
        result = self.run_cli("path", "app", "worker")
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "app -> queue -> worker"))
        result = self.run_cli("path", "worker", "app")
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "No path found."))

    def test_db_explicitly_overrides_environment_before_or_after_subcommand(self):
        with patch.dict(os.environ, {"AGENT_MEMORY_DB": str(self.db)}):
            for args in (("--db", ":memory:", "init"), ("init", "--db", ":memory:")):
                with self.subTest(args=args):
                    code, output, error = self.run_main("--json", *args)
                    self.assertEqual((code, error), (0, ""))
                    self.assertEqual(json.loads(output), {"db": ":memory:"})
        self.assertFalse(self.db.exists())

    def test_default_db_is_relative_to_current_directory(self):
        self.assertEqual(self.assert_json(self.run_cli("--json", "init", db="")),
                         {"db": "./agent_memory.db"})
        self.assertTrue((self.directory / "agent_memory.db").is_file())

    def test_main_returns_help_usage_and_validation_exit_codes(self):
        code, output, error = self.run_main("--help")
        self.assertEqual((code, error), (0, ""))
        self.assertIn("usage: agent-memory", output)
        for args in ((), ("fact",), ("recall", "query", "--limit", "wrong")):
            with self.subTest(args=args):
                code, output, error = self.run_main("--db", ":memory:", *args)
                self.assertEqual((code, output), (2, ""))
                self.assertIn("usage:", error)
        code, output, error = self.run_main(
            "--db", ":memory:", "fact", "--subject", "app", "--attribute", "owner",
            "--value", "ops", "--quote", " ",
        )
        self.assertEqual((code, output), (2, ""))
        self.assertIn("quote must not be empty", error)

    def test_subprocess_reports_database_and_usage_errors(self):
        db_error = self.run_cli("stats", db=self.directory)
        self.assertEqual((db_error.returncode, db_error.stdout), (1, ""))
        self.assertIn("unable to open database file", db_error.stderr)
        invalid = self.run_cli("unknown")
        self.assertEqual((invalid.returncode, invalid.stdout), (2, ""))
        self.assertIn("invalid choice", invalid.stderr)
