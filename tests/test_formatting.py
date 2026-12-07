import unittest

from agent_memory.formatting import format_dossier, format_path, format_recall, format_stats
from agent_memory.models import Fact, GraphEdge, RecallHit, StoreStats, SubjectDossier


class RecallFormattingTests(unittest.TestCase):
    def test_formats_ranked_facts_and_lessons(self):
        hits = [
            RecallHit("fact", 3, 0.0312, 2, 1, "api uses SQLite", "Use SQLite."),
            RecallHit("lesson", 4, 0.01563, None, 4, "Enable WAL", ""),
        ]

        output = format_recall(hits)

        self.assertIn("FACT #3 | score 0.0312 | BM25 #2 | vector #1", output)
        self.assertIn("api uses SQLite", output)
        self.assertIn('\n> "Use SQLite."\n', output)
        self.assertIn("LESSON #4 | score 0.0156 | vector #4", output)
        self.assertIn("Enable WAL", output)
        self.assertEqual(output.count("> "), 1)

    def test_empty_recall(self):
        self.assertEqual(format_recall([]), "No matching memories found.")

    def test_flattens_summary_and_evidence_controls(self):
        hit = RecallHit(
            "fact", 1, 0.02, 1, None,
            "Use\r\nSQLite\x00for\x85\u202etests",
            "Keep\tthe  original\u2028spacing\x1b",
        )

        output = format_recall([hit])

        self.assertEqual(
            output.splitlines(),
            [
                "- **FACT #1 | score 0.0200 | BM25 #1** - Use SQLite for tests",
                "",
                '> "Keep the  original spacing"',
            ],
        )


class DossierFormattingTests(unittest.TestCase):
    def test_active_facts_superseding_history_and_graph_edges(self):
        active = Fact(2, "api", "database", "SQLite", "Use SQLite.", "chat", 0.95, "")
        historical = Fact(
            1, "api", "database", "PostgreSQL", "Use PostgreSQL.", "ADR-01", 1.0, "", 2
        )
        outgoing = GraphEdge(1, "api", "owned_by", "platform", "", "")
        incoming = GraphEdge(2, "worker", "calls", "api", "", "")

        dossier = SubjectDossier("api", [active], [historical], [outgoing], [incoming])
        output = format_dossier(dossier)

        self.assertTrue(output.startswith("# api\n\n## Active Facts\n"))
        active_section, rest = output.split("## Superseding History")
        history_section, graph_section = rest.split("## Graph Relations")
        self.assertIn("**database** = SQLite (#2, confidence 0.95, source chat)", active_section)
        self.assertIn('> "Use SQLite."', active_section)
        self.assertIn("**database** = PostgreSQL", history_section)
        self.assertIn("superseded by #2", history_section)
        self.assertIn('> "Use PostgreSQL."', history_section)
        self.assertIn("**Outgoing**: api -[owned_by]-> platform", graph_section)
        self.assertIn("**Incoming**: worker -[calls]-> api", graph_section)

    def test_empty_dossier(self):
        output = format_dossier(SubjectDossier("api", [], [], [], []))

        self.assertEqual(
            output,
            "# api\n\n## Active Facts\n\nNo active facts.\n\n## Graph Relations\n\nNo graph relations.",
        )

    def test_flattens_subject_and_fact_fields(self):
        fact = Fact(
            1, "api", "storage\nengine", "SQLite\x07WAL", "Keep\r\nWAL.", "ADR\t1", 1.0, ""
        )
        output = format_dossier(SubjectDossier("api\nservice", [fact], [], [], []))

        self.assertTrue(output.startswith("# api service\n"))
        self.assertIn("**storage engine** = SQLite WAL (#1, confidence 1.00, source ADR 1)", output)
        self.assertIn('> "Keep WAL."', output)


class StatsFormattingTests(unittest.TestCase):
    def test_counts_and_kilobytes(self):
        self.assertEqual(
            format_stats(StoreStats(2, 3, 4, 5, 1536)),
            "Active facts: 2\nSuperseded facts: 3\nLessons: 4\nGraph edges: 5\nDatabase size: 1.5 KB",
        )

    def test_size_units_at_boundaries(self):
        for size, expected in ((0, "0 B"), (1023, "1023 B"), (1024, "1.0 KB"), (1024**2, "1.0 MB")):
            with self.subTest(size=size):
                self.assertTrue(format_stats(StoreStats(0, 0, 0, 0, size)).endswith(expected))


class PathFormattingTests(unittest.TestCase):
    def test_formats_path_chain(self):
        self.assertEqual(format_path(["A", "B", "C"]), "A -> B -> C")

    def test_missing_path(self):
        self.assertEqual(format_path(None), "No path found.")

    def test_empty_path(self):
        self.assertEqual(format_path([]), "No path found.")

    def test_flattens_path_labels(self):
        self.assertEqual(format_path(["api\nservice", "worker\x00pool"]), "api service -> worker pool")
