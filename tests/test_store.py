import json
import sqlite3
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from agent_memory import Fact, GraphEdge, Lesson, MemoryStore, SubjectDossier


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.store = self.enterContext(MemoryStore(":memory:"))

    def test_quote_required_by_default_and_fields_are_trimmed(self):
        for quote in ("", " \n\t "):
            with self.subTest(quote=quote), self.assertRaisesRegex(ValueError, "quote"):
                self.store.upsert_fact("widget", "owner", "ops", quote)
        fact = self.store.upsert_fact(
            " widget ", " owner ", " ops ", " ", source=" import ", require_quote=False
        )
        self.assertIsInstance(fact, Fact)
        self.assertEqual((fact.subject, fact.attribute, fact.value, fact.quote, fact.source),
                         ("widget", "owner", "ops", "", "import"))
        self.assertEqual(self.store.stats().active_facts, 1)

    def test_required_fact_and_lesson_fields(self):
        fact_fields = dict(subject="widget", attribute="owner", value="ops", quote="Ops owns it.")
        for name in ("subject", "attribute", "value"):
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                self.store.upsert_fact(**(fact_fields | {name: " "}))
        lesson_fields = dict(project="widget", category="build", symptom="hang", root_cause="lock", fix="retry")
        for name in lesson_fields:
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                self.store.record_lesson(**(lesson_fields | {name: " "}))
        self.assertEqual(self.store.stats().active_facts, 0)
        self.assertEqual(self.store.stats().lessons, 0)

    def test_confidence_clamps_finite_values_and_rejects_non_finite(self):
        for confidence, expected in ((-2, 0.0), (0.25, 0.25), (2, 1.0)):
            with self.subTest(confidence=confidence):
                fact = self.store.upsert_fact("app", "owner", "ops", "Ops owns it.", confidence=confidence)
                self.assertEqual(fact.confidence, expected)
        for confidence in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(confidence=confidence), self.assertRaisesRegex(ValueError, "confidence"):
                self.store.upsert_fact("app", "owner", "ops", "Ops owns it.", confidence=confidence)

    def test_superseding_keeps_linked_history_and_unrelated_facts(self):
        first = self.store.upsert_fact("atlas", "host", "cedar", "Use cedar")
        second = self.store.upsert_fact("atlas", "host", "maple", "Use maple")
        current = self.store.upsert_fact("atlas", "host", "birch", "Use birch")
        other = self.store.upsert_fact("atlas", "port", "443", "Use 443")
        separate = self.store.upsert_fact("worker", "host", "spruce", "Use spruce")

        dossier = self.store.dossier(" atlas ")
        self.assertEqual(dossier.active_facts, [current, other])
        self.assertEqual(dossier.historical_facts, [
            replace(first, superseded_by=second.id), replace(second, superseded_by=current.id),
        ])
        self.assertEqual(self.store.dossier("worker").active_facts, [separate])
        self.assertNotIn(first.id, [hit.item_id for hit in self.store.recall("cedar")])
        history_hit = self.store.recall("cedar", include_superseded=True)[0]
        self.assertEqual(history_hit.item_id, first.id)
        self.assertEqual(history_hit.quote, "Use cedar")
        self.assertEqual(history_hit.metadata["superseded_by"], second.id)

    def test_file_database_persists_with_wal_and_foreign_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "memory.db"
            with MemoryStore(path) as store:
                fact = store.upsert_fact("app", "queue", "events", "Use events.")
                self.assertEqual(store._db.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            with self.assertRaises(sqlite3.ProgrammingError):
                store.stats()
            store.close()
            with MemoryStore(str(path)) as reopened:
                self.assertEqual(reopened._db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                self.assertEqual(reopened.dossier("app").active_facts, [fact])
                self.assertEqual(reopened.recall("events")[0].item_id, fact.id)
            self.assertTrue(path.is_file())

    def test_superseding_failure_rolls_back_fact_and_fts_entry(self):
        previous = self.store.upsert_fact("app", "queue", "events", "Use events.")
        self.store._db.execute(
            """CREATE TRIGGER stop_supersession BEFORE UPDATE ON facts
               BEGIN SELECT RAISE(ABORT, 'update failed'); END"""
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "update failed"):
            self.store.upsert_fact("app", "queue", "messages", "Use messages.")
        self.assertEqual(self.store.dossier("app").active_facts, [previous])
        self.assertEqual(self.store._db.execute("SELECT count(*) FROM facts_fts").fetchone()[0], 1)

    def test_fts_treats_punctuation_and_operators_as_literal_terms(self):
        with MemoryStore(":memory:", embed_fn=lambda _: [0.0]) as store:
            for index, value in enumerate(("C++", "foo:bar", '"quoted"', "zero-downtime", "NEAR"), 1):
                store.upsert_fact("toolbox", str(index), value, value)
            for index, query in enumerate(("C++", "foo:bar", '"quoted"', "zero-downtime", 'NEAR("'), 1):
                with self.subTest(query=query):
                    hits = store.recall(query)
                    self.assertEqual([hit.item_id for hit in hits], [index])
                    self.assertEqual(hits[0].bm25_rank, 1)
                    self.assertIsNone(hits[0].vector_rank)
            self.assertEqual(store.recall('"():*'), [])
            self.assertEqual(store.recall("missing"), [])

    def test_default_embedding_retrieves_a_typo_without_lexical_match(self):
        fact = self.store.upsert_fact("cluster", "orchestrator", "Kubernetes", "Kubernetes")
        hit, = self.store.recall("kubernets")
        self.assertEqual(hit.item_id, fact.id)
        self.assertIsNone(hit.bm25_rank)
        self.assertEqual(hit.vector_rank, 1)
        self.assertAlmostEqual(hit.score, 1 / 41)

    def test_rrf_combines_independent_rankings_with_custom_embedding(self):
        def embed(text):
            if text == "quartz" or text.startswith("vector-only"):
                return [1.0, 0.0]
            if text.startswith("dual"):
                return [0.8, 0.6]
            return [0.0, 1.0]

        with MemoryStore(":memory:", embed_fn=embed) as store:
            vector = store.record_lesson("vector-only", "build", "slow", "cache", "warm")
            lexical = store.upsert_fact("lexical", "tool", "agate", "quartz")
            both = store.upsert_fact("dual", "tool", "quartz", "quartz", confidence=0.5)

            hits = store.recall("quartz")
            by_key = {(hit.kind, hit.item_id): hit for hit in hits}
            self.assertEqual((hits[0].kind, hits[0].item_id), ("fact", both.id))
            self.assertEqual((hits[0].bm25_rank, hits[0].vector_rank), (1, 2))
            self.assertAlmostEqual(hits[0].score, (1 / 41 + 1 / 42) * 0.95)
            self.assertEqual(hits[0].metadata, asdict(both))
            self.assertEqual(hits[0].quote, "quartz")
            self.assertIn("quartz", hits[0].summary)
            self.assertAlmostEqual(by_key["fact", lexical.id].score, 1 / 42)
            self.assertIsNone(by_key["fact", lexical.id].vector_rank)
            self.assertAlmostEqual(by_key["lesson", vector.id].score, 1 / 41)
            self.assertIsNone(by_key["lesson", vector.id].bm25_rank)
            self.assertEqual(store.recall("quartz", limit=1), hits[:1])
            self.assertEqual(store.recall("quartz", kinds=("lesson",)), [hits[1]])
            for kwargs in ({"limit": 0}, {"kinds": ()}):
                self.assertEqual(store.recall("quartz", **kwargs), [])
            self.assertEqual(store.recall("  "), [])
            with self.assertRaisesRegex(ValueError, "unknown recall kinds"):
                store.recall("quartz", kinds=("edge",))

    def test_lessons_are_append_only_indexed_and_keep_verification(self):
        first = self.store.record_lesson(" build ", "cache", "timeout", "cold cache", "prewarm", False)
        second = self.store.record_lesson("build", "cache", "timeout", "expired lock", "unlock")
        self.assertIsInstance(first, Lesson)
        self.assertEqual(first.project, "build")
        hits = self.store.recall("prewarm", kinds=("lesson",))
        self.assertEqual(hits[0].bm25_rank, 1)
        self.assertEqual(hits[0].quote, "")
        self.assertEqual(hits[0].metadata, asdict(first))
        self.assertIs(hits[0].metadata["verified"], False)
        self.assertEqual(self.store.export_json()["lessons"], [asdict(first), asdict(second)])

    def test_dossier_and_exact_edge_deduplication(self):
        link = self.store.add_edge(" solver ", "uses", "sqlite", " storage ")
        duplicate = self.store.add_edge("solver", "uses", "sqlite", "different note")
        other = self.store.add_edge("solver", "tests", "sqlite")
        reverse = self.store.add_edge("sqlite", "supports", "solver")
        self.assertIsInstance(link, GraphEdge)
        self.assertEqual(link, duplicate)
        self.assertEqual(link.note, "storage")
        dossier = self.store.dossier("solver")
        self.assertIsInstance(dossier, SubjectDossier)
        self.assertEqual(dossier.outgoing_edges, [link, other])
        self.assertEqual(dossier.incoming_edges, [reverse])
        self.assertEqual(self.store.dossier("absent"), SubjectDossier("absent", [], [], [], []))
        self.assertEqual(self.store.stats().edges, 3)

    def test_path_uses_bfs_with_cycles_directions_and_depth_limits(self):
        for source, target in (
            ("a", "b"), ("b", "c"), ("c", "d"), ("a", "e"), ("e", "d"), ("c", "a")
        ):
            self.store.add_edge(source, "to", target)
        self.assertEqual(self.store.find_path("a", "d"), ["a", "e", "d"])
        self.assertIsNone(self.store.find_path("a", "d", max_depth=1))
        self.assertIsNone(self.store.find_path("a", "d", max_depth=0))
        self.assertIsNone(self.store.find_path("d", "a"))
        self.assertEqual(self.store.find_path("d", "a", undirected=True), ["d", "c", "a"])
        self.assertEqual(self.store.find_path("a", "a", max_depth=0), ["a"])
        self.assertIsNone(self.store.find_path("a", "absent"))
        with self.assertRaisesRegex(ValueError, "max_depth"):
            self.store.find_path("a", "d", max_depth=-1)

    def test_stats_and_json_export_include_history_without_blobs(self):
        old = self.store.upsert_fact("app", "version", "v1", "Initially v1.")
        current = self.store.upsert_fact("app", "version", "v2", "Now v2.")
        lesson = self.store.record_lesson("app", "release", "drift", "cache", "purge")
        edge = self.store.add_edge("app", "uses", "cache")
        stats = self.store.stats()
        self.assertEqual((stats.active_facts, stats.superseded_facts, stats.lessons, stats.edges), (1, 1, 1, 1))
        self.assertGreater(stats.db_bytes, 0)
        self.assertEqual(json.loads(json.dumps(self.store.export_json())), {
            "facts": [asdict(replace(old, superseded_by=current.id)), asdict(current)],
            "lessons": [asdict(lesson)],
            "edges": [asdict(edge)],
        })
