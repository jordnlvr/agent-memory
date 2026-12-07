"""SQLite storage, hybrid retrieval, and entity graph traversal."""

from __future__ import annotations

import math
import re
import sqlite3
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .models import EmbedFn, Fact, GraphEdge, Lesson, RecallHit, StoreStats, SubjectDossier
from .vectors import cosine_similarity, hash_embed, pack_vector, unpack_vector

_SCHEMA = """
BEGIN;
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY,
    subject TEXT NOT NULL,
    attribute TEXT NOT NULL,
    value TEXT NOT NULL,
    quote TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    created_at TEXT NOT NULL,
    superseded_by INTEGER REFERENCES facts(id),
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS facts_subject_attribute ON facts(subject, attribute);
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(subject, attribute, value, quote);

CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY,
    project TEXT NOT NULL,
    category TEXT NOT NULL,
    symptom TEXT NOT NULL,
    root_cause TEXT NOT NULL,
    fix TEXT NOT NULL,
    verified INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS lessons_fts USING fts5(project, category, symptom, root_cause, fix);

CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    relation TEXT NOT NULL,
    target TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (source, relation, target)
);
CREATE INDEX IF NOT EXISTS edges_source_target ON edges(source, target);
CREATE INDEX IF NOT EXISTS edges_target_source ON edges(target, source);
COMMIT;
"""

_FACT_COLUMNS = "id, subject, attribute, value, quote, source, confidence, created_at, superseded_by"
_LESSON_COLUMNS = "id, project, category, symptom, root_cause, fix, verified, created_at"
_QUERY_WORDS = re.compile(r"[^\W_]+")
_RRF_K = 40


def _required(**fields: str) -> tuple[str, ...]:
    values = tuple(value.strip() for value in fields.values())
    for name, value in zip(fields, values):
        if not value:
            raise ValueError(f"{name} must not be empty")
    return values


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _lesson(row: sqlite3.Row | dict) -> Lesson:
    fields = dict(row)
    fields["verified"] = bool(fields["verified"])
    return Lesson(**fields)


class MemoryStore:
    """Open or initialize a memory database with an optional custom embedder.

    Use the same embedder when reopening a database so stored and query vectors
    share the same dimensions and feature space.
    """

    def __init__(self, db_path: str | Path, embed_fn: EmbedFn | None = None):
        if str(db_path) != ":memory:":
            db_path = Path(db_path).expanduser()
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self._embed = hash_embed if embed_fn is None else embed_fn
        self._db = sqlite3.connect(db_path)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.executescript(_SCHEMA)
        except sqlite3.Error:
            self.close()
            raise

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _snapshot(self) -> Iterator[None]:
        with self._db:
            self._db.execute("BEGIN")
            yield

    def upsert_fact(
        self,
        subject: str,
        attribute: str,
        value: str,
        quote: str,
        source: str = "manual",
        confidence: float = 1.0,
        require_quote: bool = True,
    ) -> Fact:
        subject, attribute, value = _required(subject=subject, attribute=attribute, value=value)
        quote = quote.strip()
        if require_quote and not quote:
            raise ValueError("quote must not be empty")
        if not math.isfinite(confidence):
            raise ValueError("confidence must be finite")
        confidence = min(1.0, max(0.0, float(confidence)))
        source = source.strip()
        fields = (subject, attribute, value, quote)
        embedding = pack_vector(self._embed(" ".join(fields)))
        created_at = _now()

        with self._db:
            cursor = self._db.execute(
                """INSERT INTO facts
                   (subject, attribute, value, quote, source, confidence, created_at, embedding)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (*fields, source, confidence, created_at, embedding),
            )
            fact_id = cursor.lastrowid
            self._db.execute(
                "INSERT INTO facts_fts(rowid, subject, attribute, value, quote) VALUES (?, ?, ?, ?, ?)",
                (fact_id, *fields),
            )
            self._db.execute(
                """UPDATE facts SET superseded_by = ?
                   WHERE subject = ? AND attribute = ? AND superseded_by IS NULL AND id != ?""",
                (fact_id, subject, attribute, fact_id),
            )

        return Fact(fact_id, *fields, source, confidence, created_at)

    def record_lesson(
        self,
        project: str,
        category: str,
        symptom: str,
        root_cause: str,
        fix: str,
        verified: bool = True,
    ) -> Lesson:
        fields = _required(
            project=project, category=category, symptom=symptom, root_cause=root_cause, fix=fix
        )
        verified = bool(verified)
        created_at = _now()
        embedding = pack_vector(self._embed(" ".join(fields)))

        with self._db:
            cursor = self._db.execute(
                """INSERT INTO lessons
                   (project, category, symptom, root_cause, fix, verified, created_at, embedding)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (*fields, verified, created_at, embedding),
            )
            lesson_id = cursor.lastrowid
            self._db.execute(
                """INSERT INTO lessons_fts(rowid, project, category, symptom, root_cause, fix)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (lesson_id, *fields),
            )

        return Lesson(lesson_id, *fields, verified, created_at)

    def add_edge(self, source: str, relation: str, target: str, note: str = "") -> GraphEdge:
        key = _required(source=source, relation=relation, target=target)
        with self._db:
            self._db.execute(
                """INSERT INTO edges(source, relation, target, note, created_at)
                   VALUES (?, ?, ?, ?, ?) ON CONFLICT(source, relation, target) DO NOTHING""",
                (*key, note.strip(), _now()),
            )
            row = self._db.execute(
                "SELECT * FROM edges WHERE source = ? AND relation = ? AND target = ?", key
            ).fetchone()
        return GraphEdge(**dict(row))

    def recall(
        self,
        query: str,
        limit: int = 8,
        include_superseded: bool = False,
        kinds: tuple[str, ...] = ("fact", "lesson"),
    ) -> list[RecallHit]:
        query = query.strip()
        if not query or limit <= 0:
            return []
        unknown_kinds = set(kinds) - {"fact", "lesson"}
        if unknown_kinds:
            raise ValueError(f"unknown recall kinds: {', '.join(sorted(unknown_kinds))}")
        if not kinds:
            return []

        terms = dict.fromkeys(_QUERY_WORDS.findall(query.lower()))
        match_query = " OR ".join(f'"{term}"' for term in terms)
        query_vector = self._embed(query)
        candidates: dict[tuple[str, int], Fact | Lesson] = {}
        lexical_scores: list[tuple[float, tuple[str, int]]] = []
        vector_scores: list[tuple[float, tuple[str, int]]] = []

        with self._snapshot():
            for kind, table, columns in (
                ("fact", "facts", _FACT_COLUMNS),
                ("lesson", "lessons", _LESSON_COLUMNS),
            ):
                if kind not in kinds:
                    continue
                eligibility = "1"
                if kind == "fact" and not include_superseded:
                    eligibility = "facts.superseded_by IS NULL"
                for row in self._db.execute(
                    f"SELECT {columns}, embedding FROM {table} WHERE {eligibility}"
                ):
                    data = dict(row)
                    key = (kind, data["id"])
                    vector = unpack_vector(data.pop("embedding"))
                    candidates[key] = Fact(**data) if kind == "fact" else _lesson(data)
                    similarity = cosine_similarity(query_vector, vector)
                    if similarity > 0.0:
                        vector_scores.append((similarity, key))

                if match_query:
                    fts = f"{table}_fts"
                    matching = self._db.execute(
                        f"""SELECT {table}.id, bm25({fts}) AS score
                            FROM {fts} JOIN {table} ON {fts}.rowid = {table}.id
                            WHERE {eligibility} AND {fts} MATCH ?""",
                        (match_query,),
                    )
                    lexical_scores.extend((row["score"], (kind, row["id"])) for row in matching)

        lexical_ranks = {
            key: rank for rank, (_, key) in enumerate(sorted(lexical_scores), 1)
        }
        vector_ranks = {
            key: rank
            for rank, (_, key) in enumerate(sorted(vector_scores, key=lambda hit: (-hit[0], hit[1])), 1)
        }

        hits = []
        for key in lexical_ranks.keys() | vector_ranks.keys():
            kind, item_id = key
            bm25_rank = lexical_ranks.get(key)
            vector_rank = vector_ranks.get(key)
            score = sum(1 / (_RRF_K + rank) for rank in (bm25_rank, vector_rank) if rank is not None)
            item = candidates[key]
            if isinstance(item, Fact):
                score *= 0.9 + 0.1 * item.confidence
                summary = f"{item.subject} | {item.attribute}: {item.value}"
                quote = item.quote
            else:
                summary = f"{item.project} | {item.category}: {item.symptom} -> {item.fix}"
                quote = ""
            hits.append(
                RecallHit(kind, item_id, score, bm25_rank, vector_rank, summary, quote, asdict(item))
            )
        return sorted(hits, key=lambda hit: (-hit.score, hit.kind, hit.item_id))[:limit]

    def dossier(self, subject: str) -> SubjectDossier:
        subject = subject.strip()
        active, history = [], []
        with self._snapshot():
            for row in self._db.execute(
                f"SELECT {_FACT_COLUMNS} FROM facts WHERE subject = ? ORDER BY id", (subject,)
            ):
                fact = Fact(**dict(row))
                (active if fact.superseded_by is None else history).append(fact)
            outgoing = [
                GraphEdge(**dict(row))
                for row in self._db.execute("SELECT * FROM edges WHERE source = ? ORDER BY id", (subject,))
            ]
            incoming = [
                GraphEdge(**dict(row))
                for row in self._db.execute("SELECT * FROM edges WHERE target = ? ORDER BY id", (subject,))
            ]
        return SubjectDossier(subject, active, history, outgoing, incoming)

    def find_path(
        self, start: str, goal: str, max_depth: int = 4, undirected: bool = False
    ) -> list[str] | None:
        """Find a shortest node path using at most max_depth edges."""
        start, goal = _required(start=start, goal=goal)
        if max_depth < 0:
            raise ValueError("max_depth must be non-negative")
        if start == goal:
            return [start]

        queue = deque([(start, 0)])
        parents: dict[str, str | None] = {start: None}
        neighbors = "SELECT DISTINCT target FROM edges WHERE source = ? ORDER BY target"
        if undirected:
            neighbors = (
                "SELECT target FROM edges WHERE source = ? "
                "UNION SELECT source FROM edges WHERE target = ? ORDER BY 1"
            )

        with self._snapshot():
            while queue:
                node, depth = queue.popleft()
                if depth == max_depth:
                    continue
                params = (node, node) if undirected else (node,)
                for (neighbor,) in self._db.execute(neighbors, params):
                    if neighbor in parents:
                        continue
                    parents[neighbor] = node
                    if neighbor == goal:
                        path = []
                        current: str | None = goal
                        while current is not None:
                            path.append(current)
                            current = parents[current]
                        return path[::-1]
                    queue.append((neighbor, depth + 1))
        return None

    def stats(self) -> StoreStats:
        """Count stored rows and report the logical database size in bytes."""
        row = self._db.execute(
            """SELECT
                (SELECT count(*) FROM facts WHERE superseded_by IS NULL),
                (SELECT count(*) FROM facts WHERE superseded_by IS NOT NULL),
                (SELECT count(*) FROM lessons),
                (SELECT count(*) FROM edges),
                (SELECT page_count FROM pragma_page_count) * (SELECT page_size FROM pragma_page_size)"""
        ).fetchone()
        return StoreStats(*row)

    def export_json(self) -> dict[str, object]:
        """Return JSON-serializable records, including fact history."""
        with self._snapshot():
            return {
                "facts": [
                    asdict(Fact(**dict(row)))
                    for row in self._db.execute(f"SELECT {_FACT_COLUMNS} FROM facts ORDER BY id")
                ],
                "lessons": [
                    asdict(_lesson(row))
                    for row in self._db.execute(f"SELECT {_LESSON_COLUMNS} FROM lessons ORDER BY id")
                ],
                "edges": [
                    dict(row) for row in self._db.execute("SELECT * FROM edges ORDER BY id")
                ],
            }
