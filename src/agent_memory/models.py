from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

EmbedFn = Callable[[str], list[float]]


@dataclass(frozen=True)
class Fact:
    id: int
    subject: str
    attribute: str
    value: str
    quote: str
    source: str
    confidence: float
    created_at: str
    superseded_by: int | None = None


@dataclass(frozen=True)
class Lesson:
    id: int
    project: str
    category: str
    symptom: str
    root_cause: str
    fix: str
    verified: bool
    created_at: str


@dataclass(frozen=True)
class GraphEdge:
    id: int
    source: str
    relation: str
    target: str
    note: str
    created_at: str


@dataclass(frozen=True)
class RecallHit:
    kind: str  # "fact" | "lesson"
    item_id: int
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    summary: str
    quote: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SubjectDossier:
    subject: str
    active_facts: list[Fact]
    historical_facts: list[Fact]
    outgoing_edges: list[GraphEdge]
    incoming_edges: list[GraphEdge]


@dataclass(frozen=True)
class StoreStats:
    active_facts: int
    superseded_facts: int
    lessons: int
    edges: int
    db_bytes: int
