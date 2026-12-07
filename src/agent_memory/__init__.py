"""agent-memory: local-first hybrid memory engine for AI coding agents."""

from .formatting import format_dossier, format_path, format_recall, format_stats
from .models import Fact, GraphEdge, Lesson, RecallHit, StoreStats, SubjectDossier
from .store import MemoryStore
from .vectors import cosine_similarity, hash_embed

__version__ = "0.1.0"

__all__ = [
    "MemoryStore",
    "Fact",
    "Lesson",
    "GraphEdge",
    "RecallHit",
    "SubjectDossier",
    "StoreStats",
    "hash_embed",
    "cosine_similarity",
    "format_recall",
    "format_dossier",
    "format_stats",
    "format_path",
    "__version__",
]
