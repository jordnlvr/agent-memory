from __future__ import annotations

from .models import RecallHit, StoreStats, SubjectDossier


def format_recall(hits: list[RecallHit]) -> str:
    return "\n".join(f"[{h.kind}#{h.item_id}] {h.summary}" for h in hits)


def format_dossier(dossier: SubjectDossier) -> str:
    return f"# {dossier.subject} ({len(dossier.active_facts)} active facts)"


def format_stats(stats: StoreStats) -> str:
    return f"facts={stats.active_facts} lessons={stats.lessons} edges={stats.edges}"


def format_path(path: list[str] | None) -> str:
    return " -> ".join(path) if path else "No path found."
