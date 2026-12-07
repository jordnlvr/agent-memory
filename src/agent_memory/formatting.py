from __future__ import annotations

import re

from .models import Fact, RecallHit, StoreStats, SubjectDossier


_UNSAFE_INLINE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]+"
)


def _inline(value: str) -> str:
    return _UNSAFE_INLINE.sub(" ", value).strip()


def _append_quote(lines: list[str], quote: str) -> None:
    quote = _inline(quote)
    if quote:
        lines.extend(("", f'> "{quote}"', ""))


def _format_fact(fact: Fact) -> str:
    return (
        f"- **{_inline(fact.attribute)}** = {_inline(fact.value)} "
        f"(#{fact.id}, confidence {fact.confidence:.2f}, source {_inline(fact.source)})"
    )


def format_recall(hits: list[RecallHit]) -> str:
    if not hits:
        return "No matching memories found."

    entries = []
    for hit in hits:
        tags = [f"{hit.kind.upper()} #{hit.item_id}", f"score {hit.score:.4f}"]
        if hit.bm25_rank is not None:
            tags.append(f"BM25 #{hit.bm25_rank}")
        if hit.vector_rank is not None:
            tags.append(f"vector #{hit.vector_rank}")
        lines = [f"- **{' | '.join(tags)}** - {_inline(hit.summary)}"]
        _append_quote(lines, hit.quote)
        entries.append("\n".join(lines).rstrip())
    return "\n\n".join(entries)


def format_dossier(dossier: SubjectDossier) -> str:
    lines = [f"# {_inline(dossier.subject)}", "", "## Active Facts", ""]
    for fact in dossier.active_facts:
        lines.append(_format_fact(fact))
        _append_quote(lines, fact.quote)
    if not dossier.active_facts:
        lines.append("No active facts.")

    if dossier.historical_facts:
        if lines[-1]:
            lines.append("")
        lines.extend(("## Superseding History", ""))
        for fact in dossier.historical_facts:
            entry = _format_fact(fact)
            if fact.superseded_by is not None:
                entry += f" -> superseded by #{fact.superseded_by}"
            lines.append(entry)
            _append_quote(lines, fact.quote)

    if lines[-1]:
        lines.append("")
    lines.extend(("## Graph Relations", ""))
    for label, edges in (
        ("Outgoing", dossier.outgoing_edges),
        ("Incoming", dossier.incoming_edges),
    ):
        for edge in edges:
            lines.append(
                f"- **{label}**: {_inline(edge.source)} "
                f"-[{_inline(edge.relation)}]-> {_inline(edge.target)}"
            )
    if not (dossier.outgoing_edges or dossier.incoming_edges):
        lines.append("No graph relations.")
    return "\n".join(lines)


def format_stats(stats: StoreStats) -> str:
    if stats.db_bytes >= 1024**2:
        size = f"{stats.db_bytes / 1024**2:.1f} MB"
    elif stats.db_bytes >= 1024:
        size = f"{stats.db_bytes / 1024:.1f} KB"
    else:
        size = f"{stats.db_bytes} B"
    return "\n".join(
        (
            f"Active facts: {stats.active_facts}",
            f"Superseded facts: {stats.superseded_facts}",
            f"Lessons: {stats.lessons}",
            f"Graph edges: {stats.edges}",
            f"Database size: {size}",
        )
    )


def format_path(path: list[str] | None) -> str:
    return " -> ".join(_inline(step) for step in path) if path else "No path found."
