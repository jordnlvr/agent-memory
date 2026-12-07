# agent-memory — Architecture & Worker Contract

`agent-memory` is a zero-external-dependency Python 3.11+ local-first hybrid memory engine for AI coding agents backed by SQLite + FTS5 + local semantic vector hashing + quote-backed provenance + engineering lessons ledger + entity graph.

## Core Design Rules

1. **Zero external runtime dependencies:** Python 3.11+ standard library only (`sqlite3`, `math`, `re`, `json`, `argparse`, `dataclasses`, `pathlib`, `datetime`, `collections`, `unittest`).
2. **Provenance-first:** `upsert_fact` enforces a non-empty `quote` by default (preventing agents from storing ungrounded hallucinations) and marks previous active values for `(subject, attribute)` with `superseded_by` instead of silently deleting history.
3. **Hybrid Retrieval (RRF):** Combines SQLite FTS5 BM25 lexical ranking with cosine similarity over normalized local character-trigram/word-hashed vectors (or a user-supplied custom `embed_fn`) via Reciprocal Rank Fusion (`1 / (k + rank)`).
4. **Cross-platform:** Passes cleanly on Ubuntu and Windows across Python 3.11 and 3.12 (`python -m unittest discover -s tests`).

## Module Ownership

- `src/agent_memory/models.py` — Shared immutable dataclasses (already on `main`).
- `src/agent_memory/vectors.py` — Pure stdlib deterministic local text embeddings (`hash_embed`, `cosine_similarity`, `pack_vector`, `unpack_vector`).
- `src/agent_memory/store.py` — `MemoryStore` class (SQLite WAL mode, FTS5 tables, `upsert_fact`, `record_lesson`, `add_edge`, `recall`, `dossier`, `find_path`, `stats`, `export_json`, context manager).
- `src/agent_memory/cli.py` — CLI (`init`, `fact`, `lesson`, `link`, `recall`, `dossier`, `path`, `stats`, `export`, `--db`, `--json`).
- `src/agent_memory/__init__.py` — Public package exports.
- `src/agent_memory/formatting.py` — Clean Markdown / terminal formatters (`format_recall`, `format_dossier`, `format_stats`, `format_path`).
- `skills/agent-memory/SKILL.md` — Drop-in Agent Skill for Claude Code, Codex, Gemini, and Cloudroom.
- `README.md` — Sharp, engineering-first open-source README.
