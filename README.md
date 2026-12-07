# agent-memory

[![CI](https://github.com/jordnlvr/agent-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/jordnlvr/agent-memory/actions/workflows/ci.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)

Coding agents forget architectural decisions between sessions, present stale preferences as current, and debug the same failures again. `agent-memory` keeps decisions, their original evidence, and verified fixes searchable from the next session.

One local SQLite database holds the facts, FTS5 index, vectors, lessons, and entity graph. The default engine runs offline with zero runtime dependencies, zero Docker, and zero vector database servers.

## Quickstart

Install from a checkout. You'll need Python 3.11 or later with SQLite FTS5 support.

```sh
pip install -e .
```

### CLI

```sh
agent-memory --db memory.sqlite3 init
agent-memory --db memory.sqlite3 fact --subject api --attribute database --value SQLite --quote "Use SQLite for the API database." --source ADR-001
agent-memory --db memory.sqlite3 lesson --project example --category sqlite --symptom "Reports blocked API writes" --root-cause "The database used rollback journaling during long reads" --fix "Enabled WAL and verified writes during a report"
agent-memory --db memory.sqlite3 link --source worker --relation calls --target api
agent-memory --db memory.sqlite3 recall "SQLite writes during reports"
agent-memory --db memory.sqlite3 dossier api
agent-memory --db memory.sqlite3 path worker api
```

Add the global `--json` flag before a subcommand for machine-readable output, for example `agent-memory --db memory.sqlite3 --json recall "SQLite"`.

### Python

```python
from agent_memory import MemoryStore

with MemoryStore("memory.sqlite3") as memory:
    memory.upsert_fact(
        subject="api",
        attribute="database",
        value="SQLite",
        quote="Use SQLite for the API database.",
        source="ADR-001",
    )
    for hit in memory.recall("API database"):
        print(hit.kind, hit.summary, hit.quote)
```

Pass `embed_fn` to plug in a custom embedding function. It takes a string and returns a fixed-length list of floats. Use the same function for indexing and querying a database.

```python
def embed_text(text: str) -> list[float]:
    # A small demo embedding keyed to storage terms.
    text = text.casefold()
    return [1.0, float("sqlite" in text), float("postgres" in text)]


with MemoryStore("custom.sqlite3", embed_fn=embed_text) as memory:
    print(memory.recall("SQLite"))
```

## Architecture

- **Quote-backed facts.** Fact writes require a non-empty evidence quote by default. Recall and dossiers surface that evidence alongside the stored decision.
- **Non-destructive superseding.** Changing a value for the same subject and attribute marks the previous fact superseded. Recall excludes superseded facts by default, while the dossier keeps their history.
- **Hybrid retrieval.** Reciprocal Rank Fusion (RRF) combines FTS5 BM25 rank with cosine-similarity rank from local, hashed word and character-trigram vectors.
- **Engineering lessons.** A separate searchable ledger keeps the symptom, root cause, fix, and verification status together.
- **Entity graph.** Directional relations connect components and other entities. Breadth-first search finds the shortest path within the configured depth.
- **Drop-in Agent Skill.** Copy the `agent-memory` skill directory into your agent's skill directory. It tells the agent when to recall, record decisions and fixes, and link entities. [Agent Skill](skills/agent-memory/SKILL.md)

## Tests

```sh
python -m unittest discover -s tests -p "test_*.py" -v
```
