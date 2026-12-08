# agent-memory

A single-file Python memory engine for coding agents — SQLite, FTS5 BM25, local semantic vectors, quote-backed facts, engineering lessons, and a lightweight entity graph with **zero external dependencies**.

```python
from agent_memory import MemoryStore

with MemoryStore("project.db") as mem:
    # Facts require an evidence quote — no ungrounded hallucinations.
    mem.upsert_fact(
        subject="payments-api",
        attribute="database",
        value="PostgreSQL 17",
        quote="Decided to standardize on PostgreSQL 17 for ACID billing writes.",
        source="ADR-014",
    )

    # Record verified root causes so agents stop re-debugging the same bug.
    mem.record_lesson(
        project="payments-api",
        category="sqlite",
        symptom="Background exports locked checkout writes",
        root_cause="Rollback journal mode blocked concurrent readers/writers",
        fix="Enabled WAL mode and verified concurrent writes under load",
    )

    # Hybrid retrieval (FTS5 BM25 + local trigram vectors fused with RRF).
    for hit in mem.recall("checkout write lock"):
        print(f"{hit.score:.4f} [{hit.kind}] {hit.summary}\n  > {hit.quote}")
```

---

### Why SQLite + Provenance instead of another vector DB

Most agent memory prototypes dump chat summaries into a vector store with no provenance. Two weeks later, the agent cites a hallucinated preference or repeats a bug fix you already solved — and you have no idea where the memory came from.

`agent-memory` keeps everything in one portable `.db` file (Python 3.11+ standard library only — no Docker, no Qdrant, no API keys required):

- **Evidence quotes enforced by default:** `upsert_fact()` raises `ValueError` on an empty quote unless `require_quote=False` is passed explicitly.
- **Superseding history, never silent overwrites:** Updating `(subject, attribute)` links the old row via `superseded_by` so `recall()` returns current truth while `dossier(subject)` preserves full audit history.
- **Hybrid Reciprocal Rank Fusion (RRF):** Combines SQLite FTS5 BM25 lexical matches with cosine similarity over deterministic `blake2b` word + character-trigram vectors (handling typos like `postgrs` offline). Pass any `embed_fn: Callable[[str], list[float]]` to plug in Ollama, OpenAI, or local sentence-transformers.
- **Separate lessons ledger & BFS graph:** Keeps debugging lessons distinct from user facts, and connects entities with directed edges (`add_edge`, `find_path`).

---

### Install & CLI

```sh
pip install jordnlvr-agent-memory

agent-memory --db memory.db init
agent-memory --db memory.db fact --subject api --attribute auth --value OIDC --quote "Use OIDC without static secrets."
agent-memory --db memory.db link --source worker --relation calls --target api
agent-memory --db memory.db recall "static secrets"
agent-memory --db memory.db dossier api
agent-memory --db memory.db path worker api
agent-memory --db memory.db --json stats
```

For coding-agent integration, see [`skills/agent-memory/SKILL.md`](./skills/agent-memory/SKILL.md).

### Tests

```sh
python -m unittest discover -s tests -p "test_*.py" -v
```

---

[![CI](https://github.com/jordnlvr/agent-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/jordnlvr/agent-memory/actions/workflows/ci.yml) · MIT License · Python 3.11+ · Stdlib only
