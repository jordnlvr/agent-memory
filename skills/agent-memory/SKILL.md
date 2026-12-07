---
name: agent-memory
description: Retrieve project decisions and verified bug fixes before coding, then save quote-backed decisions, engineering lessons, and entity links to a local agent-memory database.
---

# Agent Memory

Use the installed `agent-memory` CLI and the project's configured database path. Pass `--db <path>` before the subcommand. Keep using the same database throughout the task.

## Recall before acting

Run `agent-memory --db <path> recall "<component and decision or error>"` before changing code that depends on a prior decision or debugging a recurring failure. Use `dossier "<subject>"` to see current facts, evidence, and superseding history. Check relevant evidence against current instructions and the code.

## Record durable knowledge

- **Decisions.** Run `agent-memory --db <path> fact --subject "<entity>" --attribute "<decision slot>" --value "<decision>" --quote "<verbatim user wording>" --source "<source reference>"`. Copy the user's exact words and use a source the next agent can locate. Skip the write if the evidence is unavailable. Reuse the same subject and attribute when the user changes a decision so its history stays attached.
- **Bug fixes.** Run `agent-memory --db <path> lesson --project "<project>" --category "<category>" --symptom "<observed failure>" --root-cause "<confirmed cause>" --fix "<change and verification>"`. Use `--unverified` when the fix still needs its acceptance check.
- **Entity links.** Run `agent-memory --db <path> link --source "<source entity>" --relation "<directional relation>" --target "<target entity>"`. Use stable names, for example `worker` → `calls` → `api`. Inspect the resulting chain with `path "<source>" "<target>"`.

Pass evidence as a literal shell argument. Keep credentials and sensitive identifiers out of the database.
