"""Command-line entry point for agent-memory."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from dataclasses import asdict

from .formatting import format_dossier, format_path, format_recall, format_stats
from .store import MemoryStore


def _global_options(
    parser: argparse.ArgumentParser, db_default: str, json_default: bool | str
) -> None:
    parser.add_argument("--db", default=db_default, metavar="PATH", help="SQLite database path")
    parser.add_argument("--json", action="store_true", default=json_default, help="output JSON")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-memory", description="Local hybrid memory store")
    _global_options(parser, os.environ.get("AGENT_MEMORY_DB") or "./agent_memory.db", False)
    common = argparse.ArgumentParser(add_help=False)
    _global_options(common, argparse.SUPPRESS, argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("init", parents=[common], help="initialize the database")

    fact = commands.add_parser("fact", parents=[common], help="record a quote-backed fact")
    for field in ("subject", "attribute", "value", "quote"):
        fact.add_argument(f"--{field}", required=True)
    fact.add_argument("--source", default="manual")
    fact.add_argument("--confidence", type=float, default=1.0)

    lesson = commands.add_parser("lesson", parents=[common], help="record an engineering lesson")
    for field in ("project", "category", "symptom", "root-cause", "fix"):
        lesson.add_argument(f"--{field}", required=True)
    lesson.add_argument("--unverified", action="store_true")

    link = commands.add_parser("link", parents=[common], help="add a directed relationship")
    for field in ("source", "relation", "target"):
        link.add_argument(f"--{field}", required=True)
    link.add_argument("--note", default="")

    recall = commands.add_parser("recall", parents=[common], help="search facts and lessons")
    recall.add_argument("query")
    recall.add_argument("--limit", type=int, default=8)
    recall.add_argument("--include-superseded", action="store_true")

    dossier = commands.add_parser("dossier", parents=[common], help="show a subject's facts and edges")
    dossier.add_argument("subject")

    path = commands.add_parser("path", parents=[common], help="find a shortest relationship path")
    path.add_argument("start")
    path.add_argument("goal")
    path.add_argument("--max-depth", type=int, default=4)
    path.add_argument("--undirected", action="store_true")

    commands.add_parser("stats", parents=[common], help="show database counts and size")
    commands.add_parser("export", parents=[common], help="export all records as JSON")
    return parser


def _run(store: MemoryStore, args: argparse.Namespace) -> str:
    match args.command:
        case "init":
            result = {"db": args.db}
            plain = f"Initialized {args.db}"
        case "fact":
            result = store.upsert_fact(
                args.subject, args.attribute, args.value, args.quote, args.source, args.confidence
            )
            plain = f"Recorded fact #{result.id}"
        case "lesson":
            result = store.record_lesson(
                args.project, args.category, args.symptom, args.root_cause, args.fix, not args.unverified
            )
            plain = f"Recorded lesson #{result.id}"
        case "link":
            result = store.add_edge(args.source, args.relation, args.target, args.note)
            plain = f"Linked {result.source} -> {result.target} ({result.relation})"
        case "recall":
            result = store.recall(args.query, args.limit, args.include_superseded)
            plain = format_recall(result)
        case "dossier":
            result = store.dossier(args.subject)
            plain = format_dossier(result)
        case "path":
            result = store.find_path(args.start, args.goal, args.max_depth, args.undirected)
            plain = format_path(result)
        case "stats":
            result = store.stats()
            plain = format_stats(result)
        case "export":
            return json.dumps(store.export_json(), indent=2)

    return json.dumps(result, default=asdict, indent=2) if args.json else plain


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        return int(error.code)

    try:
        with MemoryStore(args.db) as store:
            output = _run(store, args)
    except ValueError as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 2
    except (OSError, sqlite3.Error) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 1

    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
