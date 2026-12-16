"""Command line.

askduck ask "..." [--setup B] [--model haiku]
askduck catalog build [--model haiku]
askduck catalog show ["question"]
askduck budget
"""

import argparse
import sys
from pathlib import Path

from askduck.catalog.models import load_catalog, save_catalog
from askduck.catalog.render import render
from askduck.config import BUDGET_USD, CATALOG_PATH, DEFAULT_DB
from askduck.ingest.annotator import annotate
from askduck.ingest.profiler import profile
from askduck.llm.budget import Budget, BudgetExceeded
from askduck.llm.models import LLM, MODELS, LLMUnavailable
from askduck.query.executor import Executor
from askduck.query.linker import link
from askduck.setups import SETUPS


def ask(args) -> None:
    with Executor(args.db) as executor:
        reply = SETUPS[args.setup](args.question, LLM(args.model), executor)
    if reply.tables:
        print(f"Tables shown: {', '.join(reply.tables)}")
    if reply.sql:
        print(f"{reply.sql}\n")
    if reply.refusal:
        print(f"Can't answer that: {reply.refusal}")
    elif reply.error:
        sys.exit(f"Failed: {reply.error}")
    else:
        print(" | ".join(reply.result.columns))
        for row in reply.result.rows[:20]:
            print(" | ".join(str(value) for value in row))
        if len(reply.result.rows) > 20:
            print(f"... {len(reply.result.rows) - 20} more rows")


def build_catalog(args) -> None:
    previous = load_catalog(CATALOG_PATH) if CATALOG_PATH.is_file() else None
    catalog = profile(args.db)
    print(f"Profiled {len(catalog.tables)} tables and found {len(catalog.joins)} joins.")
    problems = annotate(catalog, LLM(args.model), previous)
    save_catalog(catalog, CATALOG_PATH)
    print(f"\nSaved to {CATALOG_PATH}")
    if problems:
        print("\nProblems (fix these by hand, or run the build again):")
        print("\n".join(f"  {problem}" for problem in problems))
    print("\nNext: read the file, correct what's wrong and set `reviewed: true` on what you fix.")


def show_catalog(args) -> None:
    catalog = load_catalog(CATALOG_PATH)
    if args.question:
        catalog = link(args.question, catalog)
        print(f"Tables for this question: {', '.join(catalog.tables)}\n")
    print(render(catalog))


def main() -> None:
    parser = argparse.ArgumentParser(prog="askduck")
    commands = parser.add_subparsers(dest="command", required=True)

    ask_parser = commands.add_parser("ask", help="ask a question about the data")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--setup", choices=SETUPS, default="A")
    ask_parser.add_argument("--model", choices=MODELS, default="local")
    ask_parser.add_argument("--db", type=Path, default=DEFAULT_DB)

    catalog = commands.add_parser("catalog", help="build or show the semantic catalog")
    catalog_commands = catalog.add_subparsers(dest="action", required=True)
    build = catalog_commands.add_parser("build", help="profile the data and describe it")
    build.add_argument("--model", choices=MODELS, default="local")
    build.add_argument("--db", type=Path, default=DEFAULT_DB)
    show = catalog_commands.add_parser("show", help="print what the LLM is shown")
    show.add_argument("question", nargs="?", help="show only the tables linked to this question")

    commands.add_parser("budget", help="show how much has been spent")
    args = parser.parse_args()

    try:
        if args.command == "budget":
            print(f"${Budget().spent():.4f} of ${BUDGET_USD:.2f} spent")
        elif args.command == "ask":
            ask(args)
        elif args.action == "build":
            build_catalog(args)
        else:
            show_catalog(args)
    except (FileNotFoundError, LLMUnavailable, BudgetExceeded) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
