"""Command line: askduck ask "..." and askduck budget."""

import argparse
import sys
from pathlib import Path

from askduck.baseline.text_to_sql import answer
from askduck.config import BUDGET_USD, DEFAULT_DB
from askduck.llm.budget import Budget, BudgetExceeded
from askduck.llm.models import LLM, MODELS, LLMUnavailable
from askduck.query.executor import Executor


def ask(args) -> None:
    with Executor(args.db) as executor:
        reply = answer(args.question, LLM(args.model), executor)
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


def main() -> None:
    parser = argparse.ArgumentParser(prog="askduck")
    commands = parser.add_subparsers(dest="command", required=True)
    ask_parser = commands.add_parser("ask", help="ask a question about the data")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--model", choices=MODELS, default="local")
    ask_parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    commands.add_parser("budget", help="show how much has been spent")
    args = parser.parse_args()

    if args.command == "budget":
        print(f"${Budget().spent():.4f} of ${BUDGET_USD:.2f} spent")
        return
    try:
        ask(args)
    except (FileNotFoundError, LLMUnavailable, BudgetExceeded) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
