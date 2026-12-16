"""Run one setup over the eval questions and save the scores.

python -m eval.run_eval --check-gold                  check your own SQL, no LLM involved
python -m eval.run_eval --setup A --model local       run the dev questions for free
python -m eval.run_eval --setup B --model local       with the catalog
python -m eval.run_eval --setup A --model haiku       paid
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from askduck.config import DEFAULT_DB
from askduck.llm.budget import BudgetExceeded
from askduck.llm.models import LLM, MODELS, LLMUnavailable
from askduck.query.executor import Executor, QueryError
from askduck.setups import SETUPS, catalog_path
from eval.metrics import OUTCOMES, rows_match, summarise

EVAL_DIR = Path(__file__).parent
DEFAULT_QUESTIONS = EVAL_DIR / "datasets" / "olist" / "questions.yaml"


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")  # so a misspelled field is an error

    id: str
    question: str
    split: Literal["dev", "test"]
    gold_sql: str | None = None
    should_refuse: bool = False
    ordered: bool = False
    tags: list[str] = []

    @model_validator(mode="after")
    def check(self):
        if self.should_refuse == bool(self.gold_sql):
            raise ValueError(f"{self.id}: give either gold_sql or should_refuse: true")
        return self


def load_questions(path: Path) -> list[Question]:
    questions = [Question(**item) for item in yaml.safe_load(path.read_text()) or []]
    ids = [q.id for q in questions]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Duplicate question ids: {', '.join(duplicates)}")
    return questions


def gold_rows(question: Question, executor: Executor) -> list[tuple]:
    try:
        result = executor.run(question.gold_sql)
    except QueryError as e:
        raise ValueError(f"The gold SQL for '{question.id}' fails: {e}") from e
    if result.truncated:
        raise ValueError(
            f"The gold SQL for '{question.id}' returns more than {executor.max_rows} rows."
        )
    return result.rows


def score(question: Question, answer, executor: Executor) -> str:
    if answer.refusal:
        return "correct" if question.should_refuse else "refused"
    if answer.error:
        return "error"
    if question.should_refuse or answer.result.truncated:
        return "wrong_answer"
    expected = gold_rows(question, executor)
    matches = rows_match(expected, answer.result.rows, question.ordered)
    return "correct" if matches else "wrong_answer"


def check_gold(questions: list[Question], executor: Executor) -> bool:
    ok = True
    for question in questions:
        if question.should_refuse:
            print(f"-     {question.id}: should be refused")
            continue
        try:
            rows = gold_rows(question, executor)
        except ValueError as e:
            ok = False
            print(f"FAIL  {e}")
            continue
        note = "   <- no rows, is that right?" if not rows else ""
        print(f"ok    {question.id}: {len(rows)} rows, first: {rows[0] if rows else None}{note}")
    return ok


def run(questions: list[Question], setup: str, llm: LLM, executor: Executor) -> list[dict]:
    # Check all gold SQL first, so a typo can't stop a run that has already cost money.
    for question in questions:
        if question.gold_sql:
            gold_rows(question, executor)

    records = []
    for question in questions:
        answer = SETUPS[setup](question.question, llm, executor)
        outcome = score(question, answer, executor)
        usage = answer.llm
        records.append(
            {
                "id": question.id,
                "question": question.question,
                "tags": question.tags,
                "outcome": outcome,
                "sql": answer.sql,
                "refusal": answer.refusal,
                "error": answer.error,
                "input_tokens": usage.input_tokens if usage else 0,
                "output_tokens": usage.output_tokens if usage else 0,
                "cost_usd": usage.cost_usd if usage else 0.0,
                "latency_s": usage.latency_s if usage else None,
                "cached": usage.cached if usage else None,
                "tables": answer.tables or None,
            }
        )
        print(f"{outcome:<13}{question.id}: {question.question}")
    return records


def catalog_hash() -> str:
    """Fingerprint of the catalog, so results can be tied to the version that produced them."""
    return hashlib.sha256(catalog_path.read_bytes()).hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--setup", choices=SETUPS, default="A")
    parser.add_argument("--model", choices=MODELS, default="local")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, help="only run the first N questions")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--check-gold", action="store_true", help="only check the gold SQL")
    args = parser.parse_args()

    try:
        questions = load_questions(args.questions)
        if not questions:
            sys.exit(f"No questions yet. Add some to {args.questions}")
        with Executor(args.db) as executor:
            if args.check_gold:
                sys.exit(0 if check_gold(questions, executor) else 1)
            selected = [q for q in questions if q.split == args.split][: args.limit]
            if not selected:
                sys.exit(f"No questions in the {args.split} split.")
            records = run(selected, args.setup, LLM(args.model), executor)
    except (FileNotFoundError, LLMUnavailable, BudgetExceeded) as e:
        sys.exit(f"{e}\nNo results were saved. Finished answers are cached, so a rerun is free.")
    except (ValidationError, ValueError, yaml.YAMLError) as e:
        sys.exit(f"Problem with the eval questions: {e}")

    summary = summarise(records)
    now = datetime.now()
    output = (
        EVAL_DIR / "results" / f"{now:%Y%m%d-%H%M%S}_{args.setup}_{args.model}_{args.split}.json"
    )
    config = MODELS[args.model]
    output.write_text(
        json.dumps(
            {
                "time": now.isoformat(timespec="seconds"),
                "setup": args.setup,
                "model": config.model,
                "model_params": config.params,
                "split": args.split,
                "catalog_sha256": catalog_hash() if args.setup != "A" else None,
                "limit": args.limit,
                "summary": summary,
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    safe = summary["safe_failure_rate"]
    print(f"\nAccuracy      {summary['accuracy']:.0%} of {summary['questions']} questions")
    print("Outcomes      " + ", ".join(f"{summary[o]} {o}" for o in OUTCOMES))
    print(f"Safe failures {'n/a' if safe is None else f'{safe:.0%} of the failures'}")
    print(f"Cost          ${summary['cost_usd']:.4f} without the cache")
    print(f"Saved to      {output.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
