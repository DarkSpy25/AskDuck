import datetime as dt
from decimal import Decimal

import pytest

from askduck.baseline.text_to_sql import Answer
from askduck.query.executor import Executor, QueryError
from eval import run_eval
from eval.metrics import rows_match, summarise


@pytest.mark.parametrize(
    "expected, actual, ordered, same",
    [
        ([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], False, True),
        ([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], True, False),
        ([(1, "a"), (2, "b")], [("a", 1), ("b", 2)], False, True),
        ([(1, "a"), (2, "b")], [(1, "b"), (2, "a")], False, False),
        ([(1,), (1,)], [(1,)], False, False),
        ([(1,)], [(1, 2)], False, False),
        ([(154.1007,)], [(Decimal("154.10"),)], False, True),
        ([(0.0312,)], [(0.0349,)], False, False),
        ([(dt.datetime(2018, 1, 1),)], [(dt.date(2018, 1, 1),)], False, True),
        ([(None,)], [(0,)], False, False),
        ([], [], False, True),
    ],
)
def test_rows_match(expected, actual, ordered, same):
    assert rows_match(expected, actual, ordered) is same


QUESTIONS = """
- {id: right, question: q, split: dev, gold_sql: SELECT count(*) FROM orders}
- {id: wrong, question: q, split: dev, gold_sql: SELECT 99}
- {id: broken, question: q, split: dev, gold_sql: SELECT 1}
- {id: refused, question: q, split: dev, gold_sql: SELECT 2}
- {id: good-refusal, question: q, split: dev, should_refuse: true}
- {id: should-have-refused, question: q, split: test, should_refuse: true}
"""


def test_scoring_from_file_to_summary(db, tmp_path, monkeypatch):
    path = tmp_path / "q.yaml"
    path.write_text(QUESTIONS)
    questions = run_eval.load_questions(path)
    replies = iter(
        ["SELECT count(*) FROM orders", "SELECT 1", "SELECT nope", None, None, "SELECT 1"]
    )

    def fake_setup(question, llm, executor):
        sql = next(replies)
        if sql is None:
            return Answer(refusal="no")
        try:
            return Answer(sql=sql, result=executor.run(sql))
        except QueryError as e:
            return Answer(sql=sql, error=str(e))

    monkeypatch.setitem(run_eval.SETUPS, "A", fake_setup)
    with Executor(db) as ex:
        records = run_eval.run(questions, "A", None, ex)
    assert [r["outcome"] for r in records] == [
        "correct", "wrong_answer", "error", "refused", "correct", "wrong_answer",
    ]  # fmt: skip
    summary = summarise(records)
    assert summary["accuracy"] == pytest.approx(2 / 6)
    assert summary["safe_failure_rate"] == pytest.approx(2 / 4)


def test_broken_gold_sql_stops_the_run_before_any_question_is_asked(db, monkeypatch):
    monkeypatch.setitem(run_eval.SETUPS, "A", lambda *_: pytest.fail("a question was asked"))
    question = run_eval.Question(id="x", question="q", split="dev", gold_sql="SELECT nope")
    with Executor(db) as ex, pytest.raises(ValueError, match="gold SQL for 'x'"):
        run_eval.run([question], "A", None, ex)


@pytest.mark.parametrize(
    "text",
    [
        "- {id: a, question: q, split: dev}",
        "- {id: a, question: q, split: dev, should_refuse: true, gold_sql: SELECT 1}",
        "- {id: a, question: q, split: dev, gold_sql: SELECT 1, order: true}",
        "- {id: a, question: q, split: dev, gold_sql: SELECT 1}\n" * 2,
    ],
)
def test_mistakes_in_the_questions_file_are_caught(tmp_path, text):
    path = tmp_path / "q.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        run_eval.load_questions(path)
