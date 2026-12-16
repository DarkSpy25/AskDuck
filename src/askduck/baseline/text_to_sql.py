"""Setup A, the baseline: raw schema + question -> SQL, one attempt, no extra help.

Setups B and C reuse it with a richer schema text, so the only difference is the schema.

Every later setup is compared with this one, so it has to be a fair opponent. It gets a clear
prompt and may refuse. It gets no descriptions, sample values, examples or retries, because
those are the features being measured.
"""

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from askduck.config import DATASET_TODAY
from askduck.llm.models import LLM, LLMResult
from askduck.query.executor import Executor, QueryError, QueryResult

SYSTEM = """\
You translate questions into SQL for DuckDB.

Rules:
- Write exactly one SELECT statement, using only the tables and columns in the schema.
- Return only the columns the question asks for, in the order it mentions them.
- Today's date is {today}. Use it for relative dates such as "last month".
- If the schema does not contain the data needed to answer, set answerable to false, \
leave sql null, and give the reason. Do not guess.

Schema:
{schema}"""


class SQLAnswer(BaseModel):
    answerable: bool = Field(description="Whether the schema can answer the question")
    sql: str | None = Field(description="One DuckDB SELECT statement, or null")
    reason: str | None = Field(description="Why the question can't be answered, or null")


@dataclass
class Answer:
    """What a setup returns. Exactly one of result, refusal and error is set."""

    sql: str | None = None
    result: QueryResult | None = None
    refusal: str | None = None
    error: str | None = None
    llm: LLMResult | None = None
    tables: list[str] = field(default_factory=list)  # setup C: the tables it was shown


def answer(question: str, llm: LLM, executor: Executor, schema: str | None = None) -> Answer:
    """Answer with the given schema text, or the bare CREATE TABLE statements if none."""
    schema = schema if schema is not None else executor.schema()
    system = SYSTEM.format(today=DATASET_TODAY, schema=schema)
    reply = llm.ask(system, question, SQLAnswer)
    if reply.parsed is None:
        return Answer(error=reply.error, llm=reply)
    if not reply.parsed.answerable:
        return Answer(refusal=reply.parsed.reason or "No reason given.", llm=reply)
    if not reply.parsed.sql:
        return Answer(error="The model returned no SQL.", llm=reply)
    sql = reply.parsed.sql
    try:
        return Answer(sql=sql, result=executor.run(sql), llm=reply)
    except QueryError as e:
        return Answer(sql=sql, error=str(e), llm=reply)
