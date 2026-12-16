"""Has an LLM describe the tables, columns and coded values, then merges in your corrections."""

from collections.abc import Callable

from pydantic import BaseModel, Field

from askduck.catalog.models import Catalog, SemanticType, Table
from askduck.llm.models import LLM

TABLE_PROMPT = """\
You document a database so that people can ask questions about it in plain English and \
get correct answers.

For the table, write a description: what one row is, in one or two sentences.

For every column, write:
- description: what it holds, in one or two sentences. Use the statistics. If the values \
are unique per row, say what one value identifies. If values repeat, say what they identify \
and what repeats mean. If a name could be misread, say what the column is not.
- synonyms: up to 5 words or short phrases in English that people might use for it.
- semantic_type and unit (for example BRL, grams, cm), or null if there is no unit.

Only state what the names, statistics and examples support. If something is unclear, say \
so instead of guessing."""

VALUES_PROMPT = """\
You document a database so that people can ask questions about it in plain English.

The column below holds codes. For every value, give its meaning in plain English and up to \
4 synonyms: other words or translations people might use for it. If a value's meaning is \
unclear, say so instead of guessing."""


class ColumnNote(BaseModel):
    name: str
    description: str
    synonyms: list[str]
    semantic_type: SemanticType
    unit: str | None = Field(description="Unit of measurement, or null")


class TableNote(BaseModel):
    description: str
    columns: list[ColumnNote]


class ValueNote(BaseModel):
    value: str
    meaning: str
    synonyms: list[str]


class ValueNotes(BaseModel):
    values: list[ValueNote]


def describe_table(name: str, table: Table, catalog: Catalog) -> str:
    lines = [f"Table {name}: {table.rows:,} rows", "", "Columns:"]
    for column, info in table.columns.items():
        facts = [info.type, f"{info.distinct:,} different values"]
        if info.unique:
            facts.append("unique per row")
        if info.null_pct:
            facts.append(f"{info.null_pct}% empty")
        if info.min is not None:
            facts.append(f"from {info.min} to {info.max}")
        if info.examples:
            facts.append("most common: " + ", ".join(repr(e) for e in info.examples))
        lines.append(f"- {column}: " + "; ".join(facts))
    joins = [f"{j.left} = {j.right}" for j in catalog.joins if name in j.tables()]
    if joins:
        lines += ["", "Joins with other tables:"] + [f"- {join}" for join in joins]
    others = [
        f"- {other}: {', '.join(t.columns)}" for other, t in catalog.tables.items() if other != name
    ]
    if others:
        lines += ["", "Other tables in the database:"] + others
    return "\n".join(lines)


def describe_values(table: str, column: str, catalog: Catalog) -> str:
    info = catalog.tables[table].columns[column]
    lines = [f"Column {table}.{column}"]
    if info.description:
        lines.append(f"Description: {info.description}")
    lines += ["", "Values (with how many rows have each):"]
    lines += [f"- {value!r}: {v.count:,}" for value, v in info.values.items()]
    return "\n".join(lines)


def annotate(
    catalog: Catalog,
    llm: LLM,
    previous: Catalog | None = None,
    progress: Callable[[str], None] = print,
) -> list[str]:
    """Fill in descriptions, keeping every reviewed entry from ``previous``.

    Returns the problems found, such as replies the model got wrong. Answers are cached, so
    running it again only pays for what changed.
    """
    problems = []
    if previous:
        keep_reviewed(catalog, previous)

    for name, table in catalog.tables.items():
        if table.reviewed and all(c.reviewed for c in table.columns.values()):
            continue
        progress(f"Describing table {name}")
        reply = llm.ask(TABLE_PROMPT, describe_table(name, table, catalog), TableNote)
        if reply.parsed is None:
            problems.append(f"{name}: no usable reply ({reply.error})")
            continue
        if not table.reviewed:
            table.description = reply.parsed.description
        notes = {note.name: note for note in reply.parsed.columns}
        for column, info in table.columns.items():
            note = notes.get(column)
            if info.reviewed:
                continue
            if note is None:
                problems.append(f"{name}.{column}: the model skipped this column")
                continue
            info.description = note.description
            info.synonyms = note.synonyms
            info.semantic_type = note.semantic_type
            info.unit = note.unit

    for name, table in catalog.tables.items():
        for column, info in table.columns.items():
            if not info.values or all(v.reviewed for v in info.values.values()):
                continue
            progress(f"Explaining the values of {name}.{column}")
            reply = llm.ask(VALUES_PROMPT, describe_values(name, column, catalog), ValueNotes)
            if reply.parsed is None:
                problems.append(f"{name}.{column} values: no usable reply ({reply.error})")
                continue
            notes = {note.value: note for note in reply.parsed.values}
            for value, entry in info.values.items():
                note = notes.get(value)
                if entry.reviewed:
                    continue
                if note is None:
                    problems.append(f"{name}.{column} = {value!r}: the model skipped this value")
                    continue
                entry.meaning, entry.synonyms = note.meaning, note.synonyms
    return problems


def keep_reviewed(catalog: Catalog, previous: Catalog) -> None:
    """Copy your reviewed descriptions into a freshly profiled catalog."""
    for name, table in catalog.tables.items():
        old = previous.tables.get(name)
        if old is None:
            continue
        if old.reviewed:
            table.description, table.reviewed = old.description, True
        for column, info in table.columns.items():
            old_column = old.columns.get(column)
            if old_column is None:
                continue
            if old_column.reviewed:
                info.description = old_column.description
                info.synonyms = old_column.synonyms
                info.semantic_type = old_column.semantic_type
                info.unit = old_column.unit
                info.reviewed = True
            for value, entry in (info.values or {}).items():
                old_value = (old_column.values or {}).get(value)
                if old_value and old_value.reviewed:
                    entry.meaning, entry.synonyms = old_value.meaning, old_value.synonyms
                    entry.reviewed = True
