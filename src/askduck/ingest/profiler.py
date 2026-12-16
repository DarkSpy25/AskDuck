"""Measures every column of every table and finds the columns that join tables together.

Everything here is plain SQL: no LLM, so the numbers can be trusted.
"""

import duckdb

from askduck.catalog.models import Catalog, Column, Join, Table, Value
from askduck.ingest.loader import quote

# A text column with this many different values or fewer counts as a list of codes, and
# each value gets a meaning.
MAX_CATEGORY_VALUES = 100
MAX_EXAMPLE_LENGTH = 80
ORDERED_TYPES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "FLOAT", "DOUBLE",
                 "DECIMAL", "DATE", "TIME", "TIMESTAMP")  # fmt: skip


def short(value) -> str:
    text = str(value)
    return text if len(text) <= MAX_EXAMPLE_LENGTH else text[: MAX_EXAMPLE_LENGTH - 1] + "…"


def profile_column(con, table: str, column: str, dtype: str, rows: int) -> Column:
    t, c = quote(table), quote(column)
    nulls, distinct = con.execute(
        f"SELECT count(*) - count({c}), count(DISTINCT {c}) FROM {t}"
    ).fetchone()
    stats = {
        "type": dtype,
        "null_pct": round(100 * nulls / rows, 2) if rows else 0.0,
        "distinct": distinct,
        "unique": rows > 0 and nulls == 0 and distinct == rows,
    }
    if dtype.startswith(ORDERED_TYPES):
        low, high = con.execute(f"SELECT min({c}), max({c}) FROM {t}").fetchone()
        stats["min"] = None if low is None else str(low)
        stats["max"] = None if high is None else str(high)

    top = con.execute(
        f"SELECT {c}, count(*) FROM {t} WHERE {c} IS NOT NULL "
        f"GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT {MAX_CATEGORY_VALUES + 1}"
    ).fetchall()
    if dtype == "VARCHAR" and 0 < distinct <= MAX_CATEGORY_VALUES and not stats["unique"]:
        stats["values"] = {str(value): Value(count=count) for value, count in top}
    stats["examples"] = [short(value) for value, _ in top[:3]]
    return Column(**stats)


def find_joins(con, catalog: Catalog) -> list[Join]:
    """Columns with the same name in two tables, where every value on one side appears
    exactly once on the other: the usual sign of a foreign key."""
    joins = []
    names = sorted(catalog.tables)
    for left in names:
        for right in names:
            if left == right:
                continue
            for column, info in catalog.tables[left].columns.items():
                target = catalog.tables[right].columns.get(column)
                if target is None or not target.unique or target.type != info.type:
                    continue
                if info.unique and left > right:
                    continue  # a one-to-one pair: record it once
                c = quote(column)
                orphans = con.execute(
                    f"SELECT count(*) FROM (SELECT {c} FROM {quote(left)} WHERE {c} IS NOT NULL "
                    f"EXCEPT SELECT {c} FROM {quote(right)})"
                ).fetchone()[0]
                if orphans == 0:
                    joins.append(Join(left=f"{left}.{column}", right=f"{right}.{column}"))
    return joins


def profile(db_path) -> Catalog:
    with duckdb.connect(str(db_path), read_only=True) as con:
        tables = {}
        for (table,) in con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main' AND NOT internal "
            "AND NOT starts_with(table_name, '_') ORDER BY table_name"
        ).fetchall():
            rows = con.execute(f"SELECT count(*) FROM {quote(table)}").fetchone()[0]
            columns = con.execute(
                "SELECT column_name, data_type FROM duckdb_columns() "
                "WHERE schema_name = 'main' AND table_name = ? ORDER BY column_index",
                [table],
            ).fetchall()
            tables[table] = Table(
                rows=rows,
                columns={
                    name: profile_column(con, table, name, dtype, rows) for name, dtype in columns
                },
            )
        catalog = Catalog(tables=tables)
        catalog.joins = find_joins(con, catalog)
    return catalog
