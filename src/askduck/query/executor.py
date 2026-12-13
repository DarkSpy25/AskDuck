"""Run untrusted SELECT queries safely.

Layers of protection: the database is opened read-only, DuckDB's file and network access is
off, its settings are locked, only a single SELECT is accepted, and both run time and result
size are limited.
"""

import threading
from dataclasses import dataclass
from pathlib import Path

import duckdb

from askduck.config import MAX_ROWS, QUERY_TIMEOUT_S


class QueryError(Exception):
    """The query was rejected or failed. The message is written so an LLM can act on it."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool = False


class Executor:
    def __init__(self, db_path: Path, max_rows: int = MAX_ROWS, timeout_s: float = QUERY_TIMEOUT_S):
        if not Path(db_path).is_file():
            raise FileNotFoundError(f"No database at {db_path}. Load the data first.")
        self.max_rows = max_rows
        self.timeout_s = timeout_s
        self._con = duckdb.connect(str(db_path), read_only=True)
        self._con.execute("SET enable_external_access = false")
        self._con.execute("SET lock_configuration = true")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._con.close()

    def schema(self) -> str:
        """The tables as CREATE TABLE statements: names and types only, nothing explained."""
        rows = self._con.execute(
            "SELECT table_name, column_name, data_type FROM duckdb_columns() "
            "WHERE schema_name = 'main' AND NOT internal AND NOT starts_with(table_name, '_nlq_') "
            "ORDER BY table_name, column_index"
        ).fetchall()
        tables: dict[str, list[str]] = {}
        for table, column, dtype in rows:
            tables.setdefault(table, []).append(f"  {column} {dtype}")
        return "\n\n".join(
            f"CREATE TABLE {table} (\n" + ",\n".join(columns) + "\n);"
            for table, columns in tables.items()
        )

    def run(self, sql: str) -> QueryResult:
        try:
            statements = self._con.extract_statements(sql)
        except duckdb.Error as e:
            raise QueryError(f"Could not parse the SQL. {e}") from e
        if len(statements) != 1:
            raise QueryError(f"Expected exactly one statement, got {len(statements)}.")
        if statements[0].type != duckdb.StatementType.SELECT:
            raise QueryError("Only SELECT queries are allowed.")

        timed_out = threading.Event()

        def stop():
            timed_out.set()
            self._con.interrupt()

        timer = threading.Timer(self.timeout_s, stop)
        timer.start()
        try:
            # EXPLAIN catches wrong names and types without touching the data.
            self._con.execute("EXPLAIN " + statements[0].query)
            cursor = self._con.execute(statements[0].query)
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchmany(self.max_rows + 1)
        except duckdb.Error as e:
            if timed_out.is_set():
                raise QueryError(f"The query took longer than {self.timeout_s:g} seconds.") from e
            raise QueryError(str(e)) from e
        finally:
            timer.cancel()
        return QueryResult(columns, rows[: self.max_rows], truncated=len(rows) > self.max_rows)
