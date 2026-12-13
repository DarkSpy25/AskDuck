"""Load CSV, JSON and Parquet files into DuckDB, one table per file."""

import re
from pathlib import Path

import duckdb

READERS = {
    ".csv": "read_csv",
    ".json": "read_json",
    ".jsonl": "read_json",
    ".ndjson": "read_json",
    ".parquet": "read_parquet",
}


def quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def table_name(path: Path) -> str:
    name = re.sub(r"\W+", "_", path.stem.lower()).strip("_")
    return f"t_{name}" if not name or name[0].isdigit() else name


def load_files(
    db_path: Path,
    files: dict[str, Path],
    text_columns: dict[str, list[str]] | None = None,
) -> dict[str, int]:
    """Load ``{table: file}`` into ``db_path`` and return the row count of each table.

    Existing tables with the same names are replaced. Either every file loads or none does.

    ``text_columns`` lists CSV columns to keep as text. Use it for codes that look like
    numbers, such as zip codes, where type detection would drop the leading zeros.
    """
    text_columns = text_columns or {}
    for path in files.values():
        if path.suffix.lower() not in READERS:
            raise ValueError(f"Unsupported file type: {path.name}. Use {', '.join(READERS)}.")
        if not path.is_file():
            raise FileNotFoundError(path)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with duckdb.connect(str(db_path)) as con:
        con.begin()
        try:
            for table, path in files.items():
                reader = READERS[path.suffix.lower()]
                options, params = "", [str(path)]
                if reader == "read_csv":
                    # Scan the whole file before choosing types, so one odd value near the
                    # end can't break the load.
                    options = ", sample_size = -1"
                    if text_columns.get(table):
                        options += ", types = ?"
                        params.append({col: "VARCHAR" for col in text_columns[table]})
                con.execute(
                    f"CREATE OR REPLACE TABLE {quote(table)} AS SELECT * FROM {reader}(?{options})",
                    params,
                )
                counts[table] = con.execute(f"SELECT count(*) FROM {quote(table)}").fetchone()[0]
            con.commit()
        except Exception:
            con.rollback()
            raise
    return counts
