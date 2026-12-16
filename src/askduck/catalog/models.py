"""The semantic catalog: what every table, column and coded value means.

It lives in a YAML file. The statistics come from the profiler; the descriptions, synonyms
and value meanings come from an LLM and are then checked by a person. Anything marked
``reviewed: true`` is never overwritten by a rebuild.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

SemanticType = Literal[
    "id", "category", "date", "number", "money", "measurement", "text", "location", "other"
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # so a typo in the YAML is an error


class Value(Strict):
    count: int
    meaning: str | None = None
    synonyms: list[str] = []
    reviewed: bool = False


class Column(Strict):
    type: str
    description: str | None = None
    synonyms: list[str] = []
    semantic_type: SemanticType | None = None
    unit: str | None = None
    reviewed: bool = False
    # Statistics from the profiler, refreshed on every build.
    null_pct: float
    distinct: int
    unique: bool
    min: str | None = None
    max: str | None = None
    examples: list[str] = []
    # Only for categorical columns: every value with its meaning.
    values: dict[str, Value] | None = None


class Table(Strict):
    rows: int
    description: str | None = None
    reviewed: bool = False
    columns: dict[str, Column]

    @property
    def primary_key(self) -> str | None:
        unique = [name for name, column in self.columns.items() if column.unique]
        ids = [name for name in unique if name.endswith("_id")]
        return (ids or unique or [None])[0]


class Join(Strict):
    """Two columns that can be joined: ``left`` values all appear in ``right``, once each."""

    left: str  # "table.column"
    right: str

    def tables(self) -> tuple[str, str]:
        return self.left.split(".")[0], self.right.split(".")[0]


class Catalog(Strict):
    tables: dict[str, Table]
    joins: list[Join] = []

    def subset(self, names: set[str]) -> "Catalog":
        return Catalog(
            tables={name: table for name, table in self.tables.items() if name in names},
            joins=[join for join in self.joins if set(join.tables()) <= names],
        )


HEADER = """\
# The AskDuck catalog: what the data means, written by an LLM and checked by you.
#
# To correct an entry, edit it and set `reviewed: true`. Rebuilding the catalog never
# changes reviewed entries; it rewrites everything else.
# Statistics (null_pct, distinct, unique, min, max, examples, count) come from the data and
# are refreshed on every build.

"""


def load_catalog(path: Path) -> Catalog:
    if not path.is_file():
        raise FileNotFoundError(f"No catalog at {path}. Run: askduck catalog build")
    return Catalog.model_validate(yaml.safe_load(path.read_text()))


def save_catalog(catalog: Catalog, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(catalog.model_dump(), sort_keys=False, allow_unicode=True, width=100)
    path.write_text(HEADER + text)
