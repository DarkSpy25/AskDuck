"""The setups being compared. Each one adds a single feature to the one before it.

A  raw schema -> SQL (the baseline)
B  A + the catalog: descriptions, synonyms, value meanings and joins
C  B, but only the tables the question needs (schema linking)
"""

from functools import cache
from pathlib import Path

from askduck.baseline.text_to_sql import Answer, answer
from askduck.catalog.models import Catalog, load_catalog
from askduck.catalog.render import render
from askduck.config import CATALOG_PATH
from askduck.llm.models import LLM
from askduck.query.executor import Executor
from askduck.query.linker import link

catalog_path = CATALOG_PATH  # tests point this somewhere else


@cache
def _catalog(path: Path, modified: float) -> Catalog:
    return load_catalog(path)


def current_catalog() -> Catalog:
    if not catalog_path.is_file():
        raise FileNotFoundError(f"No catalog at {catalog_path}. Run: askduck catalog build")
    return _catalog(catalog_path, catalog_path.stat().st_mtime)


def setup_a(question: str, llm: LLM, executor: Executor) -> Answer:
    return answer(question, llm, executor)


def setup_b(question: str, llm: LLM, executor: Executor) -> Answer:
    return answer(question, llm, executor, schema=render(current_catalog()))


def setup_c(question: str, llm: LLM, executor: Executor) -> Answer:
    linked = link(question, current_catalog())
    reply = answer(question, llm, executor, schema=render(linked))
    reply.tables = sorted(linked.tables)
    return reply


SETUPS = {"A": setup_a, "B": setup_b, "C": setup_c}
