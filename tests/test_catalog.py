import pytest
from pydantic import ValidationError

from askduck.catalog.models import Catalog, load_catalog, save_catalog
from askduck.catalog.render import render
from askduck.ingest.annotator import TableNote, ValueNotes, annotate
from askduck.ingest.profiler import profile
from askduck.llm.models import LLMResult
from askduck.query.linker import link, words


def test_profile_measures_columns_and_finds_joins(db):
    catalog = profile(db)
    assert sorted(catalog.tables) == ["customers", "orders"]
    orders = catalog.tables["orders"]
    assert orders.rows == 3 and orders.primary_key == "order_id"
    status = orders.columns["order_status"]
    assert status.distinct == 2 and not status.unique
    assert {v: e.count for v, e in status.values.items()} == {"delivered": 2, "canceled": 1}
    assert orders.columns["ordered_at"].min == "2018-01-05 10:00:00"
    assert orders.columns["order_id"].values is None  # unique, so not a list of codes
    assert [(j.left, j.right) for j in catalog.joins] == [
        ("customers.customer_id", "orders.customer_id")
    ]


class FakeLLM:
    """Answers like a model would; ``broken`` leaves the table reply unusable."""

    def __init__(self, broken=False):
        self.broken = broken
        self.calls = []

    def ask(self, system, user, schema):
        self.calls.append(schema.__name__)
        if schema is TableNote:
            if self.broken:
                return result(None, "no usable reply")
            table = user.split(":")[0].removeprefix("Table ")
            names = [line[2:].split(":")[0] for line in user.splitlines() if line.startswith("- ")]
            columns = [
                {"name": n, "description": f"About {n}.", "synonyms": [n.upper()],
                 "semantic_type": "other", "unit": None}
                for n in names if "." not in n and ":" not in n and n in COLUMNS[table]
            ]  # fmt: skip
            return result(TableNote(description=f"One {table}.", columns=columns))
        values = [line[2:].split(":")[0].strip("'") for line in user.splitlines()[3:]]
        notes = [{"value": v, "meaning": f"means {v}", "synonyms": []} for v in values]
        return result(ValueNotes(values=notes))


COLUMNS = {
    "orders": ["order_id", "customer_id", "order_status", "ordered_at"],
    "customers": ["customer_id", "zip", "state"],
}


def result(parsed, error=None):
    return LLMResult(parsed, error, 10, 10, 0.0, 0.1, False)


def test_annotate_fills_everything(db):
    catalog = profile(db)
    assert annotate(catalog, FakeLLM(), progress=lambda _: None) == []
    orders = catalog.tables["orders"]
    assert orders.description == "One orders."
    assert orders.columns["order_status"].description == "About order_status."
    assert orders.columns["order_status"].values["canceled"].meaning == "means canceled"


def test_reviewed_entries_survive_a_rebuild(db, tmp_path):
    first = profile(db)
    annotate(first, FakeLLM(), progress=lambda _: None)
    first.tables["orders"].columns["order_status"].description = "My own words."
    first.tables["orders"].columns["order_status"].reviewed = True
    first.tables["orders"].columns["order_status"].values["canceled"].meaning = "Cancelled"
    first.tables["orders"].columns["order_status"].values["canceled"].reviewed = True
    path = tmp_path / "catalog.yaml"
    save_catalog(first, path)

    second = profile(db)
    annotate(second, FakeLLM(), previous=load_catalog(path), progress=lambda _: None)
    status = second.tables["orders"].columns["order_status"]
    assert status.description == "My own words." and status.reviewed
    assert status.values["canceled"].meaning == "Cancelled"
    assert status.values["delivered"].meaning == "means delivered"


def test_unusable_replies_are_reported_not_fatal(db):
    catalog = profile(db)
    problems = annotate(catalog, FakeLLM(broken=True), progress=lambda _: None)
    assert any("no usable reply" in p for p in problems)
    assert catalog.tables["orders"].columns["order_status"].values["canceled"].meaning


def test_yaml_round_trip_and_typos_are_caught(db, tmp_path):
    catalog = profile(db)
    path = tmp_path / "catalog.yaml"
    save_catalog(catalog, path)
    assert load_catalog(path) == catalog
    path.write_text(path.read_text().replace("reviewed: false", "reviwed: false", 1))
    with pytest.raises(ValidationError):
        load_catalog(path)


def test_render(db):
    catalog = profile(db)
    annotate(catalog, FakeLLM(), progress=lambda _: None)
    text = render(catalog)
    assert "TABLE orders (3 rows): One orders." in text
    assert "  order_id VARCHAR, unique: About order_id. Also called: ORDER_ID." in text
    assert "'canceled' = means canceled" in text
    assert "JOINS\n  customers.customer_id = orders.customer_id" in text


def test_words():
    assert words("How many São Paulo customers' orders?") == {"sao", "paulo", "customer", "order"}
    assert words("product_categories") == {"product", "category"}


def test_link_adds_tables_needed_for_the_join(db):
    catalog = profile(db)
    annotate(catalog, FakeLLM(), progress=lambda _: None)
    assert sorted(link("Which state buys the most?", catalog).tables) == ["customers"]
    both = link("How many canceled orders per state?", catalog)
    assert sorted(both.tables) == ["customers", "orders"] and len(both.joins) == 1
    assert link("Tell me something", catalog) == catalog  # no match: show everything


def test_link_follows_paths_through_other_tables():
    def table(*columns):
        cols = {c: {"type": "VARCHAR", "null_pct": 0, "distinct": 1, "unique": False}
                for c in columns}  # fmt: skip
        return {"rows": 1, "columns": cols}

    catalog = Catalog.model_validate({
        "tables": {"apples": table("farm_id"), "farms": table("farm_id", "region_id"),
                   "regions": table("region_id"), "weather": table("x")},
        "joins": [{"left": "apples.farm_id", "right": "farms.farm_id"},
                  {"left": "farms.region_id", "right": "regions.region_id"}],
    })  # fmt: skip
    assert sorted(link("apples per region", catalog).tables) == ["apples", "farms", "regions"]
