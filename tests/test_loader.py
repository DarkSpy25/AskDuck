import duckdb
import pytest

from askduck.ingest.loader import load_files, table_name


def query(db, sql):
    with duckdb.connect(str(db), read_only=True) as con:
        return con.execute(sql).fetchall()


def test_types_are_detected_and_zip_codes_keep_leading_zeros(db):
    assert query(db, "SELECT typeof(ordered_at) FROM orders LIMIT 1") == [("TIMESTAMP",)]
    assert query(db, "SELECT zip FROM customers WHERE customer_id = 'c1'") == [("01409",)]


def test_json_loads_and_reloading_replaces(tmp_path):
    path = tmp_path / "items.json"
    path.write_text('[{"a": 1}, {"a": 2}]')
    db = tmp_path / "x.duckdb"
    assert load_files(db, {"items": path}) == {"items": 2}
    assert load_files(db, {"items": path}) == {"items": 2}


def test_quoted_text_with_line_breaks_stays_one_row(tmp_path):
    path = tmp_path / "reviews.csv"
    path.write_text('id,comment\n1,"Muito bom,\nrecomendo"\n2,\n')
    assert load_files(tmp_path / "x.duckdb", {"reviews": path}) == {"reviews": 2}


def test_a_failed_load_changes_nothing(db, tmp_path):
    good, bad = tmp_path / "good.csv", tmp_path / "bad.json"
    good.write_text("a\n1\n")
    bad.write_text("{not json")
    with pytest.raises(duckdb.Error):
        load_files(db, {"orders": good, "bad": bad})
    assert query(db, "SELECT count(*) FROM orders") == [(3,)]


def test_bad_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_files(tmp_path / "x.duckdb", {"a": tmp_path / "missing.csv"})
    with pytest.raises(ValueError, match="Unsupported"):
        load_files(tmp_path / "x.duckdb", {"a": tmp_path / "notes.txt"})


def test_table_name(tmp_path):
    assert table_name(tmp_path / "My Orders-2018.csv") == "my_orders_2018"
    assert table_name(tmp_path / "2018.csv") == "t_2018"
