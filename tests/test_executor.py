import pytest

from askduck.query.executor import Executor, QueryError


def test_select_and_row_limit(db):
    with Executor(db, max_rows=2) as ex:
        result = ex.run("SELECT order_id FROM orders ORDER BY order_id;")
        assert result.columns == ["order_id"]
        assert result.rows == [("o1",), ("o2",)]
        assert result.truncated
        assert not ex.run("WITH x AS (SELECT 1 AS a) SELECT a FROM x").truncated


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "DELETE FROM orders",
        "SELECT 1; DROP TABLE orders",
        "COPY orders TO '/tmp/askduck_leak.csv'",
        "ATTACH '/tmp/other.duckdb'",
        "SET enable_external_access = true",
        "EXPLAIN ANALYZE SELECT 1",
        "SELECT * FROM read_text('/etc/hosts')",
        "SELECT * FROM '/etc/hosts'",
        "SELECT nope FROM orders",
        "this is not sql",
        "",
    ],
)
def test_everything_else_is_rejected(db, sql):
    with Executor(db) as ex:
        with pytest.raises(QueryError):
            ex.run(sql)
        assert ex.run("SELECT count(*) FROM orders").rows == [(3,)]


def test_slow_queries_stop_and_the_connection_survives(db):
    with Executor(db, timeout_s=0.3) as ex:
        with pytest.raises(QueryError, match="longer than"):
            ex.run("SELECT sum(a.range * b.range) FROM range(10000000) a, range(1000000) b")
        assert ex.run("SELECT 1").rows == [(1,)]


def test_schema(db):
    with Executor(db) as ex:
        assert "CREATE TABLE customers (\n  customer_id VARCHAR,\n  zip VARCHAR," in ex.schema()


def test_missing_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        Executor(tmp_path / "nope.duckdb")
