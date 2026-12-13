import pytest

from askduck.ingest.loader import load_files

FILES = {
    "orders": (
        "order_id,customer_id,order_status,ordered_at\n"
        "o1,c1,delivered,2018-01-05 10:00:00\n"
        "o2,c2,delivered,2018-02-01 11:30:00\n"
        "o3,c3,canceled,2018-02-03 09:00:00\n"
    ),
    "customers": "customer_id,zip,state\nc1,01409,SP\nc2,20040,RJ\nc3,01310,SP\n",
}


@pytest.fixture
def db(tmp_path):
    files = {}
    for name, text in FILES.items():
        files[name] = tmp_path / f"{name}.csv"
        files[name].write_text(text)
    path = tmp_path / "test.duckdb"
    load_files(path, files, {"customers": ["zip"]})
    return path
