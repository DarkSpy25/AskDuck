from askduck import setups
from askduck.catalog.models import save_catalog
from askduck.ingest.annotator import annotate
from askduck.ingest.profiler import profile
from askduck.query.executor import Executor
from tests.test_catalog import FakeLLM


class RecordingLLM:
    """Remembers the prompt and always answers with the same SQL."""

    def ask(self, system, user, schema):
        from askduck.llm.models import LLMResult

        self.system = system
        parsed = schema(answerable=True, sql="SELECT count(*) FROM orders", reason=None)
        return LLMResult(parsed, None, 1, 1, 0.0, 0.0, False)


def test_setups_differ_only_in_the_schema_text(db, tmp_path, monkeypatch):
    catalog = profile(db)
    annotate(catalog, FakeLLM(), progress=lambda _: None)
    path = tmp_path / "catalog.yaml"
    save_catalog(catalog, path)
    monkeypatch.setattr(setups, "catalog_path", path)

    prompts = {}
    with Executor(db) as ex:
        for name, setup in setups.SETUPS.items():
            llm = RecordingLLM()
            reply = setup("How many canceled orders?", llm, ex)
            assert reply.result.rows == [(3,)]
            prompts[name] = llm.system
    assert "CREATE TABLE orders" in prompts["A"]
    assert "'canceled' = means canceled" in prompts["B"] and "TABLE customers" in prompts["B"]
    assert "TABLE orders" in prompts["C"] and "TABLE customers" not in prompts["C"]
    rules = [p.split("Schema:")[0] for p in prompts.values()]
    assert rules[0] == rules[1] == rules[2]
