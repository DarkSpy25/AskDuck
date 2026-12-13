"""Runs the real LangChain clients against a local server that imitates Claude and Ollama."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama

from askduck.baseline.text_to_sql import SQLAnswer, answer
from askduck.llm.budget import Budget, BudgetExceeded
from askduck.llm.cache import ResponseCache
from askduck.llm.models import LLM, LLMUnavailable
from askduck.query.executor import Executor

GOOD = {"answerable": True, "sql": "SELECT count(*) FROM orders", "reason": None}


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            srv = self.server
            srv.requests.append(json.loads(body))
            if srv.status != 200:
                reply = {"type": "error", "error": {"type": "x", "message": "failed"}}
            elif self.path.endswith("/messages"):
                reply = {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-5-5",
                    "content": [{"type": "text", "text": srv.text}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 2000, "output_tokens": 400},
                }
            else:
                reply = {
                    "model": "m",
                    "created_at": "2026-01-01T00:00:00Z",
                    "message": {"role": "assistant", "content": srv.text},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 50,
                    "eval_count": 10,
                }
            data = json.dumps(reply).encode()
            self.send_response(srv.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    srv.requests, srv.text, srv.status = [], json.dumps(GOOD), 200
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def make_llm(server, tmp_path):
    url = f"http://127.0.0.1:{server.server_port}"

    def factory(config):
        if config.provider == "anthropic":
            return ChatAnthropic(
                model=config.model, api_key="test", base_url=url, max_retries=0, **config.params
            )
        return ChatOllama(model=config.model, base_url=url, **config.params)

    def make(name="haiku", limit=1.80):
        return LLM(
            name,
            cache=ResponseCache(tmp_path / "cache"),
            budget=Budget(tmp_path / "spend.jsonl", limit),
            factory=factory,
        )

    return make


def test_claude_request_cost_and_cache(server, make_llm):
    llm = make_llm()
    first = llm.ask("sys", "question", SQLAnswer)
    assert first.parsed.sql == GOOD["sql"]
    assert first.cost_usd == pytest.approx(2000 * 0.10 / 1e6 + 400 * 0.50 / 1e6)
    assert llm.budget.spent() == pytest.approx(first.cost_usd)

    sent = server.requests[0]
    assert sent["model"] == "claude-haiku-5-5"
    assert sent["output_config"]["effort"] == "low"
    assert sent["output_config"]["format"]["type"] == "json_schema"

    # A new instance, as in a second run of the program.
    again = make_llm().ask("sys", "question", SQLAnswer)
    assert again.cached and again.parsed == first.parsed
    assert len(server.requests) == 1
    assert llm.budget.spent() == pytest.approx(first.cost_usd)


def test_budget_blocks_the_call_before_it_is_sent(server, make_llm):
    with pytest.raises(BudgetExceeded):
        make_llm(limit=0.0001).ask("sys", "question", SQLAnswer)
    assert server.requests == []


def test_local_model_is_free_and_ignores_the_budget(server, make_llm):
    llm = make_llm("local", limit=0)
    assert llm.ask("sys", "question", SQLAnswer).parsed.sql == GOOD["sql"]
    assert llm.budget.spent() == 0
    assert server.requests[0]["options"]["num_ctx"] == 16_384
    assert "properties" in server.requests[0]["format"]


def test_unusable_reply_is_still_paid_for(server, make_llm):
    server.text = "not json"
    llm = make_llm()
    reply = llm.ask("sys", "question", SQLAnswer)
    assert reply.parsed is None and reply.error
    assert llm.budget.spent() == pytest.approx(reply.cost_usd) and reply.cost_usd > 0


def test_server_error_costs_nothing_and_is_not_cached(server, make_llm):
    server.status = 500
    llm = make_llm()
    with pytest.raises(LLMUnavailable):
        llm.ask("sys", "question", SQLAnswer)
    assert llm.budget.spent() == 0
    server.status = 200
    assert llm.ask("sys", "question", SQLAnswer).parsed


def test_missing_key_uses_no_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    budget = Budget(tmp_path / "spend.jsonl")
    llm = LLM("haiku", cache=ResponseCache(tmp_path / "cache"), budget=budget)
    with pytest.raises(LLMUnavailable, match="No Claude API key"):
        llm.ask("sys", "question", SQLAnswer)
    assert budget.spent() == 0


def test_crash_during_a_call_keeps_the_worst_case_counted(tmp_path):
    Budget(tmp_path / "spend.jsonl").reserve(0.01, "m")
    assert Budget(tmp_path / "spend.jsonl").spent() == 0.01


def test_baseline(server, make_llm, db):
    with Executor(db) as ex:
        assert answer("How many orders?", make_llm(), ex).result.rows == [(3,)]

        server.text = json.dumps({"answerable": False, "sql": None, "reason": "No weather data"})
        assert answer("Was it sunny?", make_llm(), ex).refusal == "No weather data"

        server.text = json.dumps({"answerable": True, "sql": "SELECT x FROM y", "reason": None})
        failed = answer("Broken?", make_llm(), ex)
        assert failed.error and failed.sql == "SELECT x FROM y"
