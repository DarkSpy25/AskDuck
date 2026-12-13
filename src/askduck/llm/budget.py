"""Tracks what paid LLM calls cost and refuses any call that could pass the limit."""

import json
import uuid
from pathlib import Path

from askduck.config import BUDGET_USD, LEDGER_PATH


class BudgetExceeded(Exception):
    pass


class Budget:
    """An append-only file of costs, so the total survives between runs.

    The worst-case cost is written before a call and replaced by the real cost afterwards.
    If the program crashes in between, the worst case stays counted.
    """

    def __init__(self, path: Path = LEDGER_PATH, limit_usd: float = BUDGET_USD):
        self.path = path
        self.limit_usd = limit_usd

    def spent(self) -> float:
        if not self.path.exists():
            return 0.0
        costs = {}
        for line in self.path.read_text().splitlines():
            entry = json.loads(line)
            costs[entry["id"]] = entry["cost_usd"]  # a later line replaces the reservation
        return sum(costs.values())

    def reserve(self, worst_case_usd: float, model: str) -> str:
        spent = self.spent()
        if spent + worst_case_usd > self.limit_usd:
            raise BudgetExceeded(
                f"Stopped before a paid call: ${spent:.4f} of ${self.limit_usd:.2f} is spent, "
                f"and this call could cost up to ${worst_case_usd:.4f}."
            )
        call_id = uuid.uuid4().hex
        self._append({"id": call_id, "model": model, "cost_usd": worst_case_usd})
        return call_id

    def settle(self, call_id: str, cost_usd: float, **details) -> None:
        self._append({"id": call_id, "cost_usd": cost_usd, **details})

    def _append(self, entry: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
