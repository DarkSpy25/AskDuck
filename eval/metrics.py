"""Scoring: do two query results match, and what do the outcomes add up to?"""

import datetime as dt
from collections import Counter
from decimal import Decimal
from itertools import permutations

# correct:      right rows, or refused a question that should be refused
# wrong_answer: returned wrong data as if it were right. The worst outcome.
# refused:      refused a question it should have answered
# error:        no usable SQL, or the SQL failed
OUTCOMES = ("correct", "wrong_answer", "refused", "error")

MAX_COLUMNS_TO_REORDER = 6


def normalise(value):
    """Make equal values compare equal despite differences in type or rounding."""
    if isinstance(value, dt.datetime):
        if value.tzinfo is None and value.time() == dt.time(0):
            return value.date().isoformat()
        return value.isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, (float, Decimal)):
        number = float(value)
        if number != number:
            return "nan"
        # Two decimals suit prices and averages; small ratios need more to stay distinct.
        return round(number, 2 if abs(number) >= 1 else 4)
    if isinstance(value, (list, dict)):
        return str(value)
    return value


def rows_match(expected: list[tuple], actual: list[tuple], ordered: bool = False) -> bool:
    """Compare results, ignoring column names, column order and (unless ordered) row order."""
    if len(expected) != len(actual):
        return False
    if not expected:
        return True
    if len(expected[0]) != len(actual[0]):
        return False
    expected = [tuple(normalise(v) for v in row) for row in expected]
    actual = [tuple(normalise(v) for v in row) for row in actual]

    width = len(expected[0])
    orders = permutations(range(width)) if width <= MAX_COLUMNS_TO_REORDER else [range(width)]
    expected_columns = [Counter(column) for column in zip(*expected, strict=True)]
    actual_columns = [Counter(column) for column in zip(*actual, strict=True)]
    for order in orders:
        if any(expected_columns[i] != actual_columns[j] for i, j in enumerate(order)):
            continue
        reordered = [tuple(row[j] for j in order) for row in actual]
        if reordered == expected if ordered else Counter(reordered) == Counter(expected):
            return True
    return False


def summarise(records: list[dict]) -> dict:
    counts = Counter(record["outcome"] for record in records)
    total = len(records)
    failures = total - counts["correct"]
    latencies = sorted(r["latency_s"] for r in records if r["latency_s"] is not None)
    return {
        "questions": total,
        **{outcome: counts[outcome] for outcome in OUTCOMES},
        "accuracy": counts["correct"] / total if total else None,
        # Of the questions it got wrong, how many did not return wrong data?
        "safe_failure_rate": (
            (counts["refused"] + counts["error"]) / failures if failures else None
        ),
        "median_latency_s": latencies[len(latencies) // 2] if latencies else None,
        "input_tokens": sum(r["input_tokens"] for r in records),
        "output_tokens": sum(r["output_tokens"] for r in records),
        "cost_usd": sum(r["cost_usd"] for r in records),
    }
