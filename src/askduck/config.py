"""Project-wide settings."""

from pathlib import Path

# Anchored to the project, not the current folder: otherwise running from somewhere else
# would start a fresh cost total and silently reset the budget.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = PROJECT_ROOT / ".askduck"
CACHE_DIR = STATE_DIR / "cache"
LEDGER_PATH = STATE_DIR / "spend.jsonl"
DEFAULT_DB = PROJECT_ROOT / "data" / "olist.duckdb"

# The project limit is $2.00. Stopping at $1.80 leaves room for billing surprises.
BUDGET_USD = 1.80

MAX_ROWS = 10_000
QUERY_TIMEOUT_S = 30.0

# Olist's data ends in 2018, so "last month" has to count from a fixed day.
DATASET_TODAY = "2018-08-31"

# The semantic catalog: written by `askduck catalog build`, then checked by you.
CATALOG_PATH = PROJECT_ROOT / "catalog" / "olist.yaml"
