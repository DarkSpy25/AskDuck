# AskDuck — Version 1 plan

An AI-first data layer on DuckDB.

**One-line pitch:** You load raw data, and the system prepares it for natural-language questions (descriptions, synonyms, normalised categories). Questions are turned into a small, validated **query plan**, compiled to SQL, and run on DuckDB.

**Research question for the project:** how much does each AI-first idea improve accuracy over plain text-to-SQL? Every feature must show up as a measured number in the results table.

---

## 1. Scope

### In V1
- Ingest CSV / JSON into DuckDB (several files at once, one table per file).
- **Semantic ingestion:** profile every column, then have an LLM write descriptions, synonyms and value meanings. Store them in a catalog that you can review and edit by hand.
- **Schema linking:** select only the relevant tables and columns for each question.
- **Query Plan Language (QPL):** the LLM writes a JSON plan instead of SQL. The plan is validated, then compiled to SQL with `sqlglot`.
- **Validation + repair loop:** read-only execution, `EXPLAIN` first, and up to 2–3 retries in which the error goes back to the LLM.
- **Few-shot example store:** question → plan pairs, retrieved by similarity.
- **Eval harness + ablation study:** baseline text-to-SQL vs. each improvement.
- Minimal Streamlit UI: upload data, ask questions, see the plan, SQL, table and summary.

### Not in V1 (V2 ideas)
- Hybrid search: semantic conditions inside the plan (`"semantic": "complaints about late delivery"`) using DuckDB's `vss` extension.
- Clarifying questions (the QPL already reserves a type for them, see §4).
- Learning from corrections in the UI.
- A custom index you write yourself (e.g. a small HNSW or IVF index), possibly in Rust.

---

## 2. Architecture

```
            INGEST TIME                                   QUERY TIME
 ┌──────────────────────────────┐     ┌────────────────────────────────────────────────┐
 │ CSV/JSON ─► loader ─► DuckDB │     │ question                                       │
 │               │              │     │   │                                            │
 │               ▼              │     │   ▼                                            │
 │          profiler (stats,    │     │ schema linker ──► catalog + few-shot examples  │
 │          distinct values)    │     │   │                                            │
 │               │              │     │   ▼                                            │
 │               ▼              │     │ planner (LLM) ──► QPL JSON                     │
 │          annotator (LLM) ────┼──►  │   │                                            │
 │               │              │ catalog ▼                                           │
 │               ▼              │     │ validator ──✗──► error fed back to planner     │
 │     catalog/olist.yaml       │     │   │ ✓              (max 3 attempts)            │
 └──────────────────────────────┘     │   ▼                                            │
                                      │ compiler (QPL → SQL via sqlglot)               │
                                      │   ▼                                            │
                                      │ executor (read-only, EXPLAIN, row limit)       │
                                      │   ▼                                            │
                                      │ answer: table + summary + plan + SQL           │
                                      └────────────────────────────────────────────────┘
```

Design rules:
- The LLM **never** writes SQL that gets executed directly (except in the baseline you compare against).
- Everything deterministic (validation, compilation, execution) is plain Python and covered by unit tests. Only the planner and annotator call an LLM.
- LLM calls go through LangChain chat models, created in one place (`llm/models.py`), so switching between Claude Haiku and a local Ollama model is a config change. LangChain is used for prompts and structured output only; the pipeline and repair loop stay in your own code.

---

## 3. Folder structure

```
askduck/
├── pyproject.toml
├── README.md                  # results table goes here
├── PLAN.md
├── src/askduck/
│   ├── __init__.py            # public API: AskDuck(path).ingest(...), .ask(...)
│   ├── config.py
│   ├── llm/
│   │   ├── models.py          # LangChain chat models: Claude Haiku 5.5, Ollama
│   │   ├── cache.py           # on-disk response cache: never pay twice for a prompt
│   │   └── budget.py          # running cost total; refuses calls past the cap
│   ├── ingest/
│   │   ├── loader.py          # CSV/JSON → DuckDB tables
│   │   ├── profiler.py        # types, null %, cardinality, top values, min/max
│   │   └── annotator.py       # LLM: descriptions, synonyms, value meanings
│   ├── catalog/
│   │   ├── models.py          # pydantic models + YAML load/save
│   │   └── render.py          # catalog → schema text for the prompt
│   ├── setups.py              # setups A, B, C… side by side
│   ├── qpl/
│   │   ├── models.py          # pydantic models = the QPL spec
│   │   ├── validator.py       # checks against the catalog
│   │   └── compiler.py        # QPL → sqlglot AST → SQL string
│   ├── query/
│   │   ├── linker.py          # pick relevant tables/columns
│   │   ├── planner.py         # prompt building + LLM call → QPL
│   │   ├── executor.py        # read-only run, EXPLAIN, limits, timeout
│   │   └── pipeline.py        # ask(): link → plan → validate → compile → run, retries
│   ├── baseline/
│   │   └── text_to_sql.py     # plain "schema + question → SQL" for comparison
│   └── ui/
│       └── app.py             # Streamlit
├── eval/
│   ├── datasets/
│   │   ├── olist/             # your questions + gold SQL (YAML/JSON)
│   │   └── bird_subset/       # optional, later
│   ├── run_eval.py            # runs a config over a dataset, writes results
│   ├── metrics.py             # execution accuracy, etc.
│   └── results/               # one JSON per run, committed
├── catalog/olist.yaml         # the semantic catalog (committed, reviewed by hand)
├── data/                      # downloaded dataset (gitignored, not committed)
└── tests/                     # unit tests for validator, compiler, profiler
```

---

## 4. Query Plan Language (QPL) v0

The QPL is deliberately small. Anything it can't express is a *safe failure* ("I can't answer that yet"), not a wrong answer. Define it as pydantic models in `qpl/models.py`. The JSON schema the LLM sees is generated from those models, so the spec and the code can't drift apart.

### Example
Question: *"How many delivered orders included health and beauty products in the first half of 2018, per customer state?"*

```json
{
  "type": "query",
  "from": "orders",
  "joins": [
    {"table": "order_items", "on": ["orders.order_id", "order_items.order_id"], "kind": "inner"},
    {"table": "products",    "on": ["order_items.product_id", "products.product_id"], "kind": "inner"},
    {"table": "customers",   "on": ["orders.customer_id", "customers.customer_id"], "kind": "inner"}
  ],
  "filters": [
    {"column": "orders.order_status", "op": "=", "value": "delivered"},
    {"column": "products.product_category_name", "op": "=", "value": "beleza_saude"},
    {"column": "orders.order_purchase_timestamp", "op": ">=", "value": "2018-01-01"},
    {"column": "orders.order_purchase_timestamp", "op": "<",  "value": "2018-07-01"}
  ],
  "select": [
    {"column": "customers.customer_state"},
    {"agg": "count_distinct", "column": "orders.order_id", "as": "num_orders"}
  ],
  "group_by": ["customers.customer_state"],
  "order_by": [{"expr": "num_orders", "dir": "desc"}],
  "limit": 50
}
```

The user says "health and beauty" but the data says `beleza_saude`. Bridging that gap is the catalog's job.

### Grammar v0
| Field | Allowed |
|---|---|
| `type` | `"query"`, `"clarify"` (V2: `{"type":"clarify","question":"…","options":[…]}`), `"unsupported"` (`{"reason": "…"}`) |
| `from` | one catalog table |
| `joins` | only along relationships recorded in the catalog; `kind`: `inner` / `left` |
| `filters` | list, combined with AND; `op`: `= != < <= > >= in not_in between like is_null not_null`. Optional `{"any_of": [filter, …]}` for OR |
| `value` | literal, list (for `in`), `{"relative_date": "-7d" \| "this_month" \| …}`, or another column `{"column": "orders.order_estimated_delivery_date"}` (needed for "late deliveries"). Relative dates count from a configurable "today", because the dataset ends in 2018 |
| `select` | columns, or `{"agg": count \| count_distinct \| sum \| avg \| min \| max, "column": …, "as": …}` |
| `group_by` / `order_by` / `limit` | as usual; `limit` is capped by config (e.g. 1000) |

No subqueries, window functions or CTEs in v0. Add them only when the eval shows questions failing because they're missing.

### Validator checks (each returns a precise, LLM-readable error message)
1. Tables and columns exist in the catalog. Use fuzzy matching to suggest a fix: *"column `customers.state` not found; did you mean `customers.customer_state`?"*
2. Operator fits the column type (no `>` on text, `like` only on text).
3. Categorical values exist in the column. *"`'health_beauty'` is not a value of `product_category_name`; did you mean `beleza_saude`?"*. This is where the semantic catalog pays off.
4. Joins follow known relationships.
5. Aggregation is consistent: every non-aggregated column in `select` is in `group_by`.
6. `limit` ≤ max.

---

## 5. Catalog (a YAML file: `catalog/olist.yaml`)

*Changed in Week 2: the first plan stored the catalog in `_nlq_*` tables inside DuckDB, with a
review command. A YAML file is simpler: you review it in any editor, Git shows every
correction, and the database stays read-only.*

```yaml
tables:
  orders:
    rows: 99441
    description: …                 # LLM
    reviewed: false
    columns:
      order_status:
        type: VARCHAR
        description: …             # LLM
        synonyms: […]              # LLM
        semantic_type: category    # LLM
        unit: null                 # LLM
        reviewed: false
        null_pct: 0.0              # profiler, from here down
        distinct: 8
        unique: false
        examples: [delivered, shipped, canceled]
        values:                    # only for text columns with ≤ 100 values
          delivered: {count: 96478, meaning: …, synonyms: […], reviewed: false}
joins:                             # profiler: same name, every value found exactly once
  - {left: order_items.order_id, right: orders.order_id}
```

Every LLM-written entry has a `reviewed` flag. To correct one, edit it and set `reviewed: true`;
rebuilding never changes reviewed entries. That gives two results to compare: "LLM-only
annotations" vs. "human-reviewed annotations". Example question–SQL pairs (Week 4) get their
own file.

---

## 6. Evaluation

### Datasets
- **Olist set (yours):** about 60 questions with gold SQL, written by you **before** building the system so you can't tune the system to them. Mix them: simple filters, aggregations, joins, English questions over Portuguese values, date ranges, and ~10 questions that *should* be refused.
- **BIRD subset (optional, later):** ~50 questions, setups A and D only, on the local model or whatever budget is left. This is the "tougher dataset" step.
- Split each into **dev** (for tuning prompts) and **test** (touch only for final numbers).

### Metrics
- **Execution accuracy:** gold SQL and predicted SQL return the same result set (order-insensitive unless the question asks for ordering).
- **Safe-failure rate:** of the wrong answers, how many were refusals or errors instead of silently wrong data. This is the main argument for the QPL.
- **Valid-on-first-try rate** and average number of retries.
- Latency and tokens/cost per question.

### Ablation table (this becomes the headline of your README)
| Config | What's on |
|---|---|
| A | Baseline: raw schema + question → SQL |
| B | A + catalog (descriptions, synonyms, value meanings) |
| C | B + schema linking |
| D | C + QPL + validator + repair loop |
| E | D + few-shot examples |

Run every config with the same model and the same prompts apart from the feature being tested. Commit every run's JSON to `eval/results/`.

---

## 7. Week-by-week plan

### Week 1: data, eval set, baseline
- Project setup: `uv` or `pip`, `pyproject.toml`, `pytest`, `ruff`.
- Download the Olist dataset and load it into DuckDB with `loader.py`.
- **Write the Olist eval set (questions + gold SQL) yourself.** This is the most important task of the week.
- `llm/`: LangChain models, plus the response cache and budget guard **before the first paid call**.
- `baseline/text_to_sql.py`, `eval/run_eval.py`, `metrics.py`.
- ✅ Done when: you have a number for config **A**.

### Week 2: semantic ingestion
- `profiler.py` (pure DuckDB SQL: counts, min/max, top values, join detection).
- `annotator.py`: one LLM call per table and one per coded column, with structured output.
- The YAML catalog and `askduck catalog build` / `show`.
- Add the catalog to the baseline prompt; implement the linker.
- ✅ Done when: you have numbers for **B** and **C**.

### Week 3: QPL
- `qpl/models.py`, `validator.py`, `compiler.py`, with unit tests for each validator rule and compiler feature. Don't use the LLM in these tests.
- `planner.py` (structured output against the QPL schema) and `pipeline.py` with the repair loop.
- ✅ Done when: you have a number for **D** and a list of the failure categories you found.

### Week 4: examples, UI, write-up
- An examples file + similarity retrieval (start with simple keyword or TF-IDF; embeddings are optional).
- Streamlit UI showing plan, SQL, result and summary.
- Final test-set runs for A–E. BIRD subset only if budget allows.
- README: architecture diagram, QPL spec, results table, error analysis, limitations.
- ✅ Done when: you have a number for **E** and the README is finished.

---

## 8. Decisions

| Decision | Choice |
|---|---|
| Name | **AskDuck** (check GitHub and PyPI for clashes before publishing) |
| LLM | **Claude Haiku 5.5** (`claude-haiku-5-5`) for measured runs; a free local model through Ollama for building and debugging |
| Framework | **LangChain** (`langchain-anthropic`, `langchain-ollama`) |
| Dataset | **Olist Brazilian E-Commerce** (Kaggle); BIRD later as the harder test |
| Budget | **$2 total usage, hard limit.** Buy the minimum prepaid credit even if it is more than $2; the rest stays unspent |

### Why Olist
- About 100k orders from 2016–2018 across several CSV files, so questions need real joins.
- Product categories are in Portuguese, and some column names are misspelled (`product_name_lenght`).
- It has traps that descriptions can fix: `customer_id` is different for every order, while `customer_unique_id` identifies the person.
- It includes free-text reviews, which V2 hybrid search can use.
- Leave the category translation file out of the database and use it as an answer key for the LLM's value meanings.
- Check the license on the Kaggle page. Don't commit the data; document the download step instead.
- Caveat: the dataset is well known, so the model may have seen it in training. Mention this under limitations.

### Staying under $2
Haiku 5.5 costs $0.10 per million input tokens and $0.50 per million output tokens. Assumes 3–5K input and ~500 output tokens per call; reasoning tokens are billed as output, so measure 5 questions first and re-estimate.

| Item | Estimate |
|---|---|
| Annotating the catalog, a few attempts | under $0.05 |
| Development runs on ~15 questions, about 20 runs | $0.15–0.70 |
| One full run: 60 questions × setups A–E | $0.20–0.70 |
| **Total** | **about $0.40–1.45** |

Rules:
1. Build and debug on the free local model.
2. Cache every response on disk, keyed by model + settings + prompt.
3. `budget.py` keeps a running total across runs and refuses paid calls past **$1.80**.
4. Full runs on Haiku only at milestones; otherwise the ~15-question dev subset.
5. Keep automatic credit reload off in the Claude Console, and set a $2 spend limit there too if it allows one, as a backstop to `budget.py`.
6. Use a separate API key for AskDuck. Keep it in `.env`, which is gitignored.

## 9. How to work with Claude Code on this
- You own the design: the QPL grammar, the catalog schema and the eval questions. Let Claude Code implement within those specs.
- One module per session, with tests, and read every file before you commit it.
- Keep this PLAN.md up to date. When the design changes, change it here first.
