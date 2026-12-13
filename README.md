# AskDuck

An AI-first data layer on DuckDB: ask questions about your data in plain language.

**Status:** Week 1 of 4. The baseline (plain text-to-SQL) and the eval runner work. The design
and the roadmap are in [PLAN.md](PLAN.md).

## Setup

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

**Data:** download *Brazilian E-Commerce Public Dataset by Olist* from Kaggle, unzip the CSV
files into `data/olist/`, then run:

```bash
.venv/bin/python scripts/load_olist.py
```

**Local model (free):** install [Ollama](https://ollama.com), then run:

```bash
ollama pull qwen2.5-coder:7b
```

**Claude Haiku (paid):** copy `.env.example` to `.env` and add your API key.

## Use

```bash
.venv/bin/askduck ask "How many orders were canceled?"                  # local model
.venv/bin/askduck ask "How many orders were canceled?" --model haiku    # paid
.venv/bin/askduck budget                                                # money spent so far
```

## Evaluation

Questions live in `eval/datasets/olist/questions.yaml`, which also explains the format.

```bash
.venv/bin/python -m eval.run_eval --check-gold
.venv/bin/python -m eval.run_eval --setup A --model local
```

An answer is correct when it returns the same rows as the gold SQL. Column names, column order
and, unless the question asks for it, row order are ignored. Numbers are compared after
rounding to two decimals, or four for values below 1.

## Cost control

Paid calls stop at $1.80 in total. The total is kept in `.askduck/spend.jsonl` and responses are
cached in `.askduck/cache/`. Deleting that folder resets the total, so don't.

## Tests

```bash
.venv/bin/pytest
```
