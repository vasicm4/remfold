# Remfold

Open-source memory for agents, inspired by the published MemCurrent design. It keeps an append-only **episodic** log of sessions and a **derived** profile in markdown files, and an offline **dreaming** job folds new sessions into that profile. It runs on Python and Postgres + pgvector, and you connect to it through an MCP server or a Python SDK.

> Pre-alpha. See [TASKS.md](TASKS.md) for progress.

## Development

```bash
uv sync
cp .env.example .env          # settings; every one is also a REMFOLD_* env var
docker compose up -d --wait   # Postgres 16 + pgvector on localhost:5432
ollama pull gemma4 && ollama pull nomic-embed-text   # default local models
uv run ruff check && uv run ruff format --check
uv run pytest                 # starts its own pgvector container (needs Docker)
uv run pytest -m live         # also calls the real models (needs Ollama running)
```

To run the tests against an existing server instead, set
`REMFOLD_TEST_DATABASE_URL` (the user needs rights to create databases).

## Benchmarks

```bash
uv run python -m bench run locomo --setup none --conversations 1 --questions 20
```

The first run downloads [LoCoMo](https://github.com/snap-research/locomo) into
`bench/data/` and checks it against a pinned checksum. The dataset is licensed
CC BY-NC 4.0 and is not part of this repository. Results are written as JSON to
`bench/results/raw/`, with the models, prompt hashes and question subset used.
Calls at temperature 0 are cached in `~/.cache/remfold/`, so a repeated run is
instant; set `REMFOLD_CACHE_DIR=` (empty) to measure latency again.

Licensed under Apache-2.0.
