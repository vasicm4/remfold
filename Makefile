# Benchmarks. Examples:
#   make bench BENCH=locomo                       # every setup, on the default subset
#   make bench BENCH=locomo SETUPS=none,episodic REPEATS=1
#   make bench BENCH=locomo BENCH_ARGS=           # the whole benchmark (hours on CPU)
BENCH ?= locomo
SETUPS ?= all
REPEATS ?= 3
BENCH_ARGS ?= --conversations 2 --questions 30

.PHONY: bench test lint

bench:
	uv run --group bench python -m bench run $(BENCH) --setup $(SETUPS) --repeats $(REPEATS) $(BENCH_ARGS)

test:
	uv run pytest

lint:
	uv run ruff check && uv run ruff format --check
