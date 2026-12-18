# Benchmarks. Examples:
#   make ablation BENCH=locomo                    # run every setup, then write the table
#   make bench BENCH=locomo                       # every setup, on the default subset
#   make bench BENCH=locomo SETUPS=none,episodic REPEATS=1
#   make bench BENCH=locomo BENCH_ARGS=           # the whole benchmark (hours on CPU)
BENCH ?= locomo
SETUPS ?= all
REPEATS ?= 3
BENCH_ARGS ?= --conversations 2 --questions 30
# One label for all of a run's files. Evaluated once (:=), so bench and report agree.
ifndef GROUP
NEW_GROUP := $(BENCH)-$(shell date -u +%Y%m%dT%H%M%SZ)
endif

.PHONY: ablation bench report test lint demo-gif

ablation:
	$(MAKE) bench report GROUP=$(or $(GROUP),$(NEW_GROUP))

bench:
	uv run --group bench python -m bench run $(BENCH) --setup $(SETUPS) --repeats $(REPEATS) \
		--group $(or $(GROUP),$(NEW_GROUP)) $(BENCH_ARGS)

# Without GROUP=, the latest group for BENCH.
report:
	uv run python -m bench report $(BENCH) $(if $(GROUP),--group $(GROUP))

test:
	uv run pytest

lint:
	uv run ruff check && uv run ruff format --check

# The README GIF (needs VHS, and a hosted chat model in .env; see docs/demo.tape).
demo-gif:
	vhs docs/demo.tape
