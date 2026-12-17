# Remfold

Open-source memory for agents, inspired by the published MemCurrent design. It keeps an append-only **episodic** log of sessions and a **derived** profile in markdown files, and an offline **dreaming** job folds new sessions into that profile. It runs on Python and Postgres + pgvector, and you connect to it through an MCP server or a Python SDK.

> Pre-alpha. See [TASKS.md](TASKS.md) for progress.

## Development

```bash
uv sync --all-extras       # the framework adapters are optional extras
cp .env.example .env          # settings; every one is also a REMFOLD_* env var
docker compose up -d --wait   # Postgres 16 + pgvector on localhost:5432
ollama pull gemma4 && ollama pull nomic-embed-text   # default local models
uv run ruff check && uv run ruff format --check
uv run pytest                 # starts its own pgvector container (needs Docker)
uv run pytest -m live         # also calls the real models (needs Ollama running)
```

To run the tests against an existing server instead, set
`REMFOLD_TEST_DATABASE_URL` (the user needs rights to create databases).

## Use it from Python (SDK)

`Remfold.connect()` opens the database (creating its tables on first use) and
runs the background embedder. `memory.tools(namespace)` gives the five tools and
`memory.plugin(namespace)` gives the session hooks. Adapters wrap both for
agent frameworks:

```python
from langchain.agents import create_agent
from remfold.sdk import Remfold
from remfold.sdk.langgraph import LangGraphMemory  # pip install "remfold[langgraph]"

memory = await Remfold.connect()
lg = LangGraphMemory(memory, "alice")
async with lg.session() as session:  # one episode per conversation
    agent = create_agent(model, lg.tools, system_prompt=session.system_prompt(BASE))
    result = await agent.ainvoke({"messages": [("user", text)]})
    await session.log(result["messages"])  # only new messages are logged
```

The OpenAI Agents SDK (`remfold[openai-agents]`, `OpenAIAgentsMemory`) and the
Claude Agent SDK (`remfold[claude-agent]`, `ClaudeAgentMemory`) adapters work the
same way. There is an example for each in [`examples/`](examples/). The LangGraph
and OpenAI ones run on local Ollama against docker-compose; the Claude one needs
the Claude Code CLI.

## Use it from Claude Code (MCP)

Start Postgres (`docker compose up -d --wait`), then add the server. It
creates its tables on first start, and serves one namespace (whose memory),
from `REMFOLD_NAMESPACE` or `--namespace`:

```bash
claude mcp add remfold -e REMFOLD_NAMESPACE=$USER -- uvx remfold mcp
# from a checkout: claude mcp add remfold -- uv --directory /path/to/remfold run remfold mcp
```

That gives the agent five tools: `search_memory`, `fetch_memory`,
`add_memory`, `update_memory` and `delete_memory`. It also gives a
`memory://index` resource and a `memory` prompt. `remfold mcp --transport http`
serves the same over streamable HTTP on `127.0.0.1:8765/mcp`.

An MCP server only answers tool calls. To load `memory.md` into every
session and log sessions for search and dreaming, also add the hooks in
[`examples/claude_code/settings.json`](examples/claude_code/settings.json) to
`~/.claude/settings.json` or `.claude/settings.json`:

- `remfold hook session-start` adds the usage instructions and the
  `memory.md` index to the session's context.
- `remfold hook session-end` logs the transcript as an episode. A resumed
  session only logs its new lines.

Hooks never block Claude Code: if the database is down they print a warning
and exit 0.

## Dreaming

Dreaming folds finished sessions into the memory files, offline. A dream has three passes:

1. **Extract:** the dream model reads the new sessions and the current memory, and lists what is worth keeping and where.
2. **Apply:** the findings are written as new file versions, each with a reason.
3. **Consolidate:** splits, merges, and resolves contradictions and duplicates across files.

Every change is checked before it is written and is versioned, so a bad dream can be undone.

```bash
remfold dream                       # dream now, for REMFOLD_NAMESPACE (or --namespace, --all)
remfold worker                      # dream every REMFOLD_DREAM_INTERVAL_HOURS (default 6)
remfold inspect                     # files, sessions waiting, recent dreams
remfold inspect projects/falcon.md  # a file and its history: who changed what, and why
remfold inspect --dream <id>        # what a dream did, including the changes it refused
remfold rollback --dream <id>       # undo it (--redream to dream its sessions again)
remfold export --out ./memory       # the memory as plain markdown files
```

The worker also closes sessions idle for `REMFOLD_EPISODE_IDLE_HOURS` (default 12), so a crashed agent's session still gets dreamed. From Python, call `await memory.dream("alice")`.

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
