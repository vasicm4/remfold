# Open-source MemCurrent project plan

Dec 15, 2026 · @Maksim Vasic

## Summary

Build an open-source, MemCurrent-style memory layer for agents in 4 weeks. It uses Python and Postgres with pgvector, connects through an MCP server and a Python SDK, includes an offline "dreaming" pipeline, and ships with a reproducible benchmark. Name: **Remfold** (REM sleep plus "fold": dreaming folds sessions into memory). The name was free on PyPI and unused on GitHub on Dec 15, 2026. Licence: Apache-2.0, which allows commercial use and includes a patent grant.

Databricks describes MemCurrent in detail but has not released it as open source. A search of GitHub on Dec 15, 2026 found no reimplementation. The gap is real: the design is public and the code is not.

**Goals**

- **Open-source library:** `pip install` plus `docker compose up`, and it works with any agent harness.
- **Portfolio and learning:** a clean architecture and a public write-up of what worked.
- **Research:** reproduce the main ablation on public benchmarks: no memory, episodic only, derived only, both, and online tools vs. dreaming.

**Non-goals for v0.1:** a hosted service, multi-tenant auth at scale, a polished UI, or matching Databricks' internal Genie numbers (that benchmark is private).

| Decision | Choice | Why |
| --- | --- | --- |
| Language | Python 3.12 | Best fit with agent frameworks and eval tooling |
| Storage | Postgres 16 + pgvector | Mirrors Lakebase (Databricks' Postgres); one database for logs, files and vectors |
| Interfaces | MCP server + Python SDK | MCP covers Claude Code, Cursor and similar clients; the SDK covers LangGraph, OpenAI Agents SDK and Claude Agent SDK |
| LLM access | Provider-agnostic via LiteLLM | Run dreaming on a cheap model, and swap models for experiments |
| Timeline | 4 weeks | MVP in week 2, dreaming in week 3, benchmark and release in week 4 |

## What MemCurrent does

MemCurrent gives an agent two memory stores and keeps the second one current with a background "dreaming" job. This summary comes from Michael Bendersky's whiteboard session (Databricks, Dec 10, 2026) and the MemCurrent blog post (Oct 20, 2026).

- **Episodic memory** is a diary of everything the agent did: user requests, traces and workspace assets. It is append-only and never deleted.
- **Derived memory** is a structured profile kept as hierarchical markdown files: preferences, projects, workflows and domain knowledge. A `memory.md` index is loaded when every session starts and points to the other files.
- **Reads:** the index is loaded at session start. During the session, `search_memory` finds matches across both stores and `fetch_memory` returns a full entry by session ID or file path.
- **Writes:** a plugin logs every step to episodic memory. The agent calls `add_memory`, `update_memory` and `delete_memory` for explicit requests such as "never write scripts in /tmp".
- **Dreaming** runs on demand or on a schedule. It distills new sessions into the derived files using atomic operations: add, update (the team moved from metric 1 to metric 2), delete stale facts, split (project A into A1 and A2), and merge (two converging projects into one).

Results Databricks reports on its internal Genie benchmark (114 test cases, 29 users):

| Setup | Pass rate |
| --- | --- |
| No memory | 22.3% |
| Episodic only | 35.8% |
| Derived only | 66.1% |
| Episodic + derived (MemCurrent) | 68.4% |
| Gold memories injected (ceiling) | 78.6% |

In that ablation, dreaming alone (63.5%) beat online tools alone (53.9%). The two combined scored best. On the public benchmarks (LoCoMo, LongMemEval and ConvoMem), MemCurrent averaged 88.1%, about the same as full context (87.8%), with roughly 12x fewer input tokens. These are vendor-reported numbers; reproducing the public-benchmark ones is part of this project.

## Architecture

Remfold is one Postgres database plus three ways in: an MCP server, a Python SDK, and a dreaming worker that runs in the background. All of them share one core library, so a memory written through MCP is the same row the SDK reads.

*Diagram: Agents share one store; dreaming keeps derived memory current (Remfold architecture · agent, interfaces, store, dreaming)*

The agent only ever calls the core library. Dreaming is the one process that reads episodic memory to rewrite derived memory.

### Data model

Every table is scoped by `namespace`, the user who owns the memory. Each user gets their own episodic log and their own derived profile, which matches how MemCurrent builds a per-user profile. Shared team or organization memory is a stretch goal.

| Table | Holds | Key columns | Writes |
| --- | --- | --- | --- |
| `episodes` | One row per session | `id`, `namespace`, `started_at`, `ended_at`, `dreamed_at`, `summary` | Insert, then close |
| `steps` | One row per message, tool call or result | `episode_id`, `seq`, `role`, `content`, `embedding vector(1536)`, `tsv tsvector` | Append-only |
| `memory_files` | Derived memory as a virtual file tree | `namespace`, `path`, `content`, `version`, `updated_at` | Mutable |
| `memory_chunks` | Searchable lines or paragraphs of each file | `file_id`, `line_start`, `text`, `embedding`, `tsv` | Rebuilt when a file changes |
| `file_versions` | Every past version of a file | `file_id`, `version`, `content`, `changed_by` (`agent`, `dream`, `user`), `reason` | Append-only |
| `dream_runs` | A log of each dreaming run | `id`, `namespace`, `episodes_in`, `ops_applied jsonb`, `tokens`, `status` | Insert |

`memory.md` is a row in `memory_files` that is regenerated after every write. `file_versions` gives the governed, inspectable history the video mentions, and lets you roll back a bad dream.

### Tools the agent sees

| Tool | Arguments | Returns |
| --- | --- | --- |
| `search_memory` | `query`, `scope` (`episodic`, `derived` or `all`), `k` | Top matches: a step in a past trace or a line in a file, with its ID or path |
| `fetch_memory` | `id` (session) or `path` (file) | The full session transcript or the full file |
| `add_memory` | `path`, `content`, `reason` | New file version |
| `update_memory` | `path`, `old_text`, `new_text`, `reason` | New file version |
| `delete_memory` | `path`, optional `text`, `reason` | New version, or the file removed |

Search is hybrid: pgvector cosine similarity plus Postgres full-text rank, merged with reciprocal rank fusion. That avoids a separate search engine.

### Plugins (automatic, no agent decision)

- **Session start:** injects `memory.md` into the system prompt.
- **Step logger:** appends each step to `steps` and embeds it in a background queue, so the agent never waits.
- **Session end:** closes the episode, which makes it ready for the next dream.

### Dreaming worker

The worker runs on a schedule, as Databricks describes. The 6-hour default is our own guess, because Databricks doesn't publish its interval. You can also run it on demand through `remfold dream` or the `dream` API. For each namespace it does three passes:

1. **Extract:** read the episodes not yet dreamed, alongside `memory.md`, and ask the LLM which facts, preferences, corrections and workflows are worth keeping and which file each belongs in.
2. **Apply:** turn each finding into an atomic operation (add, update or delete) and write it as a new file version with a reason.
3. **Consolidate:** check the whole store for files that are too large (split), duplicates (merge), and contradictions (keep the newer fact and record why). Then regenerate `memory.md`.

The LLM proposes operations as structured JSON. Code validates and applies them, so a bad model output cannot corrupt the store.

## Repo layout and tools

One repo, one Python package, and the MCP server and dreaming worker shipped as entry points of that package.

```
remfold/
  src/remfold/
    core/          # store, search, file tree, memory.md index
    tools.py       # search/fetch/add/update/delete, shared by SDK and MCP
    plugins.py     # session start, step logger, session end
    dream/         # extract.py, apply.py, consolidate.py, prompts/
    sdk/           # Client + adapters: langgraph, openai_agents, claude_agent_sdk
    mcp_server.py  # FastMCP server exposing the five tools
    cli.py         # remfold init | dream | inspect | export
  migrations/      # SQL for tables, pgvector and tsvector indexes
  bench/           # loaders for LoCoMo, LongMemEval, ConvoMem; runners; reports
  examples/        # a 30-line agent per harness
  docker-compose.yml
  tests/
```

| Need | Choice |
| --- | --- |
| Database access | psycopg 3 (async) + pgvector-python; plain SQL migrations |
| MCP server | Official MCP Python SDK (FastMCP), stdio and streamable HTTP |
| LLM and embeddings | LiteLLM; default embedding is a small model, swappable |
| Structured dream output | Pydantic models validated before any write |
| Scheduling | APScheduler inside the worker; cron or on-demand also work |
| Tests | pytest + testcontainers (a real Postgres in CI) |
| Packaging | uv, `pyproject.toml`, Apache-2.0 licence |

## 4-week plan

Each week ends with something that runs. Week 2 gives a usable memory without dreaming, so the project has value even if later weeks slip.

### Week 1: Storage, episodic memory and search

- [ ] Repo scaffold, `docker-compose.yml` with Postgres + pgvector, CI with testcontainers
- [ ] Migrations for `episodes`, `steps`, `memory_files`, `memory_chunks`, `file_versions`, `dream_runs`
- [ ] Step logger with background embedding
- [ ] Hybrid search (vector + full text + reciprocal rank fusion) and `fetch_memory` for sessions
- [ ] Load LoCoMo and run a no-memory baseline, to have the harness working early

Done when an agent's sessions are logged and a past step can be found by search in a test.

### Week 2: Derived memory, tools, MCP and SDK

- [ ] Virtual file tree with versioning and a generated `memory.md`
- [ ] `add_memory`, `update_memory`, `delete_memory` with reasons
- [ ] Session-start plugin that injects `memory.md`
- [ ] MCP server exposing the five tools; test it in Claude Code
- [ ] SDK client plus a LangGraph adapter and an OpenAI Agents SDK adapter, with one example each

Done when an agent told "never write to /tmp" in session 1 follows it in session 2, through both MCP and the SDK.

### Week 3: Dreaming

- [ ] Extract pass with Pydantic-validated operations
- [ ] Apply pass writing versioned changes with reasons
- [ ] Consolidate pass: split, merge, resolve contradictions, rebuild `memory.md`
- [ ] `remfold dream` (on demand) and a scheduled worker
- [ ] Unit tests for each operation, using scripted sessions such as "the team switched from metric 1 to metric 2"
- [ ] `remfold inspect` to view a namespace's files and their history

Done when a scripted change of metric, a project split and a project merge all show up correctly after one dream.

### Week 4: Benchmark, docs and release

- [ ] Run the ablation in the evaluation plan on LoCoMo and LongMemEval; ConvoMem if time allows
- [ ] Compare against Mem0 on the same model and questions
- [ ] README with a 5-minute quickstart, an architecture diagram and the results table
- [ ] Blog-style write-up: design, results, what differed from Databricks' numbers
- [ ] Publish v0.1.0 to PyPI and tag the release

Done when a stranger can `pip install`, run the quickstart and reproduce the results table with one command.

## Evaluation plan

The headline test is whether derived memory with dreaming beats episodic memory alone, on the same model and questions, at a fraction of full-context tokens.

**Benchmarks:** [LoCoMo](https://arxiv.org/abs/2402.17753) and [LongMemEval](https://arxiv.org/abs/2410.10813) (s split) first, then a 500-sample subset of [ConvoMem](https://arxiv.org/abs/2511.10523) if time and budget allow. These test recall of facts from long conversations. They do not test applying memory to multi-step tasks the way Databricks' internal benchmark does.

| Run | Memory setup | Tests |
| --- | --- | --- |
| Floor | No memory | Baseline accuracy |
| Ceiling | Full history in context | Best case and token cost |
| E | Episodic only | Value of raw traces |
| D-tools | Derived, written only by agent tools | Online extraction |
| D-dream | Derived, written only by dreaming | Offline extraction |
| D-both | Derived, tools + dreaming | Combined extraction |
| Remfold | Episodic + derived (tools + dreaming) | The full system |
| Mem0 | Mem0 with the same model | Open-source comparison |

**Metrics per run:** accuracy (LLM judge with the benchmark's own rubric), input tokens per question, latency per question, and dreaming cost per session.

**Fairness rules:** the same agent model, the same embedding model and the same judge for every run; 3 repeats with the mean and spread reported; prompts and seeds committed with the results.

**Stretch:** a small task-based benchmark of 20 to 30 scripted multi-session coding or SQL tasks, where memory must change what the agent does (for example, a corrected table name), not just what it recalls. That is closer to Databricks' internal test.

## Risks and open questions

The biggest risk is the dreaming prompts: they decide quality, and the blog does not publish them.

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Dream prompts underperform | Derived memory adds little over episodic | Iterate on LoCoMo in week 3; keep prompts in versioned files; test each operation in isolation |
| Benchmark API cost | Ablations across 8 runs, 3 repeats and 3 benchmarks get expensive | Start with LoCoMo only; use a small model for dreaming; cache embeddings and LLM calls |
| A bad dream corrupts memory | Wrong facts persist | Every change is a versioned row with a reason; `remfold rollback --dream <id>` |
| Public benchmarks favour plain retrieval | Dreaming looks no better than Mem0 | Report it honestly; add the task-based stretch benchmark |
| Week 3 slips | No dreaming at release | Week 2 already ships a usable episodic + tools library |
| Name or wording too close to Databricks' | Confusion over affiliation | Call it "inspired by the published MemCurrent design", never "MemCurrent" |

**Open questions**

- [ ] Which LLM and embedding model to standardise on for the benchmark runs, given your API budget

**Stretch goals after v0.1:** a small web inspector for memory files and their history; a TypeScript client; organization-wide shared memory (the direction Databricks says it is exploring next); and export to plain markdown files so memory can move between agents.

## Sources

- [How we built Agent Memory with Michael Bendersky](https://www.youtube.com/watch?v=75XsHokthck) (Databricks, YouTube, Dec 10, 2026)
- [MemCurrent: Designing Persistent Memory for Production Agents](https://www.databricks.com/blog/memcurrent-designing-persistent-memory-production-agents) (Databricks blog, Oct 20, 2026)
- [Introducing Agent Memory on Databricks](https://databricks.com/blog/introducing-agent-memory-databricks)
- [Mem0](https://github.com/mem0ai/mem0) and [PropMem / MemEval](https://github.com/ProsusAI/MemEval)
- [Auto-Dreamer: Learning Offline Memory Consolidation for Language Agents](https://arxiv.org/pdf/2605.20616)
- Benchmarks: [LoCoMo](https://arxiv.org/abs/2402.17753), [LongMemEval](https://arxiv.org/abs/2410.10813), [ConvoMem](https://arxiv.org/abs/2511.10523)
