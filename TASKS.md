# Remfold tasks

Task list built from `Open-source MemCurrent project plan.md`. Each task is about ½ to 1½ days. `←` lists the tasks it depends on.

**Critical path:** T1 → T2 → T3 → T5 → T6 → T10 → T11 → T13/T14 → T16 (M2) → T17 → T18 → T19 → T20 → T21 → T24 → T27 → T28 → T30.
T4 and T7 can run alongside T2 and T3. T25 and T26 can run alongside T24.

## Week 1: Storage, episodic memory and search (M1)

- [x] **T1 Scaffold:** uv, `pyproject.toml`, `src/remfold/` layout, Apache-2.0 LICENSE, ruff, pytest, GitHub Actions CI · ← – · ½d
  - Done when `uv run pytest` and lint pass in CI
- [x] **T2 Infra + config:** `docker-compose.yml` (pgvector/pg16), pydantic-settings `Settings` (DSN, LLM model, embedding model and dimension), testcontainers fixture · ← T1 · ½d
  - Done when tests get a fresh Postgres with pgvector, locally and in CI
- [x] **T3 Migrations + runner:** SQL for all 6 tables, HNSW index on embeddings, GIN on generated `tsvector`, `namespace` everywhere; ordered runner and `remfold init` · ← T2 · 1d
  - Done when migrations apply cleanly and can be re-run safely
  - Notes: the SQL lives in `src/remfold/migrations/` (not a top-level `migrations/`) so it ships in the wheel and `remfold init` works after `pip install`. `memory_files` uses soft delete (`deleted_at`) so history stays reachable. `file_versions` has `op` and `dream_run_id`, which `rollback --dream` needs. Embedding size is capped at 2000, pgvector's HNSW limit.
- [x] **T4 LLM/embedding layer:** `core/llm.py` over LiteLLM (chat, structured output, embed); on-disk cache; deterministic fake embedder · ← T1 · ½d
  - Done when unit tests pass with the fake and a live call works behind `@pytest.mark.live`
  - Notes: defaults are local Ollama (`ollama_chat/gemma4`, `ollama/nomic-embed-text`, 768 dimensions). Thinking is off for Ollama models by default: with it on, gemma4 structured calls took 12.5s instead of 2.1s. nomic-embed-text gets its `search_document:`/`search_query:` prefixes automatically. Fakes are in `core/fakes.py`.
- [x] **T5 Episodic store + step logger:** `core/episodes.py` (open, append, close); background asyncio embedding queue · ← T3, T4 · 1d
  - Done when 100 appended steps return at once and all get embeddings soon after
  - Notes: the tables are the queue (`core/embed_queue.py`), so steps logged before a crash are embedded on the next start, and several workers can run at once. The worker also embeds `memory_chunks`, which T8 needs. Blank steps are skipped and long ones are cut to 8,000 characters. Live: Ollama embedded 100 steps in 0.9s.
- [x] **T6 Hybrid search (episodic) + fetch:** vector cosine and `ts_rank` merged with RRF; `fetch_memory(id)` returns the transcript · ← T5 · 1d
  - Done when a planted step is found by paraphrase and by keyword
  - Notes: `core/search.py`; `EpisodeStore.fetch_transcript` checks the namespace. Paths are now split into words when indexed and when searched (`remfold_search_text` in the schema), so `tmp` finds `/tmp`. Keyword search ORs the query's words, steps not yet embedded are found by keyword, and if the embedder is down the search uses keywords alone.
  - Finding: `nomic-embed-text` ranks clear paraphrases first, but a vague one ("rule about throwaway code location") only 4th of 12. That comes from the model, not the search code. Revisit the embedding model before the benchmark (T27).
- [x] **T7 Bench harness skeleton:** LoCoMo loader, runner interface, LLM judge, JSON results, no-memory baseline · ← T4 · 1–1½d
  - Done when `python -m bench run locomo --setup none` gives accuracy and tokens on a subset
  - Notes: `bench/` holds the loader (downloaded on first use and checksum-pinned, because the data is CC BY-NC), versioned prompts in `bench/prompts/`, a judge using structured output, token F1, and per-category summaries. 1,540 questions remain once the 446 adversarial ones are dropped.
  - First floor (gemma4 as answerer and judge, conv-26, 20 questions): **0.0%** accuracy, 111 input tokens per question, 1.6s per answer. With no memory, gemma4 answers "no memories" instead of guessing, and the judge rightly marks that wrong. The sample had no open-domain questions.
  - Cost on this CPU: about 6s per question including the judge, so the full LoCoMo set is roughly 2.5 hours per setup. Plan T24/T27 around subsets, or use a faster or hosted model for the full runs.

**M1:** an agent's sessions are logged, and a test finds a past step through search. ✅ Met with T5 and T6, and with T7 every week-1 task is done.

### Week-1 review (Dec 16): bugs found and fixed

Each has a test in `tests/test_regressions.py` that failed before its fix.

1. **Embedding queue jammed by whitespace:** a step of only tabs or newlines was claimed (Postgres `btrim` strips spaces only), then rejected as empty, and the same batch retried forever. Text that became blank after truncation did the same.
2. **One bad row blocked the whole queue:** a row the model always rejects failed its batch every time. Batches now retry rows one by one, and rows that fail alone are set aside for 10 minutes. If every row fails, the model is treated as down.
3. **Search crashed for k above 1000:** pgvector caps `hnsw.ef_search` at 1000. Candidates are now capped there.
4. **`TRUNCATE` bypassed append-only:** row triggers don't fire on `TRUNCATE`. Added statement triggers on `episodes`, `steps` and `file_versions`.
5. **A failed first migration pinned the embedding size:** the size is now recorded in the same transaction as the first migration that succeeds.
6. **One failed LLM call aborted a whole benchmark run** and lost every result. Failed questions are now recorded with an `error`, counted, and left out of scoring.
7. **`--concurrency 0` hung forever:** the bench flags must now be at least 1.
8. **`remfold init` printed a traceback** when the database was unreachable. It now prints a one-line message.
9. **Cache folder relative to the working directory:** an MCP server started elsewhere would leave `.cache/remfold` in other projects. The default is now `~/.cache/remfold`, and `REMFOLD_CACHE_DIR=` (empty) turns it off.

Also: embedding and chat calls now have timeouts (60s and 600s), because the embedding worker holds row locks while it waits. `import remfold` works from an uninstalled source tree. A settings test no longer breaks when `REMFOLD_*` variables are set in the shell.

Known and left for later:
- Ctrl-C during a benchmark loses that run's JSON. The cache makes a rerun fast.
- Rows set aside by the embedding worker are kept in memory only, so they're retried on restart.
- The disk cache uses blocking SQLite calls from async code. They're fast, but fix this if it ever shows in latency.

## Week 2: Derived memory, tools, MCP and SDK (M2)

- [x] **T8 Virtual file tree:** `core/files.py` CRUD; each write in one transaction bumps `version`, writes `file_versions` (`changed_by`, `reason`) and rebuilds `memory_chunks`; path validation · ← T3, T4 · 1d
  - Done when version history and chunks are correct after a series of edits
  - Notes: `FileStore` has `add` (create, or append a line), `update` (old→new text), `delete` (one piece of text, or the whole file), and `write` (replace the whole file, for dreams and users, recording `split`/`merge`/`rollback` when given). `old_text` must match exactly once; surrounding whitespace is forgiven. Writes to one namespace are serialised by an advisory lock, and `expected_version` guards read-modify-write. A write that changes nothing makes no version. A file emptied by an edit is deleted. A deleted path can be created again, and `history(path)` follows it across both rows. A path can't be both a file and a folder. Chunks (`core/chunking.py`) are headings, list items, paragraphs and fenced blocks, with line numbers. A rebuild keeps the embedding of any chunk whose text didn't change.
  - Known: a write waits if the embedding worker holds a lock on that file's old chunks while it embeds them (one embedding call at most).
- [x] **T9 `memory.md` index:** regenerated after every write (paths and one-line summaries) · ← T8 · ½d
  - Done when the index reflects adds and deletes
  - Notes: `core/index.py`. Migration `0002` adds `memory_files.summary`, which each write computes from the file ("Title: first entry (+N more)", at most 160 characters). The index is then rebuilt from paths and summaries alone, in the same transaction and under the same lock as the write. `memory.md` is a row of its own: `read` and `FileStore.index()` return it, but it can't be written, has no history and no chunks (so it is never a search hit), and is left out of `list_files`. Its text has no timestamp and only changes when a path or summary does, so prompt caches stay warm.
  - Known: the index lists every file, so it grows with the namespace; consolidation (T20) should keep the file count sensible. The summary is a heuristic; dreaming can write better ones later.
- [x] **T10 Derived search:** hybrid search over `memory_chunks`; `scope` = episodic, derived or all · ← T6, T8 · ½d
  - Done when a scoped search returns file lines with their paths
  - Notes: `Searcher.search(ns, query, scope=, k=)` returns `StepHit`s and `ChunkHit`s (path, line range, text). With `all`, each side (vector and keyword) ranks steps and chunks together before RRF, so the closest row wins whichever store it is in; merging two separate RRF lists would score both stores' top hits the same. Each table keeps its own index scan, joined with `UNION ALL`. Ties go to derived memory. `search_steps` is now `scope="episodic"`, and the week-1 tests pass unchanged.
  - Also: on pgvector 0.8+ searches set `hnsw.iterative_scan = strict_order`, so an HNSW scan can't return too few rows after filtering by namespace when other users' rows are closer. It's decided by extension version, because asking whether the setting exists fails before the library is loaded in a fresh session. (The planner picks the namespace index at test sizes, so this guards against a plan that couldn't be reproduced here.)
- [x] **T11 `tools.py`:** the five tools with Pydantic schemas, scoped by namespace · ← T9, T10 · ½d
  - Done when every tool has a unit test
  - Notes: `TOOLS` lists name, description and input model (`extra="forbid"`, every field described), which the adapters turn into tool definitions. `MemoryTools(namespace, ...)` is bound to one namespace, and namespace is never a tool argument. `call(name, args)` validates the arguments and returns a `ToolOutput(text, is_error)`. Mistakes the agent can fix (bad path, text not found or ambiguous, bad session ID, invalid arguments) come back as errors with a hint. Database failures still raise. `fetch_memory(path="memory.md")` returns the index, and a folder path lists its files with their summaries. Transcripts are capped at 30,000 characters (2,000 per step). Search results show `path:line`, or the session ID and step, so the agent can fetch what it found.
  - Finding: search always returns up to k rows, because the vector side has no distance cutoff, so a query about something never discussed still gets the nearest unrelated memories. A cutoff depends on the embedding model; tune it with the benchmark (T23/T27).
- [x] **T12 `plugins.py`:** session start (inject `memory.md`), step logger hook, session end · ← T5, T9 · ½d
  - Done when the plugin lifecycle is tested
  - Notes: `MemoryPlugin(namespace, ...)` has framework-neutral hooks for the adapters to call:
    - `on_session_start` opens an episode and returns `SessionStart.system_prompt(base)`, which is the base prompt plus the usage instructions and `memory.md` in `<memory_index>`. The instructions are versioned as `PROMPT_VERSION`. The prompt is a snapshot taken at session start, as in MemCurrent.
    - `on_step`, `on_tool_call` and `on_tool_result` log steps. Tool calls are stored as JSON, with the tool name and call ID in metadata.
    - `on_session_end` closes the episode.

    A step logged before start opens an episode itself, behind a lock, so parallel calls make only one. Blank steps are skipped, and steps over 100,000 characters are cut. Logging failures are warnings unless `strict=True`. A closing `</memory_index>` inside memory text is defused.
  - Known: an episode left open by a crashed agent never reaches dreaming; the T21 worker should close episodes that have been idle too long. Starting a session raises if the database is down, rather than running with no memory.
- [x] **T13 MCP server:** FastMCP over stdio and streamable HTTP; namespace from config or env; `memory.md` as an MCP resource or prompt; Claude Code `SessionStart` hook snippet · ← T11, T12 · 1d
  - Done when tools are listed in Claude Code and an add then a search work
  - Notes: MCP SDK 2.x, where FastMCP is now `MCPServer`. `mcp_server.py` serves one namespace (`REMFOLD_NAMESPACE` or `--namespace`) with:
    - the five tools, whose signatures are built from the T11 field descriptions (a test checks the schemas match);
    - a `memory://index` resource and a `memory` prompt;
    - static server instructions on how to use memory.

    `remfold mcp [--transport stdio|http]` runs it. `sdk/client.py` adds the `Remfold` runtime it is built on: the pool, migrations on connect, the embedding worker, `tools(ns)` and `plugin(ns)`.

    Claude Code hooks (`claude_hooks.py`, snippet in `examples/claude_code/settings.json`):
    - `remfold hook session-start` adds the memory prompt as `additionalContext`.
    - `remfold hook session-end` logs the transcript as an episode. It keeps user and assistant text, tool calls and tool results, and skips thinking, subagent, meta and bookkeeping records. Each episode records how many transcript lines it covers, so a resumed session logs only its new lines.

    Hooks use a 5s connect timeout and always exit 0. LiteLLM's stdout banner is turned off, because it would corrupt stdio.
  - Checked live (Dec 17) against docker-compose and Ollama:
    - a stdio subprocess found a saved rule by paraphrase;
    - Claude Code 2.1.352 (`claude -p --mcp-config`, haiku) listed all five tools, saved with `add_memory` (`changed_by=agent`, with the model's reason), and found it with `search_memory`;
    - with the hooks, it answered from the injected index without calling a tool, and SessionEnd logged the closed episode;
    - `--transport http` served the tools on `/mcp`.
- [x] **T14 SDK client + LangGraph adapter + example** (`examples/langgraph_agent.py`) · ← T11, T12 · 1d
  - Done when the example runs against docker-compose
  - Notes: the client is `remfold.sdk.Remfold` (from T13). `flush(max_wait=60)` embeds what is pending and returns False rather than hanging if the embedder is down. `sdk/langgraph.py` (extra `remfold[langgraph]`) has:
    - `langchain_tools(memory_tools)`: async `StructuredTool`s whose `args_schema` is the T11 models. Tool and validation errors go back to the model as error `ToolMessage`s with the detailed message.
    - `LangGraphMemory(memory, ns)`, with `.tools` and `session()`. The session gives `system_prompt(base)` and `log(messages)`, which logs a graph's messages after each turn and skips ones it has seen (by message ID). System messages aren't logged.

    It targets LangChain 1.x `create_agent`, because `langgraph.prebuilt.create_react_agent` is deprecated in LangGraph 1.0. CI now syncs `--all-extras` so the adapter tests run there.
  - Checked live (Dec 17) against docker-compose and Ollama gemma4. In session 1 the agent saved "never write scripts in /tmp; use ./scratch" with `add_memory`. Session 2, a new process, answered "Based on your saved preferences ... `./scratch/cleanup_logs.sh`". Both episodes were logged, closed and embedded.
- [x] **T15 OpenAI Agents SDK adapter + Claude Agent SDK adapter + examples** · ← T14 · 1d
  - Done when both examples run
  - Notes: both are built like the LangGraph adapter: the tools from the T11 specs, plus a `session()` that builds the memory prompt and logs the session.
    - `sdk/openai_agents.py` (extra `remfold[openai-agents]`): `function_tools()` gives `FunctionTool`s with `strict_json_schema=False`, because strict mode can't express optional fields. `OpenAIAgentsMemory.session()` gives `instructions(base)` and `log_turn(user_input, result)`, which logs the user message and the run's `new_items`, pairing each tool output with its call by `call_id`. Remfold never sends traces; the example and tests turn Agents SDK tracing off, since by default it exports to OpenAI whenever a key is set.
    - `sdk/claude_agent.py` (extra `remfold[claude-agent]`): `sdk_mcp_server()` is an in-process SDK MCP server. `ClaudeAgentMemory.session()` gives `options(...)`, which adds the server, allows `mcp__remfold__*`, and appends memory to a string prompt or a preset's `append`; and `log_prompt()` / `log(message)` for the stream. Subagent messages (`parent_tool_use_id`) aren't logged.
    - Examples: `examples/openai_agents_agent.py` (LitellmModel, so any `REMFOLD_LLM_MODEL`) and `examples/claude_agent.py` (built-in tools off, user settings not loaded).
  - Checked live (Dec 17), both in two separate sessions against docker-compose:
    - OpenAI Agents with gemma4 saved the /tmp rule, then said "Based on your saved preferences ... `./scratch/cleanup_logs.sh`".
    - Claude Agent SDK with haiku did the same ("Per your saved preference, scripts go in `./scratch`").

    Episodes from all three harnesses have the same shape (`user, tool_call, tool_result, assistant`).
- [x] **T16 E2E "never write to /tmp":** through both the SDK and MCP · ← T13, T14 · ½d
  - Done when it passes under the live marker
  - Notes: `tests/test_e2e.py` (`-m live`, needs Ollama). Session 1 states the rule; session 2 is a fresh conversation asked to write a script. Behaviour is checked through a fake `write_file` tool that records the path, not through the wording of the answer. There are three paths:
    - SDK: the LangGraph adapter with gemma4.
    - MCP: a real `remfold mcp` stdio subprocess per session, with a gemma4 agent that takes its tools from `list_tools` and its system prompt from the server's `memory` prompt.
    - Claude Code: opt-in with `REMFOLD_E2E_CLAUDE=1`, because it uses the account. It runs `claude -p` with the MCP server and the SessionStart hook.

    Each path also asserts that session 1 really saved the rule.
  - Finding, fixed here: with prompt v1 the MCP path failed, because gemma4 saved the rule and saw it in the index but wrote to `./scripts/`. Measured on four tasks with gemma4, the /tmp rule was followed in 1 of 4 with v1, 2 of 4 with v2 wording (saved rules are standing instructions from the user), and 3 of 4 with v2 plus inlined short files. So the session prompt is now v2 (`PROMPT_VERSION = memory_prompt_v2`). Files fitting in `REMFOLD_INLINE_MEMORY_CHARS` (default 2000, in path order) are included in full under the index, in every place that builds it (plugin, MCP `memory` prompt, SessionStart hook). Set it to 0 for MemCurrent's index-only behaviour; T24 should run both.
  - Result (Dec 17): SDK and MCP passed twice in a row (about 90s each run on CPU); Claude Code (haiku) passed.
  - Known: a `coroutine 'ollama_aembeddings' was never awaited` warning can appear when an MCP server exits mid-embedding. LiteLLM runs the call in an executor and the worker is cancelled; the row stays queued and is embedded on the next start.

**M2:** a usable library with episodic memory and tools, even if dreaming slips.

**M2:** ✅ Met on Dec 17: memory saved in session 1 is followed in session 2 through the SDK (LangGraph, OpenAI Agents, Claude Agent SDK) and through MCP (a generic MCP client and Claude Code).

## Week 3: Dreaming (M3)

- [x] **T17 Operation schemas + applier:** Pydantic Add, Update, Delete, Split and Merge; validator; one transaction; logs to `dream_runs` · ← T8 · 1d
  - Done when a bad op is rejected with no partial write
  - Notes:
    - `dream/ops.py` holds the five operation models (discriminated on `op`, unknown fields forbidden, a reason required). `dream/runs.py` is the `dream_runs` store.
    - `dream/apply.py` `apply_ops` runs every operation in one transaction, each in its own savepoint, and each sees the ones before it. Every change is recorded with `changed_by=dream`, the run ID and the operation's reason. The applied and rejected operations go into `dream_runs.ops_applied` and `ops_rejected` (migration 0003) in the same transaction.
    - By default a bad operation is rolled back alone and logged with its error, so one hallucinated `old_text` doesn't throw away a night's work. With `strict=True` it rolls back the whole call and raises `OpRejected`, so nothing is written.
    - Split is refused if any entry of the source file is missing from the parts. Merge trusts the LLM's merged content, because dropping duplicates is the point of a merge.
    - To make this possible, `FileStore` writes now go through `FileStore.batch(ns)`: one transaction and lock, with the index rebuilt once at the end. The single-call methods are thin wrappers.
- [x] **T18 Extract pass:** episodes not yet dreamed plus `memory.md` → findings; versioned prompts in `dream/prompts/` · ← T4, T17 · 1d
  - Done when it returns valid findings on scripted sessions
  - Notes:
    - `dream/extract.py` makes one structured call per batch of sessions. It returns `Finding(kind, statement, file, replaces, evidence)`; `replaces` quotes the memory text a correction supersedes.
    - The prompt lives in `dream/prompts/extract_v1.md`.
    - `dream/context.py` renders what the model sees:
      - Memory files are shown in full up to `REMFOLD_DREAM_MEMORY_CHARS` (20k), then by path and summary. The model gets more than `memory.md` because, with only the index's one-line summaries, it can't tell whether a fact is already saved.
      - Sessions are shown with their UTC date, so relative dates can be resolved. Steps are capped (tool results at 600 characters). A session over `REMFOLD_DREAM_MAX_INPUT_CHARS` (30k) is cut into parts at step boundaries, and parts are batched in order.
    - `EpisodeStore.undreamed(ns)` lists closed, undreamed episodes, oldest first.
  - Finding: Ollama's default context is 4096 tokens, and a longer prompt fails rather than being truncated. New setting `REMFOLD_OLLAMA_NUM_CTX`, default 16384, is passed by LiteLLM chat calls. On this CPU a 19k-token prompt took 3m22s.
  - Live (gemma4): on the metric session it returned one correction for `projects/falcon.md`, quoting the replaced line exactly, in 29s.
- [x] **T19 Apply pass:** findings → ops with `changed_by=dream` and a reason; sets `dreamed_at` · ← T18 · ½d
  - Done when episodes are marked and versions carry reasons
  - Notes:
    - `dream/write.py` turns findings into operations in code, with no second LLM call. A finding already says what, where and what it supersedes, so this pass costs nothing and cannot invent text.
      - A correction whose `replaces` text occurs once in some file becomes an `update`. The named file is tried first, then the others.
      - Every other finding becomes an `add`, with one operation per file; a new file gets a heading made from its name.
      - Bad or reserved paths go to `notes/unsorted.md`. A missing extension becomes `.md`.
      - A correction whose old text can't be found is added anyway; the consolidate pass resolves the contradiction.
    - `dream/pipeline.py` `Dreamer.dream(ns)`:
      - Takes a session advisory lock, so there is one dream per namespace. While holding it, any run still marked running is marked failed ("interrupted").
      - Loads up to 50 undreamed episodes, extracts, then applies the operations, marks the episodes `dreamed_at` and records `episodes_in` in one transaction.
      - Logs tokens and the prompt version.
      - An `LLMError` fails the run and leaves its episodes for the next dream. No new sessions means no run row at all.
- [x] **T20 Consolidate pass:** split, merge, resolve contradictions, rebuild `memory.md` · ← T19 · 1d
  - Done when split and merge show up in the scripted tests
  - Notes:
    - `dream/consolidate.py`: after apply, one call sees every file (with last-update date and size) and the changes this dream just made, and proposes split, merge, update or delete. These go through the T17 applier, at most 20 per call. `memory.md` is rebuilt by the file store.
    - It runs when the dream changed memory or a file is over 4,000 characters. `dream(ns, consolidate=True)` forces it, even with no new sessions.
    - It commits on its own: if it fails, the run still succeeds with the error noted, and the new facts are kept.
    - The split check now accepts an entry when 70% of its words appear across the parts, because a real split renames things ("Atlas" becomes "Atlas Ingest"). The exact-match check refused real splits.
  - Live probe (gemma4, the three scripted sessions):
    - consolidate_v1 (abstract instructions) restructured nothing: one misquoted update was rejected, and it appended "(Merged into Heron)" to entries.
    - consolidate_v2 checks in a fixed order (split, merge, contradiction, duplicate) and has two worked examples, on different project names than the tests. With it, both the split (Atlas into `atlas-ingest.md` and `atlas-insights.md`, every fact kept) and the merge (Kestrel into `heron.md`) happened. Each dream took 40–60s.
    - The extract pass used `replaces` to quote several entries at once, and collapsed three Atlas facts into one sentence. So extract_v2 and write_rules_v2 allow only a single-line `replaces`; longer ones become adds, and consolidate restructures under the applier's checks.
    - Left for T23: consolidate re-proposes updates already applied (rejected harmlessly), and merged files keep some redundancy.
- [x] **T21 CLI + worker:** `remfold dream`, APScheduler worker (6h default), `inspect`, `rollback --dream <id>`, `export` · ← T20 · 1d
  - Done when all commands work against docker-compose
  - Notes:
    - New commands: `remfold dream [--all] [--consolidate|--no-consolidate]`, `worker [--interval-hours] [--once]`, `inspect [PATH | --dream ID]`, `rollback --dream ID [--force] [--redream]` and `export [--out] [--force]`. They are thin wrappers over library code: `Remfold.dream()`/`.dreamer()`, `dream/worker.py`, `dream/rollback.py`, `export.py` and `inspect.py`.
    - Worker: an APScheduler 3 interval job (`max_instances=1`, `coalesce`; the first tick runs at start). Each tick closes sessions idle for `REMFOLD_EPISODE_IDLE_HOURS` (default 12), which fixes the T12 open item about crashed agents. It then dreams every namespace with sessions waiting, and a failure in one namespace doesn't stop the others.
    - Rollback restores every file the dream touched, in one transaction, as new versions with `changed_by=user`, `op=rollback` and the reason "rollback of dream ID". Files the dream created are removed. The run is marked `rolled_back`. If a file changed after the dream, the whole rollback is refused unless `--force`.
    - Dream logs now label each operation with its pass (`apply` or `consolidate`).
  - Checked against docker-compose with gemma4 on the merge scenario:
    - `dream`: 67s, 3 operations applied (merge included).
    - All three `inspect` views, `export`, and `rollback --redream`: both files restored, and the session is waiting again.
    - `worker --once`, and the scheduled worker, which stopped cleanly on SIGINT.
- [x] **T22 Scripted-session tests:** metric 1 → metric 2, project split, project merge; recorded LLM responses plus live variants · ← T20 · 1d
  - Done when all three pass after a single dream
  - Notes:
    - `tests/test_dream_scenarios.py` runs each scenario as one dream, replayed from gemma4 responses recorded in `tests/fixtures/dream/` (runs in CI), and live with `-m live` and the LLM cache off.
    - `REMFOLD_RECORD=1` re-records, and only from a live run that passes.
    - The checks test meaning, not wording:
      - Metric: p99 is in memory, and no line states p95 without p99.
      - Split: one file holds Ingest, Kafka and Priya without Superset; another holds Insights, Superset and Tom without Kafka.
      - Merge: no Kestrel file is left, and the Heron file has the design system, the design team and Q3.
  - Findings:
    - Live, the split kept failing. gemma4 proposed the split each time, but it reworded entries, so the applier refused it.
    - Content words are now compared with stopwords dropped and crude stems. A source entry the parts still don't keep is no longer a reason to reject: it is appended verbatim to the part it shares most words with, and the version reason says so. A split can't lose a fact, and a borderline paraphrase costs a repeated line at worst.
    - Next, gemma4 copied the whole old file into both parts. consolidate_v3 says each entry goes into exactly one part.
  - Result (Dec 17): consolidate_v3 passed all three scenarios live twice in a row (about 55s per scenario on CPU), plus 2 of 2 extra split runs. **The week 3 milestone is met.**
- [x] **T23 Prompt iteration** on a LoCoMo subset (time-boxed) · ← T7, T21 · ½–1d
  - Done when derived beats episodic-only on the subset, or the gap is written down
  - Notes: two benchmark setups in `bench/memory_setups.py`:
    - `episodic`: the sessions stored as episodes with their real dates (`open_episode(started_at=)`); a question sees the top 10 step hits.
    - `dream`: the same sessions, dreamed every `--dream-every` sessions (default 3). A question sees the memory files in full when they total 12k characters or less, else the index and the top 15 chunks. Dream tokens go into the results under `setup_stats`.
  - Subset: `python -m bench run locomo --setup {episodic,dream} --conversations 1 --questions 30` (conv-26, 19 sessions, seed 0). gemma4 answers, judges and dreams, on CPU.

    | Setup | Accuracy | Multi-hop | Temporal | Single-hop | Tokens in per question | Dreaming |
    |---|---|---|---|---|---|---|
    | episodic | 33.3% | 2/8 | 0/8 | 7/11 | 731 | – |
    | dream, extract_v2 | 10.0% | 0/8 | 1/8 | 2/11 | 911 | 4 dreams (1 failed), 3.4k characters of memory |
    | **dream, extract_v3** | **46.7%** | 3/8 | 3/8 | 7/11 | 3,332 | 7 dreams, 57k in / 16.5k out tokens, 31 min CPU; 11.5k characters in 2 files |

  - What moved it:
    - Episodic answers gave the session date instead of resolving "yesterday" or "last Friday" (0/8 temporal).
    - extract_v2's memory was sparse, undated and general ("Caroline values family"), and filed by agent-style folders.
    - extract_v3 asks for one specific fact per finding, an absolute date on every event (worked examples), `people/<name>.md` for people, and handles people talking to each other as well as user and agent.
    - write_rules_v3 skips entries the file already has.
    - Dream output is capped at 4,000 tokens for extract and 4,000 for consolidate. An uncapped call once ran to the 10-minute timeout.
    - The bench setup catches up sessions a failed dream left behind.
  - Caveats: 30 questions from one conversation, with gemma4 judging itself. Treat this as a direction, not a result; T24 does the real runs (more conversations, 3 repeats, a stronger judge). Derived memory costs about 4.5× episodic's input tokens per question here, because the whole 11.5k-character memory is shown. Full context would be about 25k tokens. Dreaming is slow on CPU: about 1.6 minutes per session.
  - The T22 scenarios were re-recorded with extract_v3 and pass live.

**M3:** the metric change, the split and the merge are all correct after one dream.

**M3:** ✅ Met on Dec 18. The three scenarios pass live after one dream (T22). On the LoCoMo subset, derived memory from dreaming beats episodic only: 46.7% against 33.3% (T23).

## Week 4: Benchmark, docs and release (M4)

- [x] **T24 Ablation runners:** Floor, Ceiling, E, D-tools, D-dream, D-both, Remfold, Mem0; ingest conversations as episodes; accuracy, tokens, latency, dream cost; 3 repeats · ← T7, T21 · 1½d
  - Done when `make bench BENCH=locomo` runs every setup
  - Notes:
    - Setups (`bench/setups.py`, `bench/memory_setups.py`): `none` (Floor), `full` (Ceiling), `episodic` (E), `tools` (D-tools), `dream` (D-dream) and `remfold`. A setup can answer under several *views*: `remfold` ingests once (tool agent plus dreaming) and reports `both` (D-both, memory files only) and `remfold` (the full system, memory files plus the top 10 episodic hits). D-both and Remfold differ only in what the model sees, so sharing the ingest halves the most expensive runs. Mem0 arrives in T26.
    - Every Remfold setup logs each session as a dated episode, in order. D-tools, from the gap list: after each session a tool-calling agent (the answer model) gets the session prompt (`memory.md` and short files) and the dated transcript, and saves facts through the real five tools (`changed_by=agent`), for up to 6 turns. Prompt: `bench/prompts/ingest_tools_v1.md`. Dreaming runs every `--dream-every` sessions (default 3) and after the last one.
    - To support the agent, the LLM layer gained `tool_turn()` (LiteLLM function calling, cached like the other calls at temperature 0) and `FakeChat.tool_turn()` for tests. gemma4 calls the tools correctly through `ollama_chat`.
    - Ceiling: every session, dated, in the prompt. Over 100k characters it keeps the most recent sessions and records how many it cut. Its answer model gets a 32k context window. The longest LoCoMo conversation is about 29k tokens.
    - The runner answers all of a conversation's questions before judging any of them, so the ceiling's long shared prompt stays in Ollama's prompt cache between questions.
    - Results now carry `ingest_seconds` per conversation and, under `setup_stats`, the tool agent's turns, calls, errors, tokens and time, and the dreams' count, tokens, time and rejected operations. Dividing by `sessions` gives the cost per session.
    - CLI: `--setup` takes a comma list or `all`. `--repeats N` runs each setup N times from scratch, each repeat with its own LLM cache (`<cache>/bench-repeats/rN`), so repeats make fresh calls but can still be rerun from cache. The judge and the embedder are shared across repeats. Files are named `<group>-<benchmark>-<view>-r<repeat>.json`, with one `--group` per invocation.
    - `make bench BENCH=locomo` runs every setup with 3 repeats on `--conversations 2 --questions 30`. Change these with `SETUPS=`, `REPEATS=` and `BENCH_ARGS=`.
  - Checked live: every setup on the tiny fixture with gemma4 against docker-compose. The tool agent wrote dated facts to `people/ana.md` and `people/ben.md` in about 15s per session.
- [x] **T25 LongMemEval (s) loader**; ConvoMem 500-sample subset if time allows · ← T7 · ½–1d
  - Done when the loaders feed the same runner
  - Notes:
    - `bench/datasets/longmemeval.py` uses the cleaned S release (MIT licence), pinned to a Hugging Face revision and a SHA-256, and downloads it on first use (277 MB) into `bench/data/`. `bench/datasets/_download.py` now does the checksummed download for both loaders, streaming to disk.
    - Each of the 500 questions becomes its own `Conversation`: its ~50 haystack sessions with speakers `User` and `Assistant`, plus one question. Sessions are sorted by date, because 211 haystacks are out of order in the file. Questions are interleaved by type, so `--conversations N` takes the first N questions and covers every type.
    - `Question` gained `date` (when it is asked; LongMemEval's temporal questions count from it) and `abstention` (ids ending `_abs`, 30 of them).
    - Each benchmark now has a `Rubric`: answer prompt, answer length and a judge prompt per question. LoCoMo's is unchanged. LongMemEval answers with `answer_lme_v1`, which gives the current date, allows 200 tokens for personalised recommendations, and says "I don't know" rather than guessing. It is judged with LongMemEval's own per-type prompts from `src/evaluation/evaluate_qa.py`: default, temporal (off-by-one days allowed), knowledge-update, preference (rubric) and abstention. They are reworded only to return our JSON verdict instead of yes or no. A result records the hash of every judge prompt it used.
  - Live smoke run (gemma4, first 2 questions): none 0/2, full 1/2, episodic 2/2.
    - The ceiling keeps only the last 100k characters, which is 9 or 10 of about 50 sessions, and took about 170s per question on CPU, because each question has its own 20k-token prompt.
    - Episodic ingest of a ~490k-character haystack took about 50s.
    - A haystack is about 130k tokens, so dreaming over one costs about as much as a whole LoCoMo conversation. T27 has to size LongMemEval runs with that in mind.
  - ConvoMem: not done. It is optional, and with LongMemEval's cost per question on CPU it would not be run in week 4 anyway.
- [x] **T26 Mem0 baseline adapter** (same model and embedder) · ← T24 · ½d
  - Done when Mem0 results appear in the table
  - Notes:
    - `bench/mem0_setup.py`, setup `mem0`. It uses `mem0ai` 2.2.1 from a new `bench` dependency group (`uv sync --group bench`), with `fastembed` and spaCy (`en_core_web_sm`) so Mem0 gets its BM25 hybrid search and entity linking, as Remfold gets hybrid search. Mem0's own `extras` extra can't be used: it pins `langchain<1.0` and pulls in torch. CI now syncs the group.
    - Same models: Mem0's LLM and embedder are replaced by adapters over Remfold's `LiteLLMChat` and `LiteLLMEmbedder`. Both systems therefore make the same calls: gemma4 with thinking off, the 16k context, JSON mode for extraction, and nomic-embed-text with the same document and query prefixes. Mem0 calls them synchronously from worker threads, and a bridge runs them on the main event loop. `chat()` gained `json_mode` for this; cache keys without it are unchanged.
    - Privacy: Mem0 sends PostHog telemetry by default. `MEM0_TELEMETRY=False` is set before mem0 is imported, and the setup refuses to run if mem0 was imported with telemetry on. Its state folder moves to `<cache>/mem0`. Each run gets its own in-process Qdrant store and history database, deleted on close.
    - Ingest: each session is added 10 turns at a time, one extraction call per batch. The two LoCoMo speakers map to user and assistant, which Mem0's extraction prompt handles explicitly (an "assistant" may be a real person). Open-source Mem0's `add` refuses a timestamp, so its prompt would date everything today (2026). The session date goes in through Mem0's supported custom-instructions hook instead, and is kept in metadata. A question sees Mem0's top 10 results, each with its session date, as in Mem0's own LoCoMo evaluation.
    - Stats: adds, failed adds, memories, LLM calls and tokens, and ingest time.
  - Checked live on the tiny fixture: it extracts "Ana adopted a cat named Miso" dated 9 May 2023, and scores 2/3 like the other derived setups. Mem0's extraction prompt is about 8k tokens per call, so on CPU each call costs about as much as a Remfold dream step.
- [x] **T27 Run the ablations and generate the report** (`bench/report.py`, mean ± spread) · ← T24–T26 · 1–2d
  - Done when one command reproduces the table
  - Notes: `make ablation BENCH=locomo` runs every setup and writes the table; `python -m bench report <bench> [--group]` rebuilds it from the raw JSON. The report gives mean ± sd over repeats, a 95% bootstrap interval over questions, per-category accuracy, tokens and latency per question, and ingest tokens and seconds per session. Tables are in `bench/results/`; the raw JSON stays out of git.
  - Settled the open question below: local gemma4 on CPU would have taken about 15 hours, so the runs use **Mistral Small 4** (`mistral/mistral-small-2603`) for answering, the judge, the tool agent, dreaming and Mem0, with local `nomic-embed-text` embeddings. Chat calls now retry rate limits, timeouts and server errors with backoff (`REMFOLD_LLM_RETRIES`, default 6); billing errors fail at once. `*_API_KEY` lines in `.env` are exported for LiteLLM. 11.7M tokens in and 0.5M out for everything; Mistral's automatic prompt caching made it cost well under list price.
  - **LoCoMo** (conv-26 and conv-30, 30 questions each, 3 repeats): Floor 16.7 ± 1.7%, E 62.2 ± 2.5, D-dream 57.8 ± 1.9, D-both 66.1 ± 4.2, Mem0 68.3 ± 4.4, D-tools 69.4 ± 1.0, Ceiling 69.4 ± 1.0, **Remfold 77.2 ± 3.9** with 1.5k input tokens per question against the Ceiling's 15.2k. The 95% intervals overlap (60 questions), so this is a direction, not a proven win.
  - Every setup with memory files gets about 90% of temporal questions right, against about 50% for the Ceiling and E: the absolute-date rule works.
  - D-dream trails E because it keeps less: about 8k characters of memory per conversation against 18.5k for the tool agent (about 150 tool calls per conversation). Batched extraction keeps fewer, more general facts ("moved from her home country", not "from Sweden"), so multi-hop questions fail. This is the opposite of the MemCurrent finding.
  - Mem0 spends about 24k tokens per session writing memory, against 12.5k for Remfold's tools plus dreaming.
  - **LongMemEval-S** (30 questions, cheap setups only, as budgeted): Floor 0.0%, E 64.4 ± 1.9 (3 repeats), Ceiling 43.3 (1 repeat). The Ceiling is cut to the latest 300k characters to stay under Mistral's 100k tokens per minute, which drops a median 19 of 48 sessions, and it scores 0% on multi-session questions. The derived setups were not run on LongMemEval: a haystack costs about as much as a whole LoCoMo conversation to dream over.
  - Earlier local gemma4 runs (Floor 0%, Ceiling about 52%) were stopped half-way and are not reported.
  - **Re-run after the per-session dreaming fix** (see the end of this file): D-dream 61.7 ± 7.3% (memory about 11k characters per conversation, from 7.5k; temporal 78%, from 92%), D-both 63.9 ± 6.7, Remfold 77.8 ± 5.1. The other setups don't dream and are unchanged. Dreaming now costs about 5.4k tokens per session (from 3k); Remfold's ingest about 16.5k. The numbers above are from before the fix; the README, the write-up and `bench/results/` have the new ones.
- [x] **T28 README:** quickstart, architecture diagram, results, "inspired by the published MemCurrent design" · ← T27 · ½d
  - Done when a fresh clone gets through the quickstart
  - Notes: rewritten around a quickstart from a clone, a mermaid diagram of agents → tools/plugin/dreamer → Postgres, the LoCoMo results table with its caveats, and how to reproduce them on Mistral. States that Remfold is independent and "inspired by the published MemCurrent design".
  - Checked in a fresh `git clone` of this repository, on the default local models (gemma4, nomic-embed-text), with its own compose project on another port: `uv sync --all-extras`, `docker compose up`, `remfold init`, both example sessions, `dream` and `inspect` all worked. Session 1 saved the rule; session 2, a new process, said it would save the script to `./scratch/`; the dream applied 2 operations with none rejected. Each step took 45s–1m40s on CPU.
- [x] **T29 Blog-style write-up** · ← T27 · 1d
  - Done when the draft is finished
  - Notes: `docs/writeup.md` covers the design, how it is built, what building it taught, the evaluation and where it differs from Databricks' numbers.
  - It discloses that the dream prompt was tuned on conv-26's 30 questions (T23), which are half of the evaluation subset. Split by conversation, Remfold led by about 5 points on the held-out conv-30 before the dreaming fix (80.0% against 75.6% for the Ceiling); after it, Remfold ties the Ceiling there (75.6%), and its overall lead comes from conv-26. The write-up says so.
  - Differences from Databricks: online tools beat dreaming here (LoCoMo rewards coverage of facts said once, and the benchmark's tool agent takes notes after every session), episodic search is much stronger (62.2% against their 35.8%), and adding it to the files helps more (+14 points against +2.3). One result matches: memory reaches full-context accuracy with about a tenth of the tokens.
  - Next for dreaming, from this: smaller batches or one extraction per session, so it keeps more detail.
- [x] **T30 Release:** PyPI trusted publishing, tag `v0.1.0`, smoke test in a clean venv · ← T28 · ½d
  - Done when v0.1.0 is on PyPI
  - In progress: version 0.1.0. `.github/workflows/release.yml` runs on a `v*` tag: it checks that the tag matches the package version, builds, installs the wheel in a clean venv against a pgvector service (`remfold --version`, `init`, an add and a search), then publishes with PyPI trusted publishing (no stored token). The sdist now ships only the package, tests, examples, bench code and docs, not the plan, task log, lock file, data or raw results.
  - Checked locally: the 0.1.0 wheel in a clean Python 3.12 venv passes the same smoke test.
  - Released on Dec 18: 0.1.0 from the release-prep commit, then 0.1.1 with the per-session dreaming fix, `inspect --dream last`, the banner and the hosted quickstart. The first `v0.1.1` tag pointed at a commit still versioned 0.1.0 and the workflow's tag check stopped it before building; the tag was moved to the version-bump commit. `pip install remfold==0.1.1` checked in a clean venv.

## After v0.1

- [x] **T31 `remfold forget`:** erase a text, a session or a whole namespace for good · ← T21
  - Done when a forgotten text is in no table, and neither search, rollback nor the next dream brings it back
  - Why: `delete_memory` only changes the current files. Reproduced first: after it, `search_memory` still returned the text from the old session, and `rollback --force` wrote it back into the file. `0001_init.sql` had the `remfold.allow_purge` opt-in for this, but nothing used it.
  - Notes:
    - `src/remfold/forget.py`. Everything in Postgres happens in one transaction, under the namespace's dream lock (now `dream_lock()` in `dream/pipeline.py`): a dream under way has already read the old text and would write it back. Without `--yes` it runs the same code and only counts.
    - Migration 0004 makes the two append-only update guards honour `remfold.allow_purge`, as the delete guard did.
    - History is redacted in place, with no new version, so a rollback restores redacted text. Redacted steps and lines lose their embedding and get a new one.
    - The text is also matched in its JSON-escaped form, two levels deep, since tool calls are logged as JSON.
    - A forgotten session keeps its row with `transcript_lines` and `claude_session_id`. Without them, resuming that Claude Code session would log all of it again. For the same reason `--text` never changes those values.
    - The cache of model replies has no namespace, so only `--text` cleans it.
  - Ships in 0.1.3. It merged after 0.1.2 was published, so 0.1.2 does not have it.
  - Not done, needs a decision: `delete_memory`'s description could tell the agent that past sessions keep the text and to point the user to `remfold forget`. It would change the benchmark agent's prompt and its cached runs.

- [x] **T32 Update notice:** tell people at a terminal that a newer version is on PyPI
  - Done when an outdated install says so and how to upgrade, and no command gets slower, noisier or fails because of it
  - Notes:
    - `src/remfold/update_check.py`. A background lookup at most once a day (the date is in `update-check.json` in the cache folder), at most 2s of waiting at the end of the command, one line on stderr. Any failure is silent.
    - Never for `mcp` and `hook`: other programs read their output. `worker` shows it at the start, since it runs until stopped.
    - A clone (editable install) is told to `git pull`, anything else to use pip or uvx. Development builds are not compared.
    - Off with `REMFOLD_UPDATE_CHECK=false`, and when the cache is off, as there is nowhere to remember the date.
  - Known limits: versions up to 0.1.3 don't have the check, and someone who only uses the MCP server never sees the notice.

- [x] **T33 Redact secrets:** mask API keys, tokens and passwords before a session step is stored · ← T31
  - Done when a secret printed by a tool is in no table, and those logged earlier can be masked
  - Why: steps are logged as they are, so a `cat .env` was searchable and went to the dream model. The only guard was a line in the extract prompt.
  - Notes:
    - `core/redact.py`, applied inside `EpisodeStore`, so the plugin, the hook and any other caller get it. On by default (`REMFOLD_REDACT_SECRETS`).
    - Two kinds of match: key formats, and values assigned to a telling name. For an assignment without quotes the value must have letters and digits, unless it looks like a `.env` line; that keeps `password: string` and `token = get_token()` as they are.
    - Tool calls are logged as JSON, so escaped quotes and line breaks count as such.
    - `remfold forget --secrets` runs the same patterns over what is already stored. It lists kinds and names, never values.
    - Checked on about 6,000 steps of real Claude Code sessions: the matches were passwords, keys and database URLs, with a few harmless ones (`TMP_KEY`). In LoCoMo only image links match, which the benchmark doesn't read, so its results are not affected. LongMemEval has a few sample database URLs.
  - Known limits: a secret with no telling shape or name is missed, and `add_memory` is not masked.

- [x] **T34 `remfold backfill`:** log the Claude Code sessions from before Remfold was set up · ← T33
  - Done when past transcripts are searchable and dreamed with their own dates, and a second run adds nothing
  - Also fixes a bug: the session-end hook dated a session by when it ended, and every step the same. Dreaming works out "yesterday" from the session's start, so a session left open overnight gave wrong dates. Steps now keep the transcript's own times, and the session starts and ends with its first and last one.
  - Notes:
    - `log_transcript` in `claude_hooks.py` is shared by the hook and `backfill.py`, under a lock per session, so both at once log a session once.
    - Like `forget`, it only reports without `--yes`. It never dreams by itself.
    - Consolidation takes the latest dream's changes for the newest facts. So after the first dream, sessions older than the newest dreamed one are stored as dreamed: searchable, but not able to overwrite a newer fact. `--dream-old` overrides it.
    - Left out: transcripts changed in the last hour (the session may be running, and its hook will log it) and subagents' transcripts, as in the hook.
  - Known limit: a session that spans several days is still dreamed under its first date.

- [x] **T35 `remfold setup claude-code` and `remfold doctor`:** connect Claude Code in one command, and check that it works · ← T14
  - Done when a fresh Claude Code gets the server and working hooks from one command, and `doctor` names what is broken and the fix
  - Why: the hooks had to be merged by hand and needed `remfold` on the PATH, which the README's `uvx` command doesn't give. They also read `.env` from the project Claude Code is in, so a database URL or namespace set for Remfold was silently ignored.
  - Notes:
    - New settings file `~/.config/remfold/.env`, read by every command, below `.env` and the environment. Setup writes the non-default settings there (mode 0600) and never changes a value that is there. It names API keys but doesn't copy them.
    - The server and hooks run the installed `remfold` by its full path, or `uvx remfold` when uvx runs it. Not `uv --directory <clone> run`, as first planned: it is slower on every hook and needs `uv` on the PATH.
    - Scopes are `user` and `local`. Not `project`: that settings file is committed, and the command is a path on one machine.
    - An existing server's namespace and environment are kept, and the hooks get the same namespace.
    - Everything is read and checked before the first change; a settings file that is not valid JSON is refused.
    - `doctor` changes nothing. It calls both models for real, past the cache (`--no-models` skips that).
  - Checked with the real `claude` CLI on a throwaway config folder.

- [x] **T36 Dream review:** see what a dream would change, and approve or discard it · ← T21, T31
  - Done when a proposal leaves memory untouched, and approving it writes what was shown and what a direct dream would have written
  - Notes:
    - `remfold dream --review`, `remfold review [--approve | --discard [--redream]]`, and `REMFOLD_DREAM_REVIEW` for every dream. Migration 0005 adds the statuses `proposed` and `discarded` and a `proposal` column.
    - The preview applies the operations and rolls back (`FileStore.batch(dry_run=True)`), so it shows what the applier does, entries added back by a split or merge included. No transaction is open during a model call.
    - A proposal holds the operations that applied and the ID and version of each file they touch. If one has changed, approval is refused, so nothing is written that was not shown.
    - One proposal per namespace; other dreams are skipped meanwhile. Discarded sessions count as dreamed, or the next dream would propose the same again.
    - Consolidation's check that a file it deletes whole is as the model saw it now compares path and text, not ID and version: a file made in a preview gets another ID each time.
    - `forget` cleans the proposal too. Forgetting a session discards a proposal that read it, since approving it would write the forgotten facts. `rollback` refuses both new statuses.
    - The normal path and the prompts are unchanged, so the benchmark results stand.
  - Not done: approving only some of the changes.

- [x] **T37 Fix the bugs from the hunt over T33–T36:** one tester per feature, told to break it · ← T33–T36
  - Done when every confirmed bug has a fix and a test, or a line here saying why not
  - **Secrets:**
    - Missed: the second secret of a query string or connection string (and `forget --secrets` then never found it), a quote inside a quoted secret, values starting with `$`, `*` or `%`, quoted `--password`, `environ["X"] =`, type annotations, `name:`/`value:` pairs, private keys behind a comment or grep prefix, metadata like `{"password": …}`, a key cut in half by the length limit.
    - Masked by mistake: any quoted `token` or `*_KEY` (every word of a logprobs dump), paths, `reply.token`. On 4,000 files of installed packages, matches fell from 2,085 to 398.
    - `forget` left a secret in a waiting dream when an edit named it without its setting, or joined it to text in the file. Such a dream is now discarded.
    - Metadata with keys that are not text crashed logging.
  - **Backfill:**
    - An old session could replace newer facts when the last dream had failed after writing, was interrupted, waited for review or was still running. All but undone and discarded dreams count now, and a backfill holds the dream lock.
    - One bad file (JSON nested thousands deep, a name that is not UTF-8) stopped the whole run.
    - A step without a date was dated today. It takes its neighbour's date now, or the file's. A date in the future counts as none; one such session made every later backfill search-only.
    - A rewritten transcript lost its new lines silently. Each logged session now keeps a hash of its last line, to go on from there or to say that it can't tell.
    - Also: the same session in two folders, symlinked projects, unreadable folders, counts taken before the file grew, search showing dates in the server's time zone.
    - An option given an empty value was ignored in every command, so `forget --all --namespace "$UNSET"` meant the default namespace.
  - **Dream review:**
    - The printed commands left out the namespace, and could settle a later dream than the one shown. They name both now (`--dream ID`).
    - Line breaks in a reason and escape sequences in memory could fake or hide part of the review, and a U+2028 swapped for a line break showed no diff. `review` and `inspect` now escape what is not printable.
    - Operations kept other numbers than in a direct dream; a dream whose changes cancel out claimed to have applied them; a forgotten session's text stayed in the rejected operations.
  - **Setup and doctor:**
    - Setup replaced any hook that mentioned `remfold` and `session-end`, with whatever else was in its command. It now reads the command as a shell would, and replaces only a plain call of Remfold.
    - The second run overwrote the only copy of the original settings. A backup is never overwritten now.
    - A failed or hanging `claude mcp add` left no server, and printed the values of its variables. The old server is put back, or saved to a file if that fails too, and no value is printed.
    - The server and hooks could end up on different memories. The server's own settings now hold for both, and for the tables; where that can't be, setup refuses. `doctor` compares them.
    - A home folder that can't be read broke every command and the SDK.
    - Also: `${…}` in a password, `--scope local` below the root of a repository, changes made to the settings meanwhile, folders without write access found out too late, tracebacks (some with the password in it), namespaces that start with a dash.
    - `doctor` crashed on most odd files and damaged databases, passed hooks that were turned off, and failed ones that use `$HOME` or `~`.
  - Not changed: both scopes at once run both hooks; setup only points it out. An HTTP server is left alone, since setup can't know whose memory it serves.

- [x] **T38 Automatic recall:** add what earlier sessions said about a prompt, before Claude Code answers it · ← T35
  - Done when a related prompt gets the message, an unrelated one gets nothing, and no failure delays or blocks a prompt
  - Why: the benchmark's best setup (77.8%) puts episodic hits in every prompt; memory files alone get 63.9%. In Claude Code that search only ran if the agent chose to.
  - Notes:
    - `src/remfold/recall.py`, the `UserPromptSubmit` hook `remfold hook user-prompt`, `REMFOLD_RECALL_STEPS` and `REMFOLD_RECALL_MIN_SIMILARITY`. `setup` adds the hook, `doctor` checks it. No migration.
    - The cutoff is an absolute similarity per embedding model. One relative to the spread of the namespace's own similarities did not tell related from unrelated prompts at all.
    - mistral-embed: 0.74. Measured on LoCoMo (300 questions, 940 unrelated) and on 33 developer prompts written for it: 72% of the related ones find their message, 1 of 15 unrelated ones finds something. On LoCoMo alone it would have been 0.77, which finds 39% of the developer ones.
    - Ranked by vector alone. With the cutoff, hybrid search does no better (recall at 5 on LoCoMo 0.62 and 0.59, at 10 0.68 and 0.69).
    - Importing LiteLLM takes 3s, so `core/query_embed.py` asks Ollama, Mistral and OpenAI directly. Same vectors. The hook takes 0.6–0.85s with mistral-embed.
    - One connection rather than the pool, which keeps trying for 5s when the database is down.
    - Exit code 2 from this hook makes Claude Code reject the prompt, and argparse exits with 2. `remfold hook` now exits with 1 on wrong arguments.
  - Checked with the real `claude` CLI: it answered from a message of an earlier session.
  - Known limits:
    - nomic-embed-text's 0.65 rests on 19 LoCoMo questions with cached vectors. It has not been measured on developer prompts.
    - Remfold 0.1.5 and earlier exit with 2 on `hook user-prompt`. After a downgrade, take the hook out of the settings, or every prompt is rejected.
    - Memory files are not searched, only sessions.

- [x] **T39 Recall in any harness:** Codex with one command, others through the same hooks, and the SDK · ← T38
  - Done when a real Codex session is logged and the next one recalls it, and nothing in the hooks is Claude Code's alone
  - Notes:
    - `UserPromptSubmit` with `prompt` in and `additionalContext` out is what Codex, Qwen Code and Factory Droid use too; Gemini CLI calls it `BeforeAgent`. The hooks answer with the event name they were given.
    - `src/remfold/turns.py`: with `--source NAME`, sessions are logged turn by turn from the hooks' own fields (new event `turn-end` for the reply). Codex says its transcript format is not stable, and the others have their own. Tool calls are missing that way; recall doesn't use them.
    - Logging comes before recall and doesn't depend on it. A resumed session goes on in a new episode (`continues`).
    - `remfold setup codex` (`setup_codex.py`) shares its parts with the Claude Code setup. Codex adds the MCP server itself; the hooks go in `hooks.json`. `doctor` checks Codex if it is installed or connected.
    - SDK: `Remfold.recall`, and `recall` on the plugin and all three adapters. `remfold recall` prints plain text.
  - Checked with the real Codex 0.180.0 in a throwaway home, against a stand-in for the Responses API: set up, session logged, and the next session's request to the model held the recalled messages.
  - Known limits:
    - Codex skips hooks that are not trusted, silently, and Remfold can't see whether they are. Setup and `doctor` say so.
    - Qwen Code, Gemini CLI and Factory Droid follow their documentation and were not run. Droid does not give its hooks the reply.
    - `remfold backfill` reads only Claude Code's transcripts.

- [x] **T40 Project-aware recall:** what was said in this project comes before what was said in others · ← T39
  - Done when a prompt that two projects have an answer to gets the one of its own project
  - Notes:
    - `src/remfold/projects.py`: a project is a git repository, worktrees included (also deleted ones inside it). Without git, a folder and those below it, but not all of the home folder.
    - No migration: episodes already have the `cwd`. Sessions without one count as this project's.
    - Other projects are searched only if this one has nothing close enough, and their messages are labelled. `REMFOLD_RECALL_OTHER_PROJECTS=false` leaves them out.
  - Measured with mistral-embed on 24 messages and 32 prompts written for this, in three projects: at 0.74, wrong-project messages fall from 0.78 a prompt to 0, the right ones stay at 83%, and wishes that hold everywhere stay at 71%. A higher cutoff for other projects lost more of those wishes and kept more of the noise.
  - 48,000 messages in 3,000 sessions: 0.2 s at worst, when nearly all are from other projects.
  - Known limits:
    - A wish that holds everywhere is not recalled if this project has something close as well. Dreaming puts those in the memory files.
    - A deleted worktree outside its repository counts as a project of its own.
- [x] **T41 `remfold calibrate`:** measure the recall cutoff on the user's own memory · ← T38
  - Done when recall can be used with an embedding model that has no built-in cutoff, without guessing one
  - Notes:
    - Replays earlier prompts without a cutoff, the dream model judges the three best messages for each, and the cutoff is where helpful and other messages separate best. Refuses if there is too little to go by, or nothing separates.
    - Changes nothing without `--save`, which writes `REMFOLD_RECALL_MIN_SIMILARITY` to the user's settings file.
  - Checked on 97 sessions of LongMemEval with mistral-embed and Mistral Small 4: replaying its questions gave 0.76 and 0.778, its labels 0.76 to 0.78.
  - Known limits:
    - The cutoff depends on the kind of prompt. Replaying the long prompts stored in those sessions gave 0.83 to 0.87, which finds 12 to 26% of the answers to the short questions, against 72 to 82%.
    - It varies: samples of the same memory differed by up to 0.035, and it moved from 0.849 to 0.793 when the sessions were split over two projects.
    - The saved cutoff is not tied to the embedding model it was measured with.
    - Not run on a real user's memory, or with a local model.

- [x] **T42 Automatic dreaming:** sessions become memory without `remfold worker` or a command · ← T39
  - Done when a finished Claude Code session is dreamed with nothing else running, and the session does not wait for it
  - Notes:
    - `src/remfold/dream/auto.py`: the session-end and session-start hooks look with one query whether a dream is due, and start `remfold dream --auto` as a process of its own. Due: sessions wait, no proposal does, and the last dream (failed ones too) is `REMFOLD_DREAM_INTERVAL_HOURS` ago.
    - A lock of its own makes all but one of several processes stop before they load LiteLLM. At most 20 sessions each.
    - Off by default, and turned on by `remfold setup`, which names the model: an upgrade alone must not start paid calls.
    - A project's `.env` does not count for it. A cloned repository could name a server there, and be sent the sessions of other projects. The process runs in the user's settings folder, and with `-P`, so that no module is imported from the project.
  - Checked with the real Claude Code and Mistral Small 4: a decision told to one session was in a memory file 4 seconds after it ended, and the next session answered from memory. No worker ran.
  - Known limits:
    - A failed dream is not tried again before the interval has passed.
    - No automatic dreams for a project whose `.env` names another database.
    - Nothing tells the user in the session that a dream ran or failed; `remfold doctor` does. (Done in T47.)
- [x] **T43 Fix the bugs from the Dec 23 hunt:** all of `src/`, T38–T42 most of all · ← T42
  - Done when every bug found has a test that failed before its fix (`tests/test_bug_hunt.py`)
  - Lost or wrong memory:
    - A prompt typed while Claude Code was working was never logged: its transcript has it only as a `queued_command` attachment. The summary of a compacted session, and notices of background tasks, were logged as the user's words. Sessions logged already stay as they are.
    - Recall took the first `/word` anywhere for a slash command, so "never write in /tmp" was searched for without "/tmp".
    - Split and merge took "May 1" for kept when the text said "May 12".
    - A finding that its file refused (full, or a path that is a folder) was lost, and its session not read again. It now goes to `notes/unsorted.md`. A blank correction no longer replaces a fact, and "release-1.2" gets its ".md" (write rules v5).
    - A NUL in the dream model's reply failed the whole dream, every time.
    - A paragraph added to a file joined the entry above it in search, and a code block that starts on a list item swallowed the rest of the file.
    - `forget` dropped the mark that tells whether a transcript was rewritten.
  - Failures that should not have been:
    - Dreams could not be rolled back one after the other without `--force`. What counts now is whether the files read as the dream left them.
    - A cache folder that can't be written, or a damaged or locked cache, broke every command. Remfold now goes on without it.
    - A tool result that is no JSON raised in the agent (`MemoryPlugin`), a NUL in a tool's arguments raised instead of returning an error, and a model reply with no choices failed the whole dream.
    - A session with nothing in it cost a model call, and the tokens of failed calls were not counted.
  - Command line:
    - An empty or zero option was ignored: `review --approve --dream "$ID"` approved whichever dream waited, and `mcp --namespace ""` served the default memory. Both are refused now.
    - `export` wrote outside its folder for a namespace such as `../x`. `dream --all` stopped at the first namespace that failed.
    - Tracebacks for invalid settings, a model or database that is down, and an export to a file.
  - Tests: importing LiteLLM loads the `.env` above the virtual environment, so on a machine that has one, six tests ran with its settings and failed.
  - Not fixed:
    - 20 sessions in a row that never get a usable reply would keep automatic dreams from the newer ones (50 for `remfold dream`), since the oldest are read first and tried again each time.
    - A dream that was killed can only be rolled back once another dream has started.
    - With the database down, `remfold mcp` prints why at once but only exits when its client writes or closes its input.

- [x] **T44 `remfold edit` and `remfold import`:** change memory by hand, and start from notes that exist · ← T21
  - Done when a wrong line can be fixed without an agent, and an export imported elsewhere gives the same files
  - Why: only agents and dreams could change memory. `export` had no way back.
  - Notes:
    - `src/remfold/edit.py`. The editor gets a private temporary copy, with no connection or lock held. Saving compares the text, not the version, with what was opened, since a file made again starts at version 1. What was written is kept, and its place printed, whenever it can't be saved.
    - An emptied file is refused rather than removed: that is as likely an editor that failed. `--delete` removes.
    - Whether a new path can be used is checked before the editor opens.
    - `src/remfold/importer.py`. Like `forget` and `backfill`, it only reports without `--yes`, by doing the same and rolling back. One file that can't be read or stored doesn't stop the others.
    - No merging of two texts: a line edited in an export would come back next to its old version.
  - Known limits: files that are not `.md` are skipped (one at a time works, with `--to`), and secrets are reported, not masked.

- [x] **T45 Project-aware memory files:** what holds in one project stays out of the others · ← T40
  - Done when a rule told in one repository is in that project's file, and a session in another one is not given it
  - Why: T40 did this for recall only. The dream model never learned which project a session ran in, so "use pnpm here" became a preference for everything. The session prompt was the same everywhere, and filled up in path order.
  - Notes:
    - The path is the scope: `projects/<repository>.md` and `projects/<repository>/`. No migration, and it survives `export` and `import`. The projects are worked out from the `cwd` of the sessions (`known_projects`).
    - Extraction: the model picks a file as before, and says in a new field whether a finding holds "here" or "everywhere". Code moves what holds here from `preferences/` to the project's file.
    - Two other ways did worse. Told to use the project's file, the model also put people and the user's own plans there. Consolidating all projects in one call, it rewrote one project's rule after another's. So now a call sees one project only, and what it makes is kept in the project's folder.
    - A finding never replaces text of another scope (`findings_to_ops`): a project's exception does not change the preference.
    - Without a session in a repository, all prompts are the same to the letter (tested), so the benchmark results stand.
  - Measured with Mistral Small 4 on 32 made-up sessions of one message or two: 56 of 64 runs filed as they should be, against 13 of 32 before. On the 5 sessions written after the last change to the prompt, 10 of 10 against 2 of 5. Small, and made up by the author of the prompt.
  - Known limits:
    - Wrong now and then: a rule for "every repo of mine" kept to one project, or a tool that a second project uses too made a preference.
    - More calls: one consolidation for each project that changed, though each reads less.
    - The repository must still be there when the dream runs, on the same machine. Two with the same folder name share a file.
    - Entries that are in `preferences/` already are not moved.
    - The default local model, gemma4, filed 6 of 8 sessions as it should. One miss lost a preference, see T46.

- [x] **T46 A project's exception does not overwrite a preference** · ← T45
  - Done when "this codebase indents with 2 spaces" leaves the general "indent with tabs" alone with gemma4, and "from now on, in all my projects" still changes it
  - Why: in 0.1.9, gemma4 called the first one a correction that holds "everywhere", so it replaced the preference, and no longer said tabs for any project.
  - Notes:
    - When a finding of a project session would replace text in `preferences/` or `workflows/`, the model is asked once more, about that alone (`check_rule_change`, `scope_v1`). Other findings cost no extra call. The statement is taken from that answer too, as gemma4 had also written the first one wrong ("indents with tabs").
    - The verdict is the last field, after a quote and the rule. With the verdict first, gemma4 gave another answer when only the session's ID changed. The ID is no longer in the question either.
    - Without a usable answer, the preference stays and the finding goes to the project.
  - Measured: the question alone, on 10 made-up sentences, 5 of them not used for the prompt, 20 runs in all: gemma4 18, Mistral Small 4 20. Whole dreams of the failing session: 3 of 3 with gemma4, 2 of 2 with Mistral.
  - Known limits:
    - gemma4 took "no feat: prefix please, the maintainers write plain commit titles" for a change everywhere (the 2 misses).
    - gemma4 sometimes writes the exception itself wrong: "use American English" for docs that are in British English.
    - Only a finding that names the text it replaces is checked. One that is only added next to a preference is not.

- [x] **T47 Dream notice at session start:** the user hears what dreams changed, and how to undo it · ← T42, T46
  - Done when the first session after a dream names the changed files in the real Claude Code, the next one does not, and the undo command it prints works
  - Why: dreams run in the background and change what every later session is told. When 0.1.9 replaced a preference (T46), nothing in the session said so.
  - Notes:
    - `src/remfold/dream/notice.py`. The session-start hook returns it as `systemMessage`, which Claude Code and Codex show to the user and keep from the model. So it costs no context.
    - It says "text replaced" for a file that lost a line, or "text moved" if the dream put the line in another file, and names `preferences/` first, as these hold everywhere. Several dreams are listed one by one, those that took text away first, since each is undone on its own.
    - Told once in a namespace, also with sessions that start at the same time. The end of the last dream told of is in `remfold_meta`, so there is no migration. A dream in review is told of at every start, since no other runs until it is settled.
    - It quotes neither memory nor the error of a failed dream: the harness may keep it in a transcript, where `forget` does not look.
    - Left for the next session: starts nobody sees (`claude -p`, which sets `CLAUDE_CODE_SESSION_ATTENDED=0`), and those after a compaction. `remfold dream` prints the same for its own dream, which at a terminal counts as told.
  - Checked with Claude Code 2.1.358 and dreams by Mistral Small 4.
  - A bug hunt before the merge found ten bugs, each reproduced first and now guarded in `tests/test_dream_notice.py`:
    - Untold: the first dream after an install if the next session was more than a day later; one whose notice failed halfway; and one run by hand, which only printed how many operations it applied.
    - Told wrongly: the undo command of the last dream when an earlier one had replaced the text; "text replaced" for text that was moved; a dream told of twice when another ended while two sessions started, or when one that changed nothing came before one run by hand.
    - A locked mark held up the start of the session, and with it the memory prompt. A damaged one stopped all notices, and made `review --approve` report a failure after it had worked.
    - A session that a dream could not read was not mentioned.
  - Known limits:
    - `CLAUDE_CODE_SESSION_ATTENDED` is not in Claude Code's docs. Without it, a script would use up the notice.
    - Not run in Codex, whose docs describe the same field. `codex exec` uses up the notice.
    - Not in the SDK adapters or the MCP server, which have no way to reach the user.
    - A dream that rewords a line has replaced it, also if it says the same.

- [x] **T48 The user is not somebody else:** what users say about themselves is not saved about another person · ← T47
  - Done when "my editor is Helix" becomes a fact about the user while Ana is in memory, and the benchmark's prompts stay as they are
  - Why: the check of T47 showed that Mistral Small 4 wrote it as "Ana uses Helix" in `people/ana.md`, every time. The prompt never said who "I" is: it was tuned on LoCoMo, where each line starts with the name of who speaks. Other things users said of themselves, such as a move, were not saved at all.
  - Notes:
    - `extract_user_v1` is added to the prompt for a session with a user (`is_with_user`): an agent takes part, or the lines don't start with the names of two or more people.
    - None of the 272 LoCoMo sessions is one, and their prompts are the same to the letter (tested). LongMemEval was not run with dreaming. So the benchmark results stand.
    - The shortest of six wordings did best. Longer ones, that also said where facts of the user go, had tasks ("rename this variable") saved as facts of the user, or had words of their own examples show up in memory.
    - gemma4 did not have the problem. With the new text it once wrote to `people/the user.md`, which is taken for `people/user.md`.
  - Measured with Mistral, on made-up sessions with other people in memory: 16 of 18 things users said of themselves are filed right, against 5 of 18 before; facts of others 12 of 12, as before; tasks leave no trace in 10 of 10, against 9 of 10. On 8 sessions written after the wording was chosen, 32 of 32. The 32 sessions of T45: 28, as before.
  - Known limits:
    - "Kim is in Berlin and I'm in Vienna": of two such facts in one message, the user's is often left out, as before.
    - What was saved about the wrong person already stays there; `remfold edit` can fix it.

- [x] **T49 Recall from memory files:** a prompt gets the lines of memory files that bear on it, not only past messages · ← T38, T45
  - Done when a prompt about something that is only in a file too long for the session prompt is answered from it in the real Claude Code, with no tool call; an unrelated prompt gets nothing; and no line of another project's file is recalled
  - Why: a session starts with the index and at most 2,000 characters of files. For the rest the agent had to decide to search. The benchmark's best setup (77.8%) didn't leave that to it: it had all files up to 12,000 characters, and past that the 15 closest lines, next to the past messages.
  - Notes:
    - `recall.py`: `nearest_lines`, and `search` for lines and messages together. The prompt's vector is there already, so there is no further model call. No migration, and nothing to embed again: a file's title or path before the line didn't help.
    - A block of its own before the messages, labelled as in search (`[file projects/falcon.md:12]`). Its introduction says that rules in it are instructions; that of messages says they are not. Past 9,000 characters, messages are dropped first.
    - A line comes with the section and the list items it stands under: `[file workflows/db.md:6] (under Production > Never do this:): ...`.
    - Files of other projects are left out in the query, and never recalled.
    - Nothing twice: a line counts as shown if its text is in the transcript since the last compaction, wherever it came from. By text, since lines move, and one that has changed is new. Claude Code's transcript has what hooks add, escaped once. If the memory index is not in it (another format, or not written yet), the files that the session prompt has in full are left out.
    - `REMFOLD_RECALL_LINES` (default 5) and `REMFOLD_RECALL_LINES_MIN_SIMILARITY`. With `REMFOLD_RECALL_STEPS=0`, lines are off too unless set: that turned all of recall off before.
    - `Remfold.recall` returns `RecalledLine`s before the `RecalledStep`s. Callers that read `episode_id` have to look at the type.
    - Fixed on the way: in the SDK, recall didn't know the session's `cwd`, so it ignored projects.
  - Measured on 60 made-up lines in three projects, without those of `preferences/`, which a session mostly has from the start. The cutoffs were chosen on 17 prompts that need a line and 15 that need nothing; this is from 20 and 15 written afterwards:

    | Model | Right one found: messages (as before) | With lines | Unrelated prompts that get something: messages | Lines |
    |---|---|---|---|---|
    | nomic-embed-text | 8 of 20 | 12 of 20 | 2 of 15 | 0 of 15 |
    | mistral-embed | 12 of 20 | 17 of 20 | 4 of 15 | 1 of 15 |

    - The plan asked for at most 1 in 15 for both together. Messages alone are past that here, as the made-up sessions hold many short general ones. Lines add 0 and 1, so they went in.
    - 10,000 lines and a transcript of 20 MB: 0.04 s.
  - Checked with the real Claude Code 2.1.358 and nomic-embed-text: answered from line 64 of a long file in one turn, without a tool; not repeated in the next prompt; the like line of another repository stayed out; nothing for an unrelated prompt.
  - Bug hunts before the merge found six bugs, each reproduced first and now guarded in `tests/test_recall_lines.py`:
    - "Reset the staging database" was recalled without the "Never do this:" above it, and "indent with tabs" without its "## Go".
    - A correction that is part of the old line ("port is 80" after "port is 8080") counted as told, so the session went on with the old one.
    - A long line that the agent had found by its own search was recalled again.
    - Twelve long lines with long paths went over the limit.
    - In the SDK, a `cwd` that is no text stopped recall.
    - `REMFOLD_RECALL_STEPS=0`, which turned all of recall off, would have left lines on.
  - Known limits:
    - Small, and made up by the author. A large memory has more near misses.
    - Rules that hold for all work are found worst ("write a script" and the /tmp rule: 0.578 with nomic). They belong in `preferences/`, which goes into the session prompt first.
    - Not run in Codex, which was not installed.
    - A line and the message it was taken from may both be recalled.
    - ~~What `search_memory` finds in a file is still shown without what it stands under.~~ Fixed in T50.
    - `remfold calibrate` measures messages only. For a model with no cutoff of its own for lines, that of messages is used.

- [x] **T50 `remfold search`:** search memory from the terminal, and narrow a search to a project or to some days, for the agent too · ← T45, T49
  - Done when `remfold search` finds what `search_memory` finds; the real Claude Code answers "what did we decide last week in this project" with one narrowed search; a narrowed search finds everything that fits, however large the rest of memory is; and the benchmark's agent gets the same tools as before
  - Why: only an agent could search. And it could not ask for a time or a project, so newer decisions came mixed with old ones, and with those of other repositories.
  - Notes:
    - `Searcher.search` takes `project`, `since` and `until`, `search_memory` the same, and `remfold search` calls that tool. No migration.
    - The filters are in the query, before its limits. A narrowed search compares with every row that is left, as the vector index looks at the closest rows of all memory and gives up when few of them fit. A plain search still uses the index.
    - Lines of files have no dates. With a date, only sessions are searched, and the result says so; asking for files and a date is an error.
    - A project is known by its name, as in `projects/<name>.md`. One that memory doesn't have is an error that lists those it has, so an agent can correct itself.
    - A line of a file is shown with what it stands under, as in recall: `place_of` moved to `core/chunking.py`.
    - `remfold inspect --session ID` shows a session that a search found.
    - The benchmark's agent doesn't get the new arguments (`NOT_MEASURED`): they would change its prompts and with them the published results. A test compares its tools with those of 0.1.12.
  - Checked with nomic-embed-text and the real Claude Code: asked what was decided last week in this project, it searched once, with the project and the dates, and gave the newer of two decisions. `remfold search` takes 0.26 s. In 30,000 messages: a project of 15 in 0.005 s, one of 6,000 in 0.04 s, all by date in 0.15 s.
  - Bugs found before the merge, each with a test:
    - `--project /` has no name, so everything was searched as if no project had been given.
    - 50 matches in a file of 10,000 lines took 1.75 s, as the file was read again for each; now 0.14 s.
    - The command's connection didn't know the vector type, so its searches failed.
    - A heading that was found was shown as under the section before it: "## Go" under "Python".
    - `since` and `until` with a time zone kept the local day, although days are in UTC, so sessions were missed.
    - From T49: a line under "## Go" and "### Tests" was shown as under "Tests" only, in recall too. Now `Go > Tests`.
    - From before: `remfold ... | head` ended in a "Broken pipe" error if `head` had read enough.
  - A narrowed search was compared with sorting every message by hand, on five days of a project among 30,000 messages: the same 20 each time.
  - Known limits:
    - Repositories whose folders have the same name are one project, as in `projects/`.
    - Without git, a project is the very folder a session ran in, not those below it.
    - Days are in UTC, so late or early hours can be on the day next to yours.

**Stretch (after v0.1):** task-based benchmark (20–30 tasks), web inspector, TypeScript client, shared org memory.

## Gaps found in the original plan

- **Embedding dimension:** `vector(1536)` is hard-coded, but the embedding model is meant to be swappable. Make the dimension a setting the migrations use (T2/T3).
- **MCP alone can't log steps or inject `memory.md`:** an MCP server only answers tool calls. T13 adds Claude Code hooks or an MCP resource to fill that gap.
- **Missing from the weekly lists:** the Claude Agent SDK adapter, `remfold rollback` and `remfold export` (now in T15 and T21).
- **D-tools setup:** during ingestion an agent must call the memory tools so derived memory is written online (T24).
- **Settled (T27):** hosted Mistral Small 4 for chat, local nomic-embed-text for embeddings. Was: which benchmark LLM and embedding model to use. Development now defaults to local Ollama (gemma4 and nomic-embed-text, 768 dimensions), which costs nothing but runs on CPU here. Before the benchmark, decide whether to stay local or use a hosted model as well, since a hosted model makes the Mem0 comparison and published results easier to reproduce. Changing the embedding model later needs a new database.
- **Fixed after week 4: dreaming missed new facts batched with known ones.** With Mistral Small 4, a session stating a team decision ("report p99 instead of p95") was extracted 4 times in 4 on its own, and 0 times in 4 when batched with an earlier session whose content was already in memory. A rewritten extract prompt (judge each fact on its own) still got 0 in 4, so the fix is structural: `session_batches` gives each session its own extract call, and each call sees the findings of the calls before it as "found earlier in this dream, not saved yet", so a fact isn't added twice. Nothing is written until every call succeeds, as before. End to end, the two-session case went from 1 in 4 to 3 in 4; the remaining miss picked the other topic of the same session. Benchmark impact in T27's notes: more memory kept, accuracy changes within the noise.
- **Fixed in 0.1.2: the Dec 18 bug review.** A read of all of `src/` found six bugs the suite did not cover, each reproduced first and now guarded in `tests/test_regressions.py`:
  - A consolidate merge wrote the proposed text with no check, so a fact the model left out was lost. Merge now keeps every source entry the way split does (added back verbatim, and the reason says how many). A stale fact has to go through an explicit update or delete.
  - Write rules v4: an entry was skipped as known when its text appeared anywhere in the file ("Deadline is May 1" next to "Deadline is May 12"). Entries are now compared whole.
  - Write rules v4: a `replaces` that matched part of a line became an update and left the rest of the line behind ("Uses Go 1.22.12 for scripts"). It must now be a whole line; the list marker may be left out.
  - The Claude Code session-end hook recorded `transcript_lines` before appending steps one by one, so a hook killed part-way lost the rest of the session for good. It now logs the episode in one transaction (`EpisodeStore.log_episode`). NUL characters in steps become U+FFFD rather than failing the insert.
  - A non-LLM error in the consolidate pass left the run `running`, which also blocked its rollback. It is now finished as failed.
  - Rollback took a path the dream itself freed and reused (merge source, then add) for a re-creation after the dream and asked for `--force`.
  - Also: `dream()` gave its lock connection back to the pool with autocommit off. It now restores the connection's setting.
  - Not fixed, needs a decision: one session that always makes the extract call fail blocks every later dream in its namespace, since each dream retries the same oldest sessions. (Fixed on Dec 22, below.)
- **Also fixed in 0.1.2: the Dec 22 bug review.** A second read of `src/`, each bug reproduced by a failing test first (`tests/test_regressions.py`, `tests/test_chunking.py`, `tests/test_dream_cli.py`): Released on Dec 22.
  - Findings became operations against the memory read before the model calls. If an agent changed the line meanwhile, the correction was rejected while its session was still marked dreamed. They are now worked out inside the write transaction.
  - Consolidate could delete a whole file that had changed since the model saw it, or that was only listed by summary. Such a delete is now rejected.
  - Split and merge missed some lost entries: only a-z and 0-9 counted as words, and a changed number passed as a rewording. Words of any script now count, and every number must survive. Entries are added back with their line breaks (a code block used to be squashed onto one line).
  - A session the model gives no usable reply for is skipped, stays undreamed and is named in the run's `error`; the others go through. An outage, or no session getting through, still fails the dream. The skipped session is tried again by every dream.
  - The session-end hook split transcript lines at U+2028 and similar characters, losing the message, and half an emoji made the whole session fail to store every time.
  - A session that went on after the worker closed it for being idle logged nothing more. It now continues in a follow-on episode (`continues` in its metadata).
  - One step that could not be embedded, alone in the queue, kept memory files from being embedded.
  - Chunking took a one-line "```code```" for a fence that never closes, and closed a long fence at a shorter one inside it.
  - Rollback asked for `--force` when the path of a file the dream had both created and removed was used again later.
  - Structured tool results were logged with `\u` escapes, which search could not match.
  - `remfold hook` exits 0 on invalid settings too, `remfold worker --once` exits 1 if a dream failed, and `~` works in `REMFOLD_CACHE_DIR`.
  - Not fixed: the embedding worker holds row locks while it waits for the model, so a slow model can delay writes to the same memory files.
