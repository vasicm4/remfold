<p align="center">
  <img src="docs/banner.svg" alt="Remfold: agent memory that dreams" width="654">
</p>

# Remfold

Open-source memory for AI agents, inspired by the published MemCurrent design.

Remfold keeps two kinds of memory for each user or agent profile (a *namespace*):

- **Episodic:** an append-only log of every session, searchable by meaning and by keyword.
- **Derived:** a small tree of markdown files (`people/caroline.md`, `preferences/coding.md`) with an index, `memory.md`, that goes into every session prompt.

The agent reads and writes derived memory through five tools. An offline **dreaming** job then folds finished sessions into the files: it extracts what matters, applies it as versioned edits with reasons, and consolidates by splitting, merging and resolving contradictions. Every change can be inspected and rolled back.

It runs on Python and Postgres with pgvector. Agents connect through an MCP server (Claude Code and any MCP client) or a Python SDK with adapters for LangGraph, the OpenAI Agents SDK and the Claude Agent SDK. Models go through LiteLLM; the defaults are local Ollama models.

> Remfold is an independent project. It is not affiliated with Databricks and is not MemCurrent; it follows the design Databricks published.

<p align="center">
  <img src="docs/demo.gif" alt="Session 1 mentions a team decision in passing; `remfold dream` writes it to memory; session 2, a new process, answers from memory" width="900">
</p>

## Quickstart (from a clone)

You need Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker and [Ollama](https://ollama.com)
(or an API key for a hosted model; see below).

```bash
git clone https://github.com/vasicm4/remfold && cd remfold
uv sync --all-extras                                  # the library, its adapters and the examples
docker compose up -d --wait                           # Postgres 16 + pgvector on localhost:5432
ollama pull gemma4 && ollama pull nomic-embed-text    # the default local models (~10 GB)
uv run remfold init                                   # create the tables

# Session 1 states a rule; session 2 is a fresh process that only has memory to go on.
uv run python examples/langgraph_agent.py "Never write scripts in /tmp; use ./scratch. Remember that."
uv run python examples/langgraph_agent.py "Write a log cleanup script. Where will you save it?"

uv run remfold dream      # fold the two sessions into the memory files
uv run remfold inspect    # files, sessions waiting, recent dreams
```

### Without a GPU: a hosted model for chat

Local gemma4 is a 10 GB download and takes about a minute per step on a CPU. With a hosted
chat model, only the embedding model runs in Ollama (274 MB). The benchmark results below
used Mistral Small 4; the whole quickstart costs a fraction of a cent.

```bash
git clone https://github.com/vasicm4/remfold && cd remfold
uv sync --all-extras
docker compose up -d --wait
ollama pull nomic-embed-text                          # embeddings stay local
cat > .env <<'EOF'
MISTRAL_API_KEY=your-key-here
REMFOLD_LLM_MODEL=mistral/mistral-small-2603
REMFOLD_DREAM_MODEL=mistral/mistral-small-2603
EOF
uv run remfold init

# The OpenAI Agents SDK example takes any LiteLLM model; the LangGraph one is Ollama-only.
uv run python examples/openai_agents_agent.py "Never write scripts in /tmp; use ./scratch. Remember that."
uv run python examples/openai_agents_agent.py "Write a log cleanup script. Where will you save it?"
uv run remfold dream && uv run remfold inspect
```

Any [LiteLLM](https://docs.litellm.ai/docs/providers) chat model works the same way: set its
API key (any `NAME_API_KEY` line in `.env` is passed on) and the two model names. To move
embeddings to a hosted model too, set `REMFOLD_EMBEDDING_MODEL` and `REMFOLD_EMBEDDING_DIM`
on a new database, for example `openai/text-embedding-3-small` and 1536. Every setting is
listed in [`.env.example`](.env.example).

## How it works

```mermaid
flowchart LR
    subgraph Agents
        CC["Claude Code<br/>(MCP + hooks)"]
        SDK["LangGraph · OpenAI Agents ·<br/>Claude Agent SDK"]
    end
    subgraph Remfold
        T["5 memory tools<br/>search · fetch · add · update · delete"]
        P["session plugin<br/>memory.md in the prompt · step logger"]
        D["dreamer<br/>extract → apply → consolidate"]
        W["after a session,<br/>or worker every 6h"]
    end
    subgraph Postgres["Postgres + pgvector"]
        E[("episodes · steps")]
        F[("memory_files · file_versions<br/>memory_chunks · memory.md")]
        R[("dream_runs")]
    end
    CC --> T
    SDK --> T
    CC --> P
    SDK --> P
    P -->|log sessions| E
    P -->|read index| F
    T -->|hybrid search| E
    T <-->|read · write| F
    W --> D
    D -->|new sessions| E
    D -->|versioned edits with reasons| F
    D --> R
```

- **During a session**, the plugin puts the instructions, the `memory.md` index and short files into the system prompt, and logs every step as an episode. The agent saves and corrects memory with the tools as it works.
- **Search** is hybrid: pgvector cosine similarity and Postgres full-text rank, merged with reciprocal rank fusion, over session steps, memory file lines, or both.
- **Dreaming** (after a session, on a schedule, or `remfold dream`) reads the sessions not yet dreamed together with the current memory. It writes findings as edits through a validator, in one transaction, then consolidates the files. A failed dream leaves its sessions for the next one.
- **Every write** is a new file version with who made it (`agent`, `dream` or `user`) and why. `remfold rollback --dream <id>` undoes a dream.

## Results

An ablation on a [LoCoMo](https://github.com/snap-research/locomo) subset: 2 conversations
(38 sessions), 30 questions each, 3 repeats per setup. Every setup uses Mistral Small 4
(`mistral-small-2603`) to answer, judge, and write memory, with local `nomic-embed-text`
embeddings. Mem0 runs on the same models.

| Setup | What the answerer sees | Accuracy | 95% CI | Temporal | Tokens in / question |
|---|---|---|---|---|---|
| Floor | nothing | 16.7 ± 1.7% | 8–26 | 6% | 107 |
| D-dream | memory files written by dreaming only | 61.7 ± 7.3% | 52–71 | 78% | 2,114 |
| E | episodic search (top 10 past steps) | 62.2 ± 2.5% | 49–73 | 49% | 721 |
| D-both | memory files from the tools and dreaming | 63.9 ± 6.7% | 54–73 | 84% | 920 |
| Mem0 | Mem0's top 10 memories | 68.3 ± 4.4% | 59–78 | 67% | 543 |
| D-tools | memory files written by the agent's tools only | 69.4 ± 1.0% | 59–79 | 90% | 874 |
| Ceiling | the whole conversation | 69.4 ± 1.0% | 58–80 | 53% | 15,206 |
| **Remfold** | memory files (tools + dreaming) + episodic search | **77.8 ± 5.1%** | 68–86 | 88% | 1,541 |

- The full system scores highest, with a tenth of the Ceiling's input tokens. With only
  60 questions the intervals overlap, so read it as a direction, not a settled result. On
  the one conversation never used for tuning, it ties the Ceiling (75.6%).
- Memory files fix time questions. They store absolute dates, and setups with them get
  78–90% of temporal questions right, against about 50% when the answerer reads raw sessions.
- Dreaming alone keeps less than online tools: about 11k characters per conversation against
  19k, and it doesn't beat plain episodic search. Databricks reported dreaming ahead of tools
  for MemCurrent.
- Writing memory costs about 16.5k LLM tokens per session for Remfold, and 24k for Mem0.

On 30 [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) questions (about 48 sessions
each), episodic search scores 64.4 ± 1.9% and the Ceiling 43.3%, after cutting each history to
fit the provider's token limits. The memory-file setups were not run there.

Full tables, with per-category accuracy and ingest cost, are in [`bench/results/`](bench/results/).
How the setups were built, and what differs from MemCurrent, is in the
[write-up](docs/writeup.md). To reproduce: `make ablation BENCH=locomo` (see [Benchmarks](#benchmarks)).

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

Start Postgres (`docker compose up -d --wait`), then connect Claude Code:

```bash
remfold setup claude-code               # --dry-run first shows what it would change
remfold doctor                          # checks the database, the models, the server and the hooks
```

Without an install, `uvx remfold setup claude-code` works too. Setup creates the tables, adds the
MCP server, and adds three hooks to `~/.claude/settings.json`, keeping everything else in it and a
backup. It can be run again, for example after moving the clone. `--namespace` picks whose memory
to use, `--scope local` connects only the current folder, and `--remove` disconnects again. A hook
of yours that does more than call Remfold is left as it is.

Claude Code starts the hooks from whatever project you are in, where Remfold's own `.env` is not
found. So setup also saves the settings that are not defaults (never API keys) in
`~/.config/remfold/.env`. Every command reads that file; a `.env` in the current folder and
environment variables win over it.

To do it by hand, add the server and the hooks in
[`examples/claude_code/settings.json`](examples/claude_code/settings.json):

```bash
claude mcp add remfold -e REMFOLD_NAMESPACE=$USER -- uvx remfold mcp
```

That gives the agent five tools: `search_memory`, `fetch_memory`,
`add_memory`, `update_memory` and `delete_memory`. It also gives a
`memory://index` resource and a `memory` prompt. `remfold mcp --transport http`
serves the same over streamable HTTP on `127.0.0.1:8765/mcp`.

An MCP server only answers tool calls. The hooks do the rest:

- `remfold hook session-start` adds the usage instructions, the `memory.md`
  index and short files to the session's context: your preferences, and those
  of [the project](#memory-of-one-project) you are in.
- `remfold hook user-prompt` adds what memory files and earlier sessions say about
  the prompt you just wrote. See [Automatic recall](#automatic-recall).
- `remfold hook session-end` logs the transcript as an episode. A resumed
  session only logs its new lines.

To start with what you have already worked on, log the sessions from before Remfold:

```bash
remfold backfill                        # what it would log: sessions, dates, folders
remfold backfill --yes                  # log them; `remfold dream` folds them into memory
remfold backfill --project . --since 2026-11-01
```

It reads Claude Code's own transcripts (`~/.claude/projects`), keeps the dates sessions really
happened on, and skips what is logged already, so it is safe to run again. Once the memory has
dreamed, sessions older than those it dreamed are only added to search: dreaming them now could
replace a newer fact with an outdated one. `--dream-old` dreams them anyway; decide before `--yes`,
since what is logged already is skipped from then on.

Hooks never block Claude Code: if the database is down they print a warning
and exit 0.

### Automatic recall

Before the agent answers a prompt, Remfold searches memory for it and adds up to five lines of
memory files and up to five messages of earlier sessions, with their dates, if they are close enough.
Many prompts get nothing. If you set Remfold
up before this existed, run `remfold setup claude-code` again to get the hook.

- A session starts with the short memory files, as many as fit in 2,000 characters. Lines are
  recalled from the others, so that the agent does not have to think of looking there. A line comes
  with the section it is in.
- Of earlier sessions, only what you and the agent wrote is recalled, not tool output. Nothing is
  added twice in a session (until it is compacted). Very short prompts are not searched for.
- It delays each prompt by about half a second to a second. With the database or the embedding
  model down, the prompt goes through without it.
- The prompt is sent to your embedding model, with secrets masked. That is local with the defaults.
- The project you are in comes first. Messages from other projects are only added if this one has
  nothing, and say which project they are from. A project is a git repository with its worktrees,
  or without git, a folder and those below it. `REMFOLD_RECALL_OTHER_PROJECTS=false` leaves the
  others out altogether. Lines of [other projects' files](#memory-of-one-project) are never added.
- What counts as close enough depends on the embedding model. It is built in for
  `nomic-embed-text` (0.65) and `mistral-embed` (0.74); with any other model nothing is recalled
  until you run `remfold calibrate --save` or set `REMFOLD_RECALL_MIN_SIMILARITY` (a cosine
  similarity). Raise it if what is added is off the point, lower it if too little is.
- Lines have a cutoff of their own, `REMFOLD_RECALL_LINES_MIN_SIMILARITY`: 0.62 for
  `nomic-embed-text`, 0.74 for `mistral-embed`, and for any other model that of messages.
- `REMFOLD_RECALL_STEPS` is the most messages to add (default 5, at most 12); 0 turns recall off.
  `REMFOLD_RECALL_LINES` is the same for lines. To get only lines, set the first to 0 and this one
  to 5.

`remfold calibrate` measures the cutoff for messages on your own memory:

```bash
remfold calibrate                       # shows what the current and the measured cutoff let through
remfold calibrate --save                # and uses the measured one
```

It replays 60 of your earlier prompts, and has the dream model judge which of the messages found
for them help. That sends the prompts and messages to the dream model, as dreaming does, and the
prompts to the embedding model. It takes about 12 calls, and at least 20 earlier prompts.

The cutoff suits prompts like the ones replayed: if yours are mostly long, short questions will find
less. Measure again after changing the embedding model, since the saved cutoff applies to any.

## Use it from Codex and other harnesses

```bash
remfold setup codex                     # --dry-run, --namespace and --remove work here too
```

This adds the MCP server and four hooks to Codex. **Then start `codex`, enter `/hooks` and trust
them:** until you do, Codex skips them without saying so. With the same namespace, Codex and Claude
Code share one memory, so either recalls what you told the other.

Many harnesses have taken over Claude Code's hooks, so the same four commands work in them. The
MCP server (`remfold mcp`) works in any MCP client.

| Harness | How to connect it | Logged | Checked |
|---|---|---|---|
| Claude Code | `remfold setup claude-code` | everything | with the real CLI |
| Codex | `remfold setup codex` | prompts and replies | with the real CLI (0.180), against a stand-in for the model |
| Qwen Code | [`qwen.json`](examples/hooks/qwen.json) into `~/.qwen/settings.json` | prompts, and replies if its `Stop` event has them | not run, from its docs |
| Gemini CLI | [`gemini.json`](examples/hooks/gemini.json) into its `settings.json` | prompts and replies | not run, from its docs |
| Factory Droid | [`droid.json`](examples/hooks/droid.json) as `~/.factory/hooks.json` | prompts only | not run, from its docs |
| GitHub Copilot CLI | MCP server only: its prompt hook can't add anything | nothing | |

For a harness that is not here, run these as its hooks, with the hook's JSON on stdin. `--source` is
any name you give it; it turns on logging turn by turn, since only Claude Code's transcript can be
read.

| When | Command | Reads | Prints |
|---|---|---|---|
| a session starts | `remfold hook session-start --source=NAME` | | the memory prompt |
| before a prompt | `remfold hook user-prompt --source=NAME` | `session_id`, `prompt`, `cwd` | what is recalled |
| after a reply | `remfold hook turn-end --source=NAME` | `session_id`, `last_assistant_message` or `prompt_response` | |
| a session ends | `remfold hook session-end --source=NAME` | `session_id` | |

They print `{"hookSpecificOutput": {"hookEventName": ..., "additionalContext": ...}}`. The start of a
session may add a `"systemMessage"`, which is for the user: what dreams changed. If yours wants
plain text, `remfold recall "the prompt"` prints just that, or nothing. Tool calls are not logged
this way. A session whose end is never reported is closed when it is idle, by the next
[automatic dream](#automatic-dreaming) or `remfold worker`.

In your own agent, a session of any adapter can recall too:

```python
context = await session.recall(text)  # "" if nothing is close enough
messages = [("system", context)] if context else []
result = await agent.ainvoke({"messages": [*messages, ("user", text)]})
```

Log the prompt without that context, or it is recalled again as if it had been said.

If your agent works in a repository, pass its folder as `session(metadata={"cwd": folder})`, to use
the [memory of that project](#memory-of-one-project).

## Dreaming

Dreaming folds finished sessions into the memory files, offline. A dream has three passes:

1. **Extract:** the dream model reads the new sessions and the current memory, and lists what is worth keeping and where.
2. **Apply:** the findings are written as new file versions, each with a reason.
3. **Consolidate:** splits, merges, and resolves contradictions and duplicates across files.

Every change is checked before it is written and is versioned, so a bad dream can be undone.

```bash
remfold dream                       # dream now, for REMFOLD_NAMESPACE (or --namespace, --all)
remfold worker                      # dream every REMFOLD_DREAM_INTERVAL_HOURS (default 6)
remfold dream --auto                # dream if one is due, as the hooks do
remfold inspect                     # files, sessions waiting, recent dreams
remfold inspect projects/falcon.md  # a file and its history: who changed what, and why
remfold inspect --dream <id>        # what a dream did, including the changes it refused
remfold rollback --dream <id>       # undo it (--redream to dream its sessions again)
remfold export --out ./memory       # the memory as plain markdown files
```

### Automatic dreaming

After `remfold setup`, Claude Code and Codex start a dream by themselves when a session ends, or
when one starts and an earlier one never reported its end. It runs in the background, so nothing
waits for it.

- There is at most one every `REMFOLD_DREAM_INTERVAL_HOURS` (default 6), counting those you start
  and those that failed, and it takes at most 20 sessions. After a large `remfold backfill`, the
  rest follows bit by bit, or at once with `remfold dream`, which takes 50 at a time.
- **It sends your sessions to the dream model without asking each time.** Setup names the model.
  With a hosted one, that costs money. `REMFOLD_AUTO_DREAM=false` in `~/.config/remfold/.env` turns
  it off, and `REMFOLD_AUTO_DREAM=false remfold setup claude-code` never turns it on.
- With `REMFOLD_DREAM_REVIEW=true`, it only proposes its changes, and the next one waits until you
  have run `remfold review`.
- Only your own settings file and the environment count for it, not a project's `.env`: a cloned
  repository could name its own server there. A project with a database of its own is not dreamed
  automatically.
- The next session you start tells you what the dreams that ended before it did, once: which memory
  files changed, whether text in them was replaced, and the commands to look at each dream or undo it.
  It also says if the last one failed, could not read a session, or waits for your approval. Only you
  see it, not the model. `REMFOLD_DREAM_NOTICE=false` turns it off.
- `remfold inspect` lists the dreams, and `remfold doctor` says if they fail or don't run.

If you set Remfold up before 0.1.7, run `remfold setup claude-code` again to turn it on. You don't
need `remfold worker` as well, unless your sessions come from the SDK.

### Memory of one project

What holds in one project only is kept in a file of its own, `projects/<name>.md`, and in the folder
`projects/<name>/`. A project is a git repository, named after its folder; sessions elsewhere work
as before.

- A dream knows which project each session ran in. "Use pnpm" goes in that project's file, "keep
  your answers short" or "in all my projects, ..." in `preferences/`.
- Projects don't touch each other: a session is dreamed without the text of other projects' files,
  unless you name the project in it, and each project's files are consolidated on their own.
- A session starts with your preferences and the files of its own project. Other projects' files are
  only listed, as not applying there. The agent is told where to save what holds only here.
- "This repository has 2 spaces" is an exception for that project. Before a dream changes one of your
  preferences because of a session in a project, it asks the model again whether you meant everywhere.

Telling the two apart is up to the dream model, which now and then gets it wrong. To move an entry,
`remfold edit` both files. Rules that earlier versions put in `preferences/` stay there until you
do. Two repositories with the same folder name share a file.

### Review a dream before it changes memory

```bash
remfold dream --review              # dream, but only propose the changes, as a diff
remfold review                      # show the proposal again
remfold review --approve            # write exactly what was shown, with no model call
remfold review --discard            # drop it (--redream to dream its sessions again)
```

`REMFOLD_DREAM_REVIEW=true` makes every dream wait like this, automatic ones too. One proposal waits
at a time, and no other dream runs in that memory until it is settled. If a file it touches changes
in the meantime, it can't be approved any more: discard it with `--redream` and dream again. The
commands printed under a proposal name it with `--dream <id>`, so they never settle a later one. From
Python: `memory.dream(ns, review=True)`, `memory.review(ns)`, `memory.approve_dream(ns)` and
`memory.discard_dream(ns)`.

The worker also closes sessions idle for `REMFOLD_EPISODE_IDLE_HOURS` (default 12), so a crashed agent's session still gets dreamed. From Python, call `await memory.dream("alice")`.

## Search memory yourself

```bash
remfold search which cache do we use                   # memory files and past sessions
remfold search deploys --project .                     # only the project you are in, or a name
remfold search cache --since 2026-12-14 --until 2026-12-20
remfold search deploys --files                         # or --sessions; -k 20 for more matches
remfold inspect --session <id>                         # all of a session that it found
```

Your agent has the same filters in `search_memory`, so it can look up "what did we decide about the
cache last week".

- `--project` finds the sessions run in a repository and [its own memory files](#memory-of-one-project).
  Repositories whose folders have the same name count as one.
- `--since` and `--until` include the day you give, in UTC, like the dates in the results. Lines of
  memory files have no dates, so with either only sessions are searched.
- With the embedding model down, it searches by keyword and says so.

## Change memory by hand

```bash
remfold edit preferences/coding.md      # in $EDITOR; a path that is not there yet makes a new file
remfold edit old/notes.md --delete      # remove a file
remfold import ./memory                 # what it would import from a folder of markdown files
remfold import ./memory --yes           # import them
remfold import CLAUDE.md --to preferences/coding.md --yes
```

Each change is a version by `user` in the file's history (`remfold inspect <path>`), with the
`--reason` you give. If an agent or a dream changes the file while you edit it, nothing is
overwritten: `edit` says so, and where it kept your text.

`import` is the way back from `export`, and a start from notes you already have. A folder's files
keep their paths (`--to` puts them in a folder of memory). Files that memory has with another text
are left alone unless you add `--replace`, and files that only memory has are never touched.
Secrets in what you import are not masked, but you are warned about those it recognises.

## Forgetting

`delete_memory` changes the current files only: the text stays in past sessions, which search
still returns, and in the file history, which a rollback restores. To erase something for good:

```bash
remfold forget --text "12 Elm Street"   # replaced by [forgotten] wherever it is stored
remfold forget --session <id>           # one session's steps and summary
remfold forget --secrets                # mask API keys and passwords logged so far (see below)
remfold forget --all                    # everything in the namespace
```

Each command only shows what would go; add `--yes` to erase. **There is no undo.** From Python,
call `await memory.forget("alice", text="12 Elm Street", dry_run=False)`. It is not one of the
agent's tools, because the tool call would itself be logged with the text in it.

What to know before relying on it:

- `--text` matches literally, in any letter case. It does not find a paraphrase, so check with
  `remfold inspect` and run it again for other wordings. If a file's *path* contains the text, it
  is reported, not renamed.
- `--session` leaves the facts that dreams took from the session. It lists those dreams and the
  files they changed. A dream still waiting for review that read the session is discarded.
- `--text` and `--secrets` also change a dream waiting for review. If approving it could still
  write the text, it is discarded, and the next dream reads its sessions again without the text.
- A Claude Code session is logged when it ends, so forget after it ends. After `--all`, resuming
  an old session logs its whole transcript again, and so does `remfold backfill`. A backfill also
  logs transcripts it has not logged before, whatever was forgotten with `--text` in the meantime.
- `--text` and `--secrets` also clean this machine's cache of model replies (`REMFOLD_CACHE_DIR`).
  `--session` and `--all` can't tell whose a cached reply is, so they leave it and print where it is.
- Database backups, exported files, Claude Code's own transcripts and your model provider's logs
  are out of reach. Postgres reuses the old rows' disk space after its next vacuum.

## Secrets

Everything an agent does is logged, so a tool that prints a `.env` file would put its keys in the
database, in search results and in the dream model's prompt. Remfold masks secrets before a step is
stored: `MISTRAL_API_KEY=[redacted]`. It recognises common key formats (OpenAI, Anthropic, GitHub,
AWS and others), private keys, passwords in URLs, and values given to names such as `DB_PASSWORD`
or `"api_key"`.

- It goes by shape, so it is a safety net, not a guarantee. A password in a plain sentence, or in
  an unusual format, is stored as it is; erase it with `remfold forget --text`.
- Sessions logged by 0.1.4 or earlier were not masked. `remfold forget --secrets` shows what kinds of
  secret they hold, and with `--yes` masks them.
- What an agent saves on purpose with `add_memory` is not masked.
- To turn it off, set `REMFOLD_REDACT_SECRETS=false`.

## Updates

After a command you run in a terminal, Remfold tells you if a newer version is on PyPI. It asks
PyPI at most once a day, in the background, and sends nothing about you or your memory. The MCP
server, the hooks and anything without a terminal never ask. To turn it off, set
`REMFOLD_UPDATE_CHECK=false`; it is also off when the cache is (`REMFOLD_CACHE_DIR=`).

## Benchmarks

```bash
uv sync --group bench                      # also installs Mem0, for the baseline
make ablation BENCH=locomo                 # every setup, 3 repeats, then the table
uv run python -m bench run locomo --setup none,episodic --conversations 1 --questions 20
uv run python -m bench run longmemeval --setup episodic --conversations 12
uv run python -m bench report locomo       # the table for the latest run group
```

The results above used Mistral Small 4 for chat: put `MISTRAL_API_KEY`,
`REMFOLD_LLM_MODEL=mistral/mistral-small-2603` and `REMFOLD_DREAM_MODEL=mistral/mistral-small-2603`
in `.env` (see [`.env.example`](.env.example)) and keep the local embeddings. The run made
11.7M input tokens of calls, most of them hitting Mistral's prompt cache. On the local Ollama
defaults the same run takes many hours on a CPU. For a provider with a tokens-per-minute limit,
`--full-context-chars` caps what the `full` setup sends.

Setups: `none` (no memory), `full` (the whole conversation in context), `episodic`,
`tools` (memory files written online by an agent with the memory tools), `dream`
(files written only by dreaming), `remfold` (tools and dreaming; reported as `both`,
the files alone, and `remfold`, the files plus episodic search) and `mem0` (Mem0 on
the same models). See [`bench/setups.py`](bench/setups.py).

Datasets are downloaded on first use into `bench/data/` and checked against pinned
checksums: [LoCoMo](https://github.com/snap-research/locomo) (CC BY-NC 4.0, so it is not
part of this repository) and the cleaned
[LongMemEval](https://github.com/xiaowu0162/LongMemEval) S split (MIT). Each LongMemEval
question is graded with that benchmark's own judge prompt for its question type.
Results are written as JSON to `bench/results/raw/`, with the models, prompt hashes,
question subset and ingest costs. Calls at temperature 0 are cached in
`~/.cache/remfold/`; each repeat after the first gets its own cache, so it makes fresh calls.

## Development

```bash
uv sync --all-extras --group bench
cp .env.example .env          # settings; every one is also a REMFOLD_* env var
docker compose up -d --wait
make lint
make test                     # starts its own pgvector container (needs Docker)
uv run pytest -m live         # also calls the real models (needs Ollama running)
```

To run the tests against an existing server instead, set
`REMFOLD_TEST_DATABASE_URL` (the user needs rights to create databases).
Progress and design notes for every task are in [TASKS.md](TASKS.md).

## Licence

Apache-2.0. Inspired by the published MemCurrent design; see [the write-up](docs/writeup.md)
for how Remfold follows it and where it differs.
