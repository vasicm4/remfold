# Remfold: rebuilding agent memory with dreaming, in the open

*Draft, December 2026.*

Agents forget. Each session starts from nothing, so a user re-explains that
scripts never go in `/tmp`, that the team now reports p99 instead of p95, that
project Atlas split into two. In October, Databricks published the design of
MemCurrent, the memory behind its Genie agents, and in December Michael
Bendersky walked through it on a whiteboard. Remfold is an open-source
implementation of that published design: Python, Postgres and pgvector, an
MCP server and a small SDK, in four weeks. This write-up covers how it is
built, what the benchmarks say, and where the numbers differ from the ones
Databricks reported.

Remfold is independent work. It is not affiliated with Databricks, and it is
"inspired by the published MemCurrent design", not MemCurrent.

## The design in one paragraph

An agent gets two memory stores. **Episodic** memory is an append-only diary
of every session. **Derived** memory is a small tree of markdown files
(preferences, projects, people, workflows) with an index, `memory.md`, that is
loaded into every session prompt. During a session the agent searches both
stores and saves explicit instructions with tools. Offline, a **dreaming** job
reads the sessions it has not seen and edits the files with atomic
operations: add, update, delete, split and merge. Databricks' ablation on its
internal Genie benchmark (114 cases) gave no memory 22.3%, episodic only
35.8%, derived only 66.1%, both 68.4%, and gold memories 78.6%. Dreaming alone
(63.5%) beat online tools alone (53.9%). On public benchmarks it reported
88.1% on average, about the same as full context (87.8%), with roughly 12×
fewer input tokens.

## How Remfold is built

**One database.** Everything is in Postgres: `episodes` and `steps` for the
diary; `memory_files`, `file_versions` and `memory_chunks` for derived memory;
`dream_runs` for the dreams. Search is hybrid: pgvector cosine similarity and
Postgres full-text rank, fused with reciprocal rank fusion. Episodic rows can't
be updated, deleted or truncated (triggers enforce it). Every namespace (one
user or agent profile) is isolated in every query, and the tools are bound to
a namespace when they are created, so the model can never name another one.

**Files with history.** A write to a memory file is a transaction that bumps
the version, records who made it (`agent`, `dream` or `user`) and why, and
rebuilds that file's chunks and the `memory.md` index. Nothing is lost: a
deleted file keeps its history, and `remfold rollback --dream <id>` restores
everything one dream touched. Because the index changes only when a path or a
summary does, prompt caches stay warm between sessions.

**Five tools, two ways in.** `search_memory`, `fetch_memory`, `add_memory`,
`update_memory` and `delete_memory` have one Pydantic schema each, shared by
the MCP server and the SDK adapters (LangGraph, OpenAI Agents SDK, Claude Agent
SDK). An MCP server can only answer tool calls; it can't log a session or put
the index in the prompt. So for Claude Code, Remfold adds three hooks:
`SessionStart` injects the memory prompt, `UserPromptSubmit` adds what earlier
sessions said about a prompt, and `SessionEnd` logs the transcript as an
episode.

**Dreaming in three passes.**

1. *Extract.* One structured LLM call per batch of new sessions, with the
   current memory files in view, returns findings: a statement, a target file,
   and, for a correction, the exact line it replaces.
2. *Apply.* Findings become operations in code, with no second LLM call: a
   correction whose old line occurs exactly once becomes an update, and
   everything else is an add. This pass can't invent text and costs nothing.
3. *Consolidate.* One call sees every file and the changes just made, and
   proposes split, merge, update or delete operations.

Every operation goes through a validator in one transaction, each in its own
savepoint. A bad operation is rolled back alone and logged with its error. A
split is refused if it would lose an entry, and a failed dream leaves its
sessions for the next one.

## What building it taught us

Most of the work went into making a small local model (gemma4, 8B, 4-bit, on
a CPU) produce operations the validator accepts. A few findings that
generalise:

- **Don't let the model quote large blocks.** The extract pass used the
  "replaces" field to quote several entries at once, and collapsed three facts
  into one sentence. Limiting `replaces` to one line, and letting consolidation
  restructure under the validator, fixed it.
- **Validate meaning, not wording, for restructuring.** A real split renames
  things ("Atlas" becomes "Atlas Ingest"). An exact-match check refused every
  live split. Remfold now compares content words with stopwords dropped, and
  appends any entry the parts still miss to the closest part. A split can't
  lose a fact; at worst it repeats a line.
- **Worked examples beat abstract instructions.** consolidate_v1 ("split files
  that cover several topics") restructured nothing. v2 checks in a fixed order
  (split, merge, contradiction, duplicate) with two worked examples on
  different names than the tests, and both scripted restructurings happened.
- **Saved rules must read as standing instructions.** With the first session
  prompt, the agent saved "never write scripts to /tmp" and still wrote to
  `./scripts/`. Framing memory as standing instructions from the user, and
  inlining short files under the index, took rule-following from 1 of 4 tasks
  to 3 of 4.
- **Dated, specific, per-person facts.** On LoCoMo, the first dreams wrote
  general, undated statements ("Caroline values family") and scored below
  episodic search. Asking for one specific fact per finding, an absolute date
  on every event, and one file per person took the subset from 10% to 46.7%.

## Evaluation

Remfold ships a benchmark harness (`bench/`) that runs the same ablation as
Databricks on public data. Each setup ingests a conversation session by
session, as dated episodes, then answers questions. An LLM judge grades each
answer.

- **Floor:** no memory.
- **Ceiling:** the whole conversation in the prompt.
- **E:** episodic search only, the top 10 past steps with their dates.
- **D-tools:** memory files written online. After each session an agent with
  the five memory tools saves what is worth keeping.
- **D-dream:** memory files written only by dreaming, every 3 sessions.
- **D-both:** files from both the tools and dreaming.
- **Remfold:** D-both's files plus episodic search, the full system.
- **Mem0:** [Mem0](https://github.com/mem0ai/mem0) 2.2 with its LLM and
  embedder pointed at the same models, adding 10 turns at a time and
  retrieving its top 10 memories, with telemetry off.

Development ran on gemma4 on a CPU, where the ablation would have taken about
15 hours. The published runs therefore use Mistral Small 4
(`mistral-small-2603`) for every LLM call: answering, judging, the tool agent,
dreaming and Mem0. Embeddings stay local (`nomic-embed-text`). Everything,
including 3 repeats of each setup, took 11.7M input tokens and about two
hours of wall-clock time, and cost well under list price, because most input hit Mistral's
prompt cache.

**LoCoMo.** Two conversations (conv-26 and conv-30, 38 sessions), 30 questions
each, 3 repeats with fresh LLM calls per repeat:

| Setup | Accuracy | 95% CI | Temporal | Tokens in / question | Ingest tokens / session |
|---|---|---|---|---|---|
| Floor | 16.7 ± 1.7% | 8–26 | 6% | 107 | – |
| D-dream | 61.7 ± 7.3% | 52–71 | 78% | 2,114 | 5,443 |
| E | 62.2 ± 2.5% | 49–73 | 49% | 721 | 0 |
| D-both | 63.9 ± 6.7% | 54–73 | 84% | 920 | 16,486 |
| Mem0 | 68.3 ± 4.4% | 59–78 | 67% | 543 | 23,969 |
| D-tools | 69.4 ± 1.0% | 59–79 | 90% | 874 | 7,913 |
| Ceiling | 69.4 ± 1.0% | 58–80 | 53% | 15,206 | – |
| **Remfold** | **77.8 ± 5.1%** | 68–86 | 88% | 1,541 | 16,486 |

The ± is the spread between repeats. The interval bootstraps over the 60
questions, and it is what limits the claims. Remfold scores highest, with a
tenth of the Ceiling's input tokens. But its interval overlaps the Ceiling's,
Mem0's and D-tools', so this is a direction, not a proven win.

Three findings are clearer:

- **Absolute dates in the files fix time questions.** Setups with memory
  files get 78–90% of temporal questions right, against about 50% for the
  Ceiling and for E. Raw sessions say "yesterday" and "last Friday", and the
  answerer often resolves those against the wrong date. The files hold "on
  7 May 2023", written at dream or save time when the session date is known.
- **Files and episodes are complementary.** D-both alone gets 63.9% and E
  alone 62.2%, but together they reach 77.8%. The files answer the temporal
  and single-hop questions. Episodic search recovers details the files dropped.
- **Dreaming alone keeps less than the tool agent.** D-dream keeps about 11k
  characters of memory per conversation, against 19k for the tool agent, which
  makes about 150 tool calls per conversation. Dreaming keeps fewer, more
  general facts: its files say Caroline "moved from her home country four
  years ago", while "Sweden" survives only in a line about her grandmother, so
  "Where did Caroline move from?" is answered right only when the model links
  the two (1 repeat in 3). Dreaming alone doesn't beat episodic search.

**A bug found late, and fixed.** Dreaming first extracted 3 sessions per call.
Making the README demo showed that the model tends to return nothing for a
whole batch when one of its sessions is already in memory: a team decision
mentioned in passing was dropped 4 times in 4 that way, and found 4 times in 4
when its session was extracted alone. A rewritten prompt didn't help, so
Remfold now extracts one session per call, and later calls see what earlier
ones found. Re-running the three dreaming setups, D-dream's memory grew from
about 7.5k to 11k characters per conversation and its accuracy from 57.8% to
61.7%, but with a wider spread between repeats and fewer temporal questions
right (78%, from 92%). D-both (66.1% to 63.9%) and Remfold (77.2% to 77.8%)
moved within the noise. The fix is right for real use, where a decision said
once in passing should not be lost, but on this benchmark it didn't change
the picture. Dreaming also costs more: about 5.4k tokens per session instead
of 3k, most of it cached.

**A caveat about tuning.** The dream prompt (extract_v3) was iterated on
LoCoMo's conv-26, with the same 30 questions this subset uses. conv-30 was
never looked at. Split by conversation:

| Setup | conv-26 (tuned on) | conv-30 (held out) |
|---|---|---|
| Ceiling | 63.3% | 75.6% |
| E | 50.0% | 74.4% |
| Mem0 | 62.2% | 74.4% |
| D-tools | 72.2% | 66.7% |
| D-dream | 61.1% | 62.2% |
| **Remfold** | 80.0% | 75.6% |

On the held-out conversation Remfold ties the Ceiling (75.6%) and is about a
point above E and Mem0. Its lead over full context comes from conv-26, the
conversation the dream prompt was tuned on, where E and the Ceiling are weak. Some of that is the conversation (conv-26 is longer, and its
sample has twice the multi-hop questions and the only open-domain ones) and
some is likely tuning. With 30 questions per
conversation the two can't be separated.

**LongMemEval-S.** Each question comes with its own history of about 48
sessions (about 130k tokens). Dreaming over one history costs about as much as
a whole LoCoMo conversation, so only the cheap setups ran, on 30 questions:
Floor 0.0%, E 64.4 ± 1.9% (3 repeats), Ceiling 43.3% (1 repeat). The Ceiling
had to be cut to the latest 300k characters to stay under the provider's
100k-tokens-per-minute limit. That drops a median of 19 of 48 sessions, and it
scores 0% on multi-session questions. In practice a long history doesn't fit,
and retrieval wins by default.

**What these numbers are not.** The same model answers and judges, which can
favour its own phrasing. The subsets are small. Mem0 ran with settings chosen
here (10 turns per add, top 10 memories), not tuned for this benchmark. The
tool agent is a benchmark stand-in: after each session it is told to save
whatever is worth remembering, while a real agent saves things in passing
while doing a task. The raw results, with every prompt hash and question ID,
are written by `make ablation BENCH=locomo`; the tables are in
`bench/results/`.

## Where this differs from Databricks' numbers

Databricks ran its ablation on an internal Genie benchmark (114 cases from 29
users) and reported only an average over the public benchmarks (88.1% across
LoCoMo, LongMemEval and ConvoMem). This evaluation runs the ablation on public
conversations, with a smaller model and far fewer questions, so the absolute
numbers aren't comparable. The orderings can be compared, and three of them
differ.

**Online tools beat dreaming here; Databricks found the reverse.** Their
dreaming alone scored 63.5% and online tools alone 53.9%. Here D-tools scores
69.4% and D-dream 61.7%. Two reasons, both from how the benchmark is built.
First, the tool agent here sees each session right after it happens and is
asked to save what matters, so it takes notes almost exhaustively. A working
agent saves an instruction only when it notices one. Second, LoCoMo asks about
facts mentioned once, in passing ("What books has Melanie read?"), which
rewards coverage over generalisation. The Genie cases come from 29 real users,
and the examples Databricks gives are standing instructions and facts that
change over time (a team moving from one metric to another, a project
splitting in two). Those recur across sessions, which is what dreaming's
consolidation is for. Extracting one session at a time (the fix above)
narrowed the gap in what dreaming keeps but didn't close it. None of this says
dreaming is the wrong idea, only that this benchmark doesn't reward it.

**Episodic memory is much stronger here.** Databricks' episodic-only setup
scored 35.8%, far below derived memory (66.1%). Here E scores 62.2%, close to
the memory-file setups, and 74.4% on the held-out conversation. LoCoMo
questions are mostly answerable from one or two turns, which is what step
retrieval returns. An instruction that was corrected over several sessions
("report p99, not p95") is harder: raw steps return every version and don't
say which one is current. That is likely the bigger share of an enterprise
benchmark.

**Combining the stores helps more.** For Databricks, adding episodic search
to derived memory moved 66.1% to 68.4%. Here it moves 63.9% to 77.8%, for the
reason above: episodic search fills in the details the files dropped.

One result matches: memory reaches full-context accuracy with about a tenth
of the input tokens. Databricks reported 88.1% against 87.8% with roughly 12×
fewer tokens. Here it is 77.8% against 69.4% with 10× fewer, and a tie on the
held-out conversation. On LongMemEval,
full context couldn't be sent at all without truncation.

## Try it

```bash
git clone https://github.com/vasicm4/remfold && cd remfold
uv sync --all-extras && docker compose up -d --wait
ollama pull gemma4 && ollama pull nomic-embed-text
uv run python examples/langgraph_agent.py "Never write scripts in /tmp; use ./scratch. Remember that."
uv run python examples/langgraph_agent.py "Write a log cleanup script. Where will you save it?"
uv run remfold dream && uv run remfold inspect
```

The code, every prompt version, and the task log with each finding are in the
repository.
