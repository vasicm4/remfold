"""Remfold-backed memory setups for the ablation (see bench/setups.py).

Each setup ingests a conversation's sessions in order, as a deployed agent
would see them, then answers questions from what that left in memory:

- `episodic` (E): sessions logged as episodes; a question sees the best step hits.
- `tools` (D-tools): after each session an agent saves what matters with the
  five memory tools, online. A question sees the memory files.
- `dream` (D-dream): memory files written only by dreaming, every few sessions.
- `both` / `remfold` (D-both and the full system): the tool agent and dreaming
  together. One ingest serves both views: `both` sees the memory files,
  `remfold` the memory files plus episodic hits.

Each run ingests into fresh namespaces of the Remfold database
(REMFOLD_DATABASE_URL), so runs never see each other's memory.
"""

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from bench.data import Conversation, Question, Session
from bench.prompts import load_prompt
from remfold.config import Settings, get_settings
from remfold.core.llm import Embedder, LLMError, ToolChatModel, get_chat_model
from remfold.core.search import StepHit
from remfold.dream.pipeline import DreamReport
from remfold.sdk.client import Remfold
from remfold.tools import TOOLS, ToolSpec

# LoCoMo: '1:56 pm on 8 May, 2023'. LongMemEval: '2023/05/20 (Sat) 02:21'.
DATE_FORMATS = ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y", "%Y/%m/%d (%a) %H:%M")
INGEST_PROMPT = "ingest_tools_v1"
NO_MEMORIES = "(no memories)"


def session_start(session: Session) -> datetime | None:
    """A session's start from its benchmark date (see DATE_FORMATS) or an ISO date."""
    if not session.date_time:
        return None
    text = session.date_time.strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def transcript(session: Session) -> str:
    return "\n".join(f"{t.speaker}: {t.text}" for t in session.turns)


# Came after the published results. No session of a benchmark is in a project, and
# with these the tool agent would get other prompts, and new calls, for nothing.
NOT_MEASURED = {"search_memory": ("project", "since", "until")}


def _parameters(tool: ToolSpec) -> dict[str, Any]:
    schema = tool.input_schema()
    for name in NOT_MEASURED.get(tool.name, ()):
        del schema["properties"][name]
    return schema


def tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": _parameters(t),
            },
        }
        for t in TOOLS
    ]


class _RemfoldSetup:
    name = "remfold-base"

    # Answer-time views
    full_chars = 12_000  # memory files shown in full up to this size, else index + chunks
    derived_k = 15
    episodic_k = 10
    # Ingest
    dream_every = 3
    tool_rounds = 6  # tool-calling turns per session before the agent is cut off

    def __init__(
        self, settings: Settings | None = None, *, embedder: Embedder | None = None
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder
        self.memory: Remfold | None = None
        self.agent: ToolChatModel | None = None
        self.namespaces: dict[str, str] = {}
        self.dates: dict[uuid.UUID, str] = {}
        self.stats: dict[str, dict[str, Any]] = {}

    @property
    def views(self) -> tuple[str, ...]:
        return (self.name,)

    async def _runtime(self) -> Remfold:
        if self.memory is None:
            self.memory = await Remfold.connect(self.settings, embedder=self.embedder)
        return self.memory

    def _namespace(self, conversation: Conversation) -> str:
        ns = f"bench-{self.name}-{conversation.id}-{uuid.uuid4().hex[:6]}"
        self.namespaces[conversation.id] = ns
        return ns

    def _stats(self, conversation: Conversation) -> dict[str, Any]:
        return self.stats.setdefault(conversation.id, {"sessions": len(conversation.sessions)})

    async def _log_session(self, ns: str, session: Session) -> None:
        memory = await self._runtime()
        ep = await memory.episodes.open_episode(
            ns, {"source": "bench", "session": session.index}, started_at=session_start(session)
        )
        self.dates[ep.id] = session.date_time or ""
        for turn in session.turns:
            await memory.episodes.append_step(ep.id, "user", f"{turn.speaker}: {turn.text}")
        await memory.episodes.close_episode(ep.id)

    # ------------------------------------------------------------ online tools

    async def _tool_agent(self, conversation: Conversation, ns: str, session: Session) -> None:
        """One agent turn after a session: it sees the memory prompt and the
        transcript, and calls the memory tools until it says it is done."""
        memory = await self._runtime()
        if self.agent is None:
            self.agent = get_chat_model(self.settings)
        stats = self._stats(conversation).setdefault(
            "tools",
            {
                "sessions": 0,
                "turns": 0,
                "calls": 0,
                "errors": 0,
                "cut_off": 0,
                "failed": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "seconds": 0.0,
            },
        )
        stats["sessions"] += 1
        start = time.perf_counter()
        tools = memory.tools(ns)
        definitions = tool_definitions()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": await memory.memory_prompt(ns)},
            {
                "role": "user",
                "content": load_prompt(INGEST_PROMPT).render(
                    speakers=" and ".join(conversation.speakers),
                    date=session.date_time or "an unknown date",
                    transcript=transcript(session),
                ),
            },
        ]
        try:
            for _ in range(self.tool_rounds):
                turn = await self.agent.tool_turn(messages, definitions, max_tokens=2000)
                stats["turns"] += 1
                stats["tokens_in"] += turn.usage.tokens_in
                stats["tokens_out"] += turn.usage.tokens_out
                if not turn.tool_calls:
                    break
                messages.append(turn.message())
                for call in turn.tool_calls:
                    stats["calls"] += 1
                    if call.arguments is None:
                        text = f"Error: arguments are not a JSON object: {call.raw_arguments}"
                        error = True
                    else:
                        out = await tools.call(call.name, call.arguments)
                        text, error = out.text, out.is_error
                    stats["errors"] += error
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
            else:
                stats["cut_off"] += 1
        except LLMError:
            stats["failed"] += 1  # what was saved before the failure stays saved
        stats["seconds"] = round(stats["seconds"] + time.perf_counter() - start, 1)

    # ------------------------------------------------------------ dreaming

    def _dream_stats(self, conversation: Conversation) -> dict[str, Any]:
        return self._stats(conversation).setdefault(
            "dream",
            {
                "dreams": 0,
                "failed": 0,
                "rejected": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "seconds": 0.0,
            },
        )

    def _count_dream(self, conversation: Conversation, report: DreamReport, seconds: float) -> None:
        stats = self._dream_stats(conversation)
        stats["seconds"] = round(stats["seconds"] + seconds, 1)
        if report.run is None:
            return
        stats["dreams"] += 1
        stats["tokens_in"] += report.run.tokens_in
        stats["tokens_out"] += report.run.tokens_out
        stats["failed"] += report.run.status == "failed"
        stats["rejected"] += len(report.run.ops_rejected)

    async def _dream(self, conversation: Conversation, ns: str) -> None:
        memory = await self._runtime()
        dreamer = memory.dreamer()
        dreamer.max_episodes = self.dream_every
        start = time.perf_counter()
        report = await dreamer.dream(ns, review=False)
        self._count_dream(conversation, report, time.perf_counter() - start)

    async def _catch_up_dreams(self, conversation: Conversation, ns: str) -> None:
        """A failed dream leaves its sessions waiting: catch up, a few tries at most."""
        memory = await self._runtime()
        for _ in range(3):
            if not await memory.episodes.undreamed(ns):
                break
            await self._dream(conversation, ns)
        self._dream_stats(conversation)["undreamed"] = len(await memory.episodes.undreamed(ns))

    # ------------------------------------------------------------ ingest and views

    async def _finish_ingest(self, conversation: Conversation, ns: str, start: float) -> None:
        memory = await self._runtime()
        stats = self._stats(conversation)
        files = await memory.files.list_files(ns)
        stats["files"] = len(files)
        stats["memory_chars"] = sum(len(f.content) for f in files)
        await memory.flush(max_wait=600)
        stats["ingest_seconds"] = round(time.perf_counter() - start, 1)

    async def _derived_context(self, ns: str, question: Question) -> str:
        memory = await self._runtime()
        files = await memory.files.list_files(ns)
        if sum(len(f.content) for f in files) <= self.full_chars:
            return "\n\n".join(f"## {f.path}\n{f.content}" for f in files) or NO_MEMORIES
        hits = await memory.searcher.search(
            ns, question.question, scope="derived", k=self.derived_k
        )
        chunks = "\n".join(f"[{h.path}] {h.text}" for h in hits)
        return f"{await memory.files.index(ns)}\n\nRelevant lines:\n{chunks}"

    async def _episodic_context(self, ns: str, question: Question) -> str:
        memory = await self._runtime()
        hits = await memory.searcher.search(
            ns, question.question, scope="episodic", k=self.episodic_k
        )
        steps = sorted((h for h in hits if isinstance(h, StepHit)), key=lambda h: h.step_id)
        return "\n".join(f"[{self.dates.get(h.episode_id, '?')}] {h.content}" for h in steps)

    async def close(self) -> None:
        if self.memory is not None:
            await self.memory.close()


class Episodic(_RemfoldSetup):
    """E: past sessions only; the model sees the top search hits over them."""

    name = "episodic"

    async def ingest(self, conversation: Conversation) -> None:
        start = time.perf_counter()
        ns = self._namespace(conversation)
        for session in conversation.sessions:
            await self._log_session(ns, session)
        await self._finish_ingest(conversation, ns, start)

    async def context(self, conversation: Conversation, question: Question, view: str) -> str:
        ns = self.namespaces[conversation.id]
        return await self._episodic_context(ns, question) or NO_MEMORIES


class _DerivedSetup(_RemfoldSetup):
    use_tools = False
    use_dreams = False

    async def ingest(self, conversation: Conversation) -> None:
        start = time.perf_counter()
        ns = self._namespace(conversation)
        sessions = conversation.sessions
        for i, session in enumerate(sessions):
            await self._log_session(ns, session)
            if self.use_tools:
                await self._tool_agent(conversation, ns, session)
            if self.use_dreams and ((i + 1) % self.dream_every == 0 or i + 1 == len(sessions)):
                await self._dream(conversation, ns)
        if self.use_dreams:
            await self._catch_up_dreams(conversation, ns)
        await self._finish_ingest(conversation, ns, start)

    async def context(self, conversation: Conversation, question: Question, view: str) -> str:
        return await self._derived_context(self.namespaces[conversation.id], question)


class Tools(_DerivedSetup):
    """D-tools: derived memory written only by the agent's tools, online."""

    name = "tools"
    use_tools = True


class Dream(_DerivedSetup):
    """D-dream: derived memory written only by dreaming; the model sees the
    memory files (in full when they fit, else the index and the best chunks)."""

    name = "dream"
    use_dreams = True


class ToolsAndDream(_DerivedSetup):
    """D-both and Remfold: tools online plus dreaming, ingested once.

    View `both` sees the memory files only; view `remfold` (the full system)
    also sees the best episodic hits.
    """

    name = "remfold"
    use_tools = True
    use_dreams = True

    @property
    def views(self) -> tuple[str, ...]:
        return ("both", "remfold")

    async def context(self, conversation: Conversation, question: Question, view: str) -> str:
        ns = self.namespaces[conversation.id]
        derived = await self._derived_context(ns, question)
        if view == "both":
            return derived
        episodic = await self._episodic_context(ns, question)
        if not episodic:
            return derived
        if derived == NO_MEMORIES:
            return f"From past conversations:\n{episodic}"
        return f"{derived}\n\nFrom past conversations:\n{episodic}"
