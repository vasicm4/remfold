"""Remfold-backed memory setups: episodic only, and derived memory from dreaming.

Each run ingests into a fresh namespace of the Remfold database
(REMFOLD_DATABASE_URL), so runs never see each other's memory.
"""

import uuid
from datetime import UTC, datetime
from typing import Any

from bench.data import Conversation, Question, Session
from remfold.core.search import StepHit
from remfold.sdk.client import Remfold

DATE_FORMATS = ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y")


def session_start(session: Session) -> datetime | None:
    """LoCoMo dates look like '1:56 pm on 8 May, 2023'."""
    if not session.date_time:
        return None
    text = session.date_time.strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


class _RemfoldSetup:
    name = "remfold-base"

    def __init__(self) -> None:
        self.memory: Remfold | None = None
        self.namespaces: dict[str, str] = {}
        self.dates: dict[uuid.UUID, str] = {}
        self.stats: dict[str, dict[str, Any]] = {}

    async def _runtime(self) -> Remfold:
        if self.memory is None:
            self.memory = await Remfold.connect()
        return self.memory

    async def _log_sessions(self, ns: str, sessions: tuple[Session, ...]) -> None:
        memory = await self._runtime()
        for session in sessions:
            ep = await memory.episodes.open_episode(
                ns,
                {"source": "locomo", "session": session.index},
                started_at=session_start(session),
            )
            self.dates[ep.id] = session.date_time or ""
            for turn in session.turns:
                await memory.episodes.append_step(ep.id, "user", f"{turn.speaker}: {turn.text}")
            await memory.episodes.close_episode(ep.id)

    def _namespace(self, conversation: Conversation) -> str:
        ns = f"bench-{self.name}-{conversation.id}-{uuid.uuid4().hex[:6]}"
        self.namespaces[conversation.id] = ns
        return ns

    async def close(self) -> None:
        if self.memory is not None:
            await self.memory.close()


class Episodic(_RemfoldSetup):
    """E: past sessions only; the model sees the top search hits over them."""

    name = "episodic"
    k = 10

    async def ingest(self, conversation: Conversation) -> None:
        ns = self._namespace(conversation)
        await self._log_sessions(ns, conversation.sessions)
        await (await self._runtime()).flush(max_wait=600)

    async def context(self, conversation: Conversation, question: Question) -> str:
        memory = await self._runtime()
        ns = self.namespaces[conversation.id]
        hits = await memory.searcher.search(ns, question.question, scope="episodic", k=self.k)
        steps = sorted((h for h in hits if isinstance(h, StepHit)), key=lambda h: h.step_id)
        lines = [f"[{self.dates.get(h.episode_id, '?')}] {h.content}" for h in steps]
        return "\n".join(lines) or "(no memories)"


class Dream(_RemfoldSetup):
    """D-dream: derived memory written only by dreaming; the model sees the
    memory files (in full when they fit, else the index and the best chunks)."""

    name = "dream"
    dream_every = 3
    full_chars = 12_000
    k = 15

    async def ingest(self, conversation: Conversation) -> None:
        memory = await self._runtime()
        ns = self._namespace(conversation)
        dreamer = memory.dreamer()
        dreamer.max_episodes = self.dream_every
        stats = {"dreams": 0, "tokens_in": 0, "tokens_out": 0, "failed": 0, "rejected": 0}
        sessions = conversation.sessions

        def count(report) -> None:  # noqa: ANN001
            if report.run is None:
                return
            stats["dreams"] += 1
            stats["tokens_in"] += report.run.tokens_in
            stats["tokens_out"] += report.run.tokens_out
            stats["failed"] += report.run.status == "failed"
            stats["rejected"] += len(report.run.ops_rejected)

        for i in range(0, len(sessions), self.dream_every):
            await self._log_sessions(ns, sessions[i : i + self.dream_every])
            count(await dreamer.dream(ns))
        # A failed dream leaves its sessions waiting: catch up, a few tries at most.
        for _ in range(3):
            if not await memory.episodes.undreamed(ns):
                break
            count(await dreamer.dream(ns))
        stats["undreamed"] = len(await memory.episodes.undreamed(ns))
        files = await memory.files.list_files(ns)
        stats["files"] = len(files)
        stats["memory_chars"] = sum(len(f.content) for f in files)
        self.stats[conversation.id] = stats
        await memory.flush(max_wait=600)

    async def context(self, conversation: Conversation, question: Question) -> str:
        memory = await self._runtime()
        ns = self.namespaces[conversation.id]
        files = await memory.files.list_files(ns)
        if sum(len(f.content) for f in files) <= self.full_chars:
            return "\n\n".join(f"## {f.path}\n{f.content}" for f in files) or "(no memories)"
        hits = await memory.searcher.search(ns, question.question, scope="derived", k=self.k)
        chunks = "\n".join(f"[{h.path}] {h.text}" for h in hits)
        return f"{await memory.files.index(ns)}\n\nRelevant lines:\n{chunks}"
