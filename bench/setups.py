"""Memory setups under test (the ablation in the project plan).

Each setup ingests a conversation, then supplies the memory text the answering
model sees for each question. A setup answers under one or more views: most
have one, named after the setup, but D-both and Remfold share one ingest and
differ only in what the model sees.

| Setup     | View(s)          | Memory                                             |
|-----------|------------------|----------------------------------------------------|
| none      | none             | Floor: nothing                                     |
| full      | full             | Ceiling: the whole conversation in context         |
| episodic  | episodic         | E: search hits over the logged sessions            |
| tools     | tools            | D-tools: files written online by the agent's tools |
| dream     | dream            | D-dream: files written only by dreaming            |
| remfold   | both, remfold    | D-both, and the full system (files + episodic)     |
| mem0      | mem0             | Mem0 with the same models (bench/mem0_setup.py)    |
"""

from collections.abc import Callable
from typing import Any, Protocol

from bench.data import Conversation, Question


class MemorySetup(Protocol):
    name: str

    @property
    def views(self) -> tuple[str, ...]:
        """The names results are reported under; context() is asked once per view."""

    async def ingest(self, conversation: Conversation) -> None:
        """Store the conversation's sessions, in order, before any question."""

    async def context(self, conversation: Conversation, question: Question, view: str) -> str:
        """The memory text to show the answering model for this question."""


class NoMemory:
    """The floor: the model sees nothing of the conversation."""

    name = "none"
    views = ("none",)

    def __init__(self, *_: Any, **__: Any) -> None:
        pass

    async def ingest(self, conversation: Conversation) -> None:
        return None

    async def context(self, conversation: Conversation, question: Question, view: str) -> str:
        return "(no memories)"


class FullContext:
    """The ceiling: every session, dated, in the prompt.

    A conversation longer than `max_chars` keeps its most recent sessions
    (the usual truncated full-context baseline); `stats` says how many were cut.
    The answer model needs a large context window: `answer_num_ctx` tokens.
    """

    name = "full"
    views = ("full",)
    max_chars = 100_000
    answer_num_ctx = 32_768

    def __init__(self, *_: Any, **__: Any) -> None:
        self.texts: dict[str, str] = {}
        self.stats: dict[str, dict[str, Any]] = {}

    async def ingest(self, conversation: Conversation) -> None:
        parts: list[str] = []
        size = 0
        for session in reversed(conversation.sessions):
            lines = "\n".join(f"{t.speaker}: {t.text}" for t in session.turns)
            part = f"[Session on {session.date_time or 'unknown date'}]\n{lines}"
            if parts and size + len(part) > self.max_chars:
                break
            parts.append(part)
            size += len(part) + 2
        self.texts[conversation.id] = "\n\n".join(reversed(parts))
        self.stats[conversation.id] = {
            "sessions": len(conversation.sessions),
            "truncated_sessions": len(conversation.sessions) - len(parts),
            "context_chars": size,
        }

    async def context(self, conversation: Conversation, question: Question, view: str) -> str:
        return self.texts[conversation.id] or "(no memories)"


def _mem0(*args: Any, **kwargs: Any) -> MemorySetup:
    from bench.mem0_setup import Mem0Setup  # needs the bench dependency group

    return Mem0Setup(*args, **kwargs)


def _setups() -> dict[str, Callable[..., MemorySetup]]:
    from bench import memory_setups as m

    return {
        "none": NoMemory,
        "full": FullContext,
        "episodic": m.Episodic,
        "tools": m.Tools,
        "dream": m.Dream,
        "remfold": m.ToolsAndDream,
        "mem0": _mem0,
    }


SETUPS: dict[str, Callable[..., MemorySetup]] = _setups()
ALL = tuple(SETUPS)
