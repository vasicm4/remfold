"""Memory setups under test. Each one ingests a conversation, then supplies
the memory text the answering model sees for each question.

Only the no-memory floor exists so far; the ablation setups (full context,
episodic, derived, Remfold, Mem0) arrive with task 24.
"""

from typing import Protocol

from bench.data import Conversation, Question


class MemorySetup(Protocol):
    name: str

    async def ingest(self, conversation: Conversation) -> None:
        """Store the conversation's sessions, in order, before any question."""

    async def context(self, conversation: Conversation, question: Question) -> str:
        """The memory text to show the answering model for this question."""


class NoMemory:
    """The floor: the model sees nothing of the conversation."""

    name = "none"

    async def ingest(self, conversation: Conversation) -> None:
        return None

    async def context(self, conversation: Conversation, question: Question) -> str:
        return "(no memories)"


SETUPS: dict[str, type[MemorySetup]] = {"none": NoMemory}
