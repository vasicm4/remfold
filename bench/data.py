"""Benchmark-neutral data model. Each dataset loader converts to these types."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    dia_id: str
    speaker: str
    text: str


@dataclass(frozen=True)
class Session:
    index: int
    date_time: str | None
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    answer: str
    category: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class Conversation:
    id: str
    speakers: tuple[str, ...]
    sessions: tuple[Session, ...]
    questions: tuple[Question, ...]

    def with_questions(self, questions: tuple[Question, ...]) -> "Conversation":
        return Conversation(self.id, self.speakers, self.sessions, questions)
