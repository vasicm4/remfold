"""Benchmark-neutral data model. Each dataset loader converts to these types."""

from collections.abc import Callable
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
    date: str | None = None  # when the question is asked, if the benchmark says
    abstention: bool = False  # the right answer is that memory does not say


@dataclass(frozen=True)
class Conversation:
    id: str
    speakers: tuple[str, ...]
    sessions: tuple[Session, ...]
    questions: tuple[Question, ...]

    def with_questions(self, questions: tuple[Question, ...]) -> "Conversation":
        return Conversation(self.id, self.speakers, self.sessions, questions)


def _default_judge(question: Question) -> str:
    return "judge_v1"


@dataclass(frozen=True)
class Rubric:
    """How a benchmark is answered and graded: prompt names in bench/prompts/."""

    answer_prompt: str = "answer_v1"
    answer_max_tokens: int = 100
    judge_prompt: Callable[[Question], str] = _default_judge
