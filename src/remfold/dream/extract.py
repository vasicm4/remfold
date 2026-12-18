"""Dream pass 1, extract: from new sessions and the current memory, decide
what is worth remembering and which file it belongs in."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

from remfold.core.llm import ChatModel, Usage
from remfold.dream.context import SessionUnit, load_prompt

EXTRACT_PROMPT_VERSION = "extract_v3"
MAX_OUTPUT_TOKENS = 4_000  # a runaway reply fails fast instead of running to the timeout


Kind = Literal["preference", "fact", "event", "decision", "correction", "workflow"]
KINDS: frozenset[str] = frozenset(get_args(Kind))


class Finding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: Kind
    statement: str = Field(min_length=1, description="One self-contained statement.")
    file: str = Field(min_length=1, description="The memory file it belongs in.")
    replaces: str | None = Field(
        default=None, description="For a correction: the exact memory text it supersedes."
    )
    evidence: str = Field(min_length=1, description="Which session, and what was said.")

    @field_validator("kind", mode="before")
    @classmethod
    def _known_kind(cls, value: object) -> object:
        # An unexpected label ("person", "Fact") should not cost the whole call.
        if isinstance(value, str):
            value = value.strip().lower()
            return value if value in KINDS else "fact"
        return value

    @field_validator("replaces", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value


class Findings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    findings: list[Finding] = Field(default_factory=list)


@dataclass(frozen=True)
class ExtractResult:
    findings: list[Finding]
    usage: Usage
    calls: int


def extract_messages(memory: str, batch: Sequence[SessionUnit]) -> list[dict[str, str]]:
    sessions = "\n\n".join(unit.text for unit in batch)
    return [
        {"role": "system", "content": load_prompt(EXTRACT_PROMPT_VERSION)},
        {
            "role": "user",
            "content": f"<memory>\n{memory}\n</memory>\n\n<sessions>\n{sessions}\n</sessions>",
        },
    ]


def with_found(memory: str, found: Sequence[Finding]) -> str:
    """`memory` plus what earlier calls of this dream found, which is not saved
    yet: the model then skips those facts instead of adding them twice."""
    if not found:
        return memory
    lines = "\n".join(f"- {f.statement}" for f in found)
    return f"{memory}\n\n=== found earlier in this dream, not saved yet ===\n{lines}"


async def extract(
    chat: ChatModel, memory: str, batches: Sequence[Sequence[SessionUnit]]
) -> ExtractResult:
    """One extract call per batch of session units, in order. Each call sees
    `memory` and the findings of the calls before it.

    Findings from every batch are returned in order. A model that keeps
    returning invalid JSON raises `LLMError`.
    """
    findings: list[Finding] = []
    usage = Usage()
    for batch in batches:
        result = await chat.structured(
            extract_messages(with_found(memory, findings), batch),
            Findings,
            retries=2,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
        findings += result.value.findings
        usage += result.usage
    return ExtractResult(findings, usage, len(batches))
