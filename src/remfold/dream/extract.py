"""Dream pass 1, extract: from new sessions and the current memory, decide
what is worth remembering and which file it belongs in."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, get_args
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from remfold.core.llm import ChatModel, InvalidReply, LLMError, Usage
from remfold.dream.context import SessionUnit, load_prompt
from remfold.dream.ops import Text

EXTRACT_PROMPT_VERSION = "extract_v3"
MAX_OUTPUT_TOKENS = 4_000  # a runaway reply fails fast instead of running to the timeout


Kind = Literal["preference", "fact", "event", "decision", "correction", "workflow"]
KINDS: frozenset[str] = frozenset(get_args(Kind))


class Finding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: Kind
    statement: Text = Field(min_length=1, description="One self-contained statement.")
    file: Text = Field(min_length=1, description="The memory file it belongs in.")
    replaces: Text | None = Field(
        default=None, description="For a correction: the exact memory text it supersedes."
    )
    evidence: Text = Field(min_length=1, description="Which session, and what was said.")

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
    failed: dict[UUID, str] = field(default_factory=dict)  # session -> why it was skipped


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
    `memory` and the findings of the calls before it. Findings are returned
    in order.

    A session the model keeps answering with invalid JSON is skipped whole,
    earlier parts included, and reported in `failed`, so it cannot hold up the
    others. Any other `LLMError` (the model is down), or no session at all
    getting through, raises.
    """
    found: list[tuple[set[UUID], Finding]] = []
    failed: dict[UUID, str] = {}
    usage = Usage()
    calls = 0

    def kept() -> list[Finding]:
        return [f for sessions, f in found if not sessions & failed.keys()]

    for batch in batches:
        sessions = {unit.episode_id for unit in batch}
        if sessions & failed.keys():
            continue  # an earlier part of this session failed
        calls += 1
        try:
            result = await chat.structured(
                extract_messages(with_found(memory, kept()), batch),
                Findings,
                retries=2,
                max_tokens=MAX_OUTPUT_TOKENS,
            )
        except InvalidReply as exc:
            # The first line says enough; the rest is pydantic's error list.
            failed |= dict.fromkeys(sessions, str(exc).split("\n", 1)[0])
            usage += exc.usage
            continue
        except LLMError as exc:
            exc.usage += usage  # that of the calls before it
            raise
        found += [(sessions, f) for f in result.value.findings]
        usage += result.usage
    if failed and all(unit.episode_id in failed for batch in batches for unit in batch):
        raise LLMError(f"no usable reply for any session: {next(iter(failed.values()))}", usage)
    return ExtractResult(kept(), usage, calls, failed)
