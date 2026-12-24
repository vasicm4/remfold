"""Dream pass 1, extract: from new sessions and the current memory, decide
what is worth remembering and which file it belongs in."""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, get_args
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from remfold.core.llm import ChatModel, InvalidReply, LLMError, Usage
from remfold.dream.context import SessionUnit, load_prompt
from remfold.dream.ops import Text
from remfold.projects import owner, slug_of_path

EXTRACT_PROMPT_VERSION = "extract_v3"
# Added to it for sessions with a user, and for those that ran in a project. The
# benchmark's are conversations between people, and get neither.
EXTRACT_USER_PROMPT = "extract_user_v1"
EXTRACT_PROJECTS_PROMPT = "extract_projects_v1"
SCOPE_PROMPT = "scope_v1"
EVERYWHERE_FILE = "preferences/general.md"
USER_FILE = "people/user.md"
_THE_USER = re.compile(r"/?people/the[ _-]user(\.md)?", re.IGNORECASE)  # gemma4, now and then
_RULES = ("preferences", "workflows")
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


class ProjectFinding(Finding):
    """A finding from a session that ran in a project."""

    holds: Literal["here", "everywhere"] = Field(
        description="Whether it holds in this project only, or wherever the user works."
    )

    @field_validator("holds", mode="before")
    @classmethod
    def _known_scope(cls, value: object) -> object:
        # Kept to one project, a rule can do no harm in the others.
        everywhere = isinstance(value, str) and value.strip().lower() == "everywhere"
        return "everywhere" if everywhere else "here"

    def placed(
        self, project_file: str, projects: Collection[str] = (), paths: Collection[str] = ()
    ) -> Finding:
        """With the project's file if it only holds there, and out of it if it is
        a wish for everywhere. `paths` are the memory files there are, which it
        stays in, as it does in that of another one of `projects`.

        The model is not told the project's file. It says what a finding is about,
        by the file it picks, and how far it holds, and does both well. Told to
        put some findings in the project's file, it also put people and the
        user's own plans there."""
        path = self.file.strip().strip("`'\"").lstrip("/")
        folder, own = path.split("/", 1)[0].lower(), slug_of_path(project_file)
        if slug_of_path(path) == own:
            wish = self.holds == "everywhere" and self.kind == "preference"
            return self.model_copy(update={"file": EVERYWHERE_FILE}) if wish else self
        elsewhere = (
            folder == "people"
            or owner(path, projects) is not None
            or (folder not in _RULES and (path in paths or f"{path}.md" in paths))
        )
        if self.holds == "everywhere" or elsewhere:
            return self
        return self.model_copy(update={"file": project_file})

    def changes_a_rule(self) -> bool:
        """Whether it would replace something that holds in all projects."""
        folder = self.file.strip().strip("`'\"").lstrip("/").split("/", 1)[0].lower()
        return self.holds == "everywhere" and self.replaces is not None and folder in _RULES


class RuleChange(BaseModel):
    """The answer to whether a session changed a rule for all projects.

    The verdict comes last, once the model has written down what was said. With
    it first, gemma4 changed its answer with the ID of the session."""

    model_config = ConfigDict(extra="ignore")

    quote: str = Field(description="The user's words about it, copied from the session.")
    rule: Text = Field(min_length=1, description="What the user wants now, in one sentence.")
    applies_to: Literal["this project", "all projects"]

    @field_validator("applies_to", mode="before")
    @classmethod
    def _known_answer(cls, value: object) -> object:
        everywhere = isinstance(value, str) and value.strip().lower() == "all projects"
        return "all projects" if everywhere else "this project"


class ProjectFindings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    findings: list[ProjectFinding] = Field(default_factory=list)


@dataclass(frozen=True)
class ExtractResult:
    findings: list[Finding]
    usage: Usage
    calls: int
    failed: dict[UUID, str] = field(default_factory=dict)  # session -> why it was skipped


def extract_messages(memory: str, batch: Sequence[SessionUnit]) -> list[dict[str, str]]:
    sessions = "\n\n".join(unit.text for unit in batch)
    prompt = load_prompt(EXTRACT_PROMPT_VERSION)
    if batch[0].with_user:
        prompt = prompt.rstrip("\n") + load_prompt(EXTRACT_USER_PROMPT)
    if batch[0].project_file:
        prompt = prompt.rstrip("\n") + load_prompt(EXTRACT_PROJECTS_PROMPT)
    return [
        {"role": "system", "content": prompt},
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


async def check_rule_change(
    chat: ChatModel, finding: ProjectFinding, batch: Sequence[SessionUnit]
) -> tuple[ProjectFinding, Usage]:
    """`finding`, which would replace a rule that holds in all projects, as that
    or as the project's exception that it really is.

    Asked for all findings at once, gemma4 took "this codebase indents with 2
    spaces" for a change of the user's preference, and stated it wrong as well.
    So this is asked again, alone, and what it says the user wants is used."""
    # Without the headers: their IDs mean nothing here.
    sessions = "\n\n".join(unit.text.partition("\n")[2] for unit in batch)
    messages = [
        {"role": "system", "content": load_prompt(SCOPE_PROMPT)},
        {
            "role": "user",
            "content": f"<saved_rule>\n{finding.replaces}\n</saved_rule>\n\n"
            f"<session>\n{sessions}\n</session>",
        },
    ]
    try:
        result = await chat.structured(messages, RuleChange, retries=1, max_tokens=500)
    except InvalidReply as exc:
        # Without an answer, the rule stays: an exception can do less harm.
        return finding.model_copy(update={"holds": "here"}), exc.usage
    holds = "everywhere" if result.value.applies_to == "all projects" else "here"
    update = {"holds": holds, "statement": result.value.rule}
    return finding.model_copy(update=update), result.usage


async def extract(
    chat: ChatModel,
    memory: str | Mapping[UUID, str],
    batches: Sequence[Sequence[SessionUnit]],
    projects: Collection[str] = (),
    paths: Collection[str] = (),
) -> ExtractResult:
    """One extract call per batch of session units, in order. Each call sees
    `memory` and the findings of the calls before it. Findings are returned
    in order.

    `memory` may be another text for each session, by its ID. The sessions of a
    batch have to be of one project then. Of `projects`, a call only sees what
    was found for its own. `paths` are the memory files there are.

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
        project_file = batch[0].project_file
        project = slug_of_path(project_file) if project_file else None
        known = [f for f in kept() if owner(f.file, projects) in (None, project)]
        text = memory if isinstance(memory, str) else memory[batch[0].episode_id]
        try:
            result = await chat.structured(
                extract_messages(with_found(text, known), batch),
                ProjectFindings if project_file else Findings,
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
        usage += result.usage
        for finding in result.value.findings:
            if _THE_USER.fullmatch(finding.file.strip()):
                finding = finding.model_copy(update={"file": USER_FILE})
            if isinstance(finding, ProjectFinding) and project_file:
                if finding.changes_a_rule():
                    try:
                        finding, used = await check_rule_change(chat, finding, batch)
                    except LLMError as exc:
                        exc.usage += usage
                        raise
                    usage += used
                    calls += 1
                finding = finding.placed(project_file, projects, paths)
            found.append((sessions, finding))
    if failed and all(unit.episode_id in failed for batch in batches for unit in batch):
        raise LLMError(f"no usable reply for any session: {next(iter(failed.values()))}", usage)
    return ExtractResult(kept(), usage, calls, failed)
