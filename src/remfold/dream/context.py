"""What the dream model sees: memory files and session transcripts as text.

Sessions are cut into units that fit the input budget, at step boundaries,
so a long session is dreamed in parts rather than truncated.
"""

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC
from importlib.resources import files as package_files
from uuid import UUID

from remfold.core.episodes import Role, Transcript
from remfold.core.files import MemoryFile
from remfold.projects import file_name, owner

# Per-step caps: tool output is mostly noise for memory, so it gets less room.
STEP_CHARS = 2_000
TOOL_RESULT_CHARS = 600

_WORDS = re.compile(r"[^\W_]+")


def load_prompt(name: str) -> str:
    """A versioned prompt from `remfold/dream/prompts/`, e.g. 'extract_v1'."""
    return (package_files("remfold.dream") / "prompts" / f"{name}.md").read_text("utf-8")


def _cap(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + f" [... {len(text) - limit} more characters]"


def shown_in_full(files: Sequence[MemoryFile], budget: int) -> list[MemoryFile]:
    """The files whose text `render_memory` shows: in order, each that still
    fits what is left of `budget`."""
    shown = []
    for f in files:
        if len(f.content) <= budget:
            shown.append(f)
            budget -= len(f.content)
    return shown


def render_memory(files: Sequence[MemoryFile], budget: int, *, dates: bool = False) -> str:
    """Memory files in path order: in full while they fit `budget` (see
    `shown_in_full`), then by path and summary only. Paths are shown exactly as
    operations must use them. With `dates`, each header gives the file's last
    update and size."""
    if not files:
        return "(memory is empty)"
    shown = {f.path for f in shown_in_full(files, budget)}
    full: list[str] = []
    listed: list[str] = []
    for f in files:
        if f.path in shown:
            meta = ""
            if dates:
                updated = f.updated_at.astimezone(UTC).strftime("%Y-%m-%d")
                meta = f" (updated {updated}, {len(f.content)} characters)"
            full.append(f"=== {f.path}{meta} ===\n{f.content.rstrip()}")
        else:
            listed.append(f"- {f.path}: {f.summary}")
    out = "\n\n".join(full)
    if listed:
        out += (
            "\n\nOther files (too long to show here; you may append to them but not "
            "edit their text):\n" + "\n".join(listed)
        )
    return out.strip()


def render_memory_for(
    session: Transcript,
    files: Sequence[MemoryFile],
    budget: int,
    project: str | None,
    projects: Collection[str],
) -> str:
    """`render_memory` for a `session` that ran in `project`. Of the files of
    other `projects` it only has the paths, unless somebody named the project:
    what they say must not be taken for known in this one, nor corrected by it."""
    if not projects:
        return render_memory(files, budget)
    spoken = (s.content.lower() for s in session.steps if s.role in (Role.USER, Role.ASSISTANT))
    said = f" {' '.join(_WORDS.findall(' '.join(spoken)))} "

    def is_hidden(path: str) -> bool:
        other = owner(path, projects)
        return other not in (None, project) and f" {other.replace('-', ' ')} " not in said

    hidden = [f.path for f in files if is_hidden(f.path)]
    out = render_memory([f for f in files if f.path not in hidden], budget)
    if hidden:
        listed = "\n".join(f"- {path}" for path in hidden)
        out += f"\n\nFiles of other projects (their text is not shown here):\n{listed}"
    return out


def render_step(role: Role, content: str) -> str:
    limit = TOOL_RESULT_CHARS if role is Role.TOOL_RESULT else STEP_CHARS
    return f"{role.value}: {_cap(content, limit)}"


@dataclass(frozen=True)
class SessionUnit:
    """A session, or a part of a long one, rendered for the dream model."""

    episode_id: UUID
    text: str
    project_file: str | None = None  # the memory file of the project it ran in
    with_user: bool = False  # between a user and an agent, and not between people


_SPEAKER = re.compile(r"\s*([^\W\d_][\w .'’-]{0,40}): ")


def is_with_user(transcript: Transcript) -> bool:
    """Whether the user steps are the words of one person, the user. They are
    not in a conversation between people that was logged as such: no agent takes
    part, and each step starts with the name of who speaks, of two or more."""
    if any(s.role not in (Role.USER, Role.SYSTEM) for s in transcript.steps):
        return True
    names = [_SPEAKER.match(s.content) for s in transcript.steps if s.role is Role.USER]
    return not all(names) or len({m.group(1) for m in names if m}) < 2


def session_units(
    transcript: Transcript, budget: int, project_file: str | None = None
) -> list[SessionUnit]:
    """Render a session as one unit, or several when it exceeds `budget` characters.
    None at all if nothing was said in it: that is not worth a model call.
    `project_file` is the memory file of the project the session ran in."""
    ep = transcript.episode
    started = ep.started_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [render_step(s.role, s.content) for s in transcript.steps if s.role is not Role.SYSTEM]
    if not lines:
        return []
    parts: list[list[str]] = [[]]
    size = 0
    for line in lines:
        if parts[-1] and size + len(line) + 1 > budget - 200:  # room for the header
            parts.append([])
            size = 0
        parts[-1].append(line)
        size += len(line) + 1
    units = []
    for i, part in enumerate(parts, 1):
        label = f" (part {i} of {len(parts)})" if len(parts) > 1 else ""
        header = f"### Session {ep.id}{label}, {started}"
        if project_file:
            header += f", in the project {file_name(project_file)}"
        text = header + "\n" + "\n".join(part)
        units.append(SessionUnit(ep.id, text, project_file, is_with_user(transcript)))
    return units


def batch_units(units: Sequence[SessionUnit], budget: int) -> list[list[SessionUnit]]:
    """Group units in order into batches of at most `budget` characters (one
    oversized unit still forms its own batch)."""
    batches: list[list[SessionUnit]] = []
    size = 0
    for unit in units:
        if batches and size + len(unit.text) + 2 <= budget:
            batches[-1].append(unit)
            size += len(unit.text) + 2
        else:
            batches.append([unit])
            size = len(unit.text)
    return batches


def session_batches(units: Sequence[SessionUnit], budget: int) -> list[list[SessionUnit]]:
    """One batch per session (a long session's parts still split by `budget`).

    Sessions are not batched together: with a session whose facts are already
    in memory next to one with a new fact, models tend to return nothing for
    the whole batch. Mistral Small 4 dropped a new decision 4 times in 4 that
    way, and found it 4 times in 4 when its session was extracted alone.
    """
    by_session: dict[UUID, list[SessionUnit]] = {}
    for unit in units:
        by_session.setdefault(unit.episode_id, []).append(unit)
    return [batch for parts in by_session.values() for batch in batch_units(parts, budget)]
