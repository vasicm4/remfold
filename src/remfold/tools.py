"""The five memory tools an agent sees, shared by the SDK adapters and the MCP server.

Each tool has a Pydantic input model; `TOOLS` lists them with the description
the model reads. `MemoryTools` is bound to one namespace when it is created,
so an agent can never choose, or reach, another user's memory.

Tools return text for the model. `MemoryTools.call` validates raw arguments
and turns mistakes the agent can fix (a bad path, text that does not match)
into an error result instead of an exception, so the agent can retry.
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal
from uuid import UUID

from psycopg import DataError
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from remfold.core.chunking import clip, one_line
from remfold.core.episodes import EpisodeNotFound, EpisodeStore
from remfold.core.files import ChangedBy, FileNotFound, FileStore, MemoryFile, MemoryFileError
from remfold.core.index import INDEX_PATH
from remfold.core.search import ChunkHit, Searcher, StepHit

TRANSCRIPT_STEP_CHARS = 2000
TRANSCRIPT_MAX_CHARS = 30_000


# ---------------------------------------------------------------- input schemas


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class SearchMemoryArgs(_Args):
    query: str = Field(
        min_length=1,
        description="What to look for, in plain words, e.g. 'where to put scratch scripts'.",
    )
    scope: Literal["episodic", "derived", "all"] = Field(
        default="all",
        description="'derived' searches the memory files (curated facts and preferences), "
        "'episodic' searches transcripts of past sessions, 'all' searches both.",
    )
    k: int = Field(default=8, ge=1, le=50, description="How many matches to return.")
    project: str | None = Field(
        default=None,
        description="Only this project: sessions in it, and its own memory files. The name of "
        "its repository's folder, e.g. 'falcon'.",
    )
    since: str | None = Field(
        default=None,
        description="Only what was said on or after this day, as YYYY-MM-DD, e.g. for 'what "
        "did we decide last week'. Memory files have no dates, so they are not searched then.",
    )
    until: str | None = Field(
        default=None, description="Only what was said on or before this day, as YYYY-MM-DD."
    )

    @field_validator("project", "since", "until", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:  # some models fill in every argument
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("since", "until")
    @classmethod
    def _is_a_day(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            when = datetime.fromisoformat(value.strip())
            if when.tzinfo:  # days are in UTC, like those that sessions are shown with
                when = when.astimezone(UTC)
            return when.date().isoformat()
        except (ValueError, OverflowError):
            raise ValueError(f"not a day such as 2026-12-31: {value!r}") from None

    def where(self) -> str:
        """What the search is narrowed to, for the line above the matches."""
        parts = [f" in the project {one_line(self.project, 80)}"] if self.project else []
        if self.since or self.until:
            parts.append(" in sessions")
            parts += [f" since {self.since}"] if self.since else []
            parts += [f" until {self.until}"] if self.until else []
        return "".join(parts)


class FetchMemoryArgs(_Args):
    id: str | None = Field(
        default=None, description="A session ID from search results, to read the whole session."
    )
    path: str | None = Field(
        default=None,
        description="A memory file path such as 'preferences/coding.md', to read the whole "
        "file; 'memory.md' for the index; or a folder such as 'projects' to list its files.",
    )

    @model_validator(mode="after")
    def _exactly_one(self) -> "FetchMemoryArgs":
        if (self.id is None) == (self.path is None):
            raise ValueError("give exactly one of 'id' (a session) or 'path' (a file)")
        return self


_REASON = Field(
    min_length=1,
    description="Why memory is changing, e.g. 'user asked me to remember this' or "
    "'user corrected the table name'. Kept in the file's history.",
)
_PATH = Field(
    min_length=1,
    description="File path in the memory tree, grouped by topic, e.g. "
    "'preferences/coding.md', 'projects/falcon.md', 'workflows/deploy.md'.",
)


class AddMemoryArgs(_Args):
    path: str = _PATH
    content: str = Field(
        min_length=1,
        description="Markdown to save. Creates the file, or adds this on a new line at the "
        "end of an existing one. Prefer one short, self-contained fact per line, e.g. "
        "'- Never write scripts in /tmp; use ./scratch'.",
    )
    reason: str = _REASON


class UpdateMemoryArgs(_Args):
    path: str = _PATH
    old_text: str = Field(
        min_length=1,
        description="Text currently in the file, copied exactly; it must occur only once.",
    )
    new_text: str = Field(description="The replacement text. Empty removes old_text.")
    reason: str = _REASON


class DeleteMemoryArgs(_Args):
    path: str = _PATH
    text: str | None = Field(
        default=None,
        description="Text to remove from the file, copied exactly. Leave it out to delete "
        "the whole file.",
    )
    reason: str = _REASON


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: type[_Args]

    def input_schema(self) -> dict[str, Any]:
        return self.args.model_json_schema()


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "search_memory",
        "Search long-term memory: the user's saved preferences, facts and workflows, and "
        "transcripts of past sessions. Use it before answering anything that may depend on "
        "earlier work or on how the user likes things done. Returns matching lines with the "
        "file path or session ID to fetch for more.",
        SearchMemoryArgs,
    ),
    ToolSpec(
        "fetch_memory",
        "Read a whole memory file by path, or a whole past session by ID (from "
        "search_memory). 'memory.md' is the index of all memory files.",
        FetchMemoryArgs,
    ),
    ToolSpec(
        "add_memory",
        "Save something to long-term memory so it holds in future sessions: a preference, "
        "rule, correction, fact or workflow, especially when the user says to remember it "
        "or to always or never do something. Group related facts in one file per topic.",
        AddMemoryArgs,
    ),
    ToolSpec(
        "update_memory",
        "Change saved memory that is wrong or out of date, by replacing exact text in a "
        "memory file. Fetch the file first to copy the text.",
        UpdateMemoryArgs,
    ),
    ToolSpec(
        "delete_memory",
        "Remove saved memory that is wrong or no longer applies: some exact text from a "
        "file, or the whole file. The file's history keeps the old version.",
        DeleteMemoryArgs,
    ),
)
TOOL_NAMES = tuple(t.name for t in TOOLS)
_SPECS = {t.name: t for t in TOOLS}


def get_tool(name: str) -> ToolSpec:
    try:
        return _SPECS[name]
    except KeyError:
        raise ValueError(f"unknown tool {name!r}; tools are {', '.join(TOOL_NAMES)}") from None


# ---------------------------------------------------------------- results


@dataclass(frozen=True)
class ToolOutput:
    text: str
    is_error: bool = False


def step_label(episode_id: UUID, seq: int, role: str, when: str) -> str:
    """Where a step is from. Recall also finds it by this in a transcript."""
    return f"[session {episode_id}, step {seq}, {role}, {when}]"


def file_label(path: str, line_start: int, line_end: int) -> str:
    """Where a line of a memory file is."""
    return f"[file {path}:{line_start}{f'-{line_end}' if line_end != line_start else ''}]"


def format_hits(query: str, hits: list[ChunkHit | StepHit], where: str = "") -> str:
    if not hits:
        return f"No memories match {query!r}{where}."
    lines = [f"{len(hits)} match{'es' if len(hits) != 1 else ''} for {query!r}{where}:"]
    for n, hit in enumerate(hits, start=1):
        if isinstance(hit, ChunkHit):
            label = file_label(hit.path, hit.line_start, hit.line_end)
            under = f" (under {hit.under}):" if hit.under else ""
            lines.append(f"{n}. {label}{under} {one_line(hit.text)}")
        else:
            when = hit.created_at.astimezone(UTC).date().isoformat()
            label = step_label(hit.episode_id, hit.seq, hit.role.value, when)
            lines.append(f"{n}. {label} {one_line(hit.content)}")
    return "\n".join(lines)


def _saved(file: MemoryFile, verb: str) -> str:
    return f"{verb} {file.path} (version {file.version})."


# ---------------------------------------------------------------- tools


class MemoryTools:
    """The five tools, bound to one namespace."""

    def __init__(
        self,
        namespace: str,
        *,
        files: FileStore,
        episodes: EpisodeStore,
        searcher: Searcher,
        changed_by: ChangedBy | str = ChangedBy.AGENT,
    ) -> None:
        if not namespace or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        self.namespace = namespace
        self.files = files
        self.episodes = episodes
        self.searcher = searcher
        self.changed_by = ChangedBy(changed_by)

    async def call(self, name: str, arguments: dict[str, Any] | None = None) -> ToolOutput:
        """Validate `arguments` for tool `name` and run it. Mistakes come back as errors."""
        try:
            spec = get_tool(name)
        except ValueError as exc:
            return ToolOutput(f"Error: {exc}", is_error=True)
        try:
            args = spec.args.model_validate(arguments or {})
        except ValidationError as exc:
            return ToolOutput(validation_message(exc), is_error=True)
        try:
            text = await getattr(self, name)(args)
        except (MemoryFileError, EpisodeNotFound, ValueError, DataError) as exc:
            return ToolOutput(_error_message(exc), is_error=True)
        return ToolOutput(text)

    async def search_memory(self, args: SearchMemoryArgs) -> str:
        hits = await self.searcher.search(
            self.namespace,
            args.query,
            scope=args.scope,
            k=args.k,
            project=args.project,
            since=date.fromisoformat(args.since) if args.since else None,
            until=date.fromisoformat(args.until) if args.until else None,
        )
        return format_hits(args.query, hits, args.where())

    async def fetch_memory(self, args: FetchMemoryArgs) -> str:
        if args.id is not None:
            return await self._fetch_session(args.id)
        assert args.path is not None
        return await self._fetch_path(args.path)

    async def add_memory(self, args: AddMemoryArgs) -> str:
        file = await self.files.add(
            self.namespace, args.path, args.content, reason=args.reason, changed_by=self.changed_by
        )
        return _saved(file, "Saved")

    async def update_memory(self, args: UpdateMemoryArgs) -> str:
        file = await self.files.update(
            self.namespace,
            args.path,
            args.old_text,
            args.new_text,
            reason=args.reason,
            changed_by=self.changed_by,
        )
        if file.is_deleted:
            return f"Updated {file.path}; it had no text left, so it was deleted."
        return _saved(file, "Updated")

    async def delete_memory(self, args: DeleteMemoryArgs) -> str:
        file = await self.files.delete(
            self.namespace, args.path, args.text, reason=args.reason, changed_by=self.changed_by
        )
        if file.is_deleted:
            return f"Deleted {file.path}."
        return _saved(file, "Removed the text from")

    # ------------------------------------------------------------ helpers

    async def _fetch_session(self, raw_id: str) -> str:
        try:
            episode_id = UUID(raw_id.strip())
        except ValueError:
            raise EpisodeNotFound(raw_id) from None
        transcript = await self.episodes.fetch_transcript(self.namespace, episode_id)
        return clip(transcript.render(max_step_chars=TRANSCRIPT_STEP_CHARS), TRANSCRIPT_MAX_CHARS)

    async def _fetch_path(self, path: str) -> str:
        if path.strip().lstrip("/") == INDEX_PATH:
            return await self.files.index(self.namespace)
        folder = path.strip().strip("/")
        if path.strip().endswith("/"):
            return await self._list_folder(folder)
        try:
            file = await self.files.read(self.namespace, path)
        except FileNotFound:
            return await self._list_folder(folder, missing=path)
        updated = file.updated_at.date().isoformat()
        return f"# file: {file.path} (version {file.version}, updated {updated})\n\n{file.content}"

    async def _list_folder(self, folder: str, missing: str | None = None) -> str:
        listed = await self.files.list_files(self.namespace, folder + "/") if folder else []
        if not listed:
            if missing is not None:
                raise FileNotFound(f"no memory file at {missing.strip().lstrip('/')!r}")
            raise FileNotFound(f"no memory files under {folder + '/'!r}")
        lines = [f"{folder}/ holds {len(listed)} file(s):"]
        lines += [f"- {f.path}: {f.summary}" if f.summary else f"- {f.path}" for f in listed]
        return "\n".join(lines)


def validation_message(exc: ValidationError) -> str:
    """A ValidationError as one line the model can act on."""
    problems = []
    for err in exc.errors():
        where = ".".join(str(p) for p in err["loc"])
        problems.append(f"{where}: {err['msg']}" if where else err["msg"])
    return "Invalid arguments: " + "; ".join(problems)


def _error_message(exc: Exception) -> str:
    if isinstance(exc, EpisodeNotFound):
        return f"No session with ID {exc}. Use an ID from search_memory results."
    return f"Error: {exc}"
