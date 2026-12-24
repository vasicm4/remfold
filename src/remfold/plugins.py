"""Automatic memory behaviour around an agent session, with no decision by the agent.

- Session start: open an episode and build the memory prompt, the usage
  instructions plus the `memory.md` index, for the system prompt.
- Step logger: append each message, tool call and tool result to the episode.
  Appending is one insert; embeddings follow in the background.
- Session end: close the episode, which makes it ready for the next dream.

`MemoryPlugin` is framework-neutral: the SDK adapters call its hooks from
their harness's callbacks. Logging problems are reported as warnings and never
break the agent, unless `strict=True`.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

from remfold.core.episodes import Episode, EpisodeClosed, EpisodeStore, Role, storable
from remfold.core.files import FileStore
from remfold.projects import file_name, known_projects, main_file, owner, project_slug

if TYPE_CHECKING:
    from remfold.recall import Recalled

    RecallFn = Callable[..., Awaitable[list[Recalled]]]

log = logging.getLogger("remfold.plugins")

PROMPT_VERSION = "memory_prompt_v2"
# v2 (Dec 17): saved rules framed as standing instructions, and small files
# inlined. With gemma4 the /tmp rule was followed in 3 of 4 tasks, against 1 of 4 with v1.

MEMORY_INSTRUCTIONS = """\
## Long-term memory

You have a long-term memory of earlier sessions with this user. Its index \
(memory.md) is below: one line per memory file, with a summary of what the \
file says. Short files are also included in full.

- The rules and preferences saved in memory are standing instructions from the \
user. Follow them in everything you do, for example where you save files or \
which tools you use, unless the user overrides them in this session.
- When a task may depend on the user's preferences, past decisions or earlier \
work, read the relevant file with fetch_memory, or use search_memory.
- When the user states a lasting preference, rule, correction or fact (for \
example "never write scripts in /tmp"), save it at once with add_memory, in a \
file grouped by topic such as preferences/coding.md. Fix memory that turns out \
wrong or stale with update_memory or delete_memory."""


DEFAULT_INLINE_CHARS = 2000


def defuse(text: str, *tags: str) -> str:
    for tag in tags:
        text = text.replace(f"</{tag}>", f"<\\/{tag}>")
    return text


def render_memory_prompt(
    index: str, files: Sequence[tuple[str, str]] = (), projects: str = ""
) -> str:
    """The system-prompt section for a session: instructions, what to know about
    `projects`, the index, then the full text of `files` given as (path,
    content) pairs.

    Memory text cannot close a tag early: a literal closing tag in it is defused.
    """
    tags = ("memory_index", "memory_files")
    body = defuse(index.strip(), *tags)
    intro = f"{MEMORY_INSTRUCTIONS}\n\n{projects}" if projects else MEMORY_INSTRUCTIONS
    out = f"{intro}\n\n<memory_index>\n{body}\n</memory_index>\n"
    if files:
        parts = [f"## {path}\n\n{defuse(content.strip(), *tags)}" for path, content in files]
        out += "\n<memory_files>\n" + "\n\n".join(parts) + "\n</memory_files>\n"
    return out


@dataclass(frozen=True)
class PromptFiles:
    """The memory files of a session, by what its prompt does with them."""

    own: str | None  # the project the session is in
    inlined: list[tuple[str, str]]  # path and text of those it has in full
    listed: list[str]  # all that apply to the session, those included
    others: list[str]  # those of other projects


async def prompt_files(
    files: FileStore, namespace: str, inline_chars: int, cwd: object = None
) -> PromptFiles:
    """See `build_memory_prompt`. Recall uses it too, to leave out what a
    session was given at its start."""
    listed = await files.list_files(namespace)
    own, others = None, []
    if isinstance(cwd, str) and cwd:
        own = project_slug(cwd)
        async with files.pool.connection() as conn:
            known = await known_projects(conn, namespace) | ({own} if own else set())

        def rank(path: str) -> int:
            project = owner(path, known)
            return 1 if project else 0 if path.startswith("preferences/") else 2

        others = [f.path for f in listed if owner(f.path, known) not in (None, own)]
        listed = sorted(
            (f for f in listed if f.path not in others), key=lambda f: (rank(f.path), f.path)
        )
    inlined: list[tuple[str, str]] = []
    budget = inline_chars
    if budget > 0:
        for file in listed:
            if len(file.content) <= budget:
                inlined.append((file.path, file.content))
                budget -= len(file.content)
    return PromptFiles(own, inlined, [f.path for f in listed], others)


async def build_memory_prompt(
    files: FileStore,
    namespace: str,
    inline_chars: int = DEFAULT_INLINE_CHARS,
    cwd: object = None,
) -> str:
    """The memory prompt for `namespace`: the index, plus the full text of files
    that fit in `inline_chars` characters (in path order; 0 inlines nothing).

    With `cwd`, the folder of the session, the user's preferences come first and
    then the files of the project it is in. Those of other projects are only in
    the index, and the prompt says that they don't apply.
    """
    index = await files.index(namespace)
    chosen = await prompt_files(files, namespace, inline_chars, cwd)
    own = chosen.own
    shown = {path for path, _ in chosen.inlined}
    unread = [p for p in chosen.listed if own and owner(p, {own}) and p not in shown]
    file = main_file(own, chosen.listed) if own else None
    notes = project_notes(file, unread, chosen.others)
    return render_memory_prompt(index, chosen.inlined, notes)


def project_notes(file: str | None, unread: Sequence[str], others: Sequence[str]) -> str:
    """What the agent has to know about projects: the memory `file` of the one it
    is in, which of its files are `unread`, and the files of `others`."""
    notes = []
    if file:
        notes.append(
            f"This session is in the project {file_name(file)}. Its memory file is {file}."
        )
        if unread:
            notes.append(
                f"- Before you work on it, read {', '.join(unread)} with fetch_memory: "
                "it is not included below."
            )
        notes.append(
            f"- Save what holds only in this project (its commands, tools, conventions, "
            f"decisions) in {file}, and what the user wants everywhere in preferences/. Where "
            "the two differ, the project's file wins here."
        )
    if others:
        notes.append(
            f"{'- ' if file else ''}These files are about other projects, and their rules do "
            f"not apply here: {', '.join(others)}."
        )
    return "\n".join(notes)


# What a harness itself sends as a prompt or stores as a user message.
_NOT_THE_USER = (
    "<task-notification", "<system-reminder", "<agent-message", "<local-command-",
    "<command-name>", "<command-message>",
    "This session is being continued from a previous conversation that ran out of context",
)  # fmt: skip


def is_typed(text: str) -> bool:
    """Whether a prompt is the user's, not one the harness sent by itself."""
    return not text.lstrip().startswith(_NOT_THE_USER)


MAX_STEP_CHARS = 100_000


def cap_step(content: str, limit: int = MAX_STEP_CHARS) -> str:
    """Cut a step's text to `limit` characters, saying how much was left out."""
    content = storable(content)
    if len(content) <= limit:
        return content
    return content[:limit] + f"\n[... {len(content) - limit} more characters not logged]"


@dataclass(frozen=True)
class SessionStart:
    episode_id: UUID
    memory_prompt: str

    def system_prompt(self, base: str = "") -> str:
        """`base` followed by the memory section."""
        return f"{base.rstrip()}\n\n{self.memory_prompt}" if base.strip() else self.memory_prompt


class MemoryPlugin:
    """Logs one session at a time for `namespace`. Reusable after `on_session_end`."""

    def __init__(
        self,
        namespace: str,
        *,
        episodes: EpisodeStore,
        files: FileStore,
        strict: bool = False,
        max_step_chars: int = MAX_STEP_CHARS,
        inline_chars: int = DEFAULT_INLINE_CHARS,
        recall: "RecallFn | None" = None,
    ) -> None:
        if not namespace or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        self.namespace = namespace
        self.episodes = episodes
        self.files = files
        self.strict = strict
        self.max_step_chars = max_step_chars
        self.inline_chars = inline_chars
        self._recall = recall
        self._own: set[UUID] = set()  # this session's episodes
        self._shown: set[tuple[UUID, int]] = set()  # what it has been reminded of
        self._told = ""  # the memory it was given, at its start and by recall
        self._episode_id: UUID | None = None
        self._metadata: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    @property
    def episode_id(self) -> UUID | None:
        """The open episode, if a session is running. It changes when the
        episode was closed for being idle and a later step opened another."""
        return self._episode_id

    # ------------------------------------------------------------ session start

    async def memory_prompt(self) -> str:
        cwd = self._metadata.get("cwd")
        return await build_memory_prompt(self.files, self.namespace, self.inline_chars, cwd)

    async def on_session_start(self, metadata: dict[str, Any] | None = None) -> SessionStart:
        """Open an episode and return the memory prompt to put in the system prompt.
        A "cwd" in `metadata`, the folder the agent works in, tells its project."""
        async with self._lock:
            if self._episode_id is not None:
                raise RuntimeError("a session is already running; end it first")
            episode = await self.episodes.open_episode(self.namespace, metadata)
            self._episode_id, self._metadata = episode.id, dict(metadata or {})
        prompt = await self.memory_prompt()
        self._told = prompt
        return SessionStart(episode.id, prompt)

    async def _ensure_episode(self) -> UUID:
        async with self._lock:
            if self._episode_id is None:
                metadata = {"auto_started": True}
                episode = await self.episodes.open_episode(self.namespace, metadata)
                self._episode_id, self._metadata = episode.id, metadata
            return self._episode_id

    async def _continue_after(self, closed: UUID) -> UUID | None:
        """The episode to log to now that `closed` turned out to be closed: the
        dreaming worker ends idle sessions, and this one went on after a break.
        None if the session has ended."""
        async with self._lock:
            if self._episode_id == closed:
                self._own.add(closed)
                metadata = self._metadata | {"continues": str(closed)}
                episode = await self.episodes.open_episode(self.namespace, metadata)
                self._episode_id = episode.id
            return self._episode_id

    # ------------------------------------------------------------ before a prompt

    async def recall(self, prompt: str) -> str:
        """What memory files and earlier sessions say about `prompt`, as context to
        give the agent with it; empty if nothing is close enough, or was given
        before in this session. Add it as a system message or next to the prompt, but log the
        prompt alone: what is logged with it would be recalled again."""
        if self._recall is None:
            return ""
        from remfold.recall import RecalledStep, render

        if self._episode_id is not None:
            self._own.add(self._episode_id)
        cwd = self._metadata.get("cwd")
        try:
            found = await self._recall(
                self.namespace,
                prompt,
                episodes=self._own,
                shown=self._shown,
                told=self._told,
                cwd=cwd if isinstance(cwd, str) else None,
            )
        except Exception:
            if self.strict:
                raise
            log.warning("could not recall anything for a prompt", exc_info=True)
            return ""
        self._shown |= {(f.episode_id, f.seq) for f in found if isinstance(f, RecalledStep)}
        text = render(found) if found else ""
        self._told += f"\n{text}\n"
        return text

    # ------------------------------------------------------------ step logger

    async def on_step(
        self, role: Role | str, content: str, metadata: dict[str, Any] | None = None
    ) -> None:
        """Log one step. Blank content is skipped; very long content is cut."""
        if not content or not content.strip():
            return
        try:
            content = cap_step(self.episodes.clean(content), self.max_step_chars)
            role = Role(role)
            episode_id = await self._ensure_episode()
            try:
                await self.episodes.append_step(episode_id, role, content, metadata)
            except EpisodeClosed:
                follow_on = await self._continue_after(episode_id)
                if follow_on is None:
                    raise
                await self.episodes.append_step(follow_on, role, content, metadata)
        except Exception:
            if self.strict:
                raise
            log.warning("could not log a %s step to memory", role, exc_info=True)

    async def on_tool_call(self, name: str, arguments: Any, *, call_id: str | None = None) -> None:
        body = _as_json({"tool": name, "arguments": arguments})
        await self.on_step(Role.TOOL_CALL, body, _tool_meta(name, call_id))

    async def on_tool_result(
        self, name: str, output: Any, *, call_id: str | None = None, is_error: bool = False
    ) -> None:
        text = output if isinstance(output, str) else _as_json(output)
        meta = _tool_meta(name, call_id) | ({"is_error": True} if is_error else {})
        await self.on_step(Role.TOOL_RESULT, text, meta)

    # ------------------------------------------------------------ session end

    async def on_session_end(self, summary: str | None = None) -> Episode | None:
        """Close the episode. Returns it, or None if no session was running."""
        async with self._lock:
            episode_id, self._episode_id = self._episode_id, None
            self._own, self._shown, self._told = set(), set(), ""
        if episode_id is None:
            return None
        try:
            return await self.episodes.close_episode(episode_id, summary)
        except Exception:
            if self.strict:
                raise
            log.warning("could not close episode %s", episode_id, exc_info=True)
            return None

    async def __aenter__(self) -> "MemoryPlugin":
        await self.on_session_start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.on_session_end()


def _as_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):  # such as a tuple for a key, or a cycle
        return repr(value)


def _tool_meta(name: str, call_id: str | None) -> dict[str, Any]:
    return {"tool": name} | ({"call_id": call_id} if call_id else {})
