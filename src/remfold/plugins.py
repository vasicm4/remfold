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
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from remfold.core.episodes import Episode, EpisodeStore, Role
from remfold.core.files import FileStore

log = logging.getLogger("remfold.plugins")

PROMPT_VERSION = "memory_prompt_v1"

MEMORY_INSTRUCTIONS = """\
## Long-term memory

You have a long-term memory that persists across sessions with this user. \
The index below (memory.md) lists the memory files saved so far, with a \
one-line summary of each.

- Follow the preferences and rules saved in memory unless the user overrides \
them in this session.
- Before acting on anything that may depend on the user's preferences, past \
decisions or earlier work, read the relevant file with fetch_memory, or use \
search_memory.
- When the user states a lasting preference, rule, correction or fact (for \
example "never write scripts in /tmp"), save it at once with add_memory, in a \
file grouped by topic such as preferences/coding.md. Fix memory that turns out \
wrong or stale with update_memory or delete_memory."""


def render_memory_prompt(index: str) -> str:
    """The system-prompt section for a session: instructions, then the index.

    Memory text cannot close the tag early: a literal closing tag in it is defused.
    """
    body = index.strip().replace("</memory_index>", "<\\/memory_index>")
    return f"{MEMORY_INSTRUCTIONS}\n\n<memory_index>\n{body}\n</memory_index>\n"


MAX_STEP_CHARS = 100_000


def cap_step(content: str, limit: int = MAX_STEP_CHARS) -> str:
    """Cut a step's text to `limit` characters, saying how much was left out."""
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
    ) -> None:
        if not namespace or not namespace.strip():
            raise ValueError("namespace must be a non-empty string")
        self.namespace = namespace
        self.episodes = episodes
        self.files = files
        self.strict = strict
        self.max_step_chars = max_step_chars
        self._episode_id: UUID | None = None
        self._lock = asyncio.Lock()

    @property
    def episode_id(self) -> UUID | None:
        """The open episode, if a session is running."""
        return self._episode_id

    # ------------------------------------------------------------ session start

    async def memory_prompt(self) -> str:
        return render_memory_prompt(await self.files.index(self.namespace))

    async def on_session_start(self, metadata: dict[str, Any] | None = None) -> SessionStart:
        """Open an episode and return the memory prompt to put in the system prompt."""
        async with self._lock:
            if self._episode_id is not None:
                raise RuntimeError("a session is already running; end it first")
            episode = await self.episodes.open_episode(self.namespace, metadata)
            self._episode_id = episode.id
        return SessionStart(episode.id, await self.memory_prompt())

    async def _ensure_episode(self) -> UUID:
        async with self._lock:
            if self._episode_id is None:
                episode = await self.episodes.open_episode(self.namespace, {"auto_started": True})
                self._episode_id = episode.id
            return self._episode_id

    # ------------------------------------------------------------ step logger

    async def on_step(
        self, role: Role | str, content: str, metadata: dict[str, Any] | None = None
    ) -> None:
        """Log one step. Blank content is skipped; very long content is cut."""
        if not content or not content.strip():
            return
        content = cap_step(content, self.max_step_chars)
        try:
            role = Role(role)
            episode_id = await self._ensure_episode()
            await self.episodes.append_step(episode_id, role, content, metadata)
        except Exception:
            if self.strict:
                raise
            log.warning("could not log a %s step to memory", role, exc_info=True)

    async def on_tool_call(self, name: str, arguments: Any, *, call_id: str | None = None) -> None:
        body = json.dumps({"tool": name, "arguments": arguments}, ensure_ascii=False, default=str)
        await self.on_step(Role.TOOL_CALL, body, _tool_meta(name, call_id))

    async def on_tool_result(
        self, name: str, output: Any, *, call_id: str | None = None, is_error: bool = False
    ) -> None:
        text = output if isinstance(output, str) else json.dumps(output, default=str)
        meta = _tool_meta(name, call_id) | ({"is_error": True} if is_error else {})
        await self.on_step(Role.TOOL_RESULT, text, meta)

    # ------------------------------------------------------------ session end

    async def on_session_end(self, summary: str | None = None) -> Episode | None:
        """Close the episode. Returns it, or None if no session was running."""
        async with self._lock:
            episode_id, self._episode_id = self._episode_id, None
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


def _tool_meta(name: str, call_id: str | None) -> dict[str, Any]:
    return {"tool": name} | ({"call_id": call_id} if call_id else {})
