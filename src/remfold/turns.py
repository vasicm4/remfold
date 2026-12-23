"""Log a session turn by turn, from what a harness's hooks are given.

Claude Code's transcript is read when a session ends (`remfold.claude_hooks`),
which gets all of it. Other harnesses keep theirs in formats of their own that
they don't promise to keep. But they all hand the prompt to the hook that runs
before a turn, and most hand the reply to the one after it. That is what is
logged here: what the user and the agent said, without the tool calls.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import psycopg

from remfold.core.episodes import EpisodeStore, Role, storable
from remfold.plugins import cap_step

# The same things by the names that different harnesses give them.
_SESSION = ("session_id", "sessionId", "conversation_id")
_REPLY = ("last_assistant_message", "prompt_response")


def _first(payload: dict[str, Any], names: tuple[str, ...]) -> str | None:
    values = (payload.get(name) for name in names)
    return next((v for v in values if isinstance(v, str) and v.strip()), None)


def session_of(payload: dict[str, Any]) -> str | None:
    return _first(payload, _SESSION)


def reply_of(payload: dict[str, Any]) -> str | None:
    """What the agent said at the end of its turn, if the harness tells."""
    return _first(payload, _REPLY)


class OneConnection:
    """Stands in for a pool, for a hook that needs one connection for a moment."""

    def __init__(self, conn: psycopg.AsyncConnection) -> None:
        self.conn = conn

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[psycopg.AsyncConnection]:
        yield self.conn


class TurnLog:
    """The session `session` of the harness `source`, in `namespace`."""

    def __init__(
        self,
        conn: psycopg.AsyncConnection,
        namespace: str,
        source: str,
        session: str,
        *,
        redact_secrets: bool = True,
    ) -> None:
        self.conn = conn
        self.namespace = namespace
        self.source, self.session = storable(source), storable(session)
        self.episodes = EpisodeStore(OneConnection(conn), redact_secrets=redact_secrets)  # type: ignore[arg-type]

    async def _lock(self) -> None:
        # Hooks of one session may run at once, and both find no episode.
        await self.conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended('remfold.turns:' || %s, 0))",
            (f"{self.namespace}:{self.source}:{self.session}",),
        )

    async def _latest(self) -> tuple[UUID, bool] | None:
        """The session's last episode, and whether it is still open."""
        row = await (
            await self.conn.execute(
                "SELECT id, ended_at IS NULL FROM episodes WHERE namespace = %s "
                "AND metadata->>'source' = %s AND metadata->>'session_id' = %s "
                "ORDER BY started_at DESC, ended_at DESC NULLS FIRST LIMIT 1 FOR UPDATE",
                (self.namespace, self.source, self.session),
            )
        ).fetchone()
        return (row[0], row[1]) if row else None

    async def add(self, role: Role, text: str, cwd: Any = None) -> bool:
        """Log one message. False if there is nothing new in it."""
        if not text.strip():
            return False
        text = cap_step(self.episodes.clean(text))
        async with self.conn.transaction():
            await self._lock()
            latest = await self._latest()
            if latest and latest[1]:
                episode = latest[0]
                if role is Role.ASSISTANT and await self._is_last(episode, role, text):
                    return False  # a hook may keep the agent going, and then run again
            else:
                metadata = {"source": self.source, "session_id": self.session, "cwd": cwd}
                if latest:  # resumed, or closed for being idle
                    metadata["continues"] = str(latest[0])
                episode = (await self.episodes.open_episode(self.namespace, metadata)).id
            await self.episodes.append_step(episode, role, text)
        return True

    async def _is_last(self, episode: UUID, role: Role, text: str) -> bool:
        row = await (
            await self.conn.execute(
                "SELECT role, content FROM steps WHERE episode_id = %s ORDER BY seq DESC LIMIT 1",
                (episode,),
            )
        ).fetchone()
        return row == (role.value, text)

    async def close(self) -> bool:
        """End the session, which makes it ready to be dreamed. False if none is open."""
        async with self.conn.transaction():
            await self._lock()
            latest = await self._latest()
            if not latest or not latest[1]:
                return False
            await self.episodes.close_episode(latest[0])
        return True
