"""Episodic memory: one episode per session, one append-only step per message,
tool call or result.

Appending never waits on embeddings. A step is stored with no embedding, and
`EmbeddingWorker` fills it in later. The table itself is the queue, so steps
logged just before a crash are embedded on the next start.
"""

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any, NamedTuple
from uuid import UUID

from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from remfold.core.redact import SecretRedactor


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"


@dataclass(frozen=True)
class Episode:
    id: UUID
    namespace: str
    started_at: datetime
    ended_at: datetime | None
    dreamed_at: datetime | None
    summary: str | None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.ended_at is None


@dataclass(frozen=True)
class Step:
    id: int
    episode_id: UUID
    namespace: str
    seq: int
    role: Role
    content: str
    metadata: dict[str, Any]
    created_at: datetime

    def __post_init__(self) -> None:
        # Rows from the database carry role as text.
        object.__setattr__(self, "role", Role(self.role))


@dataclass(frozen=True)
class Transcript:
    """A whole session: what `fetch_memory` returns for a session ID."""

    episode: Episode
    steps: list[Step]

    def render(self, max_step_chars: int | None = None) -> str:
        """Plain text for an agent's context: a header, then one line per step."""
        ep = self.episode
        ended = ep.ended_at.isoformat(timespec="seconds") if ep.ended_at else "still open"
        lines = [
            f"Session {ep.id}",
            f"Started {ep.started_at.isoformat(timespec='seconds')}; ended {ended}",
        ]
        if ep.summary:
            lines.append(f"Summary: {ep.summary}")
        lines.append("")
        for step in self.steps:
            text = step.content
            if max_step_chars is not None and len(text) > max_step_chars:
                text = (
                    text[:max_step_chars]
                    + f" [... {len(step.content) - max_step_chars} more characters]"
                )
            lines.append(f"[{step.seq}] {step.role.value}: {text}")
        return "\n".join(lines)


class NewStep(NamedTuple):
    """A step to store with `EpisodeStore.log_episode`."""

    role: Role | str
    content: str
    metadata: dict[str, Any] | None = None
    at: datetime | None = None  # when it happened; None means now


# What a Postgres text cannot hold: NUL (binary tool output) and lone surrogates
# (an emoji cut in half by a JavaScript client).
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")


def storable(value: Any) -> Any:
    """`value`, a text or a JSON value, with what Postgres cannot hold replaced."""
    if isinstance(value, str):
        return _UNSTORABLE.sub("\ufffd", value)
    if isinstance(value, dict):
        return {storable(k): storable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [storable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


class EpisodeNotFound(LookupError):
    pass


class EpisodeClosed(RuntimeError):
    pass


_EPISODE_COLS = "id, namespace, started_at, ended_at, dreamed_at, summary, metadata"
_STEP_COLS = "id, episode_id, namespace, seq, role, content, metadata, created_at"


def _check_namespace(namespace: str) -> None:
    if not namespace or not namespace.strip():
        raise ValueError("namespace must be a non-empty string")


class EpisodeStore:
    """Reads and writes episodes and steps.

    `on_append` is called after each step is stored; pass `EmbeddingWorker.notify`
    so the worker wakes at once rather than at its next poll.

    Secrets in what is stored are masked first (see `remfold.core.redact`),
    unless `redact_secrets` is off. It happens here so that no caller can miss it.
    """

    def __init__(
        self,
        pool: AsyncConnectionPool,
        *,
        on_append: Callable[[], None] | None = None,
        redact_secrets: bool = True,
    ) -> None:
        self.pool = pool
        self.on_append = on_append
        self.redact_secrets = redact_secrets

    def clean(self, value: Any) -> Any:
        """`value` (a text, or a JSON object of them) as it is stored. A caller
        that cuts long texts does this first: half a key is not recognised."""
        value = storable(value)
        return SecretRedactor().json(value) if self.redact_secrets else value

    async def open_episode(
        self,
        namespace: str,
        metadata: dict[str, Any] | None = None,
        *,
        started_at: datetime | None = None,
    ) -> Episode:
        """Start a session. `started_at` backdates it, for importing past
        conversations: dreaming dates what it learns from the session start."""
        _check_namespace(namespace)
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Episode))
            await cur.execute(
                f"INSERT INTO episodes (namespace, metadata, started_at) "
                f"VALUES (%s, %s, coalesce(%s, now())) RETURNING {_EPISODE_COLS}",
                (namespace, Jsonb(self.clean(metadata or {})), started_at),
            )
            episode = await cur.fetchone()
        assert episode is not None
        return episode

    async def append_step(
        self,
        episode_id: UUID,
        role: Role | str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> Step:
        """Store one step at the next `seq`. Safe to call concurrently on one episode."""
        role = Role(role)
        content, metadata = self.clean(content), self.clean(metadata or {})
        async with self.pool.connection() as conn, conn.transaction():
            # Locking the episode row serialises appends, so seq has no gaps or clashes.
            row = await (
                await conn.execute(
                    "SELECT namespace, ended_at FROM episodes WHERE id = %s FOR UPDATE",
                    (episode_id,),
                )
            ).fetchone()
            if row is None:
                raise EpisodeNotFound(str(episode_id))
            namespace, ended_at = row
            if ended_at is not None:
                raise EpisodeClosed(f"episode {episode_id} was closed at {ended_at}")
            cur = conn.cursor(row_factory=class_row(Step))
            await cur.execute(
                f"""
                INSERT INTO steps (episode_id, namespace, seq, role, content, metadata)
                SELECT %(ep)s, %(ns)s, coalesce(max(seq) + 1, 0), %(role)s, %(content)s, %(meta)s
                FROM steps WHERE episode_id = %(ep)s
                RETURNING {_STEP_COLS}
                """,
                {
                    "ep": episode_id,
                    "ns": namespace,
                    "role": role.value,
                    "content": content,
                    "meta": Jsonb(metadata),
                },
            )
            step = await cur.fetchone()
        assert step is not None
        if self.on_append:
            self.on_append()
        return step

    async def log_episode(
        self,
        namespace: str,
        steps: Sequence[NewStep | tuple[Role | str, str, dict[str, Any] | None]],
        metadata: dict[str, Any] | None = None,
        *,
        summary: str | None = None,
        dreamed: bool = False,
    ) -> Episode:
        """Store a finished session in one transaction: the episode, its steps
        and its close. All or nothing, so a caller that fails part-way (a hook
        that is killed) leaves no half session behind and can simply log it again.

        The session starts and ends with its first and last dated step, or now
        if none has a date: dreaming works out "yesterday" from its start.
        `dreamed` marks it as such, so it can be searched but no dream reads it.
        """
        _check_namespace(namespace)
        rows = [NewStep(*step) for step in steps]
        times = [step.at for step in rows if step.at is not None]
        async with self.pool.connection() as conn, conn.transaction():
            cur = conn.cursor(row_factory=class_row(Episode))
            await cur.execute(
                f"INSERT INTO episodes "
                f"(namespace, metadata, summary, started_at, ended_at, dreamed_at) "
                f"VALUES (%s, %s, %s, coalesce(%s, now()), coalesce(%s, now()), "
                f"CASE WHEN %s THEN now() END) RETURNING {_EPISODE_COLS}",
                (
                    namespace,
                    Jsonb(self.clean(metadata or {})),
                    self.clean(summary),
                    min(times, default=None),
                    max(times, default=None),
                    dreamed,
                ),
            )
            episode = await cur.fetchone()
            assert episode is not None
            async with conn.cursor() as steps_cur:
                await steps_cur.executemany(
                    "INSERT INTO steps "
                    "(episode_id, namespace, seq, role, content, metadata, created_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s, coalesce(%s, now()))",
                    [
                        (
                            episode.id,
                            namespace,
                            seq,
                            Role(step.role).value,
                            self.clean(step.content),
                            Jsonb(self.clean(step.metadata or {})),
                            step.at,
                        )
                        for seq, step in enumerate(rows)
                    ],
                )
        if rows and self.on_append:
            self.on_append()
        return episode

    async def close_episode(self, episode_id: UUID, summary: str | None = None) -> Episode:
        """End the episode, which makes it ready for the next dream. Closing twice is a no-op."""
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Episode))
            await cur.execute(
                f"""
                UPDATE episodes SET ended_at = now(), summary = coalesce(%s, summary)
                WHERE id = %s AND ended_at IS NULL
                RETURNING {_EPISODE_COLS}
                """,
                (self.clean(summary), episode_id),
            )
            episode = await cur.fetchone()
        return episode or await self.get_episode(episode_id)

    async def close_idle(self, idle: timedelta, namespace: str | None = None) -> list[UUID]:
        """Close episodes with no step for `idle` (agents that crashed or never
        ended their session), so dreaming can pick them up. Each ends at its
        last step. Returns the IDs closed."""
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    """
                    WITH idle AS (
                        SELECT e.id, coalesce(max(s.created_at), e.started_at) AS last_at
                        FROM episodes e LEFT JOIN steps s ON s.episode_id = e.id
                        WHERE e.ended_at IS NULL
                          AND (%(ns)s::text IS NULL OR e.namespace = %(ns)s::text)
                        GROUP BY e.id
                        HAVING coalesce(max(s.created_at), e.started_at) < now() - %(idle)s
                    )
                    UPDATE episodes e
                    SET ended_at = greatest(idle.last_at, e.started_at),
                        metadata = e.metadata || '{"closed_by": "idle timeout"}'::jsonb
                    FROM idle WHERE e.id = idle.id AND e.ended_at IS NULL
                    RETURNING e.id
                    """,
                    {"ns": namespace, "idle": idle},
                )
            ).fetchall()
        return [r[0] for r in rows]

    async def undreamed_namespaces(self) -> list[str]:
        """Namespaces with closed episodes waiting for a dream."""
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT DISTINCT namespace FROM episodes "
                    "WHERE ended_at IS NOT NULL AND dreamed_at IS NULL ORDER BY namespace"
                )
            ).fetchall()
        return [r[0] for r in rows]

    async def undreamed(self, namespace: str, limit: int = 100) -> list[Episode]:
        """Closed episodes not yet dreamed, oldest first."""
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Episode))
            await cur.execute(
                f"SELECT {_EPISODE_COLS} FROM episodes WHERE namespace = %s "
                "AND ended_at IS NOT NULL AND dreamed_at IS NULL "
                "ORDER BY ended_at, id LIMIT %s",
                (namespace, limit),
            )
            return await cur.fetchall()

    async def get_episode(self, episode_id: UUID) -> Episode:
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Episode))
            await cur.execute(f"SELECT {_EPISODE_COLS} FROM episodes WHERE id = %s", (episode_id,))
            episode = await cur.fetchone()
        if episode is None:
            raise EpisodeNotFound(str(episode_id))
        return episode

    async def fetch_transcript(self, namespace: str, episode_id: UUID) -> Transcript:
        """The full session, if it belongs to `namespace`. Another user's session
        is reported as not found, so its existence does not leak."""
        episode = await self.get_episode(episode_id)
        if episode.namespace != namespace:
            raise EpisodeNotFound(str(episode_id))
        return Transcript(episode, await self.list_steps(episode_id))

    async def list_steps(self, episode_id: UUID) -> list[Step]:
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Step))
            await cur.execute(
                f"SELECT {_STEP_COLS} FROM steps WHERE episode_id = %s ORDER BY seq",
                (episode_id,),
            )
            return await cur.fetchall()
