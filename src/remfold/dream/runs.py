"""The `dream_runs` log: one row per dream, with what it read, did and cost."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

Status = Literal["running", "succeeded", "failed", "rolled_back", "proposed", "discarded"]


@dataclass(frozen=True)
class DreamRun:
    id: UUID
    namespace: str
    started_at: datetime
    finished_at: datetime | None
    status: Status
    episodes_in: list[UUID]
    ops_applied: list[dict[str, Any]]
    ops_rejected: list[dict[str, Any]]
    model: str | None
    prompt_version: str | None
    tokens_in: int
    tokens_out: int
    error: str | None
    proposal: dict[str, Any] | None = None  # for a dream in review; see `remfold.dream.review`


RUN_COLS = (
    "id, namespace, started_at, finished_at, status, episodes_in, ops_applied, ops_rejected, "
    "model, prompt_version, tokens_in, tokens_out, error, proposal"
)


class DreamRunNotFound(LookupError):
    pass


class DreamRunStore:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def start(
        self, namespace: str, *, model: str | None = None, prompt_version: str | None = None
    ) -> DreamRun:
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DreamRun))
            await cur.execute(
                f"INSERT INTO dream_runs (namespace, model, prompt_version) VALUES (%s, %s, %s) "
                f"RETURNING {RUN_COLS}",
                (namespace, model, prompt_version),
            )
            run = await cur.fetchone()
        assert run is not None
        return run

    async def add_usage(self, run_id: UUID, tokens_in: int, tokens_out: int) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "UPDATE dream_runs SET tokens_in = tokens_in + %s, tokens_out = tokens_out + %s "
                "WHERE id = %s",
                (tokens_in, tokens_out, run_id),
            )

    async def finish(self, run_id: UUID, status: Status, *, error: str | None = None) -> DreamRun:
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DreamRun))
            await cur.execute(
                f"UPDATE dream_runs SET status = %s, error = %s, finished_at = now() "
                f"WHERE id = %s RETURNING {RUN_COLS}",
                (status, error, run_id),
            )
            run = await cur.fetchone()
        if run is None:
            raise DreamRunNotFound(str(run_id))
        return run

    async def propose(
        self,
        run_id: UUID,
        proposal: dict[str, Any],
        *,
        episodes: list[UUID],
        rejected: list[dict[str, Any]],
        error: str | None = None,
    ) -> DreamRun:
        """Finish a run that wrote nothing: its operations wait for a review."""
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DreamRun))
            await cur.execute(
                "UPDATE dream_runs SET status = 'proposed', finished_at = now(), proposal = %s, "
                "episodes_in = %s, ops_rejected = %s, error = %s "
                f"WHERE id = %s RETURNING {RUN_COLS}",
                (Jsonb(proposal), episodes, Jsonb(rejected), error, run_id),
            )
            run = await cur.fetchone()
        if run is None:
            raise DreamRunNotFound(str(run_id))
        return run

    async def pending(self, namespace: str) -> DreamRun | None:
        """The dream waiting for review in `namespace`, if there is one."""
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DreamRun))
            await cur.execute(
                f"SELECT {RUN_COLS} FROM dream_runs WHERE namespace = %s AND status = 'proposed'",
                (namespace,),
            )
            return await cur.fetchone()

    async def get(self, run_id: UUID) -> DreamRun:
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DreamRun))
            await cur.execute(f"SELECT {RUN_COLS} FROM dream_runs WHERE id = %s", (run_id,))
            run = await cur.fetchone()
        if run is None:
            raise DreamRunNotFound(str(run_id))
        return run

    async def recent(self, namespace: str, limit: int = 20) -> list[DreamRun]:
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(DreamRun))
            await cur.execute(
                f"SELECT {RUN_COLS} FROM dream_runs WHERE namespace = %s "
                "ORDER BY started_at DESC LIMIT %s",
                (namespace, limit),
            )
            return await cur.fetchall()
