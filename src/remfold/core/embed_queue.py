"""Background embedding: fills in `embedding` for rows stored without one.

The tables are the queue. A batch is claimed with `FOR UPDATE SKIP LOCKED`, so
several workers (or processes) can run at once without embedding a row twice.
If the embedding model is down, the worker backs off and tries again; rows
wait in the table meanwhile, and nothing is lost.

A row the model rejects every time must not hold up the rest. When a batch
fails, its rows are retried one by one: if some succeed, the ones that failed
are set aside and retried later (`retry_failed_after`). If all fail, the other
tables are still tried: if rows there embed, the model is up and the failed
rows are set aside too; if not, it is probably down and the worker backs off.
"""

import asyncio
import contextlib
import logging
import math
import time
from dataclasses import dataclass

from pgvector import Vector
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from remfold.core.llm import Embedder, LLMError

log = logging.getLogger("remfold.embedding")


@dataclass(frozen=True)
class Target:
    table: str
    text_column: str


STEPS = Target("steps", "content")
CHUNKS = Target("memory_chunks", "text")

# Rows with at least one non-whitespace character. Postgres' btrim() only
# strips spaces, so it would let tabs and newlines through.
_HAS_TEXT = "{col} ~ '\\S'"


class NoneEmbedded(LLMError):
    """Every row of a batch failed: the model is down, or the rows are bad."""

    def __init__(self, row_ids: list[int], cause: LLMError) -> None:
        super().__init__(str(cause))
        self.row_ids = row_ids


class EmbeddingWorker:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        embedder: Embedder,
        *,
        targets: tuple[Target, ...] = (STEPS, CHUNKS),
        batch_size: int = 32,
        poll_interval: float = 5.0,
        min_backoff: float = 1.0,
        max_backoff: float = 60.0,
        max_chars: int = 8000,
        retry_failed_after: float = 600.0,
    ) -> None:
        self.pool = pool
        self.embedder = embedder
        self.targets = targets
        self.batch_size = batch_size
        self.poll_interval = poll_interval
        self.min_backoff = min_backoff
        self.max_backoff = max_backoff
        self.max_chars = max_chars
        self.retry_failed_after = retry_failed_after
        # Rows set aside per table: id -> monotonic time to retry (inf = never).
        self._set_aside: dict[str, dict[int, float]] = {}
        self._wake = asyncio.Event()
        self._idle = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------ one batch

    def _excluded(self, target: Target) -> list[int]:
        now = time.monotonic()
        aside = self._set_aside.setdefault(target.table, {})
        for row_id in [i for i, until in aside.items() if until <= now]:
            del aside[row_id]
        return list(aside)

    def _set_row_aside(self, target: Target, row_id: int, until: float, why: str) -> None:
        self._set_aside.setdefault(target.table, {})[row_id] = until
        log.warning("%s row %s set aside: %s", target.table, row_id, why)

    async def _embed_rows(
        self, target: Target, rows: list[tuple[int, str]]
    ) -> list[tuple[int, list[float]]]:
        """Embed rows, isolating any that fail on their own. Raises
        `NoneEmbedded` if all fail."""
        try:
            vectors = await self.embedder.embed([t for _, t in rows], kind="document")
            return [(row_id, v) for (row_id, _), v in zip(rows, vectors, strict=True)]
        except LLMError as exc:
            if len(rows) == 1:
                raise NoneEmbedded([rows[0][0]], exc) from exc
        done: list[tuple[int, list[float]]] = []
        failed: list[tuple[int, LLMError]] = []
        for row_id, text in rows:
            try:
                [vec] = await self.embedder.embed([text], kind="document")
                done.append((row_id, vec))
            except LLMError as exc:
                failed.append((row_id, exc))
        if not done:
            raise NoneEmbedded([row_id for row_id, _ in failed], failed[0][1])
        retry_at = time.monotonic() + self.retry_failed_after
        for row_id, exc in failed:
            self._set_row_aside(target, row_id, retry_at, str(exc))
        return done

    async def _run_batch(self, target: Target) -> tuple[int, int]:
        """Claim and embed one batch. Returns (rows claimed, rows embedded)."""
        claim = sql.SQL(
            "SELECT id, {col} FROM {table} "
            "WHERE embedding IS NULL AND " + _HAS_TEXT + " AND NOT (id = ANY(%s)) "
            "ORDER BY id LIMIT %s FOR UPDATE SKIP LOCKED"
        ).format(col=sql.Identifier(target.text_column), table=sql.Identifier(target.table))
        update = sql.SQL("UPDATE {table} SET embedding = %s WHERE id = %s").format(
            table=sql.Identifier(target.table)
        )
        async with self.pool.connection() as conn, conn.transaction():
            claimed = await (
                await conn.execute(claim, (self._excluded(target), self.batch_size))
            ).fetchall()
            rows: list[tuple[int, str]] = []
            for row_id, text in claimed:
                prepared = text.strip()[: self.max_chars]
                if prepared.strip():
                    rows.append((row_id, prepared))
                else:  # whitespace Postgres does not count as such, e.g. U+00A0
                    self._set_row_aside(target, row_id, math.inf, "no embeddable text")
            embedded = await self._embed_rows(target, rows) if rows else []
            if embedded:
                async with conn.cursor() as cur:
                    await cur.executemany(update, [(Vector(v), i) for i, v in embedded])
        return len(claimed), len(embedded)

    async def run_once(self, target: Target) -> int:
        """Embed one batch of rows from `target`. Returns how many rows were embedded."""
        return (await self._run_batch(target))[1]

    async def drain(self) -> int:
        """Embed everything pending, then return the number of rows embedded.

        A batch that fails whole does not stop the other tables. Its rows are
        set aside if anything else could be embedded; if nothing could, the
        model is taken to be down and the error is raised.
        """
        total = 0
        while True:
            progress = 0
            stuck: list[tuple[Target, NoneEmbedded]] = []
            for target in self.targets:
                try:
                    while True:
                        claimed, embedded = await self._run_batch(target)
                        progress += embedded
                        if not claimed:
                            break
                except NoneEmbedded as exc:
                    stuck.append((target, exc))
            total += progress
            if not stuck:
                return total
            if not progress:
                raise stuck[0][1]
            retry_at = time.monotonic() + self.retry_failed_after
            for target, exc in stuck:
                for row_id in exc.row_ids:
                    self._set_row_aside(target, row_id, retry_at, str(exc))

    async def pending(self) -> int:
        """Rows still waiting for an embedding, across all targets."""
        total = 0
        async with self.pool.connection() as conn:
            for t in self.targets:
                query = sql.SQL(
                    "SELECT count(*) FROM {table} WHERE embedding IS NULL AND " + _HAS_TEXT
                ).format(table=sql.Identifier(t.table), col=sql.Identifier(t.text_column))
                row = await (await conn.execute(query)).fetchone()
                total += row[0] if row else 0
        return total

    # ------------------------------------------------------------ background loop

    def notify(self) -> None:
        """Wake the loop now; new rows are waiting."""
        self._idle.clear()
        self._wake.set()

    async def _loop(self) -> None:
        backoff = self.min_backoff
        while True:
            self._wake.clear()
            try:
                await self.drain()
                backoff = self.min_backoff
                # A notify() during the drain means rows may have arrived after
                # their table was checked: go round again rather than report idle.
                if not self._wake.is_set():
                    self._idle.set()
                timeout = self.poll_interval
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning("embedding failed; retrying in %.0fs", backoff, exc_info=True)
                timeout, backoff = backoff, min(backoff * 2, self.max_backoff)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._idle.clear()
            self._task = asyncio.create_task(self._loop(), name="remfold-embedding-worker")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def wait_idle(self) -> None:
        """Wait until the running loop has nothing left to embed.

        Wrap it in `asyncio.timeout(...)` to bound the wait.
        """
        await self._idle.wait()

    async def __aenter__(self) -> "EmbeddingWorker":
        self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()
