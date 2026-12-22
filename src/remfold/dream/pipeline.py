"""A dream: extract, apply and consolidate for one namespace, logged as a run.

Only one dream runs per namespace at a time (a Postgres advisory lock held
for the whole dream); a second caller gets a report with `skipped` set.
The file changes and the marking of episodes as dreamed commit together,
so a failed dream leaves its episodes to be dreamed again. So does a session
the model gives no usable reply for: the others are dreamed without it.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from uuid import UUID

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from remfold.core.episodes import EpisodeStore
from remfold.core.files import FileStore, MemoryFile
from remfold.core.llm import ChatModel, LLMError
from remfold.dream.apply import ApplyResult, apply_ops
from remfold.dream.consolidate import (
    CONSOLIDATE_PROMPT_VERSION,
    SPLIT_CHARS,
    needs_consolidation,
    propose_consolidation,
)
from remfold.dream.context import render_memory, session_batches, session_units, shown_in_full
from remfold.dream.extract import EXTRACT_PROMPT_VERSION, Finding, extract
from remfold.dream.runs import DreamRun, DreamRunStore
from remfold.dream.write import WRITE_RULES_VERSION, findings_to_ops

PROMPT_VERSION = f"{EXTRACT_PROMPT_VERSION}+{WRITE_RULES_VERSION}+{CONSOLIDATE_PROMPT_VERSION}"


@dataclass
class DreamReport:
    namespace: str
    run: DreamRun | None = None
    episodes: list[UUID] = field(default_factory=list)
    unusable: dict[UUID, str] = field(default_factory=dict)  # sessions left out, and why
    findings: list[Finding] = field(default_factory=list)
    applied: ApplyResult | None = None
    consolidated: ApplyResult | None = None
    skipped: str | None = None  # why nothing ran: no new sessions, or another dream


@asynccontextmanager
async def dream_lock(
    pool: AsyncConnectionPool, namespace: str
) -> AsyncIterator[AsyncConnection | None]:
    """Hold `namespace`'s dream lock, so no dream runs in it meanwhile. Yields
    the connection holding it, or None if a dream (or a forget) already has it."""
    async with pool.connection() as conn:
        # The advisory lock is per session, so no transaction may wrap it.
        # The connection goes back to the pool as it came.
        autocommit = conn.autocommit
        await conn.set_autocommit(True)
        try:
            got = await (
                await conn.execute(
                    "SELECT pg_try_advisory_lock(hashtextextended('remfold.dream:' || %s, 0))",
                    (namespace,),
                )
            ).fetchone()
            if not got or not got[0]:
                yield None
                return
            try:
                yield conn
            finally:
                await conn.execute(
                    "SELECT pg_advisory_unlock(hashtextextended('remfold.dream:' || %s, 0))",
                    (namespace,),
                )
        finally:
            await conn.set_autocommit(autocommit)


class Dreamer:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        chat: ChatModel,
        *,
        files: FileStore | None = None,
        episodes: EpisodeStore | None = None,
        max_input_chars: int = 30_000,
        memory_chars: int = 20_000,
        max_episodes: int = 50,
        split_chars: int = SPLIT_CHARS,
    ) -> None:
        self.pool = pool
        self.chat = chat
        self.files = files or FileStore(pool)
        self.episodes = episodes or EpisodeStore(pool)
        self.runs = DreamRunStore(pool)
        self.max_input_chars = max_input_chars
        self.memory_chars = memory_chars
        self.max_episodes = max_episodes
        self.split_chars = split_chars

    async def dream(self, namespace: str, *, consolidate: bool | None = None) -> DreamReport:
        """Dream over up to `max_episodes` closed, undreamed sessions.

        `consolidate`: None runs the consolidate pass when this dream changed
        memory or a file is too large; True always runs it (even with no new
        sessions); False never does.
        """
        report = DreamReport(namespace)
        async with dream_lock(self.pool, namespace) as lock_conn:
            if lock_conn is None:
                report.skipped = "another dream is running for this namespace"
                return report
            # Holding the lock, any run still marked running was interrupted.
            await lock_conn.execute(
                "UPDATE dream_runs SET status = 'failed', finished_at = now(), "
                "error = 'interrupted' WHERE namespace = %s AND status = 'running'",
                (namespace,),
            )
            await self._dream(report, consolidate)
        return report

    async def _dream(self, report: DreamReport, consolidate: bool | None) -> None:
        ns = report.namespace
        episodes = await self.episodes.undreamed(ns, self.max_episodes)
        if not episodes and not consolidate:
            report.skipped = "no new sessions"
            return
        report.episodes = [e.id for e in episodes]
        run = await self.runs.start(ns, model=self.chat.model, prompt_version=PROMPT_VERSION)
        report.run = run
        try:
            if episodes:
                await self._extract_and_apply(report, run.id)
        except Exception as exc:
            report.run = await self.runs.finish(
                run.id, "failed", error=f"{type(exc).__name__}: {exc}"
            )
            if isinstance(exc, LLMError):
                return  # a model failure is expected now and then: logged, retried next time
            raise

        errors = [f"skipped session {ep}: {why}" for ep, why in report.unusable.items()]
        files = await self.files.list_files(ns)
        if consolidate or (
            consolidate is None and needs_consolidation(files, report.applied, self.split_chars)
        ):
            try:
                await self._consolidate(report, run.id, files)
            except LLMError as exc:
                # The new facts are in; tidying can wait for the next dream.
                errors.append(f"consolidate pass failed: {exc}")
            except Exception as exc:
                # Anything else is a bug or an outage: record it, so the run is
                # not left 'running' (which would also block its rollback).
                report.run = await self.runs.finish(
                    run.id, "failed", error=f"consolidate pass: {type(exc).__name__}: {exc}"
                )
                raise
        report.run = await self.runs.finish(run.id, "succeeded", error="; ".join(errors) or None)

    async def _extract_and_apply(self, report: DreamReport, run_id: UUID) -> None:
        ns = report.namespace
        units = []
        for episode_id in report.episodes:
            transcript = await self.episodes.fetch_transcript(ns, episode_id)
            units += session_units(transcript, self.max_input_chars)
        memory = render_memory(await self.files.list_files(ns), self.memory_chars)

        extracted = await extract(self.chat, memory, session_batches(units, self.max_input_chars))
        await self.runs.add_usage(run_id, extracted.usage.tokens_in, extracted.usage.tokens_out)
        report.findings = extracted.findings
        report.unusable = extracted.failed
        report.episodes = [e for e in report.episodes if e not in extracted.failed]

        async with self.files.batch(ns) as batch:
            # Against memory as it is now, under the lock: the model calls take
            # a while, and an agent may have changed the text a finding replaces.
            ops = findings_to_ops(extracted.findings, await batch.list_files())
            report.applied = await apply_ops(self.files, ns, ops, dream_run_id=run_id, batch=batch)
            await batch.conn.execute(
                "UPDATE episodes SET dreamed_at = now() WHERE id = ANY(%s) AND dreamed_at IS NULL",
                (report.episodes,),
            )
            await batch.conn.execute(
                "UPDATE dream_runs SET episodes_in = %s WHERE id = %s", (report.episodes, run_id)
            )

    async def _consolidate(
        self, report: DreamReport, run_id: UUID, files: list[MemoryFile]
    ) -> None:
        if not files:
            return
        proposal = await propose_consolidation(
            self.chat,
            files,
            report.applied,
            memory_chars=self.memory_chars,
            split_chars=self.split_chars,
        )
        await self.runs.add_usage(run_id, proposal.usage.tokens_in, proposal.usage.tokens_out)
        report.consolidated = await apply_ops(
            self.files,
            report.namespace,
            proposal.ops,
            dream_run_id=run_id,
            stage="consolidate",
            seen=shown_in_full(files, self.memory_chars),
        )
