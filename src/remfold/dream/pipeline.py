"""A dream: extract, apply and consolidate for one namespace, logged as a run.

Only one dream runs per namespace at a time (a Postgres advisory lock held
for the whole dream); a second caller gets a report with `skipped` set.
The file changes and the marking of episodes as dreamed commit together,
so a failed dream leaves its episodes to be dreamed again. So does a session
the model gives no usable reply for: the others are dreamed without it.

In review mode a dream writes nothing: what it would do is saved as a proposal
(see `remfold.dream.review`), and no other dream runs until that is settled.
"""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from remfold.core.episodes import EpisodeStore
from remfold.core.files import FileBatch, FileStore, MemoryFile
from remfold.core.llm import ChatModel, LLMError
from remfold.dream.apply import ApplyResult, apply_ops
from remfold.dream.consolidate import (
    CONSOLIDATE_PROMPT_VERSION,
    SPLIT_CHARS,
    groups,
    needs_consolidation,
    propose_consolidation,
)
from remfold.dream.context import render_memory_for, session_batches, session_units, shown_in_full
from remfold.dream.extract import EXTRACT_PROMPT_VERSION, Finding, extract
from remfold.dream.ops import AddOp, Operation, UpdateOp
from remfold.dream.review import FileChange, changes_between, make_proposal
from remfold.dream.runs import DreamRun, DreamRunStore
from remfold.dream.write import WRITE_RULES_VERSION, fallback_op, findings_to_ops
from remfold.projects import known_projects, main_file, project_slug

PROMPT_VERSION = (
    f"{EXTRACT_PROMPT_VERSION}+user_v1+{WRITE_RULES_VERSION}+{CONSOLIDATE_PROMPT_VERSION}"
)
PROJECTS_VERSION = "projects_v2"  # added to it if sessions ran in projects


@dataclass
class DreamReport:
    namespace: str
    run: DreamRun | None = None
    episodes: list[UUID] = field(default_factory=list)
    unusable: dict[UUID, str] = field(default_factory=dict)  # sessions left out, and why
    findings: list[Finding] = field(default_factory=list)
    applied: ApplyResult | None = None
    consolidated: ApplyResult | None = None
    proposal: dict[str, Any] | None = None  # review mode: what is saved, and what it would do
    changes: list[FileChange] = field(default_factory=list)
    skipped: str | None = None  # why nothing ran: no new sessions, or another dream
    projects: frozenset[str] = frozenset()  # those that this memory's sessions ran in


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
        review: bool = False,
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
        self.review = review

    async def dream(
        self, namespace: str, *, consolidate: bool | None = None, review: bool | None = None
    ) -> DreamReport:
        """Dream over up to `max_episodes` closed, undreamed sessions.

        `consolidate`: None runs the consolidate pass when this dream changed
        memory or a file is too large; True always runs it (even with no new
        sessions); False never does.

        With `review` (default: as the Dreamer was made) memory is left as it is
        and the changes are saved as a proposal, to approve or discard.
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
            await self._dream(report, consolidate, self.review if review is None else review)
        return report

    async def _dream(self, report: DreamReport, consolidate: bool | None, review: bool) -> None:
        ns = report.namespace
        if await self.runs.pending(ns):
            report.skipped = "an earlier dream is waiting for `remfold review`"
            return
        episodes = await self.episodes.undreamed(ns, self.max_episodes)
        if not episodes and not consolidate:
            report.skipped = "no new sessions"
            return
        report.episodes = [e.id for e in episodes]
        async with self.pool.connection() as conn:
            report.projects = await known_projects(conn, ns)
        version = f"{PROMPT_VERSION}+{PROJECTS_VERSION}" if report.projects else PROMPT_VERSION
        run = await self.runs.start(ns, model=self.chat.model, prompt_version=version)
        report.run = run
        try:
            if episodes:
                await self._extract(report, run.id)
            if review:
                files = await self._preview(report, run.id)
            else:
                if episodes:
                    await self._apply(report, run.id)
                files = await self.files.list_files(ns)
        except Exception as exc:
            if isinstance(exc, LLMError):
                await self.runs.add_usage(run.id, exc.usage.tokens_in, exc.usage.tokens_out)
            report.run = await self.runs.finish(
                run.id, "failed", error=f"{type(exc).__name__}: {exc}"
            )
            if isinstance(exc, LLMError):
                return  # a model failure is expected now and then: logged, retried next time
            raise

        errors = [f"skipped session {ep}: {why}" for ep, why in report.unusable.items()]
        if consolidate or (
            consolidate is None and needs_consolidation(files, report.applied, self.split_chars)
        ):
            try:
                await self._consolidate(report, run.id, files, review, everything=bool(consolidate))
            except LLMError as exc:
                # The new facts are in; tidying can wait for the next dream.
                await self.runs.add_usage(run.id, exc.usage.tokens_in, exc.usage.tokens_out)
                errors.append(f"consolidate pass failed: {exc}")
            except Exception as exc:
                # Anything else is a bug or an outage: record it, so the run is
                # not left 'running' (which would also block its rollback).
                report.run = await self.runs.finish(
                    run.id, "failed", error=f"consolidate pass: {type(exc).__name__}: {exc}"
                )
                raise
        error = "; ".join(errors) or None
        if not review:
            report.run = await self.runs.finish(run.id, "succeeded", error=error)
            return
        rejected = [
            o.record() for r in (report.applied, report.consolidated) if r for o in r.rejected
        ]
        if report.changes and report.proposal:
            report.run = await self.runs.propose(
                run.id, report.proposal, episodes=report.episodes, rejected=rejected, error=error
            )
            return
        # Nothing to look at, so there is nothing to wait for either.
        async with self.files.batch(ns) as batch:
            await self._mark_dreamed(batch, report, run.id)
            await batch.conn.execute(
                "UPDATE dream_runs SET ops_rejected = %s WHERE id = %s", (Jsonb(rejected), run.id)
            )
        report.run = await self.runs.finish(run.id, "succeeded", error=error)

    async def _extract(self, report: DreamReport, run_id: UUID) -> None:
        ns = report.namespace
        files = await self.files.list_files(ns)
        units, memory = [], {}
        for episode_id in report.episodes:
            transcript = await self.episodes.fetch_transcript(ns, episode_id)
            project = project_slug(transcript.episode.metadata.get("cwd"))
            project_file = main_file(project, [f.path for f in files]) if project else None
            units += session_units(transcript, self.max_input_chars, project_file)
            memory[episode_id] = render_memory_for(
                transcript, files, self.memory_chars, project, report.projects
            )

        batches = session_batches(units, self.max_input_chars)
        extracted = await extract(
            self.chat, memory, batches, report.projects, [f.path for f in files]
        )
        await self.runs.add_usage(run_id, extracted.usage.tokens_in, extracted.usage.tokens_out)
        report.findings = extracted.findings
        report.unusable = extracted.failed
        report.episodes = [e for e in report.episodes if e not in extracted.failed]

    async def _apply(self, report: DreamReport, run_id: UUID) -> None:
        async with self.files.batch(report.namespace) as batch:
            await self._apply_findings(batch, report, run_id)
            await self._mark_dreamed(batch, report, run_id)

    async def _apply_findings(self, batch: FileBatch, report: DreamReport, run_id: UUID) -> None:
        # Against memory as it is now, under the lock: the model calls take
        # a while, and an agent may have changed the text a finding replaces.
        ops = findings_to_ops(report.findings, await batch.list_files(), report.projects)
        result = await apply_ops(
            self.files, report.namespace, ops, dream_run_id=run_id, batch=batch
        )
        # What a file could not take (it is full, or its path is a folder) is
        # kept elsewhere: these sessions are not read again.
        refused = [o.op for o in result.rejected if isinstance(o.op, AddOp | UpdateOp)]
        if again := fallback_op(refused, {f.path for f in await batch.list_files()}):
            second = await apply_ops(
                self.files,
                report.namespace,
                [again],
                dream_run_id=run_id,
                batch=batch,
                numbers=[len(ops)],
            )
            result = ApplyResult(result.outcomes + second.outcomes)
        report.applied = result

    @staticmethod
    async def _mark_dreamed(batch: FileBatch, report: DreamReport, run_id: UUID) -> None:
        await batch.conn.execute(
            "UPDATE episodes SET dreamed_at = now() WHERE id = ANY(%s) AND dreamed_at IS NULL",
            (report.episodes,),
        )
        await batch.conn.execute(
            "UPDATE dream_runs SET episodes_in = %s WHERE id = %s", (report.episodes, run_id)
        )

    async def _preview(
        self,
        report: DreamReport,
        run_id: UUID,
        ops: Sequence[Operation] = (),
        seen: Sequence[MemoryFile] | None = None,
    ) -> list[MemoryFile]:
        """Review mode: apply the findings and the consolidate pass's `ops`,
        note what they did, and roll it all back. Returns the files as they
        would have been."""
        async with self.files.batch(report.namespace, dry_run=True) as batch:
            before = await batch.list_files()
            await self._apply_findings(batch, report, run_id)
            assert report.applied is not None
            results = [report.applied]
            if ops:
                report.consolidated = await self._apply_consolidation(
                    report, run_id, ops, seen, batch
                )
                results.append(report.consolidated)
            after = await batch.list_files()
        report.proposal = make_proposal(before, results)
        report.changes = changes_between(before, after, results)
        return after

    async def _consolidate(
        self,
        report: DreamReport,
        run_id: UUID,
        files: list[MemoryFile],
        review: bool,
        *,
        everything: bool,
    ) -> None:
        if not files:
            return
        ops: list[Operation] = []
        seen: list[MemoryFile] = []
        for group in groups(
            files,
            report.applied,
            report.projects,
            split_chars=self.split_chars,
            everything=everything,
        ):
            proposal = await propose_consolidation(
                self.chat,
                group.files,
                group.applied,
                memory_chars=self.memory_chars,
                split_chars=self.split_chars,
                project=group.project,
                projects=report.projects,
            )
            await self.runs.add_usage(run_id, proposal.usage.tokens_in, proposal.usage.tokens_out)
            ops += proposal.ops
            seen += shown_in_full(group.files, self.memory_chars)
        if review:
            await self._preview(report, run_id, ops, seen)
        else:
            report.consolidated = await self._apply_consolidation(report, run_id, ops, seen)

    async def _apply_consolidation(
        self,
        report: DreamReport,
        run_id: UUID,
        ops: Sequence[Operation],
        seen: Sequence[MemoryFile] | None,
        batch: FileBatch | None = None,
    ) -> ApplyResult:
        return await apply_ops(
            self.files,
            report.namespace,
            ops,
            dream_run_id=run_id,
            batch=batch,
            stage="consolidate",
            seen=seen,
        )
