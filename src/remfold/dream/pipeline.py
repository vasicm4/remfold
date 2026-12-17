"""A dream: extract, apply and consolidate for one namespace, logged as a run.

Only one dream runs per namespace at a time (a Postgres advisory lock held
for the whole dream); a second caller gets a report with `skipped` set.
The file changes and the marking of episodes as dreamed commit together,
so a failed dream leaves its episodes to be dreamed again.
"""

from dataclasses import dataclass, field
from uuid import UUID

from psycopg_pool import AsyncConnectionPool

from remfold.core.episodes import EpisodeStore
from remfold.core.files import FileStore
from remfold.core.llm import ChatModel, LLMError
from remfold.dream.apply import ApplyResult, apply_ops
from remfold.dream.context import batch_units, render_memory, session_units
from remfold.dream.extract import EXTRACT_PROMPT_VERSION, Finding, extract
from remfold.dream.runs import DreamRun, DreamRunStore
from remfold.dream.write import WRITE_RULES_VERSION, findings_to_ops

PROMPT_VERSION = f"{EXTRACT_PROMPT_VERSION}+{WRITE_RULES_VERSION}"


@dataclass
class DreamReport:
    namespace: str
    run: DreamRun | None = None
    episodes: list[UUID] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    applied: ApplyResult | None = None
    skipped: str | None = None  # why nothing ran: no new sessions, or another dream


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
    ) -> None:
        self.pool = pool
        self.chat = chat
        self.files = files or FileStore(pool)
        self.episodes = episodes or EpisodeStore(pool)
        self.runs = DreamRunStore(pool)
        self.max_input_chars = max_input_chars
        self.memory_chars = memory_chars
        self.max_episodes = max_episodes

    async def dream(self, namespace: str) -> DreamReport:
        """Dream over up to `max_episodes` closed, undreamed sessions."""
        report = DreamReport(namespace)
        async with self.pool.connection() as lock_conn:
            await lock_conn.set_autocommit(True)
            got = await (
                await lock_conn.execute(
                    "SELECT pg_try_advisory_lock(hashtextextended('remfold.dream:' || %s, 0))",
                    (namespace,),
                )
            ).fetchone()
            try:
                if not got or not got[0]:
                    report.skipped = "another dream is running for this namespace"
                    return report
                try:
                    # Holding the lock, any run still marked running was interrupted.
                    await lock_conn.execute(
                        "UPDATE dream_runs SET status = 'failed', finished_at = now(), "
                        "error = 'interrupted' WHERE namespace = %s AND status = 'running'",
                        (namespace,),
                    )
                    await self._dream(report)
                finally:
                    await lock_conn.execute(
                        "SELECT pg_advisory_unlock(hashtextextended('remfold.dream:' || %s, 0))",
                        (namespace,),
                    )
            finally:
                await lock_conn.set_autocommit(False)
        return report

    async def _dream(self, report: DreamReport) -> None:
        ns = report.namespace
        episodes = await self.episodes.undreamed(ns, self.max_episodes)
        if not episodes:
            report.skipped = "no new sessions"
            return
        report.episodes = [e.id for e in episodes]
        run = await self.runs.start(ns, model=self.chat.model, prompt_version=PROMPT_VERSION)
        report.run = run
        try:
            units = []
            for episode in episodes:
                transcript = await self.episodes.fetch_transcript(ns, episode.id)
                units += session_units(transcript, self.max_input_chars)
            memory_files = await self.files.list_files(ns)
            memory = render_memory(memory_files, self.memory_chars)

            extracted = await extract(self.chat, memory, batch_units(units, self.max_input_chars))
            await self.runs.add_usage(run.id, extracted.usage.tokens_in, extracted.usage.tokens_out)
            report.findings = extracted.findings

            ops = findings_to_ops(extracted.findings, memory_files)
            async with self.files.batch(ns) as batch:
                report.applied = await apply_ops(
                    self.files, ns, ops, dream_run_id=run.id, batch=batch
                )
                await batch.conn.execute(
                    "UPDATE episodes SET dreamed_at = now() "
                    "WHERE id = ANY(%s) AND dreamed_at IS NULL",
                    (report.episodes,),
                )
                await batch.conn.execute(
                    "UPDATE dream_runs SET episodes_in = %s WHERE id = %s",
                    (report.episodes, run.id),
                )
        except Exception as exc:
            report.run = await self.runs.finish(
                run.id, "failed", error=f"{type(exc).__name__}: {exc}"
            )
            if isinstance(exc, LLMError):
                return  # a model failure is expected now and then: logged, retried next time
            raise
        report.run = await self.runs.finish(run.id, "succeeded")
