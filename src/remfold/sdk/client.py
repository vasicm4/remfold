"""The Remfold runtime: one database pool, the stores on it, and the embedding worker.

Everything an agent harness needs comes from here:

    async with await Remfold.connect() as memory:
        tools = memory.tools("alice")      # the five memory tools
        plugin = memory.plugin("alice")    # session start / step logger / session end

The MCP server and every SDK adapter are built on this class, so a memory
written through one is the same row the others read.
"""

import asyncio
import logging
import sqlite3
from collections.abc import Collection
from typing import Any
from uuid import UUID

from psycopg_pool import AsyncConnectionPool

from remfold.config import Settings, get_settings
from remfold.core.cache import CACHE_FILE, DiskCache
from remfold.core.db import open_pool
from remfold.core.embed_queue import EmbeddingWorker
from remfold.core.episodes import EpisodeStore
from remfold.core.files import ChangedBy, FileStore
from remfold.core.llm import ChatModel, Embedder, LLMError, get_chat_model, get_embedder
from remfold.core.migrate import migrate
from remfold.core.redact import Rewriter, SecretRedactor
from remfold.core.search import Searcher
from remfold.dream.pipeline import Dreamer, DreamReport
from remfold.dream.review import Review, approve, discard, review
from remfold.dream.runs import DreamRun
from remfold.forget import ForgetReport, Redactor, forget
from remfold.plugins import DEFAULT_INLINE_CHARS, MemoryPlugin, build_memory_prompt
from remfold.recall import Recalled, check_cutoffs, is_on, query_of, search
from remfold.tools import MemoryTools

log = logging.getLogger("remfold")


class Remfold:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        embedder: Embedder,
        *,
        run_worker: bool = True,
        owns_pool: bool = False,
        inline_chars: int = DEFAULT_INLINE_CHARS,
        settings: Settings | None = None,
    ) -> None:
        """Wrap an open pool. Most callers want `Remfold.connect()` instead."""
        self.settings = settings or get_settings()
        self.pool = pool
        self.inline_chars = inline_chars
        self.embedder = embedder
        self.owns_pool = owns_pool
        self.worker = EmbeddingWorker(pool, embedder) if run_worker else None
        notify = self.worker.notify if self.worker else None
        self.episodes = EpisodeStore(
            pool, on_append=notify, redact_secrets=self.settings.redact_secrets
        )
        self.files = FileStore(pool, on_write=notify)
        self.searcher = Searcher(pool, embedder)
        if self.worker:
            self.worker.start()

    @classmethod
    async def connect(
        cls,
        settings: Settings | None = None,
        *,
        database_url: str | None = None,
        embedder: Embedder | None = None,
        init_schema: bool = True,
        run_worker: bool = True,
        connect_timeout: float = 30.0,
    ) -> "Remfold":
        """Connect using settings (REMFOLD_* variables or .env).

        With `init_schema`, missing migrations are applied first (safe to run
        from several processes at once). With `run_worker`, new steps and file
        lines are embedded in the background while this client is open.
        """
        s = settings or get_settings()
        url = database_url or s.database_url
        emb = embedder or get_embedder(s)
        if init_schema:
            applied = await asyncio.to_thread(migrate, url, emb.dim)
            if applied:
                log.info("applied migrations: %s", ", ".join(applied))
        pool = await open_pool(url, connect_timeout=connect_timeout)
        return cls(
            pool,
            emb,
            run_worker=run_worker,
            owns_pool=True,
            inline_chars=s.inline_memory_chars,
            settings=s,
        )

    def tools(
        self, namespace: str, *, changed_by: ChangedBy | str = ChangedBy.AGENT
    ) -> MemoryTools:
        """The five memory tools, bound to `namespace`."""
        return MemoryTools(
            namespace,
            files=self.files,
            episodes=self.episodes,
            searcher=self.searcher,
            changed_by=changed_by,
        )

    def plugin(self, namespace: str, **kwargs: Any) -> MemoryPlugin:
        """Session hooks (memory prompt, step logger, session end) for `namespace`."""
        kwargs.setdefault("inline_chars", self.inline_chars)
        kwargs.setdefault("recall", self.recall)
        return MemoryPlugin(namespace, episodes=self.episodes, files=self.files, **kwargs)

    async def memory_prompt(self, namespace: str, *, cwd: str | None = None) -> str:
        """Instructions, the memory.md index and short files in full, for a system
        prompt. With `cwd`, for an agent that works in that folder: the files of
        its project are preferred, and those of others left out."""
        return await build_memory_prompt(self.files, namespace, self.inline_chars, cwd)

    async def recall(
        self,
        namespace: str,
        prompt: str,
        *,
        episodes: Collection[UUID] = (),
        shown: Collection[tuple[UUID, int]] = (),
        told: str = "",
        cwd: str | None = None,
    ) -> list[Recalled]:
        """What memory files and earlier sessions say about `prompt`: a
        `RecalledLine` for each entry of a file, then a `RecalledStep` for each
        message. Only what is closer to it than the cutoff, so often nothing.
        Leaves out `episodes` (the session that asks), the steps in `shown` and
        the entries in the text `told`, such as the memory prompt. With `cwd`,
        messages from other projects than that folder's only come if it has
        none, and entries of their files never. `remfold.recall.render` makes it
        text for the agent. In a session, use `recall` of the plugin or the
        adapter.
        """
        s = self.settings
        query = query_of(prompt, redact=s.redact_secrets)
        if query is None or not is_on(s):
            return []
        check_cutoffs(s, self.embedder.model)
        [vector] = await self.embedder.embed([query], kind="query")
        async with self.pool.connection() as conn:
            return await search(
                conn,
                s,
                namespace,
                query,
                vector,
                model=self.embedder.model,
                episodes=episodes,
                shown=shown,
                told=told,
                cwd=cwd,
            )

    def dreamer(self, chat: ChatModel | None = None) -> Dreamer:
        """A Dreamer on this runtime, with the dream model and limits from settings."""
        s = self.settings
        return Dreamer(
            self.pool,
            chat or get_chat_model(s, role="dream"),
            files=self.files,
            episodes=self.episodes,
            max_input_chars=s.dream_max_input_chars,
            memory_chars=s.dream_memory_chars,
            review=s.dream_review,
        )

    async def dream(
        self,
        namespace: str,
        *,
        consolidate: bool | None = None,
        review: bool | None = None,
        chat: ChatModel | None = None,
    ) -> DreamReport:
        """Dream now: fold the sessions not yet dreamed into `namespace`'s memory.

        With `review` (default: the `dream_review` setting) the changes are only
        proposed. See `review`, `approve_dream` and `discard_dream`.
        """
        return await self.dreamer(chat).dream(namespace, consolidate=consolidate, review=review)

    async def review(self, namespace: str) -> Review | None:
        """The dream waiting for review in `namespace`, with what it would change."""
        return await review(self.files, namespace)

    async def approve_dream(self, namespace: str, run_id: UUID | None = None) -> DreamRun:
        """Write the waiting dream's changes. Raises `NoProposal`, or
        `StaleProposal` if memory has changed under it. Pass the `run_id` of the
        dream that was reviewed, in case another one waits by now."""
        return await approve(self.files, namespace, run_id)

    async def discard_dream(
        self, namespace: str, run_id: UUID | None = None, *, redream: bool = False
    ) -> DreamRun:
        """Drop the waiting dream. Its sessions count as dreamed, unless `redream`."""
        return await discard(self.files, namespace, run_id, redream=redream)

    async def forget(
        self,
        namespace: str,
        *,
        text: str | None = None,
        session: UUID | None = None,
        secrets: bool = False,
        everything: bool = False,
        dry_run: bool = True,
    ) -> ForgetReport:
        """Erase a text, a session, secrets or everything from `namespace`, for good. With
        `dry_run`, the default, only report what would go. See `remfold.forget`.

        Texts and secrets are also removed from this machine's cache of model
        replies. The cache does not say whose a reply is, so the other two leave
        it alone.
        """
        report = await forget(
            self.files,
            namespace,
            text=text,
            session=session,
            secrets=secrets,
            everything=everything,
            dry_run=dry_run,
        )
        if not dry_run and self.worker:
            self.worker.notify()  # redacted text needs new embeddings
        if text is not None or secrets:
            secret = SecretRedactor() if text is None else None
            redactor = secret or Redactor(text or "")
            try:
                report.cache_entries = await asyncio.to_thread(
                    self._forget_cached, redactor, dry_run
                )
            except sqlite3.Error as exc:
                report.cache_error = str(exc)
            if secret:
                report.secrets.update(secret.found)
        return report

    def _forget_cached(self, redactor: Rewriter, dry_run: bool) -> int:
        directory = self.settings.cache_dir
        if directory is None or not (directory / CACHE_FILE).exists():
            return 0
        cache = DiskCache(directory)
        try:
            return cache.forget(redactor.found_in, dry_run=dry_run)
        finally:
            cache.close()

    async def flush(self, max_wait: float | None = 60.0) -> bool:
        """Embed everything waiting, so it can be found by meaning straight away.

        Returns False if that took longer than `max_wait` seconds (for example
        because the embedding model is down); the rows are embedded later.
        """
        try:
            async with asyncio.timeout(max_wait):
                if self.worker is None:
                    await EmbeddingWorker(self.pool, self.embedder).drain()
                else:
                    self.worker.notify()
                    await self.worker.wait_idle()
        except TimeoutError:
            log.warning("embeddings still pending after %ss; they will be done later", max_wait)
            return False
        except LLMError:
            log.warning("embedding model unavailable; rows will be embedded later", exc_info=True)
            return False
        return True

    async def close(self) -> None:
        if self.worker:
            await self.worker.stop()
        if self.owns_pool:
            await self.pool.close()

    async def __aenter__(self) -> "Remfold":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()
