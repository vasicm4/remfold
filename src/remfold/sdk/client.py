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
from typing import Any

from psycopg_pool import AsyncConnectionPool

from remfold.config import Settings, get_settings
from remfold.core.db import open_pool
from remfold.core.embed_queue import EmbeddingWorker
from remfold.core.episodes import EpisodeStore
from remfold.core.files import ChangedBy, FileStore
from remfold.core.llm import Embedder, get_embedder
from remfold.core.migrate import migrate
from remfold.core.search import Searcher
from remfold.plugins import MemoryPlugin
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
    ) -> None:
        """Wrap an open pool. Most callers want `Remfold.connect()` instead."""
        self.pool = pool
        self.embedder = embedder
        self.owns_pool = owns_pool
        self.worker = EmbeddingWorker(pool, embedder) if run_worker else None
        notify = self.worker.notify if self.worker else None
        self.episodes = EpisodeStore(pool, on_append=notify)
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
        return cls(pool, emb, run_worker=run_worker, owns_pool=True)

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
        return MemoryPlugin(namespace, episodes=self.episodes, files=self.files, **kwargs)

    async def flush(self) -> None:
        """Embed everything waiting, so it can be found by meaning straight away.

        Waits as long as the embedding model takes; wrap it in `asyncio.timeout()`
        to bound the wait.
        """
        if self.worker is None:
            await EmbeddingWorker(self.pool, self.embedder).drain()
            return
        self.worker.notify()
        await self.worker.wait_idle()

    async def close(self) -> None:
        if self.worker:
            await self.worker.stop()
        if self.owns_pool:
            await self.pool.close()

    async def __aenter__(self) -> "Remfold":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()
