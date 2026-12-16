import asyncio
import time
from collections.abc import Sequence
from uuid import uuid4

import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.config import Settings
from remfold.core.db import open_pool
from remfold.core.embed_queue import STEPS, EmbeddingWorker
from remfold.core.episodes import EpisodeClosed, EpisodeNotFound, EpisodeStore, Role
from remfold.core.fakes import FakeEmbedder
from remfold.core.llm import EmbedKind, LLMError, get_embedder
from remfold.core.migrate import migrate
from tests.conftest import TEST_EMBEDDING_DIM as DIM


async def embedded_count(pool: AsyncConnectionPool, table: str = "steps") -> int:
    async with pool.connection() as conn:
        row = await (
            await conn.execute(f"SELECT count(*) FROM {table} WHERE embedding IS NOT NULL")
        ).fetchone()
    return row[0]


# ---------------------------------------------------------------- store


async def test_episode_lifecycle(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode("u1", {"harness": "test"})
    assert ep.is_open and ep.metadata == {"harness": "test"}

    s0 = await store.append_step(ep.id, Role.USER, "Never write scripts in /tmp")
    s1 = await store.append_step(ep.id, "tool_call", '{"tool": "add_memory"}', {"tool": "add"})
    s2 = await store.append_step(ep.id, Role.ASSISTANT, "Noted.")
    assert [s.seq for s in (s0, s1, s2)] == [0, 1, 2]
    assert s1.role is Role.TOOL_CALL and s1.metadata == {"tool": "add"}
    assert s0.namespace == "u1"

    closed = await store.close_episode(ep.id, summary="User set a /tmp rule.")
    assert not closed.is_open and closed.summary == "User set a /tmp rule."
    again = await store.close_episode(ep.id)
    assert again.ended_at == closed.ended_at and again.summary == closed.summary

    with pytest.raises(EpisodeClosed):
        await store.append_step(ep.id, Role.USER, "too late")
    assert [s.content for s in await store.list_steps(ep.id)] == [
        "Never write scripts in /tmp",
        '{"tool": "add_memory"}',
        "Noted.",
    ]


async def test_invalid_input_is_rejected(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    with pytest.raises(ValueError):
        await store.open_episode("  ")
    ep = await store.open_episode("u1")
    with pytest.raises(ValueError):
        await store.append_step(ep.id, "robot", "hi")
    with pytest.raises(EpisodeNotFound):
        await store.append_step(uuid4(), Role.USER, "hi")
    with pytest.raises(EpisodeNotFound):
        await store.get_episode(uuid4())


async def test_concurrent_appends_get_unique_sequential_seq(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode("u1")
    await asyncio.gather(*(store.append_step(ep.id, Role.USER, f"m{i}") for i in range(40)))
    assert [s.seq for s in await store.list_steps(ep.id)] == list(range(40))


# ---------------------------------------------------------------- embedding worker


class GatedEmbedder(FakeEmbedder):
    """Blocks every embed call until the gate opens."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.gate = asyncio.Event()

    async def embed(
        self, texts: Sequence[str], *, kind: EmbedKind = "document"
    ) -> list[list[float]]:
        await self.gate.wait()
        return await super().embed(texts, kind=kind)


async def test_appends_never_wait_for_embeddings(pool: AsyncConnectionPool) -> None:
    """Task 5's done check: 100 steps return at once, then all get embeddings."""
    embedder = GatedEmbedder(DIM)
    async with EmbeddingWorker(pool, embedder, poll_interval=60) as worker:
        store = EpisodeStore(pool, on_append=worker.notify)
        ep = await store.open_episode("u1")

        start = time.perf_counter()
        for i in range(100):
            await store.append_step(ep.id, Role.USER, f"step number {i} about topic {i % 7}")
        elapsed = time.perf_counter() - start

        assert await embedded_count(pool) == 0  # the embedder is still blocked
        assert elapsed < 5, f"100 appends took {elapsed:.1f}s"

        embedder.gate.set()
        async with asyncio.timeout(10):
            await worker.wait_idle()

    assert await embedded_count(pool) == 100
    async with pool.connection() as conn:
        rows = await (await conn.execute("SELECT content, embedding FROM steps")).fetchall()
    for content, vec in rows:
        assert vec.to_list() == pytest.approx(embedder.vector(content))


async def test_rows_logged_without_a_worker_are_embedded_later(
    pool: AsyncConnectionPool,
) -> None:
    store = EpisodeStore(pool)  # no worker running, as after a crash
    ep = await store.open_episode("u1")
    for i in range(5):
        await store.append_step(ep.id, Role.USER, f"message {i}")
    await store.append_step(ep.id, Role.TOOL_RESULT, "   ")  # blank: never embedded

    worker = EmbeddingWorker(pool, FakeEmbedder(DIM), batch_size=2)
    assert await worker.pending() == 5
    assert await worker.drain() == 5
    assert await worker.pending() == 0
    assert await worker.drain() == 0  # the blank step does not block the queue


async def test_long_text_is_truncated_before_embedding(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode("u1")
    await store.append_step(ep.id, Role.TOOL_RESULT, "x" * 20_000)
    embedder = FakeEmbedder(DIM)
    await EmbeddingWorker(pool, embedder, max_chars=100).drain()
    assert [len(t) for t in embedder.calls[0]] == [100]


async def test_two_workers_never_embed_a_row_twice(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode("u1")
    for i in range(40):
        await store.append_step(ep.id, Role.USER, f"m{i}")
    a, b = FakeEmbedder(DIM), FakeEmbedder(DIM)
    wa = EmbeddingWorker(pool, a, targets=(STEPS,), batch_size=5)
    wb = EmbeddingWorker(pool, b, targets=(STEPS,), batch_size=5)
    done = await asyncio.gather(wa.drain(), wb.drain())
    assert sum(done) == 40
    assert sum(len(c) for c in a.calls + b.calls) == 40


class FlakyEmbedder(FakeEmbedder):
    def __init__(self, dim: int, failures: int) -> None:
        super().__init__(dim)
        self.failures = failures

    async def embed(
        self, texts: Sequence[str], *, kind: EmbedKind = "document"
    ) -> list[list[float]]:
        if self.failures:
            self.failures -= 1
            raise LLMError("ollama is down")
        return await super().embed(texts, kind=kind)


async def test_worker_retries_when_the_model_is_down(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode("u1")
    await store.append_step(ep.id, Role.USER, "remember this")
    worker = EmbeddingWorker(pool, FlakyEmbedder(DIM, failures=2), min_backoff=0.01)
    async with worker:
        async with asyncio.timeout(5):
            await worker.wait_idle()
    assert await embedded_count(pool) == 1


async def test_worker_also_embeds_memory_chunks(pool: AsyncConnectionPool) -> None:
    async with pool.connection() as conn:
        fid = (
            await (
                await conn.execute(
                    "INSERT INTO memory_files (namespace, path, content) "
                    "VALUES ('u1', 'prefs.md', 'Never use /tmp') RETURNING id"
                )
            ).fetchone()
        )[0]
        await conn.execute(
            "INSERT INTO memory_chunks (file_id, namespace, line_start, line_end, text) "
            "VALUES (%s, 'u1', 1, 1, 'Never use /tmp')",
            (fid,),
        )
    assert await EmbeddingWorker(pool, FakeEmbedder(DIM)).drain() == 1
    assert await embedded_count(pool, "memory_chunks") == 1


@pytest.mark.live
async def test_live_ollama_embeds_logged_steps(db_url: str, ollama: Settings) -> None:
    settings = ollama
    migrate(db_url, settings.embedding_dim)
    live_pool = await open_pool(db_url)
    try:
        async with EmbeddingWorker(live_pool, get_embedder(settings)) as worker:
            store = EpisodeStore(live_pool, on_append=worker.notify)
            ep = await store.open_episode("u1")
            for i in range(100):
                await store.append_step(
                    ep.id, Role.USER, f"Message {i}: discussing project {i % 5}"
                )
            start = time.perf_counter()
            async with asyncio.timeout(120):
                await worker.wait_idle()
            print(
                f"\nembedded 100 steps with {settings.embedding_model} in "
                f"{time.perf_counter() - start:.1f}s after the last append"
            )
        assert await embedded_count(live_pool) == 100
    finally:
        await live_pool.close()
