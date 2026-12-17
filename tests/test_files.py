import asyncio
from uuid import uuid4

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.core.embed_queue import CHUNKS, EmbeddingWorker
from remfold.core.fakes import FakeEmbedder
from remfold.core.files import (
    AmbiguousText,
    ChangedBy,
    FileExists,
    FileNotFound,
    FileStore,
    FileTooLarge,
    InvalidPath,
    Op,
    TextNotFound,
    VersionConflict,
    normalize_path,
)
from tests.conftest import TEST_EMBEDDING_DIM as DIM

PREFS = "preferences/coding.md"


async def chunk_texts(store: FileStore, path: str, ns: str = "u1") -> list[tuple[int, str]]:
    return [(c.line_start, c.text) for c in await store.chunks(ns, path)]


# ---------------------------------------------------------------- done check


async def test_history_and_chunks_after_a_series_of_edits(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    f = await store.add("u1", PREFS, "# Coding\n\n- Never write scripts in /tmp", reason="r1")
    assert (f.version, f.content) == (1, "# Coding\n\n- Never write scripts in /tmp\n")

    f = await store.add("u1", PREFS, "- Use ruff for linting", reason="r2")
    f = await store.update(
        "u1", PREFS, "- Use ruff for linting", "- Use ruff and mypy", reason="r3"
    )
    f = await store.delete("u1", PREFS, "- Never write scripts in /tmp", reason="r4")
    assert f.version == 4
    assert f.content == "# Coding\n\n- Use ruff and mypy\n"

    history = await store.history("u1", PREFS)
    assert [(v.version, v.op, v.reason) for v in history] == [
        (1, Op.ADD, "r1"),
        (2, Op.ADD, "r2"),
        (3, Op.UPDATE, "r3"),
        (4, Op.DELETE, "r4"),
    ]
    assert all(v.changed_by is ChangedBy.AGENT for v in history)
    assert history[1].content == (
        "# Coding\n\n- Never write scripts in /tmp\n- Use ruff for linting\n"
    )
    assert history[-1].content == f.content
    assert await chunk_texts(store, PREFS) == [(1, "# Coding"), (3, "- Use ruff and mypy")]


async def test_delete_and_recreate_keeps_one_history(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    first = await store.add("u1", "a.md", "one", reason="create")
    gone = await store.delete("u1", "a.md", reason="obsolete")
    assert gone.is_deleted and gone.version == 2 and gone.content == ""
    with pytest.raises(FileNotFound):
        await store.read("u1", "a.md")
    assert await store.list_files("u1") == []
    async with pool.connection() as conn:
        row = await (await conn.execute("SELECT count(*) FROM memory_chunks")).fetchone()
    assert row[0] == 0  # a deleted file is not searchable

    again = await store.add("u1", "a.md", "two", reason="back")
    assert again.id != first.id and again.version == 1
    history = await store.history("u1", "a.md")
    assert [(v.op, v.content) for v in history] == [
        (Op.ADD, "one\n"),
        (Op.DELETE, ""),
        (Op.ADD, "two\n"),
    ]


async def test_removing_the_last_text_removes_the_file(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    await store.add("u1", "a.md", "- only fact", reason="r")
    f = await store.delete("u1", "a.md", "- only fact", reason="stale")
    assert f.is_deleted
    await store.add("u1", "b.md", "- x", reason="r")
    f = await store.update("u1", "b.md", "- x", "", reason="emptied")
    assert f.is_deleted
    assert (await store.history("u1", "b.md"))[-1].op is Op.DELETE


# ---------------------------------------------------------------- semantics


async def test_unchanged_write_makes_no_version(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    f1 = await store.write("u1", "a.md", "same\n", reason="r")
    f2 = await store.write("u1", "a.md", "same", reason="again")
    f3 = await store.update("u1", "a.md", "same", "same", reason="noop")
    assert f1.version == f2.version == f3.version == 1
    assert len(await store.history("u1", "a.md")) == 1


async def test_write_replaces_and_records_the_op(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    run = await _dream_run(pool)
    await store.write("u1", "p.md", "v1", reason="r")
    f = await store.write(
        "u1", "p.md", "v2", reason="merged", changed_by="dream", op="merge", dream_run_id=run
    )
    [_, v2] = await store.history("u1", "p.md")
    assert (f.content, v2.op, v2.changed_by, v2.dream_run_id) == (
        "v2\n",
        Op.MERGE,
        ChangedBy.DREAM,
        run,
    )
    with pytest.raises(FileNotFound):
        await store.write("u1", "missing.md", "x", reason="r", create=False)
    with pytest.raises(ValueError):
        await store.write("u1", "p.md", "v3", reason="r", op="delete")


async def test_update_keeps_line_structure(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    await store.add("u1", "a.md", "- a\n- b\n- c", reason="r")
    # new_text with a stray final newline must not add a blank line ...
    f = await store.update("u1", "a.md", "- b", "- B\n", reason="r")
    assert f.content == "- a\n- B\n- c\n"
    # ... and old_text with one must not join the next line on.
    f = await store.update("u1", "a.md", "- B\n", "- b2", reason="r")
    assert f.content == "- a\n- b2\n- c\n"
    # Surrounding whitespace in old_text is forgiven.
    f = await store.update("u1", "a.md", "  - c  \n", "- c2", reason="r")
    assert f.content == "- a\n- b2\n- c2\n"


async def test_text_must_match_exactly_once(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    await store.add("u1", "a.md", "- use x\n- use x later", reason="r")
    with pytest.raises(AmbiguousText):
        await store.update("u1", "a.md", "use x", "use y", reason="r")
    with pytest.raises(TextNotFound):
        await store.delete("u1", "a.md", "use z", reason="r")
    with pytest.raises(FileNotFound):
        await store.update("u1", "nope.md", "a", "b", reason="r")
    with pytest.raises(FileNotFound):
        await store.delete("u1", "nope.md", reason="r")
    assert len(await store.history("u1", "a.md")) == 1  # failed edits wrote nothing


async def test_partial_line_delete(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    await store.add("u1", "a.md", "- keep this, drop that\n- next", reason="r")
    f = await store.delete("u1", "a.md", ", drop that", reason="r")
    assert f.content == "- keep this\n- next\n"


async def test_expected_version_guards_concurrent_edits(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    with pytest.raises(VersionConflict):
        await store.add("u1", "a.md", "x", reason="r", expected_version=1)
    f = await store.add("u1", "a.md", "x", reason="r", expected_version=0)
    await store.add("u1", "a.md", "y", reason="r", expected_version=f.version)
    with pytest.raises(VersionConflict):
        await store.add("u1", "a.md", "z", reason="r", expected_version=f.version)


async def test_concurrent_appends_lose_nothing(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    await asyncio.gather(*(store.add("u1", "log.md", f"- fact {i}", reason="r") for i in range(20)))
    f = await store.read("u1", "log.md")
    assert f.version == 20 and len(f.content.splitlines()) == 20
    assert [v.version for v in await store.history("u1", "log.md")] == list(range(1, 21))


async def test_namespaces_are_separate(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    await store.add("u1", "a.md", "mine", reason="r")
    with pytest.raises(FileNotFound):
        await store.read("u2", "a.md")
    await store.add("u2", "a.md", "theirs", reason="r")
    assert (await store.read("u1", "a.md")).content == "mine\n"
    assert await store.history("u2", "a.md") != await store.history("u1", "a.md")


async def test_list_files_by_folder(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    for path in ("projects/b.md", "projects/a.md", "prefs.md"):
        await store.add("u1", path, "x", reason="r")
    assert [f.path for f in await store.list_files("u1")] == [
        "prefs.md",
        "projects/a.md",
        "projects/b.md",
    ]
    assert [f.path for f in await store.list_files("u1", "/projects/")] == [
        "projects/a.md",
        "projects/b.md",
    ]


async def test_file_and_folder_cannot_share_a_path(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    await store.add("u1", "projects", "x", reason="r")
    with pytest.raises(FileExists):
        await store.add("u1", "projects/a.md", "x", reason="r")
    await store.add("u1", "notes/a.md", "x", reason="r")
    with pytest.raises(FileExists):
        await store.add("u1", "notes", "x", reason="r")
    await store.add("u1", "notes.md", "x", reason="r")  # a sibling name is fine


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("/prefs.md", "prefs.md"),
        ("  a/b.md ", "a/b.md"),
        ("Projects/Q4 plan.md", "Projects/Q4 plan.md"),
    ],
)
def test_paths_are_normalized(raw: str, expected: str) -> None:
    assert normalize_path(raw) == expected


@pytest.mark.parametrize(
    "bad", ["", "/", "a//b", "a/", "../x", "a/../b", "a/./b", "a\\b", "a\tb", "a/ b", "x" * 256]
)
def test_bad_paths_are_refused(bad: str) -> None:
    with pytest.raises(InvalidPath):
        normalize_path(bad)


async def test_bad_writes_are_refused(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool, max_file_chars=50)
    with pytest.raises(ValueError):
        await store.add("u1", "a.md", "   \n ", reason="r")
    with pytest.raises(ValueError):
        await store.add("u1", "a.md", "x", reason="  ")
    with pytest.raises(ValueError):
        await store.add("u1", "a.md", "nul\x00", reason="r")
    with pytest.raises(ValueError):
        await store.add("  ", "a.md", "x", reason="r")
    with pytest.raises(ValueError):
        await store.add("u1", "a.md", "x", reason="r", changed_by="dream")
    with pytest.raises(ValueError):
        await store.add("u1", "a.md", "x", reason="r", dream_run_id=uuid4())
    with pytest.raises(ValueError):
        await store.add("u1", "a.md", "x", reason="r", changed_by="robot")
    with pytest.raises(FileTooLarge):
        await store.add("u1", "a.md", "y" * 60, reason="r")
    assert await store.list_files("u1") == []


async def test_versions_cannot_be_rewritten(pool: AsyncConnectionPool) -> None:
    await FileStore(pool).add("u1", "a.md", "x", reason="r")
    async with pool.connection() as conn:
        with pytest.raises(psycopg.errors.RaiseException):
            await conn.execute("UPDATE file_versions SET reason = 'forged'")


# ---------------------------------------------------------------- embeddings


async def test_chunks_are_embedded_and_unchanged_ones_keep_their_vectors(
    pool: AsyncConnectionPool,
) -> None:
    embedder = FakeEmbedder(DIM)
    worker = EmbeddingWorker(pool, embedder, targets=(CHUNKS,))
    notified: list[int] = []
    store = FileStore(pool, on_write=lambda: notified.append(1))
    await store.add("u1", "a.md", "- alpha fact\n- beta fact", reason="r")
    assert notified == [1]
    assert await worker.drain() == 2
    assert all(c.embedded for c in await store.chunks("u1", "a.md"))

    embedder.calls.clear()
    await store.add("u1", "a.md", "- gamma fact", reason="r")
    chunks = await store.chunks("u1", "a.md")
    assert [c.embedded for c in chunks] == [True, True, False]
    assert await worker.drain() == 1
    assert embedder.calls == [["- gamma fact"]]


async def _dream_run(pool: AsyncConnectionPool):
    async with pool.connection() as conn:
        row = await (
            await conn.execute("INSERT INTO dream_runs (namespace) VALUES ('u1') RETURNING id")
        ).fetchone()
    return row[0]
