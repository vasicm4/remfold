import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.core.files import FileStore, InvalidPath
from remfold.core.index import EMPTY_INDEX, INDEX_PATH, render_index, summarize


def test_summary_uses_title_and_first_entry() -> None:
    doc = "# Coding\n\n- Never write scripts in /tmp\n- Use ruff\n- Use uv"
    assert summarize(doc) == "Coding: Never write scripts in /tmp (+2 more)"
    assert summarize("- [x] ship v0.1") == "ship v0.1"
    assert summarize("# Only a title\n\n## And a subheading") == "Only a title"
    assert summarize("Plain text\nacross lines") == "Plain text"
    assert summarize("") == ""


def test_summary_is_clipped_to_one_short_line() -> None:
    long = summarize("# " + "T" * 300 + "\n\n- " + "word " * 100 + "\n- second")
    assert len(long) <= 160 and "\n" not in long
    assert long.endswith("(+1 more)") and "word" in long


def test_render_is_sorted_and_deterministic() -> None:
    text = render_index([("b.md", "B"), ("a/x.md", ""), ("a.md", "A")])
    assert text == (
        "# Memory index\n\n3 files. Fetch one by path for its full text.\n\n"
        "- a.md: A\n- a/x.md\n- b.md: B\n"
    )
    assert render_index([]) == EMPTY_INDEX


async def test_index_reflects_adds_updates_and_deletes(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    assert await store.index("u1") == EMPTY_INDEX

    await store.add("u1", "preferences/coding.md", "# Coding\n\n- Never use /tmp", reason="r")
    await store.add("u1", "projects/falcon.md", "Paused until the budget review.", reason="r")
    index = await store.index("u1")
    assert "2 files." in index
    assert "- preferences/coding.md: Coding: Never use /tmp\n" in index
    assert "- projects/falcon.md: Paused until the budget review.\n" in index

    await store.add("u1", "preferences/coding.md", "- Use ruff", reason="r")
    assert "Coding: Never use /tmp (+1 more)" in await store.index("u1")

    await store.delete("u1", "projects/falcon.md", reason="done")
    index = await store.index("u1")
    assert "falcon" not in index and "1 file." in index

    await store.delete("u1", "preferences/coding.md", reason="r")
    assert await store.index("u1") == EMPTY_INDEX


async def test_index_is_readable_but_not_writable(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    await store.add("u1", "a.md", "fact", reason="r")
    index = await store.read("u1", INDEX_PATH)
    assert index.content == await store.index("u1")
    assert [f.path for f in await store.list_files("u1")] == ["a.md"]
    assert await store.chunks("u1", INDEX_PATH) == []  # never a search hit
    assert await store.history("u1", INDEX_PATH) == []
    for path in (INDEX_PATH, "/memory.md", "memory.md/notes.md"):
        with pytest.raises(InvalidPath):
            await store.add("u1", path, "x", reason="r")
    with pytest.raises(InvalidPath):
        await store.delete("u1", INDEX_PATH, reason="r")


async def test_index_only_changes_when_its_text_does(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    await store.add("u1", "a.md", "# A\n\n- one", reason="r")
    v1 = (await store.read("u1", INDEX_PATH)).version
    await store.add("u1", "a.md", "- two", reason="r")  # summary changes: +1 more
    v2 = (await store.read("u1", INDEX_PATH)).version
    await store.update("u1", "a.md", "- two", "- deux", reason="r")  # summary unchanged
    v3 = (await store.read("u1", INDEX_PATH)).version
    assert (v1, v2, v3) == (1, 2, 2)


async def test_index_is_per_namespace(pool: AsyncConnectionPool) -> None:
    store = FileStore(pool)
    await store.add("u1", "mine.md", "x", reason="r")
    await store.add("u2", "theirs.md", "y", reason="r")
    assert "mine.md" in await store.index("u1") and "theirs" not in await store.index("u1")
    assert "theirs.md" in await store.index("u2") and "mine" not in await store.index("u2")
