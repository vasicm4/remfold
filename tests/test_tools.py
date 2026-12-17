import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.core.embed_queue import EmbeddingWorker
from remfold.core.episodes import EpisodeStore, Role
from remfold.core.fakes import FakeEmbedder
from remfold.core.files import ChangedBy, FileStore
from remfold.core.index import EMPTY_INDEX
from remfold.core.search import Searcher
from remfold.tools import TOOL_NAMES, TOOLS, MemoryTools, get_tool
from tests.conftest import TEST_EMBEDDING_DIM as DIM

RULE = "- Never write scripts in /tmp; use ./scratch"


def make_tools(pool: AsyncConnectionPool, namespace: str = "u1") -> MemoryTools:
    embedder = FakeEmbedder(DIM)
    return MemoryTools(
        namespace,
        files=FileStore(pool),
        episodes=EpisodeStore(pool),
        searcher=Searcher(pool, embedder),
    )


async def add_rule(tools: MemoryTools) -> None:
    out = await tools.call(
        "add_memory",
        {"path": "preferences/coding.md", "content": RULE, "reason": "user asked"},
    )
    assert not out.is_error, out.text


# ---------------------------------------------------------------- schemas


def test_every_tool_has_a_schema_and_description() -> None:
    assert TOOL_NAMES == (
        "search_memory",
        "fetch_memory",
        "add_memory",
        "update_memory",
        "delete_memory",
    )
    for spec in TOOLS:
        schema = spec.input_schema()
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert len(spec.description) > 40
        for name, prop in schema["properties"].items():
            assert prop.get("description"), (spec.name, name)
        assert "namespace" not in schema["properties"]  # never the agent's choice
    assert get_tool("add_memory").input_schema()["required"] == ["path", "content", "reason"]


# ---------------------------------------------------------------- add


async def test_add_memory_creates_then_appends(pool: AsyncConnectionPool) -> None:
    tools = make_tools(pool)
    await add_rule(tools)
    out = await tools.call(
        "add_memory",
        {"path": "/preferences/coding.md", "content": "- Use ruff", "reason": "r"},
    )
    assert out.text == "Saved preferences/coding.md (version 2)."
    file = await tools.files.read("u1", "preferences/coding.md")
    assert file.content == f"{RULE}\n- Use ruff\n"
    [v1, _] = await tools.files.history("u1", "preferences/coding.md")
    assert (v1.changed_by, v1.reason) == (ChangedBy.AGENT, "user asked")


# ---------------------------------------------------------------- update


async def test_update_memory_replaces_exact_text(pool: AsyncConnectionPool) -> None:
    tools = make_tools(pool)
    await add_rule(tools)
    out = await tools.call(
        "update_memory",
        {
            "path": "preferences/coding.md",
            "old_text": "./scratch",
            "new_text": "./tmp-scripts",
            "reason": "user changed the folder",
        },
    )
    assert out.text == "Updated preferences/coding.md (version 2)."
    assert "./tmp-scripts" in (await tools.files.read("u1", "preferences/coding.md")).content

    miss = await tools.call(
        "update_memory",
        {"path": "preferences/coding.md", "old_text": "nope", "new_text": "x", "reason": "r"},
    )
    assert miss.is_error and "not found in the file" in miss.text


# ---------------------------------------------------------------- delete


async def test_delete_memory_text_then_file(pool: AsyncConnectionPool) -> None:
    tools = make_tools(pool)
    await add_rule(tools)
    await tools.call(
        "add_memory", {"path": "preferences/coding.md", "content": "- B", "reason": "r"}
    )
    out = await tools.call(
        "delete_memory", {"path": "preferences/coding.md", "text": "- B", "reason": "stale"}
    )
    assert out.text == "Removed the text from preferences/coding.md (version 3)."
    out = await tools.call("delete_memory", {"path": "preferences/coding.md", "reason": "stale"})
    assert out.text == "Deleted preferences/coding.md."
    again = await tools.call("delete_memory", {"path": "preferences/coding.md", "reason": "r"})
    assert again.is_error and "no memory file" in again.text


# ---------------------------------------------------------------- search


async def test_search_memory_finds_files_and_sessions(pool: AsyncConnectionPool) -> None:
    tools = make_tools(pool)
    await add_rule(tools)
    ep = await tools.episodes.open_episode("u1")
    await tools.episodes.append_step(ep.id, Role.USER, "please never put scripts in /tmp")
    await EmbeddingWorker(pool, tools.searcher.embedder).drain()

    out = await tools.call("search_memory", {"query": "scripts tmp"})
    assert not out.is_error
    lines = out.text.splitlines()
    assert lines[0] == "2 matches for 'scripts tmp':"
    assert lines[1] == f"1. [file preferences/coding.md:1] {RULE}"
    assert lines[2].startswith(f"2. [session {ep.id}, step 0, user, ")

    derived = await tools.call("search_memory", {"query": "scripts", "scope": "derived"})
    assert "[session" not in derived.text
    # The vector side returns the nearest rows however far they are, so only an
    # empty namespace has no matches at all.
    none = await make_tools(pool, "empty").call("search_memory", {"query": "kubernetes"})
    assert none.text == "No memories match 'kubernetes'."


# ---------------------------------------------------------------- fetch


async def test_fetch_memory_by_path_index_folder_and_session(pool: AsyncConnectionPool) -> None:
    tools = make_tools(pool)
    assert (await tools.call("fetch_memory", {"path": "memory.md"})).text == EMPTY_INDEX
    await add_rule(tools)

    file = await tools.call("fetch_memory", {"path": "preferences/coding.md"})
    assert file.text.startswith("# file: preferences/coding.md (version 1, updated ")
    assert file.text.endswith(f"\n\n{RULE}\n")
    index = await tools.call("fetch_memory", {"path": "/memory.md"})
    assert "- preferences/coding.md: Never write scripts in /tmp; use ./scratch" in index.text
    for folder_path in ("preferences/", "preferences", "/preferences/"):
        folder = await tools.call("fetch_memory", {"path": folder_path})
        assert folder.text.splitlines() == [
            "preferences/ holds 1 file(s):",
            "- preferences/coding.md: Never write scripts in /tmp; use ./scratch",
        ], folder_path
    empty = await tools.call("fetch_memory", {"path": "projects/"})
    assert empty.is_error and "no memory files under 'projects/'" in empty.text

    ep = await tools.episodes.open_episode("u1")
    await tools.episodes.append_step(ep.id, Role.USER, "x" * 5000)
    session = await tools.call("fetch_memory", {"id": str(ep.id)})
    assert f"Session {ep.id}" in session.text and "[... 3000 more characters]" in session.text


async def test_fetch_memory_errors(pool: AsyncConnectionPool) -> None:
    tools = make_tools(pool)
    for args in ({}, {"id": "x", "path": "a.md"}):
        out = await tools.call("fetch_memory", args)
        assert out.is_error and "exactly one" in out.text
    for bad_id in ("not-a-uuid", "00000000-0000-0000-0000-000000000000"):
        out = await tools.call("fetch_memory", {"id": bad_id})
        assert out.is_error and out.text.startswith("No session with ID")
    out = await tools.call("fetch_memory", {"path": "missing.md"})
    assert out.is_error and "no memory file" in out.text


# ---------------------------------------------------------------- scoping and validation


async def test_tools_are_scoped_to_their_namespace(pool: AsyncConnectionPool) -> None:
    mine, theirs = make_tools(pool, "u1"), make_tools(pool, "u2")
    await add_rule(mine)
    ep = await mine.episodes.open_episode("u1")
    await mine.episodes.append_step(ep.id, Role.USER, "private scripts note")

    assert (await theirs.call("search_memory", {"query": "scripts"})).text.startswith("No ")
    assert (await theirs.call("fetch_memory", {"path": "preferences/coding.md"})).is_error
    assert (await theirs.call("fetch_memory", {"id": str(ep.id)})).is_error
    out = await theirs.call("delete_memory", {"path": "preferences/coding.md", "reason": "r"})
    assert out.is_error
    assert (await mine.files.read("u1", "preferences/coding.md")).version == 1


async def test_bad_arguments_come_back_as_errors(pool: AsyncConnectionPool) -> None:
    tools = make_tools(pool)
    cases = [
        ("add_memory", {"path": "a.md", "content": "x"}, "reason: Field required"),
        ("add_memory", {"path": "a.md", "content": "x", "reason": "r", "ns": "u2"}, "ns: Extra"),
        ("add_memory", {"path": "../a.md", "content": "x", "reason": "r"}, "'..'"),
        ("add_memory", {"path": "memory.md", "content": "x", "reason": "r"}, "generated"),
        ("search_memory", {"query": "x", "scope": "web"}, "scope:"),
        ("search_memory", {"query": "x", "k": 500}, "k:"),
        ("search_memory", {"query": "   "}, "query must not be empty"),
        ("remember", {}, "unknown tool"),
    ]
    for name, args, expected in cases:
        out = await tools.call(name, args)
        assert out.is_error and expected in out.text, (name, out.text)


def test_namespace_is_required() -> None:
    with pytest.raises(ValueError):
        MemoryTools(" ", files=None, episodes=None, searcher=None)  # type: ignore[arg-type]
