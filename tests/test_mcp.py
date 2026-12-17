import io
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
import pytest
from mcp import Client
from psycopg_pool import AsyncConnectionPool

from remfold.claude_hooks import parse_transcript
from remfold.cli import main
from remfold.config import get_settings
from remfold.core.episodes import Role
from remfold.core.fakes import FakeEmbedder
from remfold.mcp_server import INSTRUCTIONS, build_server
from remfold.sdk.client import Remfold
from remfold.tools import TOOLS
from tests.conftest import TEST_EMBEDDING_DIM as DIM


def server_for(pool: AsyncConnectionPool, namespace: str = "u1"):
    @asynccontextmanager
    async def connect() -> AsyncIterator[Remfold]:
        memory = Remfold(pool, FakeEmbedder(DIM))
        try:
            yield memory
        finally:
            await memory.close()  # stops the worker; the test owns the pool

    return build_server(namespace, connect)


def text(result) -> str:
    return "".join(c.text for c in result.content)


# ---------------------------------------------------------------- MCP server


async def test_tools_are_listed_with_the_shared_schemas(pool: AsyncConnectionPool) -> None:
    async with Client(server_for(pool)) as client:
        assert client.instructions == INSTRUCTIONS
        listed = {t.name: t for t in (await client.list_tools()).tools}
    assert list(listed) == [spec.name for spec in TOOLS]
    for spec in TOOLS:
        tool, expected = listed[spec.name], spec.input_schema()
        assert tool.description == spec.description
        assert set(tool.input_schema.get("required", [])) == set(expected.get("required", []))
        for name, prop in expected["properties"].items():
            got = tool.input_schema["properties"][name]
            for key in ("type", "anyOf", "enum", "minLength", "minimum", "maximum", "default"):
                assert got.get(key) == prop.get(key), (spec.name, name, key)
            assert got["description"] == prop["description"]
    assert listed["search_memory"].annotations.read_only_hint is True
    assert listed["add_memory"].annotations.read_only_hint is False


async def test_add_then_search_through_mcp(pool: AsyncConnectionPool) -> None:
    async with Client(server_for(pool)) as client:
        added = await client.call_tool(
            "add_memory",
            {
                "path": "preferences/coding.md",
                "content": "- Never write scripts in /tmp; use ./scratch",
                "reason": "user asked",
            },
        )
        assert not added.is_error and text(added) == "Saved preferences/coding.md (version 1)."

        found = await client.call_tool("search_memory", {"query": "where do scripts go? tmp"})
        assert "[file preferences/coding.md:1] - Never write scripts in /tmp" in text(found)

        fetched = await client.call_tool("fetch_memory", {"path": "preferences/coding.md"})
        assert text(fetched).endswith("- Never write scripts in /tmp; use ./scratch\n")

        index = await client.read_resource("memory://index")
        assert "- preferences/coding.md: Never write scripts in /tmp" in index.contents[0].text
        prompt = (await client.get_prompt("memory")).messages[0].content.text
        assert "<memory_index>" in prompt
        assert "## preferences/coding.md\n\n- Never write scripts in /tmp" in prompt

        await client.call_tool(
            "update_memory",
            {
                "path": "preferences/coding.md",
                "old_text": "./scratch",
                "new_text": "./tools",
                "reason": "changed",
            },
        )
        deleted = await client.call_tool(
            "delete_memory", {"path": "preferences/coding.md", "reason": "obsolete"}
        )
        assert text(deleted) == "Deleted preferences/coding.md."


async def test_tool_errors_reach_the_client(pool: AsyncConnectionPool) -> None:
    async with Client(server_for(pool)) as client:
        missing = await client.call_tool("fetch_memory", {"path": "nope.md"})
        assert missing.is_error and "no memory file at 'nope.md'" in text(missing)
        both = await client.call_tool("fetch_memory", {"path": "a.md", "id": "x"})
        assert both.is_error and "exactly one" in text(both)
        bad = await client.call_tool("search_memory", {"query": "x", "scope": "web"})
        assert bad.is_error


async def test_server_is_bound_to_its_namespace(pool: AsyncConnectionPool) -> None:
    async with Client(server_for(pool, "u1")) as client:
        await client.call_tool("add_memory", {"path": "a.md", "content": "secret", "reason": "r"})
    async with Client(server_for(pool, "u2")) as client:
        assert (await client.call_tool("fetch_memory", {"path": "a.md"})).is_error
        found = await client.call_tool("search_memory", {"query": "secret"})
        assert text(found) == "No memories match 'secret'."


# ---------------------------------------------------------------- transcript parsing


def jl(*records: dict) -> list[str]:
    return [json.dumps(r) for r in records]


TRANSCRIPT = jl(
    {"type": "summary", "summary": "x"},
    {"type": "user", "message": {"role": "user", "content": "never write scripts in /tmp"}},
    {
        "type": "user",
        "isMeta": True,
        "message": {"role": "user", "content": "<local-command-caveat>meta</local-command-caveat>"},
    },
    {"type": "user", "message": {"role": "user", "content": "<command-name>/clear</command-name>"}},
    {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "Saving that."},
                {
                    "type": "tool_use",
                    "id": "tu1",
                    "name": "mcp__remfold__add_memory",
                    "input": {"path": "preferences/coding.md"},
                },
            ],
        },
    },
    {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tu1",
                    "content": [{"type": "text", "text": "Saved preferences/coding.md"}],
                }
            ],
        },
    },
    {
        "type": "assistant",
        "isSidechain": True,
        "message": {"role": "assistant", "content": [{"type": "text", "text": "subagent"}]},
    },
    {"type": "api-request-blob", "message": {"role": "assistant", "content": "dup"}},
)


def test_transcript_parsing_keeps_the_main_conversation() -> None:
    steps = parse_transcript([*TRANSCRIPT, "not json"])
    assert [(s.role, s.content) for s in steps] == [
        (Role.USER, "never write scripts in /tmp"),
        (Role.ASSISTANT, "Saving that."),
        (
            Role.TOOL_CALL,
            '{"tool": "mcp__remfold__add_memory", "arguments": {"path": "preferences/coding.md"}}',
        ),
        (Role.TOOL_RESULT, "Saved preferences/coding.md"),
    ]
    assert steps[2].metadata == {"tool": "mcp__remfold__add_memory", "call_id": "tu1"}
    assert steps[3].metadata == {"call_id": "tu1"}


# ---------------------------------------------------------------- Claude Code hooks


@pytest.fixture
def hook_env(migrated_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)  # no stray .env
    monkeypatch.setenv("REMFOLD_DATABASE_URL", migrated_url)
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("REMFOLD_CACHE_DIR", "")
    monkeypatch.setenv("REMFOLD_NAMESPACE", "u1")
    get_settings.cache_clear()
    yield migrated_url
    get_settings.cache_clear()


def hook(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], event: str, payload
) -> tuple[str, str]:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main(["hook", event]) == 0
    out = capsys.readouterr()
    return out.out, out.err


def episodes(url: str) -> list[tuple]:
    with psycopg.connect(url) as conn:
        return conn.execute(
            "SELECT e.id, e.metadata, e.ended_at IS NOT NULL, count(s.id) "
            "FROM episodes e LEFT JOIN steps s ON s.episode_id = e.id "
            "GROUP BY e.id ORDER BY e.started_at"
        ).fetchall()


def test_session_end_hook_logs_new_lines_only(
    hook_env: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("\n".join(TRANSCRIPT) + "\n")
    payload = {"session_id": "s-1", "transcript_path": str(transcript), "reason": "exit"}

    _, err = hook(monkeypatch, capsys, "session-end", payload)
    assert "logged 4 step(s)" in err
    [(_, meta, closed, count)] = episodes(hook_env)
    assert closed and count == 4
    assert meta["claude_session_id"] == "s-1" and meta["transcript_lines"] == len(TRANSCRIPT)

    # Ending again with nothing new logs nothing; a resumed session logs only its new lines.
    assert "logged 0 step(s)" in hook(monkeypatch, capsys, "session-end", payload)[1]
    more = jl({"type": "user", "message": {"role": "user", "content": "and use ruff"}})
    transcript.write_text("\n".join(TRANSCRIPT + more) + "\n")
    assert "logged 1 step(s)" in hook(monkeypatch, capsys, "session-end", payload)[1]
    rows = episodes(hook_env)
    assert [r[3] for r in rows] == [4, 1]
    assert rows[1][1]["transcript_from"] == len(TRANSCRIPT)


def test_session_start_hook_adds_the_memory_prompt(
    hook_env: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with psycopg.connect(hook_env, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO memory_files (namespace, path, content) VALUES "
            "('u1', 'memory.md', '- preferences/coding.md: Never use /tmp')"
        )
    out, _ = hook(monkeypatch, capsys, "session-start", {"source": "startup"})
    payload = json.loads(out)["hookSpecificOutput"]
    assert payload["hookEventName"] == "SessionStart"
    assert "- preferences/coding.md: Never use /tmp" in payload["additionalContext"]


def test_hooks_never_fail_the_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REMFOLD_DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")
    get_settings.cache_clear()
    try:
        out, err = hook(monkeypatch, capsys, "session-start", {})
        assert out == "" and "remfold hook session-start:" in err
        _, err = hook(monkeypatch, capsys, "session-end", {"session_id": "s"})
        assert "nothing logged" in err
        monkeypatch.setattr("sys.stdin", io.StringIO("{not json"))
        assert main(["hook", "session-end"]) == 0
    finally:
        get_settings.cache_clear()
