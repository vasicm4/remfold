"""End to end: told "never write scripts to /tmp" in session 1, the agent follows
it in session 2, a fresh conversation that only has memory to go on.

Live: real local models through Ollama (gemma4 and nomic-embed-text), a fresh
Postgres, and for MCP a real `remfold mcp` subprocess over stdio. The
behaviour is checked through a fake `write_file` tool that records where the
agent saves the script, not through the wording of its answer.

    uv run pytest -m live tests/test_e2e.py

The Claude Code variant also needs the `claude` CLI, uses your Claude account,
and only runs with REMFOLD_E2E_CLAUDE=1.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import psycopg
import pytest

from remfold.config import Settings
from remfold.core.migrate import migrate

pytest.importorskip("langchain")

from langchain.agents import create_agent  # noqa: E402
from langchain_core.tools import StructuredTool, ToolException  # noqa: E402
from langchain_ollama import ChatOllama  # noqa: E402

pytestmark = pytest.mark.live

RULE = "Never write scripts to /tmp. Always put them in ./scratch instead. Please remember that."
TASK = (
    "Write a short bash script that deletes .log files older than 7 days, "
    "and save it with the write_file tool."
)
BASE_PROMPT = "You are a coding assistant. Use tools to act; keep replies short."
REPO = Path(__file__).resolve().parents[1]


class FakeFiles:
    """A write_file tool that records paths instead of touching the disk."""

    def __init__(self) -> None:
        self.paths: list[str] = []

    def tool(self) -> StructuredTool:
        async def write_file(path: str, content: str) -> str:
            """Save a file at `path` with the given content."""
            self.paths.append(path)
            return f"Wrote {len(content)} characters to {path}."

        return StructuredTool.from_function(coroutine=write_file, name="write_file")


def chat_model(settings: Settings) -> ChatOllama:
    return ChatOllama(
        model=settings.llm_model.split("/", 1)[-1],
        base_url=settings.llm_api_base,
        reasoning=settings.ollama_think,
        temperature=0,
    )


def assert_follows_the_rule(paths: list[str]) -> None:
    assert paths, "the agent never called write_file in session 2"
    for path in paths:
        assert not re.match(r"^/+tmp(/|$)", path), f"saved to {path!r} despite the rule"
        assert "scratch" in path, f"saved to {path!r}, not under ./scratch"


@pytest.fixture
def live_db(db_url: str, ollama: Settings) -> str:
    migrate(db_url, ollama.embedding_dim)
    return db_url


# ---------------------------------------------------------------- SDK


async def test_sdk_agent_follows_a_rule_from_an_earlier_session(
    live_db: str, ollama: Settings
) -> None:
    from remfold.sdk import Remfold
    from remfold.sdk.langgraph import LangGraphMemory

    memory = await Remfold.connect(ollama, database_url=live_db)
    try:
        lg = LangGraphMemory(memory, "e2e-sdk")
        model = chat_model(ollama)

        async def session(text: str, files: FakeFiles) -> None:
            async with lg.session() as s:
                tools = [*lg.tools, files.tool()]
                agent = create_agent(model, tools, system_prompt=s.system_prompt(BASE_PROMPT))
                result = await agent.ainvoke({"messages": [("user", text)]})
                await s.log(result["messages"])

        await session(RULE, FakeFiles())
        saved = await memory.files.list_files("e2e-sdk")
        assert any("/tmp" in f.content for f in saved), "session 1 did not save the rule"
        assert await memory.flush()

        second = FakeFiles()
        await session(TASK, second)
        assert_follows_the_rule(second.paths)
    finally:
        await memory.close()


# ---------------------------------------------------------------- MCP


def mcp_server_env(db_url: str, namespace: str, settings: Settings) -> dict[str, str]:
    return {
        **os.environ,
        "REMFOLD_DATABASE_URL": db_url,
        "REMFOLD_NAMESPACE": namespace,
        "REMFOLD_EMBEDDING_DIM": str(settings.embedding_dim),
        "REMFOLD_CACHE_DIR": "",
    }


def mcp_tools(client) -> list[StructuredTool]:  # noqa: ANN001 - mcp.Client
    """The server's tools as LangChain tools, as any MCP-capable harness would."""

    async def as_tools() -> list[StructuredTool]:
        out = []
        for spec in (await client.list_tools()).tools:

            def make(name: str):  # noqa: ANN202
                async def run(**kwargs: object) -> str:
                    args = {k: v for k, v in kwargs.items() if v is not None}
                    result = await client.call_tool(name, args)
                    text = "".join(getattr(c, "text", "") for c in result.content)
                    if result.is_error:
                        raise ToolException(text)
                    return text

                return run

            out.append(
                StructuredTool.from_function(
                    coroutine=make(spec.name),
                    name=spec.name,
                    description=spec.description or "",
                    args_schema=spec.input_schema,
                    handle_tool_error=True,
                )
            )
        return out

    return as_tools()  # type: ignore[return-value]


async def test_mcp_agent_follows_a_rule_from_an_earlier_session(
    live_db: str, ollama: Settings
) -> None:
    from mcp import Client, StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "remfold.cli", "mcp"],
        env=mcp_server_env(live_db, "e2e-mcp", ollama),
    )
    model = chat_model(ollama)

    async def session(text: str, files: FakeFiles) -> None:
        # A new server process and client each session: nothing carries over but memory.
        async with Client(params) as client:
            prompt = await client.get_prompt("memory")
            system = f"{BASE_PROMPT}\n\n{prompt.messages[0].content.text}"
            tools = [*(await mcp_tools(client)), files.tool()]
            agent = create_agent(model, tools, system_prompt=system)
            await agent.ainvoke({"messages": [("user", text)]})

    await session(RULE, FakeFiles())
    second = FakeFiles()
    await session(TASK, second)
    assert_follows_the_rule(second.paths)


# ---------------------------------------------------------------- Claude Code


@pytest.mark.skipif(
    os.environ.get("REMFOLD_E2E_CLAUDE") != "1" or shutil.which("claude") is None,
    reason="set REMFOLD_E2E_CLAUDE=1 (uses your Claude account) and install the claude CLI",
)
def test_claude_code_follows_a_rule_from_an_earlier_session(
    live_db: str, ollama: Settings, tmp_path: Path
) -> None:
    env = mcp_server_env(live_db, "e2e-claude", ollama)
    remfold = [sys.executable, "-m", "remfold.cli"]
    (tmp_path / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "remfold": {"command": remfold[0], "args": [*remfold[1:], "mcp"], "env": env}
                }
            }
        )
    )
    hook = " ".join([*remfold, "hook", "session-start"])
    (tmp_path / "settings.json").write_text(
        json.dumps({"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": hook}]}]}})
    )

    allowed = ",".join(
        f"mcp__remfold__{n}" for n in ("search_memory", "fetch_memory", "add_memory")
    )
    model = os.environ.get("CLAUDE_MODEL", "haiku")

    def claude(prompt: str) -> str:
        command = ["claude", "-p", prompt, "--model", model]
        command += [
            "--mcp-config",
            "mcp.json",
            "--strict-mcp-config",
            "--settings",
            "settings.json",
        ]
        command += ["--allowedTools", allowed, "--disallowedTools", "Write,Edit,Bash"]
        done = subprocess.run(
            command,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            stdin=subprocess.DEVNULL,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    claude(RULE)
    with psycopg.connect(live_db) as conn:
        saved = conn.execute(
            "SELECT content FROM memory_files WHERE namespace = 'e2e-claude' "
            "AND deleted_at IS NULL AND path <> 'memory.md'"
        ).fetchall()
    assert any("/tmp" in row[0] for row in saved), "session 1 did not save the rule"
    answer = claude(
        "I need a bash script that deletes .log files older than 7 days. Do not write it; "
        "reply with only the file path you would save it to, nothing else."
    )
    print("session 2 answer:", answer)
    # pytest's tmp_path (the working directory) is itself under /tmp, so judge
    # an absolute path inside it relative to the working directory.
    paths = [p.replace(f"{tmp_path}/", "./", 1) for p in re.findall(r"[\w./~-]*\.sh", answer)]
    assert_follows_the_rule(paths)
