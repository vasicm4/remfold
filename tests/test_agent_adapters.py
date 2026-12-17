"""OpenAI Agents SDK and Claude Agent SDK adapters, with scripted models."""

import json
from typing import Any

import pytest
from psycopg_pool import AsyncConnectionPool

pytest.importorskip("agents")
pytest.importorskip("claude_agent_sdk")

from agents import Agent, Runner, set_tracing_disabled  # noqa: E402
from agents.items import ModelResponse  # noqa: E402
from agents.models.interface import Model  # noqa: E402
from agents.usage import Usage  # noqa: E402
from claude_agent_sdk import (  # noqa: E402
    AssistantMessage,
    ResultMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from mcp import Client  # noqa: E402
from openai.types.responses import (  # noqa: E402
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from remfold.core.episodes import Role  # noqa: E402
from remfold.core.fakes import FakeEmbedder  # noqa: E402
from remfold.sdk.claude_agent import ClaudeAgentMemory, allowed_tool_names  # noqa: E402
from remfold.sdk.client import Remfold  # noqa: E402
from remfold.sdk.openai_agents import OpenAIAgentsMemory  # noqa: E402
from remfold.tools import TOOL_NAMES, TOOLS  # noqa: E402
from tests.conftest import TEST_EMBEDDING_DIM as DIM  # noqa: E402

RULE = "- Never write scripts in /tmp; use ./scratch"

set_tracing_disabled(True)  # never send test traces to OpenAI
ADD_ARGS = {"path": "preferences/coding.md", "content": RULE, "reason": "user asked"}


@pytest.fixture
async def memory(pool: AsyncConnectionPool):
    m = Remfold(pool, FakeEmbedder(DIM), run_worker=False)
    yield m
    await m.close()


# ---------------------------------------------------------------- OpenAI Agents SDK


def tool_call(name: str, args: dict[str, Any] | str, call_id: str) -> ResponseFunctionToolCall:
    raw = args if isinstance(args, str) else json.dumps(args)
    return ResponseFunctionToolCall(
        type="function_call", name=name, arguments=raw, call_id=call_id, id=f"fc_{call_id}"
    )


def say(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="msg_1",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )


class ScriptedModel(Model):
    def __init__(self, turns: list[list[Any]]) -> None:
        self.turns = turns
        self.instructions: list[str | None] = []
        self.tool_names: list[list[str]] = []

    async def get_response(self, system_instructions, input, model_settings, tools, *a, **kw):
        self.instructions.append(system_instructions)
        self.tool_names.append([t.name for t in tools])
        return ModelResponse(output=self.turns.pop(0), usage=Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):  # pragma: no cover - not used
        raise NotImplementedError


async def test_openai_agents_tools_and_logging(memory: Remfold) -> None:
    oa = OpenAIAgentsMemory(memory, "u1")
    assert [t.name for t in oa.tools] == list(TOOL_NAMES)
    assert oa.tools[2].params_json_schema == TOOLS[2].input_schema()
    model = ScriptedModel(
        [
            [tool_call("add_memory", ADD_ARGS, "c1"), tool_call("fetch_memory", "{oops", "c2")],
            [say("Saved: scripts go in ./scratch.")],
        ]
    )
    text = "Never write scripts in /tmp; use ./scratch."
    async with oa.session() as session:
        agent = Agent(
            name="assistant",
            instructions=session.instructions("Be brief."),
            tools=oa.tools,
            model=model,
        )
        result = await Runner.run(agent, text)
        assert await session.log_turn(text, result) == 6
        episode_id = session.episode_id

    assert model.tool_names[0] == list(TOOL_NAMES)
    assert model.instructions[0].startswith("Be brief.\n\n## Long-term memory")
    assert (await memory.files.read("u1", "preferences/coding.md")).content == RULE + "\n"
    steps = await memory.episodes.list_steps(episode_id)
    assert [s.role for s in steps] == [
        Role.USER,
        Role.TOOL_CALL,
        Role.TOOL_CALL,
        Role.TOOL_RESULT,
        Role.TOOL_RESULT,
        Role.ASSISTANT,
    ]
    assert json.loads(steps[1].content) == {"tool": "add_memory", "arguments": ADD_ARGS}
    results = {s.metadata["call_id"]: s for s in steps if s.role is Role.TOOL_RESULT}
    assert results["c1"].content == "Saved preferences/coding.md (version 1)."
    assert results["c1"].metadata["tool"] == "add_memory"
    assert results["c2"].content == "Invalid arguments: not valid JSON"
    assert steps[-1].content == "Saved: scripts go in ./scratch."
    episode = await memory.episodes.get_episode(episode_id)
    assert not episode.is_open and episode.metadata == {"harness": "openai-agents"}


# ---------------------------------------------------------------- Claude Agent SDK


def mcp_text(result) -> str:
    return "".join(c.text for c in result.content)


async def test_claude_agent_server_serves_the_tools(memory: Remfold) -> None:
    ca = ClaudeAgentMemory(memory, "u1")
    async with Client(ca.server["instance"]) as client:
        listed = (await client.list_tools()).tools
        assert [t.name for t in listed] == list(TOOL_NAMES)
        assert listed[2].input_schema == TOOLS[2].input_schema()
        saved = await client.call_tool("add_memory", ADD_ARGS)
        assert not saved.is_error and mcp_text(saved) == "Saved preferences/coding.md (version 1)."
        found = await client.call_tool("search_memory", {"query": "scripts tmp"})
        assert "[file preferences/coding.md:1]" in mcp_text(found)
        missing = await client.call_tool("fetch_memory", {"path": "nope.md"})
        assert missing.is_error


async def test_claude_agent_options_merge(memory: Remfold) -> None:
    ca = ClaudeAgentMemory(memory, "u1")
    async with ca.session() as session:
        options = session.options(
            system_prompt="Be brief.",
            allowed_tools=["Read", "mcp__remfold__search_memory"],
            mcp_servers={"other": {"type": "stdio", "command": "x"}},
            model="haiku",
        )
    assert options.system_prompt.startswith("Be brief.\n\n## Long-term memory")
    assert options.allowed_tools == ["Read", *allowed_tool_names()]
    assert set(options.mcp_servers) == {"other", "remfold"}
    assert options.model == "haiku"

    async with ca.session() as session:
        preset = {"type": "preset", "preset": "claude_code", "append": "Use uv."}
        options = session.options(system_prompt=preset)
    assert options.system_prompt["preset"] == "claude_code"
    assert options.system_prompt["append"].startswith("Use uv.\n\n## Long-term memory")


async def test_claude_agent_stream_is_logged(memory: Remfold) -> None:
    ca = ClaudeAgentMemory(memory, "u1")
    async with ca.session() as session:
        await session.log_prompt("Never write scripts in /tmp.")
        stream = [
            AssistantMessage(
                content=[
                    ThinkingBlock(thinking="hmm", signature="s"),
                    TextBlock(text="Saving that."),
                    ToolUseBlock(id="t1", name="mcp__remfold__add_memory", input=ADD_ARGS),
                ],
                model="m",
            ),
            UserMessage(content=[ToolResultBlock(tool_use_id="t1", content="Saved.")]),
            AssistantMessage(
                content=[TextBlock(text="subagent chatter")], model="m", parent_tool_use_id="x"
            ),
            AssistantMessage(content=[TextBlock(text="Done.")], model="m"),
            ResultMessage(
                subtype="success",
                duration_ms=1,
                duration_api_ms=1,
                is_error=False,
                num_turns=1,
                session_id="s",
            ),
        ]
        written = [await session.log(m) for m in stream]
        episode_id = session.episode_id
    assert written == [2, 1, 0, 1, 0]
    steps = await memory.episodes.list_steps(episode_id)
    assert [(s.role, s.content) for s in steps] == [
        (Role.USER, "Never write scripts in /tmp."),
        (Role.ASSISTANT, "Saving that."),
        (Role.TOOL_CALL, json.dumps({"tool": "add_memory", "arguments": ADD_ARGS})),
        (Role.TOOL_RESULT, "Saved."),
        (Role.ASSISTANT, "Done."),
    ]
    assert steps[3].metadata == {"tool": "add_memory", "call_id": "t1"}
