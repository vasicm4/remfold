from collections.abc import Sequence
from typing import Any

import pytest
from psycopg_pool import AsyncConnectionPool

pytest.importorskip("langgraph")

from langchain.agents import create_agent  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: E402

from remfold.core.episodes import Role  # noqa: E402
from remfold.core.fakes import FakeEmbedder  # noqa: E402
from remfold.sdk.client import Remfold  # noqa: E402
from remfold.sdk.langgraph import LangGraphMemory  # noqa: E402
from tests.conftest import TEST_EMBEDDING_DIM as DIM  # noqa: E402

RULE = "- Never write scripts in /tmp; use ./scratch"


class ScriptedModel(GenericFakeChatModel):
    """Replies from a script; records the prompts it saw. Tools need no binding."""

    seen: list[list[Any]] = []

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture
async def memory(pool: AsyncConnectionPool):
    m = Remfold(pool, FakeEmbedder(DIM), run_worker=False)
    yield m
    await m.close()


async def test_tools_save_memory_and_sessions_are_logged(memory: Remfold) -> None:
    lg = LangGraphMemory(memory, "u1")
    assert [t.name for t in lg.tools] == [
        "search_memory",
        "fetch_memory",
        "add_memory",
        "update_memory",
        "delete_memory",
    ]
    model = ScriptedModel(
        messages=iter(
            [
                call(
                    "add_memory",
                    {"path": "preferences/coding.md", "content": RULE, "reason": "user asked"},
                    "c1",
                ),
                AIMessage(content="Noted: scripts go in ./scratch."),
            ]
        )
    )
    async with lg.session() as session:
        agent = create_agent(model, lg.tools, system_prompt=session.system_prompt("Be brief."))
        result = await agent.ainvoke(
            {"messages": [HumanMessage("Never write scripts in /tmp; use ./scratch.")]}
        )
        assert await session.log(result["messages"]) == 4
        assert await session.log(result["messages"]) == 0  # already logged
        episode_id = session.episode_id

    file = await memory.files.read("u1", "preferences/coding.md")
    assert file.content == RULE + "\n"
    episode = await memory.episodes.get_episode(episode_id)
    assert not episode.is_open and episode.metadata == {"harness": "langgraph"}
    steps = await memory.episodes.list_steps(episode_id)
    assert [s.role for s in steps] == [Role.USER, Role.TOOL_CALL, Role.TOOL_RESULT, Role.ASSISTANT]
    assert steps[2].content == "Saved preferences/coding.md (version 1)."
    assert steps[2].metadata == {"tool": "add_memory", "call_id": "c1"}


async def test_next_session_sees_the_memory_in_its_prompt(memory: Remfold) -> None:
    await memory.files.add("u1", "preferences/coding.md", RULE, reason="earlier session")
    lg = LangGraphMemory(memory, "u1")
    model = ScriptedModel(messages=iter([AIMessage(content="I'll use ./scratch.")]))
    model.seen.clear()
    async with lg.session() as session:
        agent = create_agent(model, lg.tools, system_prompt=session.system_prompt("Be brief."))
        await agent.ainvoke({"messages": [HumanMessage("write a cleanup script")]})
    [prompt] = model.seen
    assert isinstance(prompt[0], SystemMessage)
    assert prompt[0].content.startswith("Be brief.\n\n## Long-term memory")
    assert "preferences/coding.md: Never write scripts in /tmp" in prompt[0].content


async def test_tool_errors_go_back_to_the_model(memory: Remfold) -> None:
    lg = LangGraphMemory(memory, "u1")
    model = ScriptedModel(
        messages=iter(
            [
                call("fetch_memory", {"path": "missing.md"}, "c1"),
                call("fetch_memory", {}, "c2"),  # neither id nor path
                AIMessage(content="Nothing saved yet."),
            ]
        )
    )
    async with lg.session() as session:
        agent = create_agent(model, lg.tools)
        result = await agent.ainvoke({"messages": [HumanMessage("what do you remember?")]})
        await session.log(result["messages"])
        episode_id = session.episode_id
    tool_messages = [m for m in result["messages"] if m.type == "tool"]
    assert [m.status for m in tool_messages] == ["error", "error"]
    assert "no memory file at 'missing.md'" in tool_messages[0].content
    assert "exactly one" in tool_messages[1].content
    results = [
        s for s in await memory.episodes.list_steps(episode_id) if s.role is Role.TOOL_RESULT
    ]
    assert all(s.metadata.get("is_error") for s in results)


async def test_messages_without_ids_are_logged_once(memory: Remfold) -> None:
    lg = LangGraphMemory(memory, "u1")
    async with lg.session() as session:
        history = [SystemMessage("sys"), HumanMessage("hi"), AIMessage("hello")]
        assert await session.log(history) == 2
        assert await session.log([*history, HumanMessage("again")]) == 1


async def test_flush_gives_up_when_the_embedder_is_down(pool: AsyncConnectionPool) -> None:
    from tests.test_search import DownEmbedder

    for run_worker in (False, True):
        memory = Remfold(pool, DownEmbedder(DIM), run_worker=run_worker)
        try:
            await memory.files.add("u1", f"a{run_worker}.md", "fact", reason="r")
            assert await memory.flush(max_wait=0.5) is False
        finally:
            await memory.close()
    memory = Remfold(pool, FakeEmbedder(DIM))
    try:
        assert await memory.flush(max_wait=5) is True
        assert await memory.worker.pending() == 0
    finally:
        await memory.close()
