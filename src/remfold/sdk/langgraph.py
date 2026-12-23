"""LangGraph adapter: the memory tools as LangChain tools, and session logging
from a graph's message state.

    memory = await Remfold.connect()
    lg = LangGraphMemory(memory, "alice")
    async with lg.session() as session:
        agent = create_agent(model, lg.tools, system_prompt=session.system_prompt(BASE))
        result = await agent.ainvoke({"messages": [("user", text)]})
        await session.log(result["messages"])

`session.log` can be called after every turn with the whole message list:
messages already logged are skipped. Needs `pip install remfold[langgraph]`.
"""

import hashlib
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException

from remfold.core.episodes import Role
from remfold.plugins import MemoryPlugin, SessionStart
from remfold.sdk.client import Remfold
from remfold.tools import TOOLS, MemoryTools, ToolSpec, validation_message


def _make_tool(tools: MemoryTools, spec: ToolSpec) -> BaseTool:
    async def run(**kwargs: Any) -> str:
        args = {k: v for k, v in kwargs.items() if v is not None}
        out = await tools.call(spec.name, args)
        if out.is_error:
            raise ToolException(out.text)
        return out.text

    return StructuredTool.from_function(
        coroutine=run,
        name=spec.name,
        description=spec.description,
        args_schema=spec.args,
        handle_tool_error=True,  # the error text goes back to the model as a ToolMessage
        handle_validation_error=validation_message,
    )


def langchain_tools(tools: MemoryTools) -> list[BaseTool]:
    """The five memory tools as async LangChain tools, bound to `tools.namespace`."""
    return [_make_tool(tools, spec) for spec in TOOLS]


def _text(content: Any) -> str:
    """Text from LangChain message content: a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(p for p in parts if p)


def message_key(message: BaseMessage, position: int) -> str:
    """Identity of a message across turns: its ID, or else its position and content."""
    if message.id:
        return message.id
    raw = json.dumps([position, message.type, message.content], default=str, sort_keys=True)
    return "pos:" + hashlib.sha256(raw.encode()).hexdigest()[:16]


class LangGraphSession:
    """One logged session. Get it from `LangGraphMemory.session()`."""

    def __init__(self, plugin: MemoryPlugin, start: SessionStart) -> None:
        self.plugin = plugin
        self.start = start
        self._logged: set[str] = set()

    @property
    def episode_id(self) -> UUID:
        return self.start.episode_id

    def system_prompt(self, base: str = "") -> str:
        """`base` plus the memory section (instructions and the memory.md index)."""
        return self.start.system_prompt(base)

    async def recall(self, prompt: str) -> str:
        """What earlier sessions said about `prompt`, or an empty text. Pass it
        as a system message, which `log` skips."""
        return await self.plugin.recall(prompt)

    async def log(self, messages: Sequence[BaseMessage]) -> int:
        """Log the messages not logged yet, in order. Returns how many steps were written.

        System messages are skipped: they carry the prompt, memory index included.
        """
        written = 0
        for position, message in enumerate(messages):
            key = message_key(message, position)
            if key in self._logged:
                continue
            self._logged.add(key)
            written += await self._log_one(message)
        return written

    async def _log_one(self, message: BaseMessage) -> int:
        plugin = self.plugin
        if isinstance(message, HumanMessage):
            text = _text(message.content)
            await plugin.on_step(Role.USER, text)
            return int(bool(text.strip()))
        if isinstance(message, AIMessage):
            count = 0
            text = _text(message.content)
            if text.strip():
                await plugin.on_step(Role.ASSISTANT, text)
                count += 1
            for call in message.tool_calls:
                await plugin.on_tool_call(call["name"], call["args"], call_id=call.get("id"))
                count += 1
            return count
        if isinstance(message, ToolMessage):
            await plugin.on_tool_result(
                message.name or "tool",
                _text(message.content),
                call_id=message.tool_call_id,
                is_error=message.status == "error",
            )
            return 1
        return 0


class LangGraphMemory:
    """Remfold memory for a LangGraph agent acting for `namespace`."""

    def __init__(self, memory: Remfold, namespace: str) -> None:
        self.memory = memory
        self.namespace = namespace
        self.tools = langchain_tools(memory.tools(namespace))

    @asynccontextmanager
    async def session(
        self, metadata: dict[str, Any] | None = None, *, summary: str | None = None
    ) -> AsyncIterator[LangGraphSession]:
        """Open an episode for one conversation; it is closed when the block exits."""
        plugin = self.memory.plugin(self.namespace)
        start = await plugin.on_session_start({"harness": "langgraph"} | (metadata or {}))
        try:
            yield LangGraphSession(plugin, start)
        finally:
            await plugin.on_session_end(summary)
