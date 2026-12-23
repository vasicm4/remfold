"""OpenAI Agents SDK adapter: the memory tools as FunctionTools, and session
logging from each run's result.

    memory = await Remfold.connect()
    oa = OpenAIAgentsMemory(memory, "alice")
    async with oa.session() as session:
        agent = Agent(name="assistant", instructions=session.instructions(BASE), tools=oa.tools)
        result = await Runner.run(agent, text)
        await session.log_turn(text, result)

Needs `pip install remfold[openai-agents]`. Remfold never turns on or sends
tracing itself; the Agents SDK's own tracing setting applies.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any
from uuid import UUID

from agents import FunctionTool, ItemHelpers, RunContextWrapper, RunResult
from agents.items import MessageOutputItem, ToolCallItem, ToolCallOutputItem

from remfold.core.episodes import Role
from remfold.plugins import MemoryPlugin, SessionStart
from remfold.sdk.client import Remfold
from remfold.tools import TOOLS, MemoryTools, ToolSpec


def _make_tool(tools: MemoryTools, spec: ToolSpec) -> FunctionTool:
    async def invoke(_ctx: RunContextWrapper[Any], args_json: str) -> str:
        try:
            args = json.loads(args_json) if args_json and args_json.strip() else {}
        except ValueError:
            return "Invalid arguments: not valid JSON"
        if not isinstance(args, dict):
            return "Invalid arguments: expected a JSON object"
        return (await tools.call(spec.name, args)).text  # errors come back as text

    return FunctionTool(
        name=spec.name,
        description=spec.description,
        params_json_schema=spec.input_schema(),
        on_invoke_tool=invoke,
        # Strict mode needs every field required; these tools have optional ones.
        strict_json_schema=False,
    )


def function_tools(tools: MemoryTools) -> list[FunctionTool]:
    """The five memory tools as Agents SDK FunctionTools, bound to `tools.namespace`."""
    return [_make_tool(tools, spec) for spec in TOOLS]


def _field(raw: Any, name: str) -> Any:
    return raw.get(name) if isinstance(raw, dict) else getattr(raw, name, None)


class OpenAIAgentsSession:
    """One logged session. Get it from `OpenAIAgentsMemory.session()`."""

    def __init__(self, plugin: MemoryPlugin, start: SessionStart) -> None:
        self.plugin = plugin
        self.start = start
        self._tool_names: dict[str, str] = {}

    @property
    def episode_id(self) -> UUID:
        return self.start.episode_id

    def instructions(self, base: str = "") -> str:
        """`base` plus the memory section, for `Agent(instructions=...)`."""
        return self.start.system_prompt(base)

    async def recall(self, prompt: str) -> str:
        """What earlier sessions said about `prompt`, or an empty text. Put it
        before the agent's input, and give `log_turn` the prompt alone."""
        return await self.plugin.recall(prompt)

    async def log_turn(self, user_input: str, result: RunResult) -> int:
        """Log the user's message and everything the run produced. Returns steps written."""
        written = 0
        if user_input.strip():
            await self.plugin.on_step(Role.USER, user_input)
            written += 1
        for item in result.new_items:
            written += await self._log_item(item)
        return written

    async def _log_item(self, item: Any) -> int:
        if isinstance(item, MessageOutputItem):
            text = ItemHelpers.text_message_output(item)
            await self.plugin.on_step(Role.ASSISTANT, text)
            return int(bool(text.strip()))
        if isinstance(item, ToolCallItem):
            raw = item.raw_item
            name = str(_field(raw, "name") or "tool")
            call_id = _field(raw, "call_id")
            if call_id:
                self._tool_names[call_id] = name
            arguments: Any = _field(raw, "arguments")
            if isinstance(arguments, str):
                with suppress(ValueError):
                    arguments = json.loads(arguments)
            await self.plugin.on_tool_call(name, arguments, call_id=call_id)
            return 1
        if isinstance(item, ToolCallOutputItem):
            call_id = _field(item.raw_item, "call_id")
            name = self._tool_names.get(call_id or "", "tool")
            await self.plugin.on_tool_result(name, item.output, call_id=call_id)
            return 1
        return 0  # reasoning, handoffs and other bookkeeping


class OpenAIAgentsMemory:
    """Remfold memory for OpenAI Agents SDK agents acting for `namespace`."""

    def __init__(self, memory: Remfold, namespace: str) -> None:
        self.memory = memory
        self.namespace = namespace
        self.tools = function_tools(memory.tools(namespace))

    @asynccontextmanager
    async def session(
        self, metadata: dict[str, Any] | None = None, *, summary: str | None = None
    ) -> AsyncIterator[OpenAIAgentsSession]:
        """Open an episode for one conversation; it is closed when the block exits."""
        plugin = self.memory.plugin(self.namespace)
        start = await plugin.on_session_start({"harness": "openai-agents"} | (metadata or {}))
        try:
            yield OpenAIAgentsSession(plugin, start)
        finally:
            await plugin.on_session_end(summary)
