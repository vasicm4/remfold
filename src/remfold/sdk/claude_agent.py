"""Claude Agent SDK adapter: the memory tools as an in-process MCP server, and
session logging from the message stream.

    memory = await Remfold.connect()
    ca = ClaudeAgentMemory(memory, "alice")
    async with ca.session() as session:
        await session.log_prompt(prompt)
        async for message in query(prompt=prompt, options=session.options(system_prompt=BASE)):
            await session.log(message)

The tools reach Claude as `mcp__remfold__<tool>`; `session.options()` allows
them, so no permission prompt blocks the agent. Needs
`pip install remfold[claude-agent]` and the Claude Code CLI.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    SdkMcpTool,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    create_sdk_mcp_server,
    tool,
)
from claude_agent_sdk.types import McpSdkServerConfig
from mcp_types import ToolAnnotations

from remfold.core.episodes import Role
from remfold.plugins import MemoryPlugin, SessionStart
from remfold.sdk.client import Remfold
from remfold.tools import TOOL_NAMES, TOOLS, MemoryTools, ToolSpec

SERVER_NAME = "remfold"
_READ_ONLY = {"search_memory", "fetch_memory"}


def allowed_tool_names(server_name: str = SERVER_NAME) -> list[str]:
    """The names Claude uses for the memory tools, for `allowed_tools`."""
    return [f"mcp__{server_name}__{name}" for name in TOOL_NAMES]


def _make_tool(tools: MemoryTools, spec: ToolSpec) -> SdkMcpTool[Any]:
    @tool(
        spec.name,
        spec.description,
        spec.input_schema(),
        annotations=ToolAnnotations(readOnlyHint=spec.name in _READ_ONLY, destructiveHint=False),
    )
    async def handler(args: dict[str, Any]) -> dict[str, Any]:
        out = await tools.call(spec.name, args)
        return {"content": [{"type": "text", "text": out.text}], "is_error": out.is_error}

    return handler


def sdk_mcp_server(tools: MemoryTools, server_name: str = SERVER_NAME) -> McpSdkServerConfig:
    """The five memory tools as an in-process MCP server for `ClaudeAgentOptions.mcp_servers`."""
    from remfold import __version__

    return create_sdk_mcp_server(
        server_name, version=__version__, tools=[_make_tool(tools, s) for s in TOOLS]
    )


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(parts)


def _short_name(name: str, server_name: str) -> str:
    prefix = f"mcp__{server_name}__"
    return name[len(prefix) :] if name.startswith(prefix) else name


class ClaudeAgentSession:
    """One logged session. Get it from `ClaudeAgentMemory.session()`."""

    def __init__(
        self, plugin: MemoryPlugin, start: SessionStart, server: McpSdkServerConfig, name: str
    ) -> None:
        self.plugin = plugin
        self.start = start
        self.server = server
        self.server_name = name
        self._tool_names: dict[str, str] = {}

    @property
    def episode_id(self) -> UUID:
        return self.start.episode_id

    def system_prompt(self, base: str = "") -> str:
        return self.start.system_prompt(base)

    def options(
        self, *, system_prompt: str | dict[str, Any] = "", **kwargs: Any
    ) -> ClaudeAgentOptions:
        """`ClaudeAgentOptions` with the memory server added, its tools allowed and
        the memory section appended to `system_prompt`. Other options pass through.

        `system_prompt` may be a string or a preset such as
        `{"type": "preset", "preset": "claude_code"}`; memory goes in its `append`.
        """
        if isinstance(system_prompt, dict):
            prompt: str | dict[str, Any] = system_prompt | {
                "append": self.system_prompt(str(system_prompt.get("append") or ""))
            }
        else:
            prompt = self.system_prompt(system_prompt)
        mcp_servers = dict(kwargs.pop("mcp_servers", None) or {})
        mcp_servers[self.server_name] = self.server
        allowed = list(kwargs.pop("allowed_tools", None) or [])
        allowed += [n for n in allowed_tool_names(self.server_name) if n not in allowed]
        return ClaudeAgentOptions(
            system_prompt=prompt,  # type: ignore[arg-type]
            mcp_servers=mcp_servers,
            allowed_tools=allowed,
            **kwargs,
        )

    async def recall(self, prompt: str) -> str:
        """What earlier sessions said about `prompt`, or an empty text. Put it
        before the prompt in `query()`, and give `log_prompt` the prompt alone."""
        return await self.plugin.recall(prompt)

    async def log_prompt(self, prompt: str) -> None:
        """Log the user's prompt (the message stream does not repeat it)."""
        await self.plugin.on_step(Role.USER, prompt)

    async def log(self, message: Any) -> int:
        """Log one message from `query()` or `ClaudeSDKClient`. Returns steps written.

        Thinking, system and result messages are skipped, and so are a
        subagent's own messages (those with `parent_tool_use_id`).
        """
        if getattr(message, "parent_tool_use_id", None):
            return 0
        written = 0
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    await self.plugin.on_step(Role.ASSISTANT, block.text)
                    written += 1
                elif isinstance(block, ToolUseBlock):
                    name = _short_name(block.name, self.server_name)
                    self._tool_names[block.id] = name
                    await self.plugin.on_tool_call(name, block.input, call_id=block.id)
                    written += 1
        elif isinstance(message, UserMessage) and isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    await self.plugin.on_tool_result(
                        self._tool_names.get(block.tool_use_id, "tool"),
                        _result_text(block.content),
                        call_id=block.tool_use_id,
                        is_error=bool(block.is_error),
                    )
                    written += 1
        return written


class ClaudeAgentMemory:
    """Remfold memory for Claude Agent SDK agents acting for `namespace`."""

    def __init__(self, memory: Remfold, namespace: str, *, server_name: str = SERVER_NAME) -> None:
        self.memory = memory
        self.namespace = namespace
        self.server_name = server_name
        self.server = sdk_mcp_server(memory.tools(namespace), server_name)

    @asynccontextmanager
    async def session(
        self, metadata: dict[str, Any] | None = None, *, summary: str | None = None
    ) -> AsyncIterator[ClaudeAgentSession]:
        """Open an episode for one conversation; it is closed when the block exits."""
        plugin = self.memory.plugin(self.namespace)
        start = await plugin.on_session_start({"harness": "claude-agent-sdk"} | (metadata or {}))
        try:
            yield ClaudeAgentSession(plugin, start, self.server, self.server_name)
        finally:
            await plugin.on_session_end(summary)
