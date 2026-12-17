"""A Claude Agent SDK agent with Remfold memory.

    docker compose up -d --wait        # and the Claude Code CLI, logged in
    uv run python examples/claude_agent.py "Never write scripts in /tmp; use ./scratch."
    uv run python examples/claude_agent.py "Write a log cleanup script. Where will it go?"

Each run is one session. The memory tools run in-process as an SDK MCP server.
Built-in tools are turned off and your Claude settings are not loaded, so the
agent can only talk and use memory. CLAUDE_MODEL picks the model (for example haiku).
"""

import asyncio
import os
import sys

from claude_agent_sdk import AssistantMessage, TextBlock, ToolUseBlock, query

from remfold.config import get_settings
from remfold.sdk import Remfold
from remfold.sdk.claude_agent import ClaudeAgentMemory

BASE_PROMPT = "You are a concise coding assistant. Answer in a few sentences."


async def main(text: str) -> None:
    settings = get_settings()
    memory = await Remfold.connect(settings)
    try:
        ca = ClaudeAgentMemory(memory, settings.namespace)
        async with ca.session() as session:
            options = session.options(
                system_prompt=BASE_PROMPT,
                tools=[],  # no built-in tools: only the memory tools
                setting_sources=[],  # ignore ~/.claude settings and hooks
                max_turns=6,
                model=os.environ.get("CLAUDE_MODEL"),
            )
            await session.log_prompt(text)
            async for message in query(prompt=text, options=options):
                await session.log(message)
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, ToolUseBlock):
                            print(f"  [tool] {block.name}({block.input})")
                        elif isinstance(block, TextBlock):
                            print(block.text)
        await memory.flush()
    finally:
        await memory.close()


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "What do you remember about me?"))
