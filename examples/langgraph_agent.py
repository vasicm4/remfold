"""A LangGraph agent with Remfold memory.

Each run is one session: the agent starts with memory.md in its system prompt,
has the five memory tools, and its conversation is logged as an episode.

    docker compose up -d --wait && ollama pull gemma4
    uv run python examples/langgraph_agent.py "Never write scripts in /tmp; use ./scratch."
    uv run python examples/langgraph_agent.py "Write a log cleanup script. Where will it go?"

The second run is a new session, so the agent only knows the rule from memory.
Set REMFOLD_NAMESPACE to keep separate memories per user.
"""

import asyncio
import sys

from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from remfold.config import get_settings
from remfold.sdk import Remfold
from remfold.sdk.langgraph import LangGraphMemory

BASE_PROMPT = "You are a concise coding assistant. Answer in a few sentences."


async def main(text: str) -> None:
    settings = get_settings()
    if not settings.llm_model.startswith("ollama"):
        sys.exit(
            f"This example runs on Ollama, and REMFOLD_LLM_MODEL is {settings.llm_model}. "
            "For a hosted model, use examples/openai_agents_agent.py (any LiteLLM model)."
        )
    model = ChatOllama(
        model=settings.llm_model.split("/", 1)[-1],  # "ollama_chat/gemma4" -> "gemma4"
        base_url=settings.llm_api_base,
        reasoning=settings.ollama_think,
        temperature=0,
    )
    memory = await Remfold.connect(settings)
    try:
        lg = LangGraphMemory(memory, settings.namespace)
        async with lg.session() as session:
            agent = create_agent(model, lg.tools, system_prompt=session.system_prompt(BASE_PROMPT))
            result = await agent.ainvoke({"messages": [("user", text)]})
            await session.log(result["messages"])
        for message in result["messages"][1:]:
            for call in getattr(message, "tool_calls", []):
                print(f"  [tool] {call['name']}({call['args']})")
        print(result["messages"][-1].text)
        await memory.flush()  # embed the new steps and memory lines before exiting
    finally:
        await memory.close()


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "What do you remember about me?"))
