"""An OpenAI Agents SDK agent with Remfold memory, on a local model through LiteLLM.

    docker compose up -d --wait && ollama pull gemma4
    uv run python examples/openai_agents_agent.py "Never write scripts in /tmp; use ./scratch."
    uv run python examples/openai_agents_agent.py "Write a log cleanup script. Where will it go?"

Each run is one session. The model is REMFOLD_LLM_MODEL (any LiteLLM name).
Tracing is turned off, so nothing is sent to OpenAI.
"""

import asyncio
import sys

from agents import Agent, ModelSettings, Runner, set_tracing_disabled
from agents.extensions.models.litellm_model import LitellmModel

from remfold.config import get_settings
from remfold.sdk import Remfold
from remfold.sdk.openai_agents import OpenAIAgentsMemory

BASE_PROMPT = "You are a concise coding assistant. Answer in a few sentences."


async def main(text: str) -> None:
    set_tracing_disabled(True)
    settings = get_settings()
    model = LitellmModel(model=settings.llm_model, base_url=settings.llm_api_base)
    extra = {"think": settings.ollama_think} if settings.llm_model.startswith("ollama") else {}
    memory = await Remfold.connect(settings)
    try:
        oa = OpenAIAgentsMemory(memory, settings.namespace)
        async with oa.session() as session:
            agent = Agent(
                name="assistant",
                instructions=session.instructions(BASE_PROMPT),
                tools=oa.tools,
                model=model,
                model_settings=ModelSettings(temperature=0, extra_args=extra or None),
            )
            result = await Runner.run(agent, text)
            await session.log_turn(text, result)
        for item in result.new_items:
            if item.type == "tool_call_item":
                print(f"  [tool] {item.raw_item.name}({item.raw_item.arguments})")
        print(result.final_output)
        await memory.flush()
    finally:
        await memory.close()


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "What do you remember about me?"))
