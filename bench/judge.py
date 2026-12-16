"""LLM judge: is a generated answer correct against the gold answer?"""

from typing import Literal

from pydantic import BaseModel

from bench.prompts import Prompt
from remfold.core.llm import ChatModel, Usage


class Verdict(BaseModel):
    reasoning: str
    verdict: Literal["CORRECT", "WRONG"]


async def judge(
    chat: ChatModel, prompt: Prompt, question: str, gold: str, answer: str
) -> tuple[Verdict, Usage]:
    result = await chat.structured(
        [
            {
                "role": "user",
                "content": prompt.render(question=question, gold=gold, answer=answer),
            }
        ],
        Verdict,
        max_tokens=300,
    )
    return result.value, result.usage
