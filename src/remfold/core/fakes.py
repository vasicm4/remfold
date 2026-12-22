"""Deterministic stand-ins for the LLM layer, for tests and offline examples."""

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence

from pydantic import BaseModel, ValidationError

from remfold.core.llm import (
    ChatResult,
    EmbedKind,
    InvalidReply,
    LLMError,
    Message,
    StructuredResult,
    ToolTurn,
    Usage,
    parse_tool_calls,
)

_TOKEN = re.compile(r"\w+")


class FakeEmbedder:
    """Hashes words into a fixed-size unit vector: texts that share words are close.

    Good enough to test search ranking by keyword overlap; it knows nothing of
    synonyms, so paraphrase tests need the live embedder.
    """

    model = "fake/hash-embedder"

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.sha256(token.encode()).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            vec[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0:
            vec[0], norm = 1.0, 1.0
        return [x / norm for x in vec]

    async def embed(
        self, texts: Sequence[str], *, kind: EmbedKind = "document"
    ) -> list[list[float]]:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot embed empty text")
        self.calls.append(list(texts))
        return [self.vector(t) for t in texts]


Reply = str | Callable[[Sequence[Message]], str]


class FakeChat:
    """Replies from a script, in order. A reply may be a function of the messages.

    For `tool_turn`, a reply that is a JSON object with a "tool_calls" list of
    {"name", "arguments"} asks for those calls; any other reply is plain text.
    """

    model = "fake/scripted-chat"

    def __init__(self, replies: Sequence[Reply] = ()) -> None:
        self.replies = list(replies)
        self.calls: list[list[Message]] = []

    def _next(self, messages: Sequence[Message]) -> tuple[str, Usage]:
        self.calls.append(list(messages))
        if not self.replies:
            raise LLMError("FakeChat ran out of scripted replies")
        reply = self.replies.pop(0)
        text = reply(messages) if callable(reply) else reply
        prompt = " ".join(str(m.get("content", "")) for m in messages)
        return text, Usage(len(prompt.split()), len(text.split()))

    async def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResult:
        text, usage = self._next(messages)
        return ChatResult(text, usage, self.model)

    async def structured[T: BaseModel](
        self,
        messages: Sequence[Message],
        schema: type[T],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        retries: int = 1,
    ) -> StructuredResult[T]:
        total = Usage()
        for attempt in range(retries + 1):
            text, usage = self._next(messages)
            total += usage
            try:
                return StructuredResult(schema.model_validate_json(text), total, self.model)
            except ValidationError as exc:
                if attempt == retries:
                    raise InvalidReply(f"invalid {schema.__name__}: {exc}", total) from exc
        raise AssertionError("unreachable")

    async def tool_turn(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ToolTurn:
        text, usage = self._next(messages)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict) or "tool_calls" not in data:
            return ToolTurn(text, (), usage, self.model)
        raw = [
            {
                "id": f"call_{len(self.calls)}_{n}",
                "function": {"name": c.get("name"), "arguments": c.get("arguments", {})},
            }
            for n, c in enumerate(data["tool_calls"])
        ]
        return ToolTurn(data.get("content", ""), parse_tool_calls(raw), usage, self.model)
