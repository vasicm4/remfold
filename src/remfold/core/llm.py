"""LLM and embedding access through LiteLLM.

Everything else in Remfold talks to the `ChatModel` and `Embedder` protocols,
so tests can swap in the fakes from `remfold.core.fakes` and experiments can
swap models through settings alone. The defaults are local Ollama models.
"""

import asyncio
import json
import logging
import os
import random
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ValidationError

from remfold.config import Settings, get_settings
from remfold.core.cache import DiskCache, cache_key

log = logging.getLogger("remfold.llm")

# Stop LiteLLM fetching its model price list from the internet on import.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def _import_litellm() -> Any:
    import litellm

    # LiteLLM print()s a help banner to stdout on errors, which would corrupt
    # the MCP stdio protocol.
    litellm.suppress_debug_info = True
    return litellm


EmbedKind = Literal["document", "query"]
Message = dict[str, Any]

# Retrieval models trained with task prefixes: (document prefix, query prefix).
EMBED_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
}


@dataclass(frozen=True)
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.tokens_in + other.tokens_in, self.tokens_out + other.tokens_out)


class LLMError(RuntimeError):
    def __init__(self, message: str, usage: Usage = Usage()) -> None:  # noqa: B008
        super().__init__(message)
        self.usage = usage  # what was spent all the same


class InvalidReply(LLMError):
    """The model answered, but never with output that fits the schema. Unlike
    an outage, this says something about the request, not the model."""


@dataclass(frozen=True)
class ChatResult:
    text: str
    usage: Usage
    model: str
    cached: bool = False


@dataclass(frozen=True)
class StructuredResult[T: BaseModel]:
    value: T
    usage: Usage
    model: str
    cached: bool = False


@dataclass(frozen=True)
class ToolCall:
    """One function call the model asked for. `arguments` is None when the
    model's arguments were not a JSON object; `raw_arguments` keeps them."""

    id: str
    name: str
    arguments: dict[str, Any] | None
    raw_arguments: str = ""


@dataclass(frozen=True)
class ToolTurn:
    """One model turn in a tool loop: text, the calls it asked for, or both."""

    text: str
    tool_calls: tuple[ToolCall, ...]
    usage: Usage
    model: str
    cached: bool = False

    def message(self) -> Message:
        """This turn as an assistant message, to send back with the tool results."""
        msg: Message = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.raw_arguments},
                }
                for c in self.tool_calls
            ]
        return msg


def parse_tool_calls(raw: Sequence[dict[str, Any]]) -> tuple[ToolCall, ...]:
    """Tool calls from OpenAI-format dicts ({id, function: {name, arguments}})."""
    calls = []
    for n, item in enumerate(raw):
        fn = item.get("function") or {}
        args = fn.get("arguments")
        text = args if isinstance(args, str) else json.dumps(args or {})
        try:
            parsed = json.loads(text) if text.strip() else {}
        except json.JSONDecodeError:
            parsed = None
        calls.append(
            ToolCall(
                str(item.get("id") or f"call_{n}"),
                str(fn.get("name") or ""),
                parsed if isinstance(parsed, dict) else None,
                text,
            )
        )
    return tuple(calls)


class Embedder(Protocol):
    model: str
    dim: int

    async def embed(
        self, texts: Sequence[str], *, kind: EmbedKind = "document"
    ) -> list[list[float]]: ...


class ChatModel(Protocol):
    model: str

    async def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResult: ...

    async def structured[T: BaseModel](
        self,
        messages: Sequence[Message],
        schema: type[T],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        retries: int = 1,
    ) -> StructuredResult[T]: ...


class ToolChatModel(ChatModel, Protocol):
    """A chat model that can also call functions (tools)."""

    async def tool_turn(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ToolTurn: ...


# ---------------------------------------------------------------- embeddings


def _prefixes(model: str) -> tuple[str, str]:
    name = model.split("/", 1)[-1].split(":", 1)[0]
    return EMBED_PREFIXES.get(name, ("", ""))


def query_text(model: str, text: str) -> str:
    """`text` as `model` wants a search query."""
    return _prefixes(model)[1] + text


def _vector(item: Any) -> list[float]:
    return list(item["embedding"] if isinstance(item, dict) else item.embedding)


class LiteLLMEmbedder:
    def __init__(
        self,
        model: str,
        dim: int,
        *,
        api_base: str | None = None,
        cache: DiskCache | None = None,
        batch_size: int = 64,
        timeout: float = 60,
    ) -> None:
        self.model = model
        self.dim = dim
        self.api_base = api_base
        self.cache = cache
        self.batch_size = batch_size
        self.timeout = timeout
        self._doc_prefix, self._query_prefix = _prefixes(model)

    async def embed(
        self, texts: Sequence[str], *, kind: EmbedKind = "document"
    ) -> list[list[float]]:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot embed empty text")
        prefix = self._query_prefix if kind == "query" else self._doc_prefix
        inputs = [prefix + t for t in texts]
        keys = [cache_key(["embed", self.model, s]) for s in inputs]
        out: list[list[float] | None] = [self.cache.get(k) if self.cache else None for k in keys]

        missing = [i for i, v in enumerate(out) if v is None]
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            vectors = await self._call([inputs[i] for i in batch])
            for i, vec in zip(batch, vectors, strict=True):
                out[i] = vec
                if self.cache:
                    self.cache.set(keys[i], vec)
        return [v for v in out if v is not None]

    async def _call(self, inputs: list[str]) -> list[list[float]]:
        litellm = _import_litellm()

        kwargs: dict[str, Any] = {"timeout": self.timeout}
        if self.api_base:
            kwargs["api_base"] = self.api_base
        try:
            resp = await litellm.aembedding(model=self.model, input=inputs, **kwargs)
        except Exception as exc:
            raise LLMError(f"embedding call to {self.model} failed: {exc}") from exc
        vectors = [_vector(item) for item in resp.data]
        if len(vectors) != len(inputs):
            raise LLMError(f"{self.model} returned {len(vectors)} vectors for {len(inputs)} texts")
        for vec in vectors:
            if len(vec) != self.dim:
                raise LLMError(
                    f"{self.model} returns {len(vec)}-dimension vectors but embedding_dim is "
                    f"{self.dim}; set REMFOLD_EMBEDDING_DIM={len(vec)} on a new database"
                )
        return vectors


# ---------------------------------------------------------------- retries

_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


def is_transient(exc: BaseException) -> bool:
    """A rate limit, timeout, dropped connection or server error: worth retrying.
    Bad requests, auth and billing errors (such as 402, no credit) are not."""
    litellm = _import_litellm()
    transient = (
        litellm.RateLimitError,
        litellm.Timeout,
        litellm.APIConnectionError,
        litellm.ServiceUnavailableError,
        litellm.InternalServerError,
    )
    if isinstance(exc, transient):
        return True
    return getattr(exc, "status_code", None) in _TRANSIENT_STATUS


def backoff_seconds(exc: BaseException, attempt: int, cap: float = 60.0) -> float:
    """The server's Retry-After when it gives one, else exponential with jitter."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        retry_after = float(headers.get("retry-after", ""))
    except (TypeError, ValueError):
        retry_after = None
    if retry_after is not None and retry_after >= 0:
        return min(cap, retry_after + random.uniform(0, 1))
    return min(cap, 2.0 ** (attempt + 1)) * random.uniform(0.5, 1.0)


# ---------------------------------------------------------------- chat

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def _strip_fence(text: str) -> str:
    match = _FENCE.match(text)
    return match.group(1) if match else text.strip()


class LiteLLMChat:
    def __init__(
        self,
        model: str,
        *,
        api_base: str | None = None,
        cache: DiskCache | None = None,
        ollama_think: bool = False,
        ollama_num_ctx: int | None = None,
        timeout: float = 600,
        retries: int = 6,
        max_backoff: float = 60.0,
    ) -> None:
        self.model = model
        self.api_base = api_base
        self.cache = cache
        self.ollama_think = ollama_think
        self.ollama_num_ctx = ollama_num_ctx
        self.timeout = timeout
        self.retries = retries  # for rate limits and transient errors; not in cache keys
        self.max_backoff = max_backoff

    def _provider_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"timeout": self.timeout}
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.model.startswith("ollama"):
            kwargs["think"] = self.ollama_think
            if self.ollama_num_ctx:
                kwargs["num_ctx"] = self.ollama_num_ctx
        return kwargs

    async def _call(
        self,
        messages: Sequence[Message],
        temperature: float,
        max_tokens: int | None,
        **extra: Any,
    ) -> tuple[Any, Usage]:
        litellm = _import_litellm()

        kwargs = self._provider_kwargs()
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        kwargs.update({k: v for k, v in extra.items() if v is not None})
        for attempt in range(self.retries + 1):
            try:
                resp = await litellm.acompletion(
                    model=self.model, messages=list(messages), temperature=temperature, **kwargs
                )
                break
            except Exception as exc:
                if attempt < self.retries and is_transient(exc):
                    await asyncio.sleep(backoff_seconds(exc, attempt, self.max_backoff))
                    continue
                raise LLMError(f"chat call to {self.model} failed: {exc}") from exc
        usage = getattr(resp, "usage", None)
        # A provider that filtered the reply may send no choice at all: an empty one.
        nothing = SimpleNamespace(content="", tool_calls=None)
        return resp.choices[0].message if resp.choices else nothing, Usage(
            getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0
        )

    async def _complete(
        self,
        messages: Sequence[Message],
        temperature: float,
        max_tokens: int | None,
        response_format: type[BaseModel] | None = None,
    ) -> tuple[str, Usage]:
        message, usage = await self._call(
            messages, temperature, max_tokens, response_format=response_format
        )
        return message.content or "", usage

    def _key(self, kind: str, messages: Sequence[Message], **params: Any) -> str | None:
        if self.cache is None or params.get("temperature") != 0:
            return None
        return cache_key([kind, self.model, list(messages), self._provider_kwargs(), params])

    async def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResult:
        """A plain reply. `json_mode` asks the provider for a JSON object, with no schema."""
        params: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens}
        if json_mode:  # only then, so existing cache keys stay valid
            params["json_mode"] = True
        key = self._key("chat", messages, **params)
        if key and (hit := self.cache.get(key)) is not None:  # type: ignore[union-attr]
            return ChatResult(hit["text"], Usage(*hit["usage"]), self.model, cached=True)
        message, usage = await self._call(
            messages,
            temperature,
            max_tokens,
            response_format={"type": "json_object"} if json_mode else None,
        )
        text = message.content or ""
        if key:
            self.cache.set(key, {"text": text, "usage": [usage.tokens_in, usage.tokens_out]})  # type: ignore[union-attr]
        return ChatResult(text, usage, self.model)

    async def tool_turn(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ToolTurn:
        """One turn with function calling: `tools` are OpenAI-format definitions."""
        key = self._key(
            "tools", messages, temperature=temperature, max_tokens=max_tokens, tools=list(tools)
        )
        if key and (hit := self.cache.get(key)) is not None:  # type: ignore[union-attr]
            calls = parse_tool_calls(hit["tool_calls"])
            return ToolTurn(hit["text"], calls, Usage(*hit["usage"]), self.model, cached=True)
        message, usage = await self._call(messages, temperature, max_tokens, tools=list(tools))
        raw_calls = [
            {
                "id": getattr(c, "id", None),
                "function": {
                    "name": getattr(c.function, "name", None),
                    "arguments": getattr(c.function, "arguments", None),
                },
            }
            for c in (getattr(message, "tool_calls", None) or [])
        ]
        turn = ToolTurn(message.content or "", parse_tool_calls(raw_calls), usage, self.model)
        if key:
            self.cache.set(  # type: ignore[union-attr]
                key,
                {
                    "text": turn.text,
                    "tool_calls": turn.message().get("tool_calls", []),
                    "usage": [usage.tokens_in, usage.tokens_out],
                },
            )
        return turn

    async def structured[T: BaseModel](
        self,
        messages: Sequence[Message],
        schema: type[T],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        retries: int = 1,
    ) -> StructuredResult[T]:
        """Ask for JSON matching `schema`. Invalid output gets `retries` repair
        attempts, then raises `InvalidReply`."""
        schema_id = [schema.__module__, schema.__qualname__, schema.model_json_schema()]
        key = self._key(
            "structured", messages, temperature=temperature, max_tokens=max_tokens, schema=schema_id
        )
        if key and (hit := self.cache.get(key)) is not None:  # type: ignore[union-attr]
            value = schema.model_validate_json(hit["json"])
            return StructuredResult(value, Usage(*hit["usage"]), self.model, cached=True)

        convo = list(messages)
        total = Usage()
        for attempt in range(retries + 1):
            text, usage = await self._complete(convo, temperature, max_tokens, schema)
            total += usage
            raw = _strip_fence(text)
            try:
                value = schema.model_validate_json(raw)
            except ValidationError as exc:
                if attempt == retries:
                    raise InvalidReply(
                        f"{self.model} did not return valid {schema.__name__} "
                        f"after {retries + 1} attempts: {exc}",
                        total,
                    ) from exc
                convo += [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": f"That JSON does not match the schema:\n{exc}\n"
                        "Reply with corrected JSON only.",
                    },
                ]
                continue
            if key:
                self.cache.set(  # type: ignore[union-attr]
                    key, {"json": raw, "usage": [total.tokens_in, total.tokens_out]}
                )
            return StructuredResult(value, total, self.model)
        raise AssertionError("unreachable")


# ---------------------------------------------------------------- factories


def _cache(settings: Settings) -> DiskCache | None:
    if not settings.cache_dir:
        return None
    try:
        return DiskCache(settings.cache_dir)
    except (OSError, sqlite3.Error) as exc:
        log.warning("no cache of model replies in %s: %s", settings.cache_dir, exc)
        return None


def get_embedder(settings: Settings | None = None) -> LiteLLMEmbedder:
    s = settings or get_settings()
    return LiteLLMEmbedder(
        s.embedding_model,
        s.embedding_dim,
        api_base=s.llm_api_base,
        cache=_cache(s),
        timeout=s.embedding_timeout,
    )


def get_chat_model(
    settings: Settings | None = None, *, role: Literal["agent", "dream"] = "agent"
) -> LiteLLMChat:
    s = settings or get_settings()
    return LiteLLMChat(
        s.dream_model if role == "dream" else s.llm_model,
        api_base=s.llm_api_base,
        cache=_cache(s),
        ollama_think=s.ollama_think,
        ollama_num_ctx=s.ollama_num_ctx,
        timeout=s.llm_timeout,
        retries=s.llm_retries,
    )
