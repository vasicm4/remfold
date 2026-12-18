import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from pydantic import BaseModel

from remfold.config import Settings
from remfold.core.cache import DiskCache, cache_key
from remfold.core.fakes import FakeChat, FakeEmbedder
from remfold.core.llm import LiteLLMChat, LiteLLMEmbedder, LLMError, get_chat_model, get_embedder


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


class Fact(BaseModel):
    subject: str
    preference: str


# ---------------------------------------------------------------- cache


def test_disk_cache_roundtrip_and_persistence(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    key = cache_key(["embed", "m", "hello"])
    assert cache.get(key) is None
    cache.set(key, [0.1, 0.2])
    cache.close()
    assert DiskCache(tmp_path).get(key) == [0.1, 0.2]
    assert cache_key({"a": 1, "b": 2}) == cache_key({"b": 2, "a": 1})


# ---------------------------------------------------------------- fakes


async def test_fake_embedder_ranks_by_shared_words() -> None:
    emb = FakeEmbedder(dim=64)
    [a, b, c] = await emb.embed(["never write scripts in tmp", "scripts in tmp", "dinner plans"])
    assert len(a) == 64 and math.isclose(sum(x * x for x in a), 1.0)
    assert cosine(a, b) > cosine(a, c)
    assert (await emb.embed(["never write scripts in tmp"]))[0] == a
    with pytest.raises(ValueError):
        await emb.embed(["  "])


async def test_fake_chat_scripted_and_structured() -> None:
    chat = FakeChat(["hi", "not json", '{"subject": "s", "preference": "p"}'])
    assert (await chat.chat([{"role": "user", "content": "hello"}])).text == "hi"
    result = await chat.structured([{"role": "user", "content": "x"}], Fact)
    assert result.value == Fact(subject="s", preference="p")
    with pytest.raises(LLMError, match="ran out"):
        await chat.chat([])


# ---------------------------------------------------------------- embedder


class EmbedSpy:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.inputs: list[list[str]] = []

    async def __call__(self, *, model: str, input: list[str], **kw: Any) -> Any:
        self.inputs.append(input)
        return SimpleNamespace(data=[{"embedding": [float(len(s))] * self.dim} for s in input])


async def test_embedder_prefixes_batches_and_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spy = EmbedSpy(dim=4)
    monkeypatch.setattr(litellm, "aembedding", spy)
    emb = LiteLLMEmbedder("ollama/nomic-embed-text", 4, cache=DiskCache(tmp_path), batch_size=2)

    vecs = await emb.embed(["a", "bb", "ccc"])
    assert len(vecs) == 3
    assert spy.inputs == [
        ["search_document: a", "search_document: bb"],
        ["search_document: ccc"],
    ]
    await emb.embed(["a", "bb", "ccc"])  # all cached
    assert len(spy.inputs) == 2
    await emb.embed(["a"], kind="query")  # different prefix, so a miss
    assert spy.inputs[-1] == ["search_query: a"]


async def test_embedder_without_known_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = EmbedSpy(dim=4)
    monkeypatch.setattr(litellm, "aembedding", spy)
    await LiteLLMEmbedder("openai/text-embedding-3-small", 4).embed(["a"], kind="query")
    assert spy.inputs == [["a"]]


async def test_embedder_rejects_wrong_dimension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "aembedding", EmbedSpy(dim=768))
    with pytest.raises(LLMError, match="REMFOLD_EMBEDDING_DIM=768"):
        await LiteLLMEmbedder("ollama/nomic-embed-text", 1536).embed(["a"])


async def test_embedder_rejects_empty_text() -> None:
    with pytest.raises(ValueError):
        await LiteLLMEmbedder("ollama/nomic-embed-text", 4).embed(["ok", ""])


# ---------------------------------------------------------------- chat


class ChatSpy:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        content = self.replies.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


MSGS = [{"role": "user", "content": "Extract the preference."}]


async def test_chat_turns_thinking_off_for_ollama_only(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = ChatSpy(["ok", "ok"])
    monkeypatch.setattr(litellm, "acompletion", spy)
    await LiteLLMChat("ollama_chat/gemma4").chat(MSGS)
    await LiteLLMChat("openai/gpt-4o-mini").chat(MSGS)
    assert spy.calls[0]["think"] is False
    assert "think" not in spy.calls[1]


async def test_chat_caches_only_at_temperature_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spy = ChatSpy(["one", "two", "three"])
    monkeypatch.setattr(litellm, "acompletion", spy)
    chat = LiteLLMChat("ollama_chat/gemma4", cache=DiskCache(tmp_path))

    first = await chat.chat(MSGS)
    again = await chat.chat(MSGS)
    assert (first.text, first.cached) == ("one", False)
    assert (again.text, again.cached, again.usage.tokens_in) == ("one", True, 10)
    assert (await chat.chat(MSGS, temperature=0.7)).text == "two"
    assert (await chat.chat(MSGS, temperature=0.7)).text == "three"


async def test_tool_turn_parses_calls_and_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    async def spy(**kwargs: Any) -> Any:
        calls.append(kwargs)
        call = SimpleNamespace(
            id="c1",
            function=SimpleNamespace(name="add_memory", arguments='{"path": "a.md"}'),
        )
        bad = SimpleNamespace(id="c2", function=SimpleNamespace(name="x", arguments="not json"))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[call, bad]))],
            usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3),
        )

    monkeypatch.setattr(litellm, "acompletion", spy)
    chat = LiteLLMChat("ollama_chat/gemma4", cache=DiskCache(tmp_path))
    tools = [{"type": "function", "function": {"name": "add_memory", "parameters": {}}}]
    turn = await chat.tool_turn(MSGS, tools)
    assert calls[0]["tools"] == tools and not turn.cached
    first, second = turn.tool_calls
    assert (first.id, first.name, first.arguments) == ("c1", "add_memory", {"path": "a.md"})
    assert second.arguments is None and second.raw_arguments == "not json"
    msg = turn.message()
    assert msg["role"] == "assistant" and msg["tool_calls"][0]["function"]["name"] == "add_memory"

    again = await chat.tool_turn(MSGS, tools)
    assert again.cached and again.tool_calls == turn.tool_calls and len(calls) == 1
    # Different tools are a different request.
    await chat.tool_turn(MSGS, [])
    assert len(calls) == 2


async def test_json_mode_is_sent_and_cached_apart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spy = ChatSpy(['{"a": 1}', "plain"])
    monkeypatch.setattr(litellm, "acompletion", spy)
    chat = LiteLLMChat("ollama_chat/gemma4", cache=DiskCache(tmp_path))
    assert (await chat.chat(MSGS, json_mode=True)).text == '{"a": 1}'
    assert spy.calls[0]["response_format"] == {"type": "json_object"}
    assert (await chat.chat(MSGS)).text == "plain"
    assert "response_format" not in spy.calls[1]
    assert (await chat.chat(MSGS, json_mode=True)).cached


async def test_fake_chat_tool_turn() -> None:
    chat = FakeChat(
        ['{"tool_calls": [{"name": "search_memory", "arguments": {"query": "q"}}]}', "DONE"]
    )
    turn = await chat.tool_turn(MSGS, [])
    assert turn.tool_calls[0].name == "search_memory" and turn.tool_calls[0].arguments == {
        "query": "q"
    }
    assert (await chat.tool_turn(MSGS, [])).text == "DONE"


async def test_chat_retries_rate_limits_but_not_billing_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def no_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("remfold.core.llm.asyncio.sleep", no_sleep)
    spy = ChatSpy(["ok"])
    failures = [litellm.RateLimitError("slow down", "mistral", "m")] * 2

    async def flaky(**kwargs: Any) -> Any:
        if failures:
            raise failures.pop()
        return await spy(**kwargs)

    monkeypatch.setattr(litellm, "acompletion", flaky)
    assert (await LiteLLMChat("mistral/m").chat(MSGS)).text == "ok"
    assert len(sleeps) == 2 and all(0 < s <= 60 for s in sleeps)

    calls = 0

    async def no_credit(**kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        raise litellm.BadRequestError("You need a subscription", "mistral", "m")

    monkeypatch.setattr(litellm, "acompletion", no_credit)
    with pytest.raises(LLMError, match="subscription"):
        await LiteLLMChat("mistral/m").chat(MSGS)
    assert calls == 1

    always = litellm.RateLimitError("slow down", "mistral", "m")

    async def limited(**kwargs: Any) -> Any:
        raise always

    monkeypatch.setattr(litellm, "acompletion", limited)
    sleeps.clear()
    with pytest.raises(LLMError):
        await LiteLLMChat("mistral/m", retries=3).chat(MSGS)
    assert len(sleeps) == 3


def test_backoff_follows_retry_after() -> None:
    from remfold.core.llm import backoff_seconds

    exc = Exception("429")
    exc.response = SimpleNamespace(headers={"retry-after": "7"})  # type: ignore[attr-defined]
    assert 7 <= backoff_seconds(exc, 0) <= 8
    assert backoff_seconds(exc, 0, cap=3) == 3
    assert 4 <= backoff_seconds(Exception(), 2) <= 8  # 2**3 with jitter
    assert backoff_seconds(Exception(), 20) <= 60


def test_api_keys_are_exported_from_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from remfold.config import export_api_keys

    env = tmp_path / ".env"
    env.write_text("FOO_API_KEY=from-file\nBAR_API_KEY=from-file\nOTHER=x\nEMPTY_API_KEY=\n")
    monkeypatch.delenv("FOO_API_KEY", raising=False)
    monkeypatch.setenv("BAR_API_KEY", "already-set")
    monkeypatch.delenv("OTHER", raising=False)
    assert export_api_keys(env) == ["FOO_API_KEY"]
    import os

    assert os.environ["FOO_API_KEY"] == "from-file"
    assert os.environ["BAR_API_KEY"] == "already-set" and "OTHER" not in os.environ
    assert export_api_keys(tmp_path / "missing.env") == []
    monkeypatch.delenv("FOO_API_KEY")


async def test_structured_repairs_bad_json_once(monkeypatch: pytest.MonkeyPatch) -> None:
    good = json.dumps({"subject": "scripts", "preference": "not in /tmp"})
    spy = ChatSpy(['{"subject": "scripts"}', f"```json\n{good}\n```"])
    monkeypatch.setattr(litellm, "acompletion", spy)

    result = await LiteLLMChat("ollama_chat/gemma4").structured(MSGS, Fact)
    assert result.value.preference == "not in /tmp"
    assert (result.usage.tokens_in, result.usage.tokens_out) == (20, 10)
    assert spy.calls[0]["response_format"] is Fact
    repair = spy.calls[1]["messages"]
    assert repair[-1]["role"] == "user" and "does not match the schema" in repair[-1]["content"]


async def test_structured_gives_up_after_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "acompletion", ChatSpy(["nope", "still nope"]))
    with pytest.raises(LLMError, match="after 2 attempts"):
        await LiteLLMChat("ollama_chat/gemma4").structured(MSGS, Fact)


async def test_provider_errors_become_llm_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom(**kwargs: Any) -> Any:
        raise ConnectionError("connection refused")

    monkeypatch.setattr(litellm, "acompletion", boom)
    with pytest.raises(LLMError, match="connection refused"):
        await LiteLLMChat("ollama_chat/gemma4").chat(MSGS)


def test_factories_follow_settings(tmp_path: Path) -> None:
    s = Settings(_env_file=None, dream_model="ollama_chat/other", cache_dir=tmp_path)
    assert get_chat_model(s).model == s.llm_model
    assert get_chat_model(s, role="dream").model == "ollama_chat/other"
    emb = get_embedder(s)
    assert (emb.model, emb.dim, emb.cache is not None) == (s.embedding_model, 768, True)
    assert get_embedder(Settings(_env_file=None, cache_dir=None)).cache is None


# ---------------------------------------------------------------- live (Ollama)


@pytest.mark.live
async def test_live_embedding_finds_paraphrase(ollama: Settings) -> None:
    emb = get_embedder(ollama)
    docs = await emb.embed(
        ["Never write scripts in the /tmp directory.", "The team dinner is on Friday."]
    )
    [query] = await emb.embed(["where am I allowed to put temporary script files?"], kind="query")
    assert len(query) == ollama.embedding_dim
    assert cosine(query, docs[0]) > cosine(query, docs[1])


@pytest.mark.live
async def test_live_structured_output(ollama: Settings) -> None:
    chat = get_chat_model(ollama)
    result = await chat.structured(
        [{"role": "user", "content": "Extract the preference: 'Never write scripts in /tmp.'"}],
        Fact,
    )
    assert "tmp" in result.value.preference.lower()
    assert result.usage.tokens_out > 0
