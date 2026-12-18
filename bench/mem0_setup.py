"""Mem0 baseline: the open-source `mem0ai` library, on the same models as Remfold.

Install with `uv sync --group bench`. Mem0's telemetry (PostHog) is on by
default; it is switched off here before mem0 is imported, and its home
folder is moved into Remfold's cache.

Fairness: Mem0's own LLM and embedder are replaced by adapters over
Remfold's, so both systems make the same calls (same model, thinking off,
same context window, JSON mode for extraction; nomic-embed-text with the same
document and query prefixes). Each run gets a private in-process Qdrant store,
deleted on close; Mem0 is not given the Remfold database.

Ingest: each session is added in batches of `batch_turns` turns (one
extraction call per batch). Mem0's open-source `add` does not accept a
timestamp and would date everything today, so each batch carries the session
date through Mem0's supported custom-instructions hook (`prompt=`), and the
date is kept in the memory's metadata. A question sees Mem0's top `k` search
results, each with its session date, the way Mem0's own LoCoMo evaluation
shows them.
"""

import asyncio
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Coroutine, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

from bench.data import Conversation, Question
from remfold.config import Settings, get_settings
from remfold.core.llm import ChatModel, Embedder, Usage, get_chat_model, get_embedder

MEM0_PROMPT = (
    "These messages are from a conversation that took place on {date}. Treat that "
    "as the current date: resolve relative dates ('yesterday', 'next month') from "
    "it, and put absolute dates in the memories."
)


def import_mem0(home: Path) -> Any:
    """Import mem0 with telemetry off and its state folder under `home`."""
    os.environ["MEM0_TELEMETRY"] = "False"
    os.environ.setdefault("MEM0_DIR", str(home))
    try:
        import mem0
    except ImportError as exc:
        raise RuntimeError("the mem0 setup needs mem0ai: run `uv sync --group bench`") from exc
    from mem0.memory import telemetry

    if telemetry.MEM0_TELEMETRY:  # imported earlier, before the switch
        raise RuntimeError("mem0 was imported with telemetry on; set MEM0_TELEMETRY=False")
    return mem0


class _Bridge:
    """Mem0 calls its LLM and embedder synchronously, from worker threads
    (asyncio.to_thread). These run Remfold's async models on the main loop."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def run[T](self, coro: Coroutine[Any, Any, T]) -> T:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            coro.close()
            raise RuntimeError("mem0 called a model on the event loop thread; it would deadlock")
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()


class Mem0LLM:
    """Mem0's LLM interface over a Remfold ChatModel. Counts tokens."""

    def __init__(self, chat: ChatModel, bridge: _Bridge, max_tokens: int = 2000) -> None:
        self.chat = chat
        self.bridge = bridge
        self.max_tokens = max_tokens
        self.usage = Usage()
        self.calls = 0

    def generate_response(
        self,
        messages: list[dict[str, str]],
        response_format: Any = None,
        tools: Any = None,
        tool_choice: str = "auto",
    ) -> str:
        if tools:
            raise NotImplementedError("the mem0 bench adapter does not support tools")
        json_mode = isinstance(response_format, dict) and response_format.get("type") in (
            "json_object",
            "json_schema",
        )
        reply = self.bridge.run(
            self.chat.chat(messages, max_tokens=self.max_tokens, json_mode=json_mode)
        )
        self.usage += reply.usage
        self.calls += 1
        return reply.text


class Mem0Embedder:
    """Mem0's embedder interface over a Remfold Embedder (search → query prefix)."""

    def __init__(self, embedder: Embedder, bridge: _Bridge) -> None:
        self.embedder = embedder
        self.bridge = bridge
        self.config = type("Config", (), {"embedding_dims": embedder.dim, "model": embedder.model})

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        return self.embed_batch([text], memory_action)[0]

    def embed_batch(
        self, texts: Sequence[str], memory_action: str | None = "add"
    ) -> list[list[float]]:
        kind = "query" if memory_action == "search" else "document"
        return self.bridge.run(self.embedder.embed(list(texts), kind=kind))


def role_for(conversation: Conversation, speaker: str) -> str:
    """LongMemEval has real user and assistant turns. In LoCoMo two people talk:
    the first speaker is the user, the second the assistant, as in Mem0's
    own LoCoMo evaluation. The name stays in the text either way."""
    if speaker.lower() in ("user", "assistant"):
        return speaker.lower()
    return "user" if speaker == conversation.speakers[0] else "assistant"


class Mem0Setup:
    """Mem0 with the same models (see the module docstring)."""

    name = "mem0"
    views = ("mem0",)
    batch_turns = 10
    k = 10

    def __init__(
        self, settings: Settings | None = None, *, embedder: Embedder | None = None
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder(self.settings)
        self.memory: Any = None
        self.llm: Mem0LLM | None = None
        self.workdir: Path | None = None
        self.users: dict[str, str] = {}
        self.stats: dict[str, dict[str, Any]] = {}

    async def _memory(self) -> Any:
        if self.memory is not None:
            return self.memory
        home = (self.settings.cache_dir or Path(tempfile.gettempdir())) / "mem0"
        home.mkdir(parents=True, exist_ok=True)
        mem0 = import_mem0(home)
        from mem0.utils.factory import EmbedderFactory

        self.workdir = Path(tempfile.mkdtemp(prefix="bench-mem0-", dir=home))
        config = {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "bench",
                    "path": str(self.workdir / "qdrant"),
                    "embedding_model_dims": self.embedder.dim,
                    "on_disk": False,
                },
            },
            # A placeholder: replaced below by an adapter over Remfold's model.
            "llm": {"provider": "litellm", "config": {"model": "placeholder"}},
            "history_db_path": str(self.workdir / "history.db"),
        }
        bridge = _Bridge(asyncio.get_running_loop())
        self.llm = Mem0LLM(get_chat_model(self.settings), bridge)
        embedder = Mem0Embedder(self.embedder, bridge)
        # Mem0 builds its embedder from config, and every provider it knows
        # needs a client or an API key; hand it the adapter instead.
        with patch.object(EmbedderFactory, "create", return_value=embedder):
            memory = mem0.AsyncMemory.from_config(config)
        memory.llm = self.llm
        self.memory = memory
        return memory

    async def ingest(self, conversation: Conversation) -> None:
        memory = await self._memory()
        assert self.llm is not None
        user = f"bench-mem0-{conversation.id}-{uuid.uuid4().hex[:6]}"
        self.users[conversation.id] = user
        calls0, usage0 = self.llm.calls, self.llm.usage
        stats = {"sessions": len(conversation.sessions), "adds": 0, "failed": 0, "memories": 0}
        start = time.perf_counter()
        for session in conversation.sessions:
            date = session.date_time or "an unknown date"
            turns = session.turns
            for i in range(0, len(turns), self.batch_turns):
                messages = [
                    {"role": role_for(conversation, t.speaker), "content": f"{t.speaker}: {t.text}"}
                    for t in turns[i : i + self.batch_turns]
                    if t.text.strip()
                ]
                if not messages:
                    continue
                try:
                    result = await memory.add(
                        messages,
                        user_id=user,
                        metadata={"date": date},
                        prompt=MEM0_PROMPT.format(date=date),
                    )
                except Exception:  # Mem0 raises its own LLMError; keep ingesting
                    stats["failed"] += 1
                    continue
                stats["adds"] += 1
                stats["memories"] += len(result.get("results", []))
        stats["llm_calls"] = self.llm.calls - calls0
        stats["tokens_in"] = self.llm.usage.tokens_in - usage0.tokens_in
        stats["tokens_out"] = self.llm.usage.tokens_out - usage0.tokens_out
        stats["ingest_seconds"] = round(time.perf_counter() - start, 1)
        self.stats[conversation.id] = stats

    async def context(self, conversation: Conversation, question: Question, view: str) -> str:
        memory = await self._memory()
        found = await memory.search(
            question.question, top_k=self.k, filters={"user_id": self.users[conversation.id]}
        )
        lines = []
        for hit in found.get("results", []):
            date = (hit.get("metadata") or {}).get("date", "?")
            lines.append(f"[{date}] {hit.get('memory', '')}")
        return "\n".join(lines) or "(no memories)"

    async def close(self) -> None:
        if self.workdir is not None:
            shutil.rmtree(self.workdir, ignore_errors=True)
