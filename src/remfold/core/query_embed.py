"""Embed one search query quickly, for the hook that runs before every prompt.

Importing LiteLLM takes seconds, more than the search itself. The default
model and the common hosted ones need one plain HTTP request, so that is made
here directly. Any other model, or an endpoint of one's own, goes through
LiteLLM. The vectors are the same either way.
"""

import asyncio
import http.client
import json
import math
import os
import urllib.request
from collections.abc import Sequence
from typing import Any

from remfold.config import Settings
from remfold.core.llm import EmbedKind, LLMError, get_embedder, query_text

OLLAMA = "http://localhost:11434"
# Provider: the endpoint, the variable with its key, and one that moves the endpoint.
HOSTED = {
    "mistral": ("https://api.mistral.ai/v1/embeddings", "MISTRAL_API_KEY", "MISTRAL_API_BASE"),
    "openai": ("https://api.openai.com/v1/embeddings", "OPENAI_API_KEY", "OPENAI_API_BASE"),
}


def _direct_request(s: Settings, text: str) -> urllib.request.Request | None:
    """The request that embeds `text`, or None if it takes LiteLLM to make it."""
    provider, _, model = s.embedding_model.partition("/")
    headers = {"Content-Type": "application/json"}
    if provider == "ollama":
        base = (s.llm_api_base or os.environ.get("OLLAMA_API_BASE") or OLLAMA).rstrip("/")
        url = f"{base.removesuffix('/api')}/api/embed"
        key = os.environ.get("OLLAMA_API_KEY")
    elif provider in HOSTED:
        url, key_name, base_name = HOSTED[provider]
        key = os.environ.get(key_name)
        moved = s.llm_api_base or os.environ.get(base_name) or os.environ.get("OPENAI_BASE_URL")
        if not key or moved:
            return None
    else:
        return None
    if not url.startswith(("http://", "https://")):
        return None
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return urllib.request.Request(
        url, json.dumps({"model": model, "input": [text]}).encode(), headers
    )


def _send(request: urllib.request.Request, provider: str, timeout: float) -> list[float]:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply: Any = json.load(response)
    vector = reply["embeddings"][0] if provider == "ollama" else reply["data"][0]["embedding"]
    return [float(x) for x in vector]


async def embed_query(s: Settings, text: str, max_wait: float) -> list[float]:
    """The vector of `text` as a search query. Raises `LLMError`."""
    request = _direct_request(s, query_text(s.embedding_model, text))
    if request is None:
        embedder = get_embedder(s.model_copy(update={"embedding_timeout": max_wait}))
        [vector] = await embedder.embed([text], kind="query")
        return vector
    provider = s.embedding_model.partition("/")[0]
    try:
        vector = await asyncio.to_thread(_send, request, provider, max_wait)
    except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError) as exc:
        raise LLMError(f"embedding call to {s.embedding_model} failed: {exc}") from exc
    if len(vector) != s.embedding_dim or not all(map(math.isfinite, vector)):
        raise LLMError(
            f"{s.embedding_model} returned {len(vector)} numbers, not {s.embedding_dim} finite ones"
        )
    return vector


class QueryEmbedder:
    """`embed_query` for a `Searcher`, which goes on by keyword if it fails:
    `error` then says why."""

    def __init__(self, s: Settings, max_wait: float) -> None:
        self.settings, self.max_wait = s, max_wait
        self.model, self.dim = s.embedding_model, s.embedding_dim
        self.error: LLMError | None = None

    async def embed(self, texts: Sequence[str], *, kind: EmbedKind = "query") -> list[list[float]]:
        try:
            return [await embed_query(self.settings, text, self.max_wait) for text in texts]
        except LLMError as exc:
            self.error = exc
            raise
