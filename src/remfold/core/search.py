"""Hybrid search over memory: vector similarity plus full-text rank, merged
with reciprocal rank fusion (RRF).

Each side ranks its own top `candidates` rows. A row's score is the sum of
1 / (rrf_k + rank) over the sides that found it, so a row both sides agree on
beats one only a single side found. That avoids tuning weights between cosine
distances and text ranks, which are on unrelated scales.

The keyword side ORs the query's words, so any shared word is a match. Rows
not embedded yet are still found by keyword, and if the embedding model is
down the search falls back to keywords alone rather than failing.
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from pgvector import Vector
from psycopg.rows import class_row
from psycopg_pool import AsyncConnectionPool

from remfold.core.episodes import Role
from remfold.core.llm import Embedder, LLMError

log = logging.getLogger("remfold.search")

# pgvector rejects hnsw.ef_search above 1000, so no side ranks more rows than that.
MAX_CANDIDATES = 1000


@dataclass(frozen=True)
class StepHit:
    """A step in a past session that matched the query."""

    step_id: int
    episode_id: UUID
    seq: int
    role: Role
    content: str
    created_at: datetime
    score: float
    vector_rank: int | None
    keyword_rank: int | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", Role(self.role))


_STEP_SEARCH = """
WITH vec AS (
    SELECT id, row_number() OVER (ORDER BY dist) AS rank
    FROM (
        SELECT id, embedding <=> %(emb)s AS dist
        FROM steps
        WHERE %(emb)s::vector IS NOT NULL
          AND namespace = %(ns)s AND embedding IS NOT NULL
        ORDER BY embedding <=> %(emb)s
        LIMIT %(n)s
    ) nearest
),
kw AS (
    SELECT id, row_number() OVER (ORDER BY r DESC, id DESC) AS rank
    FROM (
        SELECT id, ts_rank_cd(tsv, remfold_or_query(%(q)s)) AS r
        FROM steps
        WHERE namespace = %(ns)s AND tsv @@ remfold_or_query(%(q)s)
        ORDER BY r DESC, id DESC
        LIMIT %(n)s
    ) matched
),
fused AS (
    SELECT coalesce(vec.id, kw.id) AS id,
           coalesce(1.0 / (%(k)s + vec.rank), 0) + coalesce(1.0 / (%(k)s + kw.rank), 0) AS score,
           vec.rank AS vector_rank,
           kw.rank AS keyword_rank
    FROM vec FULL OUTER JOIN kw ON vec.id = kw.id
)
SELECT s.id AS step_id, s.episode_id, s.seq, s.role, s.content, s.created_at,
       f.score::float8 AS score, f.vector_rank::int AS vector_rank,
       f.keyword_rank::int AS keyword_rank
FROM fused f JOIN steps s ON s.id = f.id
ORDER BY f.score DESC, s.created_at DESC
LIMIT %(limit)s
"""


class Searcher:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        embedder: Embedder,
        *,
        candidates: int = 50,
        rrf_k: int = 60,
    ) -> None:
        self.pool = pool
        self.embedder = embedder
        self.candidates = candidates
        self.rrf_k = rrf_k

    async def _query_vector(self, query: str) -> Vector | None:
        try:
            [vec] = await self.embedder.embed([query], kind="query")
        except LLMError:
            log.warning("query embedding failed; searching by keyword only", exc_info=True)
            return None
        return Vector(vec)

    async def search_steps(self, namespace: str, query: str, k: int = 10) -> list[StepHit]:
        """The `k` past steps in `namespace` that best match `query`."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError("k must be at least 1")
        emb = await self._query_vector(query)
        params = {
            "ns": namespace,
            "q": query,
            "emb": emb,
            "n": min(max(self.candidates, k), MAX_CANDIDATES),
            "k": self.rrf_k,
            "limit": k,
        }
        async with self.pool.connection() as conn, conn.transaction():
            # HNSW returns at most ef_search rows per scan; keep it at least the
            # candidate count so the vector side is not cut short.
            await conn.execute(
                "SELECT set_config('hnsw.ef_search', %s, true)", (str(max(40, params["n"])),)
            )
            cur = conn.cursor(row_factory=class_row(StepHit))
            await cur.execute(_STEP_SEARCH, params)
            return await cur.fetchall()
