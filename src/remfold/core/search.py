"""Hybrid search over memory: vector similarity plus full-text rank, merged
with reciprocal rank fusion (RRF).

It covers both stores: steps of past sessions (episodic) and chunks of memory
files (derived). With scope "all", rows from both are ranked together on each
side, so a close chunk outranks a distant step and vice versa.

Each side ranks its own top `candidates` rows. A row's score is the sum of
1 / (rrf_k + rank) over the sides that found it, so a row both sides agree on
beats one only a single side found. That avoids tuning weights between cosine
distances and text ranks, which are on unrelated scales.

The keyword side ORs the query's words, so any shared word is a match. Rows
not embedded yet are still found by keyword, and if the embedding model is
down the search falls back to keywords alone rather than failing.

A search can be narrowed to a project or to the sessions of some days. It then
compares with every row that is left, not through the vector index: that looks
at the closest rows of all memory first, and gives up when few of them fit.
"""

import logging
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pgvector import Vector
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from remfold.core.chunking import places_of
from remfold.core.episodes import Role
from remfold.core.llm import Embedder, LLMError
from remfold.projects import in_project

log = logging.getLogger("remfold.search")

# pgvector rejects hnsw.ef_search above 1000, so no side ranks more rows than that.
MAX_CANDIDATES = 1000


Scope = Literal["episodic", "derived", "all"]
SCOPES: tuple[Scope, ...] = ("episodic", "derived", "all")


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


@dataclass(frozen=True)
class ChunkHit:
    """Lines of a derived memory file that matched the query."""

    chunk_id: int
    file_id: int
    path: str
    line_start: int
    line_end: int
    text: str
    updated_at: datetime
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    under: str = ""  # the heading and list items it stands under


Hit = StepHit | ChunkHit

# One candidate query per store and per side. Each runs on its own table, so it
# can use that table's HNSW or GIN index; the two are then ranked together.
_VEC_SOURCE = """
    (SELECT '{kind}'::text AS kind, id, embedding <=> %(emb)s::vector AS dist
     FROM {table}
     WHERE %(emb)s::vector IS NOT NULL AND namespace = %(ns)s AND embedding IS NOT NULL{only}
     ORDER BY {order}
     LIMIT %(n)s)"""

_KW_SOURCE = """
    (SELECT '{kind}'::text AS kind, id, ts_rank_cd(tsv, remfold_or_query(%(q)s)) AS r
     FROM {table}
     WHERE namespace = %(ns)s AND tsv @@ remfold_or_query(%(q)s){only}
     ORDER BY r DESC, id DESC
     LIMIT %(n)s)"""

_SEARCH = """
WITH vec AS (
    SELECT kind, id, row_number() OVER (ORDER BY dist, kind, id) AS rank
    FROM ({vec_sources}) v
    ORDER BY dist, kind, id
    LIMIT %(n)s
),
kw AS (
    SELECT kind, id, row_number() OVER (ORDER BY r DESC, kind, id DESC) AS rank
    FROM ({kw_sources}) k
    ORDER BY r DESC, kind, id DESC
    LIMIT %(n)s
),
fused AS (
    SELECT coalesce(vec.kind, kw.kind) AS kind,
           coalesce(vec.id, kw.id) AS id,
           coalesce(1.0 / (%(k)s + vec.rank), 0) + coalesce(1.0 / (%(k)s + kw.rank), 0) AS score,
           vec.rank AS vector_rank,
           kw.rank AS keyword_rank
    FROM vec FULL OUTER JOIN kw ON vec.kind = kw.kind AND vec.id = kw.id
)
SELECT f.kind, f.id, f.score::float8 AS score,
       f.vector_rank::int AS vector_rank, f.keyword_rank::int AS keyword_rank,
       s.episode_id, s.seq, s.role, s.content, s.created_at,
       c.file_id, mf.path, c.line_start, c.line_end, c.text, mf.updated_at
FROM fused f
LEFT JOIN steps s ON f.kind = 'step' AND s.id = f.id
LEFT JOIN memory_chunks c ON f.kind = 'chunk' AND c.id = f.id
LEFT JOIN memory_files mf ON mf.id = c.file_id
-- Ties go to derived memory (curated) over raw steps, then to the newest.
ORDER BY f.score DESC, (f.kind = 'chunk') DESC,
         coalesce(s.created_at, mf.updated_at) DESC, f.id DESC
LIMIT %(limit)s
"""

# HNSW returns at most ef_search rows per scan; keep it at least the candidate
# count so the vector side is not cut short. And since the namespace filter is
# applied after the index scan, other users' closer rows could still leave too
# few: pgvector 0.8+ can keep scanning until the filter is met (iterative scan).
# Older versions reject that setting, so it is set by extension version. (Asking
# the server whether the setting exists fails in a fresh session, before the
# library is loaded.)
HNSW_SETTINGS = """
SELECT set_config('hnsw.ef_search', %s, true),
       (SELECT set_config('hnsw.iterative_scan', 'strict_order', true)
        FROM pg_extension
        WHERE extname = 'vector'
          AND string_to_array(extversion, '.')::int[] >= '{0,8}'::int[])
"""

_SOURCES: dict[Scope, tuple[tuple[str, str], ...]] = {
    "episodic": (("step", "steps"),),
    "derived": (("chunk", "memory_chunks"),),
    "all": (("step", "steps"), ("chunk", "memory_chunks")),
}


# Which rows a search is narrowed to. The days are those that hits are shown with.
_ONLY_PROJECT = {
    "step": " AND episode_id IN (SELECT id FROM episodes"
    " WHERE namespace = %(ns)s AND metadata->>'cwd' = ANY (%(folders)s))",
    "chunk": " AND file_id = ANY (%(files)s)",
}
_SINCE = " AND (created_at AT TIME ZONE 'UTC')::date >= %(since)s"
_UNTIL = " AND (created_at AT TIME ZONE 'UTC')::date <= %(until)s"


def _search_sql(scope: Scope, project: bool, since: bool, until: bool) -> str:
    sources = _SOURCES[scope]
    only = {
        kind: (_ONLY_PROJECT[kind] if project else "")
        + (_SINCE if since else "")
        + (_UNTIL if until else "")
        for kind, _ in sources
    }
    distance = "embedding <=> %(emb)s::vector"
    # The index can't give this order, so every row that is left is compared.
    order = f"({distance}) + 0" if project or since or until else distance
    return _SEARCH.format(
        vec_sources=" UNION ALL ".join(
            _VEC_SOURCE.format(kind=k, table=t, only=only[k], order=order) for k, t in sources
        ),
        kw_sources=" UNION ALL ".join(
            _KW_SOURCE.format(kind=k, table=t, only=only[k]) for k, t in sources
        ),
    )


def _hit(row: dict[str, Any], places: dict[int, dict[int, str]]) -> Hit:
    ranks = {
        "score": row["score"],
        "vector_rank": row["vector_rank"],
        "keyword_rank": row["keyword_rank"],
    }
    if row["kind"] == "step":
        return StepHit(
            step_id=row["id"],
            episode_id=row["episode_id"],
            seq=row["seq"],
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
            **ranks,
        )
    return ChunkHit(
        chunk_id=row["id"],
        file_id=row["file_id"],
        path=row["path"],
        line_start=row["line_start"],
        line_end=row["line_end"],
        text=row["text"],
        updated_at=row["updated_at"],
        under=places.get(row["file_id"], {}).get(row["line_start"], ""),
        **ranks,
    )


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

    async def _query_vector(self, query: str) -> str | None:
        try:
            [vec] = await self.embedder.embed([query], kind="query")
        except LLMError:
            log.warning("query embedding failed; searching by keyword only", exc_info=True)
            return None
        return Vector(vec).to_text()  # so that any connection will do

    async def search(
        self,
        namespace: str,
        query: str,
        *,
        scope: Scope = "all",
        k: int = 10,
        project: str | None = None,
        since: date | None = None,
        until: date | None = None,
    ) -> list[Hit]:
        """The `k` best matches for `query` in `namespace`.

        `scope` picks the stores: past session steps ("episodic"), lines of
        memory files ("derived"), or both ranked together ("all").

        `project`, the name of a repository's folder, keeps what was said in it
        and its own memory files. `since` and `until`, both included, keep what
        was said on those days (in UTC). Lines of files have no date, so with
        either only sessions are searched.
        """
        if scope not in _SOURCES:
            raise ValueError(f"scope must be one of {', '.join(SCOPES)}, not {scope!r}")
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError("k must be at least 1")
        if since or until:
            if scope == "derived":
                raise ValueError("memory files have no dates; leave out since and until")
            if since and until and since > until:
                raise ValueError(f"since ({since}) is after until ({until})")
            scope = "episodic"
        emb = await self._query_vector(query)
        params = {
            "ns": namespace,
            "q": query,
            "emb": emb,
            "n": min(max(self.candidates, k), MAX_CANDIDATES),
            "k": self.rrf_k,
            "limit": k,
            "since": since,
            "until": until,
        }
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(HNSW_SETTINGS, (str(max(40, params["n"])),))
            if project is not None:
                of = await in_project(conn, namespace, project)
                params |= {"folders": of.folders, "files": of.files}
            sql = _search_sql(scope, project is not None, since is not None, until is not None)
            cur = conn.cursor(row_factory=dict_row)
            await cur.execute(sql, params)
            rows = await cur.fetchall()
            lines: dict[int, list[int]] = {}
            for row in rows:
                if row["kind"] == "chunk":
                    lines.setdefault(row["file_id"], []).append(row["line_start"])
            places: dict[int, dict[int, str]] = {}
            if lines:
                found = await conn.execute(
                    "SELECT id, content FROM memory_files WHERE id = ANY (%s)", (list(lines),)
                )
                places = {id: places_of(text, lines[id]) for id, text in await found.fetchall()}
        return [_hit(row, places) for row in rows]

    async def search_steps(self, namespace: str, query: str, k: int = 10) -> list[StepHit]:
        """The `k` past steps in `namespace` that best match `query`."""
        return await self.search(namespace, query, scope="episodic", k=k)  # type: ignore[return-value]

    async def search_chunks(self, namespace: str, query: str, k: int = 10) -> list[ChunkHit]:
        """The `k` lines of memory files in `namespace` that best match `query`."""
        return await self.search(namespace, query, scope="derived", k=k)  # type: ignore[return-value]
