from collections.abc import Sequence
from uuid import UUID, uuid4

import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.config import Settings
from remfold.core.db import open_pool
from remfold.core.embed_queue import EmbeddingWorker
from remfold.core.episodes import EpisodeNotFound, EpisodeStore, Role
from remfold.core.fakes import FakeEmbedder
from remfold.core.files import FileStore
from remfold.core.llm import EmbedKind, LLMError, get_embedder
from remfold.core.migrate import migrate
from remfold.core.search import ChunkHit, Searcher, StepHit
from tests.conftest import TEST_EMBEDDING_DIM as DIM

PLANTED = "Never write scripts in /tmp, use ./scratch instead."
DISTRACTORS = [
    "Can you summarise yesterday's sales numbers by region?",
    "The quarterly report should use the revenue_v2 table.",
    "Please rename the column cust_id to customer_id.",
    "Let's schedule the team sync for Thursday afternoon.",
    "Plot weekly active users as a line chart.",
    "The staging database password rotates every 30 days.",
    "Use pandas for the CSV cleanup, not plain Python.",
    "Draft an email to the analytics team about the outage.",
    "Project Falcon is paused until the budget review.",
    "Prefer dark mode in every dashboard you build.",
]


class DictEmbedder(FakeEmbedder):
    """FakeEmbedder, except texts listed in `aliases` embed like another text.

    That makes "semantic" matches with no shared words testable offline.
    """

    def __init__(self, dim: int, aliases: dict[str, str]) -> None:
        super().__init__(dim)
        self.aliases = aliases

    def vector(self, text: str) -> list[float]:
        return super().vector(self.aliases.get(text, text))


class DownEmbedder(FakeEmbedder):
    async def embed(
        self, texts: Sequence[str], *, kind: EmbedKind = "document"
    ) -> list[list[float]]:
        raise LLMError("ollama is down")


async def log_session(
    store: EpisodeStore, namespace: str, contents: list[str], close: bool = True
) -> UUID:
    ep = await store.open_episode(namespace)
    for i, text in enumerate(contents):
        await store.append_step(ep.id, Role.USER if i % 2 == 0 else Role.ASSISTANT, text)
    if close:
        await store.close_episode(ep.id)
    return ep.id


async def seeded(
    pool: AsyncConnectionPool, embedder: FakeEmbedder, *, embed: bool = True
) -> tuple[EpisodeStore, UUID]:
    store = EpisodeStore(pool)
    await log_session(store, "u1", DISTRACTORS[:5])
    planted_episode = await log_session(store, "u1", [PLANTED, "Got it, I will use ./scratch."])
    await log_session(store, "u1", DISTRACTORS[5:])
    if embed:
        await EmbeddingWorker(pool, embedder).drain()
    return store, planted_episode


async def test_finds_planted_step_by_keyword(pool: AsyncConnectionPool) -> None:
    embedder = FakeEmbedder(DIM)
    _, planted_episode = await seeded(pool, embedder)
    searcher = Searcher(pool, embedder)
    for query in ("tmp", "/tmp", "scripts in tmp", "where should scripts go?"):
        [top, *_] = await searcher.search_steps("u1", query, k=3)
        assert top.content == PLANTED, query
        assert top.episode_id == planted_episode and top.seq == 0
        assert top.keyword_rank == 1


async def test_finds_planted_step_by_meaning_alone(pool: AsyncConnectionPool) -> None:
    query = "temporary directory rule"  # no word in common with the planted step
    embedder = DictEmbedder(DIM, {query: PLANTED})
    await seeded(pool, embedder)
    [top, *_] = await Searcher(pool, embedder).search_steps("u1", query, k=3)
    assert top.content == PLANTED
    assert (top.vector_rank, top.keyword_rank) == (1, None)


async def test_agreement_of_both_sides_ranks_first(pool: AsyncConnectionPool) -> None:
    # "dashboard" is a keyword match for one row; the vector side is pointed at
    # another. The row matched by both sides must come first.
    query = "dark dashboard"
    embedder = DictEmbedder(DIM, {query: "Prefer dark mode in every dashboard you build."})
    await seeded(pool, embedder)
    hits = await Searcher(pool, embedder).search_steps("u1", query, k=5)
    assert hits[0].content == "Prefer dark mode in every dashboard you build."
    assert hits[0].vector_rank == 1 and hits[0].keyword_rank == 1
    assert hits[0].score > hits[1].score


async def test_results_are_scoped_to_the_namespace(pool: AsyncConnectionPool) -> None:
    embedder = FakeEmbedder(DIM)
    store, _ = await seeded(pool, embedder)
    await log_session(store, "u2", ["u2 also keeps scripts out of /tmp"])
    await EmbeddingWorker(pool, embedder).drain()
    hits = await Searcher(pool, embedder).search_steps("u1", "tmp scripts", k=50)
    assert hits and all("u2" not in h.content for h in hits)
    assert await Searcher(pool, embedder).search_steps("nobody", "tmp") == []


async def test_unembedded_steps_are_found_by_keyword(pool: AsyncConnectionPool) -> None:
    embedder = FakeEmbedder(DIM)
    await seeded(pool, embedder, embed=False)
    [top, *_] = await Searcher(pool, embedder).search_steps("u1", "tmp")
    assert top.content == PLANTED and top.vector_rank is None


async def test_falls_back_to_keywords_when_the_embedder_is_down(
    pool: AsyncConnectionPool,
) -> None:
    await seeded(pool, FakeEmbedder(DIM))
    [top, *_] = await Searcher(pool, DownEmbedder(DIM)).search_steps("u1", "tmp")
    assert top.content == PLANTED and top.vector_rank is None


async def test_stop_word_query_uses_the_vector_side(pool: AsyncConnectionPool) -> None:
    query = "the and of"
    embedder = DictEmbedder(DIM, {query: PLANTED})
    await seeded(pool, embedder)
    [top, *_] = await Searcher(pool, embedder).search_steps("u1", query)
    assert top.content == PLANTED and top.keyword_rank is None


async def test_k_limits_and_input_checks(pool: AsyncConnectionPool) -> None:
    embedder = FakeEmbedder(DIM)
    await seeded(pool, embedder)
    searcher = Searcher(pool, embedder)
    assert len(await searcher.search_steps("u1", "the team", k=2)) == 2
    with pytest.raises(ValueError):
        await searcher.search_steps("u1", "   ")
    with pytest.raises(ValueError):
        await searcher.search_steps("u1", "tmp", k=0)


async def test_vector_side_is_not_starved_by_other_namespaces(pool: AsyncConnectionPool) -> None:
    """Hundreds of closer rows in another namespace must not hide this user's rows."""
    query = "where do temp files go"
    embedder = DictEmbedder(DIM, {query: PLANTED})
    store = EpisodeStore(pool)
    await log_session(store, "crowd", [PLANTED + f" #{i}" for i in range(300)])
    await log_session(store, "u1", [PLANTED])
    await EmbeddingWorker(pool, embedder, batch_size=100).drain()
    async with pool.connection() as conn:
        await conn.execute("ANALYZE steps")
    hits = await Searcher(pool, embedder, candidates=5).search_steps("u1", query)
    assert [h.content for h in hits] == [PLANTED]
    assert hits[0].vector_rank == 1


# ---------------------------------------------------------------- derived and scope

PREFS = "# Coding\n\n- Never write scripts in /tmp, use ./scratch instead.\n- Prefer dark mode."


async def seeded_both(pool: AsyncConnectionPool, embedder: FakeEmbedder) -> FileStore:
    await seeded(pool, embedder, embed=False)
    files = FileStore(pool)
    await files.add("u1", "preferences/coding.md", PREFS, reason="told by the user")
    await files.add("u1", "projects/falcon.md", "Project Falcon is paused.", reason="r")
    await EmbeddingWorker(pool, embedder).drain()
    return files


async def test_derived_search_returns_file_lines_with_paths(pool: AsyncConnectionPool) -> None:
    embedder = FakeEmbedder(DIM)
    await seeded_both(pool, embedder)
    hits = await Searcher(pool, embedder).search("u1", "scripts in tmp", scope="derived", k=3)
    assert all(isinstance(h, ChunkHit) for h in hits)
    top = hits[0]
    assert isinstance(top, ChunkHit)
    assert (top.path, top.line_start, top.line_end) == ("preferences/coding.md", 3, 3)
    assert top.text == "- Never write scripts in /tmp, use ./scratch instead."
    assert top.vector_rank == 1 and top.keyword_rank == 1


async def test_scope_selects_the_stores(pool: AsyncConnectionPool) -> None:
    embedder = FakeEmbedder(DIM)
    await seeded_both(pool, embedder)
    searcher = Searcher(pool, embedder)
    episodic = await searcher.search("u1", "tmp scripts", scope="episodic", k=50)
    assert episodic and all(isinstance(h, StepHit) for h in episodic)
    both = await searcher.search("u1", "tmp scripts", scope="all", k=50)
    kinds = {type(h) for h in both}
    assert kinds == {StepHit, ChunkHit}
    # The step and the file line say the same thing; the tie goes to the file.
    assert isinstance(both[0], ChunkHit) and isinstance(both[1], StepHit)
    assert both[0].score >= both[1].score
    with pytest.raises(ValueError):
        await searcher.search("u1", "tmp", scope="everything")  # type: ignore[arg-type]


async def test_all_scope_ranks_both_stores_on_one_scale(pool: AsyncConnectionPool) -> None:
    """A file line that is the closest match must beat every step, not tie the best one."""
    query = "falcon status"
    embedder = DictEmbedder(DIM, {query: "Project Falcon is paused."})
    await seeded_both(pool, embedder)
    hits = await Searcher(pool, embedder).search("u1", query, scope="all", k=5)
    top = hits[0]
    assert isinstance(top, ChunkHit) and top.path == "projects/falcon.md"
    assert top.vector_rank == 1 and top.keyword_rank == 1


async def test_derived_search_is_scoped_and_skips_deleted_files(pool: AsyncConnectionPool) -> None:
    embedder = FakeEmbedder(DIM)
    files = await seeded_both(pool, embedder)
    await files.add("u2", "theirs.md", "u2 keeps scripts out of /tmp too", reason="r")
    await EmbeddingWorker(pool, embedder).drain()
    searcher = Searcher(pool, embedder)
    hits = await searcher.search("u1", "tmp scripts", scope="derived", k=50)
    assert hits and all(h.path != "theirs.md" for h in hits)  # type: ignore[union-attr]
    await files.delete("u1", "preferences/coding.md", reason="r")
    hits = await searcher.search("u1", "tmp scripts", scope="derived", k=50)
    assert all(h.path != "preferences/coding.md" for h in hits)  # type: ignore[union-attr]


async def test_new_file_lines_are_found_before_they_are_embedded(
    pool: AsyncConnectionPool,
) -> None:
    files = FileStore(pool)
    await files.add("u1", "a.md", "- deploys go through the staging cluster", reason="r")
    [hit] = await Searcher(pool, FakeEmbedder(DIM)).search("u1", "staging", scope="derived")
    assert isinstance(hit, ChunkHit) and hit.vector_rank is None


# ---------------------------------------------------------------- fetch


async def test_fetch_returns_the_whole_session(pool: AsyncConnectionPool) -> None:
    store, planted_episode = await seeded(pool, FakeEmbedder(DIM), embed=False)
    transcript = await store.fetch_transcript("u1", planted_episode)
    assert [s.seq for s in transcript.steps] == [0, 1]
    text = transcript.render()
    assert f"Session {planted_episode}" in text
    assert f"[0] user: {PLANTED}" in text
    assert "[1] assistant: Got it, I will use ./scratch." in text


async def test_fetch_truncates_long_steps_when_asked(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await log_session(store, "u1", ["x" * 500], close=False)
    text = (await store.fetch_transcript("u1", ep)).render(max_step_chars=100)
    assert "[... 400 more characters]" in text and "still open" in text


async def test_fetch_hides_other_users_sessions(pool: AsyncConnectionPool) -> None:
    store, planted_episode = await seeded(pool, FakeEmbedder(DIM), embed=False)
    with pytest.raises(EpisodeNotFound):
        await store.fetch_transcript("u2", planted_episode)
    with pytest.raises(EpisodeNotFound):
        await store.fetch_transcript("u1", uuid4())


# ---------------------------------------------------------------- live (Ollama)


@pytest.mark.live
async def test_live_paraphrase_finds_the_planted_step(db_url: str, ollama: Settings) -> None:
    """Task 6's done check with the real embedding model: a paraphrase that shares
    no keyword with the planted step still ranks it first."""
    migrate(db_url, ollama.embedding_dim)
    live_pool = await open_pool(db_url)
    try:
        embedder = get_embedder(ollama)
        await seeded(live_pool, embedder)  # type: ignore[arg-type]
        searcher = Searcher(live_pool, embedder)
        # Clear paraphrases with no keyword in common must rank the step first.
        for query in (
            "Which folder am I forbidden from saving temporary programs to?",
            "where am I not allowed to put scripts?",
        ):
            hits = await searcher.search_steps("u1", query, k=3)
            assert hits[0].content == PLANTED, query
        # A vague one only needs to surface it: nomic-embed-text itself scores
        # the planted step 4th of 12 here (cosine 0.524 against 0.554 for the top).
        hits = await searcher.search_steps("u1", "rule about throwaway code location", k=5)
        assert PLANTED in [h.content for h in hits]
    finally:
        await live_pool.close()
