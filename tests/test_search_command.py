"""`remfold search`, the filters it shares with the agent's search_memory, and
`remfold inspect --session`."""

import asyncio
import hashlib
import json
import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.cli import main
from remfold.config import Settings, get_settings
from remfold.core import chunking, query_embed
from remfold.core.embed_queue import EmbeddingWorker
from remfold.core.episodes import EpisodeStore, NewStep
from remfold.core.fakes import FakeEmbedder
from remfold.core.files import FileStore
from remfold.core.llm import LLMError
from remfold.core.search import ChunkHit, Searcher, StepHit, _search_sql
from remfold.projects import UnknownProject, project_of
from remfold.sdk.client import Remfold
from remfold.tools import MemoryTools, SearchMemoryArgs
from tests.conftest import TEST_EMBEDDING_DIM as DIM

NS = "u1"


@pytest.fixture(autouse=True)
def repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Two repositories, and a folder that is none."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("My Shop", "blog"):
        (tmp_path / name / ".git").mkdir(parents=True)
    (tmp_path / "My Shop" / "blog").mkdir()  # not the repository of that name
    (tmp_path / "notes").mkdir()
    project_of.cache_clear()
    yield tmp_path
    project_of.cache_clear()


async def fill(files: FileStore, episodes: EpisodeStore, repos: Path) -> dict[str, str]:
    """One session on each of three days, and three files, all about deploys."""
    ids = {}
    for name, folder, day in (
        ("shop", repos / "My Shop", 10),
        ("blog", repos / "blog" / "gone", 15),
        ("notes", repos / "notes", 20),
        ("none", None, 21),
    ):
        at = datetime(2026, 12, day, 23, 30, tzinfo=UTC)
        episode = await episodes.log_episode(
            NS,
            [NewStep("user", f"deploys of the {name} happen", {}, at)],
            {"cwd": str(folder)} if folder else {},
        )
        ids[name] = str(episode.id)
    await files.add(NS, "projects/my-shop.md", "- deploys use the green button", reason="r")
    await files.add(NS, "projects/falcon/a.md", "- deploys of falcon are manual", reason="r")
    await files.add(NS, "workflows/deploy.md", "## Never\n\n- deploys on a Friday", reason="r")
    return ids


@pytest.fixture
async def searcher(pool: AsyncConnectionPool, repos: Path) -> Searcher:
    await fill(FileStore(pool), EpisodeStore(pool), repos)
    embedder = FakeEmbedder(DIM)
    await EmbeddingWorker(pool, embedder).drain()
    return Searcher(pool, embedder)


async def found(searcher: Searcher, **only: object) -> set[str]:
    """What `deploys` finds: the paths of files, and the second last word of messages."""
    hits = await searcher.search(NS, "deploys", k=50, **only)  # type: ignore[arg-type]
    return {h.path if isinstance(h, ChunkHit) else h.content.split()[-2] for h in hits}


# ---------------------------------------------------------------- filters


async def test_only_a_project(searcher: Searcher) -> None:
    assert await found(searcher, project="My Shop") == {"shop", "projects/my-shop.md"}
    assert await found(searcher, project="my-shop") == {"shop", "projects/my-shop.md"}
    assert await found(searcher, project="blog") == {"blog"}
    assert await found(searcher, project="notes") == {"notes"}  # a folder without a repository
    assert await found(searcher, project="falcon") == {"projects/falcon/a.md"}  # nor a session
    assert await found(searcher, project="my-shop", scope="derived") == {"projects/my-shop.md"}
    assert await found(searcher, project="my-shop", scope="episodic") == {"shop"}


@pytest.mark.parametrize("name", ["shop", "", "%", "my shop 2"])
async def test_a_project_that_is_not_there(searcher: Searcher, name: str) -> None:
    with pytest.raises(UnknownProject, match="it has blog, falcon, my-shop, notes$"):
        await found(searcher, project=name)


async def test_only_some_days(searcher: Searcher) -> None:
    def day(n: int) -> date:
        return date(2026, 12, n)

    assert await found(searcher, since=day(15)) == {"blog", "notes", "none"}
    assert await found(searcher, until=day(15)) == {"shop", "blog"}  # until the end of the day
    assert await found(searcher, since=day(15), until=day(15)) == {"blog"}
    assert await found(searcher, since=day(16), until=day(19)) == set()
    assert await found(searcher, since=day(11), project="my-shop") == set()
    assert len(await found(searcher, since=date.min, until=date.max)) == 4
    with pytest.raises(ValueError, match="is after"):
        await found(searcher, since=day(16), until=day(15))
    with pytest.raises(ValueError, match="no dates"):
        await found(searcher, since=day(16), scope="derived")


async def test_other_memories_stay_out(pool: AsyncConnectionPool, searcher: Searcher) -> None:
    await FileStore(pool).add("u2", "projects/blog.md", "- deploys of u2", reason="r")
    await EpisodeStore(pool).log_episode(
        "u2", [NewStep("user", "deploys of the stranger happen", {}, None)], {"cwd": "/x/blog"}
    )
    assert await found(searcher, project="blog") == {"blog"}
    with pytest.raises(UnknownProject, match="it has none"):
        await searcher.search("nobody", "deploys", project="blog")


async def test_a_small_project_in_a_large_memory(
    pool: AsyncConnectionPool, repos: Path, searcher: Searcher
) -> None:
    """Closer messages of another project must not use up what is looked at."""
    await EpisodeStore(pool).log_episode(
        NS,
        [NewStep("user", "deploys", {}, None) for _ in range(300)],
        {"cwd": str(repos / "blog")},
    )
    await EmbeddingWorker(pool, searcher.embedder).drain()
    small = Searcher(pool, searcher.embedder, candidates=5)
    hits = await small.search(NS, "deploys", project="my-shop", k=5)
    assert len(hits) == 2 and all(h.vector_rank for h in hits)


async def test_a_line_is_found_with_what_it_stands_under(searcher: Searcher) -> None:
    [hit] = [
        h
        for h in await searcher.search(NS, "Friday", scope="derived")
        if isinstance(h, ChunkHit) and h.path == "workflows/deploy.md" and "Friday" in h.text
    ]
    assert hit.under == "Never"


def test_many_lines_of_one_long_file_are_placed_at_once(monkeypatch) -> None:
    reads = []
    real = chunking.chunk_markdown
    monkeypatch.setattr(chunking, "chunk_markdown", lambda text: reads.append(1) or real(text))
    text = "# T\n\n## One\n\n- a\n  - b\n\n## Two\n\n- c\n"
    assert chunking.places_of(text, [5, 6, 10, 99]) == {
        5: "One",
        6: "One > a",
        10: "Two",
        99: "Two",
    }
    assert len(reads) == 1


def test_an_unknown_project_lists_some() -> None:
    message = str(UnknownProject("x", {f"p{i:03}" for i in range(500)}))
    assert message.endswith("p029 and 470 more") and len(message) < 300


async def test_a_search_of_everything_still_goes_through_the_index(
    pool: AsyncConnectionPool,
) -> None:
    vector = str([0.1] * DIM)
    params = {"ns": NS, "emb": vector, "q": "x", "n": 5, "k": 60, "limit": 5}
    params["since"] = date.min
    async with pool.connection() as conn:
        await conn.execute("SET enable_seqscan = off")
        await conn.execute("SET enable_sort = off")
        for since, used in ((False, True), (True, False)):
            sql = _search_sql("episodic", False, since, False)
            plan = await conn.execute("EXPLAIN " + sql, params)  # type: ignore[arg-type]
            text = "\n".join(line for (line,) in await plan.fetchall())
            assert ("steps_embedding_idx" in text) is used, text
        await conn.execute("RESET ALL")


# ---------------------------------------------------------------- the agent's tool


async def test_the_tool(pool: AsyncConnectionPool, searcher: Searcher) -> None:
    tools = MemoryTools(NS, files=FileStore(pool), episodes=EpisodeStore(pool), searcher=searcher)

    async def call(**args: object) -> str:
        return (await tools.call("search_memory", {"query": "deploys", **args})).text

    text = await call(project="My Shop", since="2026-12-10", until="2026-12-10")
    assert text.startswith(
        "1 match for 'deploys' in the project My Shop in sessions since 2026-12-10 "
        "until 2026-12-10:\n1. [session "
    )
    assert "(under Never): - deploys on a Friday" in await call()
    assert await call(since="2027-01-01") == (
        "No memories match 'deploys' in sessions since 2027-01-01."
    )
    # Some models fill in every argument.
    assert await call(project="", since=" ", until=None) == await call()
    for args, message in (
        ({"project": "shop"}, "Error: memory has no project 'shop'; it has blog, falcon"),
        ({"since": "last week"}, "since: Value error, not a day such as 2026-12-31: 'last week'"),
        ({"since": "2026-12-31", "until": "2026-12-01"}, "is after until"),
        ({"since": "2026-12-01", "scope": "derived"}, "memory files have no dates"),
        ({"project": "a\0b"}, "Error: memory has no project"),
    ):
        out = await tools.call("search_memory", {"query": "deploys", **args})
        assert out.is_error and message in out.text, out.text


def test_days_with_a_time() -> None:
    assert SearchMemoryArgs(query="x", since="2026-12-20T10:00:00Z").since == "2026-12-20"
    # Days are in UTC, as in the results.
    assert SearchMemoryArgs(query="x", since="2026-12-20T01:00+05:00").since == "2026-12-19"
    with pytest.raises(ValueError, match="not a day"):
        SearchMemoryArgs(query="x", since="0001-01-01T00:00+05:00")


def test_a_heading_is_not_under_the_section_before_it() -> None:
    text = """# T

## Python
- ruff
## Go
- tabs
### Tests
- in tables
  - with names
## Rust
# Other
- x
"""
    lines = {
        3: "", 4: "Python", 5: "", 6: "Go", 7: "Go", 8: "Go > Tests",
        10: "", 11: "", 12: "",
    }  # fmt: skip
    assert chunking.places_of(text, lines) == lines


@pytest.mark.parametrize("steps", [1, 5000])  # less, and more, than a pipe holds
def test_a_reader_that_stops_early(memory: dict, steps: int) -> None:
    async def add() -> UUID:
        async with await Remfold.connect(embedder=FakeEmbedder(DIM), run_worker=False) as m:
            said = [NewStep("user", "words " * 10, {}, None)] * steps
            return (await m.episodes.log_episode(NS, said, {})).id

    session = asyncio.run(add())
    command = [sys.executable, "-m", "remfold.cli", "inspect", "--session", str(session)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout and process.stderr
    process.stdout.close()
    assert process.stderr.read() == b""
    process.stderr.close()
    assert process.wait(30) in (0, 1)


def test_the_benchmark_has_the_tools_it_was_measured_with() -> None:
    from bench.memory_setups import tool_definitions

    text = json.dumps(tool_definitions())
    # That of 0.1.12. The published results, and the cached replies, are from it.
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == "e8e59326a2e0269b"


# ---------------------------------------------------------------- the command


@pytest.fixture
def memory(migrated_url: str, repos: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[dict]:
    monkeypatch.chdir(repos / "My Shop")
    for name, value in {
        "DATABASE_URL": migrated_url,
        "EMBEDDING_DIM": str(DIM),
        "CACHE_DIR": "",
        "NAMESPACE": NS,
    }.items():
        monkeypatch.setenv(f"REMFOLD_{name}", value)

    async def fake(s: Settings, text: str, max_wait: float) -> list[float]:
        return FakeEmbedder(DIM).vector(text)

    monkeypatch.setattr(query_embed, "embed_query", fake)
    get_settings.cache_clear()

    async def go() -> dict[str, str]:
        async with await Remfold.connect(embedder=FakeEmbedder(DIM), run_worker=False) as m:
            ids = await fill(m.files, m.episodes, repos)
            await m.files.add(NS, "odd.md", "- deploys \x1b[31mred", reason="r")
            assert await m.flush()
            return ids

    yield asyncio.run(go())
    get_settings.cache_clear()


def run(capsys: pytest.CaptureFixture[str], *args: object) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main([str(a) for a in args])
    out, err = capsys.readouterr()
    return code, out, err


def test_search(memory: dict, capsys) -> None:
    code, out, err = run(capsys, "search", "deploys", "button")
    assert (code, err) == (0, "") and " matches for 'deploys button':\n1. [file projects/my" in out
    assert "\\x1b[31m" in out and "\x1b" not in out  # nothing that a terminal would obey
    assert "[session" not in run(capsys, "search", "deploys", "--files")[1]
    assert "[file" not in run(capsys, "search", "deploys", "--sessions")[1]
    assert run(capsys, "search", "deploys", "-k", 2)[1].count("\n") == 3
    assert "blog" in run(capsys, "search", "deploys", "--since", "2026-12-15")[1]
    code, out, _ = run(capsys, "search", "deploys", "--namespace", "nobody")
    assert (code, out) == (0, "No memories match 'deploys'.\n")


def test_search_in_a_project(memory: dict, repos: Path, capsys) -> None:
    here = run(capsys, "search", "deploys", "--project", ".")
    assert here[0] == 0 and here[1].startswith("2 matches for 'deploys' in the project my-shop:")
    # A name is a name, also where there is a folder called that.
    for project in ("blog", "../blog", repos / "blog"):
        out = run(capsys, "search", "deploys", "--project", project)[1]
        assert "1 match" in out and memory["blog"] in out


@pytest.mark.parametrize(
    "args, message",
    [
        (["x", "--project", "nope"], "memory has no project 'nope'; it has blog"),
        (["x", "--project", "/"], "/ is not the folder of a project"),
        (["x", "--since", "yesterday"], "not a day such as"),
        (["x", "--since", "2026-12-01", "--files"], "memory files have no dates"),
        (["x", "-k", "0"], "k: Input should be greater than or equal to 1"),
        ([" . "], None),
    ],
)
def test_mistakes_are_one_line(args, message, memory: dict, capsys) -> None:
    code, out, err = run(capsys, "search", *args)
    if message is None:
        assert code == 0
    else:
        assert code == 1 and out == "" and err.count("\n") == 1
        assert err.startswith("remfold search: ") and message in err


def test_search_without_the_embedding_model(memory: dict, monkeypatch, capsys, caplog) -> None:
    async def down(s: Settings, text: str, max_wait: float) -> list[float]:
        raise LLMError("no answer")

    monkeypatch.setattr(query_embed, "embed_query", down)
    code, out, err = run(capsys, "search", "button")
    assert code == 0 and "1 match" in out and err == "remfold search: by keyword only: no answer\n"
    assert not caplog.records


def test_search_without_a_database(memory: dict, monkeypatch, capsys) -> None:
    monkeypatch.setenv("REMFOLD_DATABASE_URL", "postgresql://x:y@127.0.0.1:1/z")
    get_settings.cache_clear()
    code, out, err = run(capsys, "search", "x")
    assert (code, out) == (1, "") and "cannot connect to the database" in err


def test_search_before_init(db_url: str, monkeypatch, capsys) -> None:
    monkeypatch.setenv("REMFOLD_DATABASE_URL", db_url)
    monkeypatch.setenv("REMFOLD_EMBEDDING_MODEL", "ollama/none")
    get_settings.cache_clear()
    code, out, err = run(capsys, "search", "x")
    get_settings.cache_clear()
    assert (code, out) == (1, "") and "run `remfold init`" in err


def test_inspect_a_session(memory: dict, capsys) -> None:
    code, out, _ = run(capsys, "inspect", "--session", memory["shop"])
    assert code == 0 and "[0] user: deploys of the shop happen" in out
    missing = uuid4()
    assert run(capsys, "inspect", "--session", missing)[::2] == (
        1,
        f"remfold inspect: no session {missing} in namespace {NS}\n",
    )
    assert run(capsys, "inspect", "--session", memory["shop"], "--namespace", "u2")[0] == 1
    assert "not a session ID" in run(capsys, "inspect", "--session", "x")[2]


async def test_steps_and_chunks_keep_their_types(searcher: Searcher) -> None:
    kinds = {type(h) for h in await searcher.search(NS, "deploys", project="my-shop")}
    assert kinds == {StepHit, ChunkHit}
