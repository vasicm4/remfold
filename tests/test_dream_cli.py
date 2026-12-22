import asyncio
import json
from datetime import timedelta
from pathlib import Path

import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.cli import main
from remfold.config import get_settings
from remfold.core.db import open_pool
from remfold.core.episodes import EpisodeStore
from remfold.core.fakes import FakeChat, FakeEmbedder
from remfold.core.files import ChangedBy, FileStore, Op
from remfold.dream.pipeline import Dreamer
from remfold.dream.rollback import RollbackConflict, rollback_dream
from remfold.dream.runs import DreamRunStore
from remfold.export import ExportError, memory_items, write_tree
from tests.conftest import TEST_EMBEDDING_DIM as DIM
from tests.dream_sessions import (
    METRIC_CHANGE,
    METRIC_SEED,
    PROJECT_SPLIT,
    SPLIT_SEED,
    log_session,
)
from tests.test_dream_consolidate import FINDINGS as SPLIT_FINDINGS
from tests.test_dream_consolidate import SPLIT
from tests.test_dream_pipeline import CORRECTION, NEW_FACT

NS = "u1"


async def split_dream(pool: AsyncConnectionPool):
    """A dream that adds to atlas.md, then splits it into two new files."""
    files, episodes = FileStore(pool), EpisodeStore(pool)
    await files.add(NS, "projects/atlas.md", SPLIT_SEED, reason="seed")
    await log_session(episodes, NS, PROJECT_SPLIT)
    chat = FakeChat([json.dumps(SPLIT_FINDINGS), json.dumps(SPLIT)])
    return await Dreamer(pool, chat).dream(NS)


# ---------------------------------------------------------------- rollback


async def test_rollback_restores_the_files_from_before_the_dream(
    pool: AsyncConnectionPool,
) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    report = await split_dream(pool)
    assert len(await files.list_files(NS)) == 2

    result = await rollback_dream(files, NS, report.run.id, redream=True)

    assert result.removed == ["projects/atlas-ingest.md", "projects/atlas-insights.md"]
    assert result.restored == ["projects/atlas.md"]
    assert [f.path for f in await files.list_files(NS)] == ["projects/atlas.md"]
    assert (await files.read(NS, "projects/atlas.md")).content == SPLIT_SEED
    last = (await files.history(NS, "projects/atlas.md"))[-1]
    assert (last.op, last.changed_by) == (Op.ROLLBACK, ChangedBy.USER)
    assert last.reason == f"rollback of dream {report.run.id}"
    assert (await DreamRunStore(pool).get(report.run.id)).status == "rolled_back"
    assert result.episodes_reopened == 1 and len(await episodes.undreamed(NS)) == 1

    with pytest.raises(ValueError, match="already rolled back"):
        await rollback_dream(files, NS, report.run.id)


async def test_rollback_refuses_to_lose_later_changes(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    report = await split_dream(pool)
    await files.add(NS, "projects/atlas-ingest.md", "- Priya hired two engineers.", reason="r")

    with pytest.raises(RollbackConflict, match="projects/atlas-ingest.md"):
        await rollback_dream(files, NS, report.run.id)
    assert len(await files.list_files(NS)) == 2  # nothing was rolled back

    with pytest.raises(LookupError):
        await rollback_dream(files, "u2", report.run.id)  # another namespace's dream

    await rollback_dream(files, NS, report.run.id, force=True)
    assert [f.path for f in await files.list_files(NS)] == ["projects/atlas.md"]


async def test_rollback_of_an_update(pool: AsyncConnectionPool) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    await files.add(NS, "projects/falcon.md", METRIC_SEED, reason="seed")
    await log_session(episodes, NS, METRIC_CHANGE)
    chat = FakeChat([json.dumps({"findings": [CORRECTION, NEW_FACT]})])
    report = await Dreamer(pool, chat).dream(NS, consolidate=False)
    result = await rollback_dream(files, NS, report.run.id)
    assert (result.restored, result.removed) == (["projects/falcon.md"], ["preferences/writing.md"])
    assert (await files.read(NS, "projects/falcon.md")).content == METRIC_SEED


# ---------------------------------------------------------------- idle sessions, export


async def test_idle_sessions_are_closed_for_dreaming(pool: AsyncConnectionPool) -> None:
    episodes = EpisodeStore(pool)
    stale = await episodes.open_episode(NS)  # started two days ago, no steps since
    active = await episodes.open_episode(NS)  # started two days ago, a step just now
    await episodes.append_step(active.id, "user", "still here")
    fresh = await episodes.open_episode("u2")
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE episodes SET started_at = now() - interval '2 days' WHERE id = ANY(%s)",
            ([stale.id, active.id],),
        )
    assert await episodes.close_idle(timedelta(hours=12)) == [stale.id]
    closed = await episodes.get_episode(stale.id)
    assert closed.metadata["closed_by"] == "idle timeout"
    assert closed.ended_at == closed.started_at  # it ends at its last activity
    assert (await episodes.get_episode(active.id)).is_open
    assert (await episodes.get_episode(fresh.id)).is_open
    assert await episodes.undreamed_namespaces() == [NS]
    assert await episodes.close_idle(timedelta(hours=12)) == []


async def test_export(pool: AsyncConnectionPool, tmp_path: Path) -> None:
    files = FileStore(pool)
    await files.add(NS, "projects/falcon.md", METRIC_SEED, reason="seed")
    items = await memory_items(files, NS)
    assert write_tree(items, tmp_path / "out") == 2
    assert (tmp_path / "out/projects/falcon.md").read_text() == METRIC_SEED
    assert "projects/falcon.md" in (tmp_path / "out/memory.md").read_text()
    with pytest.raises(ExportError, match="not empty"):
        write_tree(items, tmp_path / "out")
    with pytest.raises(ExportError, match="outside"):
        write_tree([("../x.md", "x")], tmp_path / "other")


# ---------------------------------------------------------------- the CLI


@pytest.fixture
def cli_env(migrated_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The CLI against the test database, with fake models."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REMFOLD_DATABASE_URL", migrated_url)
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("REMFOLD_CACHE_DIR", "")
    monkeypatch.setenv("REMFOLD_NAMESPACE", NS)
    monkeypatch.setattr("remfold.sdk.client.get_embedder", lambda s=None: FakeEmbedder(DIM))
    replies: list[str] = []
    monkeypatch.setattr("remfold.sdk.client.get_chat_model", lambda *a, **k: FakeChat(replies))
    get_settings.cache_clear()
    yield migrated_url, replies
    get_settings.cache_clear()


def seed(url: str, coro_fn) -> object:  # noqa: ANN001
    async def go() -> object:
        pool = await open_pool(url)
        try:
            return await coro_fn(pool)
        finally:
            await pool.close()

    return asyncio.run(go())


def test_cli_dream_inspect_rollback_export(cli_env, capsys: pytest.CaptureFixture[str]) -> None:
    url, replies = cli_env

    async def prepare(pool: AsyncConnectionPool) -> None:
        await FileStore(pool).add(NS, "projects/atlas.md", SPLIT_SEED, reason="seed")
        await log_session(EpisodeStore(pool), NS, PROJECT_SPLIT)

    seed(url, prepare)
    replies += [json.dumps(SPLIT_FINDINGS), json.dumps(SPLIT)]
    assert main(["dream"]) == 0
    out = capsys.readouterr().out
    assert "u1: dream " in out and "succeeded: 1 session(s), 1 finding(s), 2 operation(s)" in out
    run_id = out.split("dream ", 1)[1].split()[0]

    assert main(["dream"]) == 0
    assert "skipped, no new sessions" in capsys.readouterr().out

    assert main(["inspect"]) == 0
    out = capsys.readouterr().out
    assert "projects/atlas-ingest.md" in out and run_id in out
    assert "Sessions waiting for a dream: 0" in out

    assert main(["inspect", "--dream", run_id]) == 0
    out = capsys.readouterr().out
    assert "[apply 0] add projects/atlas.md" in out
    assert "[consolidate 0] split projects/atlas.md" in out

    assert main(["inspect", "--dream", "last"]) == 0
    assert "[apply 0] add projects/atlas.md" in capsys.readouterr().out
    assert main(["inspect", "--namespace", "nobody", "--dream", "last"]) == 1
    assert "No dreams yet in namespace nobody" in capsys.readouterr().out

    assert main(["inspect", "projects/atlas-ingest.md"]) == 0
    assert f"split    by dream (dream {run_id}): session 2026-12-17" in capsys.readouterr().out

    assert main(["export", "--out", "exported"]) == 0
    assert Path("exported/projects/atlas-insights.md").exists()

    assert main(["rollback", "--dream", run_id]) == 0
    assert "restored projects/atlas.md" in capsys.readouterr().out
    assert main(["rollback", "--dream", run_id]) == 1
    assert "already rolled back" in capsys.readouterr().err
    assert main(["inspect", "--dream", "nope"]) == 1
    assert "not a dream ID" in capsys.readouterr().err


def test_cli_worker_once_closes_and_dreams(cli_env, capsys: pytest.CaptureFixture[str]) -> None:
    url, replies = cli_env

    async def prepare(pool: AsyncConnectionPool) -> None:
        await log_session(EpisodeStore(pool), "u2", [("user", "hi")])
        await log_session(EpisodeStore(pool), NS, [("user", "hi")])

    seed(url, prepare)
    replies += ['{"findings": []}', '{"findings": []}']
    assert main(["worker", "--once"]) == 0

    async def check(pool: AsyncConnectionPool) -> None:
        episodes = EpisodeStore(pool)
        assert await episodes.undreamed_namespaces() == []
        assert len(await DreamRunStore(pool).recent("u2")) == 1

    seed(url, check)


def test_cli_worker_once_reports_a_failed_dream(cli_env) -> None:
    url, replies = cli_env

    async def prepare(pool: AsyncConnectionPool) -> None:
        await log_session(EpisodeStore(pool), NS, [("user", "hi")])

    seed(url, prepare)
    replies += ["bad", "bad", "bad"]
    assert main(["worker", "--once"]) == 1
