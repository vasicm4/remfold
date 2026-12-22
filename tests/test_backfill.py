"""`remfold backfill`: old Claude Code sessions, with the dates they happened on."""

import asyncio
import json
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool

from remfold import claude_hooks
from remfold.backfill import _cwd, backfill, claude_projects_dir, report_text
from remfold.cli import main
from remfold.config import Settings
from remfold.core.episodes import NewStep
from remfold.core.fakes import FakeChat, FakeEmbedder
from remfold.core.files import FileStore
from remfold.dream.context import session_units
from remfold.dream.pipeline import dream_lock
from remfold.forget import forget
from remfold.sdk.client import Remfold
from tests.conftest import TEST_EMBEDDING_DIM as DIM
from tests.test_dream_cli import cli_env  # noqa: F401  (a fixture)

NS = "u1"
MONDAY = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)


def record(text: str, at: datetime, cwd: str = "/work/app", role: str = "user") -> str:
    stamp = at.isoformat().replace("+00:00", "Z")
    return json.dumps(
        {"type": role, "timestamp": stamp, "cwd": cwd, "message": {"role": role, "content": text}}
    )


def transcript(root: Path, session: str, lines: list[str], *, age: float = 7200) -> Path:
    path = root / "-work-app" / f"{session}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    os.utime(path, (time.time() - age,) * 2)
    return path


def talk(at: datetime, *texts: str, **kwargs: str) -> list[str]:
    return [record(t, at + timedelta(minutes=i), **kwargs) for i, t in enumerate(texts)]


@pytest.fixture
def memory(pool: AsyncConnectionPool) -> Remfold:
    settings = Settings(_env_file=None, cache_dir=None)
    return Remfold(pool, FakeEmbedder(DIM), run_worker=False, settings=settings)


async def test_sessions_keep_their_dates(memory: Remfold, tmp_path: Path) -> None:
    transcript(tmp_path, "b", talk(MONDAY + timedelta(days=2), "later"))
    transcript(tmp_path, "a", talk(MONDAY, "never use /tmp", "and yesterday we shipped"))

    preview = await backfill(memory, NS, tmp_path)
    assert [(s.id, s.steps) for s in preview.sessions] == [("a", 2), ("b", 1)]
    assert "3 steps, 2026-11-02 to 2026-11-04" in report_text(preview)
    assert await memory.episodes.undreamed(NS) == []  # nothing logged yet

    report = await backfill(memory, NS, tmp_path, dry_run=False)
    assert report.waiting == 2 and not report.failed
    first, second = await memory.episodes.undreamed(NS)
    assert (first.started_at, first.ended_at) == (MONDAY, MONDAY + timedelta(minutes=1))
    assert second.started_at == MONDAY + timedelta(days=2)
    assert first.metadata["claude_session_id"] == "a" and first.metadata["cwd"] == "/work/app"
    steps = await memory.episodes.list_steps(first.id)
    assert [s.created_at for s in steps] == [MONDAY, MONDAY + timedelta(minutes=1)]
    [unit] = session_units(await memory.episodes.fetch_transcript(NS, first.id), 10_000)
    assert "2026-11-02 09:00 UTC" in unit.text  # what dreaming dates "yesterday" from


async def test_running_it_again_logs_only_what_is_new(memory: Remfold, tmp_path: Path) -> None:
    lines = talk(MONDAY, "one", "two")
    transcript(tmp_path, "a", lines)
    await backfill(memory, NS, tmp_path, dry_run=False)
    again = await backfill(memory, NS, tmp_path, dry_run=False)
    assert not again.sessions and again.skipped == {"already logged": 1}

    # The session was resumed the next day, and its hook gets to it first.
    lines += talk(MONDAY + timedelta(days=1), "three")
    transcript(tmp_path, "a", lines)
    assert await claude_hooks.log_transcript(memory, NS, "a", lines, {}) == 1
    assert not (await backfill(memory, NS, tmp_path, dry_run=False)).sessions
    episodes = await memory.episodes.undreamed(NS)
    assert [e.started_at.day for e in episodes] == [2, 3]


async def test_hook_and_backfill_at_once_log_a_session_once(
    memory: Remfold, tmp_path: Path
) -> None:
    lines = talk(MONDAY, "one", "two")
    counts = await asyncio.gather(
        *(claude_hooks.log_transcript(memory, NS, "a", lines, {}) for _ in range(4))
    )
    assert sorted(counts) == [0, 0, 0, 2]


async def test_what_is_left_out(memory: Remfold, tmp_path: Path) -> None:
    transcript(tmp_path, "running", talk(MONDAY, "x"), age=60)
    transcript(tmp_path, "empty", ['{"type": "summary"}'])
    transcript(tmp_path, "elsewhere", talk(MONDAY, "x", cwd="/work/apple"))
    transcript(tmp_path, "below", talk(MONDAY, "x", cwd="/work/app/sub"))
    transcript(tmp_path, "older", talk(MONDAY - timedelta(days=30), "x"))
    agent = tmp_path / "-work-app" / "below" / "subagents"
    agent.mkdir(parents=True)
    (agent / "agent-1.jsonl").write_text(record("x", MONDAY) + "\n")

    report = await backfill(
        memory, NS, tmp_path, project=Path("/work/app"), since=MONDAY - timedelta(days=1)
    )
    assert [s.id for s in report.sessions] == ["below"]
    assert sum(report.skipped.values()) == 1  # "empty" names no folder
    everything = await backfill(memory, NS, tmp_path)
    assert {s.id for s in everything.sessions} == {"below", "elsewhere", "older"}
    assert everything.skipped["empty"] == 1 and sum(everything.skipped.values()) == 2
    with pytest.raises(ValueError, match="no such folder"):
        await backfill(memory, NS, tmp_path / "nowhere")


async def test_older_than_the_last_dream_is_for_search_only(
    memory: Remfold, tmp_path: Path
) -> None:
    transcript(tmp_path, "dreamed", talk(MONDAY, "we report p99"))
    await backfill(memory, NS, tmp_path, dry_run=False)
    await memory.dream(NS, chat=FakeChat(['{"findings": []}']), consolidate=False)

    transcript(tmp_path, "old", talk(MONDAY - timedelta(days=9), "we report p95"))
    transcript(tmp_path, "new", talk(MONDAY + timedelta(days=9), "we report p100"))
    preview = await backfill(memory, NS, tmp_path)
    assert {s.id: s.search_only for s in preview.sessions} == {"old": True, "new": False}
    text = report_text(preview)
    assert "1 session can be searched but will not be dreamed" in text and "--dream-old" in text
    override = await backfill(memory, NS, tmp_path, dream_old=True)
    assert not any(s.search_only for s in override.sessions)

    report = await backfill(memory, NS, tmp_path, dry_run=False)
    assert report.waiting == 1 and "--dream-old" not in report_text(report)
    [waiting] = await memory.episodes.undreamed(NS)
    assert waiting.metadata["claude_session_id"] == "new"
    hits = await memory.searcher.search(NS, "p95")
    assert any("p95" in h.content for h in hits)
    # Another user's dreams do not count.
    assert not any(s.search_only for s in (await backfill(memory, "u2", tmp_path)).sessions)


async def test_a_forgotten_session_stays_forgotten(memory: Remfold, tmp_path: Path) -> None:
    transcript(tmp_path, "a", talk(MONDAY, "I live at 12 Elm Street"))
    await backfill(memory, NS, tmp_path, dry_run=False)
    [episode] = await memory.episodes.undreamed(NS)
    await forget(FileStore(memory.pool), NS, session=episode.id, dry_run=False)
    assert not (await backfill(memory, NS, tmp_path, dry_run=False)).sessions


async def test_one_bad_transcript_does_not_stop_the_others(
    memory: Remfold, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript(tmp_path, "bad", talk(MONDAY, "x"))
    transcript(tmp_path, "good", talk(MONDAY + timedelta(days=1), "fine"))
    log = memory.episodes.log_episode

    async def fail_on_bad(ns, steps, metadata, **kwargs):  # noqa: ANN001, ANN003, ANN202
        if metadata["claude_session_id"] == "bad":
            raise psycopg.DataError("no")
        return await log(ns, steps, metadata, **kwargs)

    monkeypatch.setattr(memory.episodes, "log_episode", fail_on_bad)
    report = await backfill(memory, NS, tmp_path, dry_run=False)
    assert [s.id for s in report.sessions] == ["good"]
    assert [p.stem for p in report.failed] == ["bad"] and "Could not log" in report_text(report)


OLD = MONDAY - timedelta(days=300)


async def dreamed_postgres(memory: Remfold, status: str) -> None:
    """A dream over Monday's session, which ended in `status`."""
    lines = talk(MONDAY, "we use Postgres 16")
    await claude_hooks.log_transcript(memory, NS, "monday", lines, {})
    await memory.dream(NS, chat=FakeChat(['{"findings": []}']), consolidate=False)
    async with memory.pool.connection() as conn:
        await conn.execute("UPDATE dream_runs SET status = %s", (status,))


@pytest.mark.parametrize("status", ["succeeded", "failed", "running", "proposed"])
async def test_a_dream_need_not_have_succeeded(
    memory: Remfold, tmp_path: Path, status: str
) -> None:
    # Its facts are written before its last step, which may fail; and those of
    # a proposal are written when it is approved.
    await dreamed_postgres(memory, status)
    transcript(tmp_path, "old", talk(OLD, "we use MySQL 5"))
    [session] = (await backfill(memory, NS, tmp_path)).sessions
    assert session.search_only


async def test_a_dream_that_was_undone_does_not_count(memory: Remfold, tmp_path: Path) -> None:
    await dreamed_postgres(memory, "rolled_back")
    transcript(tmp_path, "old", talk(OLD, "we use MySQL 5"))
    assert not (await backfill(memory, NS, tmp_path)).sessions[0].search_only


async def test_not_during_a_dream(memory: Remfold, tmp_path: Path) -> None:
    transcript(tmp_path, "a", talk(MONDAY, "x"))
    async with dream_lock(memory.pool, NS):
        assert (await backfill(memory, NS, tmp_path)).sessions
        with pytest.raises(ValueError, match="a dream is running"):
            await backfill(memory, NS, tmp_path, dry_run=False)
    assert (await backfill(memory, NS, tmp_path, dry_run=False)).sessions


async def test_files_that_cannot_be_logged_as_they_are(memory: Remfold, tmp_path: Path) -> None:
    deep = '{"type": "assistant", "message": {"content": [{"type": "tool_use", "input": '
    transcript(tmp_path, "deep", [*talk(MONDAY, "first"), deep + "[" * 10_000])
    transcript(tmp_path, os.fsdecode(b"caf\xe9"), talk(MONDAY, "second"))
    call = {"type": "tool_use", "name": "a\0b", "id": "\ud83d", "input": {}}
    body = {"type": "assistant", "message": {"content": [call]}}
    transcript(tmp_path, "odd", [*talk(MONDAY, "third"), json.dumps(body)])
    os.mkfifo(tmp_path / "-work-app" / "pipe.jsonl")
    (tmp_path / "-work-app" / "folder.jsonl").mkdir()

    preview = await backfill(memory, NS, tmp_path)
    done = await backfill(memory, NS, tmp_path, dry_run=False)
    assert not done.failed and len(done.sessions) == len(preview.sessions) == 3
    assert sum(s.steps for s in done.sessions) == sum(s.steps for s in preview.sessions) == 4
    report_text(done).encode()
    assert not (await backfill(memory, NS, tmp_path, dry_run=False)).sessions


def test_deeply_nested_json_is_skipped() -> None:
    nested = '{"type": "user", "cwd": ' + "[" * 100_000 + "]" * 100_000 + "}"
    lines = [nested, *talk(MONDAY, "x")]
    assert [s.content for s in claude_hooks.parse_transcript(lines)] == ["x"]
    assert _cwd(lines) == "/work/app"


async def test_steps_without_a_usable_date(memory: Remfold, tmp_path: Path) -> None:
    def undated(text: str, stamp: str = "") -> str:
        body = {"type": "user", "timestamp": stamp, "message": {"content": text}}
        return json.dumps(body)

    future = "2036-01-01T00:00:00Z"
    lines = [undated("a"), *talk(MONDAY, "b"), undated("c"), undated("d", future)]
    lines.append(undated("e", "9999-12-31T23:59:59-05:00"))
    transcript(tmp_path, "some", lines)
    transcript(tmp_path, "none", [undated("f")], age=86400 * 400)
    report = await backfill(memory, NS, tmp_path, dry_run=False)
    assert [s.id for s in report.sessions] == ["none", "some"] and not report.failed
    none, some = await memory.episodes.undreamed(NS)
    assert some.started_at == some.ended_at == MONDAY
    assert {s.created_at for s in await memory.episodes.list_steps(some.id)} == {MONDAY}
    assert datetime.now(UTC) - none.ended_at > timedelta(days=399)
    later = await backfill(memory, "u2", tmp_path, since=MONDAY - timedelta(days=9))
    assert [s.id for s in later.sessions] == ["some"]


async def test_a_session_from_the_future_does_not_stop_dreaming(
    memory: Remfold, tmp_path: Path
) -> None:
    at = datetime.now(UTC) + timedelta(days=3000)
    await memory.episodes.log_episode(NS, [NewStep("user", "x", None, at)])
    await memory.dream(NS, chat=FakeChat(['{"findings": []}']), consolidate=False)
    transcript(tmp_path, "a", talk(MONDAY, "x"))
    assert not (await backfill(memory, NS, tmp_path)).sessions[0].search_only


async def test_a_transcript_that_was_rewritten(memory: Remfold, tmp_path: Path) -> None:
    async def log() -> tuple[int, int]:
        report = await backfill(memory, NS, tmp_path, dry_run=False)
        text = report_text(report)
        return sum(s.steps for s in report.sessions), int("rewritten since" in text)

    lines = talk(MONDAY, "one", "two", "three")
    transcript(tmp_path, "a", lines)
    assert await log() == (3, 0)
    lines = lines[1:] + talk(MONDAY + timedelta(days=1), "four")  # the first line is gone
    transcript(tmp_path, "a", lines)
    assert await log() == (1, 0)
    lines += talk(MONDAY + timedelta(days=2), "five")  # and it goes on from there
    transcript(tmp_path, "a", lines)
    assert await log() == (1, 0)
    transcript(tmp_path, "a", talk(MONDAY + timedelta(days=3), "all", "new"))
    assert await log() == (0, 1)


async def test_a_last_line_written_in_part(memory: Remfold, tmp_path: Path) -> None:
    lines = talk(MONDAY, "one", "two")
    path = transcript(tmp_path, "a", lines)
    for text, steps in (("\n".join(lines)[:-9], 1), ("\n".join(lines), 1)):
        path.write_text(text)
        os.utime(path, (1_790_000_000,) * 2)
        [session] = (await backfill(memory, NS, tmp_path, dry_run=False)).sessions
        assert session.steps == steps


async def test_forgetting_the_last_part_of_a_session(memory: Remfold, tmp_path: Path) -> None:
    lines = talk(MONDAY, "one")
    await claude_hooks.log_transcript(memory, NS, "a", lines, {})
    lines += talk(MONDAY + timedelta(days=1), "I live at 12 Elm Street")
    await claude_hooks.log_transcript(memory, NS, "a", lines, {})
    _, last = await memory.episodes.undreamed(NS)
    await forget(FileStore(memory.pool), NS, session=last.id, dry_run=False)
    transcript(tmp_path, "a", lines)
    assert not (await backfill(memory, NS, tmp_path, dry_run=False)).sessions


async def test_one_session_in_two_folders(memory: Remfold, tmp_path: Path) -> None:
    transcript(tmp_path, "a", talk(MONDAY, "one", "two"))
    (tmp_path / "copy").mkdir()
    longer = tmp_path / "copy" / "a.jsonl"
    longer.write_text("\n".join(talk(MONDAY, "one", "two", "three")) + "\n")
    os.utime(longer, (1_790_000_000,) * 2)
    (tmp_path / "link").symlink_to(tmp_path / "copy")
    preview = await backfill(memory, NS, tmp_path)
    done = await backfill(memory, NS, tmp_path, dry_run=False)
    for report in (preview, done):
        assert [s.steps for s in report.sessions] == [3]
        assert report.skipped == {"the same session as another file": 2}


async def test_folders(memory: Remfold, tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    projects = tmp_path / "projects"
    transcript(projects, "a", talk(MONDAY, "x", cwd=str(tmp_path / "alias")))
    for project in ("real", "alias"):
        assert (await backfill(memory, NS, projects, project=tmp_path / project)).sessions
    # One project's own folder will do as well.
    assert (await backfill(memory, NS, projects / "-work-app")).sessions
    (projects / "-work-app").chmod(0)
    try:
        report = await backfill(memory, NS, projects)
        assert os.geteuid() == 0 or list(report.failed) == [projects / "-work-app"]
    finally:
        (projects / "-work-app").chmod(0o700)


@pytest.mark.parametrize("option", ["--project", "--since", "--path", "--namespace"])
def test_an_empty_option_is_refused(option: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["backfill", option, ""])
    assert "must not be empty" in capsys.readouterr().err


def test_transcript_times() -> None:
    def at(stamp: object) -> datetime | None:
        line = json.dumps({"type": "user", "timestamp": stamp, "message": {"content": "x"}})
        return claude_hooks.parse_transcript([line])[0].at

    assert at("2026-11-02T09:00:00.000Z") == at("2026-11-02T09:00:00") == MONDAY
    assert at("soon") is None and at(None) is None and at(17) is None


def test_claude_config_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    assert claude_projects_dir() == tmp_path / "projects"
    monkeypatch.delenv("CLAUDE_CONFIG_DIR")
    assert claude_projects_dir() == Path.home() / ".claude" / "projects"


def test_cli_backfill(
    cli_env,  # noqa: ANN001, F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, _ = cli_env
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    transcript(tmp_path / "projects", "a", talk(MONDAY, "hello"))

    def stored() -> int:
        with psycopg.connect(url) as conn:
            return conn.execute("SELECT count(*) FROM steps").fetchone()[0]

    assert main(["backfill"]) == 0
    assert "Would log" in (out := capsys.readouterr().out) and "--yes" in out
    assert stored() == 0
    assert main(["backfill", "--yes"]) == 0
    assert "1 session waiting for `remfold dream`" in capsys.readouterr().out
    assert stored() == 1
    assert main(["backfill", "--since", "2026-12-01"]) == 0
    assert "No new sessions" in capsys.readouterr().out
    assert main(["backfill", "--since", "soon"]) == 1
    assert "not a date" in capsys.readouterr().err
