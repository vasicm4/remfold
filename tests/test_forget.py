"""`remfold forget`: what it erases, and what it must leave alone."""

import json
import sqlite3
import uuid
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from remfold import claude_hooks
from remfold import forget as forget_module
from remfold.cli import main
from remfold.config import Settings
from remfold.core.cache import CACHE_FILE, DiskCache
from remfold.core.embed_queue import EmbeddingWorker
from remfold.core.episodes import EpisodeNotFound, EpisodeStore
from remfold.core.fakes import FakeChat, FakeEmbedder
from remfold.core.files import FileStore
from remfold.core.search import Searcher
from remfold.dream.pipeline import Dreamer, DreamReport, dream_lock
from remfold.dream.rollback import rollback_dream
from remfold.dream.runs import DreamRunStore
from remfold.forget import MARKER, ForgetRefused, Redactor, forget
from remfold.inspect import dream_view, file_view
from remfold.sdk.client import Remfold
from tests.conftest import TEST_EMBEDDING_DIM as DIM
from tests.test_dream_cli import cli_env, seed  # noqa: F401  (cli_env is a fixture)

NS = "u1"
SECRET = "12 Elm Street"


async def dump(pool: AsyncConnectionPool) -> str:
    """Every row of every Remfold table, one JSON line each."""
    out = []
    async with pool.connection() as conn:
        tables = await (
            await conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        ).fetchall()
        for (table,) in tables:
            query = sql.SQL("SELECT to_jsonb(t)::text FROM {} t ORDER BY 1").format(
                sql.Identifier(table)
            )
            rows = await (await conn.execute(query)).fetchall()
            out += [f"{table}: {row}" for (row,) in rows]
    return "\n".join(out)


def on_disk(directory: Path) -> bytes:
    return b"".join(p.read_bytes() for p in directory.iterdir())


async def remember(pool: AsyncConnectionPool, ns: str = NS) -> DreamReport:
    """The address, stored everywhere it can end up: a session (text, tool
    call, metadata, summary), a dream's log (applied, rejected) and a file
    with its history. The dream adds an unrelated fact as well."""
    files, episodes = FileStore(pool), EpisodeStore(pool)
    await files.add(ns, "people/me.md", f"# Me\n\n- Lives at {SECRET}", reason=f"said {SECRET}")
    ep = await episodes.open_episode(ns, {"note": f"about {SECRET}"})
    await episodes.append_step(ep.id, "user", f"I moved out of {SECRET.upper()}", {"at": SECRET})
    arguments = json.dumps({"tool": "save", "arguments": {"address": SECRET}})
    await episodes.append_step(ep.id, "tool_call", arguments)
    await episodes.append_step(ep.id, "user", "Also, I like tea.")
    await episodes.close_episode(ep.id, summary=f"Moved out of {SECRET}")
    findings = [
        {"kind": "fact", "statement": "Likes tea.", "file": "people/me.md", "evidence": "said so"},
        {
            "kind": "correction",
            "statement": f"Used to live at {SECRET}.",
            "replaces": f"Lives at {SECRET}",
            "file": "people/me.md",
            "evidence": f"moved out of {SECRET}",
        },
    ]
    refused = {"op": "delete", "path": "people/me.md", "text": f"{SECRET}, Oslo", "reason": "old"}
    chat = FakeChat([json.dumps({"findings": findings}), json.dumps({"ops": [refused]})])
    report = await Dreamer(pool, chat).dream(ns)
    assert report.run and len(report.run.ops_applied) == 2 and len(report.run.ops_rejected) == 1
    await EmbeddingWorker(pool, FakeEmbedder(DIM)).drain()
    return report


# ---------------------------------------------------------------- a text


async def test_a_forgotten_text_is_gone_from_everywhere(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    report = await remember(pool)
    # Each store really held it, so its absence below means something.
    before = (await dump(pool)).lower()
    for table in ("steps", "episodes", "file_versions", "dream_runs", "memory_files"):
        lines = [line for line in before.split("\n") if line.startswith(f"{table}:")]
        assert SECRET.lower() in "\n".join(lines), table

    done = await forget(files, NS, text="12 elm street", dry_run=False)

    after = (await dump(pool)).lower()
    assert "elm" not in after
    assert "likes tea" in after and "i like tea" in after  # the rest is still there
    assert done.found and done.files == ["people/me.md"] and done.steps == 2

    # Nor can it be reached the ways an agent or a user would.
    await EmbeddingWorker(pool, FakeEmbedder(DIM)).drain()
    hits = await Searcher(pool, FakeEmbedder(DIM)).search(NS, "Elm Street", k=50)
    assert SECRET.lower() not in str(hits).lower()
    run = await DreamRunStore(pool).get(report.run.id)
    assert SECRET not in dream_view(run) and MARKER in dream_view(run)
    assert SECRET not in await file_view(files, NS, "people/me.md")
    assert SECRET not in await files.index(NS)
    # The history still matches the file: no version was added or lost.
    live = await files.read(NS, "people/me.md")
    assert (await files.history(NS, "people/me.md"))[-1].content == live.content


async def test_rollback_does_not_bring_a_forgotten_text_back(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    report = await remember(pool)
    await forget(files, NS, text=SECRET, dry_run=False)
    await rollback_dream(files, NS, report.run.id)
    assert (await files.read(NS, "people/me.md")).content == f"# Me\n\n- Lives at {MARKER}\n"
    assert "elm" not in (await dump(pool)).lower()


async def test_only_redacted_rows_are_embedded_again(pool: AsyncConnectionPool) -> None:
    await remember(pool)
    await forget(FileStore(pool), NS, text=SECRET, dry_run=False)
    async with pool.connection() as conn:
        steps = await (
            await conn.execute("SELECT content FROM steps WHERE embedding IS NULL ORDER BY id")
        ).fetchall()
        chunks = await (
            await conn.execute("SELECT text FROM memory_chunks WHERE embedding IS NULL")
        ).fetchall()
    assert len(steps) == 2 and all(MARKER in s for (s,) in steps)
    assert chunks == [(f"- Used to live at {MARKER}.",)]


async def test_a_preview_changes_nothing(pool: AsyncConnectionPool) -> None:
    await remember(pool)
    files = FileStore(pool)
    before = await dump(pool)
    preview = await forget(files, NS, text=SECRET)
    session = (await DreamRunStore(pool).recent(NS))[0].episodes_in[0]
    await forget(files, NS, session=session)
    await forget(files, NS, everything=True)
    assert await dump(pool) == before

    done = await forget(files, NS, text=SECRET, dry_run=False)
    preview.dry_run = False
    assert preview == done  # it said exactly what would happen


async def test_a_failure_part_way_changes_nothing(
    pool: AsyncConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    await remember(pool)
    before = await dump(pool)

    def broken(content: str) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr(forget_module, "summarize", broken)  # used last, for the live file
    with pytest.raises(RuntimeError, match="boom"):
        await forget(FileStore(pool), NS, text=SECRET, dry_run=False)
    assert await dump(pool) == before


@pytest.mark.parametrize("kind", ["text", "everything"])
async def test_other_namespaces_are_untouched(pool: AsyncConnectionPool, kind: str) -> None:
    await remember(pool, "u2")
    other = {line for line in (await dump(pool)).split("\n") if not line.startswith("schema")}
    await remember(pool)
    what = {"text": SECRET} if kind == "text" else {"everything": True}
    await forget(FileStore(pool), NS, dry_run=False, **what)
    assert other <= set((await dump(pool)).split("\n"))


async def test_a_path_with_the_text_is_reported_not_renamed(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    await files.add(NS, "people/caroline.md", "- Caroline likes tea", reason="r")
    done = await forget(files, NS, text="caroline", dry_run=False)
    assert done.paths_kept == ["people/caroline.md"]
    assert (await files.read(NS, "people/caroline.md")).content == f"- {MARKER} likes tea\n"


def test_the_text_is_found_inside_json() -> None:
    text = 'say "hi"\nÅse'
    for ascii_ in (False, True):
        once = json.dumps({"arguments": {"q": text}}, ensure_ascii=ascii_)
        twice = json.dumps({"body": once}, ensure_ascii=ascii_)
        assert json.loads(Redactor(text).text(once)) == {"arguments": {"q": MARKER}}
        assert json.loads(json.loads(Redactor(text).text(twice))["body"]) == {
            "arguments": {"q": MARKER}
        }
    # The text is not a pattern, and a replacement is not one either.
    assert Redactor("a.c").text("abc a.c") == f"abc {MARKER}"


@pytest.mark.parametrize("text", ["", "  \n", "forgotten", "]"])
def test_unusable_texts_are_refused(text: str) -> None:
    with pytest.raises(ValueError):
        Redactor(text)


# ---------------------------------------------------------------- a session, a namespace


async def test_forgetting_a_session(pool: AsyncConnectionPool) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    report = await remember(pool)
    [session] = report.episodes

    done = await forget(files, NS, session=session, dry_run=False)

    assert (done.sessions, done.steps) == (1, 3)
    assert (done.read_by, done.derived) == ([report.run.id], ["people/me.md"])
    assert await episodes.list_steps(session) == []
    episode = await episodes.get_episode(session)
    assert episode.summary is None and episode.metadata == {"forgotten": True}
    # What the dream learned from it stays, and there is nothing to dream again.
    assert "Likes tea." in (await files.read(NS, "people/me.md")).content
    result = await rollback_dream(files, NS, report.run.id, redream=True)
    assert result.episodes_reopened == 0 and await episodes.undreamed(NS) == []


async def test_a_session_waiting_for_a_dream_is_not_dreamed(pool: AsyncConnectionPool) -> None:
    episodes = EpisodeStore(pool)
    episode = await episodes.log_episode(NS, [("user", SECRET, None)])
    await forget(FileStore(pool), NS, session=episode.id, dry_run=False)
    assert (await Dreamer(pool, FakeChat()).dream(NS)).skipped == "no new sessions"


async def test_sessions_that_cannot_be_forgotten(pool: AsyncConnectionPool) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    still_open = await episodes.open_episode(NS)
    theirs = await episodes.log_episode("u2", [("user", "hi", None)])
    with pytest.raises(ForgetRefused, match="still open"):
        await forget(files, NS, session=still_open.id, dry_run=False)
    for unknown in (theirs.id, uuid.uuid4()):
        with pytest.raises(EpisodeNotFound):
            await forget(files, NS, session=unknown, dry_run=False)
    assert len(await episodes.list_steps(theirs.id)) == 1


@pytest.mark.parametrize("what", ["session", "text"])
async def test_a_resumed_claude_code_session_does_not_come_back(
    pool: AsyncConnectionPool, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    settings = Settings(_env_file=None, cache_dir=None)
    memory = Remfold(pool, FakeEmbedder(DIM), run_worker=False, settings=settings)

    async def connect() -> Remfold:
        return memory

    monkeypatch.setattr(claude_hooks, "_connect", connect)

    def line(text: str) -> str:
        return json.dumps({"type": "user", "message": {"role": "user", "content": text}})

    # The text is part of the bookkeeping too, which has to survive.
    payload = {"session_id": "claude-7", "cwd": "/home/claude"}
    lines = [line("my claude key is hunter2")]
    assert await claude_hooks.session_end(NS, payload, lines) == 1
    [episode] = await memory.episodes.undreamed(NS)
    target = {"session": episode.id} if what == "session" else {"text": "claude"}
    await memory.forget(NS, dry_run=False, **target)
    assert "/home/claude" not in await dump(pool)

    lines.append(line("and use ruff"))
    assert await claude_hooks.session_end(NS, payload, lines) == 1  # the new line only


async def test_forgetting_everything(pool: AsyncConnectionPool) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    await remember(pool)
    still_open = await episodes.open_episode(NS)
    await episodes.append_step(still_open.id, "user", "hello")
    done = await forget(files, NS, everything=True, dry_run=False)
    assert done.sessions == 2 and done.steps == 4 and done.files == ["people/me.md"]
    left = [r for r in (await dump(pool)).split("\n") if not r.startswith(("schema", "remfold_"))]
    assert left == []
    with pytest.raises(EpisodeNotFound):  # a session still running cannot bring it back
        await episodes.append_step(still_open.id, "user", "more")
    await files.add(NS, "people/me.md", "- Likes coffee", reason="r")  # and memory starts afresh
    assert (await files.read(NS, "people/me.md")).version == 1


# ---------------------------------------------------------------- guards


async def test_refused_while_a_dream_is_running(pool: AsyncConnectionPool) -> None:
    await remember(pool)
    files = FileStore(pool)
    before = await dump(pool)
    async with dream_lock(pool, NS) as held:
        assert held is not None
        with pytest.raises(ForgetRefused, match="dream is running"):
            await forget(files, NS, text=SECRET, dry_run=False)
        assert (await forget(files, NS, text=SECRET)).found  # a preview is fine
    assert await dump(pool) == before
    assert (await forget(files, NS, text=SECRET, dry_run=False)).found


async def test_exactly_one_target(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    for bad in ({}, {"text": "x", "everything": True}, {"text": "x", "session": uuid.uuid4()}):
        with pytest.raises(ValueError, match="exactly one"):
            await forget(files, NS, **bad)


async def test_tables_are_append_only_again_afterwards(pool: AsyncConnectionPool) -> None:
    await remember(pool)
    await forget(FileStore(pool), NS, text=SECRET, dry_run=False)
    async with pool.connection() as conn:
        for statement in (
            "UPDATE steps SET content = 'x'",
            "UPDATE file_versions SET content = 'x'",
            "DELETE FROM steps",
            "DELETE FROM file_versions",
            "DELETE FROM episodes",
        ):
            with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
                await conn.execute(statement)


# ---------------------------------------------------------------- the cache, the CLI


async def test_cached_replies_with_the_text_are_deleted(
    pool: AsyncConnectionPool, tmp_path: Path
) -> None:
    settings = Settings(_env_file=None, cache_dir=tmp_path)
    memory = Remfold(pool, FakeEmbedder(DIM), run_worker=False, settings=settings)
    assert (await memory.forget(NS, text=SECRET, dry_run=False)).cache_entries == 0
    assert not (tmp_path / CACHE_FILE).exists()  # looking does not create one

    cache = DiskCache(tmp_path)
    cache.set("reply", {"json": json.dumps({"findings": [f"Lives at {SECRET}"]}), "usage": [1, 1]})
    cache.set("other", {"text": "Likes tea", "usage": [1, 1]})
    cache.set("vector", [0.1, 0.2])
    cache.close()
    assert SECRET.encode() in on_disk(tmp_path)
    assert (await memory.forget(NS, text=SECRET)).cache_entries == 1
    assert (await memory.forget(NS, text=SECRET, dry_run=False)).cache_entries == 1

    left = on_disk(tmp_path)
    assert SECRET.encode() not in left and b"Likes tea" in left
    cache = DiskCache(tmp_path)
    assert cache.get("reply") is None and cache.get("vector") == [0.1, 0.2]
    cache.close()


def test_a_reply_left_in_the_cache_log_is_reported(tmp_path: Path) -> None:
    cache, other = DiskCache(tmp_path), DiskCache(tmp_path)
    cache.set("reply", {"text": SECRET})
    other._db.execute("BEGIN")  # another process, in the middle of reading
    other._db.execute("SELECT count(*) FROM cache").fetchone()
    cache._db.execute("PRAGMA busy_timeout = 50")
    with pytest.raises(sqlite3.OperationalError, match="keeps their text"):
        cache.forget(Redactor(SECRET).found_in)
    assert cache.get("reply") is None
    other.close()
    cache.close()


async def test_a_broken_cache_is_reported(pool: AsyncConnectionPool, tmp_path: Path) -> None:
    (tmp_path / CACHE_FILE).write_bytes(b"not a database" * 100)
    settings = Settings(_env_file=None, cache_dir=tmp_path)
    memory = Remfold(pool, FakeEmbedder(DIM), run_worker=False, settings=settings)
    await remember(pool)
    done = await memory.forget(NS, text=SECRET, dry_run=False)
    assert done.cache_error and "elm" not in (await dump(pool)).lower()


def test_cli_forget(cli_env, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    url, _ = cli_env
    report = seed(url, remember)
    session = str(report.episodes[0])

    assert main(["forget", "--text", SECRET]) == 0
    out = capsys.readouterr().out
    assert "Would erase from namespace u1:" in out and "file people/me.md" in out
    assert "Add --yes to erase; there is no undo." in out
    assert SECRET.lower() in str(seed(url, dump)).lower()

    assert main(["forget", "--text", SECRET, "--yes"]) == 0
    assert "Erased from namespace u1:" in capsys.readouterr().out
    assert "elm" not in str(seed(url, dump)).lower()
    assert main(["forget", "--text", SECRET, "--yes"]) == 0
    assert "Nothing to forget" in capsys.readouterr().out

    assert main(["forget", "--session", session, "--yes"]) == 0
    out = capsys.readouterr().out
    assert "Facts from this session may remain" in out and str(report.run.id) in out

    assert main(["forget", "--session", "nope"]) == 1
    assert "not a session ID" in capsys.readouterr().err
    assert main(["forget", "--session", str(uuid.uuid4())]) == 1
    assert "no session" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["forget", "--yes"])  # says nothing about what

    assert main(["forget", "--all", "--yes"]) == 0
    capsys.readouterr()
    assert main(["inspect"]) == 0
    assert "Memory files (0):" in capsys.readouterr().out
