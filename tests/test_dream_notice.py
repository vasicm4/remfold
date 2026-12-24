"""What the start of a session tells the user about dreams."""

import asyncio
import json
import time
from pathlib import Path

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.claude_hooks import run_hook
from remfold.cli import main
from remfold.config import get_settings
from remfold.core.episodes import EpisodeStore
from remfold.core.fakes import FakeChat
from remfold.core.files import FileStore
from remfold.dream import notice
from remfold.dream.notice import MAX_FILES, _files, just_ended, meta_key, take_notice
from remfold.dream.pipeline import Dreamer, DreamReport
from remfold.dream.review import approve, discard
from remfold.dream.rollback import rollback_dream
from remfold.forget import forget
from tests.conftest import TEST_EMBEDDING_DIM as DIM
from tests.dream_sessions import log_session
from tests.test_auto_dream import sql
from tests.test_dream_pipeline import finding

NS = "u1"


async def dream(pool: AsyncConnectionPool, *findings: tuple, ns: str = NS, **kw) -> DreamReport:  # noqa: ANN003
    """A dream that finds these (statement, file[, text it replaces])."""
    await log_session(EpisodeStore(pool), ns, [("user", "hello")])
    found = [finding(statement=f[0], file=f[1], replaces=(*f, None)[2]) for f in findings]
    replies = [json.dumps({"findings": [f.model_dump() for f in found]}), '{"ops": []}']
    return await Dreamer(pool, FakeChat(replies)).dream(ns, **kw)


async def fail(pool: AsyncConnectionPool) -> DreamReport:
    await log_session(EpisodeStore(pool), NS, [("user", "my secret")])
    return await Dreamer(pool, FakeChat()).dream(NS)


async def test_it_names_the_files_and_the_way_back(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    await files.add(NS, "preferences/coding.md", "- Indent with tabs", reason="seed")
    await files.add(NS, "people/ana.md", "- Ana leads design", reason="seed")
    assert await take_notice(pool, NS) is None
    report = await dream(
        pool,
        ("Ana likes tea", "people/ana.md"),
        ("Atlas ships in May", "projects/atlas.md"),
        ("Indent with spaces", "preferences/coding.md", "- Indent with tabs"),
    )
    run = report.run.id
    assert await take_notice(pool, NS) == (
        "Remfold: a dream changed 3 memory files: preferences/coding.md (text replaced), "
        "people/ana.md, projects/atlas.md (new).\n"
        f"  See it:  remfold inspect --namespace=u1 --dream {run}\n"
        f"  Undo it: remfold rollback --namespace=u1 --dream {run}"
    )
    assert await take_notice(pool, NS) is None  # once

    # Both commands take what it says.
    await rollback_dream(files, NS, run)
    assert await take_notice(pool, NS) is None


async def test_several_dreams_each_have_their_way_back(pool: AsyncConnectionPool) -> None:
    await FileStore(pool).add(NS, "preferences/coding.md", "- Indent with tabs", reason="seed")
    many = ((f"Fact {n}", f"projects/p{n}.md") for n in range(MAX_FILES + 2))
    await dream(pool, *many)
    bad = await dream(pool, ("2 spaces", "preferences/coding.md", "- Indent with tabs"))
    await dream(pool)  # changed nothing
    second = await dream(pool, ("Ana likes tea", "people/ana.md"))
    last = await dream(pool, ("Bo likes tea", "people/bo.md"))
    await dream(pool, ("Not yours", "projects/x.md"), ns="u2")
    text = await take_notice(pool, NS)
    first, *dreams = text.split("\n- ")
    assert first == "Remfold: 4 dreams changed your memory."
    # The one that took text away, though it is not the last.
    assert dreams[0] == (
        "One changed 1 memory file: preferences/coding.md (text replaced).\n"
        f"  See it:  remfold inspect --namespace=u1 --dream {bad.run.id}\n"
        f"  Undo it: remfold rollback --namespace=u1 --dream {bad.run.id}"
    )
    assert str(last.run.id) in dreams[1] and str(second.run.id) in dreams[2]
    assert dreams[3:] == ["1 more: remfold inspect --namespace=u1"]
    assert await take_notice(pool, NS) is None and "x.md" in await take_notice(pool, "u2")


async def test_a_dream_with_many_files(pool: AsyncConnectionPool) -> None:
    await dream(pool, *((f"Fact {n}", f"projects/p{n}.md") for n in range(MAX_FILES + 2)))
    text = await take_notice(pool, NS)
    assert "changed 7 memory files: projects/p0.md (new)" in text and ", 2 more.\n" in text


async def test_sessions_that_start_at_once_say_it_once(pool: AsyncConnectionPool) -> None:
    await dream(pool, ("Be brief", "preferences/style.md"))
    told = await asyncio.gather(*(take_notice(pool, NS) for _ in range(6)))
    assert len([text for text in told if text]) == 1


async def test_nothing_to_tell(pool: AsyncConnectionPool) -> None:
    await dream(pool)  # changed nothing
    assert await take_notice(pool, NS) is None
    undone = await dream(pool, ("Be brief", "preferences/style.md"))
    await rollback_dream(FileStore(pool), NS, undone.run.id)
    assert await take_notice(pool, NS) is None


async def test_a_file_that_came_and_went(pool: AsyncConnectionPool) -> None:
    report = await dream(pool, ("x", "projects/a.md"))
    async with pool.connection() as conn:
        await conn.execute(
            "INSERT INTO file_versions (file_id, version, content, op, changed_by, reason, "
            "dream_run_id) SELECT file_id, 2, '', 'delete', 'dream', 'r', dream_run_id "
            "FROM file_versions WHERE dream_run_id = %s",
            (report.run.id,),
        )
    assert await take_notice(pool, NS) is None


async def age(pool: AsyncConnectionPool, ago: str) -> None:
    async with pool.connection() as conn:
        await conn.execute("UPDATE dream_runs SET finished_at = finished_at - %s::interval", (ago,))


async def test_not_what_is_long_past_when_it_is_new_here(pool: AsyncConnectionPool) -> None:
    await dream(pool, ("Be brief", "preferences/style.md"))
    await age(pool, "2 days")
    assert await take_notice(pool, NS) is None


async def test_the_first_dream_is_told_of_after_a_long_break(pool: AsyncConnectionPool) -> None:
    async with pool.connection() as conn:  # the session before it, a week ago
        assert await take_notice(pool, NS) is None
        await conn.execute(
            "UPDATE remfold_meta SET value = (value::timestamptz - interval '7 days')::text "
            "WHERE key = %s",
            (meta_key(NS),),
        )
    await dream(pool, ("Be brief", "preferences/style.md"))
    await age(pool, "3 days")
    assert "style.md" in await take_notice(pool, NS)


async def test_what_is_not_shown_is_kept(
    pool: AsyncConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    await dream(pool, ("Be brief", "preferences/style.md"))
    with monkeypatch.context() as patch:
        patch.setattr(notice, "_LAST_TOLD", "SELECT nonsense, %s, %s")
        with pytest.raises(psycopg.Error):
            await take_notice(pool, NS)
    assert "style.md" in await take_notice(pool, NS)


@pytest.mark.parametrize("value", ["x", "", "2026-12-24", "2026-12-24T10:00:00"])
async def test_a_damaged_mark(pool: AsyncConnectionPool, value: str) -> None:
    async with pool.connection() as conn:
        await conn.execute("INSERT INTO remfold_meta VALUES (%s, %s)", (meta_key(NS), value))
    await dream(pool, ("Be brief", "preferences/style.md"))
    assert "style.md" in await take_notice(pool, NS)
    assert await take_notice(pool, NS) is None


async def test_one_that_starts_meanwhile_does_not_tell_it_again(
    pool: AsyncConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    await dream(pool, ("a", "projects/a.md"))
    ended, others = notice._ended, []

    async def slow(*args: object) -> list:
        runs = await ended(*args)
        if not others:  # this one has looked, a dream ends, and another session starts
            others.append(None)
            await dream(pool, ("b", "projects/b.md"))
            others.append(asyncio.create_task(take_notice(pool, NS)))
            await asyncio.sleep(0.2)
        return runs

    monkeypatch.setattr(notice, "_ended", slow)
    one = await take_notice(pool, NS)
    other = await others[1]
    assert "a.md" in one and "b.md" not in one
    assert "b.md" in other and "a.md" not in other


async def test_a_session_the_dream_could_not_read(pool: AsyncConnectionPool) -> None:
    async def broken(*bad: str) -> DreamReport:
        """A dream over one session more, whose replies for the `bad` ones are no JSON."""
        await log_session(EpisodeStore(pool), NS, [("user", "fine " * 700)])

        def reply(messages: list) -> str:
            return "?" if any(b in messages[1]["content"] for b in bad) else '{"findings": []}'

        return await Dreamer(pool, FakeChat([reply] * 30), max_input_chars=3000).dream(NS)

    await log_session(EpisodeStore(pool), NS, [("user", "first " * 500)])
    report = await broken("first")
    assert report.run.status == "succeeded" and len(report.unusable) == 1
    text = await take_notice(pool, NS)
    assert text == (
        "Remfold: the last dream could not read a session. The next one tries again.\n"
        f"  See why: remfold inspect --namespace=u1 --dream {report.run.id}"
    )
    await broken("first")  # the same one again is no news
    assert await take_notice(pool, NS) is None
    await log_session(EpisodeStore(pool), NS, [("user", "second " * 400)])
    await broken("first", "second")
    assert "could not read a session" in await take_notice(pool, NS)
    await broken()  # all is read now
    assert await take_notice(pool, NS) is None


async def test_a_failed_dream(pool: AsyncConnectionPool, monkeypatch: pytest.MonkeyPatch) -> None:
    report = await fail(pool)
    text = await take_notice(pool, NS)
    assert text.startswith("Remfold: the last dream failed.") and str(report.run.id) in text
    assert report.run.error not in text and "ran out" not in text  # it may quote a session
    assert await take_notice(pool, NS) is None

    # One that failed after it wrote, and one that went well after a failure.
    async def crash(*_: object, **__: object) -> None:
        raise RuntimeError("a bug")

    with monkeypatch.context() as patch:
        patch.setattr(Dreamer, "_consolidate", crash)
        with pytest.raises(RuntimeError):
            await dream(pool, ("Be brief", "preferences/style.md"), consolidate=True)
    text = await take_notice(pool, NS)
    assert "Remfold: a dream changed 1 memory file: preferences/style.md" in text
    assert "\nRemfold: the last dream failed." in text
    await fail(pool)
    await dream(pool, ("Use tabs", "preferences/coding.md"))
    text = await take_notice(pool, NS)
    assert "coding.md (new)" in text and "failed" not in text


async def test_a_dream_in_review_is_told_of_until_it_is_settled(pool: AsyncConnectionPool) -> None:
    await dream(pool, ("Be brief", "preferences/style.md"), review=True)
    for _ in range(2):
        text = await take_notice(pool, NS)
        assert text == (
            "Remfold: a dream waits for your approval, and no other runs before that.\n"
            "  See it:  remfold review --namespace=u1"
        )
    await approve(FileStore(pool), NS)
    assert "changed 1 memory file: preferences/style.md (new)" in await take_notice(pool, NS)
    await dream(pool, ("Use tabs", "preferences/coding.md"), review=True)
    await discard(FileStore(pool), NS)
    assert await take_notice(pool, NS) is None


async def test_one_that_was_just_shown_is_not_told_again(pool: AsyncConnectionPool) -> None:
    await dream(pool)  # changed nothing, so there is nothing to miss
    shown = (await dream(pool, ("Be brief", "preferences/style.md"))).run.id
    text = await just_ended(pool, NS, shown, seen=False)
    assert text.startswith("It changed 1 memory file: preferences/style.md (new).\n")
    assert f"Undo it: remfold rollback --namespace=u1 --dream {shown}" in text
    assert await just_ended(pool, NS, shown, seen=True) == text
    assert await take_notice(pool, NS) is None
    assert await just_ended(pool, NS, shown, seen=True) == text  # a session was faster
    # But it must not hide one from before that nobody has heard of.
    await dream(pool, ("Use tabs", "preferences/coding.md"))
    shown = (await dream(pool, ("Ana likes tea", "people/ana.md"))).run.id
    await just_ended(pool, NS, shown, seen=True)
    assert "2 dreams changed" in await take_notice(pool, NS)
    # Nor one from after it.
    shown = (await dream(pool, ("a", "projects/a.md"))).run.id
    await dream(pool, ("b", "projects/b.md"))
    await just_ended(pool, NS, shown, seen=True)
    text = await take_notice(pool, NS)
    assert "b.md" in text and "a.md" not in text


async def test_forgetting_everything_leaves_no_trace(pool: AsyncConnectionPool) -> None:
    for ns in (NS, "u2"):
        await dream(pool, ("Be brief", "preferences/style.md"), ns=ns)
        assert await take_notice(pool, ns)
    await forget(FileStore(pool), NS, everything=True, dry_run=False)
    async with pool.connection() as conn:
        rows = await (
            await conn.execute("SELECT key FROM remfold_meta WHERE key LIKE 'dream_notice%'")
        ).fetchall()
    assert rows == [("dream_notice:u2",)]


def test_what_happened_to_a_file() -> None:
    def a(*versions: tuple) -> str | None:
        return _files([v if len(v) == 4 else ("a.md", *v) for v in versions]).get("a.md")

    assert a(("update", "# B\n\n- x\n- y\n", "# A\n- x")) == ""
    assert a(("update", "- y\n", "- x\n")) == "text replaced"
    assert a(("update", "- x", "#1 rule: be brief\n- x")) == "text replaced"
    # It stays so whatever the dream adds later, and not if it is back.
    assert a(("update", "- y", "- x"), ("update", "- y\n- z", "- y")) == "text replaced"
    assert a(("update", "- y", "- x"), ("update", "- y\n- x", "- y")) == ""
    # What it had only just written itself was not there before.
    assert a(("update", "- x\n- y", "- x"), ("update", "- x\n- z", "- x\n- y")) == ""
    assert a(("add", "- x", None), ("update", "- y", "- x")) == "new"
    assert a(("add", "- x", None), ("delete", "", "- x")) is None
    assert a(("delete", "", "- x")) == "removed"
    assert a(("delete", "", "- x"), ("add", "- y", None)) == "text replaced"
    # Split and merged files.
    assert a(("update", "- x", "- x\n- y"), ("b.md", "add", "- y", None)) == "text moved"
    assert a(("update", "- x", "- x\n- y"), ("b.md", "add", "- z", None)) == "text replaced"
    assert a(("b.md", "update", "- z\n- x", "- z"), ("delete", "", "# A\n- x")) == (
        "removed, its text moved"
    )


@pytest.mark.parametrize(
    ("merged", "what"),
    [
        ("# Ana\n\n- Ana leads design\n- Indent with tabs", "removed, its text moved"),
        ("# Ana\n\n- Ana leads design\n- Ana indents with tabs", "removed"),  # kept reworded
    ],
)
async def test_files_that_a_dream_merged(pool: AsyncConnectionPool, merged: str, what: str) -> None:
    files = FileStore(pool)
    await files.add(NS, "preferences/coding.md", "# Coding\n\n- Indent with tabs", reason="seed")
    await files.add(NS, "people/ana.md", "# Ana\n\n- Ana leads design", reason="seed")
    await log_session(EpisodeStore(pool), NS, [("user", "hello")])
    merge = {"op": "merge", "sources": ["preferences/coding.md", "people/ana.md"],
             "target": "people/ana.md", "content": merged, "reason": "r"}  # fmt: skip
    chat = FakeChat(['{"findings": []}', json.dumps({"ops": [merge]})])
    report = await Dreamer(pool, chat).dream(NS, consolidate=True)
    assert len(report.run.ops_applied) == 1
    text = await take_notice(pool, NS)
    assert f"2 memory files: preferences/coding.md ({what}), people/ana.md.\n" in text
    await rollback_dream(files, NS, report.run.id)
    assert "Indent with tabs" in (await files.read(NS, "preferences/coding.md")).content


async def test_a_path_cannot_paint_over_the_terminal(pool: AsyncConnectionPool) -> None:
    await dream(pool, ("x", "projects/a\x1b[2J.md"))
    text = await take_notice(pool, NS)
    assert text and "\x1b" not in text


# ---------------------------------------------------------------- the hook and the commands


@pytest.fixture
def hook(migrated_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REMFOLD_DATABASE_URL", migrated_url)
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("REMFOLD_AUTO_DREAM", "false")
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ATTENDED", raising=False)
    get_settings.cache_clear()

    def failed() -> None:
        sql(migrated_url, "DELETE FROM dream_runs")
        sql(migrated_url, "INSERT INTO dream_runs (namespace, finished_at, status) "
                          "VALUES ('u1', now(), 'failed')")  # fmt: skip

    def start(**payload: object) -> tuple[str | None, str]:
        assert run_hook("session-start", NS, json.dumps(payload)) == 0
        captured = capsys.readouterr()
        out = json.loads(captured.out)
        assert "Remfold:" not in out["hookSpecificOutput"]["additionalContext"]
        assert "Long-term memory" in out["hookSpecificOutput"]["additionalContext"]
        return out.get("systemMessage"), captured.err

    start.failed = failed
    yield start
    get_settings.cache_clear()


def test_the_hook_tells_the_user_and_not_the_model(hook, monkeypatch) -> None:
    hook.failed()
    # Not where nobody looks, nor in the middle of a session: it is kept for the next.
    assert hook(source="compact") == (None, "")
    assert hook(agent_id="a") == (None, "")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ATTENDED", "0")
    assert hook(source="startup") == (None, "")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ATTENDED", "1")
    assert "the last dream failed" in hook(source="startup")[0]
    assert hook(source="startup") == (None, "")


def test_it_can_be_turned_off(hook, monkeypatch) -> None:
    hook.failed()
    monkeypatch.setenv("REMFOLD_DREAM_NOTICE", "false")
    get_settings.cache_clear()
    assert hook() == (None, "")


def test_a_problem_with_it_does_not_cost_the_session_its_memory(hook, monkeypatch) -> None:
    hook.failed()
    monkeypatch.setattr(notice, "_RUNS", "SELECT nonsense, %s, %s")
    text, err = hook()
    assert text is None and "no notice of dreams" in err


def test_a_lock_does_not_hold_up_the_session(hook, migrated_url) -> None:
    hook.failed()
    hook()
    hook.failed()
    with psycopg.connect(migrated_url) as other:
        other.execute("DELETE FROM remfold_meta")
        before = time.monotonic()
        text, err = hook()
        assert time.monotonic() - before < 5
        assert text is None and "no notice of dreams: LockNotAvailable" in err
        other.rollback()
    assert "the last dream failed" in hook()[0]  # it is kept


@pytest.mark.parametrize("terminal", [True, False])
def test_a_dream_run_by_hand(hook, monkeypatch, capsys, migrated_url, terminal: bool) -> None:
    """Whoever ran it at a terminal has seen what it changed. Of one that cron ran, nobody has."""

    async def flush(*_: object, **__: object) -> bool:  # there is no embedding model to wait for
        return True

    replaced = finding(statement="2 spaces", file="preferences/coding.md",
                       replaces="- Indent with tabs")  # fmt: skip
    chat = FakeChat([json.dumps({"findings": [replaced.model_dump()]}), '{"ops": []}'])
    monkeypatch.setattr("remfold.sdk.client.Remfold.flush", flush)
    monkeypatch.setattr("remfold.sdk.client.get_chat_model", lambda *_, **__: chat)
    monkeypatch.setattr("sys.stdout.isatty", lambda: terminal, raising=False)
    in_memory(migrated_url, "- Indent with tabs")
    assert main(["dream", "--namespace=u1"]) == 0
    out = capsys.readouterr().out
    assert "It changed 1 memory file: preferences/coding.md (text replaced)." in out
    assert "Undo it: remfold rollback --namespace=u1 --dream" in out
    assert bool(hook()[0]) is not terminal


def in_memory(url: str, text: str) -> None:
    """A memory file, and a session that waits for a dream."""

    async def go() -> None:
        async with AsyncConnectionPool(url, open=False, kwargs={"autocommit": True}) as pool:
            await FileStore(pool).add(NS, "preferences/coding.md", text, reason="seed")
            await log_session(EpisodeStore(pool), NS, [("user", "2 spaces")])

    asyncio.run(go())


def test_approving_does_not_fail_for_the_notice(hook, monkeypatch, capsys, migrated_url) -> None:
    async def go() -> None:
        async with AsyncConnectionPool(url, open=False, kwargs={"autocommit": True}) as pool:
            await dream(pool, ("Be brief", "preferences/style.md"), review=True)

    async def flush(*_: object, **__: object) -> bool:
        return True

    url = migrated_url
    asyncio.run(go())
    monkeypatch.setattr("remfold.sdk.client.Remfold.flush", flush)
    monkeypatch.setattr(notice, "_RUNS", "SELECT nonsense, %s, %s")
    assert main(["review", "--approve", "--namespace=u1"]) == 0
    out, err = capsys.readouterr()
    assert "Approved dream" in out and "To undo it: remfold rollback" in out
    assert "can't tell what it changed" in err
