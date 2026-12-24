"""What the start of a session tells the user about dreams."""

import asyncio
import json
from pathlib import Path

import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.claude_hooks import run_hook
from remfold.cli import main
from remfold.config import get_settings
from remfold.core.episodes import EpisodeStore
from remfold.core.fakes import FakeChat
from remfold.core.files import FileStore
from remfold.dream import notice
from remfold.dream.notice import MAX_FILES, _files, mark_told, take_notice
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


async def test_several_dreams_are_one_notice(pool: AsyncConnectionPool) -> None:
    await dream(pool, *((f"Fact {n}", f"projects/p{n}.md") for n in range(MAX_FILES)))
    await dream(pool, ("Be brief", "preferences/style.md"), ("More", "projects/p0.md"))
    last = await dream(pool, ("Other", "projects/p1.md"))
    await dream(pool)  # changed nothing
    await dream(pool, ("Not yours", "projects/x.md"), ns="u2")
    text = await take_notice(pool, NS)
    assert text.startswith("Remfold: 3 dreams changed 6 memory files: preferences/style.md (new)")
    assert "1 more.\n" in text and "x.md" not in text
    assert f"Undo the last: remfold rollback --namespace=u1 --dream {last.run.id}" in text
    assert await take_notice(pool, NS) is None and "x.md" in await take_notice(pool, "u2")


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


async def test_not_what_is_long_past_when_it_is_new_here(pool: AsyncConnectionPool) -> None:
    await dream(pool, ("Be brief", "preferences/style.md"))
    async with pool.connection() as conn:
        await conn.execute("UPDATE dream_runs SET finished_at = now() - interval '2 days'")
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
    shown = await dream(pool, ("Be brief", "preferences/style.md"))
    await mark_told(pool, NS, shown.run.id)
    assert await take_notice(pool, NS) is None
    # But it must not hide one from before that nobody has heard of.
    await dream(pool, ("Use tabs", "preferences/coding.md"))
    shown = await dream(pool, ("Ana likes tea", "people/ana.md"))
    await mark_told(pool, NS, shown.run.id)
    assert "2 dreams changed 2 memory files" in await take_notice(pool, NS)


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
    def files(*versions: tuple) -> dict[str, str]:
        return _files([("run", "a.md", *v) for v in versions])

    assert files(("update", "# A\n\n- x\n- y\n", "# A\n- x")) == {"a.md": ""}
    assert files(("update", "- y\n", "- x\n")) == {"a.md": "text replaced"}
    # It stays so, whatever a later dream adds.
    assert files(("update", "- y", "- x"), ("update", "- y\n- z", "- y")) == {
        "a.md": "text replaced"
    }
    assert files(("add", "- x", None), ("update", "- y", "- x")) == {"a.md": "new"}
    assert files(("add", "- x", None), ("delete", "", "- x")) == {}
    assert files(("delete", "", "- x")) == {"a.md": "removed"}
    assert files(("delete", "", "- x"), ("add", "- y", None)) == {"a.md": "text replaced"}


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
    monkeypatch.setattr(notice, "_RUNS", "SELECT nonsense")
    text, err = hook()
    assert text is None and "no notice of dreams" in err


@pytest.mark.parametrize("terminal", [True, False])
def test_a_dream_run_by_hand(hook, monkeypatch, capsys, migrated_url, terminal: bool) -> None:
    """Whoever ran it at a terminal has seen how it went. Of one that cron ran, nobody has."""
    sql(migrated_url, "INSERT INTO episodes (namespace, ended_at) VALUES ('u1', now())")
    sql(migrated_url, "INSERT INTO steps (episode_id, seq, namespace, role, content) "
                      "SELECT id, 0, 'u1', 'user', 'be brief' FROM episodes")  # fmt: skip
    monkeypatch.setenv("REMFOLD_LLM_API_BASE", "http://127.0.0.1:1")
    monkeypatch.setenv("REMFOLD_DREAM_MODEL", "ollama_chat/none")
    monkeypatch.setenv("REMFOLD_LLM_RETRIES", "0")

    async def flush(*_: object, **__: object) -> bool:  # there is no embedding model to wait for
        return True

    monkeypatch.setattr("remfold.sdk.client.Remfold.flush", flush)
    monkeypatch.setattr("sys.stdout.isatty", lambda: terminal, raising=False)
    get_settings.cache_clear()
    assert main(["dream", "--namespace=u1"]) == 1
    assert "failed" in capsys.readouterr().out
    assert bool(hook()[0]) is not terminal
