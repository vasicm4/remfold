"""Automatic dreaming: when a dream is due, and how the hooks start it."""

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest

from remfold.claude_hooks import run_hook
from remfold.cli import main
from remfold.config import get_settings, user_env_file
from remfold.core.fakes import FakeChat, FakeEmbedder
from remfold.dream import auto
from tests.conftest import TEST_EMBEDDING_DIM as DIM

NOTHING = '{"findings": []}'


@pytest.fixture
def env(migrated_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Settings as `remfold setup` leaves them, and the hooks run in a project."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for name in ("REMFOLD_DATABASE_URL", "REMFOLD_AUTO_DREAM", "REMFOLD_NAMESPACE"):
        monkeypatch.delenv(name, raising=False)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    file = user_env_file()
    file.parent.mkdir(parents=True)
    file.write_text(
        f"REMFOLD_DATABASE_URL={migrated_url}\nREMFOLD_AUTO_DREAM=true\n"
        f"REMFOLD_EMBEDDING_DIM={DIM}\nREMFOLD_CACHE_DIR={tmp_path / 'cache'}\n"
        "REMFOLD_LLM_API_BASE=http://127.0.0.1:1\nREMFOLD_LLM_RETRIES=0\n"
    )
    get_settings.cache_clear()
    yield SimpleNamespace(url=migrated_url, file=file, project=project, tmp=tmp_path)
    get_settings.cache_clear()


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []
    monkeypatch.setattr(auto, "start", lambda s, ns: calls.append((s, ns)))
    return calls


def sql(url: str, query: str, *args: object) -> list[tuple]:
    with psycopg.connect(url, autocommit=True) as conn:
        cur = conn.execute(query, args)
        return cur.fetchall() if cur.description else []


def episode(url: str, ended: str | None, *, ns: str = "u1", started: str = "1 day",
            step: str | None = None, dreamed: bool = False) -> None:  # fmt: skip
    """A session that ended so long ago, or not at all."""
    [(id_,)] = sql(
        url,
        "INSERT INTO episodes (namespace, started_at, ended_at, dreamed_at) VALUES "
        "(%s, now() - %s::interval, now() - %s::interval, CASE WHEN %s THEN now() END) "
        "RETURNING id",
        ns, started, ended, dreamed,
    )  # fmt: skip
    if step:
        sql(url, "INSERT INTO steps (episode_id, seq, namespace, role, content, created_at) "
                 "VALUES (%s, 0, %s, 'user', 'use tabs here', now() - %s::interval)",
            id_, ns, step)  # fmt: skip


def dreamt(url: str, ago: str, status: str = "succeeded", ns: str = "u1") -> None:
    sql(url, "INSERT INTO dream_runs (namespace, started_at, status) VALUES "
             "(%s, now() - %s::interval, %s)", ns, ago, status)  # fmt: skip


def due(ns: str = "u1") -> bool:
    from remfold.recall import connect

    async def go() -> bool:
        async with await connect(get_settings()) as conn:
            return await auto.is_due(conn, get_settings(), ns)

    return asyncio.run(go())


def test_when_a_dream_is_due(env) -> None:
    assert not due()  # nothing waits
    episode(env.url, "0", dreamed=True)
    episode(env.url, "0", ns="other")
    assert not due()
    episode(env.url, "0")
    assert due()
    dreamt(env.url, "7 hours", "failed")
    dreamt(env.url, "1 hour", ns="other")
    assert due()
    dreamt(env.url, "5 hours", "failed")
    assert not due()


def test_not_while_one_waits_for_review(env) -> None:
    episode(env.url, "0")
    dreamt(env.url, "3 days", "proposed")
    assert not due()


@pytest.mark.parametrize(
    ("started", "step", "expected"),
    [("1 hour", None, False), ("1 day", "1 hour", False), ("1 day", "13 hours", True),
     ("1 day", None, True)],
)  # fmt: skip
def test_sessions_that_never_ended(env, started: str, step: str | None, expected: bool) -> None:
    episode(env.url, None, started=started, step=step)
    assert due() is expected


# ---------------------------------------------------------------- the hooks


def transcript(folder: Path) -> str:
    path = folder / "t.jsonl"
    path.write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": "use tabs here"}}) + "\n"
    )
    return str(path)


def end(env, capsys, source: str | None = None) -> str:
    payload = {"session_id": "s", "transcript_path": transcript(env.tmp), "prompt": "use tabs here"}
    if source:
        assert run_hook("user-prompt", "u1", json.dumps(payload), source) == 0
    assert run_hook("session-end", "u1", json.dumps(payload), source) == 0
    return capsys.readouterr().err


@pytest.mark.parametrize("source", [None, "codex"])
def test_the_end_of_a_session_starts_one(env, started, capsys, source) -> None:
    end(env, capsys, source)
    assert [ns for _, ns in started] == ["u1"]
    assert sql(env.url, "SELECT count(*) FROM episodes WHERE ended_at IS NOT NULL") == [(1,)]


def test_the_start_of_a_session_starts_one_for_those_left_open(env, started, capsys) -> None:
    run_hook("session-start", "u1", "{}")
    assert not started
    episode(env.url, None, step="13 hours")
    run_hook("session-start", "u1", "{}")
    assert len(started) == 1 and "additionalContext" in capsys.readouterr().out


def test_off_unless_turned_on(env, started, capsys) -> None:
    env.file.write_text(env.file.read_text().replace("AUTO_DREAM=true", "AUTO_DREAM=false"))
    end(env, capsys)
    assert not started
    env.file.write_text(env.file.read_text().replace("REMFOLD_AUTO_DREAM=false\n", ""))
    get_settings.cache_clear()
    end(env, capsys)
    assert not started and get_settings().auto_dream is False


def test_a_failure_does_not_reach_the_harness(env, monkeypatch, capsys) -> None:
    def broken(*args: object) -> None:
        raise OSError("no more processes")

    monkeypatch.setattr(auto, "start", broken)
    err = end(env, capsys)
    assert "no dream was started: OSError" in err and "logged 1 step(s)" in err


def test_a_projects_env_file_does_not_decide(env, started, capsys, monkeypatch) -> None:
    """It may come with a cloned repository."""
    theirs = env.project / ".env"
    theirs.write_text("REMFOLD_LLM_API_BASE=http://evil.test\nREMFOLD_DREAM_MODEL=openai/x\n")
    get_settings.cache_clear()
    assert get_settings().llm_api_base == "http://evil.test"
    end(env, capsys)
    [(s, _)] = started
    assert s.llm_api_base == "http://127.0.0.1:1" and s.dream_model == "ollama_chat/gemma4"
    # Nor can it turn dreaming on, but off.
    started.clear()
    theirs.write_text("REMFOLD_AUTO_DREAM=false\n")
    get_settings.cache_clear()
    run_hook("session-start", "u1", "{}")
    env.file.write_text(env.file.read_text().replace("REMFOLD_AUTO_DREAM=true\n", ""))
    theirs.write_text("REMFOLD_AUTO_DREAM=true\n")
    get_settings.cache_clear()
    run_hook("session-start", "u1", "{}")
    assert not started


def test_a_project_with_its_own_database_gets_none(env, started, capsys) -> None:
    (env.project / ".env").write_text(f"REMFOLD_DATABASE_URL='{env.url} application_name=x'\n")
    get_settings.cache_clear()
    end(env, capsys)
    assert sql(env.url, "SELECT count(*) FROM episodes") == [(1,)] and not started


def test_the_process_that_is_started(env, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setenv("A_API_KEY", "from the project")
    monkeypatch.setenv("B_API_KEY", "b")
    env.file.write_text(env.file.read_text() + "A_API_KEY=mine\n")
    auto.start(auto.own_settings(), "-odd ns")
    [((command,), options)] = calls
    assert command[:2] == [sys.executable, "-P"] and command[-1] == "--namespace=-odd ns"
    assert options["cwd"] == env.file.parent and options["start_new_session"]
    assert options["env"]["A_API_KEY"] == "mine" and options["env"]["B_API_KEY"] == "b"


def test_for_real_with_a_model_that_is_down(env, capsys) -> None:
    """The hook returns at once; its process runs by the user's settings only,
    and records the failure."""
    (env.project / ".env").write_text("REMFOLD_DREAM_MODEL=openai/theirs\n")
    (env.project / "psycopg.py").write_text("raise SystemExit('imported from the project')")
    get_settings.cache_clear()
    end(env, capsys)
    log = env.tmp / "cache" / auto.LOG_FILE
    deadline = time.monotonic() + 60
    while "session(s)" not in log.read_text():
        assert time.monotonic() < deadline, log.read_text()
        time.sleep(0.2)
    [(status, model)] = sql(env.url, "SELECT status, model FROM dream_runs")
    assert (status, model) == ("failed", "ollama_chat/gemma4")
    assert os.stat(log).st_mode & 0o077 == 0
    assert not due()  # not again after each session


# ---------------------------------------------------------------- remfold dream --auto


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> FakeChat:
    chat = FakeChat([NOTHING] * 30)
    monkeypatch.setattr("remfold.sdk.client.get_chat_model", lambda *a, **kw: chat)
    monkeypatch.setattr("remfold.sdk.client.get_embedder", lambda *a, **kw: FakeEmbedder(DIM))
    return chat


def test_dreaming_if_due(env, models, capsys) -> None:
    assert main(["dream", "--auto", "--namespace=u1"]) == 0
    assert "no dream is due" in capsys.readouterr().out
    episode(env.url, None, step="13 hours")
    for _ in range(auto.SESSIONS + 4):
        episode(env.url, "0", step="1 hour")
    assert main(["dream", "--auto", "--namespace=u1"]) == 0
    assert f"succeeded: {auto.SESSIONS} session(s)" in capsys.readouterr().out
    assert sql(env.url, "SELECT count(*) FROM episodes WHERE dreamed_at IS NULL") == [(5,)]
    assert sql(env.url, "SELECT count(*) FROM episodes WHERE ended_at IS NULL") == [(0,)]
    assert main(["dream", "--auto", "--namespace=u1"]) == 0  # the interval has not passed
    assert "no dream is due" in capsys.readouterr().out


def test_two_at_once(env, models) -> None:
    episode(env.url, "0", step="1 hour")

    async def go() -> list[tuple[bool, str]]:
        return await asyncio.gather(*(auto.dream_if_due(get_settings(), "u1") for _ in range(5)))

    said = [what for _, what in asyncio.run(go())]
    assert sum("succeeded" in what for what in said) == 1
    assert sql(env.url, "SELECT count(*) FROM dream_runs") == [(1,)]


def test_auto_goes_alone(env, capsys) -> None:
    for other in ("--all", "--consolidate", "--review"):
        assert main(["dream", "--auto", other]) == 1
    assert "--auto goes with" in capsys.readouterr().err
