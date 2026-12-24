# ruff: noqa: F811  (env and home are fixtures from other test files)
"""Harnesses other than Claude Code: sessions logged turn by turn, the hooks'
neutral side, recall from the SDK and the command line, and `setup codex`."""

import asyncio
import io
import json
import sys
from pathlib import Path

import psycopg
import pytest

from remfold.cli import main
from remfold.config import get_settings
from remfold.core.episodes import NewStep
from remfold.core.fakes import FakeEmbedder
from remfold.sdk.client import Remfold
from remfold.setup_codex import HOOKS, with_hooks
from tests.conftest import TEST_EMBEDDING_DIM as DIM
from tests.test_recall import P99, env, log  # noqa: F401  (env is a fixture)
from tests.test_setup import home  # noqa: F401


def hook(monkeypatch, capsys, event: str, payload: object, *options: str) -> tuple[str, str]:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    capsys.readouterr()
    assert main(["hook", event, *options]) == 0
    return capsys.readouterr()


@pytest.fixture
def codex(env, monkeypatch, capsys):
    """Runs a hook as Codex does, in session "s"."""

    def run(event: str, session: str = "s", **payload: object) -> tuple[str, str]:
        payload = {"session_id": session, "cwd": "/w", **payload}
        return hook(monkeypatch, capsys, event, payload, "--source=codex")

    return run


def steps(url: str) -> list[tuple]:
    with psycopg.connect(url) as conn:
        return conn.execute(
            "SELECT e.metadata->>'session_id', e.ended_at IS NOT NULL, s.seq, s.role, s.content "
            "FROM steps s JOIN episodes e ON e.id = s.episode_id ORDER BY s.id"
        ).fetchall()


# ---------------------------------------------------------------- logging turns


def test_a_session_is_logged_turn_by_turn(env, codex) -> None:
    assert codex("user-prompt", prompt="fix it") == ("", "")
    codex("turn-end", last_assistant_message="Fixed the parser")
    codex("user-prompt", prompt="thanks")
    codex("turn-end", last_assistant_message="Fixed the parser")
    codex("turn-end", last_assistant_message="Fixed the parser")  # the hook ran again
    codex("user-prompt", session="other", prompt="hello")
    assert steps(env) == [
        ("s", False, 0, "user", "fix it"),
        ("s", False, 1, "assistant", "Fixed the parser"),
        ("s", False, 2, "user", "thanks"),
        ("s", False, 3, "assistant", "Fixed the parser"),
        ("other", False, 0, "user", "hello"),
    ]
    codex("session-end")
    assert [row[1] for row in steps(env)] == [True] * 4 + [False]


def test_a_session_that_goes_on_after_its_end_continues(env, codex) -> None:
    codex("user-prompt", prompt="one")
    codex("session-end")
    assert codex("session-end") == ("", "")  # nothing is open
    codex("user-prompt", prompt="two")
    codex("turn-end", last_assistant_message="three")
    with psycopg.connect(env) as conn:
        rows = conn.execute(
            "SELECT id::text, metadata, (SELECT count(*) FROM steps WHERE episode_id = e.id) "
            "FROM episodes e ORDER BY started_at"
        ).fetchall()
    assert [row[2] for row in rows] == [1, 2]
    assert rows[1][1]["continues"] == rows[0][0] and rows[1][1]["source"] == "codex"


def test_secrets_are_masked_and_long_texts_cut(env, codex) -> None:
    codex("user-prompt", prompt="use DB_PASSWORD=hunter2secret " + "x" * 200_000)
    [(*_, text)] = steps(env)
    assert "hunter2" not in text and len(text) < 101_000


def test_what_is_not_the_users_is_not_logged(env, codex) -> None:
    codex("user-prompt", prompt="<task-notification> done")
    codex("user-prompt", prompt="look into the parser", agent_id="sub")
    codex("turn-end", last_assistant_message="I looked", agent_id="sub")
    codex("turn-end", last_assistant_message=None)
    codex("user-prompt", prompt=["not", "text"])
    assert steps(env) == []


def test_without_a_source_nothing_is_logged_twice(env, monkeypatch, capsys) -> None:
    payload = {"session_id": "s", "prompt": "one two three", "last_assistant_message": "four"}
    for options in ([], ["--source=claude-code"]):  # its transcript is logged at the end
        hook(monkeypatch, capsys, "user-prompt", payload, *options)
        hook(monkeypatch, capsys, "turn-end", payload, *options)
    assert steps(env) == []


def test_logging_does_not_depend_on_recall(env, codex, monkeypatch) -> None:
    monkeypatch.setenv("REMFOLD_RECALL_MIN_SIMILARITY", "")
    monkeypatch.setenv("REMFOLD_EMBEDDING_MODEL", "x/y")
    get_settings.cache_clear()
    out, err = codex("user-prompt", prompt="one two three")
    assert out == "" and "no cutoff is known for x/y" in err
    monkeypatch.setenv("REMFOLD_RECALL_STEPS", "0")
    get_settings.cache_clear()
    assert codex("user-prompt", prompt="four five six") == ("", "")
    assert [row[4] for row in steps(env)] == ["one two three", "four five six"]


def test_recall_works_when_the_prompt_can_not_be_logged(env, monkeypatch, capsys) -> None:
    log(("user", P99))
    out, err = hook(monkeypatch, capsys, "user-prompt", {"prompt": P99 + " now"}, "--source=x")
    assert P99 in out and "not logged" in err and "session_id" in err


@pytest.mark.parametrize("payload", [[], 5, None, {"session_id": {}}, {}])
@pytest.mark.parametrize("event", ["user-prompt", "turn-end", "session-end"])
def test_odd_payloads_do_no_harm(env, monkeypatch, capsys, event, payload) -> None:
    assert hook(monkeypatch, capsys, event, payload, "--source=x")[0] == ""


def test_other_names_for_the_same_things(env, monkeypatch, capsys) -> None:
    """Gemini CLI: BeforeAgent and AfterAgent, with the reply in `prompt_response`."""
    log(("user", P99))
    payload = {"session_id": "g", "hook_event_name": "BeforeAgent", "prompt": P99 + " now"}
    out, _ = hook(monkeypatch, capsys, "user-prompt", payload, "--source=gemini")
    assert json.loads(out)["hookSpecificOutput"]["hookEventName"] == "BeforeAgent"
    hook(monkeypatch, capsys, "turn-end", {"sessionId": "g", "prompt_response": "ok"}, "--source=gemini")  # noqa: E501  # fmt: skip
    assert [row[0] for row in steps(env)][1:] == ["g", "g"]


def test_the_session_itself_is_not_recalled(env, codex) -> None:
    codex("user-prompt", prompt=P99)

    async def embed() -> None:
        async with await Remfold.connect(embedder=FakeEmbedder(DIM), run_worker=False) as m:
            assert await m.flush()

    asyncio.run(embed())
    assert codex("user-prompt", prompt=P99 + " now")[0] == ""
    assert P99 in codex("user-prompt", session="next", prompt=P99 + " now")[0]


def test_a_compacted_codex_session_may_be_told_again(tmp_path: Path) -> None:
    from remfold.recall import already_shown, since_compaction

    label = "[session 11111111-2222-3333-4444-555555555555, step 0, user, 2026-01-01]"
    file = tmp_path / "rollout.jsonl"
    file.write_text(json.dumps({"payload": label}) + "\n")
    assert len(already_shown(since_compaction(str(file)))) == 1
    file.write_text(file.read_text() + '{"timestamp":"x","type":"compacted","payload":{}}\n')
    assert already_shown(since_compaction(str(file))) == set()


# ---------------------------------------------------------------- the command and the SDK


def test_the_recall_command(env, monkeypatch, capsys) -> None:
    log(("user", P99))
    assert main(["recall", P99 + " now"]) == 0
    assert P99 in capsys.readouterr().out
    monkeypatch.setattr("sys.stdin", io.StringIO(P99 + " now"))
    assert main(["recall"]) == 0
    assert P99 in capsys.readouterr().out
    assert main(["recall", "paint a red bicycle near mountains"]) == 0
    assert capsys.readouterr().out == ""


@pytest.fixture
async def memory(env, monkeypatch):
    async with await Remfold.connect(embedder=FakeEmbedder(DIM), run_worker=False) as m:
        await m.episodes.log_episode("u1", [NewStep("user", P99, {}, None)], {})
        await m.flush()
        yield m


async def test_recall_in_a_session_of_the_sdk(memory: Remfold) -> None:
    [step] = await memory.recall("u1", P99 + " now")
    assert step.content == P99
    plugin = memory.plugin("u1", strict=True)
    await plugin.on_session_start()
    await plugin.on_step("user", P99 + " in this very session")
    await memory.flush()
    text = await plugin.recall(P99 + " now")
    assert text.count("[session") == 1 and "this very session" not in text
    assert await plugin.recall(P99 + " now") == ""  # it was told
    await plugin.on_session_end()
    await plugin.on_session_start()
    assert await plugin.recall(P99 + " now") != ""
    await plugin.on_session_end()


async def test_recall_never_breaks_an_agent(memory: Remfold, monkeypatch, caplog) -> None:
    monkeypatch.setattr(memory, "settings", memory.settings.model_copy(
        update={"recall_min_similarity": None}))  # fmt: skip
    with pytest.raises(ValueError, match="fake/hash-embedder"):  # not the one in the settings
        await memory.recall("u1", P99)
    assert await memory.plugin("u1").recall(P99) == "" and "could not recall" in caplog.text


@pytest.mark.parametrize("adapter", ["langgraph", "openai_agents", "claude_agent"])
async def test_every_adapter_can_recall(memory: Remfold, adapter: str) -> None:
    if adapter == "langgraph":
        from remfold.sdk.langgraph import LangGraphMemory as Adapter
    elif adapter == "openai_agents":
        from remfold.sdk.openai_agents import OpenAIAgentsMemory as Adapter
    else:
        from remfold.sdk.claude_agent import ClaudeAgentMemory as Adapter
    async with Adapter(memory, "u1").session() as session:
        assert P99 in await session.recall(P99 + " now")


# ---------------------------------------------------------------- setup codex

FAKE_CODEX = """#!{python}
import json, os, sys, tomllib
path = os.path.join(os.environ["CODEX_HOME"], "config.toml")
data = tomllib.load(open(path, "rb")) if os.path.exists(path) else {{}}
args = sys.argv[1:]
if os.environ.get("FAKE_CODEX_FAIL"):
    sys.exit("boom: " + " ".join(args))
servers = data.setdefault("mcp_servers", {{}})
if args[:2] == ["mcp", "remove"]:
    del servers[args[2]]
elif args[:2] == ["mcp", "add"]:
    cut = args.index("--")
    env = dict(a.split("=", 1) for a in args[3:cut] if a != "--env")
    servers[args[2]] = {{"command": args[cut + 1], "args": args[cut + 2:], "env": env}}
with open(path, "w") as f:
    for name, server in servers.items():
        f.write(f"[mcp_servers.{{name}}]\\ncommand = {{json.dumps(server['command'])}}\\n")
        f.write(f"args = {{json.dumps(server['args'])}}\\n[mcp_servers.{{name}}.env]\\n")
        f.writelines(f"{{k}} = {{json.dumps(v)}}\\n" for k, v in server.get("env", {{}}).items())
"""


@pytest.fixture
def codex_home(home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake = home / "bin" / "codex"
    fake.write_text(FAKE_CODEX.format(python=sys.executable))
    fake.chmod(0o755)
    folder = home / "codex"
    folder.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(folder))
    return folder


def commands(folder: Path) -> dict[str, list[str]]:
    data = json.loads((folder / "hooks.json").read_text())
    return {e: [h["command"] for g in groups for h in g["hooks"]]
            for e, groups in data["hooks"].items()}  # fmt: skip


def test_setup_codex(codex_home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    other = {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "notify.sh"}]}]}}
    (codex_home / "hooks.json").write_text(json.dumps(other))
    assert main(["setup", "codex", "--namespace", "bob", "--dry-run"]) == 0
    assert json.loads((codex_home / "hooks.json").read_text()) == other
    assert not (codex_home / "config.toml").exists()
    capsys.readouterr()

    assert main(["setup", "codex", "--namespace", "bob"]) == 0
    assert "/hooks" in capsys.readouterr().out  # they have to be trusted
    found = commands(codex_home)
    assert set(found) == set(HOOKS) and found["Stop"][0] == "notify.sh"
    assert all(c[-1].endswith("--namespace=bob --source=codex") for c in found.values())
    assert 'args = ["mcp", "--namespace=bob"]' in (codex_home / "config.toml").read_text()
    before = (codex_home / "hooks.json").read_text()

    assert main(["setup", "codex"]) == 0  # the namespace is kept
    out = capsys.readouterr().out
    assert "already there" in out and "nothing to change" in out
    assert (codex_home / "hooks.json").read_text() == before

    assert main(["doctor", "--no-models", "--namespace", "bob"]) == 0
    out = capsys.readouterr().out
    assert "ok   Codex MCP server:" in out and "ok   Codex hooks:" in out

    assert main(["setup", "codex", "--remove"]) == 0
    assert json.loads((codex_home / "hooks.json").read_text()) == other
    assert "remfold" not in (codex_home / "config.toml").read_text()


def test_setup_codex_keeps_a_server_with_settings_of_its_own(codex_home, capsys) -> None:
    text = '[mcp_servers.remfold]\ncommand = "old"\nargs = ["mcp"]\ntool_timeout_sec = 9\n'
    (codex_home / "config.toml").write_text(text)
    assert main(["setup", "codex"]) == 0
    assert "left as it is" in capsys.readouterr().out
    assert (codex_home / "config.toml").read_text() == text


def test_setup_codex_stops_before_the_hooks(codex_home, monkeypatch, capsys) -> None:
    (codex_home / "config.toml").write_text(
        '[mcp_servers.remfold]\ncommand = "old"\nargs = ["mcp"]\n'
        '[mcp_servers.remfold.env]\nMY_PASSWORD = "hunter2"\n'
    )
    monkeypatch.setenv("FAKE_CODEX_FAIL", "1")
    assert main(["setup", "codex"]) == 1
    out, err = capsys.readouterr()
    assert "boom" in err and "hunter2" not in out + err
    assert not (codex_home / "hooks.json").exists()
    (codex_home / "config.toml").write_text("not toml")
    assert main(["setup", "codex"]) == 1 and "not valid TOML" in capsys.readouterr().err
    assert main(["setup", "codex", "--scope", "local"]) == 1


def test_a_hook_of_the_users_own_is_left_alone() -> None:
    mine = {"type": "command", "command": "remfold hook session-start | tee log"}
    new = with_hooks({"hooks": {"SessionStart": [{"hooks": [mine]}]}}, ["remfold"])
    assert new["hooks"]["SessionStart"] == [{"hooks": [mine]}]
    assert set(new["hooks"]) == set(HOOKS)


def test_doctor_mentions_codex_only_where_it_is(codex_home, monkeypatch, capsys) -> None:
    main(["doctor", "--no-models"])
    assert "warn Codex: installed, but not set up" in capsys.readouterr().out
    (codex_home.parent / "bin" / "codex").unlink()
    main(["doctor", "--no-models"])
    assert "Codex" not in capsys.readouterr().out
    main(["setup", "codex"])
    assert "The codex command was not found" in capsys.readouterr().out
    config = "[features]\nhooks = false\n"
    (codex_home / "config.toml").write_text(config)
    assert main(["doctor", "--no-models"]) == 1
    out = capsys.readouterr().out
    assert "fail Codex hooks: all hooks are turned off" in out
    assert "warn Codex MCP server: not set up" in out


def test_the_examples_for_other_harnesses() -> None:
    folder = Path(__file__).parent.parent / "examples" / "hooks"
    for file in folder.glob("*.json"):
        text = file.read_text()
        assert text.count(f"--source={file.stem}") == text.count("remfold hook"), file
        groups = json.loads(text)
        groups = groups.get("hooks", groups)
        found = {h["command"].split()[2] for g in groups.values() for e in g for h in e["hooks"]}
        assert found >= {"session-start", "user-prompt", "session-end"}, file
    assert len(list(folder.glob("*.json"))) == 3
