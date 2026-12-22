"""`remfold setup claude-code` and `remfold doctor`, in a made-up home folder
with a stand-in for the `claude` command."""

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from remfold import doctor, setup_claude
from remfold.cli import main
from remfold.config import get_settings, user_env_file
from remfold.core.fakes import FakeChat, FakeEmbedder
from remfold.core.llm import LLMError
from remfold.setup_claude import SetupError, launch_command, merge_hooks
from tests.conftest import TEST_EMBEDDING_DIM as DIM

ROOT = Path(__file__).parent.parent
FAKE_CLAUDE = """#!{python}
import json, os, sys
path = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], ".claude.json")
data = json.load(open(path)) if os.path.exists(path) else {{}}
args = sys.argv[1:]
assert args[0] == "mcp" and args[2] == "--scope", args
if args[3] == "local":
    servers = data.setdefault("projects", {{}}).setdefault(os.getcwd(), {{}})
else:
    servers = data
servers = servers.setdefault("mcpServers", {{}})
if args[1] == "remove":
    del servers[args[4]]
else:
    cut = args.index("--")
    env = dict(a.split("=", 1) for a in args[5:cut] if a != "-e")
    if args[4] in servers:
        sys.exit("already exists")
    servers[args[4]] = dict(type="stdio", command=args[cut + 1], args=args[cut + 2:], env=env)
json.dump(data, open(path, "w"))
"""


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db_url: str) -> Path:
    """A home folder with a working database and `claude`, and a project to be in."""
    bin_dir, project = tmp_path / "bin", tmp_path / "project"
    for folder in (bin_dir, project, tmp_path / "claude"):
        folder.mkdir()
    fake = bin_dir / "claude"
    fake.write_text(FAKE_CLAUDE.format(python=sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/usr/bin:/bin")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("REMFOLD_DATABASE_URL", db_url)
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("REMFOLD_CACHE_DIR", "")
    monkeypatch.delenv("REMFOLD_NAMESPACE", raising=False)
    monkeypatch.chdir(project)
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def hooks_file(home: Path) -> Path:
    return home / "claude" / "settings.json"


def server(home: Path) -> dict:
    return json.loads((home / "claude" / ".claude.json").read_text())["mcpServers"]["remfold"]


# ---------------------------------------------------------------- merging hooks


def test_the_example_settings_are_what_setup_writes() -> None:
    example = json.loads((ROOT / "examples/claude_code/settings.json").read_text())
    assert merge_hooks({}, ["remfold"]) == example


def test_merging_keeps_everything_else() -> None:
    other = {"type": "command", "command": "notify.sh"}
    mine = {"type": "command", "command": "remfold hook session-end", "timeout": 99}
    old = {
        "model": "opus",
        "hooks": {
            "Stop": [{"hooks": [other]}],
            "SessionEnd": [{"matcher": "x", "hooks": [other, mine, other]}, {"hooks": [mine]}],
        },
    }
    new = merge_hooks(old, ["/opt/my tools/remfold"], "bob")
    end = {**mine, "command": "'/opt/my tools/remfold' hook session-end --namespace bob"}
    assert new["model"] == "opus" and new["hooks"]["Stop"] == old["hooks"]["Stop"]
    # Ours keeps its place and its timeout, and the duplicate is gone.
    assert new["hooks"]["SessionEnd"] == [{"matcher": "x", "hooks": [other, end, other]}]
    assert merge_hooks(new, ["/opt/my tools/remfold"], "bob") == new
    without = merge_hooks(new, None)
    assert without["hooks"] == {
        "Stop": [{"hooks": [other]}],
        "SessionEnd": [{"matcher": "x", "hooks": [other, other]}],
    }


@pytest.mark.parametrize("hooks", [[], "x", {"SessionEnd": {}}])
def test_unexpected_hooks_are_refused(hooks: object) -> None:
    with pytest.raises(SetupError):
        merge_hooks({"hooks": hooks}, ["remfold"])


def test_launch_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    [script] = launch_command()
    assert Path(script).is_absolute() and Path(script).stem == "remfold"
    uvx = tmp_path / "uvx"
    uvx.write_text("#!/bin/sh\n")
    uvx.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    for prefix in ("/home/me/.cache/uv/archive-v0/x1", "/c/uv/cache/environments-v2/x1"):
        monkeypatch.setattr(sys, "prefix", prefix)
        assert launch_command() == [str(uvx), "remfold"]


# ---------------------------------------------------------------- setup


def test_setup_then_again_then_remove(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    original = {"model": "opus", "hooks": {"Stop": [{"hooks": []}]}}
    hooks_file(home).write_text(json.dumps(original))

    assert main(["setup", "claude-code", "--dry-run"]) == 0
    assert "Nothing has changed" in capsys.readouterr().out
    assert json.loads(hooks_file(home).read_text()) == original
    assert not (home / "claude/.claude.json").exists() and not user_env_file().exists()

    assert main(["setup", "claude-code"]) == 0
    out = capsys.readouterr().out
    assert "applied" in out and "MCP server: added" in out
    [command] = launch_command()
    assert server(home)["command"] == command and server(home)["args"] == ["mcp"]
    text = hooks_file(home).read_text()
    end = json.loads(text)["hooks"]["SessionEnd"][0]["hooks"][0]
    assert end == {"type": "command", "command": f"{command} hook session-end", "timeout": 60}
    backup = hooks_file(home).with_name("settings.json.remfold-backup")
    assert json.loads(backup.read_text()) == original

    assert main(["setup", "claude-code"]) == 0
    out = capsys.readouterr().out
    assert "up to date" in out and "already there" in out and "nothing to change" in out
    assert hooks_file(home).read_text() == text

    assert main(["setup", "claude-code", "--remove"]) == 0
    assert json.loads(hooks_file(home).read_text()) == original
    assert "mcpServers" in (home / "claude/.claude.json").read_text()
    with pytest.raises(KeyError):
        server(home)
    assert main(["setup", "claude-code", "--remove"]) == 0
    assert "not there" in capsys.readouterr().out


def test_hooks_find_the_settings_from_any_folder(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], db_url: str
) -> None:
    monkeypatch.delenv("REMFOLD_DATABASE_URL")
    monkeypatch.delenv("REMFOLD_EMBEDDING_DIM")
    Path(".env").write_text(
        f"REMFOLD_DATABASE_URL='{db_url}'\nREMFOLD_EMBEDDING_DIM={DIM}\n"
        "REMFOLD_NAMESPACE=it's me\nREMFOLD_OLLAMA_THINK=true\nMISTRAL_API_KEY=k-1\n"
    )
    get_settings.cache_clear()
    assert main(["setup", "claude-code"]) == 0
    out = capsys.readouterr().out
    saved = user_env_file()
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    # Named, but neither copied nor shown.
    assert "MISTRAL_API_KEY" in out and "k-1" not in out + saved.read_text()

    elsewhere = home / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    get_settings.cache_clear()
    s = get_settings()
    assert (s.database_url, s.embedding_dim, s.namespace) == (db_url, DIM, "it's me")
    assert s.ollama_think is True

    # The folder's own .env and the environment win over it, and it is not overwritten.
    Path(".env").write_text("REMFOLD_NAMESPACE=here\n")
    get_settings.cache_clear()
    assert get_settings().namespace == "here"
    before = saved.read_text()
    assert main(["setup", "claude-code"]) == 0
    assert "another value for REMFOLD_NAMESPACE" in capsys.readouterr().out
    assert saved.read_text() == before


def test_api_keys_in_the_user_file_are_exported(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REMFOLD_TEST_API_KEY", "")
    user_env_file().parent.mkdir(parents=True)
    user_env_file().write_text("REMFOLD_TEST_API_KEY=user\n")
    get_settings.cache_clear()
    get_settings()
    assert os.environ["REMFOLD_TEST_API_KEY"] == "user"


def test_an_existing_server_keeps_its_namespace_and_settings(home: Path) -> None:
    """Set up by hand as the README said: the hooks must use the same memory."""
    old = {
        "command": "uvx",
        "args": ["remfold", "mcp"],
        "env": {"REMFOLD_NAMESPACE": "bob", "REMFOLD_DREAM_MODEL": "m/x", "OTHER": "1"},
    }
    (home / "claude/.claude.json").write_text(json.dumps({"mcpServers": {"remfold": old}}))
    assert main(["setup", "claude-code"]) == 0
    now = server(home)
    assert now["args"] == ["mcp", "--namespace", "bob"]
    assert now["env"] == {"REMFOLD_DREAM_MODEL": "m/x", "OTHER": "1"}
    assert "hook session-end --namespace bob" in hooks_file(home).read_text()
    assert "REMFOLD_DREAM_MODEL=m/x" in user_env_file().read_text()
    text = hooks_file(home).read_text()
    assert main(["setup", "claude-code"]) == 0  # stable
    assert server(home) == now and hooks_file(home).read_text() == text


def test_local_scope_is_for_this_folder_only(home: Path) -> None:
    assert main(["setup", "claude-code", "--scope", "local", "--namespace", "work"]) == 0
    assert not hooks_file(home).exists()
    assert "--namespace work" in Path(".claude/settings.local.json").read_text()
    data = json.loads((home / "claude/.claude.json").read_text())
    assert "mcpServers" not in data and list(data["projects"]) == [str(Path.cwd())]


def test_nothing_changes_when_something_is_wrong(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hooks_file(home).write_text("{not json")
    assert main(["setup", "claude-code"]) == 1
    assert "not valid JSON" in capsys.readouterr().err
    assert hooks_file(home).read_text() == "{not json"
    hooks_file(home).unlink()

    monkeypatch.setenv("REMFOLD_DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")
    get_settings.cache_clear()
    assert main(["setup", "claude-code"]) == 1
    assert "nothing was changed" in capsys.readouterr().err
    assert not hooks_file(home).exists() and not user_env_file().exists()
    assert not (home / "claude/.claude.json").exists()


def test_without_the_claude_command(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (home / "bin/claude").unlink()
    assert main(["setup", "claude-code"]) == 0
    out = capsys.readouterr().out
    assert "Run this yourself: claude mcp add --scope user remfold -- " in out
    assert "MCP server: added" not in out and hooks_file(home).exists()


def test_a_linked_settings_file_stays_a_link(home: Path) -> None:
    real = home / "dotfiles.json"
    real.write_text("{}")
    real.chmod(0o600)
    hooks_file(home).symlink_to(real)
    assert main(["setup", "claude-code"]) == 0
    assert hooks_file(home).is_symlink() and "SessionEnd" in real.read_text()
    assert stat.S_IMODE(real.stat().st_mode) == 0o600


# ---------------------------------------------------------------- doctor


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("remfold.core.llm.get_embedder", lambda s=None: FakeEmbedder(DIM))
    monkeypatch.setattr("remfold.core.llm.get_chat_model", lambda *a, **k: FakeChat(["OK"]))


def test_doctor_after_setup(home: Path, models: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "fail Tables: not created yet" in out and "remfold init" in out
    assert "warn Claude Code MCP server: not set up" in out

    assert main(["setup", "claude-code"]) == 0
    capsys.readouterr()
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "fail" not in out.replace("0 failure(s)", "")
    for label in ("Database", "Tables", "Embedding model", "Dream model", "Claude Code hooks"):
        assert f"ok   {label}:" in out
    assert "none logged" in out


def test_doctor_finds_what_is_broken(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Down(FakeEmbedder):
        async def embed(self, *a: object, **k: object) -> list[list[float]]:
            raise LLMError("no such model\nlong trace")

    monkeypatch.setattr("remfold.core.llm.get_embedder", lambda s=None: Down(DIM))
    monkeypatch.setattr("remfold.core.llm.get_chat_model", lambda *a, **k: FakeChat(["OK"]))
    assert main(["setup", "claude-code"]) == 0
    broken = json.loads(hooks_file(home).read_text())
    del broken["hooks"]["SessionEnd"]
    broken["hooks"]["SessionStart"][0]["hooks"][0]["command"] = "/gone/remfold hook session-start"
    hooks_file(home).write_text(json.dumps(broken))
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", "32")
    get_settings.cache_clear()
    capsys.readouterr()
    assert main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "no such model" in out and "long trace" not in out
    assert "fail Embedding size: the tables hold 64 numbers, the settings say 32" in out
    assert "no SessionEnd hook, so sessions are not logged" in out
    assert "/gone/remfold was not found" in out


def test_doctor_without_a_database(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("REMFOLD_DATABASE_URL", "postgresql://me:hunter2@127.0.0.1:1/none")
    get_settings.cache_clear()
    assert main(["doctor", "--no-models"]) == 1
    out = capsys.readouterr().out
    assert "fail Database:" in out and "docker compose" in out and "hunter2" not in out
    assert "model:" not in out


def test_doctor_says_when_dreams_are_overdue(
    home: Path, models: None, capsys: pytest.CaptureFixture[str]
) -> None:
    import psycopg

    assert main(["init"]) == 0
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        conn.execute("INSERT INTO episodes (namespace, ended_at) VALUES ('default', now())")
    main(["doctor"])
    assert "1 session(s) waiting, and there was none yet" in capsys.readouterr().out
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        conn.execute("INSERT INTO dream_runs (namespace, status) VALUES ('default', 'succeeded')")
        conn.execute(
            "INSERT INTO steps (episode_id, namespace, seq, role, content) "
            "SELECT id, namespace, 0, 'user', 'x' FROM episodes"
        )
    main(["doctor"])
    out = capsys.readouterr().out
    assert "ok   Dreams:" in out and "1 rows are waiting" in out
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO dream_runs (namespace, status, error, started_at) "
            "VALUES ('default', 'failed', 'model down', now() + interval '1s')"
        )
    main(["doctor"])
    assert "the last one failed: model down" in capsys.readouterr().out


def test_modules_agree_on_the_hook_names() -> None:
    assert all(
        setup_claude.is_our_hook({"command": f"uvx remfold hook {name}"})
        for name, _ in setup_claude.HOOKS.values()
    )
    assert not setup_claude.is_our_hook({"command": "remfold dream"})
    assert doctor.DB_TIMEOUT < 15
