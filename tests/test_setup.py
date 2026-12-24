"""`remfold setup claude-code` and `remfold doctor`, in a made-up home folder
with a stand-in for the `claude` command."""

import ast
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from remfold import doctor, setup_claude
from remfold.cli import build_parser, main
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
if args[1] == "add" and (fail := os.environ.get("FAKE_CLAUDE_FAIL")):
    if fail == "hang":
        import time
        time.sleep(30)
    sys.exit("boom: " + " ".join(args))
if args[1] == "remove":
    del servers[args[4]]
elif args[1] == "add-json":
    if os.environ.get("FAKE_CLAUDE_FAIL") == "all":
        sys.exit("no")
    servers[args[4]] = json.loads(args[5])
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
            "SessionEnd": [
                {"matcher": "x", "hooks": [other, mine, other]},
                {"hooks": [mine, mine]},
            ],
        },
    }
    new = merge_hooks(old, ["/opt/my tools/remfold"], "bob")
    end = {**mine, "command": "'/opt/my tools/remfold' hook session-end --namespace=bob"}
    assert new["model"] == "opus" and new["hooks"]["Stop"] == old["hooks"]["Stop"]
    # Ours keep their place and timeout, one for each matcher.
    assert new["hooks"]["SessionEnd"] == [
        {"matcher": "x", "hooks": [other, end, other]},
        {"hooks": [end]},
    ]
    assert merge_hooks(new, ["/opt/my tools/remfold"], "bob") == new
    without = merge_hooks(new, None)
    assert without["hooks"] == {
        "Stop": [{"hooks": [other]}],
        "SessionEnd": [{"matcher": "x", "hooks": [other, other]}],
    }


@pytest.mark.parametrize(
    ("command", "plain"),
    [
        ("remfold hook session-end", True),
        ("'/opt/my tools/remfold' hook session-end --namespace 'it'\"'\"'s $HOME'", True),
        ("uvx remfold@latest hook session-end --namespace=x", True),
        ("uv --directory /clone run remfold hook session-end", True),
        ("/usr/bin/python3 -m remfold.cli hook session-end", True),
        # The user's own, around ours.
        ("remfold hook session-end; ~/bin/backup-notes.sh", False),
        ("cd /tmp && remfold hook session-end", False),
        ("remfold hook session-end 2>>/tmp/log", False),
        ("REMFOLD_NAMESPACE=x remfold hook session-end", False),
        ("$HOME/bin/remfold hook session-end", False),
        ("~/bin/remfold hook session-end", False),
        ("timeout 5 remfold hook session-end", False),
        ("remfold hook session-end --verbose", False),
    ],
)
def test_only_plain_calls_are_replaced(command: str, plain: bool) -> None:
    hook = {"type": "command", "command": command}
    assert setup_claude.hook_call(hook) and setup_claude.is_our_hook(hook) is plain
    old = {"hooks": {"SessionEnd": [{"hooks": [hook]}]}}
    new = merge_hooks(old, ["/new/remfold"])
    [group] = new["hooks"]["SessionEnd"]  # and none is added next to it
    expected = "/new/remfold hook session-end" if plain else command
    assert [h["command"] for h in group["hooks"]] == [expected]
    assert merge_hooks(old, None) == ({} if plain else old)


@pytest.mark.parametrize(
    "command",
    [
        "/home/me/remfold-plugins/audit-hook session-end --upload",
        "echo 'remfold: no hook session-end today' >> log",
        "remfold dream",
        "my-remfold-wrapper hook session-end",
        "remfold hook 'session-end",
    ],
)
def test_commands_that_only_mention_remfold(command: str) -> None:
    group = {"hooks": [{"type": "command", "command": command}]}
    assert setup_claude.hook_call(group["hooks"][0]) is None
    new = merge_hooks({"hooks": {"SessionEnd": [group]}}, ["remfold"])
    assert new["hooks"]["SessionEnd"][0] == group and len(new["hooks"]["SessionEnd"]) == 2


@pytest.mark.parametrize("namespace", ["-x", "it's $HOME", 'a "b" `c`', "x y"])
def test_any_namespace_reaches_the_hook(namespace: str) -> None:
    show = [sys.executable, "-c", "import sys; print(sys.argv[1:])"]
    hook = merge_hooks({}, show, namespace)["hooks"]["SessionEnd"][0]["hooks"][0]
    done = subprocess.run(["sh", "-c", hook["command"]], capture_output=True, text=True)
    args = ast.literal_eval(done.stdout)
    assert build_parser().parse_args(args).namespace == namespace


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
    assert now["args"] == ["mcp", "--namespace=bob"]
    assert now["env"] == {"REMFOLD_DREAM_MODEL": "m/x", "OTHER": "1"}
    assert "hook session-end --namespace=bob" in hooks_file(home).read_text()
    assert "REMFOLD_DREAM_MODEL=m/x" in user_env_file().read_text()
    text = hooks_file(home).read_text()
    assert main(["setup", "claude-code"]) == 0  # stable
    assert server(home) == now and hooks_file(home).read_text() == text


def test_local_scope_is_for_this_folder_only(home: Path) -> None:
    assert main(["setup", "claude-code", "--scope", "local", "--namespace", "work"]) == 0
    assert not hooks_file(home).exists()
    assert "--namespace=work" in Path(".claude/settings.local.json").read_text()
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
    assert "Run this yourself:\n  claude mcp add --scope user remfold -- " in out
    assert "MCP server: added" not in out and hooks_file(home).exists()


def old_server(home: Path, **server: object) -> dict:
    """An MCP server that was added by hand."""
    old = {"command": "uvx", "args": ["remfold", "mcp"], **server}
    (home / "claude/.claude.json").write_text(json.dumps({"mcpServers": {"remfold": old}}))
    return old


SECRETS = {"PGPASSWORD": "p w4", "OPENAI_API_KEY": "it's4", "REMFOLD_DREAM_MODEL": "m/x"}


@pytest.mark.parametrize("fail", ["fail", "hang", "all"])
def test_a_failed_add_puts_the_old_server_back(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fail: str
) -> None:
    old = old_server(home, env=SECRETS)
    monkeypatch.setenv("FAKE_CLAUDE_FAIL", fail)
    monkeypatch.setattr(setup_claude, "CLAUDE_TIMEOUT", 1 if fail == "hang" else 20)
    assert main(["setup", "claude-code"]) == 1
    shown = "".join(capsys.readouterr())
    assert "p w4" not in shown and "s4" not in shown and "OPENAI_API_KEY=..." in shown
    assert "did not end" in shown if fail == "hang" else "boom" in shown
    kept = home / "claude/remfold-server.json"
    if fail == "all":
        assert "GONE" in shown and json.loads(kept.read_text()) == old
        assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    else:
        assert "is back as it was" in shown and server(home) == old and not kept.exists()
    assert not hooks_file(home).exists()


def test_no_secret_is_shown(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old_server(home, env=SECRETS)
    (home / "bin/claude").unlink()
    for options in (["--dry-run"], []):
        assert main(["setup", "claude-code", *options]) == 0
        shown = "".join(capsys.readouterr())
        assert "p w4" not in shown and "s4" not in shown and "PGPASSWORD=..." in shown


def test_the_first_backup_is_kept(home: Path) -> None:
    hooks_file(home).write_text('{"model": "opus"}')
    for options in ([], ["--namespace", "x"], ["--namespace", "y"], ["--remove"]):
        assert main(["setup", "claude-code", *options]) == 0
    assert hooks_file(home).with_name("settings.json.remfold-backup").read_text() == (
        '{"model": "opus"}'
    )
    assert json.loads(hooks_file(home).read_text()) == {"model": "opus"}


def test_the_server_s_own_settings_hold_for_the_hooks_and_tables(
    home: Path, monkeypatch: pytest.MonkeyPatch, db_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    old_server(
        home, args=["remfold", "mcp", "--namespace=bob"], env={"REMFOLD_DATABASE_URL": db_url}
    )
    monkeypatch.setenv("REMFOLD_DATABASE_URL", "postgresql://me:hunter2@127.0.0.1:1/other")
    get_settings.cache_clear()
    assert main(["setup", "claude-code"]) == 0  # not with the one that is down
    out = capsys.readouterr().out
    assert "Claude Code has another value for REMFOLD_DATABASE_URL" in out and "hunter2" not in out
    assert db_url in user_env_file().read_text()
    assert server(home)["args"] == ["mcp", "--namespace=bob"]
    assert "hook session-end --namespace=bob" in hooks_file(home).read_text()

    user_env_file().write_text("REMFOLD_DATABASE_URL=postgresql://127.0.0.1:1/third\n")
    get_settings.cache_clear()
    assert main(["setup", "claude-code"]) == 1
    assert "added with another REMFOLD_DATABASE_URL" in capsys.readouterr().err


def test_the_namespace_of_the_hooks_is_kept(home: Path) -> None:
    hooks_file(home).write_text(json.dumps(merge_hooks({}, ["remfold"], "bob")))
    assert main(["setup", "claude-code"]) == 0
    assert server(home)["args"] == ["mcp", "--namespace=bob"]


def test_both_scopes_at_once_are_pointed_out(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "claude-code", "--namespace", "a"]) == 0
    assert "runs both" not in capsys.readouterr().out
    assert main(["setup", "claude-code", "--namespace", "b", "--scope", "local"]) == 0
    assert "runs both" in capsys.readouterr().out


def test_an_http_server_is_left_alone(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old = {"type": "http", "url": "http://127.0.0.1:1/mcp"}
    (home / "claude/.claude.json").write_text(json.dumps({"mcpServers": {"remfold": old}}))
    assert main(["setup", "claude-code"]) == 0
    assert server(home) == old and "left as it is" in capsys.readouterr().out
    assert main(["doctor", "--no-models"]) == 1  # nothing listens there
    assert "fail Claude Code MCP server: http://127.0.0.1:1/mcp" in capsys.readouterr().out


def test_local_scope_below_the_root_of_a_repository(home: Path) -> None:
    """Claude Code keeps the server under the root, wherever it was added."""
    root = Path.cwd()
    (root / ".git").mkdir()
    old = {"command": "x", "args": ["mcp"], "env": {}}
    data = {"projects": {str(root): {"mcpServers": {"remfold": old}}}}
    (home / "claude/.claude.json").write_text(json.dumps(data))
    (root / "sub").mkdir()
    os.chdir(root / "sub")
    assert setup_claude.registered_server("local") == old
    (root / "sub" / ".git").write_text(f"gitdir: {root}/.git/worktrees/sub\n")
    assert setup_claude.registered_server("local") == old
    assert setup_claude.registered_server("user") is None


def test_changes_made_meanwhile_are_kept(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hooks_file(home).write_text('{"permissions": {"allow": []}}')
    run = setup_claude._claude

    def slow(program: str, args: list[str]) -> None:
        run(program, args)
        hooks_file(home).write_text('{"permissions": {"allow": ["Bash(ls)"]}}')

    monkeypatch.setattr(setup_claude, "_claude", slow)
    assert main(["setup", "claude-code"]) == 0
    now = json.loads(hooks_file(home).read_text())
    assert now["permissions"] == {"allow": ["Bash(ls)"]} and "SessionEnd" in now["hooks"]


@pytest.mark.parametrize(
    "text",
    [
        '{"a": "\\ud83d"}',
        '{"a": 1e400}',
        '{"a": 0.12345678901234567890123}',
        '{"a": 1, "a": 2}',
        '{"a": ' + "[" * 100_000 + "]" * 100_000 + "}",
        "\xff\xfe{\x00}\x00",
    ],
)
def test_settings_that_would_not_survive_are_refused(home: Path, text: str) -> None:
    hooks_file(home).write_bytes(before := text.encode("latin-1"))
    for option in ([], ["--remove"]):
        assert main(["setup", "claude-code", *option]) == 1
        assert hooks_file(home).read_bytes() == before
        assert not (home / "claude/.claude.json").exists() and not user_env_file().exists()


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs file rights")
def test_a_folder_that_cannot_be_written(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = home / "dotfiles"
    folder.mkdir()
    (folder / "s.json").write_text("{}")
    hooks_file(home).symlink_to(folder / "s.json")
    folder.chmod(0o500)
    try:
        assert main(["setup", "claude-code"]) == 1
        assert "cannot write" in capsys.readouterr().err
        assert not (home / "claude/.claude.json").exists()
    finally:
        folder.chmod(0o700)
    (folder / "s.json").chmod(0o444)  # the file alone does not matter: it is replaced
    for option in ([], ["--namespace=x"], ["--remove"]):
        assert main(["setup", "claude-code", *option]) == 0


def test_a_password_with_a_variable_in_it(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("remfold.core.migrate.migrate", lambda url, dim: [])
    monkeypatch.setenv("REMFOLD_DATABASE_URL", "postgresql://u:p${x}w@h/db")
    get_settings.cache_clear()
    assert main(["setup", "claude-code"]) == 0
    monkeypatch.delenv("REMFOLD_DATABASE_URL")
    get_settings.cache_clear()
    from psycopg.conninfo import conninfo_to_dict

    assert conninfo_to_dict(get_settings().database_url)["password"] == "p${x}w"
    assert main(["setup", "claude-code"]) == 0
    user_env_file().unlink()
    capsys.readouterr()
    monkeypatch.setenv("REMFOLD_DATABASE_URL", "host=h password=p${x}w dbname=d")
    get_settings.cache_clear()
    assert main(["setup", "claude-code"]) == 1
    assert "can't hold" in (err := capsys.readouterr().err) and "p${x}w" not in err


@pytest.mark.parametrize("url", ["postgresql//u:hunter2@h/db", "postgresql://u:hunter2%er@h/db"])
def test_a_url_that_is_not_valid(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], url: str
) -> None:
    monkeypatch.setenv("REMFOLD_DATABASE_URL", url)
    get_settings.cache_clear()
    commands = ["setup claude-code", "setup claude-code --dry-run", "init", "doctor --no-models"]
    for command in commands:
        assert main(command.split()) == 1
        shown = "".join(capsys.readouterr())
        assert "not a valid connection string" in shown and "hunter2" not in shown


def test_the_settings_file_is_replaced_in_one_step(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_env_file().parent.mkdir(parents=True)
    user_env_file().write_text("OPENAI_API_KEY=k")
    user_env_file().chmod(0o644)
    replace = os.replace

    def check(tmp: str, path: Path) -> None:
        assert stat.S_IMODE(os.stat(tmp).st_mode) == 0o600 or "settings.json" in str(path)
        replace(tmp, path)

    monkeypatch.setattr(os, "replace", check)
    assert main(["setup", "claude-code"]) == 0
    text = user_env_file().read_text()
    assert text.startswith("OPENAI_API_KEY=k\nREMFOLD_") and "DATABASE_URL" in text
    assert stat.S_IMODE(user_env_file().stat().st_mode) == 0o600


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs file rights")
def test_a_home_folder_that_cannot_be_read(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    user_env_file().parent.mkdir(parents=True)
    user_env_file().write_text("REMFOLD_NAMESPACE=x\n")
    user_env_file().chmod(0)
    get_settings.cache_clear()
    assert get_settings().namespace == "default"
    assert main(["doctor", "--no-models"]) == 1
    assert "can't be read, so it is ignored" in capsys.readouterr().out
    user_env_file().parent.chmod(0)
    try:
        get_settings.cache_clear()
        assert get_settings().namespace == "default"
    finally:
        user_env_file().parent.chmod(0o700)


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


def test_doctor_checks_recall(
    home: Path, models: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "claude-code"]) == 0
    monkeypatch.setenv("REMFOLD_EMBEDDING_MODEL", "voyage/voyage-9")
    get_settings.cache_clear()
    main(["doctor", "--no-models"])
    assert (
        "warn Claude Code recall: no lines of memory files or messages are recalled"
        in capsys.readouterr().out
    )
    # Hooks from before there was recall.
    settings = json.loads(hooks_file(home).read_text())
    del settings["hooks"]["UserPromptSubmit"]
    hooks_file(home).write_text(json.dumps(settings))
    main(["doctor", "--no-models"])
    out = capsys.readouterr().out
    assert "no UserPromptSubmit hook, so prompts are not given" in out and "recall:" not in out
    assert main(["setup", "claude-code"]) == 0
    assert "UserPromptSubmit" in json.loads(hooks_file(home).read_text())["hooks"]


def test_setup_turns_automatic_dreaming_on(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("REMFOLD_DREAM_MODEL", "mistral/m")
    assert main(["setup", "claude-code", "--dry-run"]) == 0
    assert "REMFOLD_AUTO_DREAM" in capsys.readouterr().out and not user_env_file().exists()
    assert main(["setup", "claude-code"]) == 0
    out = capsys.readouterr().out
    assert "are sent to mistral/m" in out and "every 6 hours" in out
    assert "REMFOLD_AUTO_DREAM=true" in user_env_file().read_text()
    # What was chosen stays, whatever is set now.
    text = user_env_file().read_text().replace("AUTO_DREAM=true", "AUTO_DREAM=false")
    user_env_file().write_text(text)
    get_settings.cache_clear()
    assert main(["setup", "claude-code"]) == 0
    assert user_env_file().read_text() == text
    assert "Dreaming: only when you run" in capsys.readouterr().out


def test_setup_without_automatic_dreaming(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REMFOLD_AUTO_DREAM", "false")
    assert main(["setup", "claude-code"]) == 0
    assert "REMFOLD_AUTO_DREAM=false" in user_env_file().read_text()


def test_doctor_says_how_to_dream(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import psycopg

    assert main(["setup", "claude-code"]) == 0
    with psycopg.connect(os.environ["REMFOLD_DATABASE_URL"], autocommit=True) as conn:
        conn.execute("INSERT INTO episodes (namespace, ended_at) VALUES ('default', now())")
    for on, fix in (("true", "The hooks should have started one"), ("false", "has the hooks do")):
        monkeypatch.setenv("REMFOLD_AUTO_DREAM", on)
        get_settings.cache_clear()
        capsys.readouterr()
        main(["doctor", "--no-models"])
        assert fix in capsys.readouterr().out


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


def doctor_says(capsys: pytest.CaptureFixture[str], *options: str) -> tuple[int, str]:
    capsys.readouterr()
    code = main(["doctor", "--no-models", *options])
    return code, capsys.readouterr().out


def test_doctor_compares_the_server_with_the_hooks(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "claude-code", "--namespace", "bob"]) == 0
    code, out = doctor_says(capsys)
    assert code == 0 and "warn Claude Code memory: Claude Code uses namespace bob" in out
    assert "warn Claude Code memory" not in doctor_says(capsys, "--namespace", "bob")[1]

    hooks = hooks_file(home).read_text()
    hooks_file(home).write_text(hooks.replace("=bob", "=carol"))
    code, out = doctor_says(capsys)
    assert code == 1 and "fail Claude Code memory: not the same one" in out
    hooks_file(home).write_text(hooks)
    data = json.loads((home / "claude/.claude.json").read_text())
    data["mcpServers"]["remfold"]["env"] = {"REMFOLD_DATABASE_URL": "postgresql://u:pw9@h/dead"}
    (home / "claude/.claude.json").write_text(json.dumps(data))
    code, out = doctor_says(capsys)
    assert code == 1 and "dead on h:5432" in out and "pw9" not in out


def test_doctor_when_hooks_are_turned_off(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["setup", "claude-code"]) == 0
    settings = json.loads(hooks_file(home).read_text()) | {"disableAllHooks": True}
    hooks_file(home).write_text(json.dumps(settings))
    code, out = doctor_says(capsys)
    assert code == 1 and "all hooks are turned off" in out


def test_doctor_runs_hooks_written_by_hand(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["setup", "claude-code"]) == 0
    [script] = launch_command()
    monkeypatch.setenv("HOME", str(Path(script).parent))
    good = hooks_file(home).read_text()
    for start in ("$HOME/remfold", "~/remfold", f"REMFOLD_X=1 {script}", f"{script} "):
        hooks_file(home).write_text(good.replace(script, start))
        code, out = doctor_says(capsys)
        assert code == 0 and "ok   Claude Code hooks" in out, start
    # What else is in a command is never run.
    (home / "x").mkdir()
    hooks_file(home).write_text(good.replace(script, f"rmdir {home}/x; {script}"))
    code, out = doctor_says(capsys)
    assert code == 0 and "warn Claude Code hooks: not checked" in out and (home / "x").exists()


@pytest.mark.parametrize(
    "server",
    ["x", {"command": 5}, {"command": ["a"]}, {"command": "x", "args": 5}, {}, {"command": ""}],
)
def test_doctor_survives_an_odd_server(
    home: Path, capsys: pytest.CaptureFixture[str], server: object
) -> None:
    Path(".mcp.json").write_text(json.dumps({"mcpServers": {"remfold": server}}))
    (home / "claude/.claude.json").write_text(json.dumps({"mcpServers": {"remfold": server}}))
    _, out = doctor_says(capsys)
    assert "Claude Code MCP server" in out and "warning(s)" in out


@pytest.mark.parametrize(
    "text",
    ["\xff\xfe{", "[" * 100_000, '{"hooks": 5}', '{"hooks": {"SessionEnd": [5, {"hooks": 5}]}}',
     '{"hooks": {"SessionEnd": [{"hooks": [{"command": ["x"]}, {"command": "remfold \'"}]}]}}'],
)  # fmt: skip
def test_doctor_survives_odd_settings(
    home: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    hooks_file(home).write_bytes(text.encode("latin-1"))
    assert "failure(s)" in doctor_says(capsys)[1]
    hooks_file(home).unlink()
    hooks_file(home).mkdir()
    assert "cannot read" in doctor_says(capsys)[1]


@pytest.mark.parametrize(
    "damage",
    [
        "DROP TABLE dream_runs CASCADE",
        "DROP TABLE steps CASCADE",
        "DROP TABLE remfold_meta",
        "DELETE FROM remfold_meta",
        "UPDATE remfold_meta SET value = 'many'",
        "DROP EXTENSION vector CASCADE",
        "ALTER TABLE episodes DROP COLUMN dreamed_at CASCADE",
    ],
)
def test_doctor_survives_a_damaged_database(
    home: Path, capsys: pytest.CaptureFixture[str], db_url: str, damage: str
) -> None:
    import psycopg

    assert main(["init"]) == 0
    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute(damage)
    code, out = doctor_says(capsys)
    assert code == 1 and "fail" in out and "Claude Code MCP server" in out


def test_modules_agree_on_the_hook_names() -> None:
    assert all(
        setup_claude.is_our_hook({"command": f"uvx remfold hook {name}"})
        for name, _ in setup_claude.HOOKS.values()
    )
    assert not setup_claude.is_our_hook({"command": "remfold dream"})
    assert doctor.DB_TIMEOUT < 15
