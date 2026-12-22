"""`remfold setup claude-code`: connect Remfold to Claude Code in one command.

It creates the tables, saves the settings where the hooks can find them, adds
the MCP server and merges the two hooks into Claude Code's settings. It can be
run again: what is right already is left alone, and nothing that is not
Remfold's is changed.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from remfold.core.redact import SecretRedactor

Scope = Literal["user", "local"]
SERVER = "remfold"
# Seconds Claude Code waits for each hook. The end of a session logs all of it.
HOOKS = {"SessionStart": ("session-start", 15), "SessionEnd": ("session-end", 60)}
_OUR_HOOK = re.compile(r"remfold.*\bhook\s+session-(?:start|end)\b")


class SetupError(Exception):
    """Something the user has to sort out first; the message says what."""


# ---------------------------------------------------------------- Claude Code's files


def claude_dir() -> Path:
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    return Path(base).expanduser() if base else Path.home() / ".claude"


def settings_path(scope: Scope) -> Path:
    # Not .claude/settings.json: that one is shared with the project's other
    # users, and the command is a path on this machine.
    return (
        claude_dir() / "settings.json"
        if scope == "user"
        else Path.cwd() / ".claude" / "settings.local.json"
    )


def read_json(path: Path) -> dict[str, Any]:
    """A JSON object from a file; empty if there is no file."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        data = json.loads(text) if text.strip() else {}
    except ValueError as exc:
        raise SetupError(f"{path} is not valid JSON, so it was not touched: {exc}") from None
    if not isinstance(data, dict):
        raise SetupError(f"{path} does not hold a JSON object, so it was not touched")
    return data


def registered_server(scope: Scope) -> dict[str, Any] | None:
    """The `remfold` MCP server as Claude Code has it, read from its own file."""
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    config = read_json((Path(base).expanduser() if base else Path.home()) / ".claude.json")
    if scope == "local":
        config = (config.get("projects") or {}).get(str(Path.cwd())) or {}
    server = (config.get("mcpServers") or {}).get(SERVER)
    return server if isinstance(server, dict) else None


# ---------------------------------------------------------------- the command


def launch_command() -> list[str]:
    """How Claude Code should start this Remfold: by its full path, since a
    program started from a desktop has another PATH than a terminal."""
    bin_dir = Path(sys.executable).parent
    # uvx runs it from a cache that may be cleaned at any time.
    cached = re.search(r"[/\\]uv[/\\](?:cache[/\\])?(?:archive|environments)-v\d+[/\\]", sys.prefix)
    if cached and (uvx := shutil.which("uvx")):
        return [uvx, "remfold"]
    if script := shutil.which("remfold", path=str(bin_dir)):
        return [script]
    return [sys.executable, "-m", "remfold.cli"]


def join_command(command: list[str]) -> str:
    return subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)


# ---------------------------------------------------------------- hooks


def is_our_hook(hook: Any) -> bool:
    return isinstance(hook, dict) and bool(_OUR_HOOK.search(str(hook.get("command", ""))))


def merge_hooks(
    settings: dict[str, Any], command: list[str] | None, namespace: str | None = None
) -> dict[str, Any]:
    """Claude Code's `settings` with Remfold's hooks, run by `command`, or
    without them if it is None. The rest is as it was. A hook that is there
    already gets the new command in its place and keeps its other options."""
    settings = json.loads(json.dumps(settings))  # the caller compares with the original
    hooks = settings.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        raise SetupError("'hooks' in Claude Code's settings is not an object; not touching it")
    for event, (name, timeout) in HOOKS.items():
        groups = hooks.get(event, [])
        if not isinstance(groups, list):
            raise SetupError(f"'hooks.{event}' in Claude Code's settings is not a list")
        wanted: dict[str, Any] | None = None
        if command is not None:
            args = [*command, "hook", name, *(["--namespace", namespace] if namespace else [])]
            wanted = {"type": "command", "command": join_command(args), "timeout": timeout}
        kept_groups = []
        for group in groups:
            entries = group.get("hooks") if isinstance(group, dict) else None
            if not isinstance(entries, list) or not any(map(is_our_hook, entries)):
                kept_groups.append(group)
                continue
            kept = []
            for hook in entries:
                if not is_our_hook(hook):
                    kept.append(hook)
                elif wanted:  # the first of ours; any other is a duplicate
                    kept.append({**hook, "command": wanted["command"]})
                    wanted = None
            if kept:
                kept_groups.append({**group, "hooks": kept})
        if wanted:
            kept_groups.append({"hooks": [wanted]})
        if kept_groups:
            hooks[event] = kept_groups
        else:
            hooks.pop(event, None)
    if not hooks:
        del settings["hooks"]
    return settings


def write_json(path: Path, data: dict[str, Any]) -> Path | None:
    """Replace `path` in one step, keeping a copy of the old file. Returns the
    copy's path, or None if there was no file."""
    target = path.resolve()  # a settings file may be a link into a dotfiles folder
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if target.exists():
        backup = target.with_name(target.name + ".remfold-backup")
        shutil.copy2(target, backup)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".remfold-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        if backup:
            shutil.copymode(backup, tmp)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return backup


# ---------------------------------------------------------------- the settings file


def _env_value(value: str) -> str:
    if re.fullmatch(r"[\w./:@+-]*", value):
        return value
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


@dataclass(frozen=True)
class SavedSettings:
    path: Path
    new: dict[str, str]
    different: list[str]  # names that the file sets to another value; left alone
    api_keys: list[str]  # names of keys that only the .env file in this folder has


def settings_to_save(server: dict[str, Any] | None) -> SavedSettings:
    """The settings in use here that hooks started elsewhere would miss."""
    from dotenv import dotenv_values

    from remfold.config import Settings, get_settings, user_env_file

    current, defaults = get_settings(), Settings.model_construct()
    wanted = {}
    # What was set for the MCP server alone holds for the hooks as well.
    env = (server or {}).get("env")
    for name, value in (env if isinstance(env, dict) else {}).items():
        if name.startswith("REMFOLD_") and name != "REMFOLD_NAMESPACE":
            wanted[name] = str(value)
    for field in sorted(current.model_fields_set):
        value = getattr(current, field)
        if value != getattr(defaults, field):
            text = "" if value is None else str(value)
            wanted[f"REMFOLD_{field.upper()}"] = text.lower() if isinstance(value, bool) else text
    path = user_env_file()
    saved = dotenv_values(path) if path.is_file() else {}
    local = dotenv_values(".env") if Path(".env").is_file() else {}
    return SavedSettings(
        path,
        {k: v for k, v in wanted.items() if k not in saved},
        [k for k, v in wanted.items() if k in saved and saved[k] != v],
        [k for k, v in local.items() if k.endswith("_API_KEY") and v and k not in saved],
    )


def save_settings(saved: SavedSettings) -> None:
    saved.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    old = saved.path.read_text(encoding="utf-8") if saved.path.exists() else ""
    if old and not old.endswith("\n"):
        old += "\n"
    lines = "".join(f"{k}={_env_value(v)}\n" for k, v in saved.new.items())
    # It may hold the database password.
    fd = os.open(saved.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(old + lines)
    saved.path.chmod(0o600)


# ---------------------------------------------------------------- the commands


def _claude(args: list[str], dry_run: bool) -> bool:
    """Run `claude mcp ...`. Without Claude Code's CLI, print the command
    instead and return False."""
    program = shutil.which("claude")
    if dry_run or program is None:
        why = "Would run" if dry_run else "The claude command was not found. Run this yourself"
        shown = join_command(["claude", *args])
        print(f"{why}: {SecretRedactor().text(shown) if dry_run else shown}")
        return dry_run
    done = subprocess.run([program, *args], capture_output=True, text=True, timeout=60)
    if done.returncode:
        problem = (done.stderr or done.stdout).strip()
        raise SetupError(
            f"`claude {' '.join(args[:2])}` failed: {problem}\n"
            f"Run it yourself, then try again: {join_command(['claude', *args])}"
        )
    return True


def _update_hooks(
    path: Path, old: dict[str, Any], new: dict[str, Any], what: str, dry_run: bool
) -> None:
    if new == old:
        print(f"Hooks: nothing to change in {path}")
    elif dry_run:
        print(f"Would {what} the SessionStart and SessionEnd hooks in {path}")
    else:
        backup = write_json(path, new)
        copy = f" (the old file is {backup.name})" if backup else ""
        print(f"Hooks: {path} updated{copy}")


def _namespace_of(server: dict[str, Any] | None) -> str | None:
    """The `--namespace` the server is started with."""
    args = (server or {}).get("args")
    if isinstance(args, list) and "--namespace" in args[:-1]:
        return str(args[args.index("--namespace") + 1])
    return None


def setup(scope: Scope, *, namespace: str | None = None, dry_run: bool = False) -> None:
    from remfold.config import get_settings
    from remfold.core.migrate import migrate

    settings = get_settings()
    command = launch_command()
    server = registered_server(scope)
    env = (server or {}).get("env")
    env = {str(k): str(v) for k, v in env.items()} if isinstance(env, dict) else {}
    # The server and the hooks have to agree on whose memory it is.
    namespace = namespace or _namespace_of(server) or env.get("REMFOLD_NAMESPACE")
    if namespace:
        env.pop("REMFOLD_NAMESPACE", None)

    # Read and check everything before changing anything.
    path = settings_path(scope)
    old = read_json(path)
    new = merge_hooks(old, command, namespace)
    saved = settings_to_save(server)

    if dry_run:
        print("Would create or update the database tables")
    else:
        applied = migrate(settings.database_url, settings.embedding_dim)
        print(f"Database: {f'applied {len(applied)} migration(s)' if applied else 'up to date'}")

    if saved.new:
        print(f"{'Would save' if dry_run else 'Settings: saved'} in {saved.path}:")
        print("  " + ", ".join(saved.new))
        if not dry_run:
            save_settings(saved)
    if saved.different:
        print(f"Note: {saved.path} has another value for {', '.join(saved.different)}.")
        print("  Claude Code will use the one in that file; edit it if it is out of date.")
    if saved.api_keys:
        print(f"Note: {', '.join(saved.api_keys)} is only in this folder's .env, and not copied.")
        print(f"  Add it to {saved.path} if the embedding model or `remfold worker` needs it.")

    args = [*command[1:], "mcp", *(["--namespace", namespace] if namespace else [])]
    if server and (server.get("command"), server.get("args"), server.get("env") or {}) == (
        command[0],
        args,
        env,
    ):
        print("MCP server: already there")
    else:
        if server:
            _claude(["mcp", "remove", "--scope", scope, SERVER], dry_run)
        envs = [part for k, v in env.items() for part in ("-e", f"{k}={v}")]
        add = ["mcp", "add", "--scope", scope, SERVER, *envs, "--", command[0], *args]
        if _claude(add, dry_run) and not dry_run:
            print(f"MCP server: {'updated' if server else 'added'}")

    _update_hooks(path, old, new, "add", dry_run)
    if dry_run:
        print("Nothing has changed.")
    else:
        print("\nRestart Claude Code to use it. Next:")
        print("  remfold doctor      check that everything works")
        print("  remfold backfill    log your earlier Claude Code sessions")
        print("  remfold worker      keep this running to dream every few hours")


def remove(scope: Scope, *, namespace: str | None = None, dry_run: bool = False) -> None:
    """Take the MCP server and the hooks out again. The memory stays."""
    path = settings_path(scope)
    old = read_json(path)
    new = merge_hooks(old, None) if old else old
    if registered_server(scope) is None:
        print("MCP server: not there")
    elif _claude(["mcp", "remove", "--scope", scope, SERVER], dry_run) and not dry_run:
        print("MCP server: removed")
    _update_hooks(path, old, new, "remove", dry_run)
    print("Nothing has changed." if dry_run else "The memory and its settings were kept.")
