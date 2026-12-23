"""`remfold setup codex`: connect Remfold to OpenAI's Codex CLI.

Like the setup for Claude Code, with which it shares the parts: tables,
settings, MCP server and hooks. The MCP server is added by Codex itself, and
the hooks go in hooks.json, so config.toml is only ever read here.
"""

import os
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

from remfold.setup_claude import (
    CLAUDE_TIMEOUT,
    SERVER,
    Hooks,
    SetupError,
    apply_settings,
    as_object,
    check_writable,
    hook_calls,
    is_our_hook,
    join_command,
    launch_command,
    merge_hooks,
    namespace_args,
    namespace_in,
    read_json,
    settings_to_save,
    update_hooks,
)

SOURCE = "codex"
# Codex gives the end of a session 3 seconds at most.
HOOKS: Hooks = {
    "SessionStart": ("session-start", 15),
    "UserPromptSubmit": ("user-prompt", 15),
    "Stop": ("turn-end", 15),
    "SessionEnd": ("session-end", 3),
}
# Codex cuts what a hook adds at 2,500 tokens, unless told otherwise. The index
# of a large memory is longer.
CONTEXT_LIMIT = 10_000


def codex_dir() -> Path:
    base = os.environ.get("CODEX_HOME")
    return Path(base).expanduser() if base else Path.home() / ".codex"


def hooks_path() -> Path:
    return codex_dir() / "hooks.json"


def read_config() -> dict[str, Any]:
    path = codex_dir() / "config.toml"
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise SetupError(f"cannot read {path}: {exc.strerror}") from None
    except (ValueError, RecursionError) as exc:
        raise SetupError(f"{path} is not valid TOML: {exc}") from None


def registered_server(config: dict[str, Any]) -> dict[str, Any] | None:
    server = as_object(config.get("mcp_servers")).get(SERVER)
    return server if isinstance(server, dict) else None


def with_hooks(
    settings: dict[str, Any], command: list[str] | None, namespace: str | None = None
) -> dict[str, Any]:
    """Codex's hooks.json with Remfold's hooks, or without them if `command` is None."""
    new = merge_hooks(settings, command, namespace, events=HOOKS, source=SOURCE)
    groups = as_object(new.get("hooks")).get("SessionStart")
    for group in groups if isinstance(groups, list) else []:
        entries = as_object(group).get("hooks")
        for hook in entries if isinstance(entries, list) else []:
            if command and is_our_hook(hook):
                hook.setdefault("additionalContextLimit", CONTEXT_LIMIT)
    return new


def _codex(program: str, args: list[str], env: dict[str, str]) -> None:
    what = f"`codex {' '.join(args[:2])}`"
    try:
        done = subprocess.run(
            [program, *args],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=CLAUDE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise SetupError(f"{what} did not end in {CLAUDE_TIMEOUT} seconds") from None
    except OSError as exc:
        raise SetupError(f"{what} could not be run: {exc.strerror}") from None
    if done.returncode:
        problem = (done.stderr or done.stdout).strip()
        for value in filter(None, env.values()):  # may be passwords
            problem = problem.replace(value, "...")
        raise SetupError(f"{what} failed, and the hooks were not changed: {problem}")


def _set_server(old: dict[str, Any] | None, new: dict[str, Any], dry_run: bool) -> None:
    if old and "command" not in old and old.get("url"):
        print(f"MCP server: left as it is, at {old['url']}")
        return
    if old and all((old.get(k) or {}) == (new[k] or {}) for k in ("command", "args", "env")):
        print("MCP server: already there")
        return
    env: dict[str, str] = new["env"]
    tail = ["--", new["command"], *new["args"]]
    args = ["mcp", "add", SERVER, *(p for k, v in env.items() for p in ("--env", f"{k}={v}"))]
    shown = ["codex", "mcp", "add", SERVER, *(p for k in env for p in ("--env", f"{k}=...")), *tail]
    if old and set(old) - {"command", "args", "env"}:
        # Adding it again would drop these, such as which tools need approval.
        print("MCP server: left as it is, since it has settings of yours. It should run:")
        print(f"  {join_command(tail[1:])}")
        return
    program = shutil.which("codex")
    if dry_run or program is None:
        print("Would run:" if dry_run else "The codex command was not found. Run this yourself:")
        print(f"  {join_command(shown)}")
        return
    _codex(program, [*args, *tail], env)
    print(f"MCP server: {'updated' if old else 'added'}")


def setup(*, namespace: str | None = None, dry_run: bool = False) -> None:
    command = launch_command()
    config = read_config()
    server = registered_server(config)
    env = {str(k): str(v) for k, v in as_object((server or {}).get("env")).items()}
    args = (server or {}).get("args")
    path = hooks_path()
    old = read_json(path, to_write=True)
    ours = [c.namespace or c.env.get("REMFOLD_NAMESPACE") for c in hook_calls(old, HOOKS)]
    # The server and the hooks have to agree on whose memory it is.
    namespace = (
        namespace
        or namespace_in(args if isinstance(args, list) else [])
        or env.get("REMFOLD_NAMESPACE")
        or next(filter(None, ours), None)
    )
    if namespace:
        env.pop("REMFOLD_NAMESPACE", None)

    # Read and check everything before changing anything.
    def add(settings: dict[str, Any]) -> dict[str, Any]:
        return with_hooks(settings, command, namespace)

    if add(old) != old:
        check_writable(path)
    saved = settings_to_save(env, "Codex", "codex")
    if saved.new:
        check_writable(saved.path)
    apply_settings(saved, dry_run, "Codex", "codex")
    new = {
        "command": command[0],
        "args": [*command[1:], "mcp", *namespace_args(namespace)],
        "env": env,
    }
    _set_server(server, new, dry_run)
    update_hooks(path, add, "add", dry_run, HOOKS)
    if as_object(config.get("features")).get("hooks") is False:
        print("Note: hooks are turned off in Codex's config.toml ([features] hooks = false).")
    if dry_run:
        print("Nothing has changed.")
        return
    print("\nCodex skips new hooks, without a word, until you trust them:")
    print("  start codex, enter /hooks, and trust the four of Remfold.")
    print("Then `remfold doctor` checks the rest.")


def remove(*, namespace: str | None = None, dry_run: bool = False) -> None:
    """Take the MCP server and the hooks out again. The memory stays."""
    path = hooks_path()

    def take_out(settings: dict[str, Any]) -> dict[str, Any]:
        return with_hooks(settings, None)

    old = read_json(path, to_write=True)
    if take_out(old) != old:
        check_writable(path)
    if registered_server(read_config()) is None:
        print("MCP server: not there")
    else:
        command = ["mcp", "remove", SERVER]
        program = shutil.which("codex")
        if dry_run or program is None:
            print("Would run:" if dry_run else "The codex command was not found. Run this:")
            print(f"  {join_command(['codex', *command])}")
        else:
            _codex(program, command, {})
            print("MCP server: removed")
    update_hooks(path, take_out, "remove", dry_run, HOOKS)
    print("Nothing has changed." if dry_run else "The memory and its settings were kept.")
