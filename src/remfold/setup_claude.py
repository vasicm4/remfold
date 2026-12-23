"""`remfold setup claude-code`: connect Remfold to Claude Code in one command.

It creates the tables, saves the settings where the hooks can find them, adds
the MCP server and merges the hooks into Claude Code's settings. It can be
run again: what is right already is left alone, and nothing that is not
Remfold's is changed.
"""

import io
import json
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from remfold.core.db import database_name

if TYPE_CHECKING:
    from remfold.config import Settings

Scope = Literal["user", "local"]
SERVER = "remfold"
# Seconds Claude Code waits for each hook. The end of a session logs all of it.
HOOKS = {
    "SessionStart": ("session-start", 15),
    "UserPromptSubmit": ("user-prompt", 15),
    "SessionEnd": ("session-end", 60),
}
Hooks = dict[str, tuple[str, int]]
EVENTS = frozenset({"session-start", "user-prompt", "turn-end", "session-end"})
CLAUDE_TIMEOUT = 60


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


def _exact_float(text: str) -> float:
    number = float(text)
    if not math.isfinite(number) or Decimal(repr(number)) != Decimal(text):
        raise ValueError(f"the number {text} can't be written back as it is")
    return number


def _exact_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("a name is there twice, and only one of them would be kept")
    return data


def read_json(path: Path, *, to_write: bool = False) -> dict[str, Any]:
    """A JSON object from a file; empty if there is no file. `to_write` refuses
    what would not be the same after it is written again."""
    exact: dict[str, Any] = (
        {"parse_float": _exact_float, "object_pairs_hook": _exact_object} if to_write else {}
    )
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text, **exact) if text.strip() else {}
        if to_write:
            _json_text(data).encode()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise SetupError(f"cannot read {path}: {exc.strerror}") from None
    except (ValueError, RecursionError) as exc:
        raise SetupError(f"{path} is not valid JSON, so it was not touched: {exc}") from None
    if not isinstance(data, dict):
        raise SetupError(f"{path} does not hold a JSON object, so it was not touched")
    return data


def _json_text(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def as_object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def registered_server(scope: Scope) -> dict[str, Any] | None:
    """The `remfold` MCP server as Claude Code has it, read from its own file."""
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    config = read_json((Path(base).expanduser() if base else Path.home()) / ".claude.json")
    places = [config]
    if scope == "local":
        # Kept under the root of the repository, if the folder is in one.
        projects = as_object(config.get("projects"))
        places = [as_object(projects.get(str(folder))) for folder in _project_folders()]
    for place in places:
        server = as_object(place.get("mcpServers")).get(SERVER)
        if isinstance(server, dict):
            return server
    return None


def _project_folders() -> list[Path]:
    here = Path.cwd()
    for folder in (here, *here.parents):
        git = folder / ".git"
        if git.is_dir():
            return list(dict.fromkeys((here, folder)))
        if git.is_file():  # a worktree: "gitdir: <repository>/.git/worktrees/<name>"
            link = git.read_text(errors="replace").removeprefix("gitdir:").strip()
            main = Path(link).parent.parent
            return list(
                dict.fromkeys((here, folder, *([main.parent] if main.name == ".git" else [])))
            )
    return [here]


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


@dataclass(frozen=True)
class HookCall:
    """A hook's command that calls `remfold hook <event>`."""

    command: str
    event: str
    launcher: list[str]  # what starts Remfold
    env: dict[str, str]  # variables set for it: `X=1 remfold hook ...`
    namespace: str | None
    alone: bool  # there is nothing else in the command
    plain: bool  # nor a variable, a ~ or a redirection: setup may replace it


_QUOTED = re.compile(r"'[^']*'|\"[^\"$`\\]*\"")
_REMFOLD = re.compile(r"remfold(?:\.exe|\.cli)?(?:\[[\w,-]+\])?(?:@[\w.]+)?", re.IGNORECASE)


def namespace_in(args: list[Any]) -> str | None:
    """The value of `--namespace` in a command's arguments, in either form."""
    for i, arg in enumerate(args):
        if arg == "--namespace" and i + 1 < len(args):
            return str(args[i + 1])
        if str(arg).startswith("--namespace="):
            return str(arg).partition("=")[2]
    return None


def namespace_args(namespace: str | None) -> list[str]:
    # As one word, or a name that starts with a dash would be taken for an option.
    return [f"--namespace={namespace}"] if namespace else []


def _is_launcher(command: list[str]) -> bool:
    if len(command) == 1:
        return True
    program = re.split(r"[/\\]", command[0])[-1].lower().removesuffix(".exe")
    return program in ("uv", "uvx") or (
        program.startswith("python") and command[1:] == ["-m", "remfold.cli"]
    )


def hook_call(hook: Any) -> HookCall | None:
    """How a hook of Claude Code calls Remfold, or None if it does not. That
    the command mentions Remfold is not enough: it may be the user's own."""
    command = hook.get("command") if isinstance(hook, dict) else None
    if not isinstance(command, str):
        return None
    lexer = shlex.shlex(
        command.replace("\\", "/") if os.name == "nt" else command,
        posix=True,
        punctuation_chars=True,
    )
    lexer.whitespace_split, lexer.commenters = True, ""
    try:
        words = list(lexer)
    except ValueError:  # a quote that is not closed
        return None
    for i in range(1, len(words) - 1):
        program = re.split(r"[/\\]", words[i - 1])[-1]
        if words[i] == "hook" and words[i + 1] in EVENTS and _REMFOLD.fullmatch(program):
            break
    else:
        return None
    start = max((n + 1 for n in range(i) if set(words[n]) <= set("();<>|&")), default=0)
    env = {}
    while (part := re.fullmatch(r"([A-Za-z_]\w*)=(.*)", words[start], re.DOTALL)) and start < i - 1:
        env[part[1]] = part[2]
        start += 1
    launcher, rest = words[start:i], words[i + 2 :]
    unquoted = _QUOTED.sub("", command)
    alone = not re.search(r"[();|&`\n]", re.sub(r"\d*>&?\d*", "", unquoted)) and _is_launcher(
        launcher
    )
    options = namespace_args(namespace_in(rest)), ["--namespace", namespace_in(rest)]
    own = [word for word in rest if not word.startswith("--source=")]
    plain = (
        alone and not env and not re.search(r"[<>$~*?]", unquoted) and (not own or own in options)
    )
    if os.name != "nt" and "\\" in unquoted:
        plain = False
    return HookCall(command, words[i + 1], launcher, env, namespace_in(rest), alone, plain)


def is_our_hook(hook: Any) -> bool:
    """Whether the hook is Remfold's and nothing else, so it can be replaced."""
    call = hook_call(hook)
    return call is not None and call.plain


def hook_calls(settings: dict[str, Any], hooks: Hooks = HOOKS) -> list[HookCall]:
    """Every call of Remfold in the hooks of a harness's settings."""
    calls = []
    for event, (name, _) in hooks.items():
        groups = as_object(settings.get("hooks")).get(event)
        for group in groups if isinstance(groups, list) else []:
            entries = as_object(group).get("hooks")
            found = map(hook_call, entries if isinstance(entries, list) else [])
            calls += [call for call in found if call and call.event == name]
    return calls


def merge_hooks(
    settings: dict[str, Any],
    command: list[str] | None,
    namespace: str | None = None,
    *,
    events: Hooks = HOOKS,
    source: str | None = None,
) -> dict[str, Any]:
    """A harness's `settings` with Remfold's hooks, run by `command`, or
    without them if it is None. The rest is as it was. A hook that is there
    already gets the new command in its place and keeps its other options. One
    that does more than call Remfold is the user's: it is left alone, and none
    is added next to it."""
    settings = json.loads(json.dumps(settings))  # the caller compares with the original
    hooks = settings.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        raise SetupError("'hooks' in the settings is not an object; not touching it")
    custom = {call.event for call in hook_calls(settings, events) if not call.plain}
    for event, (name, timeout) in events.items():
        groups = hooks.get(event, [])
        if not isinstance(groups, list):
            raise SetupError(f"'hooks.{event}' in the settings is not a list")
        wanted: dict[str, Any] | None = None
        if command is not None:
            args = [*command, "hook", name, *namespace_args(namespace)]
            args += [f"--source={source}"] if source else []
            wanted = {"type": "command", "command": join_command(args), "timeout": timeout}
        kept_groups = []
        done: set[str] = set()  # the matchers that have ours
        for group in groups:
            entries = group.get("hooks") if isinstance(group, dict) else None
            if not isinstance(entries, list) or not any(map(is_our_hook, entries)):
                kept_groups.append(group)
                continue
            kept = []
            matcher = str(group.get("matcher") or "*")
            for hook in entries:
                if not is_our_hook(hook):
                    kept.append(hook)
                elif wanted and matcher not in done:  # else it is there twice
                    kept.append({**hook, "command": wanted["command"]})
                    done.add(matcher)
            if kept:
                kept_groups.append({**group, "hooks": kept})
        if wanted and not done and name not in custom:
            kept_groups.append({"hooks": [wanted]})
        if kept_groups:
            hooks[event] = kept_groups
        else:
            hooks.pop(event, None)
    if not hooks:
        del settings["hooks"]
    return settings


def check_writable(path: Path) -> None:
    """Raise `SetupError` if `path` could not be replaced or created."""
    folder = path.resolve().parent
    while not folder.exists():
        folder = folder.parent
    if not folder.is_dir() or not os.access(folder, os.W_OK | os.X_OK):
        raise SetupError(f"cannot write {path}: no right to change {folder}")
    if path.is_dir():
        raise SetupError(f"cannot write {path}: it is a folder")


def replace_file(path: Path, text: str, mode: int) -> None:
    """Write `path` in one step, so that it never holds half of the text, or is
    open to others for a moment."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".remfold-")  # mode 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _back_up(path: Path) -> Path:
    """Copy `path` next to it. An earlier copy is never overwritten: the first
    is the only one from before Remfold."""
    content = path.read_bytes()
    number = 1
    while True:
        suffix = ".remfold-backup" + (f"-{number}" if number > 1 else "")
        backup = path.with_name(path.name + suffix)
        if not backup.exists():
            shutil.copy2(path, backup)
            return backup
        if backup.read_bytes() == content:
            return backup
        number += 1


def write_json(path: Path, data: dict[str, Any]) -> Path | None:
    """Replace `path` in one step, keeping a copy of the old file. Returns the
    copy's path, or None if there was no file."""
    target = path.resolve()  # a settings file may be a link into a dotfiles folder
    backup = _back_up(target) if target.exists() else None
    mode = stat.S_IMODE(target.stat().st_mode) if backup else 0o644
    replace_file(target, _json_text(data), mode)
    return backup


# ---------------------------------------------------------------- the settings file


def _env_value(value: str) -> str:
    if re.fullmatch(r"[\w./:@+-]*", value):
        return value
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


@dataclass(frozen=True)
class SavedSettings:
    path: Path
    text: str  # the file with the new settings added
    new: list[str]  # their names
    different: list[str]  # names that the file sets to another value; left alone
    api_keys: list[str]  # names of keys that only the .env file in this folder has
    in_use: "Settings"  # what the server and the hooks will run with


def _fields(values: dict[str, str | None]) -> dict[str, str]:
    """The REMFOLD_ variables among `values`, by the name of the setting."""
    from remfold.config import Settings

    names = {k.upper().removeprefix("REMFOLD_").lower(): v for k, v in values.items()
             if k.upper().startswith("REMFOLD_")}  # fmt: skip
    return {k: v for k, v in names.items() if v is not None and k in Settings.model_fields}


def settings_to_save(
    env: dict[str, str], client: str = "Claude Code", program: str = "claude"
) -> SavedSettings:
    """The settings in use here that hooks started elsewhere would miss. `env`
    is what is set for the MCP server alone: it has to hold for the hooks too."""
    from dotenv import dotenv_values

    from remfold.config import Settings, get_settings, readable, user_env_file

    current, defaults = get_settings(), Settings.model_construct()
    path = user_env_file()
    if path.exists() and not readable(path):
        raise SetupError(f"cannot read {path}")
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    saved_values = dotenv_values(stream=io.StringIO(text))
    local = dotenv_values(".env") if readable(Path(".env")) else {}
    saved, server = _fields(saved_values), _fields(env)
    server.pop("namespace", None)  # given to both on the command line

    # Compared as settings, since '3' and '3.0' are the same number of hours.
    in_file = Settings(_env_file=None, **saved)
    for_server = Settings(_env_file=None, **server)
    clash = [k for k in server if k in saved and getattr(in_file, k) != getattr(for_server, k)]
    if clash:
        names = ", ".join(f"REMFOLD_{k.upper()}" for k in clash)
        raise SetupError(
            f"{client}'s MCP server was added with another {names} than {path} has, which the "
            f"hooks read. Correct that file, or remove the server: {program} mcp remove {SERVER}"
        )
    different, wanted = [], dict(server)
    for field in sorted(current.model_fields_set):
        value = getattr(current, field)
        if field in server:
            if value != getattr(for_server, field):
                different.append(field)
        elif field in saved:
            if value != getattr(in_file, field):
                different.append(field)
        elif value != getattr(defaults, field):
            shown = "" if value is None else str(value)
            wanted[field] = shown.lower() if isinstance(value, bool) else shown
    if "auto_dream" not in saved and "auto_dream" not in server:
        # On, unless told otherwise. Not by default: those who set up Remfold
        # before there was this did not agree to the model calls.
        off = "auto_dream" in current.model_fields_set and not current.auto_dream
        wanted["auto_dream"] = "false" if off else "true"
    new = {f"REMFOLD_{k.upper()}": v for k, v in wanted.items() if k not in saved}

    lines = ""
    for name, value in new.items():
        if "${" in value and "://" in value:
            value = value.replace("${", "%24{")  # the same in a URL, and not a variable
        line = f"{name}={_env_value(value)}\n"
        if dotenv_values(stream=io.StringIO(line)) != {name: value} or "${" in value:
            raise SetupError(f"{name} has a value that a .env file can't hold; change it first")
        lines += line
    if text and not text.endswith("\n"):
        text += "\n"
    return SavedSettings(
        path,
        text + lines,
        list(new),
        [f"REMFOLD_{k.upper()}" for k in different],
        [k for k, v in local.items() if k.endswith("_API_KEY") and v and k not in saved_values],
        Settings(_env_file=None, **(wanted | saved | server)),
    )


# ---------------------------------------------------------------- the commands


def _shown(args: list[str]) -> str:
    """The command for people to read: the values of -e may be passwords."""
    out = list(args)
    for i, arg in enumerate(args):
        if arg == "--":
            break
        if arg == "-e":
            out[i + 1] = args[i + 1].partition("=")[0] + "=..."
        if arg == "add-json":
            out[-1] = "..."
    return join_command(["claude", *out])


def _claude(program: str, args: list[str]) -> None:
    what = f"`claude {' '.join(args[:2])}`"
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
        for i, arg in enumerate(args):
            if arg == "-e" and (value := args[i + 1].partition("=")[2]):
                problem = problem.replace(value, "...")
        raise SetupError(f"{what} failed: {problem}")


def _put_back(program: str, scope: Scope, server: dict[str, Any]) -> str:
    """Restore the server that was removed. Returns what became of it."""
    try:
        _claude(program, ["mcp", "add-json", "--scope", scope, SERVER, json.dumps(server)])
        if registered_server(scope) is not None:
            return "The server that was there is back as it was."
    except SetupError:
        pass
    path = claude_dir() / "remfold-server.json"
    replace_file(path, _json_text(server), 0o600)
    return f"The server that was there is GONE from Claude Code. Its settings are in {path}."


def _set_server(
    scope: Scope, old: dict[str, Any] | None, new: dict[str, Any], dry_run: bool
) -> None:
    if old and "command" not in old and old.get("url"):
        print(f"MCP server: left as it is, at {old['url']}")
        print("  Whose memory it serves is up to the program running there.")
        return
    if old and all((old.get(k) or {}) == (new[k] or {}) for k in ("command", "args", "env")):
        print("MCP server: already there")
        return
    removal = ["mcp", "remove", "--scope", scope, SERVER]
    envs = [part for k, v in new["env"].items() for part in ("-e", f"{k}={v}")]
    add = ["mcp", "add", "--scope", scope, SERVER, *envs, "--", new["command"], *new["args"]]
    commands = [removal, add] if old else [add]
    program = shutil.which("claude")
    if dry_run or program is None:
        print("Would run:" if dry_run else "The claude command was not found. Run this yourself:")
        for command in commands:
            print(f"  {_shown(command)}")
        if new["env"] and not dry_run:
            print(f"  with the values of {', '.join(new['env'])} for the dots")
        return
    if old:
        _claude(program, removal)
    try:
        _claude(program, add)
    except BaseException as exc:
        # A failed command may have added it all the same.
        state = _put_back(program, scope, old) if old and not registered_server(scope) else ""
        if not isinstance(exc, SetupError):
            print(state)
            raise
        hint = f"The hooks were not changed. Try again, or run it yourself:\n  {_shown(add)}"
        raise SetupError("\n".join(filter(None, (str(exc), state, hint)))) from None
    print(f"MCP server: {'updated' if old else 'added'}")


def _listed(names: Iterable[str]) -> str:
    *first, last = names
    return f"{', '.join(first)} and {last}" if first else last


def update_hooks(
    path: Path,
    change: Callable[[dict[str, Any]], dict[str, Any]],
    what: str,
    dry_run: bool,
    events: Hooks = HOOKS,
) -> None:
    # Read again: the harness may have saved something since the first check.
    old = read_json(path, to_write=True)
    new = change(old)
    if new == old:
        print(f"Hooks: nothing to change in {path}")
    elif dry_run:
        print(f"Would {what} the {_listed(events)} hooks in {path}")
    else:
        backup = write_json(path, new)
        copy = f" (the old file is {backup.name})" if backup else ""
        print(f"Hooks: {path} updated{copy}")
    for call in hook_calls(new, events):
        if not call.plain:
            print(
                "Note: this hook does more than call Remfold, and was left as it is:\n  "
                + call.command
            )


def apply_settings(
    saved: SavedSettings, dry_run: bool, client: str = "Claude Code", program: str = "claude"
) -> None:
    """Create the tables and write the settings file, and say so."""
    from remfold.core.migrate import migrate

    url = saved.in_use.database_url
    where = database_name(url)

    if dry_run:
        print(f"Would create or update the tables in database {where}")
    else:
        applied = migrate(url, saved.in_use.embedding_dim)
        done = f"applied {len(applied)} migration(s)" if applied else "up to date"
        print(f"Database: {where}, {done}")
    if saved.new:
        if not dry_run:
            replace_file(saved.path.resolve(), saved.text, 0o600)  # it may hold a password
        print(f"{'Would save' if dry_run else 'Settings: saved'} in {saved.path}:")
        print("  " + ", ".join(saved.new))
    if saved.different:
        print(
            f"Note: {client} has another value for {', '.join(saved.different)} than is set here,"
        )
        print(f"  and keeps it. If it is out of date, change it in {saved.path}")
        print(f"  and in the MCP server's own settings (`{program} mcp get remfold`).")
    if saved.api_keys:
        print(f"Note: {', '.join(saved.api_keys)} is only in this folder's .env, and not copied.")
        print(f"  Add it to {saved.path} if the embedding or the dream model needs it.")
    if saved.in_use.auto_dream:
        hours = f"{saved.in_use.dream_interval_hours:g}"
        print(f"Dreaming: by itself after a session, at most every {hours} hours. Your sessions")
        print(f"  are sent to {saved.in_use.dream_model} for it. To turn it off, set")
        print(f"  REMFOLD_AUTO_DREAM=false in {saved.path}")
    else:
        print("Dreaming: only when you run `remfold dream` or `remfold worker`")


def setup(scope: Scope, *, namespace: str | None = None, dry_run: bool = False) -> None:
    command = launch_command()
    server = registered_server(scope)
    env = {str(k): str(v) for k, v in as_object((server or {}).get("env")).items()}
    args = (server or {}).get("args")
    path = settings_path(scope)
    old = read_json(path, to_write=True)
    ours = [call.namespace or call.env.get("REMFOLD_NAMESPACE") for call in hook_calls(old)]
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
        return merge_hooks(settings, command, namespace)

    if add(old) != old:
        check_writable(path)
    saved = settings_to_save(env)
    if saved.new:
        check_writable(saved.path)
    apply_settings(saved, dry_run)

    new = {
        "command": command[0],
        "args": [*command[1:], "mcp", *namespace_args(namespace)],
        "env": env,
    }
    _set_server(scope, server, new, dry_run)
    update_hooks(path, add, "add", dry_run)
    other = settings_path("local" if scope == "user" else "user")
    if hook_calls(read_json(other)):
        print(
            f"Note: {other} has hooks for Remfold too, and Claude Code runs both. Unless they use"
        )
        print("  the same namespace, a session in this folder is logged in both memories.")
        print(f"  To disconnect that one: remfold setup claude-code --remove --scope "
              f"{'local' if scope == 'user' else 'user'}")  # fmt: skip
    if dry_run:
        print("Nothing has changed.")
    else:
        print("\nRestart Claude Code to use it. Next:")
        print("  remfold doctor      check that everything works")
        print("  remfold backfill    log your earlier Claude Code sessions")
        print("  remfold dream       fold the sessions so far into memory now")


def remove(scope: Scope, *, namespace: str | None = None, dry_run: bool = False) -> None:
    """Take the MCP server and the hooks out again. The memory stays."""
    path = settings_path(scope)

    def take_out(settings: dict[str, Any]) -> dict[str, Any]:
        return merge_hooks(settings, None)

    old = read_json(path, to_write=True)
    if take_out(old) != old:
        check_writable(path)
    if registered_server(scope) is None:
        print("MCP server: not there")
    else:
        command = ["mcp", "remove", "--scope", scope, SERVER]
        program = shutil.which("claude")
        if dry_run or program is None:
            print(
                "Would run:" if dry_run else "The claude command was not found. Run this yourself:"
            )
            print(f"  {_shown(command)}")
        else:
            _claude(program, command)
            print("MCP server: removed")
    update_hooks(path, take_out, "remove", dry_run)
    print("Nothing has changed." if dry_run else "The memory and its settings were kept.")
