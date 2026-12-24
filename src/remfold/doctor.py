"""`remfold doctor`: check the parts Remfold needs, and say how to fix them.

It changes nothing. Only a failure makes the command exit with 1; a warning is
something that may be on purpose, such as no Claude Code hooks for an SDK user.
"""

import asyncio
import http.client
import os
import shlex
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import psycopg

from remfold.config import Settings, env_files, get_settings, readable, user_env_file
from remfold.core.db import database_name
from remfold.dream.review import ns_option
from remfold.recall import cutoff, is_on, line_cutoff
from remfold.setup_claude import (
    HOOKS,
    Hooks,
    SetupError,
    hook_calls,
    namespace_in,
    read_json,
    registered_server,
    settings_path,
)
from remfold.setup_codex import HOOKS as CODEX_HOOKS
from remfold.setup_codex import hooks_path, read_config
from remfold.setup_codex import registered_server as codex_server

TABLES = ("episodes", "steps", "memory_files", "file_versions", "memory_chunks", "dream_runs")
DB_TIMEOUT = 5
MODEL_TIMEOUT = 120.0  # a local model may have to be loaded first


@dataclass(frozen=True)
class Check:
    status: Literal["ok", "warn", "fail"]
    label: str
    detail: str
    fix: str = ""

    def __str__(self) -> str:
        text = f"{self.status:<5}{self.label}: {self.detail}"
        return f"{text}\n       {self.fix}" if self.fix else text


def _first_line(exc: BaseException) -> str:
    return (str(exc).strip() or type(exc).__name__).split("\n", 1)[0][:300]


# ---------------------------------------------------------------- settings and database


def check_settings(namespace: str) -> Iterator[Check]:
    files = [str(f if f.is_absolute() else f.resolve()) for f in env_files() if f.is_file()]
    where = " and ".join(reversed(files)) or "defaults and environment variables only"
    yield Check("ok", "Settings", f"{where}; namespace {namespace}")
    user = user_env_file()
    if user.exists() and not readable(user):
        yield Check(
            "fail", "Settings", f"{user} can't be read, so it is ignored", "Fix its rights."
        )


async def check_database(s: Settings, namespace: str) -> AsyncIterator[Check]:
    from remfold.core.migrate import load_migrations

    try:
        where = database_name(s.database_url)
        conn = await psycopg.AsyncConnection.connect(
            s.database_url, connect_timeout=DB_TIMEOUT, autocommit=True
        )
    except ValueError as exc:
        yield Check("fail", "Database", str(exc), "It looks like postgresql://user:pw@host/name.")
        return
    except psycopg.Error as exc:
        yield Check(
            "fail",
            "Database",
            _first_line(exc),
            "Start it (`docker compose up -d --wait` in a clone), or set REMFOLD_DATABASE_URL.",
        )
        return
    async with conn:
        yield Check("ok", "Database", where)

        async def one(query: str, *args: Any) -> tuple[Any, ...]:
            row = await (await conn.execute(query, args)).fetchone()
            assert row is not None
            return row

        if (await one("SELECT to_regclass('schema_migrations') IS NULL"))[0]:
            yield Check("fail", "Tables", "not created yet", "Run `remfold init`.")
            return
        done = {name async for (name,) in await conn.execute("SELECT name FROM schema_migrations")}
        known = {m.name for m in load_migrations()}
        if missing := sorted(known - done):
            yield Check("fail", "Tables", f"missing {', '.join(missing)}", "Run `remfold init`.")
            return
        lost = [t for t in TABLES if (await one("SELECT to_regclass(%s) IS NULL", t))[0]]
        if lost:
            yield Check("fail", "Tables", f"{', '.join(lost)} gone since", "Use a new database.")
            return
        if done - known:
            yield Check(
                "warn", "Tables", "made by a newer Remfold than this one", "Upgrade this one."
            )
        else:
            yield Check("ok", "Tables", "up to date")

        [version] = await one("SELECT max(extversion) FROM pg_extension WHERE extname = 'vector'")
        if version is None:
            yield Check("fail", "pgvector", "the extension is gone", "Use a new database.")
            return
        if tuple(int(p) for p in version.split(".")[:2]) < (0, 8):
            yield Check(
                "warn",
                "pgvector",
                f"{version}; before 0.8, search can miss matches when several namespaces share "
                "a database",
                "Upgrade the extension.",
            )
        else:
            yield Check("ok", "pgvector", version)
        [dim] = await one("SELECT value::int FROM remfold_meta WHERE key = 'embedding_dim'")
        if dim != s.embedding_dim:
            yield Check(
                "fail",
                "Embedding size",
                f"the tables hold {dim} numbers, the settings say {s.embedding_dim}",
                "Go back to the embedding model it was made with, or use a new database.",
            )

        [pending] = await one(
            "SELECT (SELECT count(*) FROM steps WHERE embedding IS NULL) "
            "+ (SELECT count(*) FROM memory_chunks WHERE embedding IS NULL)"
        )
        if pending:
            yield Check(
                "warn",
                "Embeddings",
                f"{pending:,} rows are waiting, and are found by keyword only until then",
                "The MCP server and `remfold worker` embed them while they run.",
            )
        async for check in _check_memory(one, s, namespace):
            yield check


async def _check_memory(one: Any, s: Settings, ns: str) -> AsyncIterator[Check]:
    last, sessions, waiting = await one(
        "SELECT max(ended_at), count(*), "
        "count(*) FILTER (WHERE ended_at IS NOT NULL AND dreamed_at IS NULL) "
        "FROM episodes WHERE namespace = %s",
        ns,
    )
    [files] = await one(
        "SELECT count(*) FROM memory_files "
        "WHERE namespace = %s AND deleted_at IS NULL AND path <> 'memory.md'",
        ns,
    )
    if not sessions:
        yield Check(
            "warn",
            "Sessions",
            f"none logged in namespace {ns}",
            "They are logged when they end. `remfold backfill` adds earlier ones.",
        )
        return
    when = f", the last one {last:%Y-%m-%d %H:%M}" if last else ""
    yield Check("ok", "Sessions", f"{sessions:,} logged{when}; {files} memory file(s)")

    status, error, started = await one(
        "SELECT max(status), max(error), max(started_at) FROM "
        "(SELECT * FROM dream_runs WHERE namespace = %s ORDER BY started_at DESC LIMIT 1) r",
        ns,
    )
    overdue = started is None or datetime.now(UTC) - started > timedelta(
        hours=2 * s.dream_interval_hours
    )
    if status == "proposed":
        yield Check("warn", "Dreams", "one is waiting for your approval", "Run `remfold review`.")
    elif status == "failed":
        yield Check(
            "warn", "Dreams", f"the last one failed: {error}", "Run `remfold dream` to try again."
        )
    elif waiting and overdue:
        ago = f"the last one was {started:%Y-%m-%d %H:%M}" if started else "there was none yet"
        yield Check(
            "warn",
            "Dreams",
            f"{waiting:,} session(s) waiting, and {ago}",
            _dream_fix(s),
        )
    else:
        detail = f"last {started:%Y-%m-%d %H:%M} ({status})" if started else "none yet"
        detail += ", automatic" if s.auto_dream else ""
        yield Check("ok", "Dreams", f"{detail}; {waiting:,} session(s) waiting")


def _dream_fix(s: Settings) -> str:
    from remfold.dream.auto import log_path

    if not s.auto_dream:
        return (
            "Run `remfold dream` now. REMFOLD_AUTO_DREAM=true has the hooks do it, and "
            "`remfold worker` does while it runs."
        )
    log = log_path(s)
    see = f" {log} may say why it did not." if log and log.exists() else ""
    return f"The hooks should have started one when a session ended.{see} Run `remfold dream` now."


# ---------------------------------------------------------------- models


async def check_models(s: Settings) -> AsyncIterator[Check]:
    from remfold.core.llm import LLMError, get_chat_model, get_embedder

    # A cached reply would say nothing about the model.
    s = s.model_copy(update={"cache_dir": None, "llm_timeout": MODEL_TIMEOUT, "llm_retries": 0})
    fix = "Check the model's name and its API key"
    try:
        await get_embedder(s).embed(["ping"], kind="query")
        yield Check("ok", "Embedding model", s.embedding_model)
    except LLMError as exc:
        name = s.embedding_model.partition("/")[2]
        pull = f"Is Ollama running? Then `ollama pull {name}`."
        yield Check(
            "fail",
            "Embedding model",
            f"{s.embedding_model}: {_first_line(exc)}",
            pull if s.embedding_model.startswith("ollama") else f"{fix}.",
        )
    try:
        await get_chat_model(s, role="dream").chat(
            [{"role": "user", "content": "Reply with the word OK."}], max_tokens=16
        )
        yield Check("ok", "Dream model", s.dream_model)
    except LLMError as exc:
        name = s.dream_model.partition("/")[2]
        pull = f"Is Ollama running? Then `ollama pull {name}`."
        yield Check(
            "fail",
            "Dream model",
            f"{s.dream_model}: {_first_line(exc)}",
            pull if s.dream_model.startswith("ollama") else f"{fix}.",
        )


# ---------------------------------------------------------------- Claude Code


def _runs(command: list[str], env: dict[str, str] | None = None) -> str | None:
    """Why `command --version` does not work, or None if it does."""
    command = [os.path.expandvars(os.path.expanduser(part)) for part in command]
    if not shutil.which(command[0]):
        return f"{command[0]} was not found"
    try:
        done = subprocess.run(
            [*command, "--version"],
            env={**os.environ, **(env or {})},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _first_line(exc)
    return None if done.returncode == 0 else f"{shlex.join(command)} exits {done.returncode}"


def _answers(url: str) -> str | None:
    """Why nothing can be reached at `url`, or None. Any answer will do."""
    request = urllib.request.Request(url, headers={"User-Agent": "remfold-doctor"})
    try:
        urllib.request.urlopen(request, timeout=5).close()
    except urllib.error.HTTPError:
        return None
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return _first_line(exc)
    return None


@dataclass(frozen=True)
class _Use:
    """Whose memory, and in which database, a command of a harness uses."""

    what: str
    namespace: str
    database: str


def _use(what: str, namespace: str | None, env: dict[str, str]) -> _Use:
    # Started in whatever folder Claude Code is in: this one's .env is not read.
    s = Settings(_env_file=user_env_file() if readable(user_env_file()) else None)
    url = env.get("REMFOLD_DATABASE_URL") or s.database_url
    return _Use(what, namespace or env.get("REMFOLD_NAMESPACE") or s.namespace, url)


def _check_server(
    server: dict[str, Any], uses: list[_Use], client: str = "Claude Code", fix: str = ""
) -> Check:
    label = f"{client} MCP server"
    if server.get("url"):
        url = str(server["url"])
        if problem := _answers(url):
            return Check("fail", label, f"{url}: {problem}", "Is `remfold mcp` running there?")
        return Check("ok", label, url)
    program, args, env = (server.get(k) for k in ("command", "args", "env"))
    if not isinstance(program, str) or not isinstance(args or [], list):
        return Check("fail", label, "its command is not valid", fix)
    args = [str(a) for a in args or []]
    env = {str(k): str(v) for k, v in env.items()} if isinstance(env, dict) else {}
    if "mcp" not in args:  # running it might start a server
        shown = shlex.join([program, *args])
        return Check("warn", label, f"{shown} is not a command this knows, so it was not checked")
    uses.append(_use("the MCP server", namespace_in(args), env))
    command = [program, *args[: args.index("mcp")]]
    if problem := _runs(command, env):
        return Check("fail", label, problem, fix)
    return Check("ok", label, shlex.join(command))


def check_claude_code(s: Settings, namespace: str) -> Iterator[Check]:
    fix = "Run `remfold setup claude-code`."
    try:
        server = registered_server("local") or registered_server("user")
        shared = read_json(Path(".mcp.json")).get("mcpServers")
        if server is None and isinstance(shared, dict) and isinstance(shared.get("remfold"), dict):
            server = shared["remfold"]
        project = Path(".claude/settings.json").resolve()
        settings = [read_json(f) for f in (settings_path("user"), project, settings_path("local"))]
    except SetupError as exc:
        yield Check("fail", "Claude Code", str(exc))
        return

    uses: list[_Use] = []
    if server is None:
        yield Check("warn", "Claude Code MCP server", "not set up", fix)
    else:
        yield _check_server(server, uses, fix=fix)

    yield from _check_hooks("Claude Code", settings, HOOKS, fix, uses, s)
    yield from _check_uses(uses, s, namespace)


def check_codex(s: Settings, namespace: str) -> Iterator[Check]:
    """Codex, if Remfold is connected to it, or it is there to be connected to."""
    fix = "Run `remfold setup codex`."
    try:
        config = read_config()
        hooks = read_json(hooks_path())
    except SetupError as exc:
        yield Check("fail", "Codex", str(exc))
        return
    server, calls = codex_server(config), hook_calls(hooks, CODEX_HOOKS)
    if server is None and not calls:
        if shutil.which("codex"):
            yield Check("warn", "Codex", "installed, but not set up", fix)
        return
    uses: list[_Use] = []
    if server is None:
        yield Check("warn", "Codex MCP server", "not set up", fix)
    else:
        yield _check_server(server, uses, "Codex", fix)
    yield from _check_hooks("Codex", [hooks], CODEX_HOOKS, fix, uses, s)
    features = config.get("features")
    if isinstance(features, dict) and features.get("hooks") is False:
        yield Check("fail", "Codex hooks", "all hooks are turned off", "Take out `hooks = false`.")
    elif calls:
        yield Check(
            "ok", "Codex hooks", "whether they are trusted, only Codex can tell: enter /hooks in it"
        )
    yield from _check_uses(uses, s, namespace, "Codex", "codex")


def _check_hooks(
    client: str,
    settings: list[dict[str, Any]],
    hooks: Hooks,
    fix: str,
    uses: list[_Use],
    s: Settings,
) -> Iterator[Check]:
    calls = [call for data in settings for call in hook_calls(data, hooks)]
    label = f"{client} hooks"
    names = {name: event for event, (name, _) in hooks.items()}
    missing = [event for name, event in names.items() if name not in {c.event for c in calls}]
    without = {
        "SessionStart": "sessions are not given their memory",
        "UserPromptSubmit": "prompts are not given what memory says about them",
        "Stop": "what the agent says is not logged",
        "SessionEnd": "sessions are not logged"
        if client == "Claude Code"
        else "sessions count as ended only when they have been idle for hours",
    }
    if len(missing) == len(names):
        yield Check("warn", label, "none, so sessions are neither logged nor given memory", fix)
    else:
        for event in missing:
            yield Check("warn", label, f"no {event} hook, so {without[event]}", fix)
    unknown = [
        what
        for what, wanted, least in (
            ("lines of memory files", s.most_lines, line_cutoff(s)),
            ("messages", s.recall_steps, cutoff(s)),
        )
        if wanted and least is None
    ]
    if "UserPromptSubmit" not in missing and is_on(s) and unknown:
        yield Check(
            "warn",
            f"{client} recall",
            f"no {' or '.join(unknown)} are recalled, as no cutoff is known for "
            f"{s.embedding_model}",
            "Run `remfold calibrate --save`, or set REMFOLD_RECALL_STEPS=0.",
        )
    if calls and any(data.get("disableAllHooks") is True for data in settings):
        yield Check("fail", label, "all hooks are turned off", "Take out `disableAllHooks`.")
    checked: dict[str, str | None] = {}
    for call in calls:
        uses.append(_use(f"the {names[call.event]} hook", call.namespace, call.env))
        shown = shlex.join(call.launcher)
        if not call.alone:  # running the rest of it could do anything
            yield Check("warn", label, f"not checked, since it does more: {call.command}")
        elif shown not in checked:
            checked[shown] = _runs(call.launcher, call.env)
            if problem := checked[shown]:
                yield Check("fail", label, problem, fix)
    if not missing and checked and not any(checked.values()):
        yield Check("ok", label, ", ".join(checked))


def _check_uses(
    uses: list[_Use],
    s: Settings,
    namespace: str,
    client: str = "Claude Code",
    name: str = "claude-code",
) -> Iterator[Check]:
    """Whether the server and the hooks share a memory, and it is the one checked."""
    label = f"{client} memory"
    fix = f"Run `remfold setup {name}`, with --namespace for whose memory to use."
    if len({(use.namespace, use.database) for use in uses}) > 1:
        parts = {f"{u.what}: namespace {u.namespace} in {database_name(u.database)}" for u in uses}
        yield Check("fail", label, "not the same one for all: " + "; ".join(sorted(parts)), fix)
    elif uses and uses[0].namespace != namespace:
        other = uses[0].namespace
        yield Check(
            "warn",
            label,
            f"{client} uses namespace {other}, and this checked {namespace}",
            f"Run `remfold doctor {ns_option(other)}`.",
        )
    elif uses and uses[0].database != s.database_url:
        yield Check(
            "warn",
            label,
            f"{client} uses {database_name(uses[0].database)}, and this checked "
            f"{database_name(s.database_url)}, which is set for this folder only",
            "Run `remfold doctor` in another folder to check that one.",
        )


# ---------------------------------------------------------------- the command


def _unexpected(label: str, exc: Exception) -> Check:
    """Whatever else is broken: this command is there to say so."""
    return Check("fail", label, f"cannot be checked: {type(exc).__name__}: {_first_line(exc)}")


async def run_checks(namespace: str, *, models: bool = True) -> int:
    """Print each check as it is done. Returns the exit code."""
    s = get_settings()
    counts = {"ok": 0, "warn": 0, "fail": 0}

    def show(check: Check) -> None:
        counts[check.status] += 1
        print(check, flush=True)

    def show_all(label: str, checks: Iterator[Check]) -> None:
        try:
            for check in checks:
                show(check)
        except Exception as exc:
            show(_unexpected(label, exc))

    show_all("Settings", check_settings(namespace))
    try:
        async for check in check_database(s, namespace):
            show(check)
    except Exception as exc:
        show(_unexpected("Database", exc))
    if models:
        async for check in check_models(s):
            show(check)
    await asyncio.to_thread(show_all, "Claude Code", check_claude_code(s, namespace))
    await asyncio.to_thread(show_all, "Codex", check_codex(s, namespace))
    print(f"\n{counts['ok']} ok, {counts['warn']} warning(s), {counts['fail']} failure(s)")
    return 1 if counts["fail"] else 0
