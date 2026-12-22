"""`remfold doctor`: check the parts Remfold needs, and say how to fix them.

It changes nothing. Only a failure makes the command exit with 1; a warning is
something that may be on purpose, such as no Claude Code hooks for an SDK user.
"""

import asyncio
import shlex
import shutil
import subprocess
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import psycopg

from remfold.config import Settings, env_files, get_settings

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


def check_settings(namespace: str) -> Check:
    files = [str(f if f.is_absolute() else f.resolve()) for f in env_files() if f.is_file()]
    where = " and ".join(reversed(files)) or "defaults and environment variables only"
    return Check("ok", "Settings", f"{where}; namespace {namespace}")


def _where(url: str) -> str:
    """The database, without its password."""
    info = psycopg.conninfo.conninfo_to_dict(url)
    return f"{info.get('dbname', '')} on {info.get('host', 'localhost')}:{info.get('port', 5432)}"


async def check_database(s: Settings, namespace: str) -> AsyncIterator[Check]:
    from remfold.core.migrate import load_migrations

    try:
        where = _where(s.database_url)
        conn = await psycopg.AsyncConnection.connect(
            s.database_url, connect_timeout=DB_TIMEOUT, autocommit=True
        )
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
        if done - known:
            yield Check(
                "warn", "Tables", "made by a newer Remfold than this one", "Upgrade this one."
            )
        else:
            yield Check("ok", "Tables", "up to date")

        [version] = await one("SELECT max(extversion) FROM pg_extension WHERE extname = 'vector'")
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
            "Run `remfold dream` now, or keep `remfold worker` running.",
        )
    else:
        detail = f"last {started:%Y-%m-%d %H:%M} ({status})" if started else "none yet"
        yield Check("ok", "Dreams", f"{detail}; {waiting:,} session(s) waiting")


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


def _runs(command: list[str]) -> str | None:
    """Why `command --version` does not work, or None if it does."""
    if not shutil.which(command[0]):
        return f"{command[0]} was not found"
    try:
        done = subprocess.run([*command, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _first_line(exc)
    return None if done.returncode == 0 else f"{shlex.join(command)} exits {done.returncode}"


def check_claude_code() -> Iterator[Check]:
    from remfold.setup_claude import (
        HOOKS,
        SetupError,
        is_our_hook,
        read_json,
        registered_server,
        settings_path,
    )

    fix = "Run `remfold setup claude-code`."
    try:
        server = registered_server("local") or registered_server("user")
        shared = read_json(Path(".mcp.json")).get("mcpServers") or {}
        server = server or shared.get("remfold")
        files = [
            settings_path("user"),
            settings_path("local"),
            Path(".claude/settings.json").resolve(),
        ]
        found: dict[str, str] = {}
        for file in files:
            hooks = read_json(file).get("hooks") or {}
            for event in HOOKS:
                for group in hooks.get(event) or []:
                    for hook in group.get("hooks") or []:
                        if is_our_hook(hook):
                            found.setdefault(event, hook["command"])
    except (SetupError, AttributeError, TypeError) as exc:
        yield Check("fail", "Claude Code", f"cannot read its settings: {_first_line(exc)}")
        return

    if server is None:
        yield Check("warn", "Claude Code MCP server", "not set up", fix)
    elif not server.get("command"):
        yield Check("ok", "Claude Code MCP server", str(server.get("url", "set up")))
    else:
        args = [str(a) for a in server.get("args") or []]
        command = [server["command"], *(args[: args.index("mcp")] if "mcp" in args else args)]
        problem = _runs(command)
        yield (
            Check("fail", "Claude Code MCP server", problem, fix)
            if problem
            else Check("ok", "Claude Code MCP server", shlex.join(command))
        )
    if missing := [event for event in HOOKS if event not in found]:
        yield Check(
            "warn",
            "Claude Code hooks",
            f"no {' or '.join(missing)} hook, so sessions are not "
            + ("logged" if "SessionEnd" in missing else "given their memory"),
            fix,
        )
    for command in {c.split(" hook session-")[0] for c in found.values()}:
        problem = _runs(shlex.split(command))
        if problem:
            yield Check("fail", "Claude Code hooks", problem, fix)
        elif not missing:
            yield Check("ok", "Claude Code hooks", command)


# ---------------------------------------------------------------- the command


async def run_checks(namespace: str, *, models: bool = True) -> int:
    """Print each check as it is done. Returns the exit code."""
    s = get_settings()
    counts = {"ok": 0, "warn": 0, "fail": 0}

    def show(check: Check) -> None:
        counts[check.status] += 1
        print(check, flush=True)

    show(check_settings(namespace))
    async for check in check_database(s, namespace):
        show(check)
    if models:
        async for check in check_models(s):
            show(check)
    for check in await asyncio.to_thread(lambda: list(check_claude_code())):
        show(check)
    print(f"\n{counts['ok']} ok, {counts['warn']} warning(s), {counts['fail']} failure(s)")
    return 1 if counts["fail"] else 0
