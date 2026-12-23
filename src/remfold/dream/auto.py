"""Automatic dreaming: the hooks start a dream when one is due.

A session's end is when there is something new to dream over, but a dream
takes minutes and the harness waits for its hooks. So the hook only looks
whether one is due, and leaves the rest to a process of its own, `remfold
dream --auto`, that outlives it. The start of a session looks too, for the
sessions that never reported their end.

A dream is due if sessions wait, none waits for review, and the last one
started long enough ago. That may have failed: a model that is down is not
asked again after every session.

A project's own .env does not count here. It may come with a cloned repository,
and could name a server of its author, to which a dream would send sessions of
other projects. So these dreams go by the environment and the user's settings
file, and there is none for a project that has a database of its own.
"""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import psycopg

from remfold.config import Settings, readable, user_env_file

SESSIONS = 20  # in one automatic dream, so that a large backfill is not one large bill
LOG_FILE = "auto-dream.log"

_DUE = """
SELECT NOT EXISTS (
        SELECT 1 FROM dream_runs WHERE namespace = %(ns)s
        AND (status = 'proposed' OR started_at > now() - %(interval)s))
    AND EXISTS (
        SELECT 1 FROM episodes e WHERE e.namespace = %(ns)s AND e.dreamed_at IS NULL
        AND (e.ended_at IS NOT NULL OR (
            e.started_at < now() - %(idle)s AND NOT EXISTS (
                SELECT 1 FROM steps s
                WHERE s.episode_id = e.id AND s.created_at >= now() - %(idle)s))))
"""


async def is_due(conn: psycopg.AsyncConnection, s: Settings, namespace: str) -> bool:
    params = {
        "ns": namespace,
        "interval": timedelta(hours=s.dream_interval_hours),
        "idle": timedelta(hours=s.episode_idle_hours),
    }
    row = await (await conn.execute(_DUE, params)).fetchone()
    return bool(row and row[0])


def log_path(s: Settings) -> Path | None:
    """Where the last automatic dream wrote what went wrong before it had a run
    to record it in."""
    return s.cache_dir / LOG_FILE if s.cache_dir else None


def own_settings() -> Settings:
    """The settings without those of the current folder."""
    path = user_env_file()
    return Settings(_env_file=path if readable(path) else None)


def start(s: Settings, namespace: str) -> None:
    """Run `remfold dream --auto` in the background, and don't wait for it."""
    from dotenv import dotenv_values

    file = user_env_file()
    # This process may have taken a key from the project's .env.
    saved = dotenv_values(file) if readable(file) else {}
    keys = {k: v for k, v in saved.items() if k.endswith("_API_KEY") and v}
    # -P: the current folder is any project's, and its files are not to be imported.
    command = [sys.executable, "-P", "-m", "remfold.cli", "dream", "--auto"]
    path = log_path(s)
    if path:
        path = path.absolute()
        path.parent.mkdir(parents=True, exist_ok=True)
    # Not the hook's own output: the harness reads that until all have closed it.
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    out = os.open(path or os.devnull, flags, 0o600)
    try:
        subprocess.Popen(
            [*command, f"--namespace={namespace}"],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=out,
            cwd=file.parent if file.parent.is_dir() else Path.home(),
            env={**os.environ, **keys},
            start_new_session=True,  # a harness may stop its hooks' whole group
        )
    finally:
        os.close(out)


async def start_if_due(conn: psycopg.AsyncConnection, s: Settings, namespace: str) -> bool:
    """What the hooks call, with their connection and settings. Never raises:
    it is not what they are there for."""
    if not s.auto_dream:
        return False
    try:
        own = own_settings()
        if not own.auto_dream or own.database_url != s.database_url:
            return False
        if not await is_due(conn, own, namespace):
            return False
        start(own, namespace)
    except Exception as exc:
        print(f"remfold: no dream was started: {type(exc).__name__}: {exc}", file=sys.stderr)
        return False
    return True


async def dream_if_due(s: Settings, namespace: str) -> tuple[bool, str]:
    """`remfold dream --auto`: whether it went well, and what it did."""
    from remfold.core.episodes import EpisodeStore
    from remfold.recall import connect
    from remfold.turns import OneConnection

    # Many sessions may end at once. All but one of their processes stop here,
    # before they load the model library, which takes seconds.
    async with await connect(s) as conn:
        row = await (
            await conn.execute(
                "SELECT pg_try_advisory_lock(hashtextextended('remfold.auto:' || %s, 0))",
                (namespace,),
            )
        ).fetchone()
        if not row or not row[0]:
            return True, "another automatic dream is running"
        if not await is_due(conn, s, namespace):
            return True, "no dream is due"

        from remfold.sdk.client import Remfold

        episodes = EpisodeStore(OneConnection(conn))  # type: ignore[arg-type]
        await episodes.close_idle(timedelta(hours=s.episode_idle_hours), namespace)
        async with await Remfold.connect(s, run_worker=True) as memory:
            dreamer = memory.dreamer()
            dreamer.max_episodes = SESSIONS
            report = await dreamer.dream(namespace)
            if report.run and report.run.status == "succeeded":
                await memory.flush(max_wait=120)  # embed the new memory lines before exiting
    if report.run is None:
        return True, f"skipped, {report.skipped}"
    # Without its error, which may quote a session: `forget` does not look in the log.
    return report.run.status != "failed", (
        f"dream {report.run.id} {report.run.status}: {len(report.episodes)} session(s); "
        f"`remfold inspect --dream {report.run.id}` shows it"
    )
