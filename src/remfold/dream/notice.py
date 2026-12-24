"""What a session's start tells the user about the dreams since the last one.

Dreams run in the background and change what every later session is told, so
the user hears of it: which files, whether text that was there is gone, and how
to undo it. Of a dream that failed or waits for review, too.

It goes to the user, not to the model. The harness may keep it in a transcript,
where `remfold forget` does not look, so it names files and quotes nothing: no
memory text, and no error, which may hold a part of a session.

Each dream is told of once in a namespace. How far that is, is kept in
`remfold_meta`. A dream in review is told of until it is settled, since no other
one runs before that.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

import psycopg
from psycopg_pool import AsyncConnectionPool

from remfold.dream.review import ns_option, one_line
from remfold.dream.runs import Status

MAX_FILES = 5  # named in a notice
FIRST_LOOK = timedelta(days=1)  # how far back, where there never was a notice

_RUNS = """
SELECT id, status, finished_at FROM dream_runs
WHERE namespace = %(ns)s AND finished_at IS NOT NULL AND (status = 'proposed' OR finished_at >
    coalesce((SELECT value::timestamptz FROM remfold_meta WHERE key = %(key)s), now() - %(first)s))
ORDER BY finished_at
"""

# The dreams' versions of files, each with the text it replaced.
_VERSIONS = """
SELECT v.dream_run_id, f.path, v.op, v.content, p.content
FROM file_versions v JOIN memory_files f ON f.id = v.file_id
LEFT JOIN file_versions p
    ON p.file_id = v.file_id AND p.version = v.version - 1 AND p.op <> 'delete'
WHERE v.dream_run_id = ANY(%s) AND f.path <> 'memory.md'
ORDER BY v.id
"""

# Of several sessions that start at once, one gets a row back.
_CLAIM = """
INSERT INTO remfold_meta (key, value) VALUES (%s, %s)
ON CONFLICT (key) DO UPDATE SET value = excluded.value
WHERE remfold_meta.value::timestamptz < excluded.value::timestamptz
RETURNING key
"""


@dataclass(frozen=True)
class Ended:
    id: UUID
    status: Status
    at: datetime


def meta_key(namespace: str) -> str:
    return f"dream_notice:{namespace}"


def attended() -> bool:
    """Whether somebody sees what the session shows. Claude Code says so to its
    hooks; `claude -p` in a script would use up the notice."""
    return os.environ.get("CLAUDE_CODE_SESSION_ATTENDED") != "0"


async def _ended(conn: psycopg.AsyncConnection, namespace: str) -> list[Ended]:
    params = {"ns": namespace, "key": meta_key(namespace), "first": FIRST_LOOK}
    return [Ended(*row) for row in await (await conn.execute(_RUNS, params)).fetchall()]


async def _claim(conn: psycopg.AsyncConnection, namespace: str, runs: Sequence[Ended]) -> bool:
    """Count `runs` as told of. False if another session has done so already."""
    at = max(run.at for run in runs).isoformat()
    return await (await conn.execute(_CLAIM, (meta_key(namespace), at))).fetchone() is not None


async def take_notice(pool: AsyncConnectionPool, namespace: str) -> str | None:
    """The notice for a session that starts now, or None if there is nothing to
    tell. It then counts as told."""
    async with pool.connection() as conn:
        runs = await _ended(conn, namespace)
        waiting = next((run for run in runs if run.status == "proposed"), None)
        told = [run for run in runs if run.status != "proposed"]
        if told and not await _claim(conn, namespace, told):
            told = []
        cur = await conn.execute(_VERSIONS, ([r.id for r in told if r.status != "rolled_back"],))
        versions = await cur.fetchall()

    parts = []
    if files := _files(versions):
        by = {row[0] for row in versions}
        parts.append(_changed(namespace, [run.id for run in told if run.id in by], files))
    if waiting:
        parts.append(
            "a dream waits for your approval, and no other runs before that.\n"
            f"  See it:  remfold review {ns_option(namespace)}"
        )
    elif told and told[-1].status == "failed":
        parts.append(
            "the last dream failed. The sessions it did not get to are dreamed next time.\n"
            f"  See why: remfold inspect {ns_option(namespace)} --dream {told[-1].id}"
        )
    return "\n".join(f"Remfold: {part}" for part in parts) or None


def _changed(namespace: str, runs: Sequence[UUID], files: dict[str, str]) -> str:
    # What holds everywhere first, and what lost text before what only grew.
    order = sorted(
        files, key=lambda p: (not p.startswith("preferences/"), files[p] in ("", "new"), p)
    )
    names = [one_line(p) + (f" ({files[p]})" if files[p] else "") for p in order[:MAX_FILES]]
    if len(order) > MAX_FILES:
        names.append(f"{len(order) - MAX_FILES} more")
    many = len(runs) > 1
    what = f"{len(runs)} dreams" if many else "a dream"
    last, it = f"{ns_option(namespace)} --dream {runs[-1]}", "the last" if many else "it"
    return (
        f"{what} changed {len(order)} memory file{'s' if len(order) > 1 else ''}: "
        f"{', '.join(names)}.\n"
        f"  See {it}:  remfold inspect {last}\n"
        f"  Undo {it}: remfold rollback {last}"
    )


def _files(versions: Sequence[tuple]) -> dict[str, str]:
    """The files changed, each with what happened to it: "new", "removed", "text
    replaced" or "", if text was only added."""
    files: dict[str, str] = {}
    for _run, path, op, content, before in versions:
        if op == "delete":
            if files.get(path) == "new":
                del files[path]  # made and removed again: nothing to see
            else:
                files[path] = "removed"
        elif before is None:
            files[path] = "text replaced" if files.get(path) == "removed" else "new"
        elif files.get(path) != "new":
            old, new = ({line.strip() for line in t.split("\n")} for t in (before, content))
            lost = old - new - {""}
            files[path] = "text replaced" if lost else files.get(path, "")
    return files


async def mark_told(pool: AsyncConnectionPool, namespace: str, run_id: UUID) -> None:
    """Count a dream as told of, whose outcome the user has just been shown.
    Not if there are others they have not heard of: those would count too."""
    async with pool.connection() as conn:
        runs = [run for run in await _ended(conn, namespace) if run.status != "proposed"]
        if [run.id for run in runs] == [run_id]:
            await _claim(conn, namespace, runs)
