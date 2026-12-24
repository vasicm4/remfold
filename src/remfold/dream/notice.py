"""What a session's start tells the user about the dreams since the last one.

Dreams run in the background and change what every later session is told, so
the user hears of it: which files, whether text that was there is gone, and how
to undo it. Of a dream that failed or waits for review, too.

It goes to the user, not to the model. The harness may keep it in a transcript,
where `remfold forget` does not look, so it names files and quotes nothing: no
memory text, and no error, which may hold a part of a session.

Each dream is told of once in a namespace. The mark in `remfold_meta` is the end
of the last one told of. It is set when the first session starts, so that the
first dream is not missed, however long after it the next session is. A dream in
review is told of until it is settled, since no other one runs before that.
"""

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from uuid import UUID

import psycopg
from psycopg_pool import AsyncConnectionPool

from remfold.dream.review import ns_option, one_line
from remfold.dream.runs import Status

MAX_FILES = 5  # named for a dream
MAX_DREAMS = 3  # shown one by one
FIRST_LOOK = timedelta(days=1)  # how far back, where there is no mark yet

_RUNS = """
SELECT id, status, finished_at, error FROM dream_runs
WHERE namespace = %s AND finished_at IS NOT NULL AND (status = 'proposed' OR finished_at > %s)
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

_LAST_TOLD = """
SELECT error FROM dream_runs WHERE namespace = %s AND status = 'succeeded' AND finished_at <= %s
ORDER BY finished_at DESC LIMIT 1
"""

_SKIPPED = re.compile(r"skipped session ([0-9a-f-]{36})")  # in the error of a dream


@dataclass(frozen=True)
class Ended:
    id: UUID
    status: Status
    at: datetime
    error: str | None
    files: dict[str, str] = field(default_factory=dict)  # changed: what happened to it


def meta_key(namespace: str) -> str:
    return f"dream_notice:{namespace}"


def attended() -> bool:
    """Whether somebody sees what the session shows. Claude Code says so to its
    hooks; `claude -p` in a script would use up the notice."""
    return os.environ.get("CLAUDE_CODE_SESSION_ATTENDED") != "0"


# ---------------------------------------------------------------- the mark


async def _lock_mark(conn: psycopg.AsyncConnection, namespace: str) -> datetime:
    """The end of the last dream told of. Until the transaction ends, others
    that start wait for it, and then find what this one told of."""
    # But not for long: the harness stops a hook that takes too long, and the
    # session would be without its memory.
    await conn.execute("SET LOCAL lock_timeout = '1s'")
    row = await (await conn.execute("SELECT now()")).fetchone()
    assert row is not None
    start = row[0] - FIRST_LOOK
    key = meta_key(namespace)
    await conn.execute(
        "INSERT INTO remfold_meta (key, value) VALUES (%s, %s) ON CONFLICT (key) DO NOTHING",
        (key, start.isoformat()),
    )
    row = await (
        await conn.execute("SELECT value FROM remfold_meta WHERE key = %s FOR UPDATE", (key,))
    ).fetchone()
    try:
        at = datetime.fromisoformat(row[0]) if row else start
    except ValueError:  # damaged: as if there were none
        return start
    return at if at.tzinfo else start


async def _set_mark(conn: psycopg.AsyncConnection, namespace: str, at: datetime) -> None:
    await conn.execute(
        "INSERT INTO remfold_meta (key, value) VALUES (%s, %s) "
        "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
        (meta_key(namespace), at.isoformat()),
    )


async def _ended(conn: psycopg.AsyncConnection, namespace: str, mark: datetime) -> list[Ended]:
    """The dreams that ended after `mark`, in order, and one that is in review."""
    rows = await (await conn.execute(_RUNS, (namespace, mark))).fetchall()
    written = [row[0] for row in rows if row[1] not in ("proposed", "rolled_back")]
    versions = await (await conn.execute(_VERSIONS, (written,))).fetchall()
    return [Ended(*row, files=_files([v[1:] for v in versions if v[0] == row[0]])) for row in rows]


# ---------------------------------------------------------------- what to tell


async def take_notice(pool: AsyncConnectionPool, namespace: str) -> str | None:
    """The notice for a session that starts now, or None if there is nothing to
    tell. It then counts as told, unless this raises."""
    async with pool.connection() as conn, conn.transaction():
        mark = await _lock_mark(conn, namespace)
        runs = await _ended(conn, namespace, mark)
        told = [run for run in runs if run.status != "proposed"]
        row = await (await conn.execute(_LAST_TOLD, (namespace, mark))).fetchone()
        await _set_mark(conn, namespace, told[-1].at if told else mark)

    parts = []
    if changed := [run for run in told if run.files]:
        parts.append(_changed(namespace, changed))
    if len(runs) > len(told):
        parts.append(
            "a dream waits for your approval, and no other runs before that.\n"
            f"  See it:  remfold review {ns_option(namespace)}"
        )
    elif told and told[-1].status == "failed":
        parts.append(
            "the last dream failed. The sessions it did not get to are dreamed next time.\n"
            f"  See why: {_inspect(namespace, told[-1])}"
        )
    elif told:
        # Each dream tries them again, so only those it was not told of before.
        skipped = _skipped(told[-1].error) - _skipped(row[0] if row else None)
        if skipped:
            what = "a session" if len(skipped) == 1 else f"{len(skipped)} sessions"
            parts.append(
                f"the last dream could not read {what}. The next one tries again.\n"
                f"  See why: {_inspect(namespace, told[-1])}"
            )
    return "\n".join(f"Remfold: {part}" for part in parts) or None


async def just_ended(
    pool: AsyncConnectionPool, namespace: str, run_id: UUID, *, seen: bool
) -> str | None:
    """What a dream that the user started has changed, or None if nothing.

    If they have `seen` it, it counts as told of. Not if an earlier one that
    changed something does not yet: that would count too."""
    async with pool.connection() as conn, conn.transaction():
        mark = await _lock_mark(conn, namespace)
        # Another session may have told of it by now.
        at = await (
            await conn.execute("SELECT finished_at FROM dream_runs WHERE id = %s", (run_id,))
        ).fetchone()
        if at is None or at[0] is None:
            return None
        since = min(mark, at[0] - timedelta(microseconds=1))
        runs = await _ended(conn, namespace, since)
        run = next(run for run in runs if run.id == run_id)
        untold = [other for other in runs if mark < other.at < run.at and other.files]
        if seen and mark < run.at and not untold:
            await _set_mark(conn, namespace, run.at)
    return f"It changed {_summary(namespace, run)}" if run.files else None


def _skipped(error: str | None) -> set[str]:
    return set(_SKIPPED.findall(error or ""))


def _inspect(namespace: str, run: Ended) -> str:
    return f"remfold inspect {ns_option(namespace)} --dream {run.id}"


def _changed(namespace: str, runs: Sequence[Ended]) -> str:
    if len(runs) == 1:
        return f"a dream changed {_summary(namespace, runs[0])}"
    # Each with its own way back. Those that took text away first, then the newest.
    order = sorted(reversed(runs), key=lambda run: not any(map(_is_loss, run.files.values())))
    lines = [f"{len(runs)} dreams changed your memory."]
    lines += [f"- One changed {_summary(namespace, run)}" for run in order[:MAX_DREAMS]]
    if len(runs) > MAX_DREAMS:
        lines.append(f"- {len(runs) - MAX_DREAMS} more: remfold inspect {ns_option(namespace)}")
    return "\n".join(lines)


def _summary(namespace: str, run: Ended) -> str:
    files = run.files
    # What holds everywhere first, and what lost text before what only grew.
    order = sorted(
        files, key=lambda p: (not p.startswith("preferences/"), not _is_loss(files[p]), p)
    )
    names = [one_line(p) + (f" ({files[p]})" if files[p] else "") for p in order[:MAX_FILES]]
    if len(order) > MAX_FILES:
        names.append(f"{len(order) - MAX_FILES} more")
    return (
        f"{len(order)} memory file{'s' if len(order) > 1 else ''}: {', '.join(names)}.\n"
        f"  See it:  {_inspect(namespace, run)}\n"
        f"  Undo it: remfold rollback {ns_option(namespace)} --dream {run.id}"
    )


# ---------------------------------------------------------------- what a dream did to a file

REPLACED, REMOVED = "text replaced", "removed"


_HEADING = re.compile(r"#{1,6}(\s|$)")


def _is_loss(what: str) -> bool:
    return what in (REPLACED, REMOVED)


def _lines(text: str) -> set[str]:
    """The lines that say something: no blank ones, and no headings."""
    lines = (line.strip() for line in text.split("\n"))
    return {line for line in lines if line and not _HEADING.match(line)}


def _files(versions: Sequence[tuple[str, str, str, str | None]]) -> dict[str, str]:
    """What one dream did to each file, from its versions (path, op, text, text
    before): "new", "removed", "text replaced", or "" if text was only added.
    Text that is in another file now was moved, and not lost."""
    first: dict[str, str | None] = {}
    last: dict[str, str | None] = {}
    lost: dict[str, set[str]] = {}
    own: dict[str, set[str]] = {}  # what the dream wrote itself, and may write again
    for path, op, text, before in versions:
        first.setdefault(path, before)
        last[path] = None if op == "delete" else text
        old, new = _lines(before or ""), _lines(last[path] or "")
        lost[path] = (lost.get(path, set()) | (old - own.setdefault(path, set()))) - new
        own[path] |= new - old
    kept = set().union(*(_lines(text) for text in last.values() if text))
    files = {}
    for path, text in last.items():
        if first[path] is None:
            if text is not None:  # else it came and went
                files[path] = "new"
        elif text is None:
            files[path] = REMOVED if lost[path] - kept else "removed, its text moved"
        elif lost[path]:
            files[path] = REPLACED if lost[path] - kept else "text moved"
        else:
            files[path] = ""
    return files
