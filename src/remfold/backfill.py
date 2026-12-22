"""Log the Claude Code sessions from before Remfold was set up.

Claude Code keeps a transcript of every session, so a new install need not
start with an empty memory. A session is logged as the session-end hook would
have, with the times it really happened, and what is logged already is skipped:
a backfill can be run again, and next to the hook.
"""

import asyncio
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg

from remfold.claude_hooks import (
    Logged,
    TranscriptRewritten,
    log_transcript,
    logged_lines,
    parse_transcript,
    read_lines,
    with_dates,
)
from remfold.core.episodes import storable
from remfold.dream.pipeline import dream_lock

if TYPE_CHECKING:
    from remfold.sdk.client import Remfold

# A transcript written to this recently may belong to a session still running,
# which the hook logs whole when it ends.
RUNNING_SECONDS = 3600


@dataclass(frozen=True)
class Session:
    """The part of a transcript that is not logged yet."""

    path: Path
    id: str
    steps: int
    first: datetime
    last: datetime
    written: datetime  # when the file was last changed
    cwd: str | None
    search_only: bool = False


@dataclass
class BackfillReport:
    namespace: str
    folder: Path
    dry_run: bool
    sessions: list[Session] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)  # why -> how many
    failed: dict[Path, str] = field(default_factory=dict)
    waiting: int = 0  # sessions the next dreams will read


def claude_projects_dir() -> Path:
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    return (Path(base).expanduser() if base else Path.home() / ".claude") / "projects"


def _cwd(lines: list[str]) -> str | None:
    """The folder the session was started in."""
    for line in lines:
        if '"cwd"' in line:
            try:
                cwd = json.loads(line).get("cwd")
            except (ValueError, AttributeError, RecursionError):
                continue
            if isinstance(cwd, str):
                return cwd
    return None


def _is_in(cwd: str | None, project: Path) -> bool:
    """Whether `cwd` is `project` or below it, also when either is a link."""
    if not cwd:
        return False
    given = Path(os.path.abspath(project.expanduser()))
    return Path(cwd).is_relative_to(given) or Path(cwd).resolve().is_relative_to(given.resolve())


async def _dreamed_until(memory: "Remfold", namespace: str) -> datetime | None:
    """When the latest session ended that a dream took facts from, or proposed
    to. A failed dream counts if it had written them before it failed."""
    async with memory.pool.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT max(e.ended_at) FROM dream_runs r JOIN episodes e "
                "ON e.id = ANY(r.episodes_in) AND e.namespace = r.namespace "
                "WHERE r.namespace = %s AND e.ended_at <= now() "
                "AND r.status IN ('succeeded', 'failed', 'running', 'proposed')",
                (namespace,),
            )
        ).fetchone()
    return row[0] if row else None


def _transcripts(report: BackfillReport) -> dict[str, tuple[Path, float, list[str]]]:
    """The file, its time and its lines, by session ID."""
    found: dict[str, tuple[Path, float, list[str]]] = {}
    # One folder per project, or a project's own folder. Subagents' transcripts
    # lie deeper; the hook does not log them either.
    folders = [report.folder, *sorted(p for p in report.folder.iterdir() if p.is_dir())]
    for folder in folders:
        try:
            paths = sorted(p for p in folder.iterdir() if p.suffix == ".jsonl")
        except OSError as exc:
            report.failed[folder] = str(exc)
            continue
        for path in paths:
            try:
                if path.exists() and not path.is_file():  # reading a pipe would never end
                    continue
                modified, lines = path.stat().st_mtime, read_lines(path)
            except OSError as exc:
                report.failed[path] = str(exc)
                continue
            session = storable(path.stem)
            if session in found:  # a link, or a copy: the longest has it all
                report.skipped["the same session as another file"] += 1
                if len(lines) <= len(found[session][2]):
                    continue
            found[session] = (path, modified, lines)
    return found


def _scan(
    report: BackfillReport,
    logged: dict[str, Logged],
    until: datetime | None,
    project: Path | None,
    since: datetime | None,
) -> None:
    """Fill `report` with the sessions to log, oldest first, and those skipped."""
    now = time.time()
    for session, (path, modified, lines) in _transcripts(report).items():
        cwd = _cwd(lines)
        if project and not _is_in(cwd, project):
            continue
        before = logged.get(session, Logged())
        try:
            new = lines[before.start(lines) :]
        except TranscriptRewritten as exc:
            report.skipped[str(exc)] += 1
            continue
        written = datetime.fromtimestamp(min(modified, now), UTC)
        steps = with_dates(parse_transcript(new), written)
        times = [step.at or written for step in steps]
        last = max(times, default=None)
        if since and last and last < since:
            continue
        if not last:
            report.skipped["already logged" if before.lines else "empty"] += 1
        elif 0 <= now - modified < RUNNING_SECONDS:
            report.skipped["changed in the last hour, so maybe still running"] += 1
        else:
            old = bool(until and last < until)
            report.sessions.append(
                Session(path, session, len(steps), min(times), last, written, cwd, old)
            )
    report.sessions.sort(key=lambda s: (s.last, s.id))


async def backfill(
    memory: "Remfold",
    namespace: str,
    folder: Path,
    *,
    project: Path | None = None,
    since: datetime | None = None,
    dream_old: bool = False,
    dry_run: bool = True,
) -> BackfillReport:
    """Log the transcripts in `folder` (one subfolder per project) that are not
    logged yet, oldest first. With `dry_run`, the default, only report them.

    `project` keeps the sessions run in that folder or below, and `since` those
    active since then.

    A dream takes what it reads for the newest facts. So once a namespace has
    dreamed, sessions older than those it dreamed are logged for search only,
    or what they say could replace something newer. `dream_old` dreams them too.
    """
    if not await asyncio.to_thread(folder.is_dir):
        raise ValueError(f"no such folder: {folder}")
    report = BackfillReport(namespace, folder, dry_run)

    async def scan() -> None:
        async with memory.pool.connection() as conn:
            logged = await logged_lines(conn, namespace)
        until = None if dream_old else await _dreamed_until(memory, namespace)
        await asyncio.to_thread(_scan, report, logged, until, project, since)

    if dry_run:
        await scan()
    else:
        # A dream under way may be reading newer sessions than those here, which
        # would then count as not older than anything dreamed.
        async with dream_lock(memory.pool, namespace) as lock:
            if lock is None:
                raise ValueError("a dream is running for this namespace; try again when it ends")
            await scan()
            await _log(memory, report)
    report.waiting = len(await memory.episodes.undreamed(namespace, limit=10_000))
    return report


async def _log(memory: "Remfold", report: BackfillReport) -> None:
    done = []
    for session in report.sessions:
        meta: dict[str, Any] = {"cwd": session.cwd, "end_reason": "backfill"}
        try:
            count = await log_transcript(
                memory,
                report.namespace,
                session.id,
                await asyncio.to_thread(read_lines, session.path),
                meta,
                dreamed=session.search_only,
                undated=session.written,
            )
        except (OSError, ValueError, RecursionError, psycopg.DataError) as exc:  # this one only
            report.failed[session.path] = str(exc)
            continue
        if count:  # else the hook got to it first
            done.append(replace(session, steps=count))
    report.sessions = done


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def report_text(report: BackfillReport) -> str:
    sessions = report.sessions
    if not sessions:
        lines = [f"No new sessions in {report.folder}."]
    else:
        verb = "Would log" if report.dry_run else "Logged"
        first, last = min(s.first for s in sessions), max(s.last for s in sessions)
        span = f", {first:%Y-%m-%d} to {last:%Y-%m-%d}"
        lines = [
            f"{verb} from {report.folder} into namespace {report.namespace}:",
            f"  {_count(len(sessions), 'session')}, "
            f"{_count(sum(s.steps for s in sessions), 'step')}{span}",
        ]
        projects = Counter(s.cwd or "(unknown folder)" for s in sessions)
        lines += [f"  {n:>5} in {cwd}" for cwd, n in projects.most_common()]
        if old := sum(s.search_only for s in sessions):
            lines.append(
                f"{_count(old, 'session')} can be searched but will not be dreamed: older than "
                "what this memory has already dreamed."
            )
            if report.dry_run:
                lines.append("  Add --dream-old to dream them too. It can't be done afterwards.")
    lines += [f"Skipped {n:,}: {why}." for why, n in sorted(report.skipped.items())]
    lines += [f"Could not log {path}: {error}" for path, error in report.failed.items()]
    if report.dry_run and sessions:
        lines.append("Nothing has changed yet. Add --yes to log them.")
    elif report.waiting and not report.dry_run:
        lines.append(
            f"{_count(report.waiting, 'session')} waiting for `remfold dream`, "
            "which reads up to 50 at a time."
        )
    return storable("\n".join(lines))  # a file's name may not be valid text
