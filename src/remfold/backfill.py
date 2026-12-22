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
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg

from remfold.claude_hooks import log_transcript, logged_lines, parse_transcript, read_lines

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
    first: datetime | None
    last: datetime | None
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
            except (ValueError, AttributeError):
                continue
            if isinstance(cwd, str):
                return cwd
    return None


async def _dreamed_until(memory: "Remfold", namespace: str) -> datetime | None:
    """When the latest session that a dream has read ended."""
    async with memory.pool.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT max(e.ended_at) FROM dream_runs r JOIN episodes e "
                "ON e.id = ANY(r.episodes_in) AND e.namespace = r.namespace "
                "WHERE r.namespace = %s AND r.status = 'succeeded'",
                (namespace,),
            )
        ).fetchone()
    return row[0] if row else None


def _scan(
    report: BackfillReport,
    logged: dict[str, int],
    until: datetime | None,
    project: Path | None,
    since: datetime | None,
) -> None:
    """Fill `report` with the sessions to log, oldest first, and those skipped."""
    root = project.expanduser().resolve() if project else None
    # Subagents' transcripts lie deeper. The hook does not log them either.
    for path in report.folder.glob("*/*.jsonl"):
        try:
            recent = time.time() - path.stat().st_mtime < RUNNING_SECONDS
            lines = read_lines(path)
        except OSError as exc:
            report.failed[path] = str(exc)
            continue
        cwd = _cwd(lines)
        if root and not (cwd and Path(cwd).is_relative_to(root)):
            continue
        start = logged.get(path.stem, 0)
        steps = parse_transcript(lines[start:])
        times = [step.at for step in steps if step.at]
        last = max(times, default=None)
        if since and last and last < since:
            continue
        if not steps:
            report.skipped["already logged" if start else "empty"] += 1
        elif recent:
            report.skipped["changed in the last hour, so maybe still running"] += 1
        else:
            old = bool(until and last and last < until)
            report.sessions.append(
                Session(path, path.stem, len(steps), min(times, default=None), last, cwd, old)
            )
    undated = datetime.min.replace(tzinfo=UTC)
    report.sessions.sort(key=lambda s: (s.last or undated, s.id))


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
    async with memory.pool.connection() as conn:
        logged = await logged_lines(conn, namespace)
    until = None if dream_old else await _dreamed_until(memory, namespace)
    await asyncio.to_thread(_scan, report, logged, until, project, since)

    if not dry_run:
        done = []
        for session in report.sessions:
            meta: dict[str, Any] = {"cwd": session.cwd, "end_reason": "backfill"}
            try:
                count = await log_transcript(
                    memory,
                    namespace,
                    session.id,
                    await asyncio.to_thread(read_lines, session.path),
                    meta,
                    dreamed=session.search_only,
                )
            except (OSError, psycopg.DataError) as exc:  # this session only
                report.failed[session.path] = str(exc)
                continue
            if count:  # else the hook got to it first
                done.append(session)
        report.sessions = done
    report.waiting = len(await memory.episodes.undreamed(namespace, limit=10_000))
    return report


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def report_text(report: BackfillReport) -> str:
    sessions = report.sessions
    if not sessions:
        lines = [f"No new sessions in {report.folder}."]
    else:
        verb = "Would log" if report.dry_run else "Logged"
        times = [t for s in sessions for t in (s.first, s.last) if t]
        span = f", {min(times):%Y-%m-%d} to {max(times):%Y-%m-%d}" if times else ""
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
                "what this memory has already dreamed (--dream-old dreams them too)."
            )
    lines += [f"Skipped {n:,}: {why}." for why, n in sorted(report.skipped.items())]
    lines += [f"Could not log {path}: {error}" for path, error in report.failed.items()]
    if report.dry_run and sessions:
        lines.append("Nothing has changed yet. Add --yes to log them.")
    elif report.waiting and not report.dry_run:
        lines.append(
            f"{_count(report.waiting, 'session')} waiting for `remfold dream`, "
            "which reads up to 50 at a time."
        )
    return "\n".join(lines)
