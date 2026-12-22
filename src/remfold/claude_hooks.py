"""Claude Code hooks: the parts of memory an MCP server cannot do on its own.

- `remfold hook session-start` (SessionStart): adds the memory prompt (usage
  instructions plus memory.md) to the session's context.
- `remfold hook session-end` (SessionEnd): logs the session's transcript as an
  episode, so it can be searched and dreamed over.

Both read the hook's JSON from stdin. They never block or fail the Claude Code
session: problems are reported on stderr and the exit code is always 0.

A resumed session ends again later with a longer transcript. Each episode
records how many transcript lines it covers, so only new lines are logged.
"""

import json
import logging
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from remfold.core.episodes import NewStep, Role
from remfold.plugins import cap_step

if TYPE_CHECKING:
    from psycopg import AsyncConnection

    from remfold.sdk.client import Remfold

log = logging.getLogger("remfold.hooks")

SOURCE = "claude-code"
HOOK_DB_TIMEOUT = 5.0
# Text the harness adds to user messages that is not the user speaking.
_HARNESS_PREFIXES = ("<command-name>", "<local-command-", "<command-message>")


@dataclass(frozen=True)
class TranscriptStep:
    role: Role
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    at: datetime | None = None


def _time_of(record: dict[str, Any]) -> datetime | None:
    try:
        at = datetime.fromisoformat(record["timestamp"])
    except (KeyError, TypeError, ValueError):
        return None
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def _text_of(content: Any) -> str:
    """Text from a message or tool-result content: a string or a list of blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, dict) and block.get("type") == "image":
                parts.append("[image]")
        return "\n".join(p for p in parts if p)
    return ""


def parse_transcript(lines: Iterable[str]) -> list[TranscriptStep]:
    """Steps from Claude Code transcript JSONL lines, in order.

    Keeps the main thread's user and assistant messages, tool calls and tool
    results. Skips thinking, subagent (sidechain) and meta records, harness
    bookkeeping, and lines that are not JSON.
    """
    steps: list[TranscriptStep] = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("type") not in ("user", "assistant"):
            continue
        if record.get("isSidechain") or record.get("isMeta"):
            continue
        message = record.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        found = _user_steps(content) if record["type"] == "user" else _assistant_steps(content)
        at = _time_of(record)
        steps.extend(replace(step, at=at) for step in found)
    return [s for s in steps if s.content.strip()]


def _user_steps(content: Any) -> list[TranscriptStep]:
    if isinstance(content, str):
        if content.lstrip().startswith(_HARNESS_PREFIXES):
            return []
        return [TranscriptStep(Role.USER, content)]
    out: list[TranscriptStep] = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text = str(block.get("text", ""))
            if not text.lstrip().startswith(_HARNESS_PREFIXES):
                out.append(TranscriptStep(Role.USER, text))
        elif block.get("type") == "tool_result":
            meta: dict[str, Any] = {"call_id": block.get("tool_use_id")}
            if block.get("is_error"):
                meta["is_error"] = True
            out.append(TranscriptStep(Role.TOOL_RESULT, _text_of(block.get("content")), meta))
    return out


def _assistant_steps(content: Any) -> list[TranscriptStep]:
    if isinstance(content, str):
        return [TranscriptStep(Role.ASSISTANT, content)]
    out: list[TranscriptStep] = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            out.append(TranscriptStep(Role.ASSISTANT, str(block.get("text", ""))))
        elif block.get("type") == "tool_use":
            name = str(block.get("name", "?"))
            body = {"tool": name, "arguments": block.get("input")}
            out.append(
                TranscriptStep(
                    Role.TOOL_CALL,
                    json.dumps(body, ensure_ascii=False, default=str),
                    {"tool": name, "call_id": block.get("id")},
                )
            )
    return out


# ---------------------------------------------------------------- hooks


async def _connect() -> "Remfold":
    from remfold.sdk.client import Remfold  # imported here so `--help` stays fast

    # libpq honours this for every connection, the migration check included.
    os.environ.setdefault("PGCONNECT_TIMEOUT", str(int(HOOK_DB_TIMEOUT)))
    return await Remfold.connect(run_worker=False, connect_timeout=HOOK_DB_TIMEOUT)


async def session_start(namespace: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """The SessionStart hook's output: the memory prompt as additional context."""
    memory = await _connect()
    try:
        prompt = await memory.memory_prompt(namespace)
    finally:
        await memory.close()
    return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": prompt}}


def read_transcript(payload: dict[str, Any]) -> list[str] | None:
    """The transcript's lines, or None if the payload names no readable file."""
    transcript = payload.get("transcript_path")
    if not payload.get("session_id") or not transcript or not Path(transcript).is_file():
        return None
    return read_lines(Path(transcript))


def read_lines(transcript: Path) -> list[str]:
    text = transcript.read_text(encoding="utf-8", errors="replace")
    # Not splitlines(): it also splits at U+2028, U+0085 and others, which JSON
    # may hold unescaped inside a string.
    lines = text.split("\n")
    return lines[:-1] if lines[-1] == "" else lines


async def session_end(namespace: str, payload: dict[str, Any], lines: list[str]) -> int:
    """Log the transcript's new lines as a closed episode. Returns the steps logged."""
    memory = await _connect()
    try:
        return await log_transcript(
            memory,
            namespace,
            str(payload["session_id"]),
            lines,
            {"cwd": payload.get("cwd"), "end_reason": payload.get("reason")},
        )
    finally:
        await memory.close()


async def logged_lines(conn: "AsyncConnection", namespace: str) -> dict[str, int]:
    """How many transcript lines of each Claude Code session are logged already."""
    rows = await (
        await conn.execute(
            """
            SELECT metadata->>'claude_session_id', max((metadata->>'transcript_lines')::int)
            FROM episodes
            WHERE namespace = %s AND metadata->>'source' = %s
              AND metadata ? 'claude_session_id' AND metadata ? 'transcript_lines'
            GROUP BY 1
            """,
            (namespace, SOURCE),
        )
    ).fetchall()
    return dict(rows)


async def log_transcript(
    memory: "Remfold",
    namespace: str,
    session_id: str,
    lines: list[str],
    metadata: dict[str, Any],
    *,
    dreamed: bool = False,
) -> int:
    """Log the lines of a session's transcript that are not logged yet, as one
    closed episode. Returns the number of steps logged."""
    async with memory.pool.connection() as conn, conn.transaction():
        # Held until the episode is stored: the hook and a backfill may get to
        # the same session at once, and both would find its lines not logged.
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended('remfold.transcript:' || %s, 0))",
            (f"{namespace}:{session_id}",),
        )
        start = (await logged_lines(conn, namespace)).get(session_id, 0)
        steps = parse_transcript(lines[start:])
        if not steps:
            return 0
        # One transaction: `transcript_lines` is only recorded together with
        # the steps it covers, so a hook killed part-way logs nothing and the
        # next session end logs the same lines again.
        await memory.episodes.log_episode(
            namespace,
            [
                NewStep(s.role, cap_step(memory.episodes.clean(s.content)), s.metadata, s.at)
                for s in steps
            ],
            {
                "source": SOURCE,
                "claude_session_id": session_id,
                "transcript_from": start,
                "transcript_lines": len(lines),
                **metadata,
            },
            dreamed=dreamed,
        )
    return len(steps)


def run_hook(event: str, namespace: str | None, stdin: str) -> int:
    """Entry point for `remfold hook <event>`. Always returns 0. Without a
    `namespace`, the one from settings is used."""
    import asyncio

    from remfold.config import get_settings

    try:
        payload = json.loads(stdin) if stdin.strip() else {}
    except ValueError:
        payload = {}
    try:
        namespace = namespace or get_settings().namespace  # may raise: bad settings
        if event == "session-start":
            out = asyncio.run(session_start(namespace, payload))
            if out:
                print(json.dumps(out))
        elif event == "session-end":
            lines = read_transcript(payload)
            if lines is None:
                print("remfold: no readable transcript_path; nothing logged", file=sys.stderr)
            else:
                logged = asyncio.run(session_end(namespace, payload, lines))
                print(f"remfold: logged {logged} step(s) to memory", file=sys.stderr)
        else:
            print(f"remfold hook: unknown event {event!r}", file=sys.stderr)
    except Exception as exc:  # never break the Claude Code session
        print(f"remfold hook {event}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0
