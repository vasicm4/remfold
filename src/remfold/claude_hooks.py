"""Hooks for Claude Code and other harnesses: the parts of memory an MCP server
cannot do on its own.

- `remfold hook session-start` (SessionStart): adds the memory prompt (usage
  instructions plus memory.md) to the session's context, and tells the user what
  dreams did since the last one. See `remfold.dream.notice`.
- `remfold hook user-prompt` (UserPromptSubmit): adds what memory files and
  earlier sessions say about the prompt, if anything is close enough to it. See `remfold.recall`.
- `remfold hook session-end` (SessionEnd): logs the session's transcript as an
  episode, so it can be searched and dreamed over.

- `remfold hook turn-end` (Stop): logs the agent's reply, with `--source`.

With `auto_dream`, the start and the end of a session also start a dream if one
is due. See `remfold.dream.auto`.

They read the hook's JSON from stdin. They never block or fail the session:
problems are reported on stderr and the exit code is always 0.

`--source codex`, or any other name, is for harnesses that are not Claude Code:
the session is logged turn by turn instead of from its transcript (see
`remfold.turns`). The names of the fields and events are those most harnesses
have taken over from Claude Code.

A resumed session ends again later with a longer transcript. Each episode
records how many transcript lines it covers, so only new lines are logged.
"""

import asyncio
import hashlib
import json
import logging
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from remfold.core.episodes import NewStep, Role, storable
from remfold.dream.auto import start_if_due
from remfold.plugins import cap_step, is_typed
from remfold.turns import TurnLog, reply_of, session_of

if TYPE_CHECKING:
    from psycopg import AsyncConnection

    from remfold.sdk.client import Remfold

log = logging.getLogger("remfold.hooks")

SOURCE = "claude-code"
HOOK_DB_TIMEOUT = 5.0
RECALL_TIMEOUT = 10.0  # the prompt waits for it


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
    at = at if at.tzinfo else at.replace(tzinfo=UTC)
    # A clock that was wrong: one date in the future would make every later
    # session look old to `remfold backfill`.
    return at if at.year >= 2000 and at <= datetime.now(UTC) + timedelta(minutes=5) else None


def with_dates(steps: list[TranscriptStep], fallback: datetime | None) -> list[TranscriptStep]:
    """`steps` where one without a date gets that of the step before it, the
    first ones that of the first with a date, and `fallback` if none has any."""
    at = next((s.at for s in steps if s.at), fallback)
    dated = []
    for step in steps:
        at = step.at or at
        dated.append(replace(step, at=at))
    return dated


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
    results. Skips thinking, subagent (sidechain) and meta records, summaries of
    a compacted session, harness bookkeeping, and lines that are not JSON.
    """
    steps: list[TranscriptStep] = []
    for line in lines:
        try:
            steps += _steps_of(json.loads(line))
        except (ValueError, RecursionError):  # not JSON, or nested without end
            continue
    return [s for s in steps if s.content.strip()]


def _steps_of(record: Any) -> list[TranscriptStep]:
    if not isinstance(record, dict):
        return []
    # The summary of a compacted session is the model's, of what is logged already.
    if any(record.get(k) for k in ("isSidechain", "isMeta", "isCompactSummary")):
        return []
    if record.get("type") == "attachment":
        found = _queued_steps(record.get("attachment"))
    elif record.get("type") in ("user", "assistant") and isinstance(record.get("message"), dict):
        content = record["message"].get("content")
        found = _user_steps(content) if record["type"] == "user" else _assistant_steps(content)
    else:
        return []
    at = _time_of(record)
    return [replace(step, at=at) for step in found]


def _queued_steps(attachment: Any) -> list[TranscriptStep]:
    """A prompt typed while the agent was working. The transcript has it only
    like this, and in the same way what other agents and tasks sent."""
    if not isinstance(attachment, dict) or attachment.get("type") != "queued_command":
        return []
    origin = attachment.get("origin")
    sender = origin.get("kind") if isinstance(origin, dict) else None
    if (
        attachment.get("commandMode", "prompt") != "prompt"
        or attachment.get("isMeta")
        or sender not in (None, "human")
    ):
        return []
    return _user_steps(attachment.get("prompt"))


def _user_steps(content: Any) -> list[TranscriptStep]:
    if isinstance(content, str):
        return [TranscriptStep(Role.USER, content)] if is_typed(content) else []
    out: list[TranscriptStep] = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text = str(block.get("text", ""))
            if is_typed(text):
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
    """The SessionStart hook's output: the memory prompt as additional context,
    and what there is to tell the user."""
    memory = await _connect()
    try:
        prompt = await memory.memory_prompt(namespace, cwd=payload.get("cwd"))
        notice = await _notice(memory, namespace, payload)
        async with memory.pool.connection() as conn:
            await start_if_due(conn, memory.settings, namespace)
    finally:
        await memory.close()
    out = _context(payload, "SessionStart", prompt)
    return out | {"systemMessage": notice} if notice else out


async def _notice(memory: "Remfold", namespace: str, payload: dict[str, Any]) -> str | None:
    """What dreams did, for the user. Never raises: the session needs its memory."""
    from remfold.dream.notice import attended, take_notice

    # After a compaction the session goes on, in the middle of the work.
    if not memory.settings.dream_notice or payload.get("source") == "compact":
        return None
    if payload.get("agent_id") or not attended():
        return None
    try:
        return await take_notice(memory.pool, namespace)
    except Exception as exc:
        print(f"remfold: no notice of dreams: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


async def user_prompt(
    namespace: str, payload: dict[str, Any], source: str | None = None
) -> dict[str, Any] | None:
    """The output of the hook before a prompt, or None if there is nothing to
    add. With a `source`, the prompt is logged too."""
    from remfold.config import get_settings
    from remfold.recall import connect, is_on, query_of, recall

    s = get_settings()
    prompt = payload.get("prompt")
    if payload.get("agent_id") or not isinstance(prompt, str):  # a subagent's
        return None
    if not source and (query_of(prompt) is None or not is_on(s)):
        return None
    async with asyncio.timeout(RECALL_TIMEOUT), await connect(s) as conn:
        if source and is_typed(prompt):
            try:
                await _turn_log(conn, namespace, payload, source).add(
                    Role.USER, prompt, payload.get("cwd")
                )
            except Exception as exc:  # recall may work all the same
                print(f"remfold: the prompt was not logged: {exc}", file=sys.stderr)
        text = await recall(
            conn,
            s,
            namespace,
            prompt,
            session_id=session_of(payload),
            transcript=payload.get("transcript_path"),
            cwd=payload.get("cwd"),
        )
    return _context(payload, "UserPromptSubmit", text) if text else None


def _context(payload: dict[str, Any], event: str, text: str) -> dict[str, Any]:
    """A hook's output that adds `text`. Harnesses call the events differently,
    and want theirs back."""
    name = payload.get("hook_event_name")
    return {
        "hookSpecificOutput": {
            "hookEventName": name if isinstance(name, str) and name else event,
            "additionalContext": text,
        }
    }


def _turn_log(
    conn: "AsyncConnection", namespace: str, payload: dict[str, Any], source: str
) -> TurnLog:
    from remfold.config import get_settings

    session = session_of(payload)
    if session is None:
        raise ValueError("the hook was given no session_id")
    return TurnLog(conn, namespace, source, session, redact_secrets=get_settings().redact_secrets)


async def turn_end(namespace: str, payload: dict[str, Any], source: str) -> None:
    """Log what the agent replied."""
    from remfold.config import get_settings
    from remfold.recall import connect

    reply = reply_of(payload)
    if reply is None or payload.get("agent_id"):
        return
    async with asyncio.timeout(RECALL_TIMEOUT), await connect(get_settings()) as conn:
        await _turn_log(conn, namespace, payload, source).add(
            Role.ASSISTANT, reply, payload.get("cwd")
        )


async def close_session(namespace: str, payload: dict[str, Any], source: str) -> None:
    """End a session that was logged turn by turn."""
    from remfold.config import get_settings
    from remfold.recall import connect

    async with asyncio.timeout(RECALL_TIMEOUT), await connect(get_settings()) as conn:
        await _turn_log(conn, namespace, payload, source).close()
        await start_if_due(conn, get_settings(), namespace)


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
    *lines, last = text.split("\n")
    if last:  # no line break: written only in part, or the file just ends so
        try:
            json.loads(last)
        except ValueError:
            return lines  # it counts as a new line once it is whole
        except RecursionError:
            pass
        lines.append(last)
    return lines


async def session_end(namespace: str, payload: dict[str, Any], lines: list[str]) -> int:
    """Log the transcript's new lines as a closed episode. Returns the steps logged."""
    memory = await _connect()
    try:
        logged = await log_transcript(
            memory,
            namespace,
            str(payload["session_id"]),
            lines,
            {"cwd": payload.get("cwd"), "end_reason": payload.get("reason")},
        )
        async with memory.pool.connection() as conn:
            await start_if_due(conn, memory.settings, namespace)
        return logged
    finally:
        await memory.close()


class TranscriptRewritten(ValueError):
    """The lines logged earlier are no longer in the transcript."""

    def __init__(self) -> None:
        super().__init__("rewritten since it was logged, so what is new in it can't be told")


@dataclass(frozen=True)
class Logged:
    """What is logged of a session: so many lines, of which the last had this hash."""

    lines: int = 0
    mark: str | None = None

    def start(self, lines: list[str]) -> int:
        """Where in the transcript the lines that are not logged yet begin."""
        if self.mark is None:  # nothing, or logged before there were marks
            return self.lines
        if len(lines) >= self.lines and _mark(lines[self.lines - 1]) == self.mark:
            return self.lines
        for number in range(len(lines), 0, -1):  # earlier lines were taken out
            if _mark(lines[number - 1]) == self.mark:
                return number
        raise TranscriptRewritten


def _mark(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8", "replace")).hexdigest()[:16]


async def logged_lines(conn: "AsyncConnection", namespace: str) -> dict[str, Logged]:
    """What is logged already of each Claude Code session."""
    rows = await (
        await conn.execute(
            """
            SELECT DISTINCT ON (metadata->>'claude_session_id') metadata->>'claude_session_id',
                   (metadata->>'transcript_lines')::int, metadata->>'transcript_mark'
            FROM episodes
            WHERE namespace = %s AND metadata->>'source' = %s
              AND metadata ? 'claude_session_id' AND metadata ? 'transcript_lines'
            ORDER BY 1, (metadata->>'logged_at') DESC NULLS LAST, 2 DESC
            """,
            (namespace, SOURCE),
        )
    ).fetchall()
    return {session: Logged(lines, mark) for session, lines, mark in rows}


async def log_transcript(
    memory: "Remfold",
    namespace: str,
    session_id: str,
    lines: list[str],
    metadata: dict[str, Any],
    *,
    dreamed: bool = False,
    undated: datetime | None = None,
) -> int:
    """Log the lines of a session's transcript that are not logged yet, as one
    closed episode. Returns the number of steps logged. `undated` is the date
    of a session that has none; without it, that is now."""
    session_id = storable(session_id)
    async with memory.pool.connection() as conn, conn.transaction():
        # Held until the episode is stored: the hook and a backfill may get to
        # the same session at once, and both would find its lines not logged.
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended('remfold.transcript:' || %s, 0))",
            (f"{namespace}:{session_id}",),
        )
        start = (await logged_lines(conn, namespace)).get(session_id, Logged()).start(lines)
        steps = with_dates(parse_transcript(lines[start:]), undated)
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
                "transcript_mark": _mark(lines[-1]),
                "logged_at": datetime.now(UTC).isoformat(),
                **metadata,
            },
            dreamed=dreamed,
        )
    return len(steps)


def run_hook(event: str, namespace: str | None, stdin: str, source: str | None = None) -> int:
    """Entry point for `remfold hook <event>`. Always returns 0. Without a
    `namespace`, the one from settings is used."""
    source = None if source == SOURCE else source
    from remfold.config import get_settings

    try:
        payload = json.loads(stdin) if stdin.strip() else {}
    except (ValueError, RecursionError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    try:
        namespace = namespace or get_settings().namespace  # may raise: bad settings
        if event in ("session-start", "user-prompt"):
            if event == "session-start":
                out = asyncio.run(session_start(namespace, payload))
            else:
                out = asyncio.run(user_prompt(namespace, payload, source))
            if out:
                print(json.dumps(out))
        elif event == "turn-end":
            if source:  # else the transcript is logged at the end
                asyncio.run(turn_end(namespace, payload, source))
        elif event == "session-end" and source:
            asyncio.run(close_session(namespace, payload, source))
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
