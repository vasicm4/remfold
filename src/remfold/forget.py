"""Remove something from memory for good: a text, a session or a whole namespace.

`delete_memory` only changes the current files. The text stays in the session
steps (which search returns), in the file history (which a rollback restores)
and in the dream log. `forget` erases it from all of them, in one transaction.

It works inside append-only tables, by opting in to `remfold.allow_purge` for
its transaction, and holds the namespace's dream lock: a dream under way has
already read the old text and would write it back.

There is no undo, so callers preview first (`dry_run`, the default). It is not
an agent tool either: the call itself would be logged, with the text in it.
"""

import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from remfold.core.episodes import EpisodeNotFound
from remfold.core.files import FileBatch, FileStore, MemoryFile, normalize_text
from remfold.core.index import summarize
from remfold.core.redact import Rewriter, SecretRedactor
from remfold.dream.notice import meta_key
from remfold.dream.pipeline import dream_lock
from remfold.dream.review import NoProposal, StaleProposal, apply_proposal, pending_run
from remfold.dream.runs import DreamRun

MARKER = "[forgotten]"

# What a forgotten session's row keeps. The hooks read these, Claude Code's to log
# only the new lines of a resumed session; without them it would log it all again.
SESSION_KEYS = frozenset(
    {
        "source",
        "claude_session_id",
        "session_id",
        "transcript_from",
        "transcript_lines",
        "transcript_mark",
        "logged_at",
        "continues",
    }
)
# Values the code depends on, never replaced even if they match the text.
_EPISODE_KEEP = SESSION_KEYS | {"closed_by"}
_OPS_KEEP = frozenset({"op", "stage"})


class ForgetRefused(ValueError):
    """Nothing was erased; the message says why."""


@dataclass
class ForgetReport:
    namespace: str
    dry_run: bool
    steps: int = 0
    sessions: int = 0
    file_versions: int = 0
    dreams: int = 0
    files: list[str] = field(default_factory=list)  # live files changed or removed
    paths_kept: list[str] = field(default_factory=list)  # paths that contain the text
    read_by: list[UUID] = field(default_factory=list)  # dreams that read the session
    derived: list[str] = field(default_factory=list)  # files those dreams changed
    proposal_dropped: bool = False  # the dream in review, which could bring it back
    masking: bool = False  # it looked for secrets, not for a text
    secrets: Counter[str] = field(default_factory=Counter)  # what was masked, by kind
    cache_entries: int = 0
    cache_error: str | None = None  # the database is done, the cache is not

    @property
    def found(self) -> bool:
        return bool(
            self.steps
            or self.sessions
            or self.file_versions
            or self.dreams
            or self.files
            or self.cache_entries
            or self.proposal_dropped
        )


# ---------------------------------------------------------------- matching


def _json_forms(text: str) -> set[str]:
    """`text` as it looks inside a JSON string, with and without `\\u` escapes."""
    return {json.dumps(text, ensure_ascii=ascii_)[1:-1] for ascii_ in (False, True)}


class Redactor(Rewriter):
    """Replaces every occurrence of a text, whatever its letter case.

    Tool calls are logged as JSON, and their arguments may hold JSON again, so
    the text's escaped forms, up to two levels deep, count as occurrences too.
    """

    def __init__(self, text: str) -> None:
        text = normalize_text(text).strip()
        if not text:
            raise ValueError("the text to forget must not be empty")
        if text.casefold() in MARKER:
            raise ValueError(f"cannot forget {text!r}: it is part of the marker {MARKER}")
        once = _json_forms(text)
        forms = {text} | once | {twice for form in once for twice in _json_forms(form)}
        longest_first = sorted(forms, key=lambda f: (-len(f), f))
        self._pattern = re.compile("|".join(map(re.escape, longest_first)), re.IGNORECASE)

    def text(self, value: str) -> str:
        return self._pattern.sub(lambda _: MARKER, value)


# ---------------------------------------------------------------- forgetting


async def forget(
    files: FileStore,
    namespace: str,
    *,
    text: str | None = None,
    session: UUID | None = None,
    secrets: bool = False,
    everything: bool = False,
    dry_run: bool = True,
) -> ForgetReport:
    """Erase one of `text`, `session`, `secrets` or `everything` from `namespace`.

    - `text` is replaced by `[forgotten]` wherever it was stored. The match is
      literal, in any letter case: a paraphrase is not found.
    - `session` loses its steps and summary. Facts that dreams took from it stay;
      the report names the dreams that read it and the files they changed.
    - `secrets` are masked wherever they were stored, as new steps are when they
      are logged. For what was logged before that, or with it turned off.
    - `everything` deletes every row of the namespace.

    With `dry_run` nothing changes, and the report says what would.
    """
    if (text is not None) + (session is not None) + secrets + everything != 1:
        raise ValueError("give exactly one of a text, a session, secrets or everything")
    report = ForgetReport(namespace, dry_run)
    if text is not None:
        work = partial(_forget_text, report=report, r=Redactor(text))
    elif secrets:
        redactor = SecretRedactor()
        report.masking = True
        report.secrets = redactor.found
        work = partial(_forget_text, report=report, r=redactor)
    elif session is not None:
        work = partial(_forget_session, report=report, session=session)
    else:
        work = partial(_forget_everything, report=report)

    if dry_run:
        async with files.batch(namespace) as batch:
            await work(batch)
        return report
    async with dream_lock(files.pool, namespace) as lock:
        if lock is None:
            raise ForgetRefused("a dream is running for this namespace; try again when it ends")
        async with files.batch(namespace) as batch:
            await batch.conn.execute("SET LOCAL remfold.allow_purge = 'on'")
            await work(batch)
    return report


async def _rewrite(
    conn: AsyncConnection,
    report: ForgetReport,
    select: str,
    update: str,
    redact: Callable[[tuple], tuple],
) -> int:
    """Pass each row of `select` (its first column is the ID) through `redact`
    and store those that change with `update`. Returns how many did."""
    changed: list[tuple] = []
    async with conn.cursor(name="remfold_forget") as cur:  # not all rows in memory at once
        await cur.execute(select, (report.namespace,))
        async for row in cur:
            new = redact(row[1:])
            if new != row[1:]:
                changed.append(
                    (*(Jsonb(v) if isinstance(v, dict | list) else v for v in new), row[0])
                )
    if changed and not report.dry_run:
        async with conn.cursor() as cur:
            await cur.executemany(update, changed)
    return len(changed)


async def _forget_text(batch: FileBatch, report: ForgetReport, r: Rewriter) -> None:
    conn = batch.conn

    def maybe(value: str | None) -> str | None:
        return None if value is None else r.text(value)

    report.steps = await _rewrite(
        conn,
        report,
        "SELECT id, content, metadata FROM steps WHERE namespace = %s ORDER BY id",
        # The embedding was made from the old text; the worker makes a new one.
        "UPDATE steps SET content = %s, metadata = %s, embedding = NULL WHERE id = %s",
        lambda row: (r.text(row[0]), r.json(row[1])),
    )
    report.sessions = await _rewrite(
        conn,
        report,
        "SELECT id, summary, metadata FROM episodes WHERE namespace = %s ORDER BY id",
        "UPDATE episodes SET summary = %s, metadata = %s WHERE id = %s",
        lambda row: (maybe(row[0]), r.json(row[1], _EPISODE_KEEP)),
    )
    report.file_versions = await _rewrite(
        conn,
        report,
        "SELECT v.id, v.content, v.reason FROM file_versions v "
        "JOIN memory_files f ON f.id = v.file_id WHERE f.namespace = %s ORDER BY v.id",
        "UPDATE file_versions SET content = %s, reason = %s WHERE id = %s",
        lambda row: (r.text(row[0]), r.text(row[1])),
    )
    old = await _pending_proposal(batch)

    def ops(value: Any) -> Any:
        # An edit names the text it replaces: a password alone, without the
        # name it was given in the file.
        value = r.json(value, _OPS_KEEP)
        return r.without_found(value) if isinstance(r, SecretRedactor) else value

    def in_proposal(proposal: dict[str, Any] | None) -> dict[str, Any] | None:
        # The operations and paths change as the files do, so what is left can
        # still be approved. The structure stays, whatever the text is.
        if proposal is None:
            return None
        stages = [{**stage, "ops": ops(stage["ops"])} for stage in proposal["stages"]]
        return {"stages": stages, "base": r.json(proposal["base"])}

    report.dreams = await _rewrite(
        conn,
        report,
        "SELECT id, ops_applied, ops_rejected, error, proposal FROM dream_runs "
        "WHERE namespace = %s ORDER BY id",
        "UPDATE dream_runs SET ops_applied = %s, ops_rejected = %s, error = %s, proposal = %s "
        "WHERE id = %s",
        lambda row: (
            ops(row[0]),
            ops(row[1]),
            maybe(row[2]),
            in_proposal(row[3]),
        ),
    )
    redacted = []
    for file in await batch.list_files():
        content = r.text(file.content)
        if content != file.content:
            redacted.append((file, content))
    report.files = [file.path for file, _ in redacted]
    if old:
        await _check_proposal(batch, report, r, old, in_proposal(old.proposal), redacted)
    if not report.dry_run:
        for file, content in redacted:
            await _replace_content(batch, file, content)
    rows = await (
        await conn.execute(
            "SELECT DISTINCT path FROM memory_files WHERE namespace = %s ORDER BY path",
            (report.namespace,),
        )
    ).fetchall()
    report.paths_kept = [path for (path,) in rows if r.found_in(path)]


async def _pending_proposal(batch: FileBatch) -> DreamRun | None:
    try:
        return await pending_run(batch)
    except NoProposal:
        return None


async def _check_proposal(
    batch: FileBatch,
    report: ForgetReport,
    r: Rewriter,
    run: DreamRun,
    proposal: dict[str, Any] | None,
    redacted: list[tuple[MemoryFile, str]],
) -> None:
    """Drop the waiting dream if approving it could still write the text, such
    as when an edit joins half of it to the half in the file, or if forgetting
    broke it. Its sessions, which no longer have the text, are dreamed again."""
    assert proposal is not None
    fresh = SecretRedactor() if isinstance(r, SecretRedactor) else r  # `r` keeps count
    changed = batch.changed
    async with batch.conn.transaction(force_rollback=True):
        for file, content in redacted:
            await _replace_content(batch, file, content)
        try:
            await apply_proposal(batch, replace(run, proposal=proposal))
            files = await batch.list_files()
            drop = any(fresh.found_in(f.content) for f in files)
        except StaleProposal:
            drop = proposal != run.proposal or bool(redacted)
    batch.changed = changed
    report.proposal_dropped = drop
    if drop and not report.dry_run:
        await _drop_proposal(batch.conn, run.id)


async def _drop_proposal(conn: AsyncConnection, run_id: UUID) -> None:
    await conn.execute(
        "UPDATE dream_runs SET status = 'discarded', proposal = NULL, ops_rejected = '[]' "
        "WHERE id = %s",
        (run_id,),
    )


async def _replace_content(batch: FileBatch, file: MemoryFile, content: str) -> None:
    """Change a live file in place: its latest version was redacted the same
    way, so there is no new version to record."""
    summary = summarize(content)
    await batch.conn.execute(
        "UPDATE memory_files SET content = %s, summary = %s WHERE id = %s",
        (content, summary, file.id),
    )
    await batch.store._rebuild_chunks(batch.conn, replace(file, content=content, summary=summary))
    batch.changed = True  # memory.md is generated again when the batch ends


async def _forget_session(batch: FileBatch, report: ForgetReport, session: UUID) -> None:
    conn, ns = batch.conn, report.namespace
    row = await (
        await conn.execute(
            "SELECT ended_at, metadata FROM episodes WHERE id = %s AND namespace = %s FOR UPDATE",
            (session, ns),
        )
    ).fetchone()
    if row is None:
        raise EpisodeNotFound(f"no session {session} in namespace {ns!r}")
    ended_at, metadata = row
    if ended_at is None:
        raise ForgetRefused(f"session {session} is still open; end it first")
    count = await (
        await conn.execute("SELECT count(*) FROM steps WHERE episode_id = %s", (session,))
    ).fetchone()
    report.sessions, report.steps = 1, count[0] if count else 0
    runs = await (
        await conn.execute(
            "SELECT id FROM dream_runs WHERE namespace = %s AND %s = ANY(episodes_in) "
            "AND status NOT IN ('proposed', 'discarded') ORDER BY started_at",
            (ns, session),
        )
    ).fetchall()
    report.read_by = [run_id for (run_id,) in runs]
    paths = await (
        await conn.execute(
            "SELECT DISTINCT f.path FROM file_versions v JOIN memory_files f ON f.id = v.file_id "
            "WHERE v.dream_run_id = ANY(%s) AND f.deleted_at IS NULL ORDER BY f.path",
            (report.read_by,),
        )
    ).fetchall()
    report.derived = [path for (path,) in paths]
    row = await (
        await conn.execute(
            "SELECT count(*) FROM dream_runs WHERE namespace = %s AND %s = ANY(episodes_in) "
            "AND status = 'proposed'",
            (ns, session),
        )
    ).fetchone()
    report.proposal_dropped = bool(row and row[0])
    if report.dry_run:
        return
    # What a dream proposed from the session is not in memory yet, and approving
    # it would write it. The dream's other sessions are left for the next one.
    await conn.execute(
        "UPDATE dream_runs SET status = 'discarded', proposal = NULL, ops_rejected = '[]' "
        "WHERE namespace = %s AND %s = ANY(episodes_in) AND status IN ('proposed', 'discarded')",
        (ns, session),
    )
    kept = {k: v for k, v in metadata.items() if k in SESSION_KEYS} | {"forgotten": True}
    await conn.execute("DELETE FROM steps WHERE episode_id = %s", (session,))
    await conn.execute(
        "UPDATE episodes SET summary = NULL, metadata = %s, "
        "dreamed_at = coalesce(dreamed_at, now()) WHERE id = %s",
        (Jsonb(kept), session),
    )


async def _forget_everything(batch: FileBatch, report: ForgetReport) -> None:
    conn, ns = batch.conn, report.namespace
    # Locked first: a session still being logged waits, then finds itself gone,
    # rather than adding a step to an episode about to be deleted.
    rows = await (
        await conn.execute("SELECT id FROM episodes WHERE namespace = %s FOR UPDATE", (ns,))
    ).fetchall()
    sessions = [episode_id for (episode_id,) in rows]
    report.sessions = len(sessions)
    report.files = [f.path for f in await batch.list_files()]
    counts = await (
        await conn.execute(
            "SELECT (SELECT count(*) FROM steps WHERE episode_id = ANY(%(ids)s)), "
            "(SELECT count(*) FROM file_versions v JOIN memory_files f ON f.id = v.file_id "
            " WHERE f.namespace = %(ns)s), "
            "(SELECT count(*) FROM dream_runs WHERE namespace = %(ns)s)",
            {"ids": sessions, "ns": ns},
        )
    ).fetchone()
    assert counts is not None
    report.steps, report.file_versions, report.dreams = counts
    if report.dry_run:
        return
    await conn.execute(
        "DELETE FROM file_versions WHERE file_id IN "
        "(SELECT id FROM memory_files WHERE namespace = %s)",
        (ns,),
    )
    await conn.execute("DELETE FROM memory_files WHERE namespace = %s", (ns,))  # and its chunks
    await conn.execute("DELETE FROM dream_runs WHERE namespace = %s", (ns,))
    await conn.execute("DELETE FROM remfold_meta WHERE key = %s", (meta_key(ns),))
    await conn.execute("DELETE FROM steps WHERE episode_id = ANY(%s)", (sessions,))
    await conn.execute("DELETE FROM episodes WHERE id = ANY(%s)", (sessions,))


# ---------------------------------------------------------------- report


def _count(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def report_text(report: ForgetReport, *, cache_path: str | None = None) -> str:
    """The report for `remfold forget`. `cache_path` is named when the cache
    was left alone."""
    # In a path or a setting's name there may be a secret too.
    shown = SecretRedactor().text if report.masking else str
    if not report.found:
        lines = [f"Nothing to forget in namespace {report.namespace}."]
    else:
        lines = [
            f"{'Would erase' if report.dry_run else 'Erased'} from namespace {report.namespace}:",
            f"  {_count(report.steps, 'step')}, {_count(report.sessions, 'session record')}",
            f"  {_count(len(report.files), 'memory file')}, "
            f"{_count(report.file_versions, 'file version')}",
            f"  {_count(report.dreams, 'dream record')}, "
            f"{_count(report.cache_entries, 'cached model reply', 'cached model replies')}",
        ]
        lines += [f"  file {shown(path)}" for path in report.files]
    if report.secrets:
        lines.append("Secrets found, counting every copy:")
        lines += [f"  {shown(kind)}: {n}" for kind, n in sorted(report.secrets.items())]
    if report.paths_kept:
        lines.append("Not changed, the text is in the path itself:")
        lines += [f"  {shown(path)}" for path in report.paths_kept]
    if report.read_by:
        lines.append("Facts from this session may remain. Dreams that read it:")
        lines += [f"  {run_id}" for run_id in report.read_by]
        lines.append("and the files they changed:")
        lines += [f"  {path}" for path in report.derived] or ["  (none)"]
    if report.proposal_dropped:
        verb = "Would discard" if report.dry_run else "Discarded"
        lines.append(f"{verb} the dream waiting for review. Dream again to replace it.")
    if cache_path and report.found:
        lines.append(f"Not changed: cached model replies in {cache_path}")
    if report.cache_error:
        lines.append(f"The cache of model replies was NOT cleaned: {report.cache_error}")
    if report.found and report.dry_run:
        lines.append("Nothing has changed yet. Add --yes to erase; there is no undo.")
    return "\n".join(lines)
