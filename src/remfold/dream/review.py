"""Look at a dream before it changes memory: show it, then approve or discard it.

A dream in review mode saves its operations as a proposal. What they would do
is worked out by applying them and rolling back, so the review shows what the
applier really does, not what the model asked for. Approving applies the same
operations to the same files, with no model call, so it writes what was shown.
"""

import difflib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from psycopg.rows import class_row

from remfold.core.files import FileBatch, FileStore, MemoryFile
from remfold.dream.apply import ApplyResult, OpRejected, apply_ops, parse_ops
from remfold.dream.runs import RUN_COLS, DreamRun

Stages = Sequence[tuple[str, Sequence[Any]]]  # (stage, operations), in order


class NoProposal(LookupError):
    pass


class StaleProposal(Exception):
    """Memory changed after the proposal was made; nothing was written."""

    def __init__(self, why: str) -> None:
        super().__init__(
            f"memory has changed since this dream was proposed ({why}); discard it with "
            "--redream, then dream again"
        )


@dataclass(frozen=True)
class FileChange:
    path: str
    before: str | None  # None: the dream creates the file
    after: str | None  # None: the dream removes it
    reasons: list[str]

    def diff(self) -> str:
        """The change as a unified diff, without the file header."""
        old, new = ((text or "").splitlines() for text in (self.before, self.after))
        return "\n".join(list(difflib.unified_diff(old, new, lineterm="", n=2))[2:])


@dataclass(frozen=True)
class Review:
    run: DreamRun
    changes: list[FileChange] = field(default_factory=list)
    stale: str | None = None  # why it can no longer be approved


def changes_between(
    before: Sequence[MemoryFile], after: Sequence[MemoryFile], results: Sequence[ApplyResult]
) -> list[FileChange]:
    old, new = ({f.path: f.content for f in files} for files in (before, after))
    reasons: dict[str, list[str]] = {}
    for outcome in (o for result in results for o in result.applied):
        for path, _version in outcome.files:
            reasons.setdefault(path, []).append(f"{outcome.op.op}: {outcome.op.reason}")
    return [
        FileChange(path, old.get(path), new.get(path), reasons.get(path, []))
        for path in sorted(old.keys() | new.keys())
        if old.get(path) != new.get(path)
    ]


def make_proposal(before: Sequence[MemoryFile], results: Sequence[ApplyResult]) -> dict[str, Any]:
    """The JSON for `dream_runs.proposal`: the operations that applied, and the
    files they touched as they were in `before`."""
    known = {f.path: [f.id, f.version] for f in before}
    applied = [o for result in results for o in result.applied]
    stages: dict[str, list[Any]] = {}
    for outcome in applied:
        stages.setdefault(outcome.stage, []).append(outcome.op.model_dump(mode="json"))
    return {
        "stages": [{"stage": stage, "ops": ops} for stage, ops in stages.items()],
        "base": {path: known.get(path) for o in applied for path, _version in o.files},
    }


async def pending_run(batch: FileBatch) -> DreamRun:
    cur = batch.conn.cursor(row_factory=class_row(DreamRun))
    await cur.execute(
        f"SELECT {RUN_COLS} FROM dream_runs WHERE namespace = %s AND status = 'proposed' "
        "FOR UPDATE",
        (batch.namespace,),
    )
    run = await cur.fetchone()
    if run is None:
        raise NoProposal(f"no dream is waiting for review in namespace {batch.namespace!r}")
    return run


async def apply_proposal(batch: FileBatch, run: DreamRun) -> list[ApplyResult]:
    """Apply the proposal exactly, or raise `StaleProposal`."""
    proposal = run.proposal or {"stages": [], "base": {}}
    live = {f.path: [f.id, f.version] for f in await batch.list_files()}
    if changed := [p for p, was in proposal["base"].items() if live.get(p) != was]:
        raise StaleProposal(", ".join(sorted(changed)))
    await batch.conn.execute("UPDATE dream_runs SET status = 'running' WHERE id = %s", (run.id,))
    results = []
    for stage in proposal["stages"]:
        try:
            ops = parse_ops(stage["ops"])
        except ValueError as exc:  # `remfold forget` took out a part they need
            raise StaleProposal("some of its text was forgotten") from exc
        try:
            results.append(
                await apply_ops(
                    batch.store,
                    batch.namespace,
                    ops,
                    dream_run_id=run.id,
                    strict=True,
                    batch=batch,
                    stage=stage["stage"],
                )
            )
        except OpRejected as exc:  # such as a new file where this one needs a folder
            raise StaleProposal(exc.error) from exc
    return results


async def review(files: FileStore, namespace: str) -> Review | None:
    """The dream waiting for review and what it would change, if there is one."""
    async with files.batch(namespace, dry_run=True) as batch:
        try:
            run = await pending_run(batch)
        except NoProposal:
            return None
        before = await batch.list_files()
        try:
            results = await apply_proposal(batch, run)
        except StaleProposal as exc:
            return Review(run, stale=str(exc))
        return Review(run, changes_between(before, await batch.list_files(), results))


async def approve(files: FileStore, namespace: str) -> DreamRun:
    """Write the waiting proposal to memory. All of it or, if a file it touches
    has changed since, nothing (`StaleProposal`)."""
    async with files.batch(namespace) as batch:
        run = await pending_run(batch)
        await apply_proposal(batch, run)
        await _mark_dreamed(batch, run.episodes_in)
        return await _finish(batch, run.id, "status = 'succeeded', proposal = NULL")


async def discard(files: FileStore, namespace: str, *, redream: bool = False) -> DreamRun:
    """Drop the waiting proposal. Its sessions count as dreamed, or the next
    dream would propose the same again, unless `redream` leaves them to it."""
    async with files.batch(namespace) as batch:
        run = await pending_run(batch)
        if not redream:
            await _mark_dreamed(batch, run.episodes_in)
        return await _finish(batch, run.id, "status = 'discarded'")


async def _mark_dreamed(batch: FileBatch, episodes: list[UUID]) -> None:
    await batch.conn.execute(
        "UPDATE episodes SET dreamed_at = now() WHERE id = ANY(%s) AND dreamed_at IS NULL",
        (episodes,),
    )


async def _finish(batch: FileBatch, run_id: UUID, change: str) -> DreamRun:
    cur = batch.conn.cursor(row_factory=class_row(DreamRun))
    await cur.execute(
        f"UPDATE dream_runs SET {change}, finished_at = now() WHERE id = %s RETURNING {RUN_COLS}",
        (run_id,),
    )
    run = await cur.fetchone()
    assert run is not None
    return run


# ---------------------------------------------------------------- text


def changes_text(changes: Sequence[FileChange]) -> str:
    parts = []
    for change in changes:
        what = "new file" if change.before is None else "removed" if change.after is None else ""
        lines = [f"=== {change.path}{f' ({what})' if what else ''}"]
        lines += [f"    {reason}" for reason in change.reasons]
        parts.append("\n".join([*lines, change.diff()]))
    return "\n\n".join(parts) or "No file would change."


def review_text(found: Review) -> str:
    run = found.run
    lines = [
        f"Dream {run.id}, proposed {run.finished_at or run.started_at:%Y-%m-%d %H:%M} from "
        f"{len(run.episodes_in)} session(s):",
        "",
    ]
    if found.stale:
        ops = [op for stage in (run.proposal or {}).get("stages", []) for op in stage["ops"]]
        lines += [f"  {op.get('op')}: {op.get('reason')}" for op in ops]
        return "\n".join([*lines, "", f"It can't be approved: {found.stale}."])
    return "\n".join([*lines, changes_text(found.changes), "", NEXT_STEPS])


NEXT_STEPS = """\
Memory has not changed yet.
  remfold review --approve            write these changes
  remfold review --discard            drop them; its sessions count as dreamed
  remfold review --discard --redream  drop them, and let the next dream read its sessions again"""
