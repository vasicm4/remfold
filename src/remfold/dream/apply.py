"""Apply dream operations to derived memory: validated, versioned and atomic.

All operations of one call run in one transaction, in order, each inside a
savepoint, and each sees the effect of the ones before it. Every change is
recorded with `changed_by='dream'`, the dream run's ID and the operation's
reason, and the run's `ops_applied` / `ops_rejected` are updated in the same
transaction.

An operation that cannot be applied (text not found, a path that exists...)
is rolled back on its own and recorded as rejected. With `strict=True` it
instead rolls back the whole call and raises `OpRejected`, so nothing at all
is written.

A split or merge never loses a fact: a source entry the proposed text drops
is added back verbatim, and the reason says how many. Nor can a file be
deleted whole on the strength of an outdated or partial view of it (`seen`).
"""

import json
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from pydantic import TypeAdapter

from remfold.core.chunking import chunk_markdown, is_list_item
from remfold.core.files import (
    ChangedBy,
    FileBatch,
    FileExists,
    FileStore,
    MemoryFile,
    MemoryFileError,
    Op,
    VersionConflict,
    normalize_path,
)
from remfold.dream.ops import AddOp, DeleteOp, MergeOp, Operation, SplitOp, UpdateOp

_OPERATION = TypeAdapter(Operation)
_HEADING = re.compile(r"^#{1,6}(\s|$)")


class OpRejected(Exception):
    """An operation could not be applied (strict mode: nothing was written)."""

    def __init__(self, index: int, op: Operation, error: str) -> None:
        super().__init__(f"operation {index} ({op.op}) rejected: {error}")
        self.index = index
        self.op = op
        self.error = error


@dataclass(frozen=True)
class OpOutcome:
    index: int
    op: Operation
    stage: str = "apply"
    files: list[tuple[str, int]] = field(default_factory=list)  # (path, version) written
    error: str | None = None

    @property
    def applied(self) -> bool:
        return self.error is None

    def record(self) -> dict[str, Any]:
        out = {"stage": self.stage, "index": self.index, **self.op.model_dump(mode="json")}
        if self.applied:
            out["files"] = [{"path": p, "version": v} for p, v in self.files]
        else:
            out["error"] = self.error
        return out


@dataclass(frozen=True)
class ApplyResult:
    outcomes: list[OpOutcome]

    @property
    def applied(self) -> list[OpOutcome]:
        return [o for o in self.outcomes if o.applied]

    @property
    def rejected(self) -> list[OpOutcome]:
        return [o for o in self.outcomes if not o.applied]


def parse_ops(raw: Sequence[dict[str, Any]]) -> list[Operation]:
    """Validate raw dicts as operations (raises pydantic.ValidationError)."""
    return [_OPERATION.validate_python(item) for item in raw]


_WORD = re.compile(r"[^\W_]+")  # letters and digits of any script
_NUMBER = re.compile(r"\d+")
_MARKER = re.compile(r"^([-*+]|\d{1,9}[.)])\s+")
# Thai, Lao, Burmese, Khmer, Chinese, Japanese, Korean: a run of letters is a
# phrase, not a word, so it has no stem.
_UNSPACED = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u2e80-\U0003ffff]")
KEPT_WORDS = 0.7
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "were",
        "which",
        "who",
        "will",
        "with",
    ]
)


def _entries(content: str) -> dict[str, str]:
    """A file's entries (chunks other than headings): whitespace-normalized ->
    as written, less any indentation. An entry stated twice is there once."""
    chunks = chunk_markdown(content, max_chars=len(content) + 2)  # long ones stay whole
    entries: dict[str, str] = {}
    for c in chunks:
        if not _HEADING.match(c.text):
            entries.setdefault(" ".join(c.text.split()), textwrap.dedent(c.text))
    return entries


def _words(text: str) -> set[str]:
    """Content words, crudely stemmed (first five letters: 'ingestion' ~ 'ingest')."""
    words = set()
    for w in _WORD.findall(text.lower().replace("'s", "")):
        if _UNSPACED.search(w):
            words.add(w)
        elif w not in _STOPWORDS and (len(w) > 2 or w.isdigit()):
            words.add(w[:5])
    return words


def _numbers(text: str) -> set[str]:
    return {n.lstrip("0") for n in _NUMBER.findall(text)}  # '02' is '2'


def _is_kept(entry: str, parts: Sequence[str]) -> bool:
    """Whether the parts keep `entry`: verbatim in one part, or with all its
    numbers and at least 70% of its content words across the parts. A split may
    reword an entry ('Atlas' -> 'Atlas Ingest') or spread it over two parts, but
    a changed date or amount is a lost fact."""
    # Whole words: 'May 1' is not in 'May 12'.
    verbatim = re.compile(rf"(?<!\w){re.escape(entry)}(?!\w)")
    if any(verbatim.search(" ".join(part.split())) for part in parts):
        return True
    entry, text = _MARKER.sub("", entry), " ".join(parts)
    if not _numbers(entry) <= _numbers(text):
        return False
    words = _words(entry)
    return bool(words) and len(words & _words(text)) >= KEPT_WORDS * len(words)


def _keep_lost_entries(
    source: str, parts: list[tuple[str, str]]
) -> tuple[list[tuple[str, str]], int]:
    """Append, verbatim, each source entry the parts do not keep to the part it
    overlaps most, so a split or merge never loses a fact. Returns the parts
    and how many entries were added back."""
    contents = [content for _, content in parts]
    lost = [text for entry, text in _entries(source).items() if not _is_kept(entry, contents)]
    for text in lost:
        words = _words(text)
        best = max(range(len(parts)), key=lambda i: len(words & _words(contents[i])))
        # A paragraph or code block needs a blank line, or it would join the
        # entry above it.
        sep = "\n" if is_list_item(text) else "\n\n"
        contents[best] = contents[best].rstrip("\n") + sep + text
    return [(path, c) for (path, _), c in zip(parts, contents, strict=True)], len(lost)


def _with_kept(reason: str, restored: int) -> str:
    if not restored:
        return reason
    return f"{reason} (kept {restored} source entr{'y' if restored == 1 else 'ies'} verbatim)"


class _Applier:
    def __init__(
        self, batch: FileBatch, dream_run_id: UUID, unseen: frozenset[str] = frozenset()
    ) -> None:
        self.batch = batch
        self.unseen = unseen  # paths that may not be deleted whole
        self.kw: dict[str, Any] = {"changed_by": ChangedBy.DREAM, "dream_run_id": dream_run_id}

    async def run(self, op: Operation) -> list[tuple[str, int]]:
        b, kw = self.batch, self.kw
        if isinstance(op, AddOp):
            f = await b.add(op.path, op.content, reason=op.reason, **kw)
            return [(f.path, f.version)]
        if isinstance(op, UpdateOp):
            f = await b.update(op.path, op.old_text, op.new_text, reason=op.reason, **kw)
            return [(f.path, f.version)]
        if isinstance(op, DeleteOp):
            if op.text is None and normalize_path(op.path) in self.unseen:
                raise VersionConflict(
                    f"{op.path!r} was not shown in full, or changed since; not deleting it whole"
                )
            f = await b.delete(op.path, op.text, reason=op.reason, **kw)
            return [(f.path, f.version)]
        if isinstance(op, SplitOp):
            return await self._split(op)
        if isinstance(op, MergeOp):
            return await self._merge(op)
        raise AssertionError(f"unknown operation {op!r}")

    async def _split(self, op: SplitOp) -> list[tuple[str, int]]:
        b, kw = self.batch, self.kw
        source = await b.read(op.source)
        parts, restored = _keep_lost_entries(
            source.content, [(normalize_path(p.path), p.content) for p in op.parts]
        )
        reason = _with_kept(op.reason, restored)
        for path, _ in parts:
            if path != source.path and await b.exists(path):
                raise FileExists(f"split part {path!r} already exists; choose a new path")
        written: list[tuple[str, int]] = []
        # Remove the source first when no part keeps its path, so a part may
        # turn it into a folder ('projects' -> 'projects/a.md').
        if source.path not in {p for p, _ in parts}:
            f = await b.delete(source.path, reason=f"split: {op.reason}", **kw)
            written.append((f.path, f.version))
        for path, content in parts:
            f = await b.write(path, content, reason=reason, op=Op.SPLIT, **kw)
            written.append((f.path, f.version))
        return written

    async def _merge(self, op: MergeOp) -> list[tuple[str, int]]:
        b, kw = self.batch, self.kw
        sources = [normalize_path(s) for s in op.sources]
        texts = [(await b.read(path)).content for path in sources]  # each source must exist
        target = normalize_path(op.target)
        # As for a split, an entry the merged text drops is kept, verbatim:
        # removing a stale fact is an update or delete, where it is explicit.
        [(_, content)], restored = _keep_lost_entries("\n\n".join(texts), [(target, op.content)])
        if target not in sources and await b.exists(target):
            raise FileExists(f"merge target {target!r} already exists and is not a source")
        written: list[tuple[str, int]] = []
        # Remove the other sources first, so the target may take a freed path.
        for path in sources:
            if path != target:
                f = await b.delete(path, reason=f"merged into {target}: {op.reason}", **kw)
                written.append((f.path, f.version))
        f = await b.write(
            target, content, reason=_with_kept(op.reason, restored), op=Op.MERGE, **kw
        )
        written.append((f.path, f.version))
        return written


async def apply_ops(
    files: FileStore,
    namespace: str,
    ops: Sequence[Operation],
    *,
    dream_run_id: UUID,
    strict: bool = False,
    batch: FileBatch | None = None,
    stage: str = "apply",
    seen: Sequence[MemoryFile] | None = None,
    numbers: Sequence[int] | None = None,
) -> ApplyResult:
    """Apply `ops` for a dream run. Pass `batch` to share the caller's transaction.
    `stage` labels the operations in the run's log ('apply', 'consolidate'), and
    `numbers` gives each its number there, if not its place in `ops`.

    `seen` is the files whose text the model was shown. When given, only those
    may be deleted whole, and only if they have not changed since."""
    if batch is None:
        async with files.batch(namespace) as own:
            return await apply_ops(
                files,
                namespace,
                ops,
                dream_run_id=dream_run_id,
                strict=strict,
                batch=own,
                stage=stage,
                seen=seen,
                numbers=numbers,
            )
    if batch.namespace != namespace:
        raise ValueError("the batch belongs to another namespace")
    await _check_run(batch, namespace, dream_run_id)

    unseen: frozenset[str] = frozenset()
    if seen is not None:
        known = {(f.path, f.content) for f in seen}
        live = await batch.list_files()
        unseen = frozenset(f.path for f in live if (f.path, f.content) not in known)
    applier = _Applier(batch, dream_run_id, unseen)
    outcomes: list[OpOutcome] = []
    for index, op in zip(numbers or range(len(ops)), ops, strict=True):
        try:
            async with batch.conn.transaction():  # a savepoint per operation
                written = await applier.run(op)
        except (MemoryFileError, ValueError) as exc:
            if strict:
                raise OpRejected(index, op, str(exc)) from exc
            outcomes.append(OpOutcome(index, op, stage, error=str(exc)))
            continue
        outcomes.append(OpOutcome(index, op, stage, files=written))

    result = ApplyResult(outcomes)
    await batch.conn.execute(
        "UPDATE dream_runs SET ops_applied = ops_applied || %s::jsonb, "
        "ops_rejected = ops_rejected || %s::jsonb WHERE id = %s",
        (
            json.dumps([o.record() for o in result.applied]),
            json.dumps([o.record() for o in result.rejected]),
            dream_run_id,
        ),
    )
    return result


async def _check_run(batch: FileBatch, namespace: str, dream_run_id: UUID) -> None:
    row = await (
        await batch.conn.execute(
            "SELECT namespace, status FROM dream_runs WHERE id = %s FOR UPDATE", (dream_run_id,)
        )
    ).fetchone()
    if row is None:
        raise ValueError(f"no dream run {dream_run_id}")
    if row[0] != namespace:
        raise ValueError(f"dream run {dream_run_id} belongs to another namespace")
    if row[1] != "running":
        raise ValueError(f"dream run {dream_run_id} is {row[1]}, not running")
