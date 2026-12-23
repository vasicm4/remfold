"""Derived memory as a virtual file tree of markdown files.

Every change goes through one transaction that:

1. takes a per-namespace lock, so writes to one user's memory never interleave;
2. bumps the file's `version` and records the new content in `file_versions`,
   with who made the change (`agent`, `dream` or `user`) and why;
3. rebuilds the file's searchable `memory_chunks`, reusing the embedding of
   any chunk whose text did not change.

The embedding worker fills in embeddings for the new chunks afterwards, as it
does for episode steps; pass `EmbeddingWorker.notify` as `on_write`.

A deleted file keeps its row and history. Creating the same path again starts
a new row at version 1; `history()` follows a path across both.

The `memory.md` index (see `remfold.core.index`) is regenerated in the same
transaction as every write. It is a row of its own, readable like any file but
never written directly, with no history and no chunks.
"""

import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from psycopg import AsyncConnection, Rollback
from psycopg.rows import class_row
from psycopg_pool import AsyncConnectionPool

from remfold.core.chunking import chunk_markdown, is_list_item
from remfold.core.index import EMPTY_INDEX, INDEX_PATH, is_reserved, render_index, summarize


class ChangedBy(StrEnum):
    AGENT = "agent"
    DREAM = "dream"
    USER = "user"


class Op(StrEnum):
    ADD = "add"
    UPDATE = "update"
    DELETE = "delete"
    SPLIT = "split"
    MERGE = "merge"
    ROLLBACK = "rollback"


# ---------------------------------------------------------------- errors


class MemoryFileError(Exception):
    """Base for errors an agent can act on; the message says what to change."""


class InvalidPath(MemoryFileError, ValueError):
    pass


class FileNotFound(MemoryFileError, LookupError):
    pass


class FileExists(MemoryFileError):
    pass


class TextNotFound(MemoryFileError, LookupError):
    pass


class AmbiguousText(MemoryFileError):
    pass


class VersionConflict(MemoryFileError):
    pass


class FileTooLarge(MemoryFileError, ValueError):
    pass


# ---------------------------------------------------------------- records


@dataclass(frozen=True)
class MemoryFile:
    id: int
    namespace: str
    path: str
    content: str
    summary: str
    version: int
    created_at: datetime
    updated_at: datetime
    deleted_at: datetime | None

    @property
    def is_deleted(self) -> bool:
        return self.deleted_at is not None


@dataclass(frozen=True)
class FileVersion:
    file_id: int
    path: str
    version: int
    content: str
    op: Op
    changed_by: ChangedBy
    reason: str
    dream_run_id: UUID | None
    created_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "op", Op(self.op))
        object.__setattr__(self, "changed_by", ChangedBy(self.changed_by))


@dataclass(frozen=True)
class StoredChunk:
    id: int
    file_id: int
    line_start: int
    line_end: int
    text: str
    embedded: bool


# ---------------------------------------------------------------- validation

MAX_PATH_CHARS = 255
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def normalize_path(path: str) -> str:
    """Check a memory path and return its canonical form.

    Paths are relative, '/'-separated and case-sensitive. A leading '/' is
    dropped, since agents often write one. '.', '..', empty segments,
    backslashes and control characters are refused.
    """
    p = path.strip().lstrip("/")
    if not p:
        raise InvalidPath("path must not be empty")
    if len(p) > MAX_PATH_CHARS:
        raise InvalidPath(f"path is longer than {MAX_PATH_CHARS} characters")
    if _CONTROL.search(p) or "\\" in p:
        raise InvalidPath(f"path {path!r} contains a backslash or control character")
    if ".." in p:
        raise InvalidPath(f"path {path!r} must not contain '..'")
    for segment in p.split("/"):
        if not segment:
            raise InvalidPath(f"path {path!r} has an empty segment (a '//' or trailing '/')")
        if segment == "." or segment != segment.strip():
            raise InvalidPath(f"path {path!r} has an invalid segment {segment!r}")
    return p


def normalize_text(text: str) -> str:
    """Unix line endings; NUL refused (Postgres text cannot hold it)."""
    if "\x00" in text:
        raise ValueError("text must not contain NUL characters")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_content(content: str) -> str:
    """File content as stored: no leading or trailing blank lines, one final newline."""
    body = normalize_text(content).strip("\n")
    return body + "\n" if body.strip() else ""


def _check_namespace(namespace: str) -> None:
    if not namespace or not namespace.strip():
        raise ValueError("namespace must be a non-empty string")


def _check_reason(reason: str) -> str:
    reason = normalize_text(reason).strip()
    if not reason:
        raise ValueError("a reason is required for every change to memory")
    return reason


def find_once(content: str, text: str, what: str = "text") -> tuple[int, int]:
    """(start, end) of the only occurrence of `text` in `content`.

    An exact match is tried first, then the text without surrounding
    whitespace, since models often add or drop a trailing newline.
    """
    for needle in dict.fromkeys((text, text.strip())):
        if not needle:
            continue
        count = content.count(needle)
        if count == 1:
            start = content.index(needle)
            return start, start + len(needle)
        if count > 1:
            raise AmbiguousText(
                f"the {what} occurs {count} times in the file; include more of the "
                "surrounding text so it matches exactly once"
            )
    raise TextNotFound(f"the {what} was not found in the file; fetch the file and copy it exactly")


def remove_text(content: str, start: int, end: int) -> str:
    """Remove content[start:end]; if that was whole lines, remove their line break too."""
    whole_lines = (start == 0 or content[start - 1] == "\n") and (
        end == len(content) or content[end] == "\n" or content[end - 1] == "\n"
    )
    if whole_lines and end < len(content) and content[end - 1] != "\n":
        end += 1
    return content[:start] + content[end:]


# ---------------------------------------------------------------- store

_FILE_COLS = "id, namespace, path, content, summary, version, created_at, updated_at, deleted_at"

_REBUILD_CHUNKS = """
WITH old AS (
    DELETE FROM memory_chunks WHERE file_id = %(fid)s RETURNING text, embedding
),
new AS (
    SELECT * FROM unnest(%(starts)s::int[], %(ends)s::int[], %(texts)s::text[])
        AS n(line_start, line_end, text)
)
INSERT INTO memory_chunks (file_id, namespace, line_start, line_end, text, embedding)
SELECT %(fid)s, %(ns)s, n.line_start, n.line_end, n.text,
       (SELECT o.embedding FROM old o
        WHERE o.text = n.text AND o.embedding IS NOT NULL LIMIT 1)
FROM new n
"""

ContentChange = Callable[[MemoryFile | None], str | None]
"""Given the live file (or None), the new content, or None to delete the file."""


class FileStore:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        *,
        on_write: Callable[[], None] | None = None,
        max_file_chars: int = 100_000,
    ) -> None:
        self.pool = pool
        self.on_write = on_write
        self.max_file_chars = max_file_chars

    # ------------------------------------------------------------ reads

    async def read(self, namespace: str, path: str) -> MemoryFile:
        """The live file at `path`."""
        path = normalize_path(path)
        async with self.pool.connection() as conn:
            file = await self._live(conn, namespace, path)
        if file is None:
            raise FileNotFound(f"no memory file at {path!r}")
        return file

    async def index(self, namespace: str) -> str:
        """The `memory.md` text for `namespace` (a placeholder if it has no files yet)."""
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT content FROM memory_files "
                    "WHERE namespace = %s AND path = %s AND deleted_at IS NULL",
                    (namespace, INDEX_PATH),
                )
            ).fetchone()
        return row[0] if row else EMPTY_INDEX

    async def list_files(self, namespace: str, prefix: str = "") -> list[MemoryFile]:
        """Live files, sorted by path, without the index. `prefix` is a folder
        ('projects') or the start of a path."""
        prefix = prefix.strip().lstrip("/")
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(MemoryFile))
            await cur.execute(
                f"""
                SELECT {_FILE_COLS} FROM memory_files
                WHERE namespace = %s AND deleted_at IS NULL AND path <> %s
                  AND left(path, length(%s::text)) = %s::text
                ORDER BY path
                """,
                (namespace, INDEX_PATH, prefix, prefix),
            )
            return await cur.fetchall()

    async def history(self, namespace: str, path: str) -> list[FileVersion]:
        """Every version ever stored at `path`, oldest first, across deletes."""
        path = normalize_path(path)
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(FileVersion))
            await cur.execute(
                """
                SELECT v.file_id, f.path, v.version, v.content, v.op, v.changed_by,
                       v.reason, v.dream_run_id, v.created_at
                FROM file_versions v JOIN memory_files f ON f.id = v.file_id
                WHERE f.namespace = %s AND f.path = %s
                ORDER BY v.id
                """,
                (namespace, path),
            )
            return await cur.fetchall()

    async def chunks(self, namespace: str, path: str) -> list[StoredChunk]:
        """The searchable chunks of the live file at `path`, in file order."""
        file = await self.read(namespace, path)
        async with self.pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(StoredChunk))
            await cur.execute(
                """
                SELECT id, file_id, line_start, line_end, text, embedding IS NOT NULL AS embedded
                FROM memory_chunks WHERE file_id = %s ORDER BY line_start
                """,
                (file.id,),
            )
            return await cur.fetchall()

    # ------------------------------------------------------------ writes

    @asynccontextmanager
    async def batch(self, namespace: str, *, dry_run: bool = False) -> AsyncIterator["FileBatch"]:
        """Several changes in one transaction under the namespace lock.

        The index is regenerated once at the end, and nothing is visible to
        others until the block exits. An exception rolls every change back.
        `FileBatch.conn` is the transaction's connection, for writing other
        rows (such as a dream run's bookkeeping) atomically with the files.

        With `dry_run` everything is rolled back at the end, to see inside the
        block what the changes would do.
        """
        _check_namespace(namespace)
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await self._lock_namespace(conn, namespace)
                batch = FileBatch(self, conn, namespace)
                yield batch
                if dry_run:
                    raise Rollback  # ends the transaction, and stops here
                if batch.changed:
                    await self._after_change(conn, namespace)
            if batch.changed and self.on_write and not dry_run:
                self.on_write()

    async def add(self, namespace: str, path: str, content: str, **kwargs: Any) -> MemoryFile:
        """Create the file, or append `content` to it on a new line. See `FileBatch.add`."""
        async with self.batch(namespace) as b:
            return await b.add(path, content, **kwargs)

    async def write(self, namespace: str, path: str, content: str, **kwargs: Any) -> MemoryFile:
        """Replace the whole file (creating it unless `create=False`). See `FileBatch.write`."""
        kwargs.setdefault("changed_by", ChangedBy.USER)
        async with self.batch(namespace) as b:
            return await b.write(path, content, **kwargs)

    async def update(
        self, namespace: str, path: str, old_text: str, new_text: str, **kwargs: Any
    ) -> MemoryFile:
        """Replace the one occurrence of `old_text`. See `FileBatch.update`."""
        async with self.batch(namespace) as b:
            return await b.update(path, old_text, new_text, **kwargs)

    async def delete(
        self, namespace: str, path: str, text: str | None = None, **kwargs: Any
    ) -> MemoryFile:
        """Remove `text`, or the whole file when it is None. See `FileBatch.delete`."""
        async with self.batch(namespace) as b:
            return await b.delete(path, text, **kwargs)

    # ------------------------------------------------------------ internals

    async def _live(
        self, conn: AsyncConnection, namespace: str, path: str, *, lock: bool = False
    ) -> MemoryFile | None:
        cur = conn.cursor(row_factory=class_row(MemoryFile))
        await cur.execute(
            f"SELECT {_FILE_COLS} FROM memory_files "
            "WHERE namespace = %s AND path = %s AND deleted_at IS NULL"
            + (" FOR UPDATE" if lock else ""),
            (namespace, path),
        )
        return await cur.fetchone()

    async def _after_change(self, conn: AsyncConnection, namespace: str) -> None:
        """Regenerate the index, inside the write transaction and under its lock."""
        rows = await (
            await conn.execute(
                "SELECT path, summary FROM memory_files "
                "WHERE namespace = %s AND deleted_at IS NULL AND path <> %s",
                (namespace, INDEX_PATH),
            )
        ).fetchall()
        text = render_index([(path, summary) for path, summary in rows])
        updated = await conn.execute(
            """
            UPDATE memory_files SET content = %s, version = version + 1, updated_at = now()
            WHERE namespace = %s AND path = %s AND deleted_at IS NULL AND content <> %s
            """,
            (text, namespace, INDEX_PATH, text),
        )
        if updated.rowcount == 0:
            await conn.execute(
                """
                INSERT INTO memory_files (namespace, path, content)
                SELECT %s, %s, %s
                WHERE NOT EXISTS (
                    SELECT 1 FROM memory_files
                    WHERE namespace = %s AND path = %s AND deleted_at IS NULL
                )
                """,
                (namespace, INDEX_PATH, text, namespace, INDEX_PATH),
            )

    @staticmethod
    async def _lock_namespace(conn: AsyncConnection, namespace: str) -> None:
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended('remfold.files:' || %s, 0))",
            (namespace,),
        )

    @staticmethod
    async def _check_tree(conn: AsyncConnection, namespace: str, path: str) -> None:
        """A path cannot be both a file and a folder."""
        parts = path.split("/")
        parents = ["/".join(parts[:i]) for i in range(1, len(parts))]
        row = await (
            await conn.execute(
                """
                SELECT path FROM memory_files
                WHERE namespace = %s AND deleted_at IS NULL
                  AND (path = ANY(%s::text[]) OR left(path, length(%s::text) + 1) = %s || '/')
                LIMIT 1
                """,
                (namespace, parents, path, path),
            )
        ).fetchone()
        if row is not None:
            raise FileExists(
                f"cannot create {path!r}: {row[0]!r} exists, and a path cannot be both "
                "a file and a folder"
            )

    @staticmethod
    async def _insert(conn: AsyncConnection, namespace: str, path: str, content: str) -> MemoryFile:
        cur = conn.cursor(row_factory=class_row(MemoryFile))
        await cur.execute(
            f"INSERT INTO memory_files (namespace, path, content, summary) "
            f"VALUES (%s, %s, %s, %s) RETURNING {_FILE_COLS}",
            (namespace, path, content, summarize(content)),
        )
        file = await cur.fetchone()
        assert file is not None
        return file

    @staticmethod
    async def _update(conn: AsyncConnection, file_id: int, content: str) -> MemoryFile:
        cur = conn.cursor(row_factory=class_row(MemoryFile))
        await cur.execute(
            f"""
            UPDATE memory_files
            SET content = %s, summary = %s, version = version + 1, updated_at = now()
            WHERE id = %s RETURNING {_FILE_COLS}
            """,
            (content, summarize(content), file_id),
        )
        file = await cur.fetchone()
        assert file is not None
        return file

    @staticmethod
    async def _mark_deleted(conn: AsyncConnection, file_id: int) -> MemoryFile:
        """Soft delete: the row and its history stay; the last version holds ''."""
        cur = conn.cursor(row_factory=class_row(MemoryFile))
        await cur.execute(
            f"""
            UPDATE memory_files
            SET content = '', summary = '', version = version + 1,
                updated_at = now(), deleted_at = now()
            WHERE id = %s RETURNING {_FILE_COLS}
            """,
            (file_id,),
        )
        file = await cur.fetchone()
        assert file is not None
        return file

    @staticmethod
    async def _rebuild_chunks(conn: AsyncConnection, file: MemoryFile) -> None:
        chunks = [] if file.is_deleted else chunk_markdown(file.content)
        await conn.execute(
            _REBUILD_CHUNKS,
            {
                "fid": file.id,
                "ns": file.namespace,
                "starts": [c.line_start for c in chunks],
                "ends": [c.line_end for c in chunks],
                "texts": [c.text for c in chunks],
            },
        )


class FileBatch:
    """Changes to one namespace inside one transaction. Get one from `FileStore.batch()`.

    Every change records a version with who made it and why. Reads see the
    batch's own earlier changes.
    """

    def __init__(self, store: FileStore, conn: AsyncConnection, namespace: str) -> None:
        self.store = store
        self.conn = conn
        self.namespace = namespace
        self.changed = False

    # ------------------------------------------------------------ reads

    async def read(self, path: str) -> MemoryFile:
        path = normalize_path(path)
        file = await self.store._live(self.conn, self.namespace, path)
        if file is None:
            raise FileNotFound(f"no memory file at {path!r}")
        return file

    async def exists(self, path: str) -> bool:
        return await self.store._live(self.conn, self.namespace, normalize_path(path)) is not None

    async def list_files(self) -> list[MemoryFile]:
        cur = self.conn.cursor(row_factory=class_row(MemoryFile))
        await cur.execute(
            f"SELECT {_FILE_COLS} FROM memory_files "
            "WHERE namespace = %s AND deleted_at IS NULL AND path <> %s ORDER BY path",
            (self.namespace, INDEX_PATH),
        )
        return await cur.fetchall()

    # ------------------------------------------------------------ writes

    async def add(
        self,
        path: str,
        content: str,
        *,
        reason: str,
        changed_by: ChangedBy | str = ChangedBy.AGENT,
        dream_run_id: UUID | None = None,
        expected_version: int | None = None,
    ) -> MemoryFile:
        """Create the file, or append `content` to it on a new line."""
        addition = normalize_content(content)
        if not addition:
            raise ValueError("content must not be empty")

        def change(current: MemoryFile | None) -> str:
            if current is None or not current.content:
                return addition
            # A blank line before a heading, and before a paragraph, which would
            # else become part of the entry above it. Not before what continues
            # that entry on purpose: it is indented.
            joins = is_list_item(addition) or addition[0].isspace()
            return current.content + ("" if joins else "\n") + addition

        return await self._change(
            path,
            change,
            op=Op.ADD,
            reason=reason,
            changed_by=changed_by,
            dream_run_id=dream_run_id,
            expected_version=expected_version,
        )

    async def write(
        self,
        path: str,
        content: str,
        *,
        reason: str,
        changed_by: ChangedBy | str = ChangedBy.USER,
        op: Op | str | None = None,
        dream_run_id: UUID | None = None,
        expected_version: int | None = None,
        create: bool = True,
    ) -> MemoryFile:
        """Replace the whole file (creating it unless `create` is False).

        `op` is recorded in the history; by default 'add' for a new file and
        'update' otherwise. Dreaming passes 'split', 'merge' or 'rollback'.
        """
        new_content = normalize_content(content)
        if not new_content:
            raise ValueError("content must not be empty; use delete() to remove a file")
        if op is not None and Op(op) is Op.DELETE:
            raise ValueError("write() cannot record a delete; use delete()")

        def change(current: MemoryFile | None) -> str:
            if current is None and not create:
                raise FileNotFound(f"no memory file at {normalize_path(path)!r}")
            return new_content

        return await self._change(
            path,
            change,
            op=op,
            reason=reason,
            changed_by=changed_by,
            dream_run_id=dream_run_id,
            expected_version=expected_version,
        )

    async def update(
        self,
        path: str,
        old_text: str,
        new_text: str,
        *,
        reason: str,
        changed_by: ChangedBy | str = ChangedBy.AGENT,
        dream_run_id: UUID | None = None,
        expected_version: int | None = None,
    ) -> MemoryFile:
        """Replace the one occurrence of `old_text` with `new_text`."""
        old_text, new_text = normalize_text(old_text), normalize_text(new_text)
        if not old_text.strip():
            raise ValueError("old_text must not be empty")

        def change(current: MemoryFile | None) -> str | None:
            if current is None:
                raise FileNotFound(f"no memory file at {normalize_path(path)!r}")
            content = current.content
            start, end = find_once(content, old_text, "old_text")
            if not new_text.strip():
                return remove_text(content, start, end)
            # Keep the line structure when the two texts disagree on a final newline.
            replacement = new_text
            if content[end - 1] == "\n" and not replacement.endswith("\n"):
                replacement += "\n"
            elif content[end - 1] != "\n":
                replacement = replacement.rstrip("\n")
            return content[:start] + replacement + content[end:]

        return await self._change(
            path,
            change,
            op=Op.UPDATE,
            reason=reason,
            changed_by=changed_by,
            dream_run_id=dream_run_id,
            expected_version=expected_version,
        )

    async def delete(
        self,
        path: str,
        text: str | None = None,
        *,
        reason: str,
        changed_by: ChangedBy | str = ChangedBy.AGENT,
        dream_run_id: UUID | None = None,
        expected_version: int | None = None,
    ) -> MemoryFile:
        """Remove the one occurrence of `text`, or the whole file when `text` is None.

        A file left with no text is removed. The returned file has `deleted_at`
        set when the file was removed.
        """
        if text is not None:
            text = normalize_text(text)
            if not text.strip():
                raise ValueError("text must not be empty; pass None to delete the whole file")

        def change(current: MemoryFile | None) -> str | None:
            if current is None:
                raise FileNotFound(f"no memory file at {normalize_path(path)!r}")
            if text is None:
                return None
            start, end = find_once(current.content, text)
            return remove_text(current.content, start, end)

        return await self._change(
            path,
            change,
            op=Op.DELETE,
            reason=reason,
            changed_by=changed_by,
            dream_run_id=dream_run_id,
            expected_version=expected_version,
        )

    async def _change(
        self,
        path: str,
        change: ContentChange,
        *,
        op: Op | str | None,
        reason: str,
        changed_by: ChangedBy | str,
        dream_run_id: UUID | None,
        expected_version: int | None,
    ) -> MemoryFile:
        store, conn, namespace = self.store, self.conn, self.namespace
        path = normalize_path(path)
        if is_reserved(path):
            raise InvalidPath(
                f"{INDEX_PATH} is generated from the other files and cannot be written; "
                "change those files instead"
            )
        reason = _check_reason(reason)
        changed_by = ChangedBy(changed_by)
        if (changed_by is ChangedBy.DREAM) != (dream_run_id is not None):
            raise ValueError("dream_run_id is required for, and only for, changed_by='dream'")

        current = await store._live(conn, namespace, path, lock=True)
        if expected_version is not None:
            actual = current.version if current else 0
            if actual != expected_version:
                raise VersionConflict(
                    f"{path!r} is at version {actual}, not {expected_version}; "
                    "fetch it again and retry"
                )
        new_content = change(current)
        if new_content is not None:
            new_content = normalize_content(new_content) or None  # blank means removed
        if current is not None and new_content == current.content:
            return current  # nothing changed: no new version
        if new_content is not None and len(new_content) > store.max_file_chars:
            raise FileTooLarge(
                f"{path!r} would be {len(new_content)} characters, over the "
                f"{store.max_file_chars} limit; split it into several files"
            )

        if current is None:
            assert new_content is not None  # change() raises for a missing file
            await store._check_tree(conn, namespace, path)
            file = await store._insert(conn, namespace, path, new_content)
            record_op = Op(op) if op else Op.ADD
        elif new_content is None:
            file = await store._mark_deleted(conn, current.id)
            record_op = Op.DELETE  # whichever call emptied the file
        else:
            file = await store._update(conn, current.id, new_content)
            record_op = Op(op) if op else Op.UPDATE

        await conn.execute(
            """
            INSERT INTO file_versions
                (file_id, version, content, op, changed_by, reason, dream_run_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                file.id,
                file.version,
                file.content,
                record_op.value,
                changed_by.value,
                reason,
                dream_run_id,
            ),
        )
        await store._rebuild_chunks(conn, file)
        self.changed = True
        return file
