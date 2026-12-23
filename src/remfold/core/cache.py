"""A small on-disk cache for LLM and embedding responses, backed by SQLite.

Keys are hashes of the full request, so a change of model, prompt or
parameters is a miss. Values are stored as JSON.
"""

import hashlib
import json
import logging
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger("remfold.cache")

CACHE_FILE = "llm-cache.sqlite3"


def cache_key(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


class DiskCache:
    def __init__(self, directory: Path | str) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.path = path / CACHE_FILE
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")

    def get(self, key: str) -> Any | None:
        """The value stored for `key`, or None. A cache that can't be read is a miss."""
        try:
            with self._lock:
                row = self._db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
            return None if row is None else json.loads(row[0])
        except (sqlite3.Error, ValueError) as exc:
            log.warning("cannot read %s: %s", self.path, exc)
            return None

    def set(self, key: str, value: Any) -> None:
        """Store `value`. If that fails (the disk is full, or another process
        holds the file) it is only not cached: the caller has its reply."""
        raw = json.dumps(value, ensure_ascii=False)
        try:
            with self._lock:
                self._db.execute(
                    "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)", (key, raw)
                )
        except (sqlite3.Error, UnicodeEncodeError) as exc:
            log.warning("cannot write %s: %s", self.path, exc)

    def forget(self, contains: Callable[[Any], bool], *, dry_run: bool = False) -> int:
        """Delete the replies `contains` is true for, overwriting them on disk.
        Returns how many there are. Embeddings are skipped: they hold no text."""
        with self._lock:
            # Keys only: the values of a large cache may not fit in memory.
            rows = self._db.execute("SELECT key, value FROM cache WHERE value LIKE '{%'")
            keys = [(key,) for key, value in rows if contains(json.loads(value))]
            if keys and not dry_run:
                self._db.execute("PRAGMA secure_delete = ON")
                self._db.execute("BEGIN IMMEDIATE")
                self._db.executemany("DELETE FROM cache WHERE key = ?", keys)
                self._db.execute("COMMIT")
                # The write-ahead log still holds the old pages. Emptying it has
                # to wait for other readers, and says so in its result only.
                busy, *_ = self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                if busy:
                    raise sqlite3.OperationalError(
                        f"{len(keys)} replies were deleted, but {self.path}-wal keeps their text "
                        "until the other processes using the cache have stopped"
                    )
        return len(keys)

    def close(self) -> None:
        with self._lock:
            self._db.close()
