"""Apply the SQL migrations shipped in `remfold.migrations`.

Migrations are plain SQL files named `NNNN_description.sql`, applied in order,
each in its own transaction. `{{EMBEDDING_DIM}}` in a file is replaced with the
configured embedding size. A session-level advisory lock makes concurrent runs
safe: the second one waits, then finds nothing left to do.

The embedding size the schema was built with is recorded in `remfold_meta`.
Running again with a different size is refused, because the vector columns
would no longer match the embedding model.
"""

import hashlib
import re
from dataclasses import dataclass
from importlib.resources import files

import psycopg

PLACEHOLDER = "{{EMBEDDING_DIM}}"
MAX_EMBEDDING_DIM = 2000  # pgvector's HNSW limit for the vector type
_LOCK_KEY = 0x72656D666F6C64  # "remfold"
_NAME_RE = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.sql.encode()).hexdigest()

    def render(self, embedding_dim: int) -> str:
        return self.sql.replace(PLACEHOLDER, str(embedding_dim))


def load_migrations() -> list[Migration]:
    """Read the migrations bundled with the package, sorted by version."""
    found: list[Migration] = []
    for entry in files("remfold.migrations").iterdir():
        match = _NAME_RE.match(entry.name)
        if match:
            found.append(Migration(int(match.group(1)), entry.name, entry.read_text("utf-8")))
    found.sort(key=lambda m: m.version)
    versions = [m.version for m in found]
    if len(set(versions)) != len(versions):
        raise MigrationError(f"duplicate migration versions: {versions}")
    return found


_BOOKKEEPING = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     integer PRIMARY KEY,
    name        text NOT NULL,
    checksum    text NOT NULL,
    applied_at  timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS remfold_meta (
    key    text PRIMARY KEY,
    value  text NOT NULL
);
"""


def migrate(
    database_url: str,
    embedding_dim: int,
    migrations: list[Migration] | None = None,
) -> list[str]:
    """Bring the database up to date. Returns the names of the migrations applied."""
    if not 0 < embedding_dim <= MAX_EMBEDDING_DIM:
        raise MigrationError(f"embedding_dim must be 1..{MAX_EMBEDDING_DIM}, got {embedding_dim}")
    migrations = load_migrations() if migrations is None else migrations
    applied_now: list[str] = []

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_LOCK_KEY,))
        try:
            with conn.transaction():
                conn.execute(_BOOKKEEPING)
                _check_embedding_dim(conn, embedding_dim)

            done = dict(conn.execute("SELECT version, checksum FROM schema_migrations").fetchall())
            for m in migrations:
                if m.version in done:
                    if done[m.version] != m.checksum:
                        raise MigrationError(
                            f"{m.name} changed after it was applied; add a new migration instead"
                        )
                    continue
                with conn.transaction():
                    conn.execute(m.render(embedding_dim))
                    # Recorded with the first migration that succeeds, so a failed
                    # first run does not pin a size the schema was never built with.
                    conn.execute(
                        "INSERT INTO remfold_meta (key, value) VALUES ('embedding_dim', %s) "
                        "ON CONFLICT (key) DO NOTHING",
                        (str(embedding_dim),),
                    )
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, checksum) "
                        "VALUES (%s, %s, %s)",
                        (m.version, m.name, m.checksum),
                    )
                applied_now.append(m.name)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (_LOCK_KEY,))
    return applied_now


def _check_embedding_dim(conn: psycopg.Connection, embedding_dim: int) -> None:
    row = conn.execute("SELECT value FROM remfold_meta WHERE key = 'embedding_dim'").fetchone()
    if row is not None and int(row[0]) != embedding_dim:
        raise MigrationError(
            f"database was built for {row[0]}-dimension embeddings, but the settings say "
            f"{embedding_dim}; use the original embedding model or a new database"
        )


def applied_migrations(database_url: str) -> list[str]:
    """Names of the migrations already applied, oldest first."""
    with psycopg.connect(database_url) as conn:
        exists = conn.execute("SELECT to_regclass('schema_migrations')").fetchone()
        if exists is None or exists[0] is None:
            return []
        return [r[0] for r in conn.execute("SELECT name FROM schema_migrations ORDER BY version")]
