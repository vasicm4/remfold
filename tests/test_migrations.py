import threading

import psycopg
import pytest

from remfold.cli import main
from remfold.core.migrate import (
    Migration,
    MigrationError,
    applied_migrations,
    load_migrations,
    migrate,
)

TABLES = {"episodes", "steps", "memory_files", "memory_chunks", "file_versions", "dream_runs"}
DIM = 8


ALL = [m.name for m in load_migrations()]


@pytest.fixture
def migrated(db_url: str) -> str:
    migrate(db_url, DIM)
    return db_url


def test_bundled_migrations_load() -> None:
    names = [m.name for m in load_migrations()]
    assert names and names[0] == "0001_init.sql"


def test_creates_all_tables_and_indexes(db_url: str) -> None:
    applied = migrate(db_url, DIM)
    assert applied == ALL
    with psycopg.connect(db_url) as conn:
        tables = {r[0] for r in conn.execute("SELECT tablename FROM pg_tables")}
        assert tables >= TABLES
        indexes = dict(
            conn.execute("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public'")
        )
    for table in ("steps", "memory_chunks"):
        assert "USING hnsw" in indexes[f"{table}_embedding_idx"]
        assert "USING gin" in indexes[f"{table}_tsv_idx"]


def test_rerun_is_a_no_op(migrated: str) -> None:
    assert migrate(migrated, DIM) == []
    assert applied_migrations(migrated) == ALL


def test_embedding_dim_comes_from_settings(migrated: str) -> None:
    with psycopg.connect(migrated) as conn:
        types = dict(
            conn.execute(
                "SELECT attrelid::regclass::text, format_type(atttypid, atttypmod) "
                "FROM pg_attribute WHERE attname = 'embedding' "
                "AND attrelid IN ('steps'::regclass, 'memory_chunks'::regclass)"
            )
        )
    assert types == {"steps": "vector(8)", "memory_chunks": "vector(8)"}


def test_changed_embedding_dim_is_refused(migrated: str) -> None:
    with pytest.raises(MigrationError, match="8-dimension"):
        migrate(migrated, 16)


def test_out_of_range_dim_is_refused(db_url: str) -> None:
    with pytest.raises(MigrationError):
        migrate(db_url, 3072)
    assert applied_migrations(db_url) == []


def test_edited_migration_is_refused(migrated: str) -> None:
    edited = [Migration(1, "0001_init.sql", load_migrations()[0].sql + "\n-- edited")]
    with pytest.raises(MigrationError, match="changed after it was applied"):
        migrate(migrated, DIM, edited)


def test_failed_migration_rolls_back(migrated: str) -> None:
    bad = [
        *load_migrations(),
        Migration(999, "0999_bad.sql", "CREATE TABLE x (a int); SELECT 1/0;"),
    ]
    with pytest.raises(psycopg.errors.DivisionByZero):
        migrate(migrated, DIM, bad)
    assert applied_migrations(migrated) == ALL
    with psycopg.connect(migrated) as conn:
        assert conn.execute("SELECT to_regclass('x')").fetchone() == (None,)


def test_concurrent_runs_apply_once(db_url: str) -> None:
    results: list[list[str]] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            results.append(migrate(db_url, DIM))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sorted(len(r) for r in results) == [0, 0, 0, len(ALL)]


def _episode(conn: psycopg.Connection) -> str:
    row = conn.execute("INSERT INTO episodes (namespace) VALUES ('u1') RETURNING id").fetchone()
    assert row is not None
    return row[0]


def test_steps_are_append_only(migrated: str) -> None:
    with psycopg.connect(migrated, autocommit=True) as conn:
        ep = _episode(conn)
        step_id = conn.execute(
            "INSERT INTO steps (episode_id, namespace, seq, role, content) "
            "VALUES (%s, 'u1', 0, 'user', 'Never write scripts in /tmp') RETURNING id",
            (ep,),
        ).fetchone()[0]

        conn.execute(
            "UPDATE steps SET embedding = %s WHERE id = %s", ("[1,0,0,0,0,0,0,0]", step_id)
        )
        with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
            conn.execute("UPDATE steps SET content = 'x' WHERE id = %s", (step_id,))
        with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
            conn.execute("DELETE FROM steps WHERE id = %s", (step_id,))
        with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
            conn.execute("DELETE FROM episodes WHERE id = %s", (ep,))

        tsv = conn.execute("SELECT tsv::text FROM steps WHERE id = %s", (step_id,)).fetchone()[0]
        assert "'script'" in tsv and "'tmp'" in tsv  # paths are split into words


def test_purge_opt_in_allows_delete(migrated: str) -> None:
    with psycopg.connect(migrated) as conn:
        ep = _episode(conn)
        conn.execute("SET LOCAL remfold.allow_purge = 'on'")
        conn.execute("DELETE FROM episodes WHERE id = %s", (ep,))


def test_one_live_file_per_path(migrated: str) -> None:
    insert = (
        "INSERT INTO memory_files (namespace, path, content) VALUES ('u1', %s, '') RETURNING id"
    )
    with psycopg.connect(migrated, autocommit=True) as conn:
        fid = conn.execute(insert, ("projects/a.md",)).fetchone()[0]
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(insert, ("projects/a.md",))
        conn.execute("UPDATE memory_files SET deleted_at = now() WHERE id = %s", (fid,))
        conn.execute(insert, ("projects/a.md",))  # a deleted path can be reused
        for bad in ("/abs.md", "../up.md", "a//b.md", ""):
            with pytest.raises(psycopg.errors.CheckViolation):
                conn.execute(insert, (bad,))


def test_file_versions_are_append_only_and_dream_needs_a_run(migrated: str) -> None:
    with psycopg.connect(migrated, autocommit=True) as conn:
        fid = conn.execute(
            "INSERT INTO memory_files (namespace, path) VALUES ('u1', 'memory.md') RETURNING id"
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO file_versions (file_id, version, content, op, changed_by, reason) "
            "VALUES (%s, 1, '', 'add', 'agent', 'created')",
            (fid,),
        )
        with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
            conn.execute("UPDATE file_versions SET reason = 'x'")
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "INSERT INTO file_versions (file_id, version, content, op, changed_by, reason) "
                "VALUES (%s, 2, '', 'update', 'dream', 'no run id')",
                (fid,),
            )


def test_cli_init(db_url: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["init", "--database-url", db_url, "--embedding-dim", "8"]) == 0
    assert f"Applied {len(ALL)} migration(s)" in capsys.readouterr().out
    assert main(["init", "--database-url", db_url, "--embedding-dim", "8"]) == 0
    assert "up to date" in capsys.readouterr().out
    assert main(["init", "--database-url", db_url, "--embedding-dim", "16"]) == 1
    assert "8-dimension" in capsys.readouterr().err
