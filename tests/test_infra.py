from pathlib import Path

import psycopg
import pytest
from pgvector.psycopg import register_vector

from remfold.config import Settings


def clear_remfold_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for name in [n for n in os.environ if n.startswith("REMFOLD_")]:
        monkeypatch.delenv(name)


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_remfold_env(monkeypatch)
    s = Settings(_env_file=None)
    assert s.embedding_dim == 768
    assert s.embedding_model.startswith("ollama/")
    assert s.database_url.startswith("postgresql://")


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", "384")
    monkeypatch.setenv("REMFOLD_DREAM_MODEL", "some/cheap-model")
    s = Settings(_env_file=None)
    assert s.embedding_dim == 384
    assert s.dream_model == "some/cheap-model"


def test_settings_rejects_bad_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", "0")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_pgvector_available(db_url: str) -> None:
    with psycopg.connect(db_url) as conn:
        register_vector(conn)
        conn.execute("CREATE TABLE t (v vector(3))")
        conn.execute("INSERT INTO t VALUES ('[1,0,0]'), ('[0,1,0]')")
        row = conn.execute("SELECT v FROM t ORDER BY v <=> '[0.9,0.1,0]' LIMIT 1").fetchone()
        assert row is not None and row[0].to_list() == [1.0, 0.0, 0.0]


def test_each_test_gets_a_fresh_database(db_url: str) -> None:
    with psycopg.connect(db_url) as conn:
        tables = conn.execute(
            "SELECT count(*) FROM pg_tables WHERE schemaname = 'public'"
        ).fetchone()
        assert tables == (0,)


def test_settings_rejects_dim_above_hnsw_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", "3072")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_cache_dir_is_absolute_and_can_be_turned_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clear_remfold_env(monkeypatch)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert Settings(_env_file=None).cache_dir == tmp_path / "remfold"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert Settings(_env_file=None).cache_dir.is_absolute()
    monkeypatch.setenv("REMFOLD_CACHE_DIR", "")
    assert Settings(_env_file=None).cache_dir is None
