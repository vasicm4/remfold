"""Shared fixtures.

Postgres comes from a pgvector testcontainer started once per session. Set
REMFOLD_TEST_DATABASE_URL to reuse a running server instead (for example the
docker-compose one); it needs rights to create databases.

Every test that asks for `db_url` gets its own empty database with pgvector
enabled, dropped afterwards.
"""

import os
import tempfile
import urllib.request
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql

# Importing LiteLLM loads the .env of any folder above the virtual environment,
# such as this repository's own, whose settings the tests must not run with.
os.environ["LITELLM_MODE"] = "PRODUCTION"
# `pytest -s` gives the CLI a real terminal: don't ask PyPI from tests.
os.environ["REMFOLD_UPDATE_CHECK"] = "false"
# Nor read, or write, this user's own Remfold settings.
os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="remfold-test-config-")
# Nor Claude Code's and Codex's, which `remfold doctor` looks at.
os.environ["CLAUDE_CONFIG_DIR"] = tempfile.mkdtemp(prefix="remfold-test-claude-")
os.environ["CODEX_HOME"] = tempfile.mkdtemp(prefix="remfold-test-codex-")

PG_IMAGE = "pgvector/pgvector:pg16"


@pytest.fixture(scope="session")
def pg_server_url() -> Iterator[str]:
    if url := os.environ.get("REMFOLD_TEST_DATABASE_URL"):
        yield url
        return
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(PG_IMAGE, driver=None) as pg:
        yield pg.get_connection_url()


def _with_dbname(url: str, dbname: str) -> str:
    params = psycopg.conninfo.conninfo_to_dict(url)
    params["dbname"] = dbname
    return psycopg.conninfo.make_conninfo(**params)


@pytest.fixture
def db_url(pg_server_url: str) -> Iterator[str]:
    name = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(pg_server_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    url = _with_dbname(pg_server_url, name)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    try:
        yield url
    finally:
        with psycopg.connect(pg_server_url, autocommit=True) as conn:
            conn.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )


TEST_EMBEDDING_DIM = 64
"""Small vectors keep database tests fast, while leaving FakeEmbedder few word
collisions. Pair with FakeEmbedder(TEST_EMBEDDING_DIM)."""


@pytest.fixture
def migrated_url(db_url: str) -> str:
    from remfold.core.migrate import migrate

    migrate(db_url, TEST_EMBEDDING_DIM)
    return db_url


@pytest.fixture
async def pool(migrated_url: str):
    from remfold.core.db import open_pool

    p = await open_pool(migrated_url, max_size=8)
    try:
        yield p
    finally:
        await p.close()


@pytest.fixture
def ollama():
    """Settings for the default local models; skips the test if Ollama is not running."""
    from remfold.config import Settings

    s = Settings(_env_file=None, cache_dir=None)
    base = s.llm_api_base or "http://localhost:11434"
    try:
        urllib.request.urlopen(f"{base}/api/tags", timeout=2).close()
    except OSError:
        pytest.skip(f"Ollama is not reachable at {base}")
    return s
