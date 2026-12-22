"""Async connection pool with pgvector types registered on every connection."""

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection, ProgrammingError
from psycopg.conninfo import conninfo_to_dict
from psycopg_pool import AsyncConnectionPool


def database_name(database_url: str) -> str:
    """Which database it is, without the password. Raises `ValueError` if the
    URL is not valid, and does not repeat it: libpq's own message does."""
    try:
        info = conninfo_to_dict(database_url)
    except ProgrammingError:
        raise ValueError("REMFOLD_DATABASE_URL is not a valid connection string") from None
    return f"{info.get('dbname', '')} on {info.get('host', 'localhost')}:{info.get('port', 5432)}"


async def _configure(conn: AsyncConnection) -> None:
    await register_vector_async(conn)
    await conn.set_autocommit(True)


async def open_pool(
    database_url: str, *, min_size: int = 1, max_size: int = 10, connect_timeout: float = 30.0
) -> AsyncConnectionPool:
    """Open a pool on a database that `remfold init` has already set up.

    Raises `psycopg_pool.PoolTimeout` if no connection is made within `connect_timeout` seconds.
    """
    pool = AsyncConnectionPool(
        database_url,
        min_size=min_size,
        max_size=max_size,
        configure=_configure,
        open=False,
        name="remfold",
        timeout=connect_timeout,
    )
    try:
        await pool.open(wait=True, timeout=connect_timeout)
    except BaseException:
        await pool.close()
        raise
    return pool
