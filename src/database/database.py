"""
PostgreSQL async connection pool via SQLAlchemy 2.x + asyncpg.

Usage
-----
    from src.database.database import get_db

    async def my_endpoint(db: AsyncSession = Depends(get_db)):
        result = await db.execute(select(User))

The engine and session factory are created once at startup via
init_db() called from the FastAPI lifespan handler in main.py.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Module-level singletons — set by init_db()
_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


class Base(DeclarativeBase):
    """SQLAlchemy declarative base shared by all ORM models."""


async def init_db(database_url: str) -> None:
    """
    Create the async engine and session factory.
    Called once from the FastAPI lifespan handler.
    """
    global _engine, _session_factory

    _engine = create_async_engine(
        database_url,
        pool_pre_ping=True,         # detect stale connections before use
        pool_size=10,
        max_overflow=20,
        echo=False,                 # set True for SQL query logging in dev
    )

    _session_factory = async_sessionmaker(
        bind=_engine,
        class_=AsyncSession,
        expire_on_commit=False,     # avoid lazy-load errors after commit
        autoflush=False,
    )

    logger.info("database.connected", url=_sanitize_url(database_url))


async def close_db() -> None:
    """Dispose the connection pool. Called from the FastAPI lifespan teardown."""
    global _engine
    if _engine:
        await _engine.dispose()
        logger.info("database.disconnected")
        _engine = None


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency that yields a transactional session per request.
    The session is committed on success and rolled back on exception.
    """
    if _session_factory is None:
        raise RuntimeError("Database has not been initialized. Call init_db() first.")

    async with _session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def check_db_health() -> bool:
    """
    Ping the database. Used by the /ready health endpoint.
    Returns True if reachable, False otherwise.
    """
    if _engine is None:
        return False
    try:
        async with _engine.connect() as conn:
            from sqlalchemy import text
            await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.warning("database.health_check_failed", error=str(exc))
        return False


def _sanitize_url(url: str) -> str:
    """Remove password from a database URL for safe logging."""
    try:
        from urllib.parse import urlparse, urlunparse
        parsed = urlparse(url)
        safe = parsed._replace(netloc=f"{parsed.username}:***@{parsed.hostname}:{parsed.port}")
        return urlunparse(safe)
    except Exception:
        return "***"
