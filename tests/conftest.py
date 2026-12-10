"""
Shared pytest fixtures.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest


@pytest.fixture
def app_client():
    """
    A TestClient with all external services mocked out.
    - DB lifespan (init/close) is mocked so the app boots without PostgreSQL.
    - get_db dependency is overridden to yield a mock AsyncSession so DB-dependent
      dependencies resolve without raising RuntimeError.
    - Redis health check is also mocked.
    """
    from sqlalchemy.ext.asyncio import AsyncSession
    from unittest.mock import MagicMock

    mock_session = MagicMock(spec=AsyncSession)
    mock_session.commit = AsyncMock()
    mock_session.rollback = AsyncMock()
    mock_session.close = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)

    async def _mock_get_db():
        yield mock_session

    with (
        patch("src.database.database.init_db", new_callable=AsyncMock),
        patch("src.database.database.close_db", new_callable=AsyncMock),
    ):
        from fastapi.testclient import TestClient
        from main import app
        from src.database.database import get_db

        app.dependency_overrides[get_db] = _mock_get_db

        with TestClient(app, raise_server_exceptions=False) as client:
            yield client

        app.dependency_overrides.clear()
