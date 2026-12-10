"""
Integration tests for health endpoints.
"""

import pytest
from unittest.mock import AsyncMock, patch


@pytest.fixture
def client(app_client):
    return app_client


def test_health_returns_200(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "uptime_seconds" in body
    assert body["uptime_seconds"] >= 0


def test_health_has_request_id_header(client):
    response = client.get("/health")
    assert "X-Request-ID" in response.headers


def test_ready_returns_checks(client):
    with (
        patch("src.api.endpoints.health.check_db_health", return_value=True),
        patch("src.api.endpoints.health._check_redis_health", return_value=True),
    ):
        response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["postgresql"] == "ok"
    assert body["checks"]["redis"] == "ok"


def test_ready_degraded_when_db_down(client):
    with (
        patch("src.api.endpoints.health.check_db_health", return_value=False),
        patch("src.api.endpoints.health._check_redis_health", return_value=True),
    ):
        response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["checks"]["postgresql"] == "unreachable"


def test_metrics_endpoint_returns_prometheus_text(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert b"# HELP" in response.content


def test_unknown_route_returns_404(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
