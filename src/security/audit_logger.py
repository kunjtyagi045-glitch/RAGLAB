"""
Security audit logger.

Writes structured audit events using the existing structlog pipeline
so they land in the same log stream as application logs.

Each event carries:
  event_type   — a namespaced string like "auth.login_success"
  user_id      — str UUID or None (before auth)
  workspace_id — str UUID or None
  ip_address   — client IP from request headers
  user_agent   — from request
  outcome      — "success" | "failure" | "blocked"
  detail       — optional free-text message

Usage:
    from src.security.audit_logger import audit
    await audit(request, "auth.login_success", user_id=user.id, outcome="success")
"""

from __future__ import annotations

from starlette.requests import Request

from src.utils.logger import get_logger

_audit = get_logger("audit")


def _get_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def audit(
    request: Request | None,
    event_type: str,
    *,
    user_id: str | None = None,
    workspace_id: str | None = None,
    outcome: str = "success",
    detail: str | None = None,
) -> None:
    """
    Log a security-relevant event.

    Synchronous — structlog is non-blocking.
    Call from async handlers without await.
    """
    kwargs: dict = {
        "event_type": event_type,
        "outcome": outcome,
    }
    if user_id:
        kwargs["user_id"] = str(user_id)
    if workspace_id:
        kwargs["workspace_id"] = str(workspace_id)
    if detail:
        kwargs["detail"] = detail
    if request is not None:
        kwargs["ip"] = _get_client_ip(request)
        kwargs["ua"] = request.headers.get("User-Agent", "")[:200]

    if outcome == "failure" or outcome == "blocked":
        _audit.warning("audit", **kwargs)
    else:
        _audit.info("audit", **kwargs)
