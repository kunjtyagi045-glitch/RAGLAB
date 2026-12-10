"""
Phase 13 security hardening tests.

Covers:
  - Security headers middleware
  - Input sanitizer
  - SSRF guard
  - Login guard (mocked Redis)
  - Rate limiter (mocked Redis)
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.testclient import TestClient
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.responses import PlainTextResponse


# ── Security headers ──────────────────────────────────────────────────────────

def _make_header_app(production: bool = False) -> TestClient:
    from src.security.security_headers import SecurityHeadersMiddleware

    async def homepage(request):
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/", homepage)])
    app.add_middleware(SecurityHeadersMiddleware, production=production)
    return TestClient(app, raise_server_exceptions=True)


class TestSecurityHeaders:
    def test_nosniff_header_present(self):
        client = _make_header_app()
        resp = client.get("/")
        assert resp.headers["X-Content-Type-Options"] == "nosniff"

    def test_x_frame_options_deny(self):
        client = _make_header_app()
        resp = client.get("/")
        assert resp.headers["X-Frame-Options"] == "DENY"

    def test_referrer_policy_set(self):
        client = _make_header_app()
        resp = client.get("/")
        assert "Referrer-Policy" in resp.headers

    def test_hsts_absent_in_dev(self):
        client = _make_header_app(production=False)
        resp = client.get("/")
        assert "Strict-Transport-Security" not in resp.headers

    def test_hsts_present_in_production(self):
        client = _make_header_app(production=True)
        resp = client.get("/")
        assert "Strict-Transport-Security" in resp.headers
        assert "max-age" in resp.headers["Strict-Transport-Security"]

    def test_csp_header_present(self):
        client = _make_header_app()
        resp = client.get("/")
        assert "Content-Security-Policy" in resp.headers


# ── Input sanitizer ───────────────────────────────────────────────────────────

class TestInputSanitizer:
    def test_strip_null_bytes(self):
        from src.security.input_sanitizer import strip_null_bytes
        assert strip_null_bytes("hello\x00world") == "helloworld"

    def test_strip_html_tags(self):
        from src.security.input_sanitizer import strip_html
        assert strip_html("<script>alert('xss')</script>hello") == "hello"

    def test_sanitize_name_truncates(self):
        from src.security.input_sanitizer import sanitize_name, MAX_NAME_LENGTH
        long_name = "a" * (MAX_NAME_LENGTH + 50)
        result = sanitize_name(long_name)
        assert len(result) <= MAX_NAME_LENGTH

    def test_sanitize_query_truncates(self):
        from src.security.input_sanitizer import sanitize_query, MAX_QUERY_LENGTH
        long_query = "q " * (MAX_QUERY_LENGTH + 10)
        result = sanitize_query(long_query)
        assert len(result) <= MAX_QUERY_LENGTH

    def test_sanitize_email_lowercases(self):
        from src.security.input_sanitizer import sanitize_email
        assert sanitize_email("  Test@Example.COM  ") == "test@example.com"

    def test_no_path_traversal_raises_on_dotdot(self):
        from src.security.input_sanitizer import validate_no_path_traversal
        with pytest.raises(ValueError):
            validate_no_path_traversal("../../etc/passwd")

    def test_no_path_traversal_raises_on_absolute(self):
        from src.security.input_sanitizer import validate_no_path_traversal
        with pytest.raises(ValueError):
            validate_no_path_traversal("/etc/passwd")

    def test_no_path_traversal_passes_safe_value(self):
        from src.security.input_sanitizer import validate_no_path_traversal
        assert validate_no_path_traversal("safe_filename.pdf") == "safe_filename.pdf"

    def test_strip_control_chars(self):
        from src.security.input_sanitizer import strip_control_chars
        # \x01 and \x1f are control chars; \n (0x0a) should survive
        result = strip_control_chars("hello\x01\x1fworld\nline2")
        assert "\x01" not in result
        assert "\x1f" not in result
        assert "\n" in result  # newline preserved


# ── SSRF guard ────────────────────────────────────────────────────────────────

class TestSSRFGuard:
    def test_private_ip_blocked(self):
        from src.security.ssrf_guard import validate_url
        from src.core.exceptions import SSRFBlockedError
        with pytest.raises(SSRFBlockedError):
            validate_url("http://192.168.1.1/secret")

    def test_loopback_blocked(self):
        from src.security.ssrf_guard import validate_url
        from src.core.exceptions import SSRFBlockedError
        with pytest.raises(SSRFBlockedError):
            validate_url("http://127.0.0.1/admin")

    def test_file_scheme_blocked(self):
        from src.security.ssrf_guard import validate_url
        from src.core.exceptions import SSRFBlockedError
        with pytest.raises(SSRFBlockedError):
            validate_url("file:///etc/passwd")

    def test_ftp_scheme_blocked(self):
        from src.security.ssrf_guard import validate_url
        from src.core.exceptions import SSRFBlockedError
        with pytest.raises(SSRFBlockedError):
            validate_url("ftp://example.com/file")

    def test_no_hostname_blocked(self):
        from src.security.ssrf_guard import validate_url
        from src.core.exceptions import SSRFBlockedError
        with pytest.raises(SSRFBlockedError):
            validate_url("http:///no-host")

    def test_public_url_passes(self):
        from src.security.ssrf_guard import validate_url
        import socket
        # Only run if DNS works
        try:
            socket.gethostbyname("example.com")
        except socket.gaierror:
            pytest.skip("DNS unavailable in this environment")
        result = validate_url("https://example.com/page")
        assert result == "https://example.com/page"

    def test_redirect_to_private_blocked(self):
        from src.security.ssrf_guard import validate_redirect
        from src.core.exceptions import SSRFBlockedError
        with pytest.raises(SSRFBlockedError):
            validate_redirect("http://10.0.0.1/internal")


# ── Login guard ───────────────────────────────────────────────────────────────

class TestLoginGuard:
    @pytest.mark.asyncio
    async def test_locked_out_after_max_attempts(self):
        from src.security.login_guard import check_login_allowed, MAX_ATTEMPTS
        from src.core.exceptions import AuthenticationError

        mock_redis = AsyncMock()
        mock_redis.get = AsyncMock(return_value=str(MAX_ATTEMPTS).encode())

        with patch("src.cache.redis_client.get_redis", AsyncMock(return_value=mock_redis)):
            with pytest.raises(AuthenticationError, match="locked"):
                await check_login_allowed("victim@example.com")

    @pytest.mark.asyncio
    async def test_allowed_below_max_attempts(self):
        from src.security.login_guard import check_login_allowed, MAX_ATTEMPTS

        mock_redis = AsyncMock()
        mock_redis.get = AsyncMock(return_value=str(MAX_ATTEMPTS - 1).encode())

        with patch("src.cache.redis_client.get_redis", AsyncMock(return_value=mock_redis)):
            await check_login_allowed("ok@example.com")  # should not raise

    @pytest.mark.asyncio
    async def test_no_key_allows_login(self):
        from src.security.login_guard import check_login_allowed

        mock_redis = AsyncMock()
        mock_redis.get = AsyncMock(return_value=None)

        with patch("src.cache.redis_client.get_redis", AsyncMock(return_value=mock_redis)):
            await check_login_allowed("newuser@example.com")  # should not raise

    @pytest.mark.asyncio
    async def test_failure_increments_counter(self):
        from src.security.login_guard import record_login_failure

        mock_redis = AsyncMock()
        mock_redis.incr = AsyncMock(return_value=1)
        mock_redis.expire = AsyncMock()

        with patch("src.cache.redis_client.get_redis", AsyncMock(return_value=mock_redis)):
            await record_login_failure("bad@example.com")

        mock_redis.incr.assert_called_once()
        mock_redis.expire.assert_called_once()  # TTL set on first failure

    @pytest.mark.asyncio
    async def test_success_clears_counter(self):
        from src.security.login_guard import record_login_success

        mock_redis = AsyncMock()
        mock_redis.delete = AsyncMock()

        with patch("src.cache.redis_client.get_redis", AsyncMock(return_value=mock_redis)):
            await record_login_success("good@example.com")

        mock_redis.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_redis_unavailable_fails_open(self):
        from src.security.login_guard import check_login_allowed

        with patch("src.cache.redis_client.get_redis", AsyncMock(side_effect=ConnectionError("Redis down"))):
            await check_login_allowed("any@example.com")  # Must NOT raise


# ── Audit logger ──────────────────────────────────────────────────────────────

class TestAuditLogger:
    def test_audit_success_does_not_raise(self):
        from src.security.audit_logger import audit
        audit(None, "auth.login_success", user_id="user-1", outcome="success")

    def test_audit_failure_does_not_raise(self):
        from src.security.audit_logger import audit
        audit(None, "auth.login_failure", outcome="failure", detail="bad password")

    def test_audit_blocked_does_not_raise(self):
        from src.security.audit_logger import audit
        audit(None, "rate_limit.exceeded", outcome="blocked")
