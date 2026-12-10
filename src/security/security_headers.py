"""
Security headers middleware.

Adds standard defensive HTTP headers on every response:
  - X-Content-Type-Options: nosniff         (stops MIME sniffing)
  - X-Frame-Options: DENY                   (clickjacking protection)
  - X-XSS-Protection: 1; mode=block         (legacy XSS filter)
  - Referrer-Policy                          (leak less to third parties)
  - Permissions-Policy                       (disable unused browser APIs)
  - Content-Security-Policy                  (strict for a JSON API)
  - Strict-Transport-Security               (HTTPS-only, production only)
  - Cache-Control on auth endpoints          (no caching of credentials)

None of these break an API-only backend; they add defence-in-depth.
"""

from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

_AUTH_PATHS = {"/api/v1/auth/login", "/api/v1/auth/register", "/api/v1/auth/refresh"}

_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-XSS-Protection": "1; mode=block",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
    # CSP is kept minimal for a pure JSON API; expand if you serve HTML
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, *, production: bool = False) -> None:
        super().__init__(app)
        self._production = production

    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)

        for name, value in _HEADERS.items():
            response.headers[name] = value

        # HSTS only in production (never over plain HTTP in dev)
        if self._production:
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains; preload"
            )

        # Prevent caching of auth responses
        if request.url.path in _AUTH_PATHS:
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"

        # Strip server fingerprint
        try:
            del response.headers["Server"]
        except KeyError:
            pass

        return response
