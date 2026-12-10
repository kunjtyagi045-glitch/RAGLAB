"""
Canonical SSRF guard — centralised from web_loader.py.

Checks that a URL:
  1. Uses http or https only.
  2. Has a resolvable hostname.
  3. Does not resolve to a private / link-local / loopback / metadata address.

web_loader.py imports validate_url() from here so the logic lives in one place.

Raises SSRFBlockedError (a RAGLabError subclass) on any violation.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

from src.core.exceptions import SSRFBlockedError

_BLOCKED_NETWORKS = [
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),    # link-local / AWS metadata
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("::1/128"),           # IPv6 loopback
    ipaddress.ip_network("fc00::/7"),           # IPv6 unique-local
    ipaddress.ip_network("fe80::/10"),          # IPv6 link-local
]


def _is_private(hostname: str) -> bool:
    """Return True if the resolved IP falls in any blocked network."""
    try:
        addr = ipaddress.ip_address(socket.gethostbyname(hostname))
    except (socket.gaierror, ValueError):
        return True  # Can't resolve → block
    return any(addr in net for net in _BLOCKED_NETWORKS)


def validate_url(url: str) -> str:
    """
    Validate a URL for outbound fetch safety.
    Returns the validated URL unchanged on success.
    Raises SSRFBlockedError on any violation.
    """
    parsed = urlparse(url)

    if parsed.scheme not in {"http", "https"}:
        raise SSRFBlockedError(
            f"Unsupported URL scheme '{parsed.scheme}'. Only http/https allowed."
        )

    if not parsed.hostname:
        raise SSRFBlockedError("URL has no hostname.")

    if _is_private(parsed.hostname):
        raise SSRFBlockedError(
            f"URL '{url}' resolves to a private/blocked address."
        )

    return url


def validate_redirect(url: str) -> None:
    """
    Validate a redirect URL returned during an HTTP request.
    Raises SSRFBlockedError if the redirect leads to a private address.
    """
    parsed = urlparse(url)
    if parsed.hostname and _is_private(parsed.hostname):
        raise SSRFBlockedError(f"Redirect led to private address: {url}")
