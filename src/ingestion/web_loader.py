"""
Web / URL loader with SSRF protection.

Blocks:
  - Private IP ranges (RFC 1918, loopback, link-local, AWS metadata)
  - Non-HTTP(S) schemes
  - Redirects to private addresses

Content size is capped at 10 MiB.
Uses trafilatura for content extraction (handles JS-heavy pages better than
raw BeautifulSoup), with BeautifulSoup as fallback.
"""

from __future__ import annotations

from pathlib import Path

from src.core.exceptions import DocumentProcessingError, SSRFBlockedError
from src.ingestion.loader import BaseLoader, RawDocument
from src.security.ssrf_guard import validate_redirect, validate_url as _validate_url_guard

_MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MiB
_TIMEOUT_SECONDS = 15


def _validate_url(url: str) -> None:
    _validate_url_guard(url)


class WebLoader(BaseLoader):
    def load(self, source: str | Path) -> list[RawDocument]:
        try:
            import requests
        except ImportError as exc:
            raise DocumentProcessingError(
                "requests is required for web loading."
            ) from exc

        url = str(source)
        _validate_url(url)

        try:
            resp = requests.get(
                url,
                timeout=_TIMEOUT_SECONDS,
                allow_redirects=True,
                stream=True,
                headers={"User-Agent": "Mozilla/5.0 (compatible; RAGLab-Ingestion/1.0)"},
            )
            resp.raise_for_status()

            final_url = resp.url
            validate_redirect(final_url)

            content = b""
            for chunk in resp.iter_content(chunk_size=8192):
                content += chunk
                if len(content) > _MAX_RESPONSE_BYTES:
                    raise DocumentProcessingError(
                        f"Response from '{url}' exceeds 10 MiB limit."
                    )

        except SSRFBlockedError:
            raise
        except requests.RequestException as exc:
            raise DocumentProcessingError(
                f"Failed to fetch '{url}': {exc}"
            ) from exc

        content_type = resp.headers.get("content-type", "")
        if "text" not in content_type and "html" not in content_type:
            raise DocumentProcessingError(
                f"Non-text content type '{content_type}' at '{url}'."
            )

        html = content.decode("utf-8", errors="replace")

        # Try trafilatura first — better at extracting main content
        text, title = _extract_with_trafilatura(html, url)

        # Fallback to BeautifulSoup if trafilatura got nothing
        if not text or len(text.strip()) < 50:
            text, title = _extract_with_bs4(html, url, title)

        if not text or not text.strip():
            raise DocumentProcessingError(f"No text content extracted from '{url}'.")

        return [RawDocument(
            text=text,
            source_type="url",
            filename=(title or url)[:200],
            source_url=url,
            metadata={
                "title": title or url,
                "url": url,
                "content_type": content_type,
                "content_length_bytes": len(content),
            },
        )]


def _extract_with_trafilatura(html: str, url: str) -> tuple[str, str]:
    try:
        import trafilatura
    except ImportError:
        return "", ""

    text = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        no_fallback=False,
        favor_recall=True,
    ) or ""

    title = ""
    try:
        meta = trafilatura.extract_metadata(html, default_url=url)
        title = (meta.title if meta and meta.title else "") or ""
    except Exception:
        pass

    return text, title


def _extract_with_bs4(html: str, url: str, existing_title: str) -> tuple[str, str]:
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return "", existing_title

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    title_tag = soup.find("title")
    title = existing_title or (title_tag.get_text(strip=True) if title_tag else url)

    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = main.get_text(separator="\n", strip=True) if main else soup.get_text(separator="\n", strip=True)

    return text, title
