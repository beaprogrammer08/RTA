from __future__ import annotations

import hashlib
import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Protocol


class SourceUrlError(ValueError):
    pass


@dataclass(frozen=True)
class FetchResult:
    url: str
    status: int
    ok: bool
    final_url: str = ""
    title: str = ""
    text: str = ""
    content_type: str = ""
    fetched_at: str = ""
    content_hash: str = ""
    error: str = ""


class SourceFetcher(Protocol):
    def fetch(self, url: str) -> FetchResult:
        ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def validate_url(url: str, allow_private: bool = False) -> str:
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise SourceUrlError("only http and https URLs are allowed")
    if not parsed.hostname:
        raise SourceUrlError("URL must include a host")
    if parsed.username or parsed.password:
        raise SourceUrlError("URLs with embedded credentials are not allowed")

    host = parsed.hostname.lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(
        (".local", ".internal", ".localhost")
    ):
        if not allow_private:
            raise SourceUrlError(f"internal host is not allowed: {host}")
        return url.strip()

    if allow_private:
        return url.strip()

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SourceUrlError(f"could not resolve host {host!r}: {exc}") from exc

    for info in addresses:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise SourceUrlError(f"private or reserved address is not allowed: {host}")

    return url.strip()


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_private: bool) -> None:
        super().__init__()
        self._allow_private = allow_private

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_url(newurl, allow_private=self._allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "svg", "template"}:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in {"p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "svg", "template"}:
            if self._skip_depth:
                self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self._title_parts.append(data)
        else:
            self._parts.append(data)

    def text(self) -> str:
        lines = (" ".join(line.split()) for line in "".join(self._parts).splitlines())
        return "\n".join(line for line in lines if line)

    def title(self) -> str:
        return " ".join("".join(self._title_parts).split())


def _extract_text(body: str, content_type: str) -> tuple[str, str]:
    if "html" in content_type.lower() or body.lstrip().startswith("<"):
        parser = _TextExtractor()
        parser.feed(body)
        parser.close()
        return parser.title(), parser.text()
    return "", "\n".join(line.strip() for line in body.splitlines() if line.strip())


class HttpSourceFetcher:
    def __init__(
        self,
        timeout_seconds: float = 20.0,
        max_bytes: int = 5_000_000,
        user_agent: str = "review-to-action/0.1 (explicit-source-fetch)",
        allow_private: bool = False,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.user_agent = user_agent
        self.allow_private = allow_private

    def _opener(self) -> urllib.request.OpenerDirector:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _SafeRedirectHandler(self.allow_private),
        )

    def fetch(self, url: str) -> FetchResult:
        fetched_at = _utc_now()
        try:
            safe_url = validate_url(url, allow_private=self.allow_private)
            request = urllib.request.Request(
                safe_url,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "text/html,text/plain;q=0.9,*/*;q=0.5",
                },
            )
            with self._opener().open(request, timeout=self.timeout_seconds) as response:
                status = int(response.getcode() or 0)
                content_type = response.headers.get("Content-Type", "")
                charset = response.headers.get_content_charset() or "utf-8"
                raw = response.read(self.max_bytes + 1)
                final_url = response.geturl()
            if len(raw) > self.max_bytes:
                raise SourceUrlError(f"response exceeds max_bytes ({self.max_bytes})")
            body = raw.decode(charset, errors="replace")
            title, text = _extract_text(body, content_type)
            digest = hashlib.sha256(body.encode("utf-8", errors="replace")).hexdigest()
            return FetchResult(
                url=url,
                status=status,
                ok=200 <= status < 400 and bool(text),
                final_url=final_url,
                title=title,
                text=text,
                content_type=content_type,
                fetched_at=fetched_at,
                content_hash=f"sha256:{digest}",
            )
        except urllib.error.HTTPError as exc:
            return FetchResult(
                url=url,
                status=int(exc.code),
                ok=False,
                final_url=getattr(exc, "url", url) or url,
                fetched_at=fetched_at,
                error=f"HTTP {exc.code}",
            )
        except Exception as exc:
            return FetchResult(
                url=url,
                status=0,
                ok=False,
                fetched_at=fetched_at,
                error=str(exc),
            )


class UnimplementedSourceFetcher:
    def fetch(self, url: str) -> FetchResult:
        raise NotImplementedError("Source fetching is not configured")
