import json
from hashlib import sha256
from urllib.parse import unquote_plus, urlsplit, urlunsplit

from scrapy import Request


TRACKING_PARAMETERS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content"}


def normalize_url(url: str) -> str:
    """Build a conservative identity for an absolute HTTP(S) URL."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
        raise ValueError("Expected an absolute HTTP(S) URL without credentials")

    # Keep the original spelling, order and multiplicity of remaining query fields.
    query = "&".join(
        field for field in parts.query.split("&")
        if unquote_plus(field.partition("=")[0]) not in TRACKING_PARAMETERS
    )
    # HTTP sends an empty root path as '/'. A slash on any other path may matter.
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path or "/", query, ""))


def is_allowed_url(url: str, allowed_domains: list[str]) -> bool:
    try:
        parts = urlsplit(url)
        _ = parts.port  # Reject invalid ports before a request reaches the downloader.
        return (
            parts.scheme in {"http", "https"}
            and parts.username is None
            and parts.hostname in allowed_domains
        )
    except ValueError:
        return False


class CrawlRequestFingerprinter:
    def fingerprint(self, request: Request) -> bytes:
        # Scrapy owns the seen set. This class defines which requests count as equal.
        identity = (request.method, normalize_url(request.url), request.body.hex())
        return sha256(json.dumps(identity).encode("utf-8")).digest()
