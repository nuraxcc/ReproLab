"""Shared helpers that keep secrets out of traces, reports and containers."""

from urllib.parse import urlsplit, urlunsplit


def redact_url(url: str) -> str:
    """Drop credentials (`https://token@host/...`) so they never reach traces or reports."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    # `ssh://git@host/...` — обычный пользователь git, это не секрет
    if parts.scheme and "@" in parts.netloc and (parts.password or parts.username != "git"):
        host = parts.netloc.rsplit("@", 1)[1]
        return urlunsplit((parts.scheme, f"***@{host}", parts.path, parts.query, parts.fragment))
    return url
