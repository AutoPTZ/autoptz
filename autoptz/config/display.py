"""Display camera endpoints without exposing authentication details."""

from __future__ import annotations

import re

# Match userinfo greedily within the authority for older, unescaped '@' passwords.
_AUTH = re.compile(r"(\b[a-z][\w+.-]*://)[^/\s]*@", re.I)
_QUERY = re.compile(r"(\b(?:rtsps?|onvif|https?)://[^\s?#]+)[?#][^\s]*", re.I)


def display_address(text: str) -> str:
    """For names, captions and log lines only. Keep the original URI for capture."""
    if "://" not in text:
        return text
    return _QUERY.sub(r"\1", _AUTH.sub(r"\1", text))
