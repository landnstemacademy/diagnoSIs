"""Helpers for displaying and processing plain text from external sources."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from typing import ClassVar


class _TextExtractor(HTMLParser):
    _BLOCK_TAGS: ClassVar[set[str]] = {
        "article",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "h1",
        "h2",
        "h3",
        "h4",
        "li",
        "ol",
        "p",
        "section",
        "td",
        "th",
        "tr",
        "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._ignored_depth += 1
        elif not self._ignored_depth and tag in self._BLOCK_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._ignored_depth:
            self._ignored_depth -= 1
        elif not self._ignored_depth and tag in self._BLOCK_TAGS:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth:
            self.parts.append(data)


def plain_text(value: str) -> str:
    """Return readable text from plain, HTML-formatted, or escaped HTML content."""
    remaining = value
    for _ in range(2):
        parser = _TextExtractor()
        parser.feed(html.unescape(remaining))
        parser.close()
        cleaned = "".join(parser.parts)
        if cleaned == remaining:
            break
        remaining = cleaned
    return re.sub(r"\s+", " ", remaining).strip()
