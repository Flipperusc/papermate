"""Text handling shared by the notebook, topic, card and Q&A exporters."""

from __future__ import annotations

import html
import re
from typing import Any

_FORMULA = re.compile(r"^[\s\x00-\x1f\ufeff\u200b\u200e\u200f]*[=+\-@＝＋－＠]")


def literal_cell(value: Any) -> str:
    text = "" if value is None else str(value).replace("\x00", "")
    return "'" + text if _FORMULA.match(text) else text


def literal_markdown(value: str) -> str:
    """Quote a document-supplied title, section, or arbitrary evidence, never treating it as markup."""
    escaped = re.sub(r"([\\\x60*{}\[\]()#+!|~]|(?<!\w)_|_(?!\w))", r"\\\1", html.escape(value, quote=False))
    # Preserve filename suffixes, ordinary hyphens and decimals in plain
    # text while keeping list markers and headings literal in Markdown.
    return re.sub(r"(?m)^([ \t]*(?:\d+)?)([-=]|(?<=\d)\.(?=\s))", r"\1\\\2", escaped)


def portable_markdown(value: str) -> str:
    """Keep authored Markdown lists, quotes and math. Avoid raw HTML and automatic image loads."""
    return value.replace("<", "&lt;").replace("![", "&#33;[")
