"""Bounded reader previews. Only paper-owned local assets can supply image bytes."""

from __future__ import annotations

import base64
import html
import re
import secrets
from pathlib import Path
from typing import Any

from src.document_assets import available_images, figure_preview


class InlineFigures:
    """Expand opaque placeholders after sanitizing Markdown. Never trust an input img tag."""

    def __init__(self, paper: dict[str, Any]):
        self._paths = {path: n for n, path in enumerate(available_images(paper), 1)}
        self._nonce = secrets.token_hex(12)
        self._markers: dict[str, str] = {}
        self._remaining_bytes = 2 * 1024**2
        self._remaining_count = 16

    def mark(self, image: dict[str, Any]) -> str | None:
        if self._remaining_count <= 0 or self._remaining_bytes <= 0 or not image.get("path"):
            return None
        try:
            path = Path(image["path"]).resolve()
        except (OSError, ValueError, TypeError):
            return None
        if path not in self._paths:
            return None
        self._remaining_count -= 1
        preview = figure_preview(path)
        if not preview or len(preview) > self._remaining_bytes:
            return None
        self._remaining_bytes -= len(preview)
        label = html.escape(str(image.get("label") or f"插图 {self._paths[path]}")[:140], quote=True)
        data = base64.b64encode(preview).decode("ascii")
        marker = f"<span>{self._nonce}-{len(self._markers)}</span>"
        self._markers[marker] = (
            '<span class="pm-figure">'
            f'<img loading="lazy" alt="{label}" src="data:image/jpeg;base64,{data}">'
            f"{label}</span>"
        )
        return marker

    def expand(self, markup: str) -> str:
        if not self._markers:
            return markup
        # Replace complete tags only. Never substitute data in attribute values.
        return re.sub(rf"<span>{self._nonce}-\d+</span>", lambda m: self._markers.get(m[0], ""), markup)
