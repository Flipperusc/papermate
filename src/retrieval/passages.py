"""Choose verbatim, question-relevant windows for long sources.

Only offsets into the original text are returned as citations. A model can see
a table header plus a contiguous group of complete rows, never a reconstructed
row, a partial cell or a summary presented as a quote.
"""

from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass

from src.retrieval.tokenizer import NUMBERED_ENTITY_PATTERN, numbered_entity, tokenize_text

_QUESTION_WORDS = {
    "what",
    "why",
    "when",
    "where",
    "who",
    "which",
    "how",
    "does",
    "are",
    "was",
    "is",
    "did",
    "can",
}
_SEPARATOR = re.compile(r"(?m)^\|(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*$")
_BREAKS = ".!?。！？；\n"
_DASHES = str.maketrans({ch: "-" for ch in "‐‑‒–−"})


@dataclass(frozen=True)
class Passage:
    text: str
    quote: str
    abridged: bool = False


class PassageFocus:
    """Find the smallest span covering the highest weighted set of distinct terms."""

    def __init__(self, question: str):
        terms = [t for t in tokenize_text(question) if 1 < len(t) <= 72 and t not in _QUESTION_WORDS][:28]
        self.entities = {t for t in terms if " " in t}
        expressions = []
        for word in terms:
            if " " in word:
                continue
            pattern = re.escape(word)
            if word.isascii():
                pattern = rf"(?<![a-z0-9]){pattern}(?![a-z0-9])"
            expressions.append(f"(?i:{pattern})")
        if self.entities:
            expressions.insert(0, NUMBERED_ENTITY_PATTERN.pattern)
        self.find = re.compile("|".join(expressions)) if expressions else None

    def _hits(self, text: str):
        if not self.find:
            return
        # Dash replacement is one-to-one, so offsets refer to the original PDF.
        normalized = text if text.isascii() else text.translate(_DASHES)
        for match in self.find.finditer(normalized):
            if self.entities and match["label"]:
                term = numbered_entity(match)
                if term in self.entities:
                    yield match.start(), match.end(), term, 14
            else:
                term = match.group().lower()
                yield match.start(), match.end(), term, min(8, len(term))

    def anchor(self, text: str, span: int) -> tuple[int, int] | None:
        window = deque()
        counts: Counter[str] = Counter()
        best = (0, 0)
        bounds = None
        score = 0
        for start, end, term, weight in self._hits(text):
            if end - start > span:
                continue
            if not counts[term]:
                score += weight
            counts[term] += 1
            window.append((start, term, weight))
            while window and (end - window[0][0] > span or counts[window[0][1]] > 1):
                _, old, points = window.popleft()
                counts[old] -= 1
                if not counts[old]:
                    score -= points
            rank = (score, window[0][0] - end)
            if rank > best:
                bounds = (window[0][0], end)
                best = rank
        return bounds

    def quote(self, text: str, size: int = 300) -> str:
        if len(text) <= size:
            return text
        anchor = self.anchor(text, size * 2 // 3)
        if not anchor:
            return text[:size]
        return _span(text, anchor, size)

    def select(self, text: str, kind: str, limit: int) -> Passage | None:
        if len(text) <= limit:
            return Passage(text, self.quote(text))
        if limit < 160:
            return None
        if kind == "table" or _SEPARATOR.search(text):
            return self._table(text, limit)
        anchor = self.anchor(text, min(600, limit * 2 // 3))
        if not anchor:
            return None
        selected = _span(text, anchor, limit)
        return Passage(selected, self.quote(selected), True)

    def _table(self, text: str, limit: int) -> Passage | None:
        separator = _SEPARATOR.search(text)
        if not separator:
            return None
        header = text[: separator.end()]
        data = text[separator.end() :].lstrip("\r\n")
        available = limit - len(header) - 1
        if available < 12:
            return None
        anchor = self.anchor(data, min(240, available))
        if not anchor:
            return None
        start = data.rfind("\n", 0, anchor[0]) + 1
        end = data.find("\n", anchor[1])
        if end < 0:
            end = len(data)
        rows = data[start:end]
        if len(rows) > available or not all(
            line.startswith("|") and line.rstrip().endswith("|") for line in rows.splitlines()
        ):
            return None
        return Passage(header + "\n" + rows, self.quote(rows), True)


def _span(text: str, anchor: tuple[int, int], size: int) -> str:
    """Keep both sides of a claim and trim partial sentences when possible."""
    left, right = anchor
    start = max(0, min(len(text) - size, left - (size - (right - left)) // 2))
    end = min(len(text), start + size)
    if start:
        cut = next(
            (
                i + 1
                for i in range(start, left)
                if text[i] in _BREAKS and (i + 1 == len(text) or not text[i + 1].isdigit())
            ),
            None,
        )
        if cut is not None:
            start = cut
    if end < len(text):
        cut = next(
            (
                i + 1
                for i in range(end - 1, right - 1, -1)
                if text[i] in _BREAKS and not text[i + 1].isdigit()
            ),
            None,
        )
        if cut is not None:
            end = cut
    return text[start:end].strip()
