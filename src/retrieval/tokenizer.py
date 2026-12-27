"""Tokenizer for BM25 keyword retrieval."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Bump when document tokenization changes. Older snapshots are retokenized at load time.
TF_FIELD = "tf_v1"


def term_counts(text: str) -> dict[str, int]:
    """Count all occurrences, including boosted section and entity terms."""
    return dict(Counter(tokenize_text(text, unique=False)))


STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "or",
    "to",
    "in",
    "for",
    "本文",
    "论文",
    "作者",
    "什么",
    "哪些",
    "是否",
    "有没有",
    "请",
}

_LETTER = r"A-Za-zÀ-ÖØ-öø-ÿΑ-Ωα-ω"
TOKEN_PATTERN = re.compile(rf"[{_LETTER}0-9]+(?:[-_.][{_LETTER}0-9]+)*\.?|[\u4e00-\u9fff]+")
NUMBERED_ENTITY_PATTERN = re.compile(
    r"(?P<label>(?<![A-Za-z0-9])(?i:table|tab|figure|fig|equation|eq)\.?|表|图|公式)"
    r"[ \t]*(?:\([ \t]*(?P<paren>\d+(?:\.\d+)*)[ \t]*\)|(?P<number>\d+(?:\.\d+)*)"
    r"|(?P<roman>[IVXLCDM]{1,12}))(?![A-Za-z0-9])"
)
_ROMAN = re.compile(r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})")
_ROMAN_DIGITS = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_PDF_DASHES = str.maketrans({ch: "-" for ch in "‐‑‒–−"} | {"\u00ad": None})
_LINE_BREAK = re.compile(r"(?<=[A-Za-z])-[ \t]*\r?\n[ \t]*(?=[a-z])")
_LABELS = {
    "tab": "table",
    "fig": "figure",
    "eq": "equation",
    "表": "table",
    "图": "figure",
    "公式": "equation",
}
_MODEL_NUMBER = re.compile(r"^[a-z][a-z0-9]*[-_]\d+[a-z0-9]*$")


def normalize_search_text(text: str) -> str:
    """Fold typographic forms only for matching. Keep source text untouched."""
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text).translate(_PDF_DASHES)
    if "-" in text and "\n" in text:
        text = _LINE_BREAK.sub("", text)
    return text


def numbered_entity(match: re.Match[str]) -> str:
    """Canonical English label and number, retaining decimal subsection numbers."""
    label = match["label"].lower().rstrip(".")
    number = match["number"] or match["paren"]
    if not number:
        roman = match["roman"]
        if not _ROMAN.fullmatch(roman):
            return ""
        value = previous = 0
        for char in reversed(roman):
            digit = _ROMAN_DIGITS[char]
            value += digit if digit >= previous else -digit
            previous = digit
        number = str(value)
    return f"{_LABELS.get(label, label)} {number}"


def tokenize_text(text: str, *, unique: bool = True) -> list[str]:
    """Tokenize paper text for BM25 while preserving common scientific entities."""
    normalized_text = normalize_search_text(str(text or ""))
    tokens: list[str] = []

    for match in NUMBERED_ENTITY_PATTERN.finditer(normalized_text):
        canonical = numbered_entity(match)
        if canonical:
            tokens.extend((canonical, canonical.replace(" ", "-")))

    for match in TOKEN_PATTERN.finditer(normalized_text):
        token = normalize_token(match.group(0))
        if not token or token in STOPWORDS:
            continue

        if is_cjk(token):
            tokens.extend(tokenize_cjk(token))
        else:
            tokens.append(token)
            if ("-" in token or "_" in token) and _MODEL_NUMBER.fullmatch(token):
                tokens.append(token.replace("-", "").replace("_", ""))

    return unique_preserve_order(tokens) if unique else tokens


def normalize_token(token: str) -> str:
    """Normalize one token without removing internal paper-entity symbols."""
    normalized = token.lower().strip()
    normalized = normalized.strip("'\"“”‘’()[]{}<>:,;!?/\\")
    normalized = normalized.strip("-_")
    if normalized.endswith(".") and normalized not in {"eq.", "fig."}:
        normalized = normalized.rstrip(".")
    return normalized


def tokenize_cjk(token: str) -> list[str]:
    """Tokenize continuous CJK text into whole-span and n-gram tokens."""
    if token in STOPWORDS:
        return []
    if len(token) <= 1:
        return [token]

    tokens = [token] if len(token) > 3 else []
    tokens.extend(token[index : index + 2] for index in range(0, len(token) - 1))
    if len(token) >= 3:
        tokens.extend(token[index : index + 3] for index in range(0, len(token) - 2))
    return [item for item in tokens if item not in STOPWORDS]


def is_cjk(token: str) -> bool:
    """Return whether a token is made only of CJK characters."""
    return bool(token) and "\u4e00" <= token[0] <= "\u9fff" and all("\u4e00" <= c <= "\u9fff" for c in token)


def unique_preserve_order(tokens: list[str]) -> list[str]:
    """Deduplicate tokens while keeping stable order."""
    seen: set[str] = set()
    unique_tokens: list[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        unique_tokens.append(token)
    return unique_tokens
