"""Local checks for citation references. These do not judge scientific correctness."""

from __future__ import annotations

import re
from typing import Any

CITED = re.compile(r"[\[【]\s*片段\s*(\d{1,8})\s*[\]】]")
AVAILABLE = re.compile(r"^\[片段(\d{1,8})\s*\|", re.MULTILINE)


def _parse_page(value: Any) -> re.Match[str] | None:
    return re.fullmatch(r"(?:第\s*)?([0-9]{1,9})\s*页?", str(value or "").strip())


def page_label(value: Any) -> str:
    """The prompt and legacy snapshots can use 第2页, 第 2 页 or an integer."""
    match = _parse_page(value)
    if match:
        return f"第 {match[1]} 页"
    return str(value or "").strip() or "未知页"


def matches_source(ref: dict[str, Any], current: dict[str, Any] | None) -> bool:
    """Never link an old quotation to a page number reused after a reparse."""
    if not current or current.get("chunk_id") != ref.get("chunk_id"):
        return False
    excerpt = str(ref.get("text_preview") or ref.get("text") or "").strip()
    if not excerpt or excerpt not in str(current.get("text") or ""):
        return False
    label = str(ref.get("page_num") or "").strip()
    if label in ("", "未知页"):
        return True
    match = _parse_page(label)
    return bool(match and int(match[1]) == int(current.get("page_num") or 0))


def citation_report(answer: str, citations: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Compare model-authored labels with independently constructed references."""
    available = {
        int(ref["citation_id"])
        for ref in citations
        if re.fullmatch(r"\d{1,8}", str(ref.get("citation_id", "")))
    }
    mentioned = {int(value) for value in CITED.findall(answer)}
    return {"matched": sorted(mentioned & available), "unknown": sorted(mentioned - available)}


class EvaluationService:
    """Report mechanical citation diagnostics for a generated answer."""

    def evaluate_answer(
        self, question: str, answer: str, context: str, *, citations: list[dict[str, Any]] | None = None
    ) -> dict[str, float]:
        references = (
            citations
            if citations is not None
            else [{"citation_id": value} for value in AVAILABLE.findall(context)]
        )
        report = citation_report(answer, references)
        return {
            "question_present": float(bool(question.strip())),
            "answer_present": float(bool(answer.strip())),
            "available_references": float(len(references)),
            "matched_references": float(len(report["matched"])),
            "unknown_references": float(len(report["unknown"])),
        }
