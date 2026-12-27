"""Local checks for citation references. These do not judge scientific correctness."""

from __future__ import annotations

import re
from typing import Any

CITED = re.compile(r"[\[【]\s*片段\s*(\d{1,8})\s*[\]】]")
AVAILABLE = re.compile(r"^\[片段(\d{1,8})\s*\|", re.MULTILINE)


def citation_report(answer: str, citations: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Compare model-authored labels with independently constructed references."""
    available = {int(ref["citation_id"]) for ref in citations if str(ref.get("citation_id", "")).isdigit()}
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
