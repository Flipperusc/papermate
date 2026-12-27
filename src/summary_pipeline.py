"""Extract a short, traceable reading guide from the paper without a model."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any


class SummaryPipeline:
    """Select original passages, retaining their chunk IDs, pages and headings."""

    @staticmethod
    def highlights(chunks: Iterable[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 12))
        priorities = {
            "abstract": 0,
            "摘要": 0,
            "introduction": 1,
            "引言": 1,
            "method": 2,
            "方法": 2,
            "experiments": 3,
            "实验": 3,
            "results": 4,
            "结果": 4,
            "conclusion": 5,
            "结论": 5,
        }
        sections: dict[str, tuple[int, int, dict[str, Any]]] = {}
        extras = []
        seen: set[str] = set()
        for index, chunk in enumerate(chunks):
            if chunk.get("chunk_type", "text") not in {"text", "paragraph"}:
                continue
            section = str(chunk.get("section_title") or "").strip().casefold()
            if section in {"references", "bibliography", "参考文献", "acknowledgments"}:
                continue
            text = str(chunk.get("text") or "")
            # Keep exact substrings so that the link can be verified even after a reparse.
            for sentence in re.split(r"(?<=[.?!])\s+|(?<=[。！？])|\n+", text):
                sentence = sentence.strip()
                if (
                    not 22 <= len(sentence) <= 460
                    or sentence in seen
                    or sentence.startswith(("<", "|", "#", "!["))
                ):
                    continue
                if not re.search(r"[a-zA-Z\u4e00-\u9fff]{3,}", sentence):
                    continue
                excerpt = {k: chunk.get(k) for k in ("chunk_id", "page_num", "section_title")}
                excerpt["text_preview"] = sentence
                seen.add(sentence)
                if section and section not in sections:
                    sections[section] = (priorities.get(section, 9), index, excerpt)
                elif len(extras) < limit:
                    extras.append((index, excerpt))
                break
        selected = sorted(sections.values(), key=lambda row: row[:2])[:limit]
        # Include an ending section when a paper has more than five standard sections.
        endings = [row for row in sections.values() if row[0] == 5]
        if limit > 1 and endings and endings[0] not in selected:
            selected[-1] = endings[0]
        passages = [(i, item) for _, i, item in selected] + extras[: limit - len(selected)]
        return [item for _, item in sorted(passages, key=lambda pair: pair[0])]

    def summarize(self, paper_text: str) -> str:
        """Plain-text API for callers without page metadata."""
        paragraphs = re.split(r"\n+|(?<=[。！？])|(?<=[.!?])\s+", paper_text)
        return "\n\n".join(item["text_preview"] for item in self.highlights({"text": p} for p in paragraphs))
