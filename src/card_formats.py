"""Literature-card fields and portable UTF-8 exports. Do not infer missing metadata."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from typing import Any

UNKNOWN_VALUE = "原文未明确说明"
CARD_FIELD_LABELS = {
    "title": "论文标题",
    "authors": "作者",
    "year": "年份",
    "research_field": "研究领域",
    "research_question": "研究问题",
    "method_summary": "方法概述",
    "datasets": "实验数据集",
}

EXPORT_FORMATS = {
    "Markdown": ("md", "text/markdown"),
    "BibTeX": ("bib", "application/x-bibtex"),
    "RIS": ("ris", "application/x-research-info-systems"),
    "CSV": ("csv", "text/csv"),
}

_TEX = str.maketrans(
    {
        **{char: "\\" + char for char in "&%$#_{}"},
        "\\": r"\textbackslash{}",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
    }
)


def _clean(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text == UNKNOWN_VALUE else text.replace("\x00", "")


def _cell(value: Any) -> str:
    # Keep cells that look like spreadsheet formulas literal when opened in Excel.
    text = _clean(value)
    return "'" + text if text.startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠")) else text


def _field(row: dict[str, Any], key: str) -> str:
    return " ".join(_clean(row.get(key)).split())


def _reference(row: dict[str, Any], kind: str) -> str:
    title = _field(row, "title")
    authors = [
        " ".join(name.split())
        for name in re.split(r"(?i)\s+and\s+|[;；、\r\n]+", _clean(row.get("authors")))
        if name.strip()
    ]
    year = _field(row, "year")
    if not re.fullmatch(r"[0-9]{4}", year):
        year = ""
    topic = _field(row, "research_field")
    identifier = f"PaperMate{int(row['card_id'])}"
    if kind == "RIS":
        tags = [("TY", "GEN"), ("ID", identifier), ("TI", title)]
        tags.extend(("AU", author) for author in authors)
        tags.extend([("PY", year), ("KW", topic)])
        lines = [f"{tag}  - {value}" for tag, value in tags if value]
        return "\r\n".join([*lines, "ER  - ", ""])

    # A card does not establish publication type, venue, DOI or issue.
    fields = [("title", title), ("author", " and ".join(authors)), ("year", year), ("keywords", topic)]
    values = [f"  {field} = {{{text.translate(_TEX)}}}" for field, text in fields if text]
    return f"@misc{{{identifier},\n" + ",\n".join(values) + "\n}\n"


def format_cards(rows: Iterable[dict[str, Any]], kind: str) -> str:
    """Stream rows from the scoped query into the requested download."""
    if kind not in EXPORT_FORMATS:
        raise ValueError("不支持这种卡片格式。")
    output = io.StringIO(newline="")
    writer = csv.writer(output) if kind == "CSV" else None
    count = 0
    for row in rows:
        if writer:
            if not count:
                output.write("\ufeff")
                writer.writerow(CARD_FIELD_LABELS.values())
            writer.writerow(_cell(row.get(key)) for key in CARD_FIELD_LABELS)
        elif kind == "Markdown":
            if count:
                output.write("\n\n---\n\n")
            output.write(row["markdown"])
        else:
            if count:
                output.write("\r\n" if kind == "RIS" else "\n")
            output.write(_reference(row, kind))
        count += 1
    if not count:
        raise PermissionError("卡片已移除或共享范围已变化。")
    return output.getvalue()
