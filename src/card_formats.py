"""Literature-card fields and portable UTF-8 exports. Do not infer missing metadata."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from typing import Any

from src import publication
from src.export_text import literal_cell, portable_markdown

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

EXTENDED_CSV = "CSV（含出版信息）"
EXPORT_FORMATS = {
    "Markdown": ("md", "text/markdown"),
    "BibTeX": ("bib", "application/x-bibtex"),
    "RIS": ("ris", "application/x-research-info-systems"),
    "CSV": ("csv", "text/csv"),
    EXTENDED_CSV: ("csv", "text/csv"),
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
    publication_type = _field(row, "publication_type")
    venue, volume, issue, pages, doi = (
        _field(row, key) for key in ("venue", "volume", "issue", "pages", "doi")
    )
    # Leave article numbers, compound ranges and nonstandard locators intact.
    page_range = re.fullmatch(r"([a-zA-Z]*\d+)\s*(?:--?|–|—)\s*([a-zA-Z]*\d+)", pages)
    if kind == "RIS":
        ris_type = {"journal": "JOUR", "conference": "CPAPER"}.get(publication_type, "GEN")
        # Zotero's RIS translator reads proceedings titles from C3 and
        # interprets T2 as the conference name for that entry type.
        venue_tag = {"journal": "JF", "conference": "C3"}.get(publication_type, "T2")
        tags = [("TY", ris_type), ("ID", identifier), ("TI", title)]
        tags.extend(("AU", author) for author in authors)
        tags.extend(
            [
                ("PY", year),
                ("KW", topic),
                (venue_tag, venue),
                ("VL", volume),
                ("IS", issue),
                ("SP", page_range[1] if page_range else pages),
                ("EP", page_range[2] if page_range else ""),
                ("DO", doi),
            ]
        )
        lines = [f"{tag}  - {value}" for tag, value in tags if value]
        return "\r\n".join([*lines, "ER  - ", ""])

    entry, container = {"journal": ("article", "journal"), "conference": ("inproceedings", "booktitle")}.get(
        publication_type, ("misc", "howpublished")
    )
    fields = [
        ("title", title),
        ("author", " and ".join(authors)),
        ("year", year),
        ("keywords", topic),
        (container, venue),
        ("volume", volume),
        ("number", issue),
        ("pages", "--".join(page_range.groups()) if page_range else pages),
        ("doi", doi),
    ]
    # Identifiers need to survive reference-manager imports byte for byte.
    # DOI syntax was checked before storage. Never copy raw braces from legacy data.
    values = []
    for field, text in fields:
        if text:
            value = text if field == "doi" and not re.search(r"[{}\\]", text) else text.translate(_TEX)
            values.append(f"  {field} = {{{value}}}")
    return f"@{entry}{{{identifier},\n" + ",\n".join(values) + "\n}\n"


def format_cards(rows: Iterable[dict[str, Any]], kind: str) -> str:
    """Stream rows from the scoped query into the requested download."""
    if kind not in EXPORT_FORMATS:
        raise ValueError("不支持这种卡片格式。")
    output = io.StringIO(newline="")
    writer = csv.writer(output) if kind in {"CSV", EXTENDED_CSV} else None
    columns = CARD_FIELD_LABELS | publication.LABELS if kind == EXTENDED_CSV else CARD_FIELD_LABELS
    count = 0
    for row in rows:
        if writer:
            if not count:
                output.write("\ufeff")
                writer.writerow(columns.values())
            data = row | publication.displayed(row) if kind == EXTENDED_CSV else row
            writer.writerow(literal_cell(_clean(data.get(key))) for key in columns)
        elif kind == "Markdown":
            if count:
                output.write("\n\n---\n\n")
            output.write(portable_markdown(row["markdown"]))
            info = publication.displayed(row)
            if info:
                output.write("\n\n## 出版信息\n")
                for key, value in info.items():
                    output.write(f"\n- {publication.LABELS[key]} · {portable_markdown(value)}")
        else:
            if count:
                output.write("\r\n" if kind == "RIS" else "\n")
            output.write(_reference(row, kind))
        count += 1
    if not count:
        raise PermissionError("卡片已移除或共享范围已变化。")
    return output.getvalue()
