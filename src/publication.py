"""User-verified bibliographic fields kept separate from generated summaries."""

from __future__ import annotations

import re
import unicodedata
from typing import Any
from urllib.parse import unquote, urlsplit

TYPES = {"": "未指定", "journal": "期刊论文", "conference": "会议论文"}
LABELS = {
    "publication_type": "出版类型",
    "venue": "期刊或会议论文集",
    "volume": "卷",
    "issue": "期",
    "pages": "页码或文章编号",
    "doi": "DOI",
}
LIMITS = {"publication_type": 16, "venue": 300, "volume": 50, "issue": 50, "pages": 80, "doi": 512}


def _doi(value: str) -> str:
    """Normalize common resolver URLs locally. No lookup or registration claim."""
    if not value:
        return ""
    if value.lower().startswith(("http://", "https://")):
        try:
            url = urlsplit(value)
            if url.netloc.lower() not in {"doi.org", "dx.doi.org"}:
                raise ValueError
            value = unquote(url.path.removeprefix("/"), errors="strict")
        except ValueError:
            raise ValueError("请填写 DOI 编号或 doi.org 链接。") from None
    else:
        value = re.sub(r"(?i)^doi:\s*", "", value)
    if not re.fullmatch(r'10\.[0-9]{4,9}(?:\.[0-9]+)*/[^\s{}\\"]+', value) or any(
        unicodedata.category(c).startswith("C") for c in value
    ):
        raise ValueError("请检查 DOI 格式，应以 10. 开头并包含斜杠和后缀。暂不确定可留空。")
    return value


def normalize(fields: dict[str, str]) -> dict[str, str]:
    data = {}
    for key, label in LABELS.items():
        value = fields.get(key, "")
        if (
            not isinstance(value, str)
            or len(value.strip()) > LIMITS[key]
            or any(unicodedata.category(c) in {"Cc", "Cs", "Zl", "Zp"} for c in value)
        ):
            raise ValueError(f"{label}请使用不超过 {LIMITS[key]} 个字符的单行文本。")
        data[key] = value.strip()
    if data["publication_type"] not in TYPES:
        raise ValueError("请选择可用的出版类型。")
    data["doi"] = _doi(data["doi"])
    return data


def displayed(row: dict[str, Any]) -> dict[str, str]:
    return {
        key: TYPES.get(row[key], "") if key == "publication_type" else row[key]
        for key in LABELS
        if row.get(key)
    }
