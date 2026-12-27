"""Explicit, read-only export of one member's work in a single live project.

Use the same scoped projections for preflight and download. Internal ids connect
records only inside the snapshot. In the archive they become local references.
"""

from __future__ import annotations

import io
import json
import sqlite3
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from src.db import read_snapshot
from src.evidence_search import SearchCriteria
from src.qa_records import decode_evidence
from src.research_notebook import EXCERPTS, IN_PROJECT
from src.research_topics import evidence_key
from src.team_service import get_project

GROUPS = {
    "reading": "笔记、标签与阅读进度",
    "research": "专题、摘录与检索条件",
    "annotations": "PDF 批注",
    "answers": "可见问答与引用",
    "cards": "我创建的卡片",
}
MAX_ROWS = 12000
MAX_BYTES = 12 * 1024 * 1024
CARD_FIELDS = (
    "title",
    "authors",
    "year",
    "research_field",
    "research_question",
    "method_summary",
    "datasets",
    "publication_type",
    "venue",
    "volume",
    "issue",
    "pages",
    "doi",
    "markdown",
    "created_at",
    "updated_at",
)


@dataclass(frozen=True)
class _Query:
    group: str
    sql: str
    order: str
    # Text fields that can grow independently of the row count.
    sizes: str


def _paper(fields: str, table: str, extra: str = "") -> str:
    return f"""SELECT p.paper_id,p.file_name,{fields} FROM {table} a JOIN live_papers p ON a.paper_id=p.paper_id
        WHERE a.user_id=:uid {IN_PROJECT} {extra}"""


def _project(fields: str, table: str, extra: str = "") -> str:
    return f"SELECT {fields} FROM {table} a {extra} WHERE a.user_id=:uid AND a.project_id=:project"


# The project itself is authorized in the same read transaction, including
# for searches and topics which have no paper or team id of their own.
_QUERIES = {
    "reading": _Query(
        "reading",
        _paper(
            "a.favorite,a.stage,a.pdf_bookmark,a.notes,a.notes_saved_at",
            "reading_state",
            "AND (a.favorite=1 OR a.pdf_bookmark IS NOT NULL OR a.stage<>'unread' OR a.notes<>'' OR a.revision>0)",
        ),
        "paper_id",
        "file_name notes",
    ),
    "tags": _Query(
        "reading", _paper("a.label,a.position", "reading_tags"), "paper_id,position", "file_name label"
    ),
    "excerpts": _Query(
        "research", EXCERPTS + IN_PROJECT, "excerpt_id", "file_name section_title quote annotation"
    ),
    "topics": _Query(
        "research",
        _project(
            "a.topic_id,a.title,a.question,a.notes,a.synthesis,a.synthesis_key,a.updated_at",
            "research_topics",
        ),
        "topic_id",
        "title question notes synthesis",
    ),
    "links": _Query(
        "research",
        _project(
            "a.topic_id,s.number,s.excerpt_id",
            "research_topics",
            "JOIN topic_sources s ON s.topic_id=a.topic_id",
        ),
        "topic_id,number",
        "",
    ),
    "searches": _Query(
        "research", _project("a.name,a.criteria_json", "saved_searches"), "name", "name criteria_json"
    ),
    "annotations": _Query(
        "annotations",
        _paper("a.page_num,a.phrase,a.note,a.created_at,a.updated_at,a.annotation_id", "pdf_annotations"),
        "paper_id,page_num,annotation_id",
        "file_name phrase note",
    ),
    "answers": _Query(
        "answers",
        _paper(
            "a.qa_log_id,a.question,a.answer,a.starred,a.citations_json,a.created_at",
            "qa_logs",
            "AND a.team_id=p.team_id AND a.project_id=p.project_id AND a.history_hidden_at IS NULL",
        ),
        "qa_log_id",
        "file_name question answer citations_json",
    ),
    "cards": _Query(
        "cards",
        _paper(
            "a.card_id," + ",".join("a." + field for field in CARD_FIELDS),
            "literature_cards",
            "AND a.team_id=p.team_id AND a.project_id=p.project_id",
        ),
        "card_id",
        "file_name " + " ".join(CARD_FIELDS),
    ),
}


@dataclass(frozen=True)
class ExportSize:
    rows: int
    bytes: int
    counts: dict[str, int]

    @property
    def warning(self) -> str:
        if not self.rows:
            return "所选范围还没有已保存的个人资料。"
        if self.rows > MAX_ROWS or self.bytes > MAX_BYTES:
            return "这份资料较大，请分批选择内容，或在单篇论文和专题中单独导出。"
        return ""


def _size(db: sqlite3.Connection, params: dict[str, int], groups: tuple[str, ...]) -> ExportSize:
    rows = size = 0
    counts = {}
    for key, q in _QUERIES.items():
        if q.group in groups:
            size_expr = "+".join(f"coalesce(length(cast({col} as blob)),0)" for col in q.sizes.split()) or "0"
            count, n = db.execute(
                f"SELECT count(*),coalesce(sum({size_expr}),0) FROM ({q.sql})", params
            ).fetchone()
            counts[key] = count
            rows += count
            size += n
    return ExportSize(rows, size, counts)


def _take(row: sqlite3.Row | dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    return {k: row[k] for k in fields if k in row.keys()}


def _topics(data, rows, excerpts) -> None:
    links = defaultdict(list)
    for row in rows("links"):
        number = row["number"]
        # A deleted or moved source keeps a numbered gap, never its old text.
        source = excerpts.get(row["excerpt_id"], {"current": False, "ref": None})
        links[row["topic_id"]].append({**source, "citation_id": number})
    for row in rows("topics"):
        sources = links[row["topic_id"]]
        key = evidence_key(row["question"], sources)
        outdated = bool(row["synthesis"] and (not key or key != row["synthesis_key"]))
        data["topics"].append(
            {
                **_take(row, ("title", "question", "notes", "updated_at")),
                "outdated": outdated,
                "synthesis": "" if outdated else row["synthesis"],
                "sources": [_take(s, ("citation_id", "ref")) for s in sources],
            }
        )
    for row in rows("searches"):
        criteria = SearchCriteria(**json.loads(row["criteria_json"]))
        data["searches"].append({"name": row["name"], **asdict(criteria)})


@dataclass(frozen=True)
class PersonalExport:
    user_id: int
    team_id: int
    project_id: int
    groups: tuple[str, ...] = tuple(GROUPS)

    def _scope(self):
        if not self.groups or not set(self.groups) <= GROUPS.keys():
            raise ValueError("请至少选择一类资料。")
        project = get_project(self.project_id, self.user_id, self.team_id)
        if not project:
            raise PermissionError("无法访问当前项目。")
        return project["name"], {"uid": self.user_id, "team": self.team_id, "project": self.project_id}

    def estimate(self) -> ExportSize:
        with read_snapshot() as db:
            _, params = self._scope()
            return _size(db, params, self.groups)

    def _collect(self, db: sqlite3.Connection) -> dict[str, Any]:
        project, params = self._scope()
        size = _size(db, params, self.groups)
        if size.warning:
            raise ValueError(size.warning)

        def rows(key):
            q = _QUERIES[key]
            if size.counts.get(key):
                yield from db.execute(f"SELECT * FROM ({q.sql}) ORDER BY {q.order}", params)

        papers = {}

        def paper(row):
            return papers.setdefault(row["paper_id"], {"name": row["file_name"]})

        data = {
            "schema": "papermate.personal.v1",
            "project": project,
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "included": [k for k in GROUPS if k in self.groups],
            "topics": [],
            "searches": [],
        }
        for row in rows("reading"):
            paper(row)["reading"] = {
                **_take(row, ("stage", "pdf_bookmark", "notes", "notes_saved_at")),
                "favorite": bool(row["favorite"]),
            }
        for row in rows("tags"):
            paper(row).setdefault("tags", []).append(row["label"])
        excerpts = {}
        for i, row in enumerate(rows("excerpts"), 1):
            ref = f"e{i}"
            excerpts[row["excerpt_id"]] = {**dict(row), "ref": ref}
            item = _take(
                row, ("page_num", "section_title", "quote", "annotation", "created_at", "updated_at")
            )
            paper(row).setdefault("excerpts", []).append(
                {**item, "current": bool(row["current"]), "ref": ref}
            )
        _topics(data, rows, excerpts)
        for row in rows("annotations"):
            paper(row).setdefault("annotations", []).append(
                _take(row, ("page_num", "phrase", "note", "created_at", "updated_at"))
            )
        for row in rows("answers"):
            refs = decode_evidence(row["citations_json"], None)["citations"]
            paper(row).setdefault("answers", []).append(
                {
                    **_take(row, ("question", "answer", "created_at")),
                    "starred": bool(row["starred"]),
                    "citations": [
                        _take(r, ("citation_id", "page_num", "section_title", "text_preview")) for r in refs
                    ],
                }
            )
        for row in rows("cards"):
            paper(row).setdefault("cards", []).append(_take(row, CARD_FIELDS))
        data["papers"] = sorted(papers.values(), key=lambda p: p["name"].casefold())
        return data

    def download(self) -> bytes:
        from src.personal_html import render_personal

        with read_snapshot() as db:
            data = self._collect(db)
        # Keep compression outside the database transaction. Stream both
        # representations so we don't hold two full copies of a large project.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
            with archive.open("index.html", "w") as out:
                for block in render_personal(data):
                    out.write(block.encode("utf-8"))
            with io.TextIOWrapper(archive.open("research.json", "w"), encoding="utf-8", newline="\n") as out:
                json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        return buf.getvalue()
