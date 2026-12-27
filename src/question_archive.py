"""Author-only questions. Feedback keeps its original moderation record."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from src.db import read_snapshot, transaction
from src.evaluation import page_label
from src.export_text import literal_markdown, portable_markdown
from src.note_versions import check_access
from src.qa_records import decode_evidence
from src.team_service import get_project

# A reviewer may still see a submitted record after its author has hidden
# it. Only the feedback service can read that copy. Never return comments,
# expectations or internal resolution notes as part of personal history.
_FEEDBACK = """
 LEFT JOIN feedback f ON f.feedback_id = (
     SELECT f2.feedback_id FROM feedback f2
     WHERE f2.qa_log_id=q.qa_log_id AND f2.user_id=q.user_id AND f2.team_id=q.team_id
       AND f2.paper_id=q.paper_id AND f2.project_id IS q.project_id
     ORDER BY f2.feedback_id DESC LIMIT 1
 )
 LEFT JOIN bad_cases b ON b.bad_case_id = (
     SELECT b2.bad_case_id FROM bad_cases b2
     WHERE b2.feedback_id=f.feedback_id AND b2.team_id=q.team_id AND b2.user_id=q.user_id
       AND b2.paper_id=q.paper_id AND b2.project_id IS q.project_id
     ORDER BY b2.bad_case_id DESC LIMIT 1
 )
"""
_FIELDS = """q.qa_log_id,q.paper_id,q.question,q.answer,q.created_at,q.starred,
              q.citations_json,q.retrieval_json,f.feedback_id,b.status AS review_status"""
_PROJECT = """FROM qa_logs q JOIN live_papers p ON p.paper_id=q.paper_id AND p.team_id=q.team_id
              AND p.project_id=q.project_id"""
_VISIBLE = """q.user_id=:uid AND q.team_id=:team AND q.project_id=:project AND q.history_hidden_at IS NULL"""
_TEXT = """(instr(lower(q.question),lower(:query)) OR instr(lower(q.answer),lower(:query)))"""


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data.update(decode_evidence(data.pop("citations_json"), data.pop("retrieval_json")))
    return data


def question_history(
    user_id: int, paper_id: str, *, limit: int = 30, offset: int = 0, query: str = ""
) -> list[dict[str, Any]]:
    with read_snapshot() as db:
        paper = check_access(user_id, paper_id)
        rows = db.execute(
            f"""SELECT {_FIELDS} FROM qa_logs q {_FEEDBACK}
            WHERE q.user_id=:uid AND q.team_id=:team AND q.project_id IS :project
              AND q.paper_id=:paper AND q.history_hidden_at IS NULL AND (:query='' OR {_TEXT})
            ORDER BY q.qa_log_id DESC LIMIT :limit OFFSET :offset""",
            {
                "uid": user_id,
                "team": paper["team_id"],
                "project": paper["project_id"],
                "paper": paper_id,
                "query": query.strip()[:300],
                "limit": min(100, max(1, limit)),
                "offset": max(0, offset),
            },
        )
        return [_decode(row) for row in rows]


def answer_markdown(question: str, answer: str, citations: list[dict[str, Any]]) -> list[str]:
    label = literal_markdown(" ".join(question.splitlines()))
    lines = ["", f"### {label}", "", portable_markdown(answer)]
    for i, ref in enumerate(citations, 1):
        page = page_label(ref.get("page_num"))
        title = literal_markdown(f"{page} · {ref.get('section_title') or '正文'}")
        number = str(ref.get("citation_id") or i)
        if not number.isdigit() or len(number) > 8:
            number = "?"
        excerpt = literal_markdown(str(ref.get("text_preview") or ""))
        lines.extend(["", f"> [片段{number}] {title}  ", *("> " + line for line in excerpt.splitlines())])
    return lines


@dataclass(frozen=True)
class QuestionArchive:
    user_id: int
    team_id: int
    project_id: int

    def _params(self) -> dict[str, Any]:
        if not get_project(self.project_id, self.user_id, self.team_id):
            raise PermissionError("当前项目已不可用。")
        return {"uid": self.user_id, "team": self.team_id, "project": self.project_id}

    def search(
        self,
        *,
        query: str = "",
        starred: bool = False,
        submitted: bool = False,
        limit: int = 10,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Only send the requested previews across the SQLite boundary."""
        with read_snapshot() as db:
            params = self._params()
            where = [_VISIBLE]
            if query.strip():
                params["query"] = query.strip()[:300]
                where.append(f"(instr(lower(p.file_name),lower(:query)) OR {_TEXT})")
            if starred:
                where.append("q.starred=1")
            if submitted:
                where.append("f.feedback_id IS NOT NULL")
            params.update(size=min(100, max(1, limit)), start=max(0, offset))
            rows = db.execute(
                f"""SELECT q.qa_log_id,q.paper_id,p.file_name,q.created_at,q.starred,
                       substr(q.question,1,181) AS question,substr(q.answer,1,221) AS answer,
                       f.feedback_id,b.status AS review_status {_PROJECT} {_FEEDBACK}
                    WHERE {" AND ".join(where)}
                    ORDER BY q.qa_log_id DESC LIMIT :size OFFSET :start""",
                params,
            )
            return [dict(row) for row in rows]

    def _get(self, db: sqlite3.Connection, qa_log_id: int) -> dict[str, Any]:
        row = db.execute(
            f"""SELECT {_FIELDS},p.file_name,p.page_count {_PROJECT} {_FEEDBACK}
                WHERE {_VISIBLE} AND q.qa_log_id=:qid""",
            {**self._params(), "qid": qa_log_id},
        ).fetchone()
        if not row:
            raise ValueError("这条问答已移除或不在当前项目中。")
        return _decode(row)

    def detail(self, qa_log_id: int) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """Resolve citations against the current paper without loading the entire document."""
        with read_snapshot() as db:
            row = self._get(db, qa_log_id)
            keys = [x["chunk_id"] for x in row["citations"] if x.get("chunk_id")]
            chunks = {}
            if keys:
                rows = db.execute(
                    """SELECT chunk_id,chunk_index,page_num,section_title,text FROM chunks
                    WHERE paper_id=? AND chunk_id IN (SELECT value FROM json_each(?))""",
                    (row["paper_id"], json.dumps(keys)),
                )
                chunks = {x["chunk_id"]: dict(x) for x in rows}
            return row, chunks

    def export(self, qa_log_id: int) -> str:
        with read_snapshot() as db:
            row = self._get(db, qa_log_id)
        lines = [
            f"# {literal_markdown(row['file_name'])}",
            "",
            f"问答记录 · {row['created_at']} UTC",
            *answer_markdown(row["question"], row["answer"], row["citations"]),
        ]
        return "\n".join(lines).rstrip() + "\n"

    def set_starred(self, qa_log_id: int, value: bool) -> None:
        with transaction() as db:
            result = db.execute(
                f"""UPDATE qa_logs AS q SET starred=:star WHERE {_VISIBLE} AND q.qa_log_id=:qid AND
                EXISTS (SELECT 1 FROM live_papers p WHERE p.paper_id=q.paper_id
                        AND p.team_id=q.team_id AND p.project_id=q.project_id)""",
                {**self._params(), "qid": qa_log_id, "star": int(bool(value))},
            )
            if not result.rowcount:
                raise ValueError("这条问答已移除或不在当前项目中。")

    def remove(self, qa_log_id: int, *, feedback_id: int | None) -> None:
        """Delete a private record or remove a submitted one from author views.

        A feedback submission between opening the confirmation and clicking
        it must never silently change the disposition of the author's data.
        """
        with transaction() as db:
            row = self._get(db, qa_log_id)
            if row["feedback_id"] != feedback_id:
                raise ValueError("反馈状态已变化，请重新核对这条问答。")
            if feedback_id is not None:
                db.execute(
                    "UPDATE qa_logs SET starred=0,history_hidden_at=CURRENT_TIMESTAMP WHERE qa_log_id=?",
                    (qa_log_id,),
                )
            elif db.execute("SELECT 1 FROM feedback WHERE qa_log_id=? LIMIT 1", (qa_log_id,)).fetchone():
                raise ValueError("这条问答还关联着其他反馈，无法直接删除。")
            else:
                db.execute("DELETE FROM qa_logs WHERE qa_log_id=?", (qa_log_id,))
