"""Personal literature reviews with stable, source-bound reference numbers."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from src.auth_service import get_user_by_id
from src.db import read_snapshot, transaction
from src.research_notebook import EXCERPTS, IN_PROJECT, selected_excerpts
from src.team_service import can_write, current_membership, get_project

MAX_SOURCES = 12
MAX_TITLE = 100
MAX_QUESTION = 1500
MAX_NOTES = 30000
MAX_TOPICS = 200
CONFLICT = "专题已在另一窗口更新。请先复制当前修改，重新打开专题后核对。"


def _content(title: str, question: str, notes: str) -> tuple[str, str, str]:
    title = " ".join(title.split())
    if not title or len(title) > MAX_TITLE:
        raise ValueError(f"专题名称需包含 1 至 {MAX_TITLE} 个字符。")
    if (
        len(question) > MAX_QUESTION
        or len(notes) > MAX_NOTES
        or any("\x00" in v for v in (title, question, notes))
    ):
        raise ValueError("研究问题或笔记过长，或包含无效字符。")
    return title, question.strip(), notes.strip()


def evidence_key(question: str, sources: list[dict[str, Any]]) -> str:
    # Neither annotation edits nor changes to the topic title alter the
    # material used in a comparison. Removed or re-parsed evidence can.
    if not sources or any(not s["current"] for s in sources):
        return ""
    columns = ("citation_id", "excerpt_id", "paper_id", "page_num", "quote")
    inputs = [question, [[row[k] for k in columns] for row in sources]]
    return hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class TopicShelf:
    user_id: int
    team_id: int
    project_id: int

    def _check(self) -> None:
        if not get_project(self.project_id, self.user_id, self.team_id):
            raise PermissionError("当前项目已不可用。")

    def _owner(self, db: sqlite3.Connection, topic_id: int, revision: int | None = None) -> sqlite3.Row:
        self._check()
        row = db.execute(
            """SELECT * FROM research_topics
             WHERE topic_id=? AND user_id=? AND project_id=?""",
            (topic_id, self.user_id, self.project_id),
        ).fetchone()
        if not row:
            raise ValueError("专题已删除或不在当前项目中。")
        if revision is not None and row["revision"] != revision:
            raise ValueError(CONFLICT)
        return row

    def topics(self) -> list[dict[str, Any]]:
        with read_snapshot() as db:
            self._check()
            return [
                dict(row)
                for row in db.execute(
                    """SELECT topic_id,title,revision,updated_at,
                    (SELECT count(*) FROM topic_sources s WHERE s.topic_id=t.topic_id) as source_count
                    FROM research_topics t WHERE user_id=? AND project_id=?
                    ORDER BY updated_at DESC,topic_id DESC LIMIT ?""",
                    (self.user_id, self.project_id, MAX_TOPICS),
                )
            ]

    def get(self, topic_id: int, *, revision: int | None = None) -> dict[str, Any]:
        with read_snapshot() as db:
            item = dict(self._owner(db, topic_id, revision))
            # Never copy a quote into a topic. Removing a paper revokes its
            # text immediately, and restoring it restores the original index.
            sources = [
                dict(row)
                for row in db.execute(
                    f"""WITH visible AS ({EXCERPTS}{IN_PROJECT})
                  SELECT s.number AS citation_id,e.* FROM topic_sources s
                    LEFT JOIN visible e ON e.excerpt_id=s.excerpt_id
                  WHERE s.topic_id=:topic ORDER BY s.number""",
                    {
                        "uid": self.user_id,
                        "team": self.team_id,
                        "project": self.project_id,
                        "topic": topic_id,
                    },
                )
            ]
            key = evidence_key(item["question"], sources)
            item.update(
                sources=sources,
                evidence_key=key,
                outdated=bool(item["synthesis"] and (not key or item["synthesis_key"] != key)),
            )
            if item["outdated"]:
                item["synthesis"] = ""
            return item

    def create(self, title: str, question: str = "", selected: list[int] | None = None) -> int:
        title, question, _ = _content(title, question, "")
        with transaction() as db:
            self._check()
            count = db.execute(
                "SELECT COUNT(*) FROM research_topics WHERE user_id=? AND project_id=?",
                (self.user_id, self.project_id),
            ).fetchone()[0]
            if count >= MAX_TOPICS:
                raise ValueError(f"当前项目已达到 {MAX_TOPICS} 个个人专题，请先整理已有专题。")
            created = db.execute(
                """INSERT INTO research_topics(user_id,project_id,title,question)
                        VALUES(?,?,?,?)""",
                (self.user_id, self.project_id, title, question),
            )
            tid = int(created.lastrowid)
            if selected:
                self._append(db, tid, selected, 1)
            return tid

    def _append(self, db: sqlite3.Connection, topic_id: int, selected: list[int], next_number: int) -> None:
        selected_excerpts(self.user_id, self.team_id, self.project_id, selected)
        existing = db.execute("SELECT excerpt_id FROM topic_sources WHERE topic_id=?", (topic_id,)).fetchall()
        if not set(selected).isdisjoint(row[0] for row in existing):
            raise ValueError("专题中已有选中的摘录，请只选择新内容。")
        # Missing entries retain their number and occupy a place until the
        # reader chooses to remove them. Never reassign a cited number.
        if len(existing) + len(selected) > MAX_SOURCES:
            raise ValueError(f"每个专题最多关联 {MAX_SOURCES} 条摘录。请先移除不需要的条目。")
        db.executemany(
            "INSERT INTO topic_sources(topic_id,number,excerpt_id) VALUES(?,?,?)",
            ((topic_id, n, eid) for n, eid in enumerate(selected, next_number)),
        )
        db.execute(
            "UPDATE research_topics SET next_number=? WHERE topic_id=?",
            (next_number + len(selected), topic_id),
        )

    def add(self, topic_id: int, selected: list[int], *, revision: int) -> None:
        with transaction() as db:
            row = self._owner(db, topic_id, revision)
            self._append(db, topic_id, selected, row["next_number"])
            self._touch(db, topic_id)

    def remove(self, topic_id: int, number: int, *, revision: int) -> None:
        with transaction() as db:
            self._owner(db, topic_id, revision)
            if not db.execute(
                "DELETE FROM topic_sources WHERE topic_id=? AND number=?", (topic_id, number)
            ).rowcount:
                raise ValueError("专题中没有这个编号，请重新打开专题。")
            db.execute(
                "UPDATE research_topics SET synthesis='',synthesis_key='' WHERE topic_id=?", (topic_id,)
            )
            self._touch(db, topic_id)

    def edit(self, topic_id: int, *, title: str, question: str, notes: str, revision: int) -> None:
        values = _content(title, question, notes)
        with transaction() as db:
            current = self._owner(db, topic_id, revision)
            if values == tuple(current[k] for k in ("title", "question", "notes")):
                return
            db.execute(
                "UPDATE research_topics SET title=?,question=?,notes=? WHERE topic_id=?", (*values, topic_id)
            )
            self._touch(db, topic_id)

    @staticmethod
    def _touch(db: sqlite3.Connection, topic_id: int) -> None:
        db.execute(
            """UPDATE research_topics SET revision=revision+1,
            updated_at=strftime('%Y-%m-%d %H:%M:%f','now') WHERE topic_id=?""",
            (topic_id,),
        )

    def delete(self, topic_id: int, *, revision: int) -> None:
        with transaction() as db:
            self._owner(db, topic_id, revision)
            db.execute("DELETE FROM research_topics WHERE topic_id=?", (topic_id,))

    @read_snapshot()
    def comparison_inputs(
        self,
        topic_id: int,
        *,
        revision: int,
        evidence_key: str,
        session_version: int,
        membership_revision: int,
    ) -> dict[str, Any]:
        actor = get_user_by_id(self.user_id)
        if not actor or actor["session_version"] != session_version:
            raise PermissionError("登录状态已变化，请重新登录。")
        membership = current_membership(self.user_id, self.team_id)
        if not membership or not can_write(membership[0]) or membership[1] != membership_revision:
            raise PermissionError("团队权限已变化，请重新核对专题。")
        item = self.get(topic_id, revision=revision)
        if not item["evidence_key"] or item["evidence_key"] != evidence_key:
            raise ValueError("原文证据已经变化，请重新打开专题后核对。")
        return item

    def store_comparison(
        self,
        topic_id: int,
        answer: str,
        *,
        revision: int,
        evidence_key: str,
        session_version: int,
        membership_revision: int,
    ) -> None:
        with transaction() as db:
            self.comparison_inputs(
                topic_id,
                revision=revision,
                evidence_key=evidence_key,
                session_version=session_version,
                membership_revision=membership_revision,
            )
            db.execute(
                "UPDATE research_topics SET synthesis=?,synthesis_key=? WHERE topic_id=?",
                (answer, evidence_key, topic_id),
            )
            self._touch(db, topic_id)

    def discard_comparison(self, topic_id: int, *, revision: int) -> None:
        with transaction() as db:
            self._owner(db, topic_id, revision)
            db.execute(
                "UPDATE research_topics SET synthesis='',synthesis_key='' WHERE topic_id=?", (topic_id,)
            )
            self._touch(db, topic_id)

    def export(self, topic_id: int, fmt: str, *, revision: int, evidence_only: bool = False) -> str:
        from src.topic_formats import render_topic

        return render_topic(self.get(topic_id, revision=revision), fmt, evidence_only=evidence_only)
