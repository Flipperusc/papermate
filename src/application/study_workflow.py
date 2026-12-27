"""Paper study workflow orchestration.

The functions here back user-facing study actions such as asking questions,
requesting translations, and creating literature cards. They enforce paper
access and coordinate lower-level services without depending on Streamlit.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from src.db import db_session, init_db, save_qa_log, transaction
from src.external_call import guard_requests
from src.job_service import enqueue_job
from src.literature_card_service import get_card_library, save_literature_card
from src.paper_service import get_accessible_paper
from src.rag_pipeline import answer_question as rag_answer_question
from src.team_service import MEMBER_REVISION


def _question_scope(paper_id: str, user_id: int, session_version: int | None) -> tuple[Any, ...]:
    """A narrow query used before each remote request and when saving an answer."""
    init_db()
    with db_session() as db:
        current = db.execute(
            f"""SELECT p.team_id,p.project_id,p.library_revision,p.markdown_path,p.parse_status,u.session_version,
                   {MEMBER_REVISION} AS membership_revision
            FROM live_papers p JOIN team_members m ON m.team_id=p.team_id
            JOIN users u ON u.user_id=m.user_id
            WHERE p.paper_id=? AND u.user_id=? AND m.role IN ('owner','admin','editor')""",
            (paper_id, user_id),
        ).fetchone()
    if not current:
        raise PermissionError("没有找到当前论文或无权提问。")
    if session_version is not None and current["session_version"] != session_version:
        raise PermissionError("登录状态已变化，请重新登录。")
    return tuple(current)


def answer_paper_question(
    paper_id: str,
    question: str,
    *,
    user_id: int,
    session_version: int | None = None,
) -> dict[str, Any]:
    """Answer one paper question and return the UI-ready QA record."""
    clean_question = str(question or "").strip()
    if not clean_question:
        raise ValueError("请输入问题。")
    if len(clean_question) > 3000:
        raise ValueError("问题最多 3000 个字符。")
    original = _question_scope(paper_id, user_id, session_version)

    def check() -> None:
        if _question_scope(paper_id, user_id, session_version) != original:
            raise ValueError("提问期间论文或登录状态已变化，请重新打开论文后再提问。")

    with guard_requests(check):
        rag_result = rag_answer_question(paper_id, clean_question, user_id=user_id)
        check()
    answer = str(rag_result.get("answer") or "")
    qa_log_id = rag_result.get("qa_id")
    details = rag_result.get("retrieval_details") or rag_result.get("retrieval_debug", {})
    qa_log_save_failed = False
    if qa_log_id is None:
        try:
            with transaction():
                check()
                qa_log_id = save_qa_log(
                    paper_id,
                    clean_question,
                    answer,
                    user_id=user_id,
                    citations=rag_result.get("citations"),
                    retrieval_details=details,
                )
        except (OSError, sqlite3.Error):
            qa_log_save_failed = True

    qa_record = {
        "paper_id": paper_id,
        "question": clean_question,
        "answer": answer,
        "citations": rag_result.get("citations") or [],
        "source_chunks": rag_result.get("source_chunks") or [],
        "retrieval_details": details,
        "qa_log_id": qa_log_id,
    }
    result = dict(rag_result)
    result["qa_id"] = qa_log_id
    result["qa_log_save_failed"] = qa_log_save_failed
    result["qa_record"] = qa_record
    return result


@transaction()
def queue_literature_card_generation(
    paper_id: str,
    *,
    user_id: int,
    library_id: int,
) -> int:
    """Queue a worker job that generates and saves a literature card."""
    paper = _require_editable_paper(paper_id, user_id)
    if not get_card_library(library_id, user_id, team_id=int(paper["team_id"])):
        raise PermissionError("请选择当前团队中自己的卡片库。")
    job_id = enqueue_job(
        "card",
        user_id=user_id,
        team_id=int(paper["team_id"]),
        project_id=paper.get("project_id"),
        paper_id=paper_id,
        payload={"paper_id": paper_id, "library_id": int(library_id)},
    )
    return int(job_id)


@transaction()
def save_literature_card_markdown(
    paper_id: str,
    markdown: str,
    *,
    user_id: int,
    library_id: int,
) -> int:
    """Persist user-reviewed literature-card Markdown for one paper."""
    paper = _require_editable_paper(paper_id, user_id)
    return int(
        save_literature_card(
            paper_id,
            markdown,
            user_id=user_id,
            library_id=int(library_id),
            team_id=int(paper["team_id"]),
            project_id=paper.get("project_id"),
        )
    )


@transaction()
def queue_markdown_translation(
    paper_id: str,
    *,
    user_id: int,
    input_md_path: str | Path,
    output_md_path: str | Path,
    force: bool = False,
) -> int:
    """Queue a worker job that translates paper Markdown to Chinese."""
    paper = _require_editable_paper(paper_id, user_id)
    if paper.get("markdown_path"):
        expected = Path(paper["markdown_path"]).resolve()
        if Path(input_md_path).resolve() != expected or Path(
            output_md_path
        ).resolve() != expected.with_suffix(".zh.md"):
            raise ValueError("译文只能生成在当前论文原文旁边。")
    job_id = enqueue_job(
        "translate",
        user_id=user_id,
        team_id=int(paper["team_id"]),
        project_id=paper.get("project_id"),
        paper_id=paper_id,
        payload={
            "paper_id": paper_id,
            "input_md_path": str(input_md_path),
            "output_md_path": str(output_md_path),
            "force": bool(force),
        },
    )
    return int(job_id)


def _require_editable_paper(paper_id: str, user_id: int) -> dict[str, Any]:
    paper = get_accessible_paper(paper_id, user_id, minimum_role="editor")
    if not paper:
        raise PermissionError("没有找到当前论文或无权执行该操作。")
    return paper
