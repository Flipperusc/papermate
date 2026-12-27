"""Feedback and bad case persistence."""

from __future__ import annotations

import hmac
from typing import Any

from config import settings
from src.db import db_session, init_db, transaction
from src.qa_records import decode_evidence
from src.team_service import require_team_role

REVIEW_LOCKED = "反馈管理密码连续输错 5 次，请在 1 分钟后重试。"
POSITIVE_FEEDBACK = "有帮助"
NEGATIVE_FEEDBACK_TYPES = {
    "不准确",
    "引用不支持答案",
    "回答太空泛",
    "模型编造",
    "没有回答我的问题",
}
FEEDBACK_OPTIONS = [
    POSITIVE_FEEDBACK,
    "不准确",
    "引用不支持答案",
    "回答太空泛",
    "模型编造",
    "没有回答我的问题",
]


def verify_review_password(user_id: int, team_id: int, session_version: int, password: str) -> bool:
    """Limit repeated attempts per reviewer, independently of normal sign-in."""
    if not settings.admin_password:
        raise PermissionError("反馈管理密码尚未配置。")
    with transaction() as conn:
        require_team_role(user_id, team_id, "admin")
        row = conn.execute(
            """SELECT review_failures, review_locked_until > CURRENT_TIMESTAMP AS locked
               FROM users WHERE user_id=? AND session_version=?""",
            (user_id, session_version),
        ).fetchone()
        if row is None:
            raise PermissionError("登录状态已变化，请重新登录。")
        if row["locked"]:
            raise PermissionError(REVIEW_LOCKED)
        passed = (
            bool(password)
            and len(password) <= 1024
            and hmac.compare_digest(password.encode(), settings.admin_password.encode())
        )
        failures = 0 if passed else row["review_failures"] + 1
        conn.execute(
            """UPDATE users SET review_failures=?,
               review_locked_until=CASE WHEN ? THEN datetime('now','+1 minute') END
               WHERE user_id=?""",
            (failures % 5, failures >= 5, user_id),
        )
    # Raise only after committing the fifth failure.
    if failures >= 5:
        raise PermissionError(REVIEW_LOCKED)
    return passed


def is_negative_feedback(feedback_type: str) -> bool:
    """Return whether a feedback option should be treated as negative."""
    return feedback_type in NEGATIVE_FEEDBACK_TYPES


def save_feedback(
    paper_id: str,
    question: str,
    answer: str,
    feedback_type: str,
    comment: str = "",
    qa_log_id: int | None = None,
    chunk_id: str | None = None,
    user_id: int | None = None,
    team_id: int | None = None,
    project_id: int | None = None,
) -> dict[str, Any]:
    """Save feedback and create a bad case for negative feedback."""
    init_db()
    if feedback_type not in FEEDBACK_OPTIONS or len(comment) > 2000:
        raise ValueError("请检查反馈类别和备注长度。")
    is_negative = is_negative_feedback(feedback_type)
    rating = 1 if feedback_type == POSITIVE_FEEDBACK else 0

    if user_id is None and qa_log_id is not None:
        raise PermissionError("需要登录后才能评价问答。")
    with transaction() as connection:
        if user_id is not None:
            row = connection.execute(
                "SELECT team_id, project_id FROM live_papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            if (
                not row
                or team_id not in {None, row["team_id"]}
                or project_id not in {None, row["project_id"]}
            ):
                raise PermissionError("论文不在当前团队或项目中。")
            team_id, project_id = row["team_id"], row["project_id"]
            require_team_role(user_id, team_id, "editor")
            if qa_log_id is not None:
                source = connection.execute(
                    """SELECT question, answer FROM qa_logs WHERE qa_log_id=? AND paper_id=? AND user_id=?
                       AND team_id=? AND project_id IS ? AND history_hidden_at IS NULL""",
                    (qa_log_id, paper_id, user_id, team_id, project_id),
                ).fetchone()
                if not source:
                    raise PermissionError("这条问答记录不属于当前用户或论文。")
                question, answer = source["question"], source["answer"]
                # BEGIN IMMEDIATE serializes submissions from multiple tabs. Preserve
                # the original vote even when an identical request arrives late.
                existing = connection.execute(
                    """SELECT f.feedback_id, f.is_negative, b.bad_case_id FROM feedback f
                       LEFT JOIN bad_cases b ON b.feedback_id=f.feedback_id AND b.team_id=f.team_id
                       WHERE f.qa_log_id=? AND f.user_id=? AND f.team_id=?
                       ORDER BY f.feedback_id DESC LIMIT 1""",
                    (qa_log_id, user_id, team_id),
                ).fetchone()
                if existing:
                    return {**dict(existing), "is_negative": bool(existing["is_negative"])}
        if team_id is None or project_id is None:
            paper_row = connection.execute(
                """
                SELECT team_id, project_id
                FROM live_papers
                WHERE paper_id = ?
                """,
                (paper_id,),
            ).fetchone()
            if paper_row:
                team_id = team_id if team_id is not None else paper_row["team_id"]
                project_id = project_id if project_id is not None else paper_row["project_id"]
        feedback_cursor = connection.execute(
            """
            INSERT INTO feedback (
                paper_id,
                chunk_id,
                qa_log_id,
                user_id,
                team_id,
                project_id,
                rating,
                feedback_type,
                is_negative,
                comment
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                paper_id,
                chunk_id,
                qa_log_id,
                user_id,
                team_id,
                project_id,
                rating,
                feedback_type,
                1 if is_negative else 0,
                comment,
            ),
        )
        feedback_id = int(feedback_cursor.lastrowid)
        bad_case_id: int | None = None

        if is_negative:
            # Negative feedback is duplicated into bad_cases so it can be triaged
            # without filtering the raw feedback table every time.
            bad_case_cursor = connection.execute(
                """
                INSERT INTO bad_cases (
                    feedback_id, paper_id,
                    user_id,
                    team_id,
                    project_id,
                    question,
                    answer,
                    error_type,
                    reason,
                    solution,
                    status,
                    actual_answer,
                    notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', '', 'open', ?, ?)
                """,
                (
                    feedback_id,
                    paper_id,
                    user_id,
                    team_id,
                    project_id,
                    question,
                    answer,
                    feedback_type,
                    answer,
                    comment,
                ),
            )
            bad_case_id = int(bad_case_cursor.lastrowid)

    return {
        "feedback_id": feedback_id,
        "bad_case_id": bad_case_id,
        "is_negative": is_negative,
    }


def list_feedback_records(
    user_id: int, team_id: int, *, limit: int = 200, offset: int = 0, query: str = ""
) -> list[dict[str, Any]]:
    """Only admins may view another team member's submitted feedback."""
    require_team_role(user_id, team_id, "admin")
    parameters = {
        "team": int(team_id),
        "limit": max(1, min(500, int(limit))),
        "offset": max(0, int(offset)),
        "q": query.strip()[:300],
    }
    with db_session() as connection:
        rows = connection.execute(
            """
            SELECT
                f.feedback_id,
                f.paper_id,
                p.file_name,
                f.qa_log_id,
                f.user_id,
                f.team_id,
                f.project_id,
                u.username,
                q.question,
                q.answer,
                f.feedback_type,
                f.is_negative,
                f.comment,
                f.created_at
            FROM feedback f
            LEFT JOIN papers p ON p.paper_id = f.paper_id AND p.team_id = f.team_id
            LEFT JOIN qa_logs q ON q.qa_log_id = f.qa_log_id AND q.team_id = f.team_id AND q.user_id IS f.user_id
            LEFT JOIN users u ON u.user_id = f.user_id
            WHERE f.team_id = :team AND (:q = '' OR instr(lower(q.question),lower(:q))
                OR instr(lower(f.comment),lower(:q)) OR instr(lower(p.file_name),lower(:q))
                OR instr(lower(u.username),lower(:q)) OR instr(lower(f.feedback_type),lower(:q)))
            ORDER BY f.created_at DESC, f.feedback_id DESC
            LIMIT :limit OFFSET :offset
            """,
            parameters,
        ).fetchall()

    return [dict(row) for row in rows]


def list_bad_cases(
    user_id: int,
    team_id: int,
    *,
    limit: int = 200,
    offset: int = 0,
    status: str | None = None,
    query: str = "",
) -> list[dict[str, Any]]:
    """Filter cases before paging, so older unresolved cases remain visible."""
    require_team_role(user_id, team_id, "admin")
    if status not in {None, "open", "reviewing", "resolved"}:
        raise ValueError("处理状态无效。")
    parameters = {
        "team": int(team_id),
        "limit": max(1, min(500, int(limit))),
        "offset": max(0, int(offset)),
        "q": query.strip()[:300],
    }
    with db_session() as connection:
        rows = connection.execute(
            """
            SELECT
                b.bad_case_id,
                b.feedback_id,
                b.paper_id,
                p.file_name,
                b.user_id,
                b.team_id,
                b.project_id,
                b.question,
                b.answer,
                b.error_type,
                b.reason,
                b.solution,
                b.status,
                b.notes,
                b.created_at
            FROM bad_cases b
            LEFT JOIN papers p ON p.paper_id = b.paper_id AND p.team_id = b.team_id
            WHERE b.team_id = :team AND (:status IS NULL OR b.status = :status)
                AND (:q = '' OR instr(lower(b.question),lower(:q)) OR instr(lower(b.notes),lower(:q))
                    OR instr(lower(p.file_name),lower(:q)) OR instr(lower(b.solution),lower(:q))
                    OR instr(lower(b.error_type),lower(:q)))
            ORDER BY b.created_at DESC, b.bad_case_id DESC
            LIMIT :limit OFFSET :offset
            """,
            {**parameters, "status": status},
        ).fetchall()

    return [dict(row) for row in rows]


def feedback_evidence(user_id: int, team_id: int, feedback_id: int) -> dict[str, Any]:
    """Only expose snapshots already linked to a submitted review in this team."""
    require_team_role(user_id, team_id, "admin")
    with db_session() as connection:
        row = connection.execute(
            """SELECT q.citations_json, q.retrieval_json
               FROM feedback f
               JOIN qa_logs q ON q.qa_log_id=f.qa_log_id AND q.user_id=f.user_id AND q.team_id=f.team_id
                   AND q.paper_id IS f.paper_id AND q.project_id IS f.project_id
               JOIN team_members m ON m.team_id=f.team_id AND m.user_id=? AND m.role IN ('admin', 'owner')
               WHERE f.team_id=? AND f.feedback_id=?""",
            (user_id, team_id, feedback_id),
        ).fetchone()
    return decode_evidence(*row) if row else {}


def update_bad_case(user_id: int, team_id: int, case_id: int, status: str, solution: str) -> None:
    """Record a team's disposition while keeping the original feedback intact."""
    if status not in {"open", "reviewing", "resolved"} or len(solution) > 3000:
        raise ValueError("请检查处理状态和备注。")
    if status == "resolved" and not solution.strip():
        raise ValueError("请填写处理结果再标记为已解决。")
    with transaction() as conn:
        require_team_role(user_id, team_id, "admin")
        cursor = conn.execute(
            "UPDATE bad_cases SET status = ?, solution = ? WHERE bad_case_id = ? AND team_id = ?",
            (status, solution.strip(), case_id, team_id),
        )
        if not cursor.rowcount:
            raise ValueError("记录不存在或已移除。")


class FeedbackService:
    """Collect and store user feedback."""

    def record(self, item_id: str, rating: int, comment: str = "") -> None:
        """Record feedback for backward compatibility."""
        feedback_type = POSITIVE_FEEDBACK if rating > 0 else "不准确"
        save_feedback(
            paper_id=item_id,
            question="",
            answer="",
            feedback_type=feedback_type,
            comment=comment,
        )
