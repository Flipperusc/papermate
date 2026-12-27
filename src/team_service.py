"""Team, project, and role helpers for PaperMate."""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from src.db import db_session, init_db, read_snapshot, transaction
from src.job_status import revoke_member_jobs

ROLE_ORDER = {
    "viewer": 10,
    "editor": 20,
    "admin": 30,
    "owner": 40,
}
TEAM_ROLES = tuple(ROLE_ORDER.keys())
DEFAULT_PROJECT_NAME = "默认项目"


def normalize_team_name(name: str) -> str:
    """Return a safe team or project name."""
    clean_name = re.sub(r"\s+", " ", str(name or "")).strip()
    if not clean_name or "\x00" in clean_name:
        raise ValueError("名称不能为空。")
    if len(clean_name) > 40:
        raise ValueError("名称最多 40 个字符。")
    return clean_name


def normalize_role(role: str) -> str:
    """Normalize and validate a team role."""
    clean_role = str(role or "").strip().lower()
    if clean_role not in ROLE_ORDER:
        raise ValueError("不支持的团队角色。")
    return clean_role


def role_at_least(role: str | None, minimum: str) -> bool:
    """Return whether role satisfies the required minimum role."""
    return ROLE_ORDER.get(str(role or "").lower(), 0) >= ROLE_ORDER[minimum]


def can_manage_team(role: str | None) -> bool:
    """Return whether role can manage teams, projects, and members."""
    return role_at_least(role, "admin")


def can_write(role: str | None) -> bool:
    """Return whether role can upload, enqueue jobs, ask, and save cards."""
    return role_at_least(role, "editor")


def ensure_user_workspace(user_id: int) -> dict[str, Any]:
    """Ensure a user has at least one team and one project."""
    init_db()
    with transaction() as connection:
        membership = connection.execute(
            """
            SELECT t.team_id, t.name, m.role
            FROM team_members m
            JOIN teams t ON t.team_id = m.team_id
            WHERE m.user_id = ?
            ORDER BY
                CASE m.role
                    WHEN 'owner' THEN 1
                    WHEN 'admin' THEN 2
                    WHEN 'editor' THEN 3
                    ELSE 4
                END,
                t.team_id ASC
            LIMIT 1
            """,
            (int(user_id),),
        ).fetchone()
        if membership:
            team_id = int(membership["team_id"])
            project = ensure_default_project_for_connection(connection, team_id, user_id)
            return {
                "team_id": team_id,
                "team_name": str(membership["name"]),
                "role": str(membership["role"]),
                "project_id": int(project["project_id"]),
                "project_name": str(project["name"]),
            }

        username_row = connection.execute(
            "SELECT username FROM users WHERE user_id = ?",
            (int(user_id),),
        ).fetchone()
        username = str(username_row["username"]) if username_row else "用户"
        cursor = connection.execute(
            """
            INSERT INTO teams (name, owner_user_id)
            VALUES (?, ?)
            """,
            (f"{username} 的团队", int(user_id)),
        )
        team_id = int(cursor.lastrowid)
        connection.execute(
            """
            INSERT INTO team_members (team_id, user_id, role)
            VALUES (?, ?, 'owner')
            """,
            (team_id, int(user_id)),
        )
        project = ensure_default_project_for_connection(connection, team_id, user_id)
        return {
            "team_id": team_id,
            "team_name": f"{username} 的团队",
            "role": "owner",
            "project_id": int(project["project_id"]),
            "project_name": str(project["name"]),
        }


def ensure_default_project_for_connection(
    connection, team_id: int, user_id: int | None = None
) -> dict[str, Any]:
    """Ensure a default project exists using an existing SQLite connection."""
    row = connection.execute(
        """
        SELECT project_id, team_id, name
        FROM projects
        WHERE team_id = ?
        ORDER BY project_id ASC
        LIMIT 1
        """,
        (int(team_id),),
    ).fetchone()
    if row:
        return dict(row)

    cursor = connection.execute(
        """
        INSERT INTO projects (team_id, name, created_by_user_id)
        VALUES (?, ?, ?)
        """,
        (int(team_id), DEFAULT_PROJECT_NAME, user_id),
    )
    return {
        "project_id": int(cursor.lastrowid),
        "team_id": int(team_id),
        "name": DEFAULT_PROJECT_NAME,
    }


# A chronological key distinguishes remove/re-add even if the role and
# timestamps are identical. Existing memberships have revision zero.
MEMBER_REVISION = """COALESCE((SELECT change_id FROM membership_changes h
    WHERE h.team_id=m.team_id AND h.member_id=m.user_id ORDER BY change_id DESC LIMIT 1),0)"""


def list_user_teams(user_id: int) -> list[dict[str, Any]]:
    """Return teams visible to a user."""
    init_db()
    with db_session() as connection:
        rows = connection.execute(
            f"""
            SELECT
                t.team_id,
                t.name,
                t.owner_user_id,
                m.role,
                {MEMBER_REVISION} AS membership_revision,
                t.created_at,
                t.updated_at
            FROM team_members m
            JOIN teams t ON t.team_id = m.team_id
            WHERE m.user_id = ?
            ORDER BY t.updated_at DESC, t.team_id DESC
            """,
            (int(user_id),),
        ).fetchall()
    return [dict(row) for row in rows]


def current_membership(user_id: int, team_id: int) -> tuple[str, int] | None:
    init_db()
    with db_session() as db:
        row = db.execute(
            f"""SELECT m.role,{MEMBER_REVISION} AS revision FROM team_members m
                            WHERE m.team_id=? AND m.user_id=?""",
            (team_id, user_id),
        ).fetchone()
    return (row["role"], row["revision"]) if row else None


def get_user_team_role(user_id: int, team_id: int) -> str | None:
    """Return a user's role in one team."""
    init_db()
    with db_session() as connection:
        row = connection.execute(
            """
            SELECT role
            FROM team_members
            WHERE user_id = ? AND team_id = ?
            """,
            (int(user_id), int(team_id)),
        ).fetchone()
    return str(row["role"]) if row else None


def require_team_role(user_id: int, team_id: int, minimum_role: str = "viewer") -> str:
    """Return the user's role or raise when access is not allowed."""
    role = get_user_team_role(user_id, team_id)
    if not role_at_least(role, minimum_role):
        raise PermissionError("当前用户没有执行该操作的团队权限。")
    return str(role)


def list_projects(user_id: int, team_id: int) -> list[dict[str, Any]]:
    """Return projects for a team visible to a user."""
    with read_snapshot() as connection:
        require_team_role(user_id, team_id, "viewer")
        rows = connection.execute(
            """
            SELECT project_id, team_id, name, created_by_user_id, created_at, updated_at
            FROM projects
            WHERE team_id = ?
            ORDER BY updated_at DESC, project_id DESC
            """,
            (int(team_id),),
        ).fetchall()
    if rows:
        return [dict(row) for row in rows]
    # Repair a legacy team with no projects only after checking again
    # under a write lock. Normal navigation always remains read-only.
    with transaction() as connection:
        require_team_role(user_id, team_id, "viewer")
        return [ensure_default_project_for_connection(connection, team_id, user_id)]


@read_snapshot()
def get_project(project_id: int, user_id: int, team_id: int | None = None) -> dict[str, Any] | None:
    """Return one project if visible to user."""
    init_db()
    with db_session() as connection:
        row = connection.execute(
            """
            SELECT project_id, team_id, name, created_by_user_id, created_at, updated_at
            FROM projects
            WHERE project_id = ?
            """,
            (int(project_id),),
        ).fetchone()
    if not row:
        return None
    project = dict(row)
    if team_id is not None and int(project["team_id"]) != int(team_id):
        return None
    require_team_role(user_id, int(project["team_id"]), "viewer")
    return project


def create_team(user_id: int, name: str) -> dict[str, Any]:
    """Create a team and make the current user its owner."""
    clean_name = normalize_team_name(name)
    init_db()
    with db_session() as connection:
        cursor = connection.execute(
            """
            INSERT INTO teams (name, owner_user_id)
            VALUES (?, ?)
            """,
            (clean_name, int(user_id)),
        )
        team_id = int(cursor.lastrowid)
        connection.execute(
            """
            INSERT INTO team_members (team_id, user_id, role)
            VALUES (?, ?, 'owner')
            """,
            (team_id, int(user_id)),
        )
        ensure_default_project_for_connection(connection, team_id, user_id)
    return get_team(team_id, user_id) or {"team_id": team_id, "name": clean_name, "role": "owner"}


def get_team(team_id: int, user_id: int) -> dict[str, Any] | None:
    """Return one team visible to a user."""
    init_db()
    with db_session() as connection:
        row = connection.execute(
            """
            SELECT t.team_id, t.name, t.owner_user_id, m.role, t.created_at, t.updated_at
            FROM teams t
            JOIN team_members m ON m.team_id = t.team_id
            WHERE t.team_id = ? AND m.user_id = ?
            """,
            (int(team_id), int(user_id)),
        ).fetchone()
    return dict(row) if row else None


def create_project(user_id: int, team_id: int, name: str) -> dict[str, Any]:
    """Create a project inside a team."""
    clean_name = normalize_team_name(name)
    with transaction() as connection:
        require_team_role(user_id, team_id, "admin")
        cursor = connection.execute(
            """
            INSERT INTO projects (team_id, name, created_by_user_id)
            VALUES (?, ?, ?)
            """,
            (int(team_id), clean_name, int(user_id)),
        )
        project_id = int(cursor.lastrowid)
    project = get_project(project_id, user_id, team_id)
    return project or {"project_id": project_id, "team_id": int(team_id), "name": clean_name}


def rename_project(user_id: int, team_id: int, project_id: int, name: str, *, expected_name: str) -> None:
    clean = normalize_team_name(name)
    with transaction() as conn:
        require_team_role(user_id, team_id, "admin")
        if conn.execute(
            "SELECT 1 FROM projects WHERE team_id=? AND name=? AND project_id<>?",
            (team_id, clean, project_id),
        ).fetchone():
            raise ValueError("本团队已有同名项目，请使用其他名称。")
        updated = conn.execute(
            """UPDATE projects SET name=?,updated_at=CURRENT_TIMESTAMP
               WHERE project_id=? AND team_id=? AND name=?""",
            (clean, project_id, team_id, expected_name),
        )
        if not updated.rowcount:
            raise ValueError("项目名称已更改或项目不再可用，请刷新后重试。")


def rename_team(user_id: int, team_id: int, name: str, *, expected_name: str) -> None:
    clean = normalize_team_name(name)
    with transaction() as db:
        require_team_role(user_id, team_id, "owner")
        updated = db.execute(
            """UPDATE teams SET name=?,updated_at=CURRENT_TIMESTAMP
               WHERE team_id=? AND owner_user_id=? AND name=?""",
            (clean, team_id, user_id, expected_name),
        )
        if not updated.rowcount:
            raise ValueError("团队名称已变化，请刷新后重试。")


@read_snapshot()
def list_team_members(user_id: int, team_id: int) -> list[dict[str, Any]]:
    """Return team members when requester can see the team."""
    require_team_role(user_id, team_id, "viewer")
    with db_session() as connection:
        rows = connection.execute(
            f"""
            SELECT
                m.team_id,
                m.user_id,
                {MEMBER_REVISION} AS revision,
                u.username,
                m.role,
                m.created_at,
                m.updated_at
            FROM team_members m
            JOIN users u ON u.user_id = m.user_id
            WHERE m.team_id = ?
            ORDER BY
                CASE m.role
                    WHEN 'owner' THEN 1
                    WHEN 'admin' THEN 2
                    WHEN 'editor' THEN 3
                    ELSE 4
                END,
                u.username COLLATE NOCASE
            """,
            (int(team_id),),
        ).fetchall()
    return [dict(row) for row in rows]


def _change(
    db: sqlite3.Connection,
    team_id: int,
    actor_id: int,
    member_id: int,
    old: str | None,
    new: str | None,
) -> int:
    # Before membership history was introduced, a removed account could
    # leave an unclaimed job behind. Do not revive it when granting access.
    stopped = revoke_member_jobs(db, team_id, member_id) if not can_write(old) or not can_write(new) else []
    entry = db.execute(
        """INSERT INTO membership_changes(team_id,actor_id,member_id,old_role,new_role,stopped_jobs,stopped_ids_json)
            VALUES(?,?,?,?,?,?,?)""",
        (team_id, actor_id, member_id, old, new, len(stopped), json.dumps(stopped[:20])),
    )
    return int(entry.lastrowid)


def membership_history(
    user_id: int, team_id: int, *, limit: int = 15, offset: int = 0
) -> list[dict[str, Any]]:
    with read_snapshot() as db:
        require_team_role(user_id, team_id, "admin")
        rows = db.execute(
            """SELECT h.change_id,h.old_role,h.new_role,h.stopped_jobs,h.stopped_ids_json,h.created_at,
                      a.username AS actor,m.username AS member
               FROM membership_changes h LEFT JOIN users a ON a.user_id=h.actor_id
               LEFT JOIN users m ON m.user_id=h.member_id WHERE h.team_id=?
               ORDER BY h.change_id DESC LIMIT ? OFFSET ?""",
            (team_id, min(100, max(1, limit)), max(0, offset)),
        )
        events = []
        for row in rows:
            entry = dict(row)
            entry["attempts"] = json.loads(entry.pop("stopped_ids_json"))
            events.append(entry)
        return events


def add_team_member_by_username(
    requester_user_id: int,
    team_id: int,
    username: str,
    role: str = "viewer",
) -> dict[str, Any]:
    """Add an existing user to a team by username."""
    clean_role = normalize_role(role)
    if clean_role == "owner":
        raise ValueError("不能直接添加 owner 角色成员。")
    clean_username = re.sub(r"\s+", "", username or "").strip()
    with transaction() as connection:
        require_team_role(requester_user_id, team_id, "admin")
        user = connection.execute(
            """
            SELECT user_id, username
            FROM users
            WHERE username = ? COLLATE NOCASE
            """,
            (clean_username,),
        ).fetchone()
        if not user:
            raise ValueError("没有找到这个用户名。")
        if connection.execute(
            "SELECT 1 FROM team_members WHERE team_id = ? AND user_id = ?", (team_id, user["user_id"])
        ).fetchone():
            raise ValueError("该用户已在团队中，请在成员列表中调整角色。")
        connection.execute(
            """
            INSERT INTO team_members (team_id, user_id, role)
            VALUES (?, ?, ?)
            """,
            (int(team_id), int(user["user_id"]), clean_role),
        )
        revision = _change(connection, team_id, requester_user_id, user["user_id"], None, clean_role)
    return {
        "revision": revision,
        "team_id": int(team_id),
        "user_id": int(user["user_id"]),
        "username": str(user["username"]),
        "role": clean_role,
    }


def _update_membership(
    requester_user_id: int,
    team_id: int,
    target_user_id: int,
    role: str | None,
    expected_revision: int | None,
) -> None:
    with transaction() as db:
        require_team_role(requester_user_id, team_id, "admin")
        target = db.execute(
            f"""SELECT m.role,{MEMBER_REVISION} AS revision FROM team_members m
                WHERE m.team_id=? AND m.user_id=?""",
            (team_id, target_user_id),
        ).fetchone()
        if expected_revision is not None and (not target or target["revision"] != expected_revision):
            raise ValueError("该成员的权限或加入状态已变化，请刷新成员列表后再操作。")
        if not target:
            if role is None:
                return
            raise ValueError("没有找到这个团队成员。")
        if target["role"] == "owner" or role == "owner":
            raise ValueError("不能通过成员管理更改或移除团队所有者。")
        if role == target["role"]:
            return
        if role is None:
            db.execute("DELETE FROM team_members WHERE team_id=? AND user_id=?", (team_id, target_user_id))
        else:
            db.execute(
                """UPDATE team_members SET role=?,updated_at=CURRENT_TIMESTAMP
                   WHERE team_id=? AND user_id=?""",
                (role, team_id, target_user_id),
            )
        _change(db, team_id, requester_user_id, target_user_id, target["role"], role)


def update_team_member_role(
    requester_user_id: int,
    team_id: int,
    target_user_id: int,
    role: str,
    *,
    expected_revision: int | None = None,
) -> None:
    _update_membership(requester_user_id, team_id, target_user_id, normalize_role(role), expected_revision)


def remove_team_member(
    requester_user_id: int, team_id: int, target_user_id: int, *, expected_revision: int | None = None
) -> None:
    _update_membership(requester_user_id, team_id, target_user_id, None, expected_revision)
