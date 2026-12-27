"""Find literal source passages across a project without opening every per-paper index."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from src.db import read_snapshot, transaction
from src.library_search import CANDIDATE_LIMIT, index_status, trigram_clause
from src.reading_tags import MAX_TAG_LENGTH, tag_key
from src.team_service import get_project

MAX_SAVED = 40
MAX_INPUT = 400
MAX_TERMS = 6
MAX_SECTION = 80
MAX_NAME = 48


@dataclass(frozen=True)
class SearchCriteria:
    text: str
    match_all: bool = True
    section: str = ""
    favorite: bool = False
    tag: str = ""

    def __post_init__(self) -> None:
        for value, size in ((self.text, MAX_INPUT), (self.section, MAX_SECTION), (self.tag, MAX_TAG_LENGTH)):
            if not isinstance(value, str) or len(value) > size or "\0" in value:
                raise ValueError("搜索条件过长或包含无效字符，请调整后再试。")
        if type(self.favorite) is not bool or type(self.match_all) is not bool:
            raise ValueError("请重新选择筛选条件。")
        if not 1 <= len(self.terms) <= MAX_TERMS:
            raise ValueError(f"请输入 1 至 {MAX_TERMS} 个词或短语，用 | 分隔。")

    @property
    def terms(self) -> tuple[str, ...]:
        # Match SQLite's built-in lower(), which folds ASCII letters only.
        lower = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
        parts = (term.strip() for term in self.text.replace("｜", "|").split("|"))
        unique: dict[str, str] = {}
        for word in parts:
            if word:
                unique.setdefault(word.translate(lower), word)
        return tuple(unique.values())


def _require_project(user_id: int, team_id: int, project_id: int) -> None:
    if not get_project(project_id, user_id, team_id):
        raise PermissionError("当前团队没有这个项目，或你已失去访问权限。")


def _candidates(db: sqlite3.Connection, terms: tuple[str, ...], match_all: bool) -> list[int] | None:
    """Optional shortlist. No unverified FTS result is used as evidence."""
    clauses = [f"({trigram_clause(t)})" for t in terms if len(t) >= 3]
    if not clauses or (not match_all and len(clauses) < len(terms)) or index_status(db) != "enabled":
        return None
    expr = (" AND " if match_all else " OR ").join(clauses)
    rows = db.execute(
        """SELECT c.rowid FROM (
             SELECT rowid AS ref FROM pm_text_v1 WHERE pm_text_v1 MATCH ? LIMIT ?
           ) f JOIN pm_text_refs r USING(ref) JOIN chunks c USING(chunk_id)""",
        (expr, CANDIDATE_LIMIT + 1),
    ).fetchall()
    return None if len(rows) > CANDIDATE_LIMIT else [r[0] for r in rows]


def search_passages(
    user_id: int, team_id: int, project_id: int, criteria: SearchCriteria, *, limit: int = 6, offset: int = 0
) -> list[dict[str, Any]]:
    """Show each paper's strongest passage before repeating the same paper.

    Keep text out of the window sort. Only the rows requested on this page
    cross the Python boundary. Ranking is by number of distinct terms, then
    source order. The count is of matched chunks, not literal occurrences.
    """
    with read_snapshot() as db:
        _require_project(user_id, team_id, project_id)
        terms = criteria.terms
        ids = _candidates(db, terms, criteria.match_all)
        if ids == []:
            return []
        params: dict[str, Any] = {
            "uid": user_id,
            "team": team_id,
            "project": project_id,
            "size": min(max(limit, 1), 40),
            "start": max(offset, 0),
        }
        clauses = ["p.project_id=:project", "p.team_id=:team"]
        if ids is not None:
            params["hits"] = json.dumps(ids)
            clauses.append("c.rowid IN (SELECT value FROM json_each(:hits))")
        if criteria.favorite:
            clauses.append("""EXISTS (SELECT 1 FROM reading_state r
                WHERE r.user_id=:uid AND r.paper_id=p.paper_id AND r.favorite=1)""")
        if criteria.tag:
            params["tag"] = tag_key(criteria.tag)
            clauses.append("""EXISTS (SELECT 1 FROM reading_tags t WHERE t.user_id=:uid
                            AND t.paper_id=p.paper_id AND t.tag_key=:tag)""")
        if criteria.section.strip():
            params["section"] = criteria.section.strip()
            clauses.append("instr(lower(c.section_title),lower(:section)) > 0")
        tests = []
        # Keep the same ASCII case folding as lower() without building a
        # lowercase copy of every long source for every term. All patterns
        # are literals; parameter binding alone would not escape wildcards.
        for i, term in enumerate(terms):
            if re.search("[a-zA-Z]", term):
                escaped = term.replace("!", "!!").replace("%", "!%").replace("_", "!_")
                params[f"term{i}"] = f"%{escaped}%"
                tests.append(f"(c.text LIKE :term{i} ESCAPE '!')")
            else:
                params[f"term{i}"] = term
                tests.append(f"(instr(c.text, :term{i}) > 0)")
        ranked = not criteria.match_all and len(tests) > 1
        if not ranked:
            clauses.extend(tests)
        score = " + ".join(tests) if ranked else str(len(terms))
        # An ordinary CTE can be flattened, repeating each match to filter,
        # sort and display. Store only row IDs and scores for multi-term OR.
        materialize = "MATERIALIZED" if ranked and sqlite3.sqlite_version_info >= (3, 35, 0) else ""
        sql = f"""
            WITH matches AS {materialize} (
                SELECT c.rowid AS rid,c.paper_id,c.chunk_index,p.file_name, {score} AS coverage
                FROM live_papers p JOIN chunks c ON c.paper_id=p.paper_id
                WHERE {" AND ".join(clauses)}
            ), ranked AS (
                SELECT *, row_number() OVER (
                   PARTITION BY paper_id ORDER BY coverage DESC,chunk_index
                ) AS ordinal FROM matches WHERE coverage > 0
            ), visible AS (
                SELECT *, count(*) OVER () AS hit_count, sum(ordinal=1) OVER () AS paper_count
                FROM ranked ORDER BY ordinal, coverage DESC, file_name COLLATE NOCASE, paper_id
                LIMIT :size OFFSET :start
            )
            SELECT v.paper_id,v.file_name,v.hit_count,v.paper_count,v.coverage,
                c.chunk_id,c.page_num,c.section_title,c.text
            FROM visible v JOIN chunks c ON c.rowid=v.rid
            ORDER BY v.ordinal, v.coverage DESC,v.file_name COLLATE NOCASE,v.paper_id
        """
        return [dict(row) for row in db.execute(sql, params)]


def passage_preview(text: str, terms: tuple[str, ...], radius: int = 95) -> list[tuple[str, bool]]:
    """Return plain spans to be escaped by the view, with up to one context window per term."""
    patterns = [
        re.compile(re.escape(t), re.IGNORECASE | re.ASCII) for t in sorted(terms, key=len, reverse=True)
    ]
    ranges = sorted(
        (max(0, m.start() - radius), min(len(text), m.end() + radius))
        for p in patterns
        if (m := p.search(text))
    )
    windows: list[tuple[int, int]] = []
    for start, stop in ranges:
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(stop, windows[-1][1]))
        else:
            windows.append((start, stop))
    output = []
    pattern = re.compile("|".join(p.pattern for p in patterns), re.IGNORECASE | re.ASCII)
    for start, stop in windows:
        if start:
            output.append(("…", False))
        for match in pattern.finditer(text, start, stop):
            output.extend(((text[start : match.start()], False), (match.group(), True)))
            start = match.end()
        output.append((text[start:stop], False))
    if windows and windows[-1][1] < len(text):
        output.append(("…", False))
    return output


def save_search(user_id: int, team_id: int, project_id: int, name: str, criteria: SearchCriteria) -> int:
    """Save private criteria only. Reopening never serves cached paper text."""
    label = " ".join(name.split())
    key = tag_key(label)
    if not key or len(label) > MAX_NAME or "\0" in label:
        raise ValueError(f"名称需包含 1 至 {MAX_NAME} 个字符。")
    with transaction() as db:
        _require_project(user_id, team_id, project_id)
        current = db.execute(
            "SELECT name_key FROM saved_searches WHERE user_id=? AND project_id=?", (user_id, project_id)
        ).fetchall()
        if any(row[0] == key for row in current):
            raise ValueError("已有同名检索，请换个名称。")
        if len(current) >= MAX_SAVED:
            raise ValueError(f"每个项目最多保存 {MAX_SAVED} 组检索。请先移除不用的条件。")
        result = db.execute(
            """INSERT INTO saved_searches(user_id,project_id,name,name_key,criteria_json)
            VALUES (?,?,?,?,?)""",
            (user_id, project_id, label, key, json.dumps(asdict(criteria), ensure_ascii=False)),
        )
        return int(result.lastrowid)


def saved_searches(user_id: int, team_id: int, project_id: int) -> dict[int, tuple[str, SearchCriteria]]:
    with read_snapshot() as db:
        _require_project(user_id, team_id, project_id)
        results = {}
        for row in db.execute(
            """SELECT search_id,name,criteria_json FROM saved_searches
                WHERE user_id=? AND project_id=? ORDER BY search_id DESC""",
            (user_id, project_id),
        ):
            criteria = SearchCriteria(**json.loads(row["criteria_json"]))
            results[row["search_id"]] = (row["name"], criteria)
        return results


def forget_search(user_id: int, team_id: int, project_id: int, search_id: int) -> None:
    with transaction() as db:
        _require_project(user_id, team_id, project_id)
        db.execute(
            "DELETE FROM saved_searches WHERE search_id=? AND user_id=? AND project_id=?",
            (search_id, user_id, project_id),
        )
