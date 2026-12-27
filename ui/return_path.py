"""A single, account-bound return path between a list and its reader.

Streamlit discards hidden widget values. Carry an explicit allowlist of
filter values across the transition, never rows, forms or credentials.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import streamlit as st

if TYPE_CHECKING:
    from ui.common import Workspace


def library_keys(scope: str) -> tuple[str, ...]:
    return tuple(
        f"library_{name}_{scope}"
        for name in ("search", "sort", "stage", "star", "body", "all", "uploader", "parse", "index")
    ) + (f"library_tag_{scope}_True", f"library_tag_{scope}_False", "paper_filters", "library_page")


def reset_library(scope: str) -> None:
    for key in library_keys(scope):
        st.session_state.pop(key, None)


def remember(ctx: Workspace, paper_id: str) -> None:
    state = st.session_state
    state.pop("reader_origin", None)
    page = state.get("page")
    if page == "论文库":
        view = f"library_view_{ctx.scope}"
        label = "返回检索结果" if state.get(view) == "跨篇检索" else "返回论文库"
        keys = (view, *library_keys(ctx.scope), "evidence_query", "evidence_page")
    elif page == "研究笔记":
        label = "返回专题" if state.get("research_view") == "研究专题" else "返回研究笔记"
        keys = (
            "research_view",
            "research_query",
            "research_stage",
            "drafts_only",
            "research_notes_page",
            "excerpt_query",
            "annotated_only",
            "research_excerpts_page",
            "active_topic",
            "annotation_query",
            "annotation_page",
            "archive_open",
            "archive_page",
            "archive_query",
            "archive_starred",
            "archive_submitted",
        )
    else:
        return
    state["reader_origin"] = (
        ctx.user_id,
        ctx.team_id,
        ctx.project_id,
        paper_id,
        page,
        label,
        {key: state[key] for key in keys if key in state},
    )


def return_button(ctx: Workspace, paper_id: str) -> None:
    origin = st.session_state.get("reader_origin")
    if not origin:
        return
    uid, team, project, pid, page, label, values = origin
    if (ctx.user_id, ctx.team_id, paper_id) != (uid, team, pid):
        return
    if st.button(label, key="reader_back", icon=":material/arrow_back:", type="tertiary"):
        st.session_state["restore_list"] = (uid, team, project, values)
        st.session_state["pending_project"] = project
        st.session_state["page"] = page
        st.session_state.pop("reader_origin", None)
        st.rerun()


def restore(ctx: Workspace) -> None:
    pending = st.session_state.pop("restore_list", None)
    if not pending:
        return
    uid, team, project, values = pending
    if (ctx.user_id, ctx.team_id, ctx.project_id) == (uid, team, project):
        st.session_state.update(values)
