"""Role-aware team operations, feedback review and account preferences."""

from __future__ import annotations

import hmac
import time
from typing import Any

import streamlit as st

from config import settings
from src.auth_service import change_password
from src.feedback_service import feedback_evidence, list_bad_cases, list_feedback_records, update_bad_case
from src.job_service import online_job_types
from src.team_service import (
    add_team_member_by_username,
    create_project,
    create_team,
    list_projects,
    list_team_members,
    remove_team_member,
    require_team_role,
    update_team_member_role,
)
from ui.common import (
    JOB,
    ROLE,
    Workspace,
    empty,
    esc,
    go,
    handle_errors,
    heading,
    paged_records,
    refresh,
    section,
    switch_account,
)
from ui.common import REVIEW_STATUS as CASES
from ui.evidence import render_excerpt, render_metrics

ROLES = ["viewer", "editor", "admin"]


@st.dialog("移除成员")
def _remove(ctx: Workspace, member: dict[str, Any]) -> None:
    ctx.ensure_current()
    st.text(f"将 {member['username']} 从 {ctx.team_name} 移除。该成员会失去本团队所有项目的访问权限。")
    if st.button("确认移除", type="primary"):
        with handle_errors("移除成员"):
            remove_team_member(ctx.user_id, ctx.team_id, member["user_id"])
            refresh("成员已移除。")


def render_team(ctx: Workspace) -> None:
    require_team_role(ctx.user_id, ctx.team_id, "admin")
    heading("团队管理", ctx.team_name)
    members, projects = st.tabs(["成员与权限", "项目与团队"], key="team_tabs", on_change="rerun")
    if members.open:
        with members:
            with st.expander("添加成员", icon=":material/person_add:"):
                st.caption(
                    "只读成员可以阅读。编辑者可导入、删除论文、提交任务和问答。管理员还可管理成员和项目。"
                )
                with st.form("invite_member", border=False):
                    name = st.text_input("已有账户的用户名", max_chars=32)
                    role = st.selectbox("成员权限", ROLES, format_func=ROLE.get)
                    if st.form_submit_button("添加到团队", type="primary"):
                        with handle_errors("添加成员"):
                            add_team_member_by_username(ctx.user_id, ctx.team_id, name, role)
                            refresh("成员已加入当前团队。")
            rows = list_team_members(ctx.user_id, ctx.team_id)
            section("团队成员", f"{len(rows)} 人")
            for member in rows:
                uid = member["user_id"]
                with st.container(key=f"pm_row_member_{uid}", horizontal=True, vertical_alignment="center"):
                    st.html(
                        f'<div class="pm-line"><div><strong>{esc(member["username"])}</strong>'
                        f'<div class="pm-meta">{ROLE[member["role"]]}</div></div></div>'
                    )
                    if member["role"] != "owner" and uid != ctx.user_id:
                        change = st.selectbox(
                            "调整权限",
                            ROLES,
                            format_func=ROLE.get,
                            index=ROLES.index(member["role"]),
                            key=f"member_role_{uid}",
                            label_visibility="collapsed",
                            width=130,
                        )
                        if st.button("保存", key=f"save_{uid}", disabled=member["role"] == change):
                            update_team_member_role(ctx.user_id, ctx.team_id, uid, change)
                            refresh("成员权限已更新。")
                        if st.button("移除", key=f"remove_{uid}", type="tertiary"):
                            _remove(ctx, member)
    if projects.open:
        with projects:
            section("当前团队的项目")
            for item in list_projects(ctx.user_id, ctx.team_id):
                suffix = " · 当前项目" if item["project_id"] == ctx.project_id else ""
                st.text(f"{item['name']}{suffix}")
            with st.form("create_project", border=True):
                name = st.text_input("项目名称", max_chars=40)
                if st.form_submit_button("创建并切换项目", type="primary"):
                    with handle_errors("创建项目"):
                        project = create_project(ctx.user_id, ctx.team_id, name)
                        st.session_state.pop("active_paper_id", None)
                        st.session_state["pending_project"] = project["project_id"]
                        go("论文工作台", "新项目已创建。")
            with st.expander("创建新团队", icon=":material/group_add:"):
                with st.form("create_team", border=False):
                    name = st.text_input("团队名称", max_chars=40)
                    if st.form_submit_button("创建并切换团队"):
                        with handle_errors("创建团队"):
                            team = create_team(ctx.user_id, name)
                            st.session_state["pending_team"] = team["team_id"]
                            go("论文工作台", "已创建新团队及其默认项目。")


def _authenticate_review(ctx: Workspace) -> bool:
    require_team_role(ctx.user_id, ctx.team_id, "admin")
    if not settings.admin_password:
        st.info("需要先配置 PAPERMATE_ADMIN_PASSWORD 并重启应用，才能查看反馈。")
        return False
    scope, expires = st.session_state.get("feedback_scope", ("", 0))
    if scope == ctx.scope and expires > time.monotonic():
        return True
    with st.form("review", border=False, clear_on_submit=True):
        password = st.text_input("反馈管理密码", type="password", max_chars=1024)
        if st.form_submit_button("查看反馈", type="primary"):
            if hmac.compare_digest(password.encode(), settings.admin_password.encode()):
                st.session_state["feedback_scope"] = (ctx.scope, time.monotonic() + 900)
                st.rerun()
            else:
                st.error("管理密码不正确。")
    return False


def _review_evidence(ctx: Workspace, feedback_id: int | None) -> None:
    if not feedback_id:
        return
    panel = st.expander("核对当时的原文依据", on_change="rerun", key=f"review_evidence_{feedback_id}")
    if not panel.open:
        return
    with panel:
        record = feedback_evidence(ctx.user_id, ctx.team_id, feedback_id)
        refs = record.get("citations", [])
        render_metrics(record.get("retrieval_details", {}), refs)
        if not refs:
            st.caption("此记录没有留存原文节选。")
        for i, ref in enumerate(refs, 1):
            render_excerpt(ref, ref.get("citation_id", i))


def render_feedback(ctx: Workspace) -> None:
    heading("反馈记录", "仅限管理员查看当前团队提交的问答反馈。")
    with st.container(key="pm_feedback"):
        if not _authenticate_review(ctx):
            return
        if st.button("锁定反馈记录", icon=":material/lock:", type="tertiary"):
            st.session_state.pop("feedback_scope", None)
            st.rerun()
        review, all_feedback = st.tabs(["待核查与处理", "全部反馈"], key="review_tabs", on_change="rerun")
        if review.open:
            with review:
                choice = st.selectbox(
                    "处理状态", ["全部", *CASES], format_func=lambda name: CASES.get(name, name)
                )
                query = st.text_input(
                    "搜索处理记录", max_chars=300, placeholder="论文、问题、类别、备注或处理结果"
                ).strip()
                cases = paged_records(
                    "feedback_cases_page",
                    (ctx.scope, query, choice),
                    lambda limit, offset: list_bad_cases(
                        ctx.user_id,
                        ctx.team_id,
                        limit=limit,
                        offset=offset,
                        query=query,
                        status=None if choice == "全部" else choice,
                    ),
                )
                available = {c["bad_case_id"]: c for c in cases}
                if not available:
                    if query or choice != "全部":
                        empty("没有匹配的记录", "试试其他关键词或处理状态。")
                    else:
                        empty("暂无待核查记录", "用户提交需要改进的回答后，会在这里生成记录。")
                    return
                cid = st.selectbox(
                    "反馈问题",
                    list(available),
                    format_func=lambda i: f"#{i} · {available[i]['question'] or '未记录问题'}",
                )
                case = available[cid]
                st.text(f"{case['file_name'] or '论文已移除'} · {case['error_type']}")
                st.text(case["answer"] or "未记录回答")
                st.text(case["notes"] or "没有补充说明")
                _review_evidence(ctx, case["feedback_id"])
                with st.form(f"resolve_{cid}"):
                    state = st.selectbox(
                        "更新状态",
                        list(CASES),
                        format_func=CASES.get,
                        index=list(CASES).index(case["status"]) if case["status"] in CASES else 0,
                    )
                    solution = st.text_area("处理结果", value=case["solution"] or "", max_chars=3000)
                    if st.form_submit_button("保存处理结果", type="primary"):
                        with handle_errors("保存处理结果"):
                            update_bad_case(ctx.user_id, ctx.team_id, cid, state, solution)
                            refresh("已更新反馈处理状态。")
        if all_feedback.open:
            with all_feedback:
                query = st.text_input(
                    "搜索反馈", max_chars=300, placeholder="提交人、论文、问题、类别或备注"
                ).strip()
                records = paged_records(
                    "feedback_all_page",
                    (ctx.scope, query),
                    lambda limit, offset: list_feedback_records(
                        ctx.user_id, ctx.team_id, limit=limit, offset=offset, query=query
                    ),
                )
                if not records:
                    empty("暂无匹配的反馈", "反馈提交后可在这里按论文或问题查找。")
                    return
                negative = sum(bool(r["is_negative"]) for r in records)
                section(f"本页 {len(records)} 条反馈", f"其中 {negative} 条需要改进")
                for row in records:
                    with st.expander(
                        f"#{row['feedback_id']} · {row['feedback_type']} · {row['created_at']} UTC"
                    ):
                        st.text(f"{row['username']} · {row['file_name'] or '论文已移除'}")
                        st.text(row["question"] or "未记录问题")
                        st.text(row["answer"] or "未记录回答")
                        st.text(row["comment"] or "没有补充说明")


def render_settings(ctx: Workspace) -> None:
    heading("账户与设置", "查看当前服务能力和数据处理方式。")
    with st.container(key="pm_settings"):
        section("账户", f"{ctx.username} · {ROLE[ctx.role]}")
        with st.expander("修改密码", icon=":material/lock:"):
            with st.form("password_change", border=False, clear_on_submit=True):
                current = st.text_input(
                    "当前密码", type="password", autocomplete="current-password", max_chars=1024
                )
                new = st.text_input(
                    "新密码",
                    type="password",
                    autocomplete="new-password",
                    max_chars=1024,
                    placeholder=f"至少 {settings.password_min_length} 位",
                )
                confirm = st.text_input(
                    "确认新密码", type="password", autocomplete="new-password", max_chars=1024
                )
                if st.form_submit_button("更新密码并退出", type="primary"):
                    if new != confirm:
                        st.error("两次输入的新密码不一致。")
                    else:
                        with handle_errors("修改密码"):
                            change_password(ctx.user_id, current, new)
                            switch_account("密码已修改，请重新登录。")
        section("服务能力", "离线模式" if settings.offline else "按配置使用服务")
        features = [
            (
                "PDF 解析",
                "PDF 上传到 MinerU 进行版面解析"
                if settings.pdf_parse_provider == "mineru" and settings.mineru_api_token
                else "本机 PyMuPDF 文本提取"
                if settings.pdf_parse_provider == "pymupdf"
                else "解析服务尚未配置",
            ),
            ("关键词检索", "本机 BM25 索引，可按关键词查找原文"),
            (
                "向量检索",
                f"论文文本及检索问题会发送给 {settings.embedding_provider}"
                if settings.embedding_api_key
                else "未启用，仍可使用关键词检索",
            ),
            (
                "问答与卡片",
                "已配置 DeepSeek，使用时发送所选原文片段"
                if settings.deepseek_api_key
                else "未配置，可手工填写卡片",
            ),
            (
                "中文翻译",
                "按段发送论文正文进行翻译"
                if settings.deepseek_api_key and settings.translation_enabled
                else "未启用",
            ),
            (
                "图像理解",
                "选择图片解析时发送插图"
                if settings.vlm_enabled and settings.vlm_api_key and settings.pdf_parse_provider == "mineru"
                else "未启用",
            ),
        ]
        for i, (label, detail) in enumerate(features):
            with st.container(key=f"pm_row_feature_{i}"):
                st.html(f'<div class="pm-line"><strong>{esc(label)}</strong><div>{esc(detail)}</div></div>')
        online = online_job_types()
        section("后台任务", "最近 90 秒")
        st.caption("检测到的任务类型 · " + ("、".join(JOB[k] for k in JOB if k in online) or "暂无"))
        if st.button("查看任务中心", icon=":material/arrow_forward:", icon_position="right"):
            go("任务中心")
        if ctx.manager:
            with st.expander("本机配置说明", icon=":material/terminal:"):
                st.write(
                    "在项目的 .env 中修改服务设置后，请同时重启应用和 worker。可用 PAPERMATE_OFFLINE=true 关闭外部模型。"
                )
                st.code("python scripts/doctor_backend.py\npython scripts/worker.py", language="bash")
                st.caption("上方只检查配置和进程心跳，不代表外部服务可用。")
