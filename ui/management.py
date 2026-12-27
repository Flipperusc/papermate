"""Role-aware team operations, feedback review and account preferences."""

from __future__ import annotations

import time
from typing import Any

import streamlit as st

from config import settings
from src.auth_service import change_password, revoke_sessions
from src.feedback_service import (
    feedback_evidence,
    list_bad_cases,
    list_feedback_records,
    update_bad_case,
    verify_review_password,
)
from src.job_service import online_job_types
from src.project_files import move_papers, recent_moves
from src.team_service import (
    add_team_member_by_username,
    create_project,
    create_team,
    list_projects,
    list_team_members,
    membership_history,
    remove_team_member,
    rename_project,
    rename_team,
    require_team_role,
    update_team_member_role,
)
from ui.common import (
    JOB,
    ROLE,
    Workspace,
    display_time,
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
    if member["role"] != "viewer":
        st.warning("此人提交的待处理和运行中任务会停止。已发送的请求仍可能计费，已发布的论文将保留。")
    if st.button("确认移除", type="primary"):
        with handle_errors("移除成员"):
            remove_team_member(
                ctx.user_id, ctx.team_id, member["user_id"], expected_revision=member["revision"]
            )
            refresh("成员已移除。")


@st.dialog("调整成员权限")
def _change_role(ctx: Workspace, member: dict[str, Any], role: str) -> None:
    ctx.ensure_current()
    st.text(f"{member['username']} · {ROLE[member['role']]} → {ROLE[role]}")
    if role == "viewer":
        st.warning("此人提交的待处理和运行中任务会停止。已发送的请求仍可能计费，已发布的论文将保留。")
    elif role == "admin":
        st.warning("管理员可管理成员和项目、永久删除回收站资料，经过管理密码验证后可查看团队反馈。")
    else:
        st.caption("编辑者可以导入论文、发起处理任务和问答，也可以将论文移入回收站。")
    if st.button("确认调整", type="primary"):
        with handle_errors("调整成员权限"):
            update_team_member_role(
                ctx.user_id, ctx.team_id, member["user_id"], role, expected_revision=member["revision"]
            )
            refresh("成员权限已更新。")


def _member_log(ctx: Workspace) -> None:
    panel = st.expander("成员变更记录", icon=":material/history:", on_change="rerun")
    if not panel.open:
        return
    with panel:
        st.caption("从本次升级起记录邀请、权限变更和移除。仅团队管理员与所有者可见。")
        entries = paged_records(
            "membership_page",
            (ctx.team_id,),
            lambda limit, offset: membership_history(ctx.user_id, ctx.team_id, limit=limit, offset=offset),
            size=12,
        )
        if not entries:
            st.caption("还没有成员变更记录。")
        for event in entries:
            actor, member = event["actor"] or "已删除账户", event["member"] or "已删除账户"
            before = ROLE.get(event["old_role"], "未加入")
            after = ROLE.get(event["new_role"], "已移除")
            summary = f"{member} · {before} → {after}"
            description = f"{display_time(event['created_at'])} · {actor} 操作"
            if event["stopped_jobs"]:
                jobs = "、".join(f"#{i} {JOB.get(kind, kind)}" for i, kind in event["attempts"])
                description += f" · 停止了该成员的 {event['stopped_jobs']} 个任务（{jobs}{' 等' if event['stopped_jobs'] > 20 else ''}）"
            st.html(
                f'<article class="pm-journal pm-membership"><h2>{esc(summary)}</h2><div class="pm-meta">{esc(description)}</div></article>'
            )


@st.dialog("修改团队名称")
def _rename_team(ctx: Workspace) -> None:
    ctx.ensure_current()
    with st.form(f"rename_team_{ctx.team_id}", border=False):
        name = st.text_input("新团队名称", value=ctx.team_name, max_chars=40)
        st.caption("所有成员都会看到新名称。团队下的项目和资料保持不变。")
        if st.form_submit_button("保存团队名称", type="primary"):
            with handle_errors("更新团队名称"):
                rename_team(ctx.user_id, ctx.team_id, name, expected_name=ctx.team_name)
                refresh("已更新团队名称。")


@st.dialog("修改项目名称")
def _rename_project(ctx: Workspace, project: dict[str, Any]) -> None:
    ctx.ensure_current()
    with st.form("rename_project", border=False):
        name = st.text_input("新项目名称", value=project["name"], max_chars=40)
        if st.form_submit_button("保存项目名称", type="primary"):
            with handle_errors("更新项目"):
                rename_project(
                    ctx.user_id, ctx.team_id, project["project_id"], name, expected_name=project["name"]
                )
                refresh("已更新项目名称。")


@st.dialog("移回原项目")
def _undo_move(ctx: Workspace, item: dict[str, Any]) -> None:
    ctx.ensure_current()
    st.text(f"将 {item['file_name']} 从 {item['target']} 移回 {item['source']}。")
    if st.button("确认移回", type="primary"):
        with handle_errors("移回论文"):
            move_papers(
                ctx.user_id,
                ctx.team_id,
                item["source_id"],
                {item["paper_id"]: (item["target_id"], item["library_revision"])},
            )
            refresh("已移回原项目。")


def _move_log(ctx: Workspace) -> None:
    panel = st.expander("最近的论文移动记录", icon=":material/history:", on_change="rerun")
    if not panel.open:
        return
    with panel:
        items = recent_moves(ctx.user_id, ctx.team_id)
        if not items:
            st.caption("暂无移动记录。可在论文库的批量处理中选择目标项目。")
        else:
            st.caption("显示最近 20 次移动。只有每篇论文的最后一次移动可直接移回。")
        for item in items:
            st.html(
                f'<div class="pm-line"><strong>{esc(item["file_name"])}</strong></div>'
                f'<div class="pm-meta">{esc(item["source"] or "未归档")} → {esc(item["target"])} · '
                f"{esc(item['username'] or '已移除用户')} · {display_time(item['moved_at'])}</div>"
            )
            if item["reversible"] and st.button("移回原项目", key=f"undo_{item['move_id']}", type="tertiary"):
                _undo_move(ctx, item)


def render_team(ctx: Workspace) -> None:
    require_team_role(ctx.user_id, ctx.team_id, "admin")
    heading("团队管理", ctx.team_name)
    members, projects = st.tabs(["成员与权限", "项目与团队"], key="team_tabs", on_change="rerun")
    if members.open:
        with members:
            counter = f"invite_sequence_{ctx.scope}"
            sequence = st.session_state.get(counter, 0)
            invite = f"invite_{ctx.scope}_{sequence}"
            with st.expander("添加成员", icon=":material/person_add:", key=f"{invite}_panel"):
                st.caption(
                    "只读成员可以阅读。编辑者可导入、删除论文、提交任务和问答。管理员还可管理成员和项目。"
                )
                with st.form(invite, border=False):
                    name = st.text_input("已有账户的用户名", max_chars=32, key=f"{invite}_name")
                    role = st.selectbox("成员权限", ROLES, format_func=ROLE.get, key=f"{invite}_role")
                    if st.form_submit_button("添加到团队", type="primary"):
                        with handle_errors("添加成员"):
                            add_team_member_by_username(ctx.user_id, ctx.team_id, name, role)
                            st.session_state[counter] = sequence + 1
                            refresh("成员已加入当前团队。")
            rows = list_team_members(ctx.user_id, ctx.team_id)
            section("团队成员", f"{len(rows)} 人")
            for member in rows:
                uid = member["user_id"]
                version = f"{ctx.team_id}_{uid}_{member['revision']}"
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
                            key=f"member_role_{version}",
                            label_visibility="collapsed",
                            width=130,
                        )
                        if st.button("保存", key=f"save_{version}", disabled=member["role"] == change):
                            _change_role(ctx, member, change)
                        if st.button("移除", key=f"remove_{version}", type="tertiary"):
                            _remove(ctx, member)
            _member_log(ctx)
    if projects.open:
        with projects:
            if ctx.role == "owner" and st.button("修改团队名称", icon=":material/edit:", type="tertiary"):
                _rename_team(ctx)
            section("当前团队的项目")
            for item in list_projects(ctx.user_id, ctx.team_id):
                suffix = " · 当前项目" if item["project_id"] == ctx.project_id else ""
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.text(f"{item['name']}{suffix}")
                    if st.button(
                        "重命名",
                        icon=":material/edit:",
                        type="tertiary",
                        key=f"project_name_{item['project_id']}",
                    ):
                        _rename_project(ctx, item)
            _move_log(ctx)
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
            with handle_errors("验证反馈管理密码"):
                if verify_review_password(ctx.user_id, ctx.team_id, ctx.session_version, password):
                    st.session_state["feedback_scope"] = (ctx.scope, time.monotonic() + 900)
                    st.rerun()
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
                        f"#{row['feedback_id']} · {row['feedback_type']} · {display_time(row['created_at'])}"
                    ):
                        st.text(f"{row['username']} · {row['file_name'] or '论文已移除'}")
                        st.text(row["question"] or "未记录问题")
                        st.text(row["answer"] or "未记录回答")
                        st.text(row["comment"] or "没有补充说明")


@st.dialog("退出所有设备")
def _sign_out_everywhere(ctx: Workspace) -> None:
    ctx.ensure_current()
    st.write("这台设备会立即退出。其他设备下次操作时需要重新登录。")
    st.caption("已保存的笔记和草稿会保留。请先保存其他窗口里尚未提交的内容。")
    with st.container(horizontal=True):
        if st.button("确认全部退出", type="primary", icon=":material/logout:"):
            with handle_errors("退出所有设备"):
                revoke_sessions(ctx.user_id, session_version=ctx.session_version)
                switch_account("已退出所有设备，请重新登录。")
        if st.button("取消"):
            st.rerun()


@st.fragment
def _personal_export(ctx: Workspace) -> None:
    from src.personal_export import GROUPS, PersonalExport

    ctx.ensure_current()
    st.write(f"导出「{ctx.project_name}」中我保存的资料")
    st.caption("解压后打开 index.html 离线阅读，也可用 research.json 处理数据。文件未加密，请妥善保管。")
    selected = tuple(
        key
        for key, title in GROUPS.items()
        if st.checkbox(title, value=True, key=f"export_{ctx.scope}_{key}")
    )
    if not selected:
        st.caption("请至少选择一类资料。")
        return
    with handle_errors("核对资料范围"):
        bundle = PersonalExport(ctx.user_id, ctx.team_id, ctx.project_id, selected)
        size = bundle.estimate()
        if size.warning:
            st.info(size.warning)
            return
        labels = {
            "reading": "阅读记录",
            "tags": "标签",
            "topics": "专题",
            "excerpts": "摘录",
            "searches": "检索",
            "annotations": "批注",
            "answers": "问答",
            "cards": "卡片",
        }
        st.caption(
            " · ".join(f"{label} {size.counts[key]}" for key, label in labels.items() if size.counts.get(key))
        )
        st.download_button(
            "下载个人资料",
            ctx.download(bundle.download),
            "PaperMate-我的研究资料.zip",
            "application/zip",
            icon=":material/download:",
            on_click="ignore",
            key=f"bundle_{ctx.scope}_{'_'.join(selected)}",
        )
        st.caption("仅含所选项目的当前记录。原始 PDF、草稿、历史版本、回收站和其他成员的内容均不收录。")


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
        if st.button(
            "退出所有设备", icon=":material/devices_off:", help="其他窗口下次操作时也需要重新登录。"
        ):
            _sign_out_everywhere(ctx)
        panel = st.expander("导出我的研究资料", icon=":material/folder_zip:", on_change="rerun")
        if panel.open:
            with panel:
                _personal_export(ctx)
        section("服务能力", "离线模式" if settings.offline else "按配置使用服务")
        from src.diagnostics import missing_model_packages, model_install_command

        if missing := missing_model_packages():
            st.warning(
                f"当前环境缺少 {'、'.join(missing)}，部分已配置的服务无法运行。本地阅读和关键词检索仍然可用。"
            )
            if ctx.manager:
                st.caption("在应用和后台任务使用的环境中安装对应依赖，再重启两者。")
                st.code(model_install_command(), language="bash")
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
