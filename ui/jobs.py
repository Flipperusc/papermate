"""Task monitoring and explicit mutations. Navigation URLs never mutate jobs."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.application.paper_workflow import queue_project_check
from src.job_service import (
    cancel_job,
    clear_team_queued_jobs,
    list_jobs,
    online_job_types,
    paper_task_states,
    queue_progress_summary,
    retry_job,
)
from src.paper_service import paper_access_snapshot
from src.team_service import require_team_role
from ui.common import (
    ACTIVE,
    JOB,
    STATUS,
    Workspace,
    empty,
    esc,
    handle_errors,
    heading,
    open_paper,
    refresh,
    status,
)
from ui.shell import worker_notice


def job_progress(paper: dict[str, Any]) -> str:
    states = [status(paper["parse_status"], "解析"), status(paper["index_status"], "索引")]
    if paper["translation_status"] != "not_started":
        states.append(status(paper["translation_status"], "翻译"))
    return '<div class="pm-progress" role="status">' + "".join(states) + "</div>"


def processing_state(paper: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        paper.get(field)
        for field in (
            "parse_status",
            "index_status",
            "translation_status",
            "markdown_path",
            "translated_markdown_path",
        )
    )


@st.fragment(run_every=5)
def watch_paper(ctx: Workspace, paper_id: str, expected: tuple[Any, ...], job_id: int | None = None) -> None:
    """Poll only active documents. Rebuild the page once per real transition."""
    ctx.ensure_current()
    try:
        fresh = paper_access_snapshot(paper_id, ctx.user_id)
    except PermissionError:
        fresh = None
    if not fresh or fresh["team_id"] != ctx.team_id or processing_state(fresh) != expected:
        st.rerun()
    if job_id:
        card = paper_task_states(ctx.user_id, ctx.team_id, paper_id).get("card")
        if not card or card["job_id"] != job_id or card["status"] not in ACTIVE:
            st.rerun()
    st.html(job_progress(fresh))
    pending = {
        task
        for task, field in (
            ("parse", "parse_status"),
            ("index", "index_status"),
            ("translate", "translation_status"),
        )
        if fresh[field] == "queued"
    }
    if pending:
        worker_notice(pending)
    st.caption("每 5 秒检查一次进度。离开页面后，后台会继续处理。")


def _wait_reason(job: dict[str, Any]) -> str:
    if job["status"] == "queued":
        if job.get("next_run_at"):
            return f"预计 {job['next_run_at']} UTC 自动重试"
        if job["job_type"] == "index" and job.get("paper_parse_status") != "succeeded":
            return "等待 PDF 解析完成"
    if job["status"] in {"failed", "canceled"}:
        return str(job["error_message"] or "请检查任务输入后重试。")[:260]
    result = job.get("result") or {}
    if result.get("index_status") == "partial":
        if result.get("errors"):
            return " ".join(str(message)[:160] for message in result["errors"])
        return "已构建关键词索引"
    if job["job_type"] == "eval" and "papers" in result:
        return (
            f"共 {result['papers']} 篇，已解析 {result['parsed']} 篇，可检索 {result['searchable']} 篇，"
            f"缺少正文片段 {result['missing_chunks']} 篇。"
        )
    return ""


@st.dialog("清空团队等待队列")
def _clear_queue(ctx: Workspace) -> None:
    ctx.ensure_current()
    st.write("这会取消当前团队所有项目中尚未开始的任务。运行中的任务会继续，已完成的结果会保留。")
    if st.button("确认清空等待队列", type="primary", width="stretch"):
        with handle_errors("清空队列"):
            require_team_role(ctx.user_id, ctx.team_id, "admin")
            result = clear_team_queued_jobs(ctx.user_id, ctx.team_id)
            refresh(f"已取消 {result['cleared_count']} 个等待任务。")


@st.dialog("取消任务")
def _confirm_cancel(ctx: Workspace, job: dict[str, Any]) -> None:
    ctx.ensure_current()
    st.write(f"确认取消任务 #{job['job_id']}？")
    if job["job_type"] == "parse":
        st.caption("依赖这次解析的等待任务也会取消。")
    if job["status"] == "running":
        st.caption("已发出的外部请求可能继续计费，后台将忽略迟到的结果。")
    if st.button("确认取消任务", type="primary", width="stretch"):
        with handle_errors("取消任务"):
            changed = cancel_job(ctx.user_id, job["job_id"], queued_only=job["status"] == "queued")
            refresh("任务已取消。" if changed else "任务状态已变化，请重新检查。")


def _task_row(ctx: Workspace, job: dict[str, Any]) -> None:
    jid = job["job_id"]
    label = JOB.get(job["job_type"], "其他")
    with st.container(key=f"pm_row_job_{jid}", gap="xsmall"):
        note = _wait_reason(job)
        title = f"{label} · {job['file_name']}" if job.get("file_name") else label
        st.html(f"""<div class="pm-line"><div>
            <strong>{esc(title)}</strong>
            <div class="pm-meta">{status(job["status"])}<span>#{jid}</span>
            <span>{esc(job.get("username") or "已移除用户")}</span><span>{esc(job["created_at"])} UTC</span>
            <span>已尝试 {job["attempt_count"]} / {job["max_attempts"]} 次</span></div></div></div>""")
        if note:
            st.html(f'<div class="pm-meta">{esc(note)}</div>')
        with st.container(horizontal=True, gap="xsmall"):
            if job.get("paper_id") and st.button(
                "打开论文", key=f"job_open_{jid}", type="tertiary", icon=":material/arrow_outward:"
            ):
                open_paper(ctx, job["paper_id"])
            can_repeat = ctx.editable and (job["job_type"] != "card" or job["user_id"] == ctx.user_id)
            if (can_repeat or ctx.manager) and job["status"] in ACTIVE:
                if st.button("取消任务", key=f"job_cancel_{jid}", icon=":material/close:"):
                    _confirm_cancel(ctx, job)
            elif can_repeat and job["status"] in {"canceled", "failed"}:
                if st.button("重试任务", key=f"job_retry_{jid}", icon=":material/refresh:"):
                    with handle_errors("重试"):
                        retry_job(ctx.user_id, jid)
                        refresh(f"任务 #{jid} 已重新排队。")


@st.fragment(run_every=8)
def _task_list(ctx: Workspace, state: str | None, kind: str | None, project: int | None) -> None:
    ctx.ensure_current()
    with handle_errors("读取任务"):
        active = queue_progress_summary(ctx.user_id, ctx.team_id, job_types=tuple(JOB), queued_limit=10)
        online = online_job_types()
        st.html(
            f'<div class="pm-progress">{status("running", str(active["running_count"]) + " 个")}'
            f"{status('queued', str(active['queued_count']) + ' 个')}"
            f'<span class="pm-meta">团队后台 · {len(online)} / {len(JOB)} 类任务在线</span></div>'
        )
        if len(online) < len(JOB):
            worker_notice(set(JOB))
        key = f"jobs_{ctx.scope}_{state}_{kind}_{project}"
        page = st.session_state.get(key, 0)
        jobs = list_jobs(
            ctx.user_id,
            ctx.team_id,
            limit=11,
            offset=page * 10,
            status=state,
            job_type=kind,
            project_id=project,
        )
        if not jobs:
            if page:
                st.session_state[key] = 0
                st.rerun()
            empty("没有符合条件的任务", "上传论文或提交翻译后，可以在这里查看处理进度。")
        for job in jobs[:10]:
            _task_row(ctx, job)
        if page or len(jobs) > 10:
            with st.container(horizontal=True):
                if st.button("上一页", disabled=not page, key=f"job_back_{key}"):
                    st.session_state[key] = page - 1
                    st.rerun()
                if st.button("下一页", disabled=len(jobs) <= 10, key=f"job_next_{key}"):
                    st.session_state[key] = page + 1
                    st.rerun()


def render_jobs(ctx: Workspace) -> None:
    heading("任务中心", "团队任务每 8 秒更新一次。可按项目、任务类型和处理状态筛选。")
    left, center, right = st.columns(3)
    state = left.selectbox(
        "状态",
        ["全部", "queued", "running", "failed", "canceled", "succeeded"],
        format_func=lambda val: STATUS.get(val, (val,))[0],
        key="job_filter_state",
    )
    kind = center.selectbox("任务类型", ["全部", *JOB], format_func=lambda val: JOB.get(val, val))
    scope = right.selectbox("查看范围", ["整个团队", "当前项目"])
    with st.container(horizontal=True):
        if st.button("刷新进度", icon=":material/refresh:"):
            st.rerun()
        if ctx.editable and st.button("检查当前项目", icon=":material/fact_check:"):
            queue_project_check(ctx.user_id, ctx.team_id, ctx.project_id)
            refresh("已提交索引覆盖情况检查。")
        if ctx.manager and st.button("清空等待队列", type="tertiary"):
            _clear_queue(ctx)
    _task_list(
        ctx,
        None if state == "全部" else state,
        None if kind == "全部" else kind,
        ctx.project_id if scope == "当前项目" else None,
    )
