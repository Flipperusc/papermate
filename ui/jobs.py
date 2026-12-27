"""Task monitoring and explicit mutations. Navigation URLs never mutate jobs."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import settings
from src.application.paper_workflow import queue_project_check
from src.job_profiles import matches_profile, processing_profile
from src.job_service import (
    cancel_job,
    clear_team_queued_jobs,
    list_jobs,
    online_job_types,
    paper_task_states,
    retry_job,
)
from src.paper_service import paper_access_snapshot
from src.queue_control import QueuePlan, active_counts, preview_queue
from ui.common import (
    ACTIVE,
    JOB,
    STATUS,
    Workspace,
    display_time,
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
    if not fresh or fresh["team_id"] != ctx.team_id or fresh.get("project_id") not in {None, ctx.project_id}:
        st.rerun()
    if processing_state(fresh) != expected:
        # Never replace an original-only reader while a note or card form
        # may have unsent edits. The next full interaction refreshes it.
        if st.session_state.get("original_reader") == paper_id:
            st.html(job_progress(fresh))
            if st.button("刷新处理状态", key=f"refresh_raw_{paper_id}"):
                st.rerun()
            return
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
        if "processing_profile" in job and not matches_profile(job["job_type"], job["processing_profile"]):
            return "任务与当前处理配置不同。可启动原配置的后台，或取消任务后按当前配置重试。"
        if job.get("next_run_at"):
            return f"预计 {display_time(job['next_run_at'])} 自动重试"
        if job["job_type"] == "index" and job.get("paper_parse_status") != "succeeded":
            return "等待 PDF 解析完成"
    if job["status"] in {"failed", "canceled"}:
        return str(job["error_message"] or "请检查任务输入后重试。")[:260]
    result = job.get("result") or {}
    if job["job_type"] == "parse" and result.get("warnings"):
        return " ".join(str(message)[:140] for message in result["warnings"][:2])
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


@st.dialog("核对等待任务")
def _clear_queue(ctx: Workspace, plan: QueuePlan) -> None:
    ctx.ensure_current()
    scope = (
        f"项目「{ctx.project_name}」" if plan.project_id is not None else f"团队「{ctx.team_name}」的所有项目"
    )
    if not plan.tasks:
        st.info(f"{scope}中没有符合条件的等待任务。")
        return
    st.text(f"{scope} · 将取消 {len(plan.tasks)} 个等待任务")
    st.write("　".join(f"{JOB.get(kind, kind)} {n}" for kind, n in sorted(plan.counts().items())))
    if set(plan.counts()) - set(plan.types):
        st.caption("上面的统计已包含依赖所选解析任务的后续任务。")
    st.caption("运行中的任务会继续，已完成的结果会保留。队列变化后需要重新核对。")
    if st.button("确认取消等待任务", type="primary", width="stretch"):
        with handle_errors("取消等待任务"):
            result = clear_team_queued_jobs(
                ctx.user_id, ctx.team_id, plan.types, project_id=plan.project_id, expected=plan
            )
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
            changed = cancel_job(
                ctx.user_id,
                job["job_id"],
                queued_only=job["status"] == "queued",
                expected_revision=job["status_revision"],
            )
            refresh("任务已取消。" if changed else "任务状态已变化，请重新检查。")


@st.dialog("确认更换处理配置")
def _confirm_profile(ctx: Workspace, job: dict[str, Any], profile: str) -> None:
    ctx.ensure_current()
    kind = job["job_type"]
    st.text(job.get("file_name") or f"任务 #{job['job_id']}")
    st.write("本次重试会采用当前配置。原任务没有记录配置，或提交后配置已更改。")
    if profile == "unconfigured":
        st.info("当前没有配置这项服务。请先启用服务，重启网页和后台后再试。")
        return
    if profile == "local":
        st.caption("只在本机处理。")
    else:
        if kind == "parse" and settings.pdf_parse_provider == "mineru":
            st.caption("PDF 将交给 MinerU 解析。启用图片识别时，插图及其上下文也可能发送给视觉模型。")
        if kind in {"parse", "index"} and settings.embedding_api_key:
            st.caption("论文文本将发送到当前向量服务。")
        if (
            kind == "parse"
            and (job.get("payload") or {}).get("include_images")
            and settings.pdf_parse_provider == "mineru"
            and settings.vlm_enabled
            and settings.vlm_api_key
        ):
            st.caption("部分图片将发给当前视觉模型生成描述。")
        if kind in {"translate", "card"}:
            st.caption("论文文本将发送到当前语言模型服务。")
    if st.button("按当前配置重试", type="primary", width="stretch"):
        with handle_errors("重试"):
            retry_job(
                ctx.user_id,
                job["job_id"],
                confirmed_profile=profile,
                expected_revision=job["status_revision"],
            )
            refresh("已按当前配置重新排队。")


def _task_row(ctx: Workspace, job: dict[str, Any]) -> None:
    jid = job["job_id"]
    label = JOB.get(job["job_type"], "其他")
    with st.container(key=f"pm_row_job_{jid}", gap="xsmall"):
        note = _wait_reason(job)
        title = f"{label} · {job['file_name']}" if job.get("file_name") else label
        st.html(f"""<div class="pm-line"><div>
            <strong>{esc(title)}</strong>
            <div class="pm-meta">{status(job["status"])}<span>#{jid}</span>
            <span>{esc(job.get("username") or "已移除用户")}</span><span>{display_time(job["created_at"])}</span>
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
                if st.button(
                    "取消任务", key=f"job_cancel_{jid}_{job['status_revision']}", icon=":material/close:"
                ):
                    _confirm_cancel(ctx, job)
            elif can_repeat and job["status"] in {"canceled", "failed"}:
                if st.button(
                    "重试任务", key=f"job_retry_{jid}_{job['status_revision']}", icon=":material/refresh:"
                ):
                    if matches_profile(job["job_type"], job["processing_profile"]):
                        with handle_errors("重试"):
                            retry_job(ctx.user_id, jid, expected_revision=job["status_revision"])
                            refresh(f"任务 #{jid} 已重新排队。")
                    else:
                        _confirm_profile(ctx, job, processing_profile(job["job_type"]))


@st.fragment(run_every=8)
def _task_list(ctx: Workspace, state: str | None, kind: str | None, project: int | None) -> None:
    ctx.ensure_current()
    with handle_errors("读取任务"):
        active = active_counts(ctx.user_id, ctx.team_id, project_id=project, job_type=kind)
        online = online_job_types()
        st.html(
            f'<div class="pm-progress">{status("running", str(active["running"]) + " 个")}'
            f"{status('queued', str(active['queued']) + ' 个')}"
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
    with st.container(key="pm_task_filters"):
        left, center, right = st.columns(3)
        state = left.selectbox(
            "状态",
            ["全部", "queued", "running", "failed", "canceled", "succeeded"],
            format_func=lambda val: STATUS.get(val, (val,))[0],
            key="job_filter_state",
        )
        kind = center.selectbox("任务类型", ["全部", *JOB], format_func=lambda val: JOB.get(val, val))
        scope = right.selectbox("查看范围", ["整个团队", "当前项目"])
    project = ctx.project_id if scope == "当前项目" else None
    task_type = None if kind == "全部" else kind
    with st.container(horizontal=True):
        if st.button("刷新进度", icon=":material/refresh:"):
            st.rerun()
        if ctx.editable and st.button("检查当前项目", icon=":material/fact_check:"):
            queue_project_check(ctx.user_id, ctx.team_id, ctx.project_id)
            refresh("已提交索引覆盖情况检查。")
        if (
            ctx.manager
            and state in {"全部", "queued"}
            and st.button("取消等待任务", type="tertiary", help="按当前项目范围与任务类型核对，再确认取消。")
        ):
            with handle_errors("读取等待队列"):
                plan = preview_queue(
                    ctx.user_id,
                    ctx.team_id,
                    project_id=project,
                    job_types=(task_type,) if task_type else None,
                )
                _clear_queue(ctx, plan)
    _task_list(
        ctx,
        None if state == "全部" else state,
        task_type,
        project,
    )
