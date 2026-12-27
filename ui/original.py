"""Recovery controls shown only for a missing or mismatched original PDF."""

from typing import Any

import streamlit as st

from config import settings
from src.application.original_recovery import restore_original
from src.paper_service import format_file_size
from src.pdf_integrity import CHANGED, MISSING
from ui.common import Workspace, handle_errors, refresh


def render_recovery(ctx: Workspace | None, paper: dict[str, Any], issue: str) -> None:
    st.warning(MISSING if issue == "pdf_missing_or_inaccessible" else CHANGED)
    if not ctx or not ctx.editable:
        st.caption("请联系团队编辑者补回原件。原有笔记与卡片仍然保留。")
        return
    if not paper.get("file_sha256"):
        st.caption("这份早期记录没有文件摘要，无法核对原件。请联系管理员从备份中恢复。")
        return
    if paper["parse_status"] in {"queued", "running"}:
        st.caption("请等待或取消解析任务后再补回原件。")
        return
    if paper["file_size_bytes"] > settings.max_upload_mb * 1024**2:
        st.caption("原件超过当前上传上限，请联系管理员核对上传配置或从备份中恢复。")
        return
    st.caption(
        f"选择最初上传的 PDF（{format_file_size(paper['file_size_bytes'])}），文件名可以不同。通过核验后，团队成员会重新看到原件，原有正文、批注和卡片均会保留。"
    )
    pid = paper["paper_id"]
    with st.form(f"repair_{ctx.scope}_{pid}_{paper['library_revision']}", border=False):
        source = st.file_uploader("选择原始 PDF", type=["pdf"], max_upload_size=settings.max_upload_mb)
        if st.form_submit_button("核验并补回原件", icon=":material/restore:"):
            if not source:
                st.error("请先选择原始 PDF。")
                return
            ctx.ensure_current()
            with handle_errors("补回原件"):
                restore_original(
                    ctx.user_id,
                    ctx.team_id,
                    paper["project_id"],
                    pid,
                    source.getvalue(),
                    revision=paper["library_revision"],
                )
                st.session_state.pop("pdf_render", None)
                refresh("原件核验通过，已补回文件。")
