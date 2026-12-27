"""Select an exact span, regardless of which lookup exposed it."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.research_notebook import MAX_ANNOTATION, MAX_QUOTE, collect_excerpt
from ui.common import Workspace, handle_errors, refresh


@st.dialog("选择原句")
def select_quote(ctx: Workspace, pid: str, chunk: dict[str, Any]) -> None:
    ctx.ensure_current()
    page = int(chunk["page_num"])
    st.caption(f"第 {page} 页 · 删去开头和结尾，只保留要引用的连续原文。核对无误后可加入个人研究笔记。")
    with st.form(f"quote_{chunk['chunk_id']}", border=False):
        quote = st.text_area("要保留的原文", value=chunk["text"][:MAX_QUOTE], max_chars=MAX_QUOTE, height=210)
        annotation = st.text_area("我的批注（选填）", max_chars=MAX_ANNOTATION, height=90)
        if st.form_submit_button("保存原句", type="primary"):
            with handle_errors("保存原句"):
                collect_excerpt(
                    ctx.user_id,
                    pid,
                    chunk["chunk_id"],
                    quote,
                    page=page,
                    annotation=annotation,
                    project_id=ctx.project_id,
                )
                refresh("原句已存入研究笔记，可在原文摘录中查看。")
