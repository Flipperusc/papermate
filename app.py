"""PaperMate entry point. UI pages live in ui/, domain code in src/."""

from __future__ import annotations

import streamlit as st

from config import settings
from src.db import init_db
from src.logger import get_logger
from ui.cards import render_cards
from ui.common import STYLE_PATH, handle_errors, switch_account
from ui.jobs import render_jobs
from ui.library import render_library
from ui.management import render_feedback, render_settings, render_team
from ui.research import render_research
from ui.shell import logged_in_user, render_auth, render_sidebar
from ui.workspace import render_workspace

logger = get_logger(__name__)

PAGES = {
    "论文工作台": render_workspace,
    "论文库": render_library,
    "研究笔记": render_research,
    "文献卡片库": render_cards,
    "任务中心": render_jobs,
    "团队管理": render_team,
    "反馈记录": render_feedback,
    "账户与设置": render_settings,
}


def main() -> None:
    st.set_page_config(
        page_title=settings.app_name,
        page_icon=":material/auto_stories:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.html(STYLE_PATH)
    # Script execution is restricted to this static, application-owned file.
    # All document and user content stays in separate, script-disabled calls.
    with st.container(key="pm_accessibility"):
        st.html(STYLE_PATH.with_name("accessibility.html"), unsafe_allow_javascript=True)
    try:
        init_db()
        notice = st.session_state.pop("notice", None)
        if notice:
            st.toast(notice)
        user = logged_in_user()
        if user is None:
            render_auth()
            return
        with handle_errors("加载工作区"):
            ctx, page = render_sidebar(user)
            PAGES[page](ctx)
    except Exception:
        logger.exception("Unable to render PaperMate")
        st.error("页面加载失败。请刷新重试，若问题持续，请联系管理员查看应用日志。")
        if st.button("重新加载工作区"):
            st.rerun()
        if st.button("返回登录页"):
            switch_account()


if __name__ == "__main__":
    main()
