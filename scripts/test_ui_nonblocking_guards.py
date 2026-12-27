"""Regression checks for bounded document reads, navigation and status refresh."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import citation_report
from src.summary_pipeline import SummaryPipeline
from ui import common, jobs, reader, workspace
from ui.common import Workspace
from ui.document import render_markdown

CTX = Workspace(1, "User", 9, "Team", 12, "Project", "owner", 1)
PAPER = dict(
    paper_id="p1",
    parse_status="succeeded",
    index_status="running",
    translation_status="not_started",
    team_id=9,
    page_count=2,
    markdown_path="v1",
)
CONTENT = {"chunks": [], "parsed_pdf": {"markdown": "Some text", "images": []}}


def fake_streamlit():
    instance = MagicMock()
    instance.session_state = {}
    instance.button.return_value = False
    return instance


def test_document_cache():
    with (
        patch.object(common, "st", fake_streamlit()),
        patch.object(common, "paper_to_processed_pdf", return_value=CONTENT) as load,
    ):
        opened = common.paper_content(PAPER)
        ready = dict(PAPER, index_status="succeeded", updated_at="later")
        assert common.paper_content(ready) is opened and load.call_count == 1
        assert jobs.processing_state(PAPER) != jobs.processing_state(ready)
        common.paper_content(dict(ready, markdown_path="v2"))
        common.paper_content(dict(ready, paper_id="p2"))
        assert load.call_count == 3


def test_lazy_pdf():
    fake = fake_streamlit()
    fake.segmented_control.return_value = "原文"
    with (
        patch.object(reader, "st", fake),
        patch.object(reader, "_reader_actions", return_value=("", "section")),
        patch.object(reader, "_existing", return_value=None),
        patch.object(reader, "pdf_page") as render,
        patch.object(reader, "_display_text", return_value=("paper", [])),
        patch.object(Path, "read_bytes", side_effect=AssertionError("eager file read")),
    ):
        reader.render_reader(CTX, PAPER, {})
        render.assert_not_called()
        fake.segmented_control.return_value = "PDF"
        with patch.object(reader, "_existing", return_value=Path(__file__)):
            render.return_value = (b"png", 2)
            fake.number_input.return_value = 1
            reader.render_reader(CTX, PAPER, {})
            reader.render_reader(CTX, PAPER, {})
            render.assert_called_once_with(PAPER, 1)
            fake.number_input.return_value = 2
            reader.render_reader(CTX, PAPER, {})
            render.assert_called_with(PAPER, 2)


def test_refresh():
    class Rerun(Exception):
        pass

    ready = dict(PAPER, index_status="partial")
    fake = fake_streamlit()
    fake.rerun.side_effect = Rerun
    with (
        patch.object(jobs, "st", fake),
        patch.object(jobs, "paper_access_snapshot", return_value=ready),
        patch.object(Workspace, "ensure_current") as guard,
    ):
        try:
            jobs.watch_paper.__wrapped__(CTX, "p1", jobs.processing_state(PAPER))
        except Rerun:
            pass
        jobs.watch_paper.__wrapped__(CTX, "p1", jobs.processing_state(ready))
        fake.rerun.assert_called_once()
        assert guard.call_count == 2
        assert "单路可检索" in fake.html.call_args.args[0]
    with (
        patch.object(workspace, "st", fake),
        patch.object(workspace, "watch_paper") as watch,
        patch.object(workspace, "paper_task_states", return_value={}),
    ):
        workspace._processing_panel(CTX, ready)
        watch.assert_not_called()
        workspace._processing_panel(CTX, PAPER)
        watch.assert_called_once()
    waiting = {"job_type": "index", "status": "queued", "paper_parse_status": "running"}
    assert jobs._wait_reason(waiting) == "等待 PDF 解析完成"
    assert "自动重试" in jobs._wait_reason(dict(waiting, next_run_at="later"))


def test_session_fences():
    class Rerun(Exception):
        pass

    fake = fake_streamlit()
    fake.rerun.side_effect = Rerun
    fake.session_state.update(account={"user_id": 1}, scope=CTX.scope)
    produce = MagicMock(return_value=b"data")
    with (
        patch.object(common, "st", fake),
        patch.object(common, "get_user_by_id", return_value={"session_version": 1}) as account,
        patch.object(common, "get_user_team_role", return_value="owner") as membership,
    ):
        download = CTX.download(produce)
        assert download() == b"data"
        CTX.ensure_current()
        for role, version in [(None, 1), ("viewer", 1), ("owner", 2)]:
            membership.return_value = role
            account.return_value = {"session_version": version}
            for fn, error in ((download, PermissionError), (CTX.ensure_current, Rerun)):
                try:
                    fn()
                except error:
                    pass
                else:
                    raise AssertionError("Stale authority remained usable")
        assert "account" not in fake.session_state
        account.return_value = {"session_version": 1}
        try:
            download()
        except PermissionError:
            pass
        else:
            raise AssertionError("Download survived logout")
        produce.assert_called_once()


def test_reading_guide():
    rows = [
        {
            "chunk_id": "abstract",
            "text": "The key result concerns text retrieval.",
            "section_title": "Abstract",
        },
        {
            "chunk_id": "refs",
            "text": "References must not be passed off as results.",
            "section_title": "References",
        },
        {
            "chunk_id": "results",
            "text": "The study reports 91.3 percent recall. Additional details.",
            "section_title": "Results",
        },
    ]
    excerpts = SummaryPipeline.highlights(rows)
    assert [item["chunk_id"] for item in excerpts] == ["abstract", "results"]
    assert excerpts[-1]["text_preview"] == "The study reports 91.3 percent recall."
    assert citation_report("[片段1] [片段9] 【片段 1】", [{"citation_id": 1}]) == {
        "matched": [1],
        "unknown": [9],
    }


def test_display_safety():
    html = render_markdown(
        '# Paper\n\n$x^2$\n\n<script>unsafe()</script><a href="javascript:bad()">click</a>'
        '<img src="https://example.invalid/pixel" onerror="alert(0)">'
    )
    assert "<math" in html and "<h1" in html
    assert all(
        forbidden not in html
        for forbidden in ("<script", "javascript:", "onerror", "https://example.invalid")
    )


if __name__ == "__main__":
    test_document_cache()
    test_lazy_pdf()
    test_refresh()
    test_session_fences()
    test_reading_guide()
    test_display_safety()
    print("UI load, cache, processing state and document safety checks passed")
