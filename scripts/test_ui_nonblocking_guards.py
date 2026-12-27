"""Regression checks for bounded document reads, navigation and status refresh."""

from __future__ import annotations

import re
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
    mode, scale = "原文", 100
    fake.segmented_control.side_effect = lambda label, *args, **kwargs: scale if label == "预览比例" else mode
    with (
        patch.object(reader, "st", fake),
        patch.object(reader, "_reader_actions", return_value=("", "section")),
        patch.object(reader, "_existing", return_value=None),
        patch.object(reader, "pdf_issue", return_value=None),
        patch.object(reader, "pdf_page") as render,
        patch.object(reader, "annotation_tools", return_value=[]) as marks,
        patch.object(reader, "render_page_comments") as comments,
        patch.object(reader, "_find_in_pdf", return_value="") as highlight,
        patch.object(reader, "_display_text", return_value=("paper", [])),
        patch.object(Path, "read_bytes", side_effect=AssertionError("eager file read")),
    ):
        reader.render_reader(CTX, PAPER, {})
        render.assert_not_called()
        marks.assert_not_called()
        mode = "PDF"
        with patch.object(reader, "_existing", return_value=Path(__file__)):
            render.return_value = (b"png", 2)
            fake.number_input.return_value = 1
            reader.render_reader(CTX, PAPER, {})
            reader.render_reader(CTX, PAPER, {})
            render.assert_called_once_with(PAPER, 1, highlight="", rotation=0)
            fake.number_input.return_value = 2
            reader.render_reader(CTX, PAPER, {})
            render.assert_called_with(PAPER, 2, highlight="", rotation=0)
            highlight.return_value = "test"
            reader.render_reader(CTX, PAPER, {})
            render.assert_called_with(PAPER, 2, highlight="test", rotation=0)
            fake.session_state["pdf_rotation_p1"] = 90
            reader.render_reader(CTX, PAPER, {})
            reader.render_reader(CTX, PAPER, {})
            render.assert_called_with(PAPER, 2, highlight="test", rotation=90)
            assert render.call_count == 4
            marks.return_value = [{"phrase": "alpha", "comment": "one"}]
            reader.render_reader(CTX, PAPER, {})
            render.assert_called_with(PAPER, 2, highlight="test", rotation=90, marks=("alpha",))
            marks.return_value[0]["comment"] = "updated"
            reader.render_reader(CTX, PAPER, {})
            comments.assert_called_with(CTX, "p1", marks.return_value)
            assert render.call_count == 5
            scale = 200
            reader.render_reader(CTX, PAPER, {})
            render.assert_called_with(PAPER, 2, highlight="test", rotation=90, marks=("alpha",), width=1800)
            marks.return_value.clear()
            reader.render_reader(CTX, PAPER, {})
            render.assert_called_with(PAPER, 2, highlight="test", rotation=90, width=1800)
            assert render.call_count == 7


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
        patch.object(common, "current_membership", return_value=("owner", 0)) as membership,
    ):
        download = CTX.download(produce)
        assert download() == b"data"
        CTX.ensure_current()
        for role, version in [(None, 1), (("viewer", 0), 1), (("owner", 2), 1), (("owner", 0), 2)]:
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


def test_material_icons():
    """Unsupported icons fail at render time even when their branch is rarely opened."""
    from streamlit.string_util import validate_icon_or_emoji

    for file in [PROJECT_ROOT / "app.py", *(PROJECT_ROOT / "ui").glob("*.py")]:
        for icon in re.findall(r":material/[a-z0-9_]+:", file.read_text(encoding="utf-8")):
            assert validate_icon_or_emoji(icon) == icon, (file, icon)


def test_local_time():
    with patch.object(common, "st", fake_streamlit()) as browser:
        browser.context.timezone = "Asia/Shanghai"
        assert common.display_time("2024-12-31 18:00:00") == "2025-01-01 02:00:00 UTC+08:00"
        assert common.display_time("2024-12-31T17:00:00Z", date_only=True) == "2025-01-01"
        browser.context.timezone = "America/New_York"
        assert common.display_time("2025-11-02 05:30:00", minutes=True) == "2025-11-02 01:30 UTC-04:00"
        assert common.display_time("2025-11-02 06:30:00", minutes=True) == "2025-11-02 01:30 UTC-05:00"
        browser.context.timezone = "Asia/Kathmandu"
        assert common.display_time("2025-01-01T00:00:00+08:00") == "2024-12-31 21:45:00 UTC+05:45"
        for name in (None, "", "Invalid/Timezone", "../etc"):
            browser.context.timezone = name
            assert common.display_time("2025-01-01 09:20:14") == "2025-01-01 09:20:14 UTC"
            assert common.display_time("<bad-data>") == "时间未记录"


def test_display_safety():
    assert reader._source_link('pm-source-abc" onload="bad()') == ""
    assert reader._source_link("pm-source-1").startswith(' data-pm-source="pm-source-1"')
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
    test_material_icons()
    test_display_safety()
    test_local_time()
    print("UI load, cache, processing state and document safety checks passed")
