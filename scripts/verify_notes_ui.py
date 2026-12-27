"""Exercise fast consecutive changes and two concurrent browser sessions for the same reader."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from playwright.sync_api import expect
from test_support import isolated_env, temporary_parent
from verify_ui import PAPER, Walkthrough, browser_options, local_only, run_browser


def edit(window: Walkthrough, value: str) -> None:
    area = window.label("我的笔记")
    area.fill(value)
    area.blur()


class NoteWalkthrough(Walkthrough):
    def run(self) -> None:
        self.register()
        self.upload()
        self.tab("笔记")
        expect(self.label("我的笔记")).to_have_value("")
        peer_page = self.page.context.browser.new_page(
            viewport={"width": 1280, "height": 900}, locale="zh-CN"
        )
        peer_page.route("**/*", local_only)
        peer = Walkthrough(peer_page, self.app, self.output, self.db, False)
        peer.events = self.events
        try:
            peer_page.goto(self.app.url, wait_until="domcontentloaded")
            peer.label("用户名").fill(self.username)
            peer.label("密码").fill(self.password)
            peer.btn("登录 PaperMate").click()
            expect(peer_page.locator(".pm-heading h1")).to_have_text(["论文工作台"])
            peer.btn("打开").first.click()
            expect(peer_page.locator(".pm-heading h1")).to_have_text([PAPER])
            peer.tab("笔记")
            expect(peer.label("我的笔记")).to_have_value("")

            # No waits between blur events. These transitions can be batched by Streamlit.
            tags = self.page.get_by_role("combobox", name="我的标签")

            def field_top() -> float:
                box = self.page.get_by_test_id("stMultiSelect").bounding_box()
                panel = self.page.locator(".st-key-pm_tools").bounding_box()
                return box["y"] - panel["y"]

            before_input = field_top()
            self.page.get_by_text("在读", exact=True).first.click()
            tags.fill("第一轮")
            expect(self.page.get_by_role("option").filter(has_text="第一轮")).to_be_visible()
            tags.press("Enter")
            expect(self.page.get_by_test_id("stMultiSelect")).to_contain_text("第一轮")
            for i in range(4):
                edit(self, f"第一窗口 · {i}")
            a = "第一窗口 · 3"
            b = "另一份草稿"
            self.wait_db("SELECT notes,stage FROM reading_drafts", [(a, "reading")])
            assert json.loads(self.rows("SELECT tags_json FROM reading_drafts")[0][0]) == ["第一轮"]
            expect(self.btn("草稿与历史版本")).to_be_enabled()
            assert abs(field_top() - before_input) < 2
            self.check("the first autosave keeps the editor in place and saves the selected tag")
            edit(peer, b)
            self.wait_db("SELECT notes FROM reading_drafts ORDER BY draft_id", [(a,), (b,)])
            self.wait_db("SELECT notes,revision FROM reading_state", [("", 0)])
            self.check(
                "rapid changes in one editor produce one draft, concurrent editors keep separate drafts"
            )
            self.btn("保存笔记").click()
            self.wait_db("SELECT notes,revision FROM reading_state", [(a, 1)])
            self.wait_db("SELECT label FROM reading_tags", [("第一轮",)])
            self.wait_db("SELECT notes FROM reading_drafts", [(b,)])
            expect(self.page.get_by_text("已保存第 1 版", exact=False)).to_be_visible()
            edit(self, "继续记录")
            self.wait_db("SELECT notes FROM reading_drafts ORDER BY draft_id", [(b,), ("继续记录",)])
            peer_text = "保留第二个窗口的补充"
            edit(peer, peer_text)
            expect(peer_page.get_by_text("另一窗口已保存了新版本", exact=False)).to_be_visible()
            expect(peer.btn("保存笔记")).to_be_disabled()
            expect(peer_page.get_by_test_id("stCode")).to_contain_text(a)
            peer.check(
                "a stale tab cannot overwrite the new note, and sees the saved version before deciding"
            )
            peer_text += "，包括点击按钮前的最后一行"
            peer.label("我的笔记").fill(peer_text)
            peer.btn("基于这一版继续编辑").click()
            expect(peer.btn("保存笔记")).to_be_enabled()
            expect(peer.label("我的笔记")).to_have_value(peer_text)
            peer.btn("保存笔记").click()
            self.wait_db("SELECT notes,revision FROM reading_state", [(peer_text, 2)])
            self.wait_db("SELECT notes,revision FROM reading_history", [(a, 1)])
            self.wait_db("SELECT notes FROM reading_drafts", [("继续记录",)])
            self.check(
                "confirmed edits create a new saved version without consuming the other window's draft"
            )

            # Resume the *same* draft on a second device, then change it in the first.
            expect(peer_page.get_by_text("已保存第 2 版", exact=False)).to_be_visible()
            peer.btn("草稿与历史版本").click()
            version = peer_page.get_by_role("combobox", name="选择版本")
            version.click()
            peer_page.get_by_role("option").filter(has_text="继续记录").click()
            peer.btn("载入这份草稿").click()
            expect(peer.label("我的笔记")).to_have_value("继续记录")
            edit(self, "第一窗口的后续修改")
            self.wait_db("SELECT notes FROM reading_drafts", [("第一窗口的后续修改",)])
            edit(peer, "第二窗口的后续修改")
            self.wait_db(
                "SELECT notes FROM reading_drafts ORDER BY draft_id",
                [("第一窗口的后续修改",), ("第二窗口的后续修改",)],
            )
            expect(peer_page.get_by_text("这里的内容已另存一份", exact=False)).to_be_visible()
            peer.check("simultaneous edits to the same recovered draft retain both copies")

            peer.nav("账户与设置")
            peer.btn("退出所有设备").click()
            peer.btn("取消").click()
            expect(peer_page.get_by_role("dialog")).to_have_count(0)
            self.wait_db("SELECT session_version FROM users", [(1,)])
            peer.btn("退出所有设备").click()
            peer.btn("确认全部退出").click()
            expect(peer.btn("登录 PaperMate")).to_be_visible()
            self.wait_db("SELECT session_version FROM users", [(2,)])
            edit(self, "已退出的窗口不能继续写入")
            expect(self.btn("登录 PaperMate")).to_be_visible()
            self.wait_db("SELECT notes,revision FROM reading_state", [(peer_text, 2)])
            self.wait_db(
                "SELECT notes FROM reading_drafts ORDER BY draft_id",
                [("第一窗口的后续修改",), ("第二窗口的后续修改",)],
            )
            self.check("cancel preserves sessions and signing out everywhere rejects a stale draft edit")
            self.label("用户名").fill(self.username)
            self.label("密码").fill(self.password)
            self.btn("登录 PaperMate").click()
            expect(self.page.locator(".pm-heading h1")).to_have_text(["论文工作台"])
            self.check("the same password signs in again after revocation")
            self.btn("打开").first.click()
            self.tab("笔记")
            expect(self.label("我的笔记")).to_have_value(peer_text)
            peer.label("用户名").fill(self.username)
            peer.label("密码").fill(self.password)
            peer.btn("登录 PaperMate").click()
            expect(peer_page.locator(".pm-heading h1")).to_have_text(["论文工作台"])
            peer.nav("论文库")
            peer_page.get_by_text("批量处理", exact=True).click()
            peer_page.get_by_role("combobox", name="选择本页论文").click()
            peer_page.get_by_role("option", name=PAPER).click()
            peer_page.keyboard.press("Escape")
            peer_page.get_by_text("移入回收站", exact=True).click()
            peer.btn("确认移入回收站").click()
            self.wait_db("SELECT count(*) FROM live_papers", [(0,)])
            edit(self, "论文已移除后的修改")
            expect(self.page.locator(".pm-heading h1")).to_have_text(["论文工作台"])
            expect(self.label("我的笔记")).to_have_count(0)
            self.wait_db("SELECT notes,revision FROM reading_state", [(peer_text, 2)])
            self.wait_db(
                "SELECT notes FROM reading_drafts ORDER BY draft_id",
                [("第一窗口的后续修改",), ("第二窗口的后续修改",)],
            )
            self.check("a removed paper leaves a stale editor without changing any saved notes or drafts")
        finally:
            peer_page.close()


def main() -> None:
    args = browser_options(__doc__, "notes-ui")
    with tempfile.TemporaryDirectory(prefix="pm-notes-", dir=temporary_parent()) as root:
        run_browser(args, isolated_env(Path(root)), NoteWalkthrough)


if __name__ == "__main__":
    main()
