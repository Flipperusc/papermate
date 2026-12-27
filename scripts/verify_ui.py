"""Exercise the actual Streamlit UI and worker in an isolated offline runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import closing
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import Page, expect, sync_playwright
from run_local import ROOT, LocalApp, healthy, local_app
from test_support import isolated_env, sample_pdf

from scripts.isolated_runtime import preview_env

SIZES = ((1440, 920), (1024, 900), (390, 844))
PAPER = "Retrieval and reading.pdf"
TITLE = "Evidence lookup in short papers"
LABEL = "复现实验 A7"
NOTE = "第 2 页，核对 Marigold 的召回率和样本范围。"


def build_fingerprint() -> str:
    digest = hashlib.sha256()
    files = [
        ROOT / name
        for name in (
            "app.py",
            "config.py",
            "scripts/worker.py",
            "scripts/run_local.py",
            "scripts/isolated_runtime.py",
            "scripts/worker_health.py",
            ".streamlit/config.toml",
        )
    ]
    for folder in ("ui", "src"):
        files.extend((ROOT / folder).rglob("*.py"))
    files.append(ROOT / "ui/styles.css")
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def local_only(route) -> None:
    if urlparse(route.request.url).hostname == "127.0.0.1":
        route.continue_()
    else:
        route.abort()


class Walkthrough:
    def __init__(self, page: Page, app: LocalApp, output: Path, db: Path, screenshots: bool):
        self.page = page
        self.app = app
        self.output = output
        self.db = db
        self.screenshots = screenshots
        self.events: list[str] = []
        self.errors: list[str] = []
        self.username = "Lin"
        self.password = secrets.token_urlsafe(15)
        self.files: list[str] = []
        page.on("pageerror", lambda error: self.errors.append(str(error)[:200]))
        page.set_default_timeout(15_000)
        expect.set_options(timeout=15_000)

    def check(self, name: str) -> None:
        self.app.check()
        assert not self.errors, self.errors
        expect(
            self.page.locator(
                '[data-testid="stException"], [data-testid="stAlertContentError"], .pm-error[role="alert"]'
            )
        ).to_have_count(0)
        self.events.append(name)
        print("  PASS", name, flush=True)

    def rows(self, sql: str) -> list[tuple]:
        with closing(sqlite3.connect(f"{self.db.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as conn:
            return conn.execute(sql).fetchall()

    def wait_db(self, sql: str, expected: list[tuple], timeout: int = 15) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.db.is_file():
                try:
                    if self.rows(sql) == expected:
                        return
                except sqlite3.OperationalError:
                    pass
            self.app.check()
            self.page.wait_for_timeout(200)
        raise AssertionError(f"Expected {expected}, got {self.rows(sql)}")

    def capture(self, section: str) -> None:
        if not self.screenshots:
            return
        for width, height in SIZES:
            self.page.set_viewport_size({"width": width, "height": height})
            self.page.wait_for_timeout(490)
            self.page.evaluate("""() => {
                const main = document.querySelector('[data-testid="stMain"]');
                const highlight = document.querySelector('.pm-highlight');
                if (highlight) highlight.scrollIntoView({block:'center', behavior:'instant'});
                else if (main) main.scrollTo(0, 0);
            }""")
            self.page.wait_for_timeout(140)
            name = f"{section}-{width}.png"
            self.page.screenshot(path=self.output / name, animations="disabled")
            self.files.append(name)
            if width == 390:
                # A page can avoid horizontal overflow and still squeeze a form into a 110px column.
                for css in (".st-key-pm_login", ".pm-article", ".pm-card-detail", ".st-key-pm_tools"):
                    box = self.page.locator(css).first
                    if box.count():
                        assert box.bounding_box()["width"] > 310, (section, css, box.bounding_box())
            if section == "login":
                for css in (".pm-book", ".pm-folio"):
                    assert self.page.locator(css).first.evaluate("e => e.complete && e.naturalWidth > 0")
            overflow = self.page.locator('[data-testid="stMain"]').evaluate(
                "e => e.scrollWidth-e.clientWidth"
            )
            assert overflow < 3, (section, width, overflow)
        self.page.set_viewport_size({"width": SIZES[0][0], "height": SIZES[0][1]})
        self.page.wait_for_timeout(500)

    def btn(self, name: str):
        return self.page.get_by_role("button", name=re.compile(re.escape(name)))

    def nav(self, name: str) -> None:
        # A rerun can briefly retain the old heading. Wait for the exact one-element list.
        expand = self.page.get_by_test_id("stExpandSidebarButton")
        if expand.is_visible():
            expand.click()
        self.page.locator('[data-testid="stSidebar"]').get_by_role("button", name=re.compile(name)).click()
        if name not in {"论文工作台", "退出登录"}:
            expect(self.page.locator(".pm-heading h1")).to_have_text([name])

    def label(self, name: str):
        return self.page.locator("input,textarea").and_(self.page.get_by_label(name, exact=True))

    def tab(self, name: str) -> None:
        self.page.get_by_role("tab", name=name, exact=True).click()

    def register(self) -> None:
        self.page.goto(self.app.url, wait_until="domcontentloaded")
        expect(self.btn("登录 PaperMate")).to_be_visible(timeout=35_000)
        self.wait_db("SELECT count(*) FROM worker_presence", [(5,)])
        assert healthy(self.app.port) and self.app.owns_listener()
        self.check("web health, login form and all worker lanes online")
        self.capture("login")
        self.tab("注册")
        self.label("用户名").fill(self.username)
        self.label("密码").fill(self.password)
        self.label("确认密码").fill(self.password)
        self.btn("创建账户").click()
        expect(self.page.locator(".pm-heading h1")).to_have_text(["论文工作台"])
        expect(self.page.locator('input[type="file"]')).to_have_count(1)
        self.wait_db("SELECT username FROM users", [(self.username,)])
        self.check("new account opens its own workspace")
        self.capture("home")

    def upload(self) -> None:
        self.page.locator('input[type="file"]').set_input_files(
            {"name": PAPER, "mimeType": "application/pdf", "buffer": sample_pdf(illustrated=True)}
        )
        expect(self.page.locator(".pm-heading h1")).to_have_text([PAPER])
        self.wait_db(
            "SELECT page_count,parse_status,index_status FROM papers", [(2, "succeeded", "partial")], 40
        )
        expect(self.page.locator(".pm-article")).to_contain_text("Marigold", timeout=25_000)
        expect(self.btn("查找片段")).to_be_visible(timeout=25_000)
        self.check("automatic local parse, BM25 indexing and reader refresh without a page reload")
        figure = self.page.locator(".pm-article .pm-figure img")
        expect(figure).to_have_count(1)
        figure.scroll_into_view_if_needed()
        expect(figure).to_be_visible()
        self.page.wait_for_function("document.querySelector('.pm-figure img')?.naturalWidth > 0")
        self.page.get_by_text("论文插图与公式截图", exact=True).click()
        with self.page.expect_download() as picture:
            self.btn("下载这张图片").click()
        with self.page.expect_download() as bundle:
            self.btn("打包下载").click()
        with zipfile.ZipFile(bundle.value.path()) as archive:
            assert (
                len(archive.namelist()) == 1
                and archive.read(archive.namelist()[0]) == picture.value.path().read_bytes()
            )
        self.page.get_by_text("论文插图与公式截图", exact=True).click()
        expect(self.btn("下载这张图片")).to_have_count(0)
        self.page.locator(".pm-heading h1").scroll_into_view_if_needed()
        self.check("inline PDF figure, individual image and matching ZIP download")
        self.capture("reader")

    def read(self) -> None:
        self.btn("目录").first.click()
        self.page.get_by_role("combobox", name="论文章节").click()
        self.page.get_by_role("option", name=re.compile("Results")).first.click()
        self.btn("定位到原文").click()
        expect(self.page.locator(".pm-article .pm-highlight")).to_be_visible()
        self.page.keyboard.press("Escape")
        self.btn("下载").first.click()
        with self.page.expect_download() as pdf:
            self.btn("PDF 原件").click()
        assert pdf.value.path().read_bytes() == sample_pdf(illustrated=True)
        with self.page.expect_download() as md:
            self.btn("原文 Markdown").click()
        assert "Marigold" in md.value.path().read_text(encoding="utf-8")
        self.page.keyboard.press("Escape")
        self.check("section navigation and authenticated original PDF and Markdown downloads")
        self.page.get_by_text("浏览全部片段", exact=True).click()
        self.page.get_by_role("combobox", name="片段章节").click()
        self.page.get_by_role("option", name=re.compile("Results")).first.click()
        expect(self.page.locator(".pm-excerpt")).to_contain_text("Marigold")
        self.page.get_by_text("浏览全部片段", exact=True).click()
        expect(self.page.locator(".pm-excerpt")).to_have_count(0)
        self.check("section filter browses all parsed chunks independently of keyword results")
        self.page.get_by_text("原文导读", exact=True).first.click()
        expect(self.page.locator(".pm-excerpt").first).to_be_visible()
        self.btn("摘到笔记").first.click()
        expect(self.label("我的笔记")).to_have_value(re.compile("第.+页"))
        self.wait_db("SELECT notes FROM reading_state", [("",)])
        self.check("extractive guide clips a source to the draft without a silent save")
        self.tab("查找原文")
        self.page.get_by_text("PDF", exact=True).first.click()
        expect(self.page.get_by_text("第 1 页", exact=True)).to_be_visible()
        self.btn("下一页").click()
        expect(self.page.get_by_text("第 2 页", exact=True)).to_be_visible()
        expect(self.page.locator('[data-testid="stImage"] img')).to_be_visible()
        self.btn("把书签放在此页").click()
        expect(self.btn("移除本页书签")).to_be_visible()
        self.wait_db("SELECT pdf_bookmark FROM reading_state", [(2,)])
        self.check("lazy PDF preview advances to page 2 and stores a private page bookmark")
        self.label("查找原文").fill("Marigold")
        self.btn("查找片段").click()
        expect(self.page.locator(".pm-excerpt").first).to_contain_text("Marigold")
        self.btn("回到原文").first.click()
        expect(self.page.locator(".pm-article .pm-highlight")).to_be_visible()
        expect(self.page.locator(".pm-article .pm-highlight")).to_contain_text("Marigold")
        self.check("local evidence search and source jump back from PDF mode")
        self.capture("evidence")
        self.btn("排版").first.click()
        self.page.get_by_text("大", exact=True).click()
        self.page.get_by_text("无衬线", exact=True).click()
        self.page.get_by_text("暖色", exact=True).click()
        self.page.get_by_role("combobox", name="双语对齐").click()
        self.page.get_by_role("option", name="按段落", exact=True).click()
        self.btn("保存为默认排版").click()
        self.wait_db(
            "SELECT size,family,tone,alignment FROM reader_preferences",
            [("large", "sans", "warm", "paragraph")],
        )
        expect(self.page.locator(".pm-article.pm-large.pm-warm.pm-sans")).to_be_visible()
        self.page.keyboard.press("Escape")
        self.check("a signed-in reader can save font, size, tone and alignment for future sessions")
        self.tab("问答")
        expect(self.page.get_by_text("当前未启用模型问答", exact=False)).to_be_visible()
        self.tab("笔记")
        self.page.get_by_text("在读", exact=True).first.click()
        tags = self.page.get_by_role("combobox", name="我的标签")
        tags.fill(LABEL)
        tags.press("Enter")
        expect(self.page.get_by_test_id("stMultiSelect")).to_contain_text(LABEL)
        self.label("我的笔记").fill(NOTE)
        self.label("我的笔记").blur()
        self.btn("保存笔记").click()
        self.wait_db("SELECT notes,stage FROM reading_state", [(NOTE, "reading")])
        self.wait_db("SELECT label FROM reading_tags", [(LABEL,)])
        expect(self.page.get_by_text("笔记已保存。", exact=True)).to_be_visible()
        expect(self.page.get_by_text("有未保存的修改", exact=False)).to_have_count(0)
        expect(self.btn("导出 Markdown")).to_have_count(1)
        with self.page.expect_download() as download:
            self.btn("导出 Markdown").click()
        notebook = download.value.path().read_text(encoding="utf-8")
        assert NOTE in notebook and LABEL in notebook
        self.btn("收藏").first.click()
        expect(self.btn("已收藏")).to_be_visible()
        self.wait_db("SELECT favorite FROM reading_state", [(1,)])
        self.check("private note, reading stage, Markdown download and bookmark")
        self.tab("卡片")
        self.label("论文标题").fill(TITLE)
        self.label("作者").fill("Lin")
        self.label("年份").fill("2026")
        self.label("方法概述").fill("逐页核对关键词命中和段落引用。")
        self.btn("保存卡片").click()
        self.btn("查看文献卡片").click()
        expect(self.page.locator(".pm-card-detail")).to_contain_text("2026")
        self.wait_db("SELECT title FROM literature_cards", [(TITLE,)])
        self.check("manual card persists and opens in card library")
        self.capture("cards")
        for kind, extension, marker in (
            ("BibTeX", "bib", "@misc{PaperMate"),
            ("RIS", "ris", "TY  - GEN"),
            ("CSV", "csv", "论文标题,作者,年份"),
        ):
            self.page.get_by_role("combobox", name="导出格式").click()
            self.page.get_by_role("option", name=kind, exact=True).click()
            with self.page.expect_download() as exported:
                self.btn(f"导出筛选结果 · {kind}").click()
            assert exported.value.suggested_filename.endswith(f".{extension}")
            data = exported.value.path().read_text(encoding="utf-8-sig")
            assert marker in data and TITLE in data and "Lin" in data and "2026" in data
        self.check("BibTeX, RIS and CSV downloads include the stored card fields")

    def library(self) -> None:
        self.nav("论文库")
        self.page.get_by_text("仅收藏", exact=True).click()
        self.label("搜索论文").fill("召回率")
        self.label("搜索论文").press("Enter")
        expect(self.page.locator(".pm-line strong").first).to_have_text(PAPER)
        self.check("library searches the signed-in user's notes and bookmarks")
        self.capture("library")
        self.page.get_by_text("更多筛选", exact=True).click()
        self.page.get_by_role("combobox", name="我的标签").click()
        self.page.get_by_role("option", name=LABEL, exact=True).click()
        expect(self.page.get_by_text(f"按我的标签筛选 · {LABEL}", exact=True)).to_be_visible()
        expect(self.page.locator(".pm-line strong").first).to_have_text(PAPER)
        self.page.get_by_text("更多筛选", exact=True).click()
        self.check("private filing label saved with notebook and used as a library filter")
        self.page.get_by_text("搜索正文", exact=True).click()
        self.label("搜索论文").fill("marigold")
        self.label("搜索论文").press("Enter")
        expect(self.page.locator(".pm-match mark")).to_have_text("Marigold")
        expect(self.page.locator(".pm-match")).to_contain_text("第 2 页")
        self.btn("定位原文").click()
        expect(self.page.locator(".pm-article .pm-highlight")).to_contain_text("Marigold")
        self.check("project full-text result opens its exact page and highlighted passage")
        self.nav("任务中心")
        self.btn("检查当前项目").click()
        self.wait_db("SELECT status FROM jobs WHERE job_type='eval'", [("succeeded",)])
        self.btn("刷新进度").click()
        expect(self.page.get_by_text("可检索 1 篇", exact=False).first).to_be_visible()
        self.check("project coverage task completes in worker and displays real counts")
        self.capture("tasks")
        self.nav("反馈记录")
        expect(self.page.get_by_text("需要先配置", exact=False)).to_be_visible()
        self.nav("团队管理")
        self.tab("项目与团队")
        self.label("项目名称").fill("另一组资料")
        self.btn("创建并切换项目").click()
        self.wait_db("SELECT count(*) FROM projects", [(2,)])
        expect(self.page.locator('[data-testid="stSidebar"]')).to_contain_text("另一组资料")
        self.nav("论文库")
        expect(self.page.locator(".pm-empty")).to_be_visible()
        expect(self.page.get_by_text(PAPER, exact=True)).to_have_count(0)
        self.check("switching projects clears the previous paper and its filters")

    def account(self) -> None:
        self.nav("账户与设置")
        expect(self.page.get_by_text("离线模式", exact=True).first).to_be_visible()
        self.page.get_by_text("修改密码", exact=True).click()
        self.label("当前密码").fill(self.password)
        self.password = secrets.token_urlsafe(15)
        self.label("新密码").fill(self.password)
        self.label("确认新密码").fill(self.password)
        self.btn("更新密码并退出").click()
        expect(self.btn("登录 PaperMate")).to_be_visible()
        self.label("用户名").fill(self.username)
        self.label("密码").fill(self.password)
        self.btn("登录 PaperMate").click()
        expect(self.page.locator(".pm-heading h1")).to_have_text(["论文工作台"])
        self.nav("论文库")
        self.btn("打开").first.click()
        expect(self.page.locator(".pm-heading h1")).to_have_text([PAPER])
        expect(self.page.locator(".pm-article.pm-large.pm-warm.pm-sans")).to_be_visible()
        self.page.get_by_text("PDF", exact=True).first.click()
        expect(self.page.get_by_text("第 2 页", exact=True)).to_be_visible()
        expect(self.btn("移除本页书签")).to_be_visible()
        self.check("private PDF page bookmark survives login")
        self.tab("笔记")
        expect(self.label("我的笔记")).to_have_value(NOTE)
        expect(self.page.get_by_test_id("stMultiSelect")).to_contain_text(LABEL)
        self.nav("退出登录")
        expect(self.btn("登录 PaperMate")).to_be_visible()
        self.check("change password, re-login, recover annotation, sign out")

    def mobile_and_batch(self) -> None:
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.label("用户名").fill(self.username)
        self.label("密码").fill(self.password)
        self.btn("登录 PaperMate").click()
        expect(self.page.locator(".pm-heading h1")).to_have_text(["论文工作台"])
        self.btn("打开").first.click()
        expect(self.page.locator(".pm-article")).to_be_visible()
        self.page.get_by_text("研究工具", exact=True).click()
        expect(self.page.locator(".pm-article")).to_have_count(0)
        self.tab("笔记")
        expect(self.label("我的笔记")).to_have_value(NOTE)
        expect(self.page.get_by_test_id("stMultiSelect")).to_contain_text(LABEL)
        self.page.get_by_text("专注阅读", exact=True).click()
        expect(self.page.locator(".pm-article")).to_be_visible()
        expect(self.page.locator(".st-key-pm_tools")).to_have_count(0)
        self.nav("论文库")
        collapse = self.page.get_by_test_id("stSidebarCollapseButton")
        if collapse.is_visible():
            collapse.click()
        expect(self.page.get_by_text(PAPER, exact=True)).to_be_visible()
        self.check("390px login, single-pane tools, focus mode and sidebar navigation")
        self.page.set_viewport_size({"width": 1440, "height": 920})
        self.page.wait_for_timeout(500)
        self.nav("论文工作台")
        self.page.get_by_text("工作台", exact=True).click()
        batch = [
            {
                "name": f"Report {i:02}.pdf",
                "mimeType": "application/pdf",
                "buffer": sample_pdf(f"Retrieval study number {i}"),
            }
            for i in range(1, 13)
        ]
        batch.append({**batch[0], "name": "Duplicate.pdf"})
        self.page.locator('input[type="file"]').set_input_files(batch)
        self.wait_db("SELECT count(*) FROM papers WHERE index_status='partial'", [(13,)], 50)
        self.nav("论文库")
        expect(self.page.get_by_text("13 篇论文", exact=True)).to_be_visible()
        self.btn("下一页").click()
        expect(self.page.get_by_text("第 2 / 2 页", exact=True)).to_be_visible()
        expect(self.page.locator(".pm-line strong")).to_have_count(1)
        self.label("搜索论文").fill("Report 05")
        self.label("搜索论文").press("Enter")
        expect(self.page.locator(".pm-line strong")).to_have_text("Report 05.pdf")
        self.check("batch import, duplicate detection, pagination and filter reset")
        self.page.get_by_text("批量处理", exact=True).click()
        self.page.get_by_role("combobox", name="选择本页论文").click()
        self.page.get_by_role("option", name="Report 05.pdf").click()
        self.page.keyboard.press("Escape")
        self.btn("删除所选").click()
        expect(self.btn("确认删除论文")).to_be_visible()
        self.wait_db("SELECT count(*) FROM papers", [(13,)])
        self.page.keyboard.press("Escape")
        expect(self.btn("确认删除论文")).to_have_count(0)
        self.wait_db("SELECT count(*) FROM papers", [(13,)])
        self.btn("删除所选").click()
        self.btn("确认删除论文").click()
        self.wait_db("SELECT count(*) FROM papers", [(12,)])
        self.wait_db("SELECT count(*) FROM papers WHERE file_name = 'Report 05.pdf'", [(0,)])
        self.check("dismissal preserves all records and confirmation deletes exactly one test paper")

    def collaborator(self) -> None:
        page = self.page.context.browser.new_page(viewport={"width": 1440, "height": 920}, locale="zh-CN")
        page.route("**/*", local_only)
        peer = Walkthrough(page, self.app, self.output, self.db, False)
        peer.username = "Iris"
        peer.events = self.events
        try:
            page.goto(self.app.url, wait_until="domcontentloaded")
            peer.tab("注册")
            peer.label("用户名").fill(peer.username)
            peer.label("密码").fill(peer.password)
            peer.label("确认密码").fill(peer.password)
            peer.btn("创建账户").click()
            expect(page.locator(".pm-heading h1")).to_have_text(["论文工作台"])
            self.nav("团队管理")
            self.tab("成员与权限")
            self.page.get_by_text("添加成员", exact=True).first.click()
            self.label("已有账户的用户名").fill(peer.username)
            self.btn("添加到团队").click()
            self.wait_db("SELECT count(*) FROM team_members WHERE role='viewer'", [(1,)])
            peer.nav("论文库")
            page.locator(".st-key-team_id").get_by_role("combobox").click()
            page.get_by_role("option", name="Lin 的团队").click()
            expect(page.locator(".pm-account")).to_contain_text("只读成员")
            page.locator(".st-key-project_id").get_by_role("combobox").click()
            page.get_by_role("option", name="默认项目").click()
            expect(page.get_by_text(PAPER, exact=True)).to_be_visible()
            expect(page.get_by_text("批量处理", exact=True)).to_have_count(0)
            expect(peer.btn("团队管理")).to_have_count(0)
            expect(page.get_by_text("书签在第 2 页", exact=True)).to_have_count(0)
            peer.label("搜索论文").fill("Retrieval and reading")
            peer.label("搜索论文").press("Enter")
            expect(page.locator(".pm-line strong")).to_have_count(1)
            peer.btn("打开").first.click()
            expect(page.locator(".pm-heading h1")).to_have_text([PAPER])
            page.get_by_text("PDF", exact=True).first.click()
            expect(page.get_by_text("第 1 页", exact=True)).to_be_visible()
            peer.btn("把书签放在此页").click()
            self.wait_db("SELECT pdf_bookmark FROM reading_state ORDER BY user_id", [(2,), (1,)])
            peer.tab("笔记")
            expect(peer.label("我的笔记")).to_have_value("")
            expect(page.get_by_test_id("stMultiSelect")).not_to_contain_text(LABEL)
            page.get_by_role("combobox", name="我的标签").click()
            expect(page.get_by_role("option", name=LABEL, exact=True)).to_have_count(0)
            page.keyboard.press("Escape")
            peer.nav("论文库")
            peer.label("搜索论文").fill(LABEL)
            peer.label("搜索论文").press("Enter")
            expect(page.locator(".pm-empty")).to_be_visible()
            expect(page.get_by_role("combobox", name="我的标签")).to_have_count(0)
            peer.check("a second browser gets read-only access with independent notes and bookmarks")
            peer.nav("文献卡片库")
            expect(page.locator(".pm-empty")).to_be_visible()
            self.nav("文献卡片库")
            self.page.get_by_text("管理我的卡片库", exact=True).click()
            self.page.get_by_text("允许当前团队成员查看整个卡片库", exact=True).click()
            self.btn("保存卡片库设置").click()
            self.wait_db("SELECT COUNT(*) FROM card_libraries WHERE visibility='team'", [(1,)])
            peer.nav("文献卡片库")
            expect(page.locator(".pm-card-detail")).to_contain_text("2026")
            expect(peer.btn("删除这张卡片")).to_have_count(0)
            for label in ("下载卡片", "导出筛选结果"):
                with page.expect_download() as exported:
                    peer.btn(label).click()
                assert TITLE in exported.value.path().read_text(encoding="utf-8")
            peer.check("private card is hidden until explicitly shared and view-only exports are authorized")
            self.nav("团队管理")
            self.btn("移除").first.click()
            self.btn("确认移除").click()
            self.wait_db("SELECT count(*) FROM team_members WHERE role='viewer'", [(0,)])
            peer.nav("文献卡片库")
            expect(page.locator(".pm-empty")).to_be_visible()
            expect(page.locator(".pm-card-detail")).to_have_count(0)
            expect(page.locator('[data-testid="stSidebar"]')).to_contain_text("Iris 的团队")
            peer.check("revoked member returns to their own scope without shared content")
            self.nav("退出登录")
            expect(self.btn("登录 PaperMate")).to_be_visible()
        except BaseException:
            page.screenshot(
                path=self.output / "peer-failure.png", mask=[page.locator('input[type="password"]')]
            )
            (self.output / "peer-failure.txt").write_text(
                page.locator("body").inner_text()[:4500], encoding="utf-8"
            )
            raise
        finally:
            page.close()

    def run(self) -> None:
        self.register()
        self.upload()
        self.read()
        self.library()
        self.account()
        self.mobile_and_batch()
        self.collaborator()


class PreviewWalkthrough(Walkthrough):
    def run(self) -> None:
        self.register()
        expect(self.page.get_by_text("离线体验 · 停止后清除数据", exact=True)).to_be_visible()
        self.btn("导入示例论文").click()
        expect(self.page.locator(".pm-heading h1")).to_have_text(["PaperMate 示例论文.pdf"])
        self.wait_db(
            "SELECT page_count,parse_status,index_channels FROM papers", [(2, "succeeded", "bm25")], 40
        )
        expect(self.page.locator(".pm-article")).to_contain_text("fictional example", timeout=25_000)
        expect(self.page.locator(".pm-article .pm-figure img")).to_have_count(1)
        self.label("查找原文").fill("Marigold")
        self.btn("查找片段").click()
        expect(self.page.locator(".pm-excerpt").first).to_contain_text("91 percent")
        self.btn("回到原文").first.click()
        expect(self.page.locator(".pm-highlight")).to_contain_text("Marigold")
        self.check("isolated preview imports the sample, parses figures and links local evidence")
        self.page.get_by_test_id("stMain").get_by_role("button", name=re.compile("工作台")).click()
        self.btn("导入示例论文").click()
        expect(self.page.locator(".pm-heading h1")).to_have_text(["PaperMate 示例论文.pdf"])
        self.wait_db("SELECT count(*) FROM papers", [(1,)])
        self.check("reopening the sample reuses the same paper")


def browser_options(description: str, folder: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    if folder == "ui":
        parser.add_argument(
            "--preview",
            action="store_true",
            help="check the temporary offline preview instead of the full sequence",
        )
    parser.add_argument("--browser", choices=("chromium", "msedge", "chrome"), default="chromium")
    parser.add_argument("--no-screenshots", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / ".verify" / folder)
    return parser.parse_args()


def run_browser(args: argparse.Namespace, env: dict[str, str], walkthrough_type: type[Walkthrough]) -> None:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "browser": args.browser, "source_sha256": build_fingerprint()}
    proof = output / "report.json"
    proof.write_text(json.dumps(report), encoding="utf-8")
    db = Path(env["DATA_DIR"]) / "papermate.db"
    try:
        with (
            (output / "server.log").open("w", encoding="utf-8") as log,
            local_app(0, env=env, output=log, poll_interval=0.5) as app,
            sync_playwright() as engine,
        ):
            channel = None if args.browser == "chromium" else args.browser
            browser = engine.chromium.launch(channel=channel, headless=True)
            page = browser.new_page(viewport={"width": SIZES[0][0], "height": SIZES[0][1]}, locale="zh-CN")

            page.route("**/*", local_only)
            walkthrough = walkthrough_type(page, app, output, db, not args.no_screenshots)
            report.update(
                url=app.url,
                web_pid=app.web.pid,
                worker_pid=app.worker.pid,
                checks=walkthrough.events,
                screenshots=walkthrough.files,
            )
            try:
                walkthrough.run()
                subprocess.run(
                    [sys.executable, "scripts/worker_health.py"], cwd=ROOT, env=env, check=True, timeout=15
                )
                assert report["source_sha256"] == build_fingerprint(), "Files changed during the run"
            except BaseException:
                page.screenshot(path=output / "failure.png", mask=[page.locator('input[type="password"]')])
                (output / "failure.txt").write_text(
                    page.locator("body").inner_text()[:5000], encoding="utf-8"
                )
                raise
            finally:
                browser.close()
        assert not healthy(app.port) and app.worker.poll() == 0
        assert walkthrough.rows("SELECT count(*) FROM worker_presence") == [(0,)]
    except BaseException:
        report["status"] = "failed"
        proof.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"UI check failed. Inspect {output}", flush=True)
        raise
    report.update(status="passed", cleanup=True)
    proof.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"UI and worker verification passed. Proof: {proof}")


def main() -> None:
    args = browser_options(__doc__, "ui")
    with tempfile.TemporaryDirectory(prefix="papermate-browser-") as tmp:
        if args.preview:
            run_browser(args, preview_env(Path(tmp)), PreviewWalkthrough)
        else:
            run_browser(args, isolated_env(Path(tmp)), Walkthrough)


if __name__ == "__main__":
    main()
