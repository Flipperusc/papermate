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
from test_support import isolated_env, sample_pdf, temporary_parent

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
            "requirements.txt",
            "requirements-local.txt",
            "requirements-models.txt",
            "requirements.lock",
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
    files.extend((ROOT / "ui/styles.css", ROOT / "ui/accessibility.html"))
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
        expect(self.page.get_by_test_id("stToastContainer").filter(has_text=re.compile(r"\S"))).to_have_count(
            0
        )
        for width, height in SIZES:
            self.page.set_viewport_size({"width": width, "height": height})
            # Keep a hover tooltip from the last action out of the next screenshot.
            self.page.mouse.move(2, 2)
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
                if section in {"tasks", "library"}:
                    cols = self.page.locator(
                        ".st-key-pm_task_filters [data-testid=stColumn]"
                        if section == "tasks"
                        else ".st-key-pm_library_search [data-testid=stColumn]"
                    )
                    first, second = cols.nth(0).bounding_box(), cols.nth(1).bounding_box()
                    assert abs(first["y"] - second["y"]) < 10 and second["width"] >= 110, (
                        section,
                        first,
                        second,
                    )
            if section == "library":
                selected = self.page.locator(".st-key-pm_library_search").get_by_text("最近更新", exact=True)
                expect(selected).to_be_visible()
                assert selected.evaluate("""el => {
                    const bounds = el.getBoundingClientRect()
                    const text = document.createRange()
                    text.selectNodeContents(el)
                    return text.getBoundingClientRect().width <= bounds.width + 1 &&
                      el.scrollWidth <= el.clientWidth + 1
                }"""), (section, width, "truncated sort order")
            if section == "login":
                logo = self.page.locator(".pm-intro .pm-book").bounding_box()
                header = self.page.get_by_test_id("stHeader").bounding_box()
                assert logo["y"] >= header["y"] + header["height"] + 4, (width, logo, header)
                for css in (".pm-book", ".pm-folio"):
                    assert self.page.locator(css).first.evaluate("e => e.complete && e.naturalWidth > 0")
            if section == "pdf":
                preview = self.page.get_by_test_id("stImage").locator("img").bounding_box()
                assert preview and preview["y"] < height - 60, (width, preview)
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

    def collapse_mobile_sidebar(self) -> None:
        # Streamlit can restore an explicit desktop choice when the same
        # browser signs in at phone width. Dismiss the overlay via its button.
        panel = self.page.get_by_test_id("stSidebarContent")
        expect(panel).to_have_attribute("data-pm-expanded", re.compile(r"^(true|false)$"))
        if panel.get_attribute("data-pm-expanded") == "true":
            self.page.get_by_role("button", name="收起侧栏", exact=True).click()
        expect(panel).to_have_attribute("inert", "")
        expect(self.page.get_by_role("button", name="展开侧栏", exact=True)).to_be_visible()

    def label(self, name: str):
        return self.page.locator("input,textarea").and_(self.page.get_by_label(name, exact=True))

    def tab(self, name: str) -> None:
        # Streamlit can retain the previous page for a frame while the
        # next heading is already visible (e.g. two different 问答 tabs).
        tab = self.page.get_by_role("tab", name=name, exact=True)
        expect(tab).to_have_count(1)
        tab.click()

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

    def keyboard_access(self) -> None:
        expect(self.page.locator("html")).to_have_attribute("lang", "zh-CN")
        skip = self.page.get_by_role("link", name="跳到正文")
        expect(skip).to_have_count(1)
        skip.focus()
        skip.press("Enter")
        expect(self.page.locator(".pm-heading h1")).to_be_focused()
        upload = self.page.get_by_test_id("stFileUploaderDropzone")
        expect(upload.locator("input[type=file]")).to_have_attribute("aria-label", "选择 PDF，选中后自动导入")
        expect(upload.locator("button")).to_have_accessible_name("选择 PDF，选中后自动导入")
        expect(upload.locator("button p")).to_have_text("选择 PDF")
        nav = self.page.get_by_role("navigation", name="项目导航")
        expect(nav.locator('[aria-current="page"]')).to_have_count(1)
        self.page.set_viewport_size({"width": 390, "height": 844})
        expand = self.page.get_by_role("button", name="展开侧栏")
        collapse = self.page.get_by_role("button", name="收起侧栏")
        expect(expand).to_be_visible()
        panel = self.page.get_by_test_id("stSidebarContent")
        expect(panel).to_have_attribute("inert", "")
        expand.focus()
        expand.press("Enter")
        expect(collapse).to_be_focused()
        expect(collapse).to_have_attribute("aria-expanded", "true")
        self.page.keyboard.press("Space")
        expect(expand).to_be_focused()
        expect(expand).to_have_attribute("aria-expanded", "false")
        self.page.keyboard.press("Tab")
        assert not panel.evaluate("el => el.contains(document.activeElement)")
        self.page.set_viewport_size({"width": 1440, "height": 920})
        self.check("keyboard users can skip navigation, open and close the mobile sidebar and return focus")

    def starter_pdf(self) -> bytes:
        import pymupdf

        spread = self.page.locator(".pm-sample-spread")
        expect(spread).to_be_visible()
        assert spread.evaluate("img => img.complete && img.naturalWidth > 0")
        with self.page.expect_download() as downloaded:
            self.btn("下载示例 PDF").click()
        data = downloaded.value.path().read_bytes()
        assert downloaded.value.suggested_filename == "PaperMate 示例论文.pdf"
        assert data == sample_pdf(illustrated=True)
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            assert len(pdf) == 2 and "Marigold" in pdf[-1].get_text() and "91 percent" in pdf[-1].get_text()
        self.wait_db("SELECT count(*) FROM papers", [(0,)])
        if self.screenshots:
            (self.output / "sample.pdf").write_bytes(data)
        self.check("a two-page practice PDF downloads without adding papers")
        return data

    def upload(self, data: bytes | None = None) -> None:
        file = {"name": PAPER, "mimeType": "application/pdf", "buffer": data or sample_pdf(illustrated=True)}
        if data is not None:
            # Verify the keyboard-accessible native control really opens a chooser.
            with self.page.expect_file_chooser() as chooser:
                self.page.get_by_test_id("stFileUploaderDropzone").locator("button").press("Enter")
            assert chooser.value.is_multiple()
            chooser.value.set_files(file)
            self.check("the visible upload button accepts keyboard input and opens a multi-file chooser")
        else:
            self.page.locator('input[type="file"]').set_input_files(file)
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
        toc = self.page.get_by_test_id("stPopoverButton").filter(has_text="目录").first
        expect(toc).to_have_attribute("aria-expanded", "false")
        toc.press("Enter")
        expect(toc).to_have_attribute("aria-expanded", "true")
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
        self.btn("保存摘录").first.click()
        self.wait_db("SELECT count(*) FROM reading_excerpts", [(1,)])
        self.btn("摘到笔记").first.click()
        expect(self.label("我的笔记")).to_have_value(re.compile("第.+页"))
        self.wait_db("SELECT notes FROM reading_state", [("",)])
        self.wait_db("SELECT count(*) FROM reading_drafts WHERE notes LIKE '%页%'", [(1,)])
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
        self.label("PDF 原文词句").fill("Introduction")
        self.btn("查找页码").click()
        expect(self.page.locator(".pm-pdf-query")).to_contain_text("匹配 1 页")
        expect(self.page.get_by_text("第 1 页", exact=True)).to_be_visible()
        self.capture("pdf")
        self.page.get_by_text("本页文字", exact=True).click()
        expect(self.page.get_by_test_id("stCode")).to_contain_text("Introduction")
        self.page.get_by_text("本页文字", exact=True).click()
        img = self.page.get_by_test_id("stImage").locator("img")
        self.btn("旋转").first.click()
        self.page.wait_for_function(
            """() => {
          const img = document.querySelector('[data-testid="stImage"] img');
          return img && img.naturalWidth>img.naturalHeight && img.naturalHeight>0;
        }""",
            timeout=10000,
        )
        expect(img).to_be_visible()
        self.btn("清除查找").click()
        expect(self.page.locator(".pm-pdf-query")).to_have_count(0)
        expect(self.label("PDF 原文词句")).to_have_value("")
        self.check(
            "PDF text search highlights the matching original page, supports copying and rotates the preview"
        )

        self.label("查找原文").fill("Marigold")
        self.btn("查找片段").click()
        expect(self.page.locator(".pm-excerpt").first).to_contain_text("Marigold")
        self.btn("保存摘录").first.click()
        self.wait_db("SELECT count(*) FROM reading_excerpts", [(2,)])
        self.btn("PDF 第 2 页").first.click()
        expect(self.page.get_by_text("第 2 页", exact=True)).to_be_visible()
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
        expect(self.page.get_by_role("option").filter(has_text=LABEL)).to_be_visible()
        tags.press("Enter")
        expect(self.page.get_by_test_id("stMultiSelect")).to_contain_text(LABEL)
        self.label("我的笔记").fill(NOTE)
        self.label("我的笔记").blur()
        self.btn("保存笔记").click()
        self.wait_db("SELECT notes,stage FROM reading_state", [(NOTE, "reading")])
        self.wait_db("SELECT label FROM reading_tags", [(LABEL,)])
        expect(self.page.get_by_text("笔记已保存。", exact=True)).to_be_visible()
        self.wait_db("SELECT count(*) FROM reading_drafts", [(0,)])
        expect(self.page.get_by_text("已保存第 1 版", exact=False)).to_be_visible()
        changed = NOTE + " 未发布草稿"
        self.label("我的笔记").fill(changed)
        self.label("我的笔记").blur()
        self.wait_db("SELECT notes FROM reading_drafts", [(changed,)])
        expect(self.page.get_by_text("已暂存为个人草稿", exact=False)).to_be_visible()
        expect(self.btn("导出 Markdown")).to_have_count(1)
        with self.page.expect_download() as download:
            self.btn("导出 Markdown").click()
        notebook = download.value.path().read_text(encoding="utf-8")
        assert NOTE in notebook and LABEL in notebook and "未发布草稿" not in notebook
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
        self.btn("编辑卡片").click()
        self.page.get_by_role("combobox", name="出版类型").click()
        self.page.get_by_role("option", name="期刊论文", exact=True).click()
        self.label("期刊或会议论文集").fill("示例研究学刊")
        self.label("卷").fill("18")
        self.label("期").fill("2")
        self.label("页码或文章编号").fill("17–23")
        self.label("DOI").fill("https://doi.org/10.1234/Example_Test")
        self.btn("保存修改").click()
        self.wait_db("SELECT revision,doi FROM literature_cards", [(2, "10.1234/Example_Test")])
        expect(self.page.locator(".pm-card-detail")).to_contain_text("示例研究学刊")
        self.label("搜索卡片").fill("example_test")
        self.label("搜索卡片").press("Enter")
        expect(self.page.locator(".pm-card-detail")).to_contain_text("10.1234/Example_Test")
        self.check("card editing keeps a reviewed DOI and searchable publication fields")
        self.capture("cards")
        for kind, extension, marker in (
            ("BibTeX", "bib", "@article{PaperMate"),
            ("RIS", "ris", "TY  - JOUR"),
            ("CSV", "csv", "论文标题,作者,年份"),
            ("CSV（含出版信息）", "csv", "页码或文章编号,DOI"),
        ):
            self.page.get_by_role("combobox", name="导出格式").click()
            self.page.get_by_role("option", name=kind, exact=True).click()
            with self.page.expect_download() as exported:
                self.btn(f"导出筛选结果 · {kind}").click()
            assert exported.value.suggested_filename.endswith(f".{extension}")
            data = exported.value.path().read_text(encoding="utf-8-sig")
            assert marker in data and TITLE in data and "Lin" in data and "2026" in data
            if kind != "CSV":
                assert "10.1234/Example_Test" in data and "示例研究学刊" in data
            else:
                assert "10.1234" not in data
        self.check("BibTeX, RIS and both CSV downloads retain exactly the expected publication fields")

    def research(self) -> None:
        self.nav("研究笔记")
        expect(self.page.locator(".pm-journal")).to_contain_text(NOTE)
        self.label("搜索笔记").fill(LABEL)
        self.label("搜索笔记").press("Enter")
        expect(self.page.locator(".pm-query")).to_contain_text(LABEL)
        expect(self.page.locator(".pm-journal")).to_contain_text("1 份草稿")
        self.capture("journal")
        with self.page.expect_download() as download:
            self.btn("导出筛选后的笔记").click()
        content = download.value.path().read_text(encoding="utf-8")
        assert NOTE in content and LABEL in content and "未发布草稿" not in content
        self.tab("原文摘录")
        expect(self.page.locator(".pm-journal")).to_have_count(2)
        self.btn("编辑摘录").first.click()
        annotation = "核对实验样本的来源"
        self.label("我的批注").fill(annotation)
        self.btn("保存批注").click()
        self.wait_db("SELECT annotation FROM reading_excerpts WHERE annotation<>''", [(annotation,)])
        expect(self.page.locator(".pm-annotation")).to_have_text(annotation)
        self.btn("加入对照").first.click()
        expect(self.page.locator(".st-key-pm_compare .pm-journal")).to_have_count(1)
        self.label("搜索摘录").fill(annotation)
        self.label("搜索摘录").press("Enter")
        expect(self.page.locator(".pm-query")).to_contain_text(annotation)
        expect(self.page.locator(".pm-journal")).to_have_count(2)
        self.label("搜索摘录").fill("")
        self.label("搜索摘录").press("Enter")
        expect(self.page.locator(".pm-query")).to_have_count(0)
        expect(self.page.locator(".pm-journal")).to_have_count(3)
        self.page.get_by_text("加入对照", exact=True).click()
        expect(self.page.locator(".st-key-pm_compare .pm-journal")).to_have_count(2)
        self.capture("research")
        with self.page.expect_download() as comparison:
            self.btn("导出对照").click()
        result = comparison.value.path().read_text(encoding="utf-8")
        assert (
            result.count("## ") == 2 and annotation in result and "Marigold" in result and "第 1 页" in result
        )
        self.btn("清空对照").click()
        expect(self.page.locator(".st-key-pm_compare")).to_have_count(0)
        self.btn("查看 PDF").last.click()
        expect(self.page.locator(".pm-heading h1")).to_have_text([PAPER])
        expect(self.page.get_by_text("第 1 页", exact=True)).to_be_visible()
        self.wait_db("SELECT pdf_bookmark FROM reading_state", [(2,)])
        self.check(
            "private project-wide notebook, annotation, filtered export, excerpt comparison and PDF jump without changing bookmarks"
        )

    def library(self) -> None:
        self.nav("论文库")
        self.btn("从第 2 页继续").click()
        expect(self.page.locator(".pm-heading h1")).to_have_text([PAPER])
        expect(self.page.get_by_text("第 2 页", exact=True)).to_be_visible()
        expect(self.btn("移除本页书签")).to_be_visible()
        self.check("the library resumes directly at the reader's private bookmark")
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
        timestamp = self.rows("SELECT datetime(created_at,'+8 hours') FROM jobs WHERE job_type='eval'")[0][0]
        expect(self.page.locator(".pm-meta").filter(has_text=timestamp + " UTC+08:00").first).to_be_visible()
        self.check("task creation times follow the browser time zone and include its UTC offset")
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
        update = self.btn("更新密码并退出")
        update.scroll_into_view_if_needed()
        self.label("当前密码").fill(self.password)
        self.password = secrets.token_urlsafe(15)
        self.label("新密码").fill(self.password)
        self.label("确认新密码").fill(self.password)
        update.click()
        self.wait_db("SELECT session_version FROM users", [(2,)], timeout=25)
        expect(self.btn("登录 PaperMate")).to_be_visible(timeout=25_000)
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
        self.btn("草稿与历史版本").click()
        self.btn("载入这份草稿").click()
        expect(self.label("我的笔记")).to_have_value(NOTE + " 未发布草稿")
        self.wait_db("SELECT notes FROM reading_state", [(NOTE,)])
        self.btn("保存笔记").click()
        self.wait_db("SELECT notes FROM reading_history", [(NOTE,)])
        self.wait_db("SELECT count(*) FROM reading_drafts", [(0,)])
        self.btn("草稿与历史版本").click()
        self.btn("载入为新草稿").click()
        expect(self.label("我的笔记")).to_have_value(NOTE)
        self.wait_db("SELECT notes FROM reading_state", [(NOTE + " 未发布草稿",)])
        self.btn("保存笔记").click()
        self.wait_db("SELECT notes, revision FROM reading_state", [(NOTE, 3)])
        self.wait_db("SELECT count(*) FROM reading_history", [(2,)])
        self.check(
            "a personal draft survives sign out, stays out of downloads and restores previous notes as a new revision"
        )
        self.nav("退出登录")
        expect(self.btn("登录 PaperMate")).to_be_visible()
        self.check("change password, re-login, recover annotation, sign out")

    def mobile_and_batch(self) -> None:
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.label("用户名").fill(self.username)
        self.label("密码").fill(self.password)
        self.btn("登录 PaperMate").click()
        expect(self.page.locator(".pm-heading h1")).to_have_text(["论文工作台"])
        self.collapse_mobile_sidebar()
        self.btn("打开").first.click()
        expect(self.page.locator(".pm-article")).to_be_visible()
        self.page.get_by_text("研究工具", exact=True).click()
        expect(self.page.locator(".pm-article")).to_have_count(0)
        self.tab("笔记")
        expect(self.label("我的笔记")).to_have_value(NOTE)
        expect(self.page.get_by_test_id("stMultiSelect")).to_contain_text(LABEL)
        self.capture("notes")
        self.page.set_viewport_size({"width": 390, "height": 844})
        self.page.get_by_text("专注阅读", exact=True).click()
        expect(self.page.locator(".pm-article")).to_be_visible()
        expect(self.page.locator(".st-key-pm_tools")).to_have_count(0)
        self.nav("论文库")
        self.collapse_mobile_sidebar()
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

        def select_report():
            self.page.get_by_text("批量处理", exact=True).click()
            self.page.get_by_role("combobox", name="选择本页论文").click()
            self.page.get_by_role("option", name="Report 05.pdf").click()
            self.page.keyboard.press("Escape")
            self.page.get_by_text("移入回收站", exact=True).click()
            expect(self.btn("确认移入回收站")).to_be_visible()

        select_report()
        self.wait_db("SELECT count(*) FROM live_papers", [(13,)])
        self.page.keyboard.press("Escape")
        expect(self.btn("确认移入回收站")).to_have_count(0)
        self.wait_db("SELECT count(*) FROM live_papers", [(13,)])
        self.page.get_by_text("移入回收站", exact=True).click()
        self.btn("确认移入回收站").click()
        self.wait_db("SELECT count(*) FROM live_papers", [(12,)])
        self.wait_db("SELECT count(*) FROM papers", [(13,)])
        self.page.get_by_text("回收站", exact=True).click()
        expect(self.page.locator(".pm-line strong")).to_have_text(["Report 05.pdf"])
        self.capture("trash")
        self.btn("恢复论文").click()
        self.wait_db("SELECT count(*) FROM live_papers", [(13,)])
        expect(self.page.get_by_text("回收站是空的", exact=True)).to_be_visible()
        self.check(
            "canceling removal keeps all records and restoring a trashed paper returns it to its original project"
        )
        self.page.get_by_text("项目论文", exact=True).click()
        self.label("搜索论文").fill("Report 05")
        self.label("搜索论文").press("Enter")
        expect(self.page.locator(".pm-line strong")).to_have_text(["Report 05.pdf"])
        select_report()
        self.btn("确认移入回收站").click()
        self.wait_db("SELECT count(*) FROM live_papers", [(12,)])
        self.page.get_by_text("回收站", exact=True).click()
        self.page.get_by_text("永久删除", exact=True).click()
        expect(self.btn("确认永久删除")).to_be_disabled()
        self.page.get_by_text("我确认永久删除这篇论文及相关资料", exact=True).click()
        self.btn("确认永久删除").click()
        self.wait_db("SELECT count(*) FROM papers", [(12,)])
        self.wait_db("SELECT count(*) FROM papers WHERE file_name = 'Report 05.pdf'", [(0,)])
        self.check(
            "permanent deletion requires administrator confirmation and removes exactly one test paper"
        )
        self.page.get_by_text("项目论文", exact=True).click()
        expect(self.label("搜索论文")).to_be_visible()

    def filing(self) -> None:
        self.label("搜索论文").fill("Report 06")
        self.label("搜索论文").press("Enter")
        expect(self.page.locator(".pm-line strong")).to_have_text(["Report 06.pdf"])
        self.page.get_by_text("批量处理", exact=True).click()
        self.page.get_by_role("combobox", name="选择本页论文").click()
        self.page.get_by_role("option", name="Report 06.pdf").click()
        self.page.keyboard.press("Escape")
        self.btn("移动到项目").click()
        self.page.get_by_role("combobox", name="目标项目").click()
        self.page.get_by_role("option", name="另一组资料").click()
        self.btn("确认移动").click()
        sql = "SELECT pr.name FROM papers p JOIN projects pr USING(project_id) WHERE p.file_name='Report 06.pdf'"
        self.wait_db(sql, [("另一组资料",)])
        expect(self.page.locator(".st-key-project_id")).to_contain_text("另一组资料")
        expect(self.page.locator(".pm-line strong")).to_have_text(["Report 06.pdf"])
        self.nav("团队管理")
        self.tab("项目与团队")
        self.btn("重命名").first.click()
        expect(self.label("新项目名称")).to_have_value("另一组资料")
        self.label("新项目名称").fill("论文归档")
        self.btn("保存项目名称").click()
        self.wait_db(sql, [("论文归档",)])
        expect(self.page.locator(".st-key-project_id")).to_contain_text("论文归档")
        self.page.get_by_text("最近的论文移动记录", exact=True).click()
        self.btn("移回原项目").first.click()
        self.btn("确认移回").click()
        self.wait_db(sql, [("默认项目",)])
        self.wait_db("SELECT count(*) FROM paper_moves", [(2,)])
        self.page.locator(".st-key-project_id").get_by_role("combobox").click()
        self.page.get_by_role("option", name="默认项目", exact=True).click()
        expect(self.page.locator(".st-key-project_id")).to_contain_text("默认项目")
        self.check(
            "moving an indexed paper, renaming a project and reversing the move retains filing history"
        )

    def set_library_sharing(self, shared: bool) -> None:
        # Page titles render before the card detail. Wait for the actual
        # library state, then follow the checkbox, database and visible result.
        private, team = "仅自己可见", "团队共享"
        expect(self.page.get_by_text(private if shared else team, exact=True)).to_be_visible()
        name = "允许当前团队成员查看整个卡片库"
        label = self.page.get_by_text(name, exact=True)
        if not label.is_visible():
            self.page.get_by_text("管理我的卡片库", exact=True).click()
        toggle = self.page.get_by_role("checkbox", name=name)
        expect(toggle).to_be_checked(checked=not shared)
        label.scroll_into_view_if_needed()
        label.click()
        expect(toggle).to_be_checked(checked=shared)
        save = self.btn("保存卡片库设置")
        save.scroll_into_view_if_needed()
        save.click()
        self.wait_db("SELECT COUNT(*) FROM card_libraries WHERE visibility='team'", [(int(shared),)])
        expect(self.page.get_by_text(team if shared else private, exact=True)).to_be_visible()

    def change_roles(self) -> None:
        for role, code in (("编辑者", "editor"), ("只读成员", "viewer")):
            selector = self.page.get_by_role("combobox", name="调整权限")
            selector.click()
            self.page.get_by_role("option", name=role, exact=True).click()
            save = self.page.get_by_role("button", name="保存", exact=True)
            expect(save).to_be_enabled()
            save.click()
            expect(self.page.get_by_role("dialog")).to_contain_text(f"→ {role}")
            self.btn("确认调整").click()
            self.wait_db("SELECT new_role FROM membership_changes ORDER BY change_id DESC LIMIT 1", [(code,)])
            expect(save).to_be_disabled()
            expect(self.page.get_by_role("dialog")).to_have_count(0)
        self.page.get_by_text("成员变更记录", exact=True).click()
        expect(self.page.locator(".pm-membership h2")).to_have_text(
            ["Iris · 编辑者 → 只读成员", "Iris · 只读成员 → 编辑者", "Iris · 未加入 → 只读成员"]
        )
        self.check("member history records invitations and confirmed role changes in order")
        self.capture("members")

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
            expect(self.label("已有账户的用户名")).not_to_be_visible()
            self.page.get_by_text("添加成员", exact=True).first.click()
            expect(self.label("已有账户的用户名")).to_have_value("")
            self.page.get_by_text("添加成员", exact=True).first.click()
            self.check("a successful invitation closes the form and clears the previous member")
            self.change_roles()
            peer.nav("论文库")
            page.locator(".st-key-team_id").get_by_role("combobox").click()
            page.get_by_role("option", name="Lin 的团队").click()
            expect(page.locator(".pm-account")).to_contain_text("只读成员")
            page.locator(".st-key-project_id").get_by_role("combobox").click()
            page.get_by_role("option", name="默认项目").click()
            expect(page.get_by_text(PAPER, exact=True)).to_be_visible()
            expect(page.get_by_text("批量处理", exact=True)).to_have_count(0)
            expect(peer.btn("团队管理")).to_have_count(0)
            expect(peer.btn("从第 2 页继续")).to_have_count(0)
            peer.label("搜索论文").fill("Retrieval and reading")
            peer.label("搜索论文").press("Enter")
            expect(page.locator(".pm-line strong")).to_have_count(1)
            peer.btn("打开").first.click()
            expect(page.locator(".pm-heading h1")).to_have_text([PAPER])
            page.get_by_text("PDF", exact=True).first.click()
            expect(page.get_by_text("第 1 页", exact=True)).to_be_visible()
            peer.btn("把书签放在此页").click()
            # The bookmark transaction precedes the full workspace refresh.
            # Wait for the visual acknowledgment before clicking a different tab.
            expect(peer.btn("移除本页书签")).to_be_visible()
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
            self.wait_db(
                """SELECT COUNT(*) FROM reading_drafts d WHERE EXISTS (
                     SELECT 1 FROM team_members m WHERE m.user_id=d.user_id AND m.role='viewer')""",
                [(0,)],
            )
            peer.check("a second browser gets read-only access with independent notes and bookmarks")
            peer.nav("研究笔记")
            expect(page.get_by_text("这里收集你在项目里的笔记", exact=True)).to_be_visible()
            peer.tab("原文摘录")
            expect(page.get_by_text("从原文留下第一段摘录", exact=True)).to_be_visible()
            expect(page.locator(".pm-journal")).to_have_count(0)
            peer.check("a viewer cannot read a teammate's private project notebook, drafts or annotations")
            peer.nav("文献卡片库")
            expect(page.get_by_text("当前项目暂无卡片", exact=True)).to_be_visible()
            self.nav("文献卡片库")
            self.set_library_sharing(True)
            peer.nav("文献卡片库")
            expect(page.locator(".pm-card-detail")).to_contain_text("2026")
            expect(peer.btn("删除这张卡片")).to_have_count(0)
            for label in ("下载卡片", "导出筛选结果"):
                with page.expect_download() as exported:
                    peer.btn(label).click()
                assert TITLE in exported.value.path().read_text(encoding="utf-8")
            peer.check("private card is hidden until explicitly shared and view-only exports are authorized")
            self.set_library_sharing(False)
            peer.nav("文献卡片库")
            expect(page.get_by_text("当前项目暂无卡片", exact=True)).to_be_visible()
            expect(page.locator(".pm-card-detail")).to_have_count(0)
            expect(peer.btn("导出筛选结果")).to_have_count(0)
            self.set_library_sharing(True)
            peer.nav("文献卡片库")
            expect(page.locator(".pm-card-detail")).to_contain_text("2026")
            peer.check("withdrawing sharing hides the library and exports until the owner shares it again")
            self.nav("团队管理")
            self.btn("移除").first.click()
            self.btn("确认移除").click()
            self.wait_db("SELECT count(*) FROM team_members WHERE role='viewer'", [(0,)])
            peer.nav("文献卡片库")
            expect(page.get_by_text("当前项目暂无卡片", exact=True)).to_be_visible()
            expect(page.locator(".pm-card-detail")).to_have_count(0)
            expect(page.locator('[data-testid="stSidebar"]')).to_contain_text("Iris 的团队")
            peer.check("revoked member returns to their own scope without shared content")
            self.tab("项目与团队")
            self.btn("修改团队名称").click()
            self.label("新团队名称").fill("论文复现小组")
            self.btn("保存团队名称").click()
            expect(self.page.locator(".pm-heading p")).to_have_text("论文复现小组")
            self.wait_db("SELECT count(*) FROM teams WHERE name='论文复现小组'", [(1,)])
            self.check("the owner can rename their team and retain the selected team")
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
        self.keyboard_access()
        self.upload(self.starter_pdf())
        self.read()
        self.research()
        self.library()
        self.account()
        self.mobile_and_batch()
        self.filing()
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
        self.label("查找原文").fill("91 PeRcEnT")
        self.page.get_by_text("完整短语", exact=True).click()
        self.btn("查找片段").click()
        expect(self.page.locator(".pm-excerpt mark")).to_have_text("91 percent")
        self.check("literal search finds and highlights an exact phrase with original capitalization")
        self.page.get_by_text("完整短语", exact=True).click()
        self.label("查找原文").fill("Marigold")
        self.btn("查找片段").click()
        expect(self.page.locator(".pm-excerpt mark").first).to_have_text("Marigold")
        expect(self.page.locator(".pm-excerpt").first).to_contain_text("91 percent")
        self.btn("保存摘录").first.click()
        self.wait_db("SELECT count(*) FROM reading_excerpts", [(1,)])
        self.btn("PDF 第 2 页").first.click()
        expect(self.page.get_by_text("第 2 页", exact=True)).to_be_visible()
        self.btn("回到原文").first.click()
        expect(self.page.locator(".pm-highlight")).to_contain_text("Marigold")
        self.check("isolated preview imports the sample, parses figures and links local evidence")
        self.page.get_by_text("浏览全部片段", exact=True).click()
        self.page.get_by_role("combobox", name="片段章节").click()
        self.page.get_by_role("option", name=re.compile("Results")).first.click()
        expect(self.page.locator(".pm-excerpt").last).to_contain_text("Marigold")
        self.btn("自选原句并批注").click()
        expect(self.label("要保留的原文")).to_have_value(re.compile("Marigold"))
        self.label("要保留的原文").fill("fabricated quotation")
        self.btn("保存原句").click()
        expect(self.page.get_by_role("dialog")).to_contain_text("已找不到相同原文")
        self.wait_db("SELECT count(*) FROM reading_excerpts", [(1,)])
        self.label("要保留的原文").fill("Marigold")
        self.label("我的批注（选填）").fill("实验名称")
        self.btn("保存原句").click()
        self.wait_db(
            "SELECT quote,annotation,page_num FROM reading_excerpts WHERE annotation!=''",
            [("Marigold", "实验名称", 2)],
        )
        expect(self.page.get_by_role("dialog")).to_have_count(0)
        self.check(
            "a manual quote is checked against the source and saved with the right page and private annotation"
        )
        self.page.get_by_test_id("stMain").get_by_role("button", name=re.compile("工作台")).click()
        self.btn("导入示例论文").click()
        expect(self.page.locator(".pm-heading h1")).to_have_text(["PaperMate 示例论文.pdf"])
        self.wait_db("SELECT count(*) FROM papers", [(1,)])
        self.check("reopening the sample reuses the same paper")
        self.original_without_text()
        self.compare_examples()

    def compare_examples(self):
        self.page.get_by_test_id("stMain").get_by_role("button", name=re.compile("工作台")).click()
        self.btn("对比两篇示例").click()
        expect(self.page.locator(".pm-passage")).to_have_count(2, timeout=40000)
        expect(self.label("跨篇关键词")).to_have_value("Marigold | recall")
        for rate, count in ((91, 120), (84, 180)):
            expect(self.page.locator(".pm-passage").filter(has_text=f"{rate} percent")).to_contain_text(
                f"{count} questions"
            )
        self.wait_db("SELECT count(*) FROM papers WHERE parse_status='succeeded'", [(2,)])
        self.btn("摘录并对照").first.click()
        expect(self.btn("查看对照（1）")).to_be_visible()
        self.btn("摘录并对照").last.click()
        self.btn("查看对照（2）").click()
        expect(self.page.locator(".st-key-pm_compare .pm-journal")).to_have_count(2)
        self.check(
            "offline example pair shares the original sample, opens evidence and compares distinct study sizes"
        )

    def original_without_text(self):
        import pymupdf

        # A two-page scan with visible content but no extractable text.
        with pymupdf.open() as doc:
            for i in (1, 2):
                page = doc.new_page()
                page.draw_rect((50, 70, 450, 140 * i), fill=(0.25, 0.45, 0.35))
                page.draw_circle((150, 410), 50 * i, fill=(0.7, 0.4, 0.25))
            original = doc.tobytes()
        self.page.get_by_test_id("stMain").get_by_role("button", name=re.compile("工作台")).click()
        self.page.locator('input[type="file"]').set_input_files(
            {"name": "Scan.pdf", "mimeType": "application/pdf", "buffer": original}
        )
        self.wait_db("SELECT parse_status FROM papers WHERE file_name='Scan.pdf'", [("failed",)], 40)
        expect(self.btn("重新解析并构建索引")).to_be_visible(timeout=20000)
        expect(self.page.locator("p.pm-error")).to_contain_text("未提取到文字")
        self.wait_db(
            "SELECT last_error_code FROM jobs WHERE job_type='parse' AND status='failed'", [("PDF_NO_TEXT",)]
        )
        self.btn("直接阅读 PDF").click()
        expect(self.label("我的笔记")).to_be_visible()
        expect(self.btn("直接阅读 PDF")).to_have_count(0)
        controls = self.page.locator(".st-key-pm_pdf_controls")

        def toolbar_y() -> float:
            return controls.bounding_box()["y"] - self.page.locator(".pm-heading").bounding_box()["y"]

        first_y = toolbar_y()
        self.btn("下一页").click()
        expect(self.page.get_by_text("第 2 页", exact=True)).to_be_visible()
        expect(controls).to_have_count(1)
        expect(self.btn("把书签放在此页")).to_have_count(1)
        assert abs(toolbar_y() - first_y) < 2
        self.check("the scan toolbar stays in place through the first page turn")
        self.btn("把书签放在此页").click()
        expect(self.btn("移除本页书签")).to_be_visible()
        self.label("我的笔记").fill("第二页的示意图需要核对")
        self.label("我的笔记").blur()
        self.wait_db("SELECT notes FROM reading_drafts", [("第二页的示意图需要核对",)])
        self.btn("保存笔记").click()
        self.wait_db(
            "SELECT notes,pdf_bookmark FROM reading_state JOIN papers USING(paper_id) WHERE file_name='Scan.pdf'",
            [("第二页的示意图需要核对", 2)],
        )
        with self.page.expect_download() as pdf:
            self.btn("下载 PDF 原件").click()
        assert pdf.value.path().read_bytes() == original
        self.check(
            "a PDF without a text layer supports manual reading, private notes, bookmarks and unmodified downloads"
        )
        self.tab("卡片")
        self.label("论文标题").fill("扫描件手工卡片")
        self.btn("保存卡片").click()
        self.wait_db("SELECT title FROM literature_cards", [("扫描件手工卡片",)])
        self.nav("研究笔记")
        self.btn("打开笔记").click()
        expect(self.label("我的笔记")).to_have_value("第二页的示意图需要核对")
        expect(self.btn("移除本页书签")).to_be_visible()
        expect(self.page.get_by_text("第 2 页", exact=True)).to_be_visible()
        self.check("manual cards work and the scan reopens at the bookmarked page from the notebook")
        self.btn("上一页").first.click()
        expect(self.page.get_by_text("第 1 页", exact=True)).to_be_visible()
        self.page.locator(".st-key-pm_pdf_controls").get_by_role("button", name=re.compile("批注")).click()
        self.btn("写本页批注").click()
        self.label("页边批注").fill("扫描件第一页的绿色区块")
        self.btn("保存页边批注").click()
        expect(self.page.locator(".pm-page-comment")).to_contain_text("扫描件第一页")
        self.nav("研究笔记")
        self.tab("PDF 批注")
        self.btn("打开批注页").click()
        expect(self.page.locator(".pm-page-comment")).to_contain_text("扫描件第一页")
        expect(self.page.get_by_text("第 1 页", exact=True)).to_be_visible()
        self.wait_db(
            "SELECT pdf_bookmark FROM reading_state JOIN papers USING(paper_id) WHERE file_name='Scan.pdf'",
            [(2,)],
        )
        self.check("a scanned PDF reopens at the annotated page independently of the manual bookmark")


def browser_options(description: str, folder: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    if folder == "ui":
        parser.add_argument(
            "--preview",
            action="store_true",
            help="check the temporary offline preview instead of the full sequence",
        )
    parser.add_argument(
        "--runtime-python",
        type=Path,
        help="use a separate virtual environment for the app and worker without installing browser tools there",
    )
    parser.add_argument("--browser", choices=("chromium", "msedge", "chrome"), default="chromium")
    parser.add_argument("--no-screenshots", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / ".verify" / folder)
    return parser.parse_args()


def run_browser(args: argparse.Namespace, env: dict[str, str], walkthrough_type: type[Walkthrough]) -> None:
    # Resolving symlinks here would silently replace a POSIX virtualenv
    # launcher with its global Python interpreter.
    runtime_python = str(args.runtime_python.absolute()) if args.runtime_python else sys.executable
    if not Path(runtime_python).is_file():
        raise ValueError("找不到指定的应用运行环境。")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running",
        "browser": args.browser,
        "separate_interpreter": bool(args.runtime_python),
        "source_sha256": build_fingerprint(),
    }
    proof = output / "report.json"
    proof.write_text(json.dumps(report), encoding="utf-8")
    db = Path(env["DATA_DIR"]) / "papermate.db"
    try:
        with (
            (output / "server.log").open("w", encoding="utf-8") as log,
            local_app(0, env=env, output=log, poll_interval=0.5, runtime_python=runtime_python) as app,
            sync_playwright() as engine,
        ):
            channel = None if args.browser == "chromium" else args.browser
            browser = engine.chromium.launch(channel=channel, headless=True)
            page = browser.new_page(
                viewport={"width": SIZES[0][0], "height": SIZES[0][1]},
                locale="zh-CN",
                timezone_id="Asia/Shanghai",
            )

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
                    [runtime_python, "scripts/worker_health.py"], cwd=ROOT, env=env, check=True, timeout=15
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
    with tempfile.TemporaryDirectory(prefix="papermate-browser-", dir=temporary_parent()) as tmp:
        if args.preview:
            run_browser(args, preview_env(Path(tmp)), PreviewWalkthrough)
        else:
            run_browser(args, isolated_env(Path(tmp)), Walkthrough)


if __name__ == "__main__":
    main()
