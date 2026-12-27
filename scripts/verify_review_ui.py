"""Rehearse private cross-paper research and offline export in a fresh loopback workspace."""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path

import pymupdf
from playwright.sync_api import expect
from test_support import sample_pdf
from verify_model_ui import run_fixture
from verify_ui import Walkthrough, browser_options

from src.example_paper import ExampleStudy

TERMS = "Marigold | recall"
TITLE = "短论文检索方法对照"
QUESTION = "不同实验能否直接比较召回率？"
NOTE = "两组都报告了召回率 [片段1] [片段2]，核对测试集是否有重叠。"


class ReviewWalkthrough(Walkthrough):
    def import_samples(self):
        titles = [
            "检索与评估",
            "短论文评估",
            "实验复现",
            "相关性与召回率",
            "读者核查时间",
            "方法与指标",
            "小样本实验",
            "基线结果",
        ]
        files = [
            {
                "name": f"{name}.pdf",
                "mimeType": "application/pdf",
                "buffer": sample_pdf(
                    f"Reading study {i + 1}",
                    study=ExampleStudy(
                        articles=36 + 6 * i, questions=90 + 10 * i, recall=84 + i, seconds=19 - i
                    ),
                ),
            }
            for i, name in enumerate(titles)
        ]
        self.uploaded = {entry["name"]: entry["buffer"] for entry in files}
        self.page.locator('input[type="file"]').set_input_files(files)
        self.wait_db("SELECT count(*) FROM papers WHERE index_status='partial'", [(8,)], 45)
        self.nav("论文库")
        expect(self.page.locator(".pm-line strong")).to_have_count(8)
        self.label("搜索论文").fill("小样本")
        self.label("搜索论文").press("Enter")
        expect(self.page.locator(".pm-line strong")).to_have_text(["小样本实验.pdf"])
        self.btn("打开").first.click()
        expect(self.page.locator(".pm-heading h1")).to_have_text(["小样本实验.pdf"])
        self.btn("返回论文库").click()
        expect(self.label("搜索论文")).to_have_value("小样本")
        expect(self.page.locator(".pm-line strong")).to_have_text(["小样本实验.pdf"])
        self.btn("清除筛选").click()
        expect(self.page.locator(".pm-line strong")).to_have_count(8)
        self.check("filtered library survives a reader round trip and resets on request")

    def search(self):
        self.page.get_by_text("跨篇检索", exact=True).click()
        self.label("跨篇关键词").fill(TERMS)
        self.btn("检索原文").click()
        expect(self.page.get_by_text("8 篇论文 · 8 个片段", exact=True)).to_be_visible()
        marks = self.page.locator(".pm-passage mark")
        expect(marks).to_have_count(12)
        assert marks.first.inner_text() == "Marigold"
        self.capture("passages")
        self.btn("保存检索").first.click()
        self.label("检索名称").fill("基准测试")
        self.btn("保存检索条件").click()
        self.wait_db("SELECT name FROM saved_searches", [("基准测试",)])
        expect(self.btn("已保存的检索")).to_be_visible()
        self.btn("清空条件").click()
        expect(self.label("跨篇关键词")).to_have_value("")
        expect(self.page.locator(".pm-passage")).to_have_count(0)
        self.btn("已保存的检索").click()
        self.btn("载入检索").click()
        expect(self.label("跨篇关键词")).to_have_value(TERMS)
        expect(self.page.locator(".pm-passage")).to_have_count(6)
        self.check("saved project query re-runs against eight PDFs with literal two-term highlights")

        self.btn("摘录并对照").first.click()
        expect(self.btn("查看对照（1）")).to_be_visible()
        self.btn("下一页").click()
        expect(self.page.locator(".pm-passage")).to_have_count(2)
        result = self.page.locator(".pm-passage h3").first.inner_text()
        self.btn("定位原文").first.click()
        expect(self.page.locator(".pm-article .pm-highlight")).to_contain_text("Marigold")
        self.btn("返回检索结果").click()
        expect(self.label("跨篇关键词")).to_have_value(TERMS)
        expect(self.page.locator(".pm-passage")).to_have_count(2)
        expect(self.page.locator(".pm-passage h3").first).to_have_text(result)
        self.btn("摘录并对照").first.click()
        self.btn("查看对照（2）").click()
        expect(self.page.locator(".st-key-pm_compare .pm-journal")).to_have_count(2)
        self.wait_db("SELECT count(DISTINCT paper_id) FROM reading_excerpts", [(2,)])
        self.check("a source jump retains the search page and excerpts from two distinct papers")

    def review(self):
        self.btn("保存为专题").click()
        self.label("专题名称").fill(TITLE)
        self.label("研究问题").fill(QUESTION)
        self.btn("创建专题").click()
        expect(self.page.locator(".pm-topic h2")).to_have_text(TITLE)
        expect(self.page.locator(".pm-source-entry")).to_have_count(2)
        self.wait_db("SELECT number FROM topic_sources ORDER BY number", [(1,), (2,)])
        self.btn("编辑专题").click()
        self.label("专题笔记").fill(NOTE)
        self.btn("保存专题").click()
        expect(self.page.locator(".pm-topic-notes")).to_have_text(NOTE)
        self.page.get_by_text("生成跨篇对照", exact=True).click()
        self.btn("发送所选原文并生成").click()
        self.wait_db("SELECT revision,length(synthesis)>0 FROM research_topics", [(3, 1)], 40)
        expect(self.page.locator(".pm-answer")).to_contain_text("Marigold")
        self.check(
            "optional loopback comparison uses anonymous numbered evidence and preserves private notes"
        )
        self.capture("topic")
        self.btn("查看 PDF").first.click()
        expect(self.page.get_by_text("第 2 页", exact=True).first).to_be_visible()
        self.annotate_pdf()
        self.btn("返回专题").click()
        expect(self.page.locator(".pm-topic h2")).to_have_text(TITLE)
        self.check("topic evidence opens the original PDF and returns to the same research question")
        self.btn("导出专题").click()
        with self.page.expect_download() as table:
            self.btn("原文依据 CSV").click()
        assert table.value.suggested_filename == "原文依据.csv"
        raw = table.value.path().read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8-sig")
        records = list(csv.reader(io.StringIO(text, newline="")))
        assert len(records) == 3 and [r[1] for r in records[1:]] == ["论文 1", "论文 2"]
        assert all("Marigold" in row[4] for row in records[1:])
        assert not any(secret in text for secret in (TITLE, QUESTION, NOTE, ".pdf", "我的批注"))
        self.check("evidence-only CSV keeps numbers and literal text and omits private fields")
        self.page.get_by_role("tab", name="完整专题", exact=True).click()
        with self.page.expect_download() as html:
            self.btn("离线阅读与打印").click()
        with self.page.expect_download() as md:
            self.btn("Markdown 文件").click()
        self.page.keyboard.press("Escape")
        report = html.value.path().read_text(encoding="utf-8")
        plain = md.value.path().read_text(encoding="utf-8")
        assert "Marigold" in plain and TITLE in plain and "模型对照" in plain
        assert 'href="#source-1"' in report and "source-2" in report and "<script" not in report
        offline = self.page.context.browser.new_page()
        outgoing = []
        offline.route("**/*", lambda r: (outgoing.append(r.request.url), r.abort()))
        try:
            offline.set_content(report)
            expect(offline.locator("blockquote")).to_have_count(2)
            expect(offline.locator("h1")).to_have_text(TITLE)
            offline.locator('a[href="#source-2"]').first.click()
            expect(offline.locator("article:target")).to_have_id("source-2")
            for width in (320, 390, 1024, 1440):
                offline.set_viewport_size({"width": width, "height": 840})
                assert offline.evaluate("document.documentElement.scrollWidth<=innerWidth")
            offline.emulate_media(media="print")
            pdf = offline.pdf(format="A4", print_background=True)
            assert pdf.startswith(b"%PDF")
            assert not outgoing
            if self.screenshots:
                (self.output / "evidence.csv").write_bytes(raw)
                (self.output / "topic-print.pdf").write_bytes(pdf)
                (self.output / "topic.html").write_text(report, encoding="utf-8")
                (self.output / "topic.md").write_text(plain, encoding="utf-8")
        finally:
            offline.close()
        self.check("offline HTML reference links, responsive widths, print to PDF and Markdown download")

    def annotate_pdf(self):
        self.btn("缩放").first.click()
        self.page.get_by_text("200%", exact=True).click()
        zoom = self.page.locator(".st-key-pm_zoom_200 [data-testid=stImage]")
        expect(zoom).to_be_visible()
        self.page.keyboard.press("Escape")
        self.page.wait_for_function(
            """() => document.querySelector('.st-key-pm_zoom_200 img')?.naturalWidth>1000"""
        )
        for width in (390, 1440):
            self.page.set_viewport_size({"width": width, "height": 860})
            self.page.wait_for_timeout(250)
            metrics = zoom.evaluate(
                """e => [e.clientWidth,e.scrollWidth,e.querySelector('img').width,document.querySelector('[data-testid=stMain]').scrollWidth-document.querySelector('[data-testid=stMain]').clientWidth]"""
            )
            assert metrics[1] > metrics[0] * 1.8 and metrics[3] < 3, metrics
        self.page.set_viewport_size({"width": 1440, "height": 920})
        self.btn("缩放").first.click()
        self.page.get_by_text("适宽", exact=True).click()
        expect(self.page.locator(".st-key-pm_zoom_100 img")).to_be_visible()
        self.page.keyboard.press("Escape")
        self.check("PDF magnification doubles the page within a local scroll region on mobile and desktop")
        controls = self.page.locator(".st-key-pm_pdf_controls")
        controls.get_by_role("button", name=re.compile("批注")).click()
        self.btn("写本页批注").click()
        self.label("高亮原句（可选）").fill("Marigold")
        self.label("页边批注").fill("比较不同测试集的规模")
        self.btn("保存页边批注").click()
        expect(self.page.locator(".pm-page-comment")).to_contain_text("比较不同测试集的规模")
        self.wait_db(
            "SELECT page_num,phrase,note FROM pdf_annotations", [(2, "Marigold", "比较不同测试集的规模")]
        )
        controls.get_by_role("button", name=re.compile("批注 1")).click()
        with self.page.expect_download() as annotated:
            self.btn("下载批注版 PDF").click()
        self.page.keyboard.press("Escape")
        content = annotated.value.path().read_bytes()
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            page = doc[1]
            assert page.first_annot.info["content"] == "比较不同测试集的规模"
        with self.page.expect_download() as original:
            self.btn("PDF 原件").first.click()
        with pymupdf.open(stream=original.value.path().read_bytes(), filetype="pdf") as doc:
            page = doc[1]
            assert page.first_annot is None
        if self.screenshots:
            (self.output / "original.pdf").write_bytes(original.value.path().read_bytes())
            (self.output / "commented.pdf").write_bytes(content)
        self.check("personal PDF highlight exports as a real annotation while the original remains clean")

    def collect_personal_pack(self):
        self.nav("账户与设置")
        self.page.get_by_text("导出我的研究资料", exact=True).click()
        expect(self.btn("下载个人资料")).to_be_visible()
        self.capture("personal")
        with self.page.expect_download() as download:
            self.btn("下载个人资料").click()
        raw = download.value.path().read_bytes()
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            assert not archive.testzip() and set(archive.namelist()) == {"index.html", "research.json"}
            data = json.loads(archive.read("research.json"))
            html = archive.read("index.html").decode()
        assert data["topics"][0]["notes"] == NOTE and "Marigold" in data["topics"][0]["synthesis"]
        assert data["searches"][0]["text"] == TERMS and len(data["papers"]) == 2
        assert "核对测试集规模与样本来源" in html
        offline = self.page.context.browser.new_page()
        outgoing = []
        offline.route("**/*", lambda r: (outgoing.append(r.request.url), r.abort()))
        try:
            offline.set_content(html)
            offline.locator('a[href="#topic-1"]').first.click()
            expect(offline.locator("section:target h2")).to_have_text(TITLE)
            offline.locator("section:target a").first.click()
            expect(offline.locator("article:target blockquote")).to_contain_text("Marigold")
            for width in (320, 390, 1024, 1440):
                offline.set_viewport_size({"width": width, "height": 840})
                assert offline.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not outgoing
        finally:
            offline.close()
        if self.screenshots:
            (self.output / "personal.zip").write_bytes(raw)
            (self.output / "personal.html").write_text(html, encoding="utf-8")
        self.page.get_by_text("专题、摘录与检索条件", exact=True).click()
        expect(self.page.get_by_text(re.compile("专题 1 · 摘录 2"))).to_have_count(0)
        with self.page.expect_download() as filtered:
            self.btn("下载个人资料").click()
        with zipfile.ZipFile(filtered.value.path()) as archive:
            subset = json.loads(archive.read("research.json"))
            assert (
                not subset["topics"]
                and not subset["searches"]
                and NOTE not in archive.read("index.html").decode()
            )
            assert "research" not in subset["included"]
        self.check(
            "personal ZIP preserves selected evidence, links and PDF notes offline and respects category changes"
        )
        self.nav("研究笔记")

    def reopen(self):
        self.nav("退出登录")
        self.label("用户名").fill(self.username)
        self.label("密码").fill(self.password)
        self.btn("登录 PaperMate").click()
        expect(self.page.locator(".pm-heading h1")).to_have_text(["论文工作台"])
        self.nav("研究笔记")
        self.tab("PDF 批注")
        self.label("搜索 PDF 批注").fill("测试集")
        self.label("搜索 PDF 批注").press("Enter")
        expect(self.page.locator(".pm-page-comment mark")).to_have_text("Marigold")
        self.btn("打开批注页").click()
        expect(self.page.get_by_text("第 2 页", exact=True).first).to_be_visible()
        self.btn("返回研究笔记").click()
        expect(self.label("搜索 PDF 批注")).to_have_value("测试集")
        self.btn("编辑批注").click()
        self.label("页边批注").fill("核对测试集规模与样本来源")
        self.btn("保存页边批注").click()
        expect(self.page.locator(".pm-page-comment")).to_contain_text("核对测试集规模与样本来源")
        self.capture("margins")
        self.check("searchable PDF notes persist across sign-in and return from their original page")
        self.collect_personal_pack()
        self.tab("研究专题")
        expect(self.page.locator(".pm-topic-notes")).to_have_text(NOTE)
        expect(self.page.locator(".pm-answer")).to_contain_text("Marigold")
        self.btn("移出专题").first.click()
        self.btn("确认移出").click()
        self.wait_db("SELECT number FROM topic_sources", [(2,)])
        expect(self.page.locator(".pm-answer")).to_have_count(0)
        expect(self.page.locator(".pm-source-entry h2")).to_have_text([re.compile(r"^\[片段2\]")])
        self.check(
            "re-login restores the topic and removing a source preserves numbering and hides old analysis"
        )
        self.btn("添加依据").click()
        self.page.get_by_role("combobox", name="选择原文").click()
        self.page.get_by_role("option", name=re.compile("Marigold")).first.click()
        self.page.keyboard.press("Escape")
        self.btn("加入专题").click()
        self.wait_db("SELECT number FROM topic_sources ORDER BY number", [(2,), (3,)])
        expect(self.page.locator(".pm-source-entry h2")).to_have_text(
            [re.compile(r"^\[片段2\]"), re.compile(r"^\[片段3\]")]
        )
        self.btn("更多操作").click()
        self.btn("删除专题").click()
        self.btn("确认删除专题").click()
        self.wait_db("SELECT count(*) FROM research_topics", [(0,)])
        self.wait_db("SELECT count(*) FROM reading_excerpts", [(2,)])
        self.check("re-adding uses a new number and deleting a topic preserves personal excerpts")

    def recover_original(self):
        # Simulate an absent file only for a byte-identical PDF from this
        # very test run. The test never alters the database or user storage.
        [(location, filename, revision)] = self.rows("""SELECT p.save_path,p.file_name,p.library_revision
            FROM papers p JOIN pdf_annotations n ON n.paper_id=p.paper_id""")
        path = Path(location).resolve()
        folder = (self.db.resolve().parent / "uploads").resolve()
        assert path.parent == folder and not folder.is_symlink() and not Path(location).is_symlink()
        original = self.uploaded[filename]
        assert path.read_bytes() == original
        misplaced = path.with_suffix(".missing")
        assert not misplaced.exists()
        path.rename(misplaced)
        self.tab("PDF 批注")
        self.btn("打开批注页").click()
        expect(self.page.get_by_text(re.compile("找不到 PDF 原件"))).to_be_visible()
        picker = self.page.locator('input[type="file"]')

        def attempt(name, data):
            picker.set_input_files({"name": name, "buffer": data, "mimeType": "application/pdf"})
            expect(self.page.get_by_text(name, exact=True)).to_be_visible()
            self.btn("核验并补回原件").click()

        attempt("altered.pdf", original[:-1] + bytes([original[-1] ^ 1]))
        expect(self.page.locator(".pm-error")).to_contain_text("与最初上传的 PDF 不一致")
        attempt("verified.pdf", original)
        self.wait_db(
            """SELECT p.library_revision FROM papers p JOIN pdf_annotations n
            ON n.paper_id=p.paper_id""",
            [(revision + 1,)],
        )
        expect(self.page.locator(".pm-page-comment")).to_contain_text("核对测试集规模与样本来源")
        with self.page.expect_download() as doc:
            self.btn("PDF 原件").first.click()
        assert doc.value.path().read_bytes() == misplaced.read_bytes() == original
        self.wait_db("SELECT count(*) FROM reading_excerpts", [(2,)])
        self.check(
            "the original repair form rejects different bytes and restores the exact PDF with its annotations and excerpts"
        )

    def run(self):
        self.capture_start = self.screenshots
        self.screenshots = False
        self.register()
        self.screenshots = self.capture_start
        self.import_samples()
        self.search()
        self.review()
        self.reopen()
        self.recover_original()


if __name__ == "__main__":
    run_fixture(browser_options(__doc__, "review-ui"), ReviewWalkthrough)
