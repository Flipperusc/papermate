"""Drive model features against a disposable loopback fixture. No cloud keys or real papers."""

from __future__ import annotations

import hmac
import json
import re
import secrets
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

from playwright.sync_api import expect
from test_support import isolated_env, temporary_parent
from verify_ui import Walkthrough, browser_options, run_browser

TITLE = "短论文中的检索与阅读"
QUESTION = "What recall does the Marigold benchmark reach?"
COMMENT = "片段 999 没有对应的原文。"
RESOLUTION = "已对照原文第 2 页核查。"


def reply(prompt: str) -> str:
    if prompt.startswith('{"问题":'):
        data = json.loads(prompt)
        records = data["材料"]
        if (
            len(records) != 2
            or {r["论文"] for r in records} != {1, 2}
            or any(
                set(r) != {"论文", "片段", "页码", "原文"} or r["页码"] != 2 or "Marigold" not in r["原文"]
                for r in records
            )
            or set(data) != {"问题", "材料"}
        ):
            raise ValueError("Unexpected comparison request")
        details = []
        for r in records:
            match = re.search(r"([0-9]+) percent recall on the held-out set of ([0-9]+) questions", r["原文"])
            if not match:
                raise ValueError("Expected a fictional study with sample and recall")
            rate, count = match.groups()
            details.append(f"{count} 道题的召回率为 {rate}% [片段{r['片段']}]")
        return (
            "Marigold 的两次模拟评测中，"
            + "，".join(details)
            + "。测试集规模不同，无法仅凭百分比判定哪种方法更好。"
        )
    if "待翻译内容如下" in prompt:
        text = prompt.split("\n---\n", 1)[1].rsplit("\n---", 1)[0]
        return (
            text.replace("Abstract", "摘要")
            .replace("Results", "结果")
            .replace("The Marigold benchmark reaches 91 percent recall", "Marigold 的召回率为 91%")
        )
    if "生成 Markdown 格式的文献卡片" in prompt and "Marigold" in prompt:
        return f"# 文献卡片\n\n## 论文标题\n{TITLE}\n\n## 研究问题\n如何找到相关证据？\n\n## 实验数据集\nMarigold"
    if "91 percent" in prompt and "片段1" in prompt and QUESTION in prompt:
        return "Marigold 的召回率为 91% [片段1]。还需核查 [片段999]。"
    raise ValueError("Unexpected request to test fixture")


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions" or not hmac.compare_digest(
            self.headers.get("Authorization", ""), self.server.expected_header
        ):
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 1_000_000:
                raise ValueError("invalid size")
            request = json.loads(self.rfile.read(length))
            prompt = request["messages"][-1]["content"]
            content = reply(prompt)
            if "生成 Markdown 格式的文献卡片" in prompt and not self.server.respond.is_set():
                self.server.reached.set()
                if not self.server.respond.wait(75):
                    raise ValueError("Timed out waiting for browser cancellation")
            payload = json.dumps(
                {
                    "id": "fixture",
                    "object": "chat.completion",
                    "created": 1,
                    "model": request["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode()
        except (KeyError, ValueError, IndexError, TypeError):
            self.send_error(422)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class ModelWalkthrough(Walkthrough):
    admin_password: str
    respond: Event
    reached: Event

    def choose(self, label: str, option: str):
        self.page.get_by_test_id("stSelectbox").filter(has_text=label).get_by_role("combobox").click()
        self.page.get_by_role("option", name=option, exact=True).click()

    def ask(self):
        self.tab("问答")
        self.label("向论文提问").fill(QUESTION)
        self.btn("提交问题").click()
        # The first request imports the SDK in a fresh web process. Distinguish
        # generation time from the time needed for the browser to display it.
        self.wait_db("SELECT question FROM qa_logs", [(QUESTION,)], timeout=45)
        expect(self.page.locator(".pm-answer")).to_contain_text("91%")
        expect(self.page.get_by_text(re.compile("回答提到了未提供的片段编号 999"))).to_be_visible()
        self.page.get_by_text(re.compile(r"查看 \d+ 条原文依据")).first.click()
        expect(self.page.locator(".pm-meta").filter(has_text="片段 1 ·").first).to_be_visible()
        expect(self.page.locator(".pm-meta").filter(has_text="片段 999 ·")).to_have_count(0)
        expect(self.page.locator(".pm-ranks").first).to_contain_text("BM25")
        self.page.get_by_text("检索详情", exact=True).click()
        expect(self.page.locator(".pm-method")).to_contain_text("关键词命中")
        self.page.get_by_text("检索详情", exact=True).click()
        self.check("model receives retrieved context and unrecognized citation IDs are flagged")
        self.page.get_by_text("评价这条回答", exact=True).click()
        self.choose("反馈类型", "引用不支持答案")
        self.label("补充说明（可选）").fill(COMMENT)
        self.btn("提交反馈").click()
        expect(self.page.get_by_text("已收到你对这条回答的反馈。", exact=True)).to_be_visible()
        self.wait_db("SELECT question, status FROM bad_cases", [(QUESTION, "open")])
        self.wait_db("SELECT is_negative, comment FROM feedback", [(1, COMMENT)])
        expect(self.page.get_by_text("反馈处理状态 · 待处理", exact=True)).to_be_visible()
        self.check("negative feedback creates a single review case for this answer")

    def translate(self):
        self.btn("翻译为中文").click()
        self.wait_db("SELECT translation_status FROM papers", [("succeeded",)], 40)
        self.page.get_by_text("中文译文", exact=True).first.click(timeout=25_000)
        article = self.page.locator(".pm-article")
        expect(article).to_contain_text("召回率为 91%")
        self.page.get_by_text("双语对照", exact=True).first.click()
        expect(article.locator(".pm-translation").filter(has_text="召回率为 91%").first).to_be_visible()
        expect(article).to_contain_text("91 percent")
        self.btn("下载").first.click()
        with self.page.expect_download() as zh:
            self.btn("中文 Markdown").click()
        with self.page.expect_download() as en:
            self.btn("原文 Markdown").click()
        assert "召回率为 91%" in zh.value.path().read_text(encoding="utf-8")
        assert "91 percent" in en.value.path().read_text(encoding="utf-8")
        self.page.keyboard.press("Escape")
        self.check("queued translation, bilingual reader, translated download and unchanged original")

    def generate(self):
        self.tab("卡片")
        self.btn("根据原文生成卡片").click()
        self.wait_db("SELECT title FROM literature_cards", [(TITLE,)], 30)
        expect(self.btn("查看文献卡片")).to_be_visible(timeout=25_000)
        self.btn("查看文献卡片").click()
        expect(self.page.locator(".pm-heading h1")).to_have_text(["文献卡片库"])
        expect(self.page.get_by_text(TITLE, exact=True).first).to_be_visible()
        self.check("worker saves the generated card in the selected library and opens its detail")

    def task_cancellation(self):
        # Hold a real request open so the queued eval cannot leave its lane.
        # No SQL writes, artificial job states or private application APIs.
        self.nav("论文工作台")
        self.tab("卡片")
        self.respond.clear()
        try:
            self.btn("根据原文生成卡片").click()
            self.wait_db(
                "SELECT status FROM jobs WHERE job_type='card' ORDER BY job_id",
                [("succeeded",), ("running",)],
            )
            assert self.reached.wait(15)
            self.nav("任务中心")
            self.btn("检查当前项目").click()
            self.wait_db("SELECT status FROM jobs WHERE job_type='eval'", [("queued",)])
            self.choose("查看范围", "当前项目")
            self.choose("任务类型", "项目检查")
            expect(self.page.locator(".pm-progress")).to_contain_text("1 个")
            self.btn("取消等待任务").click()
            dialog = self.page.get_by_role("dialog")
            expect(dialog).to_contain_text("将取消 1 个等待任务")
            expect(dialog).to_contain_text("项目检查 1")
            self.btn("确认取消等待任务").click()
            self.wait_db("SELECT status FROM jobs WHERE job_type='eval'", [("canceled",)])
            expect(self.page.locator(".pm-progress")).not_to_contain_text("1 个")
            self.btn("重试任务").click()
            self.wait_db("SELECT status FROM jobs WHERE job_type='eval'", [("queued",)])
            self.choose("任务类型", "文献卡片")
            expect(self.page.get_by_text(re.compile("文献卡片 · ")).first).to_be_visible()
            expect(self.btn("取消任务")).to_have_count(1)
            self.btn("取消任务").click()
            expect(dialog).to_contain_text("迟到的结果")
            self.btn("确认取消任务").click()
            self.wait_db(
                "SELECT status FROM jobs WHERE job_type='card' ORDER BY job_id",
                [("succeeded",), ("canceled",)],
            )
        finally:
            self.respond.set()
        self.wait_db("SELECT status FROM jobs WHERE job_type='eval'", [("succeeded",)], 25)
        self.wait_db("SELECT title FROM literature_cards", [(TITLE,)])
        self.check(
            "a scoped queue preview cancels only waiting tasks and retry succeeds after a running card is cancelled"
        )

    def review(self):
        self.nav("反馈记录")
        expect(self.page.get_by_text(COMMENT, exact=True)).to_have_count(0)
        self.label("反馈管理密码").fill("invalid test entry")
        self.btn("查看反馈").click()
        expect(self.page.get_by_text("管理密码不正确。", exact=True)).to_be_visible()
        self.wait_db("SELECT review_failures FROM users", [(1,)])
        expect(self.page.get_by_text(COMMENT, exact=True)).to_have_count(0)
        self.label("反馈管理密码").fill(self.admin_password)
        self.btn("查看反馈").click()
        expect(self.page.get_by_text(COMMENT, exact=True)).to_be_visible()
        self.wait_db("SELECT review_failures FROM users", [(0,)])
        self.check("review rejects an incorrect password and clears the failure counter after sign-in")
        self.page.get_by_text("核对当时的原文依据", exact=True).click()
        expect(self.page.locator(".pm-method")).to_contain_text("关键词检索")
        expect(self.page.locator(".pm-excerpt").filter(has_text="Marigold").first).to_be_visible()
        expect(self.page.locator(".pm-ranks").first).to_contain_text("BM25")
        self.check("submitted feedback preserves the original source, scores and search method")
        self.choose("更新状态", "已解决")
        self.label("处理结果").fill(RESOLUTION)
        self.btn("保存处理结果").click()
        self.wait_db("SELECT status, solution FROM bad_cases", [("resolved", RESOLUTION)])
        self.choose("处理状态", "已解决")
        self.label("搜索处理记录").fill("999")
        self.label("搜索处理记录").press("Enter")
        expect(self.page.get_by_text(COMMENT, exact=True)).to_be_visible()
        self.tab("全部反馈")
        self.label("搜索反馈").fill("marigold")
        self.label("搜索反馈").press("Enter")
        expect(self.page.get_by_text("本页 1 条反馈", exact=True)).to_be_visible()
        self.btn("锁定反馈记录").click()
        expect(self.label("反馈管理密码")).to_be_visible()
        expect(self.page.get_by_text(COMMENT, exact=True)).to_have_count(0)
        self.check("team administrator filters feedback, resolves the case and locks review again")
        self.nav("论文工作台")
        self.tab("问答")
        self.label("搜索问答记录").fill("absent question")
        self.label("搜索问答记录").press("Enter")
        expect(self.page.get_by_text(re.compile("没有匹配的问答"))).to_be_visible()
        self.label("搜索问答记录").fill("marigold")
        self.label("搜索问答记录").press("Enter")
        expect(self.page.get_by_text("反馈处理状态 · 已解决", exact=True)).to_be_visible()
        expect(self.page.get_by_text(RESOLUTION, exact=True)).to_have_count(0)
        expect(self.btn("提交反馈")).to_have_count(0)
        self.check("personal QA search shows the case status and keeps moderator notes private")

    def personal_archive(self):
        self.btn("收藏问答").click()
        expect(self.btn("取消收藏问答")).to_be_visible()
        self.wait_db("SELECT starred FROM qa_logs", [(1,)])
        # Repeating a prompt creates a distinct private answer. Both titles
        # must remain selectable even when the question is identical.
        self.label("向论文提问").fill(QUESTION)
        self.btn("提交问题").click()
        self.wait_db("SELECT COUNT(*) FROM qa_logs", [(2,)], 35)
        expect(self.btn("删除问答")).to_be_visible()
        self.page.get_by_role("combobox", name="查看历史提问").click()
        options = self.page.get_by_role("option").filter(has_text=QUESTION)
        expect(options).to_have_count(2)
        assert len(set(options.all_text_contents())) == 2
        options.last.click()
        expect(self.btn("取消收藏问答")).to_be_visible()
        expect(self.page.get_by_text("反馈处理状态 · 已解决", exact=True)).to_be_visible()
        self.check("a repeated question remains independently selectable and only the original is starred")

        self.nav("研究笔记")
        self.tab("问答")
        expect(self.page.locator(".pm-question")).to_have_count(2)
        self.label("搜索项目问答").fill("91%")
        self.label("搜索项目问答").press("Enter")
        self.page.get_by_text("仅看收藏的问答", exact=True).click()
        expect(self.page.locator(".pm-question")).to_have_count(1)
        self.page.get_by_text("已提交反馈", exact=True).click()
        expect(self.page.get_by_role("checkbox", name="已提交反馈")).to_be_checked()
        expect(self.page.locator(".pm-question")).to_contain_text("已解决")
        self.btn("查看问答").click()
        expect(self.page.locator(".pm-answer")).to_contain_text("Marigold")
        with self.page.expect_download() as doc:
            self.btn("下载问答").click()
        md = doc.value.path().read_text(encoding="utf-8")
        if self.screenshots:
            (self.output / "answer.md").write_text(md, encoding="utf-8")
        for phrase in (QUESTION, "91%", "第 2 页", "91 percent"):
            assert phrase in md, (phrase, md)
        assert RESOLUTION not in md and COMMENT not in md
        self.capture("answer")
        for width in (320, 390, 1440):
            self.page.set_viewport_size({"width": width, "height": 860})
            tab = self.page.get_by_role("tab", name="问答", exact=True)
            expect(tab).to_be_in_viewport(ratio=0.96)
            assert self.page.get_by_test_id("stMain").evaluate("e=>e.scrollWidth-e.clientWidth") < 3
        self.page.get_by_text(re.compile(r"查看 \d+ 条原文依据")).first.click()
        self.btn("PDF 第 2 页").first.click()
        expect(self.page.get_by_text("第 2 页", exact=True).first).to_be_visible()
        self.btn("返回研究笔记").click()
        expect(self.label("搜索项目问答")).to_have_value("91%")
        expect(self.page.get_by_role("checkbox", name="已提交反馈")).to_be_checked()
        expect(self.page.get_by_role("checkbox", name="仅看收藏的问答")).to_be_checked()
        expect(self.page.locator(".pm-answer")).to_contain_text("91%")
        self.check(
            "filtered project history downloads one answer with sources and returns from the cited PDF page"
        )
        self.btn("移出历史").click()
        expect(self.page.get_by_role("dialog")).to_contain_text("团队反馈仍会保留")
        self.btn("确认从个人历史移除").click()
        self.wait_db("SELECT COUNT(*) FROM qa_logs WHERE history_hidden_at IS NOT NULL AND starred=0", [(1,)])
        expect(self.page.get_by_text("没有符合条件的问答", exact=True)).to_be_visible()
        expect(self.page.get_by_role("dialog")).to_have_count(0)
        expect(self.page.get_by_role("tab", name="问答", exact=True)).to_have_attribute(
            "aria-selected", "true"
        )
        self.btn("清除筛选").click()
        expect(self.label("搜索项目问答")).to_have_value("")
        expect(self.page.locator(".pm-question")).to_have_count(1)
        self.btn("查看问答").click()
        self.btn("删除问答").click()
        self.btn("确认删除问答").click()
        self.wait_db("SELECT count(*) FROM qa_logs", [(1,)])
        expect(self.page.get_by_text("还没有提问记录", exact=True)).to_be_visible()
        self.nav("论文工作台")
        self.tab("笔记")
        with self.page.expect_download() as notes:
            self.btn("导出 Markdown").click()
        assert QUESTION not in notes.value.path().read_text(encoding="utf-8")
        self.nav("反馈记录")
        self.label("反馈管理密码").fill(self.admin_password)
        self.btn("查看反馈").click()
        self.page.get_by_text("核对当时的原文依据", exact=True).click()
        expect(self.page.locator(".pm-excerpt").filter(has_text="Marigold").first).to_be_visible()
        self.check(
            "private deletion and hiding submitted history remove exports without losing team review evidence"
        )

    def run(self):
        capture = self.screenshots
        self.screenshots = False
        self.register()
        self.upload()
        self.ask()
        self.translate()
        self.generate()
        self.task_cancellation()
        self.review()
        self.screenshots = capture
        self.personal_archive()


def run_fixture(args, walkthrough: type[Walkthrough]):
    with (
        tempfile.TemporaryDirectory(prefix="papermate-ai-ui-", dir=temporary_parent()) as tmp,
        ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server,
    ):
        env = isolated_env(Path(tmp), offline=False)
        token = secrets.token_urlsafe(18)
        server.reached = ModelWalkthrough.reached = Event()
        server.respond = ModelWalkthrough.respond = Event()
        server.respond.set()
        server.expected_header = "Bearer " + token
        ModelWalkthrough.admin_password = secrets.token_urlsafe(18)
        env.update(
            DEEPSEEK_API_KEY=token,
            DEEPSEEK_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
            PAPERMATE_ADMIN_PASSWORD=ModelWalkthrough.admin_password,
            EMBEDDING_ENABLED="0",
            TRANSLATION_ENABLED="1",
            RERANK_ENABLED="0",
            VLM_ENABLED="0",
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
        )
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            run_browser(args, env, walkthrough)
        finally:
            server.respond.set()
            server.shutdown()
            thread.join(timeout=3)


if __name__ == "__main__":
    run_fixture(browser_options(__doc__, "model-ui"), ModelWalkthrough)
