"""Drive model features against a disposable loopback fixture. No cloud keys or real papers."""

from __future__ import annotations

import hmac
import json
import re
import secrets
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect
from test_support import isolated_env
from verify_ui import Walkthrough, browser_options, run_browser

TITLE = "短论文中的检索与阅读"
QUESTION = "What recall does the Marigold benchmark reach?"
COMMENT = "片段 999 没有对应的原文。"
RESOLUTION = "已对照原文第 2 页核查。"


def reply(prompt: str) -> str:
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
            content = reply(request["messages"][-1]["content"])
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

    def choose(self, label: str, option: str):
        self.page.get_by_test_id("stSelectbox").filter(has_text=label).get_by_role("combobox").click()
        self.page.get_by_role("option", name=option, exact=True).click()

    def ask(self):
        self.tab("问答")
        self.label("向论文提问").fill(QUESTION)
        self.btn("提交问题").click()
        expect(self.page.locator(".pm-answer")).to_contain_text("91%")
        expect(self.page.get_by_text(re.compile("回答提到了未提供的片段编号 999"))).to_be_visible()
        self.page.get_by_text(re.compile(r"查看 \d+ 条原文依据")).first.click()
        expect(self.page.locator(".pm-meta").filter(has_text="片段 1 ·").first).to_be_visible()
        expect(self.page.locator(".pm-meta").filter(has_text="片段 999 ·")).to_have_count(0)
        self.wait_db("SELECT question FROM qa_logs", [(QUESTION,)])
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

    def review(self):
        self.nav("反馈记录")
        expect(self.page.get_by_text(COMMENT, exact=True)).to_have_count(0)
        self.label("反馈管理密码").fill(self.admin_password)
        self.btn("查看反馈").click()
        expect(self.page.get_by_text(COMMENT, exact=True)).to_be_visible()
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

    def run(self):
        self.register()
        self.upload()
        self.ask()
        self.translate()
        self.generate()
        self.review()


def main():
    args = browser_options(__doc__, "model-ui")
    with (
        tempfile.TemporaryDirectory(prefix="papermate-ai-ui-") as tmp,
        ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server,
    ):
        env = isolated_env(Path(tmp), offline=False)
        token = secrets.token_urlsafe(18)
        server.expected_header = "Bearer " + token
        ModelWalkthrough.admin_password = secrets.token_urlsafe(18)
        env.update(
            DEEPSEEK_API_KEY=token,
            DEEPSEEK_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
            PAPERMATE_ADMIN_PASSWORD=ModelWalkthrough.admin_password,
            TRANSLATION_ENABLED="1",
            RERANK_ENABLED="0",
            VLM_ENABLED="0",
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
        )
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            run_browser(args, env, ModelWalkthrough)
        finally:
            server.shutdown()
            thread.join(timeout=3)


if __name__ == "__main__":
    main()
