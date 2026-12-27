# Models, citations and feedback

Exercise optional AI features with a deterministic loopback service and real Streamlit and worker processes.

## Sub-features

Retrieval, citation checks, private question history, translation and bilingual reading, generated cards, feedback and review status.

## How to get to it (user POV)

Open 问答 in the reader and ask about Marigold. Inspect the answer and its evidence, then choose 评价这条回答. Use 翻译为中文 to open the bilingual view, and 卡片 to generate a literature card. Admins can investigate cases on 反馈记录.

## Driving it with Playwright

Run `python scripts/verify_model_ui.py --browser msedge --no-screenshots --output .verify/final-model-ui` from the repository root. For Playwright Chromium use `--browser chromium`. The script creates a disposable server, account and paper, then extends the same `Walkthrough` used by the main browser suite.

**Ask and review evidence**

`self.btn("提交问题").click()`

The answer contains 91%. The fake response cites 999 deliberately. Expect a warning and no evidence row for 999. Submitting 引用不支持答案 creates one open case in SQLite.

**Translate and save**

`self.btn("翻译为中文").click()`

After the queue completes, 中文译文 and 双语对照 show the translated result. The downloads preserve the original and translation separately. 根据原文生成卡片 saves a card in the selected library.

**Resolve feedback**

`self.btn("保存处理结果").click()`

Open 核对当时的原文依据 and verify the matching Marigold passage and BM25 score. Filter for 已解决, relock the admin screen and find the question in private history. The user sees the updated status. The moderator's solution remains private.

## Gotchas

This command uses randomly generated credentials only within the temporary test environment. Do not point it at a real provider or reuse the fixture data. Check `report.json` for the passing checks and cleanup. This run verifies the integration and makes no claim about the quality or availability of hosted models.
