# Import and search

Check the uploaded document from the initial file selection to the matching passage, including deletion safeguards.

## Sub-features

Local parsing, indexing, duplicate detection, search excerpts, page navigation, cancellation and confirmed deletion.

## How to get to it (user POV)

Choose a PDF under 论文工作台. Use 论文库 → 搜索正文, then open a matching passage. Use 批量处理 to manage the selected page.

## Driving it with Playwright

Preconditions: the signed-in owner has a project and all worker lanes are online.

**Import**

`self.page.locator('input[type="file"]').set_input_files({"name": PAPER, "mimeType": "application/pdf", "buffer": sample_pdf(illustrated=True)})`

The paper opens. The database reports two pages, a successful parse and a partial index with working BM25. In the 论文插图与公式截图 panel, 下载这张图片 and 打包下载 must give the same bytes for the single test figure. The inline preview must load from its approved local source.

**Locate**

`self.btn("定位原文").click()`

Searching for marigold produces a page 2 excerpt and the article highlights Marigold.

**Dismiss a removal**

`self.page.keyboard.press("Escape")`

When the confirmation dialog is open the first time, all 13 papers remain. Explicit confirmation on the second attempt removes only Report 05.pdf.

## Gotchas

The batch contains 12 unique files and a duplicate. A count of 14 indicates a regression. Do not use files from the regular workspace.
