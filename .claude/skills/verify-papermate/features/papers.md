# Import and search

Check the uploaded document from the initial file selection to the matching passage, including deletion safeguards.

## Sub-features

Local parsing, indexing, duplicate detection, search excerpts, page navigation, cancellation and confirmed deletion.

## How to get to it (user POV)

Choose a PDF under 论文工作台. Use 论文库 → 搜索正文, then open a matching passage. Use 批量处理 to manage the selected page.

## Driving it with Playwright

Preconditions: the signed-in owner has a project and all worker lanes are online.

**Download the starter PDF**

On an empty regular workspace, click 下载示例 PDF. Verify that the download contains Marigold and 91 percent on page 2. No paper should exist yet. Use those bytes for the first upload. In temporary preview mode use 导入示例论文 instead.

**Import**

`self.page.locator('input[type="file"]').set_input_files({"name": PAPER, "mimeType": "application/pdf", "buffer": sample_pdf(illustrated=True)})`

The paper opens. The database reports two pages, a successful parse and a partial index with working BM25. In the 论文插图与公式截图 panel, 下载这张图片 and 打包下载 must give the same bytes for the single test figure. The inline preview must load from its approved local source.

**Locate**

`self.btn("定位原文").click()`

Searching for marigold produces a page 2 excerpt and the article highlights Marigold.

**Dismiss a removal**

`self.page.keyboard.press("Escape")`

When the confirmation dialog is open the first time, all 13 papers remain. Confirm removal on the second attempt and check the recycle bin. Restore Report 05.pdf to the original project and confirm only the trash entry disappears. Remove it again. Only permanent deletion with the administrator checkbox selected should reduce the paper count to 12.

**Correct a project assignment**

Move Report 06.pdf to 另一组资料. Check the sidebar and the project foreign key, rename that project, then return the PDF to 默认项目 using the most recent move. The move log must retain both entries.

## Gotchas

The batch contains 12 unique files and a duplicate. A count of 14 indicates a regression. Do not use files from the regular workspace.
