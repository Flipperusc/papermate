# Reading and personal annotations

Exercise a reader's source navigation, personal PDF position and downloadable notes.

## Sub-features

Outline, guide, original PDF, local search, evidence anchors, notes, reading stage and private bookmarks.

## How to get to it (user POV)

Open the sample in the reader. Select PDF to set a page bookmark, then use 查找原文 or 笔记 in the research tools.

## Driving it with Playwright

Preconditions: the two-page fixture is indexed and the reader shows the original text.

**Browse the parsed text**

Open 浏览全部片段, choose Results from 片段章节 and verify the excerpt contains Marigold before submitting a keyword search.

**Save a page**

`self.btn("把书签放在此页").click()`

Page 2 is persisted in reading_state and restored after signing in again.

**Follow evidence**

`self.btn("回到原文").first.click()`

The original-text pane displays a highlighted paragraph containing Marigold.

**Export**

`self.btn("导出 Markdown").click()`

The download contains the saved Chinese note and the private 复现实验 A7 label. The library can filter on that label, while Iris has no matching labels or papers for the same search. The excerpt added to the earlier draft did not result in a silent database save.

## Gotchas

Wait for the saved notice and one export button before downloading. The mobile journey also checks single-pane tools at 390 pixels.
