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

The download contains the saved Chinese note and the private 复现实验 A7 label. The library can filter on that label, while Iris has no matching labels or papers for the same search. The earlier clip was stored in reading_drafts only. The signed-in reader can recover it after signing out. Verify the actual textarea value after recovery. The displayed saved version and exported Markdown must exclude pending edits.

**Recover a previous version**

Load the pending draft after resetting the test account password. Save it, open 草稿与历史版本 and restore the first version as a new draft. Check the saved row before and after the explicit save. Expect revision 3, two history rows and no draft.

**Compare original passages**

Save excerpts from the guide and the Marigold search. Open 研究笔记, check private notebook export, add an annotation, filter and choose both excerpts for comparison. Verify the Markdown download and that opening the first PDF page leaves the page 2 bookmark intact. A second account must see neither personal notes nor excerpts.

**Check the original PDF**

Search for Introduction in the PDF text layer. Expect a match on page 1 and selectable text. Rotate the preview, then verify the original bookmark is still on page 2.

**Edit from two browsers**

Run `python scripts/verify_notes_ui.py --browser msedge --no-screenshots --output .verify/notes-ui` for rapid edits, conflict recovery and two sessions editing the same draft. The first autosave must keep the tag field in position. The last line entered before resolving a conflict must survive. When one session removes a paper, the other session must return to the workspace on its next edit without changing the note or drafts.

## Gotchas

Wait for the saved notice and one export button before downloading. The mobile journey also checks single-pane tools at 390 pixels.
