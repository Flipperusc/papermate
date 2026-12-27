# Cross-paper review, PDF annotations and exports

Run `python scripts/verify_review_ui.py --browser msedge --output .verify/final-review-ui` from the checkout. On Linux use `--browser chromium`. This journey runs the app and worker with a loopback model fixture, an empty database and eight distinct fictional PDFs. Keep screenshots enabled to retain downloadable samples.

## Find sources

Open 论文库 and filter by filename. Open a result and return to the filtered list. Under 跨篇检索 use `Marigold | recall`, save the search, reset and reopen it. Check the highlighted text, the page number after visiting an original passage and the two distinct sources selected via 摘录并对照.

## Create a review

Choose 保存为专题. Add personal notes that refer to the numbered sources. Select 生成跨篇对照 and confirm. Check the model response and the links in the offline HTML. Printing to PDF and different viewport sizes must work with all outgoing requests blocked. The default CSV under 仅原文依据 must use paper aliases and contain no private annotation, filename, question or notes. Under 完整专题, inspect the downloaded HTML and Markdown. The harness retains `evidence.csv`, `topic.html`, `topic.md` and `topic-print.pdf` alongside the report.

## Check the original

Choose 查看 PDF. Zoom to 200% and check that the image scrolls within the page container at phone and desktop widths. Highlight Marigold and add a Chinese annotation. Check the downloaded PDF using PyMuPDF. Only the annotated copy contains the added note. Sign back in, search for the note under 研究笔记, return from its page and edit it.

## Export the current project

Under 账户与设置, open 导出我的研究资料. Download the personal ZIP and read both files. Check the topic link, corresponding excerpts, saved query and edited PDF note with the network blocked. Uncheck 专题、摘录与检索条件, download again and verify that those records disappear. The full screenshot run retains the synthetic `personal.zip` and `personal.html`. Return to 研究笔记.

## Preserve references

Remove the first source and wait for the exact remaining heading. The second reference must keep its number and the old analysis must disappear. Adding an excerpt again assigns number 3. Deleting the topic preserves both original excerpts.

## Replace a missing original

The walkthrough temporarily renames a synthetic PDF only after verifying its directory and exact bytes against the PDF uploaded in the same run. Open the affected page via its annotation. An altered file of identical size must be rejected. Upload the original under a different filename and verify the downloaded content, notes, page number and excerpts. Never run this fault simulation against a real library.

The suite checks persisted state via read-only SQLite queries. Keep the browser report and use the doctor and cleanup checks from [the main verification guide](../SKILL.md). External model quality and OCR remain outside this local test.
