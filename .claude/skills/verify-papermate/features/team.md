# Shared literature cards

A separate browser context verifies what the owner and a read-only teammate can each see.

## Sub-features

Manual cards, default privacy, explicit sharing, Markdown, BibTeX, RIS and CSV exports, private reading state and revocation.

## How to get to it (user POV)

Save a card in the reader. Add Iris from 团队管理 as a read-only member, then use 文献卡片库 → 管理我的卡片库 to change visibility.

## Driving it with Playwright

Preconditions: the owner saved a card and Iris has registered in a second browser context.

**Export the selection**

`self.btn(f"导出筛选结果 · {kind}").click()`

Before adding a teammate, edit the publication details, save a journal and a DOI resolver URL, and filter by part of the DOI. Check the resulting title, author, year and filename extension in each bibliography format. Expect the normalized DOI and venue in BibTeX, RIS and extended CSV. The original CSV retains seven columns.

**Join the team**

`page.get_by_role("option", name="Lin 的团队").click()`

Iris sees the role 只读成员, an empty private notebook and no bulk controls after selecting 默认项目.

**Share**

`self.btn("保存卡片库设置").click()`

With sharing enabled, Iris can view the 2026 card and export its contents. The delete action stays absent.

**Remove**

`self.btn("确认移除").click()`

The read-only membership disappears from SQLite. The peer's next library visit shows Iris 的团队 and no shared card.

## Gotchas

Keep both contexts independent. A stale screen is insufficient proof of access. Trigger a new navigation after the membership change and check both stored state and the peer view.
