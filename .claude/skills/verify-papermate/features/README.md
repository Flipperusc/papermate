# PaperMate browser journeys

Use the [skill](../SKILL.md) from the repository root with Python 3.12, dependencies from `requirements-dev.txt` and Edge or Playwright Chromium. Each run creates a private database, two browser contexts and a fresh loopback listener. The first account is Lin, the second is Iris. All articles and accounts are disposable. No production credentials or network providers are needed.

Run `python scripts/verify_ui.py --browser msedge --output .verify/final-ui` once for the complete sequence. Use `--browser chromium` on Linux. The Python snippets in each feature are actions in `Walkthrough` inside that command, not stand-alone setup commands. Select by role, label, widget key or owned markup. Observe the resulting UI and independent read-only database checks. Keep the JSON report and images after teardown. Do not skip a failed assertion, mark a missing prerequisite as blocked and record the step.

- [Access and workspace](account.md)
- [Import, search and removal](papers.md)
- [Reading and private annotations](notebook.md)
- [Card sharing and revocation](team.md)
- [Optional loopback model, translation, feedback and moderation](model.md)
- [Cross-paper review, private PDF annotations and exports](review.md)

## Keyboard navigation and accessible names

In a signed-in empty workspace, focus 跳到正文 and press Enter. The current heading receives focus. Check the visible PDF button and file input both describe the import. At 390 px open the sidebar with Enter, close it with Space and verify Tab skips the closed panel. In the reader, open 目录 with Enter and close with Escape. The actual buttons should expose their expanded state.

Use the repository README to install the pinned test-only axe-core script, then run `python scripts/verify_accessibility.py --browser msedge --output .verify/accessibility`. Inspect `accessibility.json` for each viewport and distinguish rules requiring manual checks from automatically detected violations.
