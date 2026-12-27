# PaperMate browser journeys

Use the [skill](../SKILL.md) from the repository root with Python 3.12, dependencies from `requirements-dev.txt` and Edge or Playwright Chromium. Each run creates a private database, two browser contexts and a fresh loopback listener. The first account is Lin, the second is Iris. All articles and accounts are disposable. No production credentials or network providers are needed.

Run `python scripts/verify_ui.py --browser msedge --output .verify/final-ui` once for the complete sequence. Use `--browser chromium` on Linux. The Python snippets in each feature are actions in `Walkthrough` inside that command, not stand-alone setup commands. Select by role, label, widget key or owned markup. Observe the resulting UI and independent read-only database checks. Keep the JSON report and images after teardown. Do not skip a failed assertion, mark a missing prerequisite as blocked and record the step.

- [Access and workspace](account.md)
- [Import, search and removal](papers.md)
- [Reading and private annotations](notebook.md)
- [Card sharing and revocation](team.md)
- [Optional loopback model, translation, feedback and moderation](model.md)
