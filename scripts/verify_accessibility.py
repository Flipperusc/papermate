"""Exercise keyboard navigation and check actual local pages with a pinned, test-only axe-core bundle."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from playwright.sync_api import Locator, expect
from test_support import isolated_env, temporary_parent
from verify_ui import ROOT, Walkthrough, browser_options, run_browser

AXE_PATH = ROOT / ".verify/accessibility-tools/node_modules/axe-core/axe.min.js"
AXE_SHA256 = "29348999450cdf2849a8e70b7912fc2da85a849da39c0d0d5394f51d4a9ed95c"
WIDTHS = (1440, 390, 320)
# Retain rule IDs, counts and selectors only. Never persist field values or HTML in the audit.
CHECK = """async () => {
    const result = await axe.run(document, {
        runOnly: {type: 'tag', values: ['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}
    });
    const main = document.querySelector('[data-testid="stMain"]');
    return {
        engine: result.testEngine.version,
        passed: result.passes.length,
        incomplete: result.incomplete.map(rule => rule.id),
        violations: result.violations.map(rule => ({
            id: rule.id, impact: rule.impact, targets: rule.nodes.map(node => node.target)
        })),
        overflow: Math.max(0, main.scrollWidth - main.clientWidth)
    };
}"""


def text_contrast(element: Locator) -> dict:
    """Resolve the visible foreground against the first opaque ancestor on flat controls."""
    style = element.evaluate("""el => {
        let background;
        for (let node=el;node;node=node.parentElement) {
            const s=getComputedStyle(node);
            if (s.opacity !== '1' || s.backgroundImage !== 'none') return null;
            if (s.backgroundColor !== 'rgba(0, 0, 0, 0)') {
                background=s.backgroundColor;
                break;
            }
        }
        return {fg:getComputedStyle(el).color, bg:background};
    }""")
    if not style or not style.get("bg"):
        raise AssertionError("Expected a flat background for the contrast sample")

    def light(rgb: str) -> float:
        if not rgb.startswith("rgb("):
            raise AssertionError("Unexpected color format: " + rgb)
        channels = [int(c) / 255 for c in rgb[4:-1].split(",")]
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return sum(v * w for v, w in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))

    lo, hi = sorted((light(style["fg"]), light(style["bg"])))
    contrast = (hi + 0.05) / (lo + 0.05)
    assert contrast >= 4.5, (style, contrast)
    return dict(style, ratio=round(contrast, 2))


class Accessibility(Walkthrough):
    def capture(self, section: str) -> None:
        if section == "login":
            bundle = AXE_PATH.read_bytes()
            if hashlib.sha256(bundle).hexdigest() != AXE_SHA256:
                raise ValueError("请重新安装验收专用的 axe-core 4.14.1。")
            self.page.add_script_tag(content=bundle.decode("utf8"))
        for width in WIDTHS:
            self.page.set_viewport_size({"width": width, "height": 844})
            self.page.mouse.move(2, 2)
            self.page.wait_for_timeout(600)
            expect(self.page.locator("html")).to_have_attribute("lang", "zh-CN")
            result = self.page.evaluate(CHECK)
            assert result["engine"] == "4.14.1" and result["passed"] > 0
            if section == "home":
                caption = self.page.get_by_text("示例数据为虚构。", exact=False)
                expect(caption).to_be_visible()
                result["caption_contrast"] = text_contrast(caption)
            if section in {"notes", "pdf"} and width == 1440:
                tags = self.page.get_by_role("combobox", name="我的标签")
                expect(tags).to_be_visible()
                tags.fill("复现条件")
                expect(tags).to_have_value("复现条件")
                result["typed_contrast"] = text_contrast(tags)
                tags.fill("")
                tags.press("Escape")
                tags.blur()
            self.views[f"{section}-{width}"] = result
            print(
                section,
                width,
                "passed",
                result["passed"],
                "violations",
                len(result["violations"]),
                "overflow",
                result["overflow"],
                flush=True,
            )
        self.page.set_viewport_size({"width": 1440, "height": 920})
        self.page.wait_for_timeout(450)

    def run(self) -> None:
        self.views: dict[str, dict] = {}
        try:
            self.register()
            self.keyboard_access()
            self.upload(self.starter_pdf())
            menu = self.page.get_by_test_id("stPopoverButton").filter(has_text="目录").first
            expect(menu).to_have_attribute("aria-expanded", "false")
            menu.press("Enter")
            expect(menu).to_have_attribute("aria-expanded", "true")
            self.page.keyboard.press("Escape")
            expect(menu).to_have_attribute("aria-expanded", "false")
            self.tab("笔记")
            expect(self.label("我的笔记")).to_be_visible()
            self.capture("notes")
            self.page.get_by_text("PDF", exact=True).first.click()
            expect(self.page.get_by_text("第 1 页", exact=True)).to_be_visible()
            self.capture("pdf")
            for page, scene in (
                ("论文库", "library"),
                ("研究笔记", "research"),
                ("文献卡片库", "cards"),
                ("任务中心", "tasks"),
                ("团队管理", "members"),
                ("反馈记录", "feedback"),
                ("账户与设置", "account"),
            ):
                self.nav(page)
                self.capture(scene)
        finally:
            (self.output / "accessibility.json").write_text(
                json.dumps(self.views, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )
        failures = {
            name: row["violations"] or row["overflow"]
            for name, row in self.views.items()
            if row["violations"] or row["overflow"] > 2
        }
        if failures:
            raise AssertionError(f"检查 accessibility.json 里的页面与规则。{list(failures)}")
        self.check("keyboard and automated accessibility checks passed across all three widths")


def main() -> None:
    args = browser_options(__doc__, "accessibility")
    args.no_screenshots = True
    if not AXE_PATH.is_file():
        raise SystemExit("请按 README.md 安装验收专用的 axe-core 4.14.1。")
    with tempfile.TemporaryDirectory(prefix="pm-access-", dir=temporary_parent()) as temp:
        run_browser(args, isolated_env(Path(temp)), Accessibility)


if __name__ == "__main__":
    main()
