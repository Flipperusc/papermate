"""Portable private review notes, including a printable HTML edition with local references."""

from __future__ import annotations

import csv
import html
import io
import re
from typing import Any

from src.evaluation import CITED
from src.export_text import literal_cell, literal_markdown

STYLE = """
:root { color-scheme: light; --ink:#192f32; --green:#116b5d; --faint:#d9e4df }
body { margin:0 auto; max-width:45rem; padding:clamp(18px,6vw,64px) 6vw;
  color:var(--ink); font:1rem/1.8 "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
  overflow-wrap:anywhere; font-variant-numeric:tabular-nums; }
h1,h2,h3,p,blockquote { margin:0 }
h1 { font-size:clamp(1.7rem,4vw,2.35rem); margin-bottom:.45em; line-height:1.3; text-wrap:balance }
h2 { font-size:1.2rem; margin-top:1.8em; margin-bottom:.45em }
h3 { font-size:1rem; font-weight:600 }
p,blockquote { white-space:pre-wrap }
small { color:#53686a; line-height:1.55; display:block; font-size:.88rem; margin:.5rem 0 }
a {color:var(--green); text-underline-offset:.23em; font-weight:600 }
a:focus-visible { outline:2px solid var(--green); outline-offset:3px }
header { border-bottom:2px solid var(--green); padding-bottom:1.25rem }
header p {font-size:1.12rem}
span { color:var(--green); margin-right:1em }
article { border-top:1px solid var(--faint); padding:1.15rem 0; scroll-margin-top:1rem }
article:target { background:#eef7f2 }
blockquote { font:1.06rem/1.85 Georgia,"Songti SC",SimSun,serif; margin:.5em 0 }
article p { color:#354b4c; font-size:.94rem }
.note { color:#84421e }
footer { border-top:1px solid var(--faint); margin-top:1.5rem; padding-top:.8rem }
@page { size:A4; margin:20mm 19mm }
@media print {
 body { max-width:none; padding:0; font-size:11pt }
 h1,h2,h3,small { break-after:avoid }
 a { text-decoration:none }
 nav { display:none }
 article:target {background:white}
 p,blockquote {orphans:3;widows:3}
}
"""


def _reference(row: dict[str, Any]) -> str:
    if not row["excerpt_id"]:
        return "原文暂不可用"
    historical = " · 历史摘录" if not row["current"] else ""
    return f"{row['file_name']} · 第 {row['page_num']} 页 · {row['section_title'] or '正文'}{historical}"


def _markdown(topic: dict[str, Any]) -> str:
    out = ["# " + literal_markdown(topic["title"])]
    for title, key in (
        ("研究问题", "question"),
        ("我的笔记", "notes"),
        ("模型对照 · 引用需核对", "synthesis"),
    ):
        if topic[key]:
            out.extend([f"## {title}", literal_markdown(topic[key])])
    if topic["outdated"]:
        out.append("研究问题或依据有变化，旧模型对照未导出。")
    if topic["sources"]:
        out.append("## 原文依据")
    for row in topic["sources"]:
        out.append(f"### [片段{row['citation_id']}] " + literal_markdown(_reference(row)))
        if row["excerpt_id"]:
            out.append("\n".join("> " + literal_markdown(line) for line in row["quote"].splitlines()))
        if row["annotation"]:
            out.append("我的批注 · " + literal_markdown(row["annotation"]))
    return "\n\n".join(out) + "\n"


def _html(topic: dict[str, Any]) -> str:
    esc = html.escape
    ids = {s["citation_id"] for s in topic["sources"] if s["excerpt_id"]}

    def linked(match: re.Match[str]) -> str:
        cid = int(match.group(1))
        if cid not in ids:
            return f'<span class="note">[片段{cid} · 不可用]</span>'
        return f'<a href="#source-{cid}">[片段{cid}]</a>'

    title = esc(topic["title"])
    out = [
        f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>{STYLE}</style></head><body><main id="top"><header><h1>{title}</h1>
<p>{esc(topic["question"])}</p></header>"""
    ]
    for heading, key in (("我的笔记", "notes"), ("模型对照", "synthesis")):
        if topic[key]:
            out.append(f"<h2>{heading}</h2>")
            if key == "synthesis":
                out.append("<small>模型根据选中的原文生成。引文是否支持结论仍需人工核对。</small>")
            out.append(f"<p>{CITED.sub(linked, esc(topic[key]))}</p>")
    if topic["outdated"]:
        out.append('<p class="note">研究问题或依据有变化，旧模型对照未导出。</p>')
    if topic["sources"]:
        out.append("<h2>原文依据</h2>")
    for row in topic["sources"]:
        n = row["citation_id"]
        out.append(f'<article id="source-{n}"><h3><span>[片段{n}]</span>{esc(_reference(row))}</h3>')
        if row["excerpt_id"]:
            out.append(f"<blockquote>{esc(row['quote'])}</blockquote>")
        if row["annotation"]:
            out.append(f"<p>我的批注 · {esc(row['annotation'])}</p>")
        out.append("</article>")
    out.append(
        '<footer><nav><a href="#top">返回专题开头</a></nav><small>PaperMate · 个人研究专题</small></footer></main></body></html>'
    )
    return "\n".join(out)


def _evidence_only(topic: dict[str, Any]) -> dict[str, Any]:
    """Allow-list the shared fields before handing data to any formatter."""
    aliases: dict[str, int] = {}
    sources = []
    for row in topic["sources"]:
        visible = bool(row["excerpt_id"])
        alias = aliases.setdefault(row["paper_id"], len(aliases) + 1) if visible else None
        sources.append(
            {
                "citation_id": row["citation_id"],
                "excerpt_id": visible,
                "current": bool(row["current"]),
                "file_name": f"论文 {alias}" if visible else "",
                "page_num": row["page_num"] if visible else None,
                "section_title": row["section_title"] if visible else "",
                "quote": row["quote"] if visible else "",
                "annotation": "",
            }
        )
    return {
        "title": "论文原文摘录",
        "question": "",
        "notes": "",
        "synthesis": "",
        "outdated": False,
        "sources": sources,
    }


def _csv(topic: dict[str, Any], *, evidence_only: bool) -> str:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    header = ["片段编号", "论文", "页码", "章节", "原文", "状态"]
    if not evidence_only:
        header.append("我的批注")
    writer.writerow(header)
    for row in topic["sources"]:
        if row["excerpt_id"]:
            status = "当前原文" if row["current"] else "历史摘录"
            cells = [row["file_name"], row["page_num"], row["section_title"], row["quote"], status]
        else:
            cells = ["", "", "", "", "原文暂不可用"]
        if not evidence_only:
            cells.append(row["annotation"] if row["excerpt_id"] else "")
        writer.writerow([row["citation_id"], *map(literal_cell, cells)])
    return "\ufeff" + buf.getvalue()


def render_topic(topic: dict[str, Any], fmt: str, *, evidence_only: bool = False) -> str:
    if evidence_only:
        topic = _evidence_only(topic)
    if fmt == "html":
        return _html(topic)
    if fmt == "md":
        return _markdown(topic)
    if fmt == "csv":
        return _csv(topic, evidence_only=evidence_only)
    raise ValueError("请选择 HTML、Markdown 或 CSV。")
