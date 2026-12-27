"""Standalone reading page for a personal export. Only generated fragment links are active."""

from __future__ import annotations

from collections.abc import Iterator
from html import escape
from typing import Any

from src.evaluation import CITED, page_label
from src.note_versions import READING_STAGES
from src.topic_formats import STYLE

_EXTRA = """
main {padding-bottom:4rem}
header small:first-child {font-weight:650;letter-spacing:.04em;color:var(--green)}
nav ol {padding-left:1.35rem}
nav li {margin:.4em 0}
h2 {border-bottom:2px solid var(--green);padding-bottom:.35em}
h3 {margin-top:1.1em; color:var(--green)}
h4 {margin:1.1em 0 .2em}
blockquote {border-left:2px solid var(--green);padding-left:.9em}
ol {padding-left:1.5em}
:target {scroll-margin:1rem}
:target > h4:first-child {text-decoration:underline;text-underline-offset:.28em;text-decoration-color:var(--green)}
.back {display:block;text-align:right;font-size:.9rem;margin-top:1.3rem}
@media print {.back {display:none} h4 {break-after:avoid} section {break-before:page}}
"""


def _text(value: Any) -> str:
    return escape(str(value) if value is not None else "")


def _paragraph(value: Any) -> str:
    return f"<p>{_text(value)}</p>" if value else ""


def _topic(topic, names, index) -> Iterator[str]:
    yield f'<section id="topic-{index}"><h2>{_text(topic["title"])}</h2>'
    links = {str(s["citation_id"]): s["ref"] for s in topic["sources"] if s["ref"]}

    def cite(match):
        ref = links.get(match[1])
        return f'<a href="#{ref}">{match[0]}</a>' if ref else match[0]

    for key, title in (("question", "研究问题"), ("notes", "我的笔记"), ("synthesis", "模型对照")):
        if topic[key]:
            yield f"<h3>{title}</h3>"
            yield "<p>" + CITED.sub(cite, _text(topic[key])) + "</p>"
    if topic["outdated"]:
        yield '<p class="note">依据或研究问题有变化，旧模型对照已省略。</p>'
    if topic["sources"]:
        yield "<h3>原文依据</h3>"
        for src in topic["sources"]:
            ref = src["ref"]
            link = f'<a href="#{ref}">{_text(names[ref])}</a>' if ref else "当前项目中不可用"
            yield f"<p>[片段{src['citation_id']}] {link}</p>"
    yield '<a class="back" href="#top">返回目录 ↑</a></section>'


def _paper(paper, index) -> Iterator[str]:
    yield f'<section id="paper-{index}"><h2>{_text(paper["name"])}</h2>'
    state = paper.get("reading", {})
    meta = [READING_STAGES.get(state.get("stage"), ""), "已收藏" if state.get("favorite") else ""]
    if page := state.get("pdf_bookmark"):
        meta.append("书签 " + page_label(page))
    meta.extend(paper.get("tags", []))
    yield "<small>" + _text(" · ".join(filter(None, meta))) + "</small>"
    if state.get("notes"):
        yield "<h3>阅读笔记</h3>" + _paragraph(state["notes"])
    if "excerpts" in paper:
        yield "<h3>原文摘录</h3>"
    for row in paper.get("excerpts", []):
        label = " · ".join(filter(None, (page_label(row["page_num"]), row["section_title"])))
        yield f'<article id="{row["ref"]}"><h4>{_text(label)}</h4>'
        if not row["current"]:
            yield '<small class="note">当前原文与保存时不同，请核对摘录。</small>'
        yield f"<blockquote>{_text(row['quote'])}</blockquote>" + _paragraph(row["annotation"]) + "</article>"
    if "annotations" in paper:
        yield "<h3>PDF 批注</h3>"
    for row in paper.get("annotations", []):
        yield f"<article><h4>{_text(page_label(row['page_num']))}</h4><blockquote>{_text(row['phrase'])}</blockquote>"
        yield _paragraph(row["note"]) + "</article>"
    if "answers" in paper:
        yield "<h3>问答记录</h3><small>引用为提问当时的片段，可能与当前版本不同。</small>"
    for qa in paper.get("answers", []):
        flag = "★ " if qa["starred"] else ""
        yield f"<article><h4>{flag}{_text(qa['question'])}</h4><small>{_text(qa['created_at'])} UTC</small>"
        yield _paragraph(qa["answer"])
        for i, ref in enumerate(qa["citations"], 1):
            label = page_label(ref.get("page_num"))
            yield f"<small>[片段{_text(ref.get('citation_id') or i)}] {_text(label)} · {_text(ref.get('section_title') or '正文')}</small>"
            yield _paragraph(ref.get("text_preview"))
        yield "</article>"
    if "cards" in paper:
        yield "<h3>文献卡片</h3>"
    for card in paper.get("cards", []):
        yield f"<article><h4>{_text(card['title'] or '文献卡片')}</h4>"
        meta = [str(card[k]) for k in ("authors", "year", "venue", "doi") if card.get(k)]
        yield "<small>" + _text(" · ".join(meta)) + "</small>" + _paragraph(card["markdown"]) + "</article>"
    yield '<a class="back" href="#top">返回目录 ↑</a></section>'


def render_personal(data: dict[str, Any]) -> Iterator[str]:
    title = _text(data["project"])
    yield f"""<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · 我的研究资料</title><style>{STYLE}{_EXTRA}</style></head><body>
<main id="top"><header><small>PaperMate　/　我的研究资料</small>
<h1>{title}</h1><p>{len(data["papers"])} 篇论文 · {len(data["topics"])} 个专题</p>
<small>导出于 {_text(data["exported_at"].replace("T", " ").replace("+00:00", " UTC"))}。此文件包含个人资料，请妥善保管。</small></header>"""
    if "answers" in data["included"] or any(t["synthesis"] for t in data["topics"]):
        yield "<small>使用模型生成的内容前，请核对原文。</small>"
    yield '<nav aria-label="目录"><h2>目录</h2>'
    for label, items, field, prefix in [
        ("专题", data["topics"], "title", "topic"),
        ("论文", data["papers"], "name", "paper"),
    ]:
        if items:
            yield f"<h3>{label}</h3><ol>"
            for i, item in enumerate(items, 1):
                yield f'<li><a href="#{prefix}-{i}">{_text(item[field])}</a></li>'
            yield "</ol>"
    if data["searches"]:
        yield '<a href="#searches">检索条件</a>'
    yield "</nav>"
    names = {
        e["ref"]: f"{p['name']} · {page_label(e['page_num'])}"
        for p in data["papers"]
        for e in p.get("excerpts", [])
    }
    for i, topic in enumerate(data["topics"], 1):
        yield from _topic(topic, names, i)
    for i, paper in enumerate(data["papers"], 1):
        yield from _paper(paper, i)
    if data["searches"]:
        yield '<section id="searches"><h2>检索条件</h2>'
        for q in data["searches"]:
            meta = ["全部匹配" if q["match_all"] else "任一匹配"]
            if q["favorite"]:
                meta.append("仅收藏")
            if q["section"]:
                meta.append("章节 " + q["section"])
            if q["tag"]:
                meta.append("标签 " + q["tag"])
            yield f"<article><h3>{_text(q['name'])}</h3><p>{_text(q['text'])}</p><small>{_text(' · '.join(meta))}</small></article>"
        yield '<a class="back" href="#top">返回目录 ↑</a></section>'
    yield "</main></body></html>"
