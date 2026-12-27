"""Readable retrieval information for the author and the submitted review."""

from __future__ import annotations

import re
from typing import Any

import streamlit as st

from src.evaluation import page_label as page_label
from ui.common import esc

STRATEGIES = {
    "hybrid_rrf": "关键词与向量联合检索",
    "bm25_fallback": "关键词检索",
    "vector_fallback": "向量检索",
    "hybrid_empty": "未检索到可用片段",
}


def _scores(ref: dict[str, Any]) -> str:
    if ref.get("expanded_neighbor"):
        return "相邻段落 · 用于补充上下文"
    scores = []
    ranks = ref.get("source_ranks") or {}
    for channel, field, name in (("bm25", "bm25_score", "BM25"), ("vector", "vector_distance", "向量距离")):
        value = ref.get(field)
        rank = ranks.get(channel)
        if not rank and ref.get("retrieval_source") == channel:
            rank = ref.get("rank")
        if isinstance(value, (float, int)):
            pos = f"（第 {rank} 名）" if rank else ""
            scores.append(f"{name} {value:.3f}{pos}")
    return " · ".join(scores)


def render_excerpt(ref: dict[str, Any], index: int, *, highlight: str = "") -> None:
    title = str(ref.get("section_title") or "正文")
    text = str(ref.get("text_preview") or ref.get("text") or "")
    label = f"片段 {index} · {page_label(ref.get('page_num'))} · {title}"
    if ref.get("excerpted"):
        label += " · 模型使用了原文节选"
    scores = _scores(ref)
    source = f'<div class="pm-ranks">{esc(scores)}</div>' if scores else ""
    body = esc(text)
    if highlight:
        spans = re.split(f"({re.escape(highlight)})", text, flags=re.IGNORECASE | re.ASCII)
        body = "".join(f"<mark>{esc(part)}</mark>" if i % 2 else esc(part) for i, part in enumerate(spans))
    st.html(f'<div class="pm-meta">{esc(label)}</div><div class="pm-excerpt">{body}</div>{source}')


def render_metrics(details: dict[str, Any], refs: list[dict[str, Any]]) -> None:
    if not details:
        return
    stats = [
        f"{label} {details[key]} 条"
        for key, label in (
            ("bm25_hits", "关键词命中"),
            ("vector_hits", "向量命中"),
            ("context_chunks", "提供给模型"),
        )
        if isinstance(details.get(key), int)
    ]
    if isinstance(details.get("latency_ms"), (float, int)):
        stats.append(f"用时 {details['latency_ms'] / 1000:.2f} 秒")
    strategy = STRATEGIES.get(details.get("strategy"), "检索记录")
    st.html(f'<div class="pm-method"><strong>{esc(strategy)}</strong><p>{esc(" · ".join(stats))}</p></div>')
    if refs:
        st.caption("BM25 分数越高，关键词越匹配。向量距离越小，语义越接近。不同通道的数值不能直接比较。")
