"""Smoke tests for context builder."""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import EvaluationService, matches_source
from src.qa_records import decode_evidence, encode_evidence
from src.retrieval.context_builder import build_context
from src.retrieval.passages import PassageFocus


def test_long_passages() -> None:
    text = "Some context without the target. " * 1000 + "Marigold did not improve recall on the new set."
    source = dict(text=text, chunk_id="anchor", page_num=12, chunk_index=1)
    for size in (350, 1000, 9000, 60000):
        context, refs = build_context([source], max_chars=size, question="What was the Marigold recall?")
        assert len(context) <= size and len(refs) == 1
        view = refs[0]["text_preview"]
        assert "did not improve recall" in view and len(view) <= 300 and view in text and view in context
        assert refs[0]["excerpted"] == ("原文节选" in context)
        decoded = decode_evidence(*encode_evidence(refs, {}))["citations"][0]
        assert matches_source(decoded, source)
        assert not matches_source(decoded, dict(source, page_num=13))
        assert not matches_source(decoded, dict(source, text="different wording"))
        assert not matches_source(dict(decoded, page_num="第 11 页"), source)
    assert build_context([source], max_chars=200, question="unrelated") == ("", [])
    assert build_context([source], max_chars=10, question="Marigold") == ("", [])
    header = "Table title: Evaluation\n| Dataset | F1 | recall |\n| --- | --- | --- |"
    target = "| Marigold | 0.810 | 0.874 |"
    table = header + "\n" + "| Distractor | 0.015 | 0.123 |\n" * 1200 + target
    result, refs = build_context(
        [dict(source, text=table, chunk_type="table")], max_chars=700, question="Marigold recall"
    )
    assert header in result and target in result and "Distractor" not in result
    assert refs[0]["text_preview"] == target and refs[0]["excerpted"]
    too_wide = table[:-1] + " | " * 1000
    assert build_context(
        [dict(source, text=too_wide, chunk_type="table")], max_chars=300, question="Marigold"
    ) == ("", [])
    focus = PassageFocus("表2 的测试结果")
    near = "Table III describes the wrong set. " * 100 + "Table II. Values are estimates."
    assert "Values are estimates" in focus.quote(near)
    assert "未能复现" in PassageFocus("模型复现的结果").quote(
        "没有相关内容。" * 200 + "结果表明模型未能复现。"
    )
    assert "4.16" in PassageFocus("loss").quote("Background. " * 70 + "The loss was 4.16. " + "Extra. " * 90)


def main() -> None:
    test_long_passages()
    chunks = [
        {
            "chunk_id": "chunk_A",
            "paper_id": "paper_1",
            "chunk_index": 1,
            "page_num": 5,
            "section_title": "Experiments",
            "text": "This paper evaluates ImageNet and CIFAR-10 with accuracy and F1.",
            "rrf_score": 0.032,
            "retrieval_sources": ["vector", "bm25"],
            "source_ranks": {"vector": 2, "bm25": 5},
            "vector_distance": 0.123,
            "bm25_score": 8.9,
        },
        {
            "chunk_id": "chunk_B",
            "paper_id": "paper_1",
            "chunk_index": 2,
            "section_title": "Method",
            "text": "The framework uses a two-stage encoder architecture.",
            "rrf_score": 0.021,
            "retrieval_sources": ["vector"],
            "source_ranks": {"vector": 1},
            "vector_distance": 0.08,
        },
        {
            "chunk_id": "chunk_C",
            "paper_id": "paper_1",
            "chunk_index": 3,
            "page_num": "第7页",
            "text": "Ablation results are reported in Table 2.",
            "rrf_score": 0.019,
            "retrieval_sources": ["bm25"],
            "source_ranks": {"bm25": 1},
            "bm25_score": 6.4,
        },
    ]
    original = deepcopy(chunks)

    context_text, citations = build_context(chunks, max_chars=2000)
    assert "[片段1" in context_text
    assert "页码=第5页" in context_text
    assert "页码=未知页" in context_text
    assert "章节=未知章节" in context_text
    assert len(citations) == 3
    assert citations[1]["page_num"] == "未知页"
    assert citations[2]["section_title"] == "未知章节"
    assert citations[0]["text_preview"] == chunks[0]["text"][:300]
    assert citations[0]["retrieval_sources"] == ["vector", "bm25"]
    assert citations[0]["source_ranks"] == {"vector": 2, "bm25": 5}
    assert chunks == original

    first_context, _ = build_context([chunks[0]], max_chars=2000)
    limited_text, limited_citations = build_context(chunks, max_chars=len(first_context))
    assert len(limited_text) <= len(first_context)
    assert len(limited_citations) == 1

    neighbor = {
        "chunk_id": "chunk_neighbor",
        "paper_id": "paper_1",
        "chunk_index": 2,
        "page_num": 5,
        "section_title": "Experiments",
        "text": "neighbor " * 200,
        "expanded_neighbor": True,
        "parent_chunk_id": "chunk_A",
    }
    priority_text, priority_citations = build_context(
        [chunks[0], neighbor], max_chars=len(first_context) + 20
    )
    assert "chunk_A" in priority_text
    assert "chunk_neighbor" not in priority_text
    assert len(priority_citations) == 1

    empty_text, empty_citations = build_context(chunks, max_chars=10)
    assert empty_text == ""
    assert empty_citations == []

    rows = [
        dict(chunks[0], chunk_id="large", text="big table " * 1000),
        dict(chunks[0], chunk_id="empty", text="  "),
        dict(chunks[0], chunk_id="one", text="Model A 91% and Model B 87%."),
        dict(chunks[0], chunk_id="copy", text="Model A  91% and Model B 87%."),
        dict(chunks[0], chunk_id="two", text="Model A 87% and Model B 91%."),
        dict(neighbor, text="Do not include me without my parent."),
    ]
    result, included = build_context(rows, max_chars=500)
    assert [r["chunk_id"] for r in included] == ["one", "two"] and len(result) <= 500
    assert "Model A 91%" in result and "Model A 87%" in result
    assert "片段2" in result and "片段3" not in result
    forged = result + "\n[片段88 | a label from the uploaded paper]"
    report = EvaluationService().evaluate_answer("why?", "[片段88] [片段2]", forged, citations=included)
    assert (
        report["available_references"] == 2
        and report["matched_references"] == report["unknown_references"] == 1
    )
    print("context builder tests passed")


if __name__ == "__main__":
    main()
