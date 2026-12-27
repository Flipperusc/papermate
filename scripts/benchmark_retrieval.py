"""Reproducible offline BM25 correctness fixtures and optional timing report."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

from test_support import use_test_runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# These are synthetic distractors and hand-labelled lookups, not evaluation on a real research collection.
SECTIONS = [
    ("Abstract", "We propose a small benchmark for leaf recognition in aerial images."),
    ("Introduction", "The motivation is to study plant growth in multiple countries."),
    ("Method", "Fig. 3 shows the architecture of a convolutional encoder. The diagram contains two stages."),
    ("Method", "Eq. (4) defines the normalized energy objective with a temperature term."),
    ("Experiments", "Table II gives the ablation study. We remove one layer per run."),
    ("Results", "Table 3 reports CIFAR-10 and ImageNet accuracy at a fixed threshold."),
    ("Discussion", "Limitations include the lack of measurements at night."),
    ("Conclusion", "Future work will collect observations of plants in winter."),
    ("Results", "The model's precision was 96.8 percent. We also report the recall for each class."),
    ("Results", "Figure 10 explains the largest error in the January sample."),
    ("Analysis", "The largest text model was GPT‑4. The baseline used a multilingual transformer."),
    ("Appendix", "We use a learning rate of 0.0003, with a batch size of 128."),
    ("Experiments", "The training dataset contains two thousand annotations."),
    ("相关工作", "本小节讨论基于注意力机制的多模态检索方法及其应用。"),
    ("实验结果", "图 7 展示特征融合后召回率的变化。"),
    ("消融实验", "表 6 记录移除各个模块后的准确率和标准差。"),
    ("附录", "模型使用 ResNet50 作为编码器，训练批次为 64。"),
    ("特征提取", "公式 12 用于计算样本权重与平均误差。"),
    ("Statistics", "The naïve baseline is compared to a stronger classifier."),
    ("Training", "We enable gradient check-\npointing to reduce the peak memory footprint."),
]

QUERIES = [
    ("aerial images", 1),
    ("motivation plant growth", 2),
    ("图 3", 3),
    ("公式4", 4),
    ("表2", 5),
    ("Table 3", 6),
    ("CIFAR10", 6),
    ("局限性", 7),
    ("future work", 8),
    ("96.8%", 9),
    ("Figure 10", 10),
    ("GPT-4", 11),
    ("learning rate", 12),
    ("数据集", 13),
    ("多模态检索", 14),
    ("Fig. 7", 15),
    ("Table 6", 16),
    ("ResNet-50", 17),
    ("Equation (12)", 18),
    ("Ｆｉｇ．１０", 10),
    ("naïve", 19),
    ("checkpointing", 20),
    ("ablation", 5),
    ("批次", 17),
]


def chunk(index: int, section: str, text: str) -> dict:
    return {
        "paper_id": "benchmark",
        "chunk_id": f"chunk-{index}",
        "chunk_index": index,
        "page_num": index,
        "section_title": section,
        "text": text,
    }


def evaluate(store) -> dict:
    chunks = [chunk(i, title, text) for i, (title, text) in enumerate(SECTIONS, 1)]
    store.build_index("benchmark", chunks)
    ranks = []
    misses = []
    for query, target in QUERIES:
        hits = store.search("benchmark", query, top_k=5)
        rank = next((item["rank"] for item in hits if item["chunk_index"] == target), None)
        ranks.append(rank)
        if rank != 1:
            misses.append(
                {
                    "query": query,
                    "expected": target,
                    "rank": rank,
                    "first": hits[0]["chunk_index"] if hits else None,
                }
            )
    assert not store.search("benchmark", "qznonexistent")
    return {
        "queries": len(ranks),
        "top1": ranks.count(1),
        "hit_at_5": sum(bool(rank) for rank in ranks),
        "mrr_at_5": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 4),
        "top1_misses": misses,
    }


def timings(store, count: int, repeat: int) -> dict:
    rows = [
        chunk(
            i,
            "Results",
            f"Study{i} reports a comparison in sample {i % 80} using protocol {i % 9}. "
            "We measure precision and recall independently for each class. " * 2,
        )
        for i in range(1, count + 1)
    ]
    start = perf_counter()
    index = store.build_index("benchmark", rows)
    build = perf_counter() - start
    start = perf_counter()
    assert store.search("benchmark", "Study1")[0]["chunk_index"] == 1
    cold = perf_counter() - start
    report = {
        "chunks": count,
        "bytes": sum(
            path.stat().st_size for path in {Path(index["payload_path"]), Path(index["index_path"])}
        ),
        "repeats": repeat,
        "build_ms": round(1000 * build, 2),
        "first_search_ms": round(1000 * cold, 2),
    }
    for label in ("specific", "common"):
        samples = []
        for i in range(repeat):
            target = 1 + (37 * i) % count
            query = f"Study{target}" if label == "specific" else "precision recall"
            start = perf_counter()
            hits = store.search("benchmark", query, top_k=8)
            samples.append(1000 * (perf_counter() - start))
            assert hits and (label == "common" or hits[0]["chunk_index"] == target)
        report[label] = {
            "median_ms": round(median(samples), 4),
            "p95_ms": round(sorted(samples)[math.ceil(repeat * 0.95) - 1], 4),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chunks", type=int, default=2000, help="0 skips timing")
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()
    if not 0 <= args.chunks <= 20000 or not 1 <= args.repeat <= 5000:
        parser.error("Use 0..20000 chunks and 1..5000 repetitions")
    with use_test_runtime():
        from src.retrieval.bm25_store import BM25Store

        try:
            store = BM25Store()
            result = {"synthetic_keyword_retrieval": evaluate(store)}
            if args.chunks:
                result["timings"] = timings(store, args.chunks, args.repeat)
            output = json.dumps(result, indent=2, ensure_ascii=False)
            print(output)
            if args.output:
                args.output.parent.mkdir(exist_ok=True, parents=True)
                args.output.write_text(output + "\n", encoding="utf-8")
        finally:
            logging.shutdown()


if __name__ == "__main__":
    main()
