"""Fictional PDF used for the local preview and offline regression tests."""

from __future__ import annotations

from dataclasses import dataclass

from src.files import PDF_LOCK


@dataclass(frozen=True)
class ExampleStudy:
    """All values are invented to illustrate why denominators matter."""

    articles: int = 48
    questions: int = 120
    recall: int = 91
    seconds: int = 14


REPLICATION = ExampleStudy(articles=72, questions=180, recall=84, seconds=17)


def sample_pdf(
    title: str = "Paper trails and retrieval quality",
    *,
    illustrated: bool = False,
    study: ExampleStudy = ExampleStudy(),
) -> bytes:
    """A locally authored, fictional study with stable page numbers and searchable text."""
    import pymupdf

    pages = [
        [
            title,
            "Abstract",
            f"This fictional example compares keyword retrieval on a sample of {study.articles} short research articles.",
            "Each article has a title, a short summary and a reference list. We study how citations help readers.",
            "1 Introduction",
            "Readers often want to check a claim at its source. A page number reduces the time spent searching.",
            "2 Method",
            f"We built a small index and collected human annotations for {study.questions} questions. The baseline uses text only.",
        ],
        [
            "3 Results",
            f"The Marigold benchmark reaches {study.recall} percent recall on the held-out set of {study.questions} questions.",
            f"In this simulated study, the median lookup time was {study.seconds} seconds across {study.articles} articles.",
            "4 Conclusion",
            "Short papers benefit from accurate page anchors. The results are limited to this collection.",
        ],
    ]
    with PDF_LOCK, pymupdf.open() as pdf:
        ink, accent = (0.11, 0.18, 0.20), (0.07, 0.41, 0.35)
        for page_num, paragraphs in enumerate(pages, 1):
            page = pdf.new_page(width=595, height=650)
            page.draw_line((48, 42), (547, 42), color=accent, width=1.5)
            for number, line in enumerate(paragraphs):
                is_title = page_num == 1 and number == 0
                heading = line == "Abstract" or line[:1].isnumeric()
                page.insert_text(
                    (48, 82 + number * 58),
                    line,
                    fontsize=21 if is_title else 14 if heading else 10,
                    fontname="hebo" if is_title or heading else "tiro",
                    color=accent if heading else ink,
                )
            page.draw_line((48, 600), (547, 600), color=accent, width=0.7)
        if illustrated:
            with pymupdf.open() as chart:
                figure = chart.new_page(width=410, height=96)
                figure.insert_text((14, 24), "Marigold   /   Recall on the held-out set", fontsize=13)
                figure.draw_rect((14, 40, 390, 60), fill=(0.90, 0.94, 0.92), color=None)
                figure.draw_rect(
                    (14, 40, 14 + 376 * study.recall / 100, 60), fill=(0.07, 0.42, 0.36), color=None
                )
                figure.insert_text((14, 82), "0%", fontsize=10)
                figure.insert_text((6 + 376 * study.recall / 100, 82), f"{study.recall}%", fontsize=10)
                png = figure.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
                pdf[-1].insert_image((48, 384, 547, 501), stream=png)
        return pdf.tobytes(no_new_id=True)
