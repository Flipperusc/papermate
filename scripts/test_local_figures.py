"""Check local illustration extraction and rendering with a generated, offline PDF."""

import logging
import sys
from pathlib import Path

from test_support import sample_pdf, use_test_runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runtime = use_test_runtime()

from config import settings
from src.document_assets import available_images, figure_preview
from src.pdf_parser import parse_pdf
from ui.document import markdown_for_display, render_markdown
from ui.inline_figures import InlineFigures


def main():
    pdf = settings.upload_dir / "paper.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(sample_pdf(illustrated=True))
    assert pdf.read_bytes() == sample_pdf(illustrated=True)
    plain = parse_pdf(pdf, "without", include_images=False)
    assert not plain["images"] and "figure-" not in plain["markdown"]
    illustrated = parse_pdf(pdf, "paper", include_images=True)
    images = illustrated["images"]
    assert len(images) == 1 and images[0]["page_num"] == 2
    assert [p["text"] for p in plain["pages"]] == [p["text"] for p in illustrated["pages"]]
    paper = {"paper_id": "paper", "images_json": images}
    paths = available_images(paper)
    assert len(paths) == 1 and figure_preview(paths[0]).startswith(b"\xff\xd8")
    assert not figure_preview(pdf)
    assert not available_images(dict(paper, paper_id="different"))
    figures = InlineFigures(paper)
    source = (
        illustrated["markdown"]
        + '\n\n![remote](https://example.invalid/pixel.jpg)\n\n<img src="file:///local">'
    )
    markdown = markdown_for_display(source, images, figure=figures.mark)
    markup = figures.expand(render_markdown(markdown))
    assert markup.count("<img ") == 1 and 'src="data:image/jpeg;base64,' in markup
    assert "example.invalid" not in markup and "file:///" not in markup
    assert "第 2 页插图 1" in markup
    assert figures.mark(dict(images[0], path=pdf)) is None
    disguised = dict(images[0], label='"><a href="https://example.invalid">')
    marker = figures.mark(disguised)
    assert marker and "<a " not in figures.expand(marker)
    assert sum(bool(figures.mark(images[0])) for _ in range(20)) <= 14
    print("Local PDF, scoped inline previews, size bounds and escaped labels passed")


if __name__ == "__main__":
    try:
        main()
    finally:
        logging.shutdown()
        runtime.cleanup()
