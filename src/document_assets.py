"""Authorized local file access and bounded PDF page rendering."""

from __future__ import annotations

import io
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.files import PDF_LOCK, paper_output_path, paper_upload_path
from src.paper_service import get_accessible_paper, load_images_json, paper_to_processed_pdf
from src.pdf_integrity import read_original, require_original

MAX_IMAGE_BYTES = 24 * 1024**2
MAX_ARCHIVE_BYTES = 150 * 1024**2
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def paper_file(paper: dict[str, Any], field: str) -> Path:
    """Validate the stored path against the configured root for that artifact."""
    source = paper.get(field)
    if not source:
        raise FileNotFoundError("没有可用文件。")
    if field == "save_path":
        path = paper_upload_path(source, str(paper["paper_id"]))
    elif field in {"markdown_path", "translated_markdown_path"}:
        path = paper_output_path(source, str(paper["paper_id"]))
        if path.suffix.lower() != ".md" or str(paper["paper_id"]) not in path.parts:
            raise ValueError("原文目录与论文不一致。")
    else:
        raise ValueError("不支持的文件类型。")
    if not path.is_file():
        raise FileNotFoundError("未找到论文文件。")
    return path


def _readable(user_id: int, paper_id: str) -> dict[str, Any]:
    paper = get_accessible_paper(paper_id, user_id)
    if not paper:
        raise PermissionError("论文已移除或无权读取。")
    return paper


def download_pdf(user_id: int, paper_id: str) -> bytes:
    return read_original(_readable(user_id, paper_id))


def download_markdown(user_id: int, paper_id: str, translated: bool = False) -> bytes | str:
    """Use the currently published file, falling back to chunks for older imports."""
    paper = _readable(user_id, paper_id)
    if translated:
        return paper_file(paper, "translated_markdown_path").read_bytes()
    try:
        return paper_file(paper, "markdown_path").read_bytes()
    except FileNotFoundError:
        return paper_to_processed_pdf(paper)["parsed_pdf"]["markdown"]


def download_image(user_id: int, paper_id: str, path: Path) -> bytes:
    if path not in available_images(_readable(user_id, paper_id)):
        raise PermissionError("插图已更新或无法下载，请刷新后重试。")
    return path.read_bytes()


@dataclass(frozen=True)
class PdfMatches:
    query: str
    pages: tuple[int, ...]
    through: int
    total: int


def _check_pdf(pdf: Any, page: int) -> None:
    if pdf.needs_pass or pdf.page_count < 1:
        raise ValueError("PDF 已加密或没有可预览的页面。")
    if not 1 <= page <= pdf.page_count:
        raise ValueError("页码超出范围。")


@contextmanager
def open_pdf(
    paper: dict[str, Any], page: int = 1, *, verified_copy_limit: int | None = None
) -> Iterator[Any]:
    """Serialize access to MuPDF within the web process, including deferred downloads."""
    import pymupdf

    path = paper_file(paper, "save_path")
    if verified_copy_limit is None:
        require_original(paper, cached=True)
        with PDF_LOCK, pymupdf.open(path) as pdf:
            _check_pdf(pdf, page)
            yield pdf
        return

    data = read_original(paper, limit=verified_copy_limit)
    with PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as pdf:
        _check_pdf(pdf, page)
        yield pdf


def mark_phrase(source: Any, phrase: str) -> Any:
    """Apply a green reader mark to a temporary open PDF, never the original file."""
    quads = source.search_for(_search_term(phrase), quads=True)
    if not quads or len(quads) > 32:
        raise ValueError("高亮原句未找到或匹配过多，请选择更明确的短语。")
    annot = source.add_highlight_annot(quads)
    annot.set_colors(stroke=(0.45, 0.89, 0.73))
    annot.update()
    return annot


def pdf_page_count(user_id: int, paper_id: str) -> int:
    """Count the original pages without needing a successful parse or OCR."""
    try:
        with open_pdf(_readable(user_id, paper_id)) as pdf:
            return pdf.page_count
    except RuntimeError as exc:
        raise ValueError("无法打开 PDF 原件，请检查文件是否完整。") from exc


def _search_term(query: str) -> str:
    cleaned = " ".join(query.split())
    if not 1 <= len(cleaned) <= 120 or "\x00" in cleaned:
        raise ValueError("请输入 1 至 120 个字符的 PDF 原文。")
    return cleaned


def find_pdf_pages(paper: dict[str, Any], query: str, *, start: int = 1, limit: int = 80) -> PdfMatches:
    """Search the original text layer only. Bound each interactive turn, including on long books."""

    query = _search_term(query)
    with open_pdf(paper, start) as pdf:
        found = []
        stop = min(pdf.page_count, start - 1 + max(1, min(80, limit)))
        deadline = time.monotonic() + 2.0
        for page in range(start, stop + 1):
            if pdf[page - 1].search_for(query):
                found.append(page)
            if time.monotonic() >= deadline:
                break
        return PdfMatches(query, tuple(found), page, pdf.page_count)


def pdf_text(paper: dict[str, Any], page: int) -> str:
    """Selectable text for a single original page. Never store it in the parsed paper."""

    with open_pdf(paper, page) as pdf:
        return pdf[page - 1].get_text("text", sort=True).strip()


def pdf_page(
    paper: dict[str, Any],
    page: int,
    width: int = 1200,
    *,
    highlight: str = "",
    rotation: int = 0,
    marks: tuple[str, ...] = (),
) -> tuple[bytes, int]:
    """Render a bounded, session-local preview. All annotations die with the in-memory document."""
    import pymupdf

    if rotation not in (0, 90, 180, 270):
        raise ValueError("请选择 90 度的整数倍。")
    with open_pdf(paper, page) as pdf:
        source = pdf[page - 1]
        for phrase in dict.fromkeys(marks):
            try:
                mark_phrase(source, phrase)
            except ValueError:
                # A replaced source can still be inspected alongside its saved comment.
                continue
        if highlight:
            quads = source.search_for(_search_term(highlight), quads=True)[:120]
            if quads:
                source.add_highlight_annot(quads)
        if rotation:
            source.set_rotation((source.rotation + rotation) % 360)
        longest = max(source.rect.width, source.rect.height, 1)
        scale = min(2200 / longest, max(320, min(width, 1800)) / max(1, source.rect.width))
        pixmap = source.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False, colorspace=pymupdf.csRGB)
        return pixmap.tobytes("png"), pdf.page_count


def available_images(paper: dict[str, Any]) -> list[Path]:
    paths = []
    for image in load_images_json(paper.get("images_json")):
        if not isinstance(image, dict) or not image.get("path"):
            continue
        try:
            path = paper_output_path(image["path"], str(paper["paper_id"]))
            if (
                str(paper["paper_id"]) in path.parts
                and path.suffix.lower() in IMAGE_TYPES
                and path.is_file()
                and path.stat().st_size <= MAX_IMAGE_BYTES
            ):
                paths.append(path)
        except (ValueError, OSError):
            continue
    return paths


def figure_preview(path: Path, *, max_width: int = 1000) -> bytes | None:
    """Render one local image as a bounded JPEG, without embedded metadata or HTML."""
    from PIL import Image, ImageOps

    try:
        if not (0 < path.stat().st_size <= MAX_IMAGE_BYTES):
            return None
        with Image.open(path, formats=("JPEG", "PNG", "WEBP", "GIF", "BMP")) as image:
            if image.width * image.height > 16_000_000:
                return None
            image.thumbnail((max_width, max_width), Image.Resampling.LANCZOS)
            picture = ImageOps.exif_transpose(image).convert("RGBA")
            flat = Image.new("RGB", picture.size, "white")
            flat.paste(picture, mask=picture.getchannel("A"))
            buffer = io.BytesIO()
            flat.save(buffer, format="JPEG", quality=86)
            return buffer.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        return None


def image_archive(user_id: int, paper_id: str) -> bytes:
    paths = available_images(_readable(user_id, paper_id))
    if sum(path.stat().st_size for path in paths) > MAX_ARCHIVE_BYTES:
        raise ValueError("图片合集过大，请逐张下载。")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as archive:
        for number, path in enumerate(paths, 1):
            archive.write(path, f"figure-{number:03d}{path.suffix.lower()}")
    return buffer.getvalue()
