"""Authorized local file access and bounded PDF page rendering."""

from __future__ import annotations

import io
import threading
import zipfile
from pathlib import Path
from typing import Any

from src.files import paper_output_path, paper_upload_path
from src.paper_service import get_accessible_paper, load_images_json, paper_to_processed_pdf

_PDF_LOCK = threading.Lock()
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
    return paper_file(_readable(user_id, paper_id), "save_path").read_bytes()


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


def pdf_page(paper: dict[str, Any], page: int, width: int = 1200) -> tuple[bytes, int]:
    """Render one page only. Do not share a PyMuPDF document between threads."""
    import pymupdf

    path = paper_file(paper, "save_path")
    with _PDF_LOCK, pymupdf.open(path) as pdf:
        if pdf.needs_pass or pdf.page_count < 1:
            raise ValueError("PDF 已加密或没有可预览的页面。")
        if not 1 <= page <= pdf.page_count:
            raise ValueError("页码超出范围。")
        source = pdf[page - 1]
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
