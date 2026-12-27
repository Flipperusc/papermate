"""Collect visible embedded raster figures while extracting a text PDF locally."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.files import atomic_writer, contained_path


class LocalFigures:
    """Bound extraction work, skip icons and repeated resources, and never fetch URLs."""

    MAX_FIGURES = 48
    MAX_BYTES = 64 * 1024**2
    MAX_PIXELS = 12_000_000
    MAX_CANDIDATES = 512

    def __init__(self, directory: Path):
        self.directory = directory
        self.images: list[dict[str, Any]] = []
        self._seen: set[int] = set()
        self._remaining = self.MAX_BYTES
        self._candidates = self.MAX_CANDIDATES

    def collect(self, page: Any) -> list[str]:
        """List local Markdown references for the end of this page. Text is always the priority."""
        refs = []
        if self._candidates <= 0 or len(self.images) >= self.MAX_FIGURES:
            return refs
        try:
            resources = page.get_images(full=True)
        except (ValueError, RuntimeError):
            return refs
        for resource in resources:
            if self._candidates <= 0 or len(self.images) >= self.MAX_FIGURES or self._remaining <= 0:
                break
            self._candidates -= 1
            xref, _mask, width, height = resource[:4]
            if (
                xref in self._seen
                or not xref
                or min(width, height) < 48
                or not 20000 <= width * height <= self.MAX_PIXELS
            ):
                continue
            try:
                # Some PDFs reuse one image dictionary across all pages.
                bbox = page.get_image_bbox(resource)
                if bbox.is_infinite or bbox.is_empty or not bbox.intersects(page.rect):
                    continue
                self._seen.add(xref)
                info = page.parent.extract_image(xref)
                if not info or info["ext"] not in {"png", "jpg", "jpeg", "webp", "bmp"}:
                    continue
                data = info["image"]
                if not data or len(data) > min(12 * 1024**2, self._remaining):
                    continue
                number = len(self.images) + 1
                name = f"figures/figure-{number:03d}.{info['ext']}"
                path = contained_path(self.directory / name, self.directory)
                with atomic_writer(path, binary=True) as output:
                    output.write(data)
            except (OSError, RuntimeError, ValueError, KeyError):
                continue
            label = f"第 {page.number + 1} 页插图 {number}"
            self.images.append(
                {
                    "path": str(path),
                    "file_name": path.name,
                    "archive_name": name,
                    "source_paths": [name],
                    "kind": "image",
                    "page_num": page.number + 1,
                    "label": label,
                    "width": width,
                    "height": height,
                }
            )
            self._remaining -= len(data)
            refs.append(f"![{label}]({name})")
        return refs
