"""Pure document rendering and source-anchor alignment helpers."""

from __future__ import annotations

import hashlib
import html
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import nh3
from markdown_it import MarkdownIt


def normalize_markdown_image_ref(value: str) -> str:
    """Normalize a Markdown image reference for matching extracted images."""
    parts = str(value or "").split()
    return unquote(parts[0].strip("\"'").replace("\\", "/")) if parts else ""


def image_source_lookup(images: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Index extracted images by archive path, source path, and filename."""
    lookup: dict[str, dict[str, Any]] = {}
    for image in images or []:
        if not isinstance(image, dict):
            continue
        refs = list(image.get("source_paths") or [])
        for key in ("archive_name", "file_name"):
            value = image.get(key)
            if isinstance(value, str) and value.strip():
                refs.append(value)

        for ref in refs:
            normalized = normalize_markdown_image_ref(str(ref))
            if not normalized:
                continue
            lookup.setdefault(normalized, image)
            lookup.setdefault(Path(normalized).name, image)
    return lookup


def visual_kind_from_label(label: str) -> str:
    """Infer visual kind from a Markdown label."""
    label = str(label or "")
    if re.search(r"(?:表|table)", label, flags=re.IGNORECASE):
        return "table"
    if re.search(r"(?:图片|图|image|fig(?:ure)?\.?)", label, flags=re.IGNORECASE):
        return "image"
    if re.search(r"(?:公式|equation|formula)", label, flags=re.IGNORECASE):
        return "equation"
    return ""


def visual_label_image_index(label: str) -> int | None:
    """Return the visible image index encoded in a figure label."""
    match = re.search(
        r"(?:图片|图|image|fig(?:ure)?\.?)\s*(\d+)",
        str(label or ""),
        flags=re.IGNORECASE,
    )
    return int(match.group(1)) if match else None


def visual_image_is_table_only(image: dict[str, Any] | None) -> bool:
    """Return whether an extracted visual is a pure table screenshot."""
    if not image:
        return False
    kind = str(image.get("kind") or "").lower()
    source_kinds = {
        str(kind_value).lower() for kind_value in image.get("source_kinds") or [] if str(kind_value).strip()
    }
    return kind == "table" and "image" not in source_kinds


def visual_image_is_previewable(image: dict[str, Any] | None) -> bool:
    """Return whether a visual should be shown through inline image preview."""
    return bool(image) and not visual_image_is_table_only(image)


def markdown_for_display(
    markdown: str,
    images: list[dict[str, Any]] | None = None,
    figure: Callable[[dict[str, Any]], str | None] | None = None,
) -> str:
    """Resolve known figures using the trusted reader. Never embed an external URL."""
    image_by_ref = image_source_lookup(images)
    next_image_index = 1

    def placeholder_for_visual(label: str = "", image: dict[str, Any] | None = None) -> str:
        nonlocal next_image_index
        if visual_kind_from_label(label) == "table" or visual_image_is_table_only(image):
            return ""

        image_label = str(image.get("label") or "") if image else ""
        image_index = visual_label_image_index(label) or visual_label_image_index(image_label)
        if image_index is None:
            image_index = next_image_index
            next_image_index += 1
        else:
            next_image_index = max(next_image_index, image_index + 1)
        if figure and image:
            preview = figure(image)
            if preview is not None:
                return preview
        return f"**图片 {image_index} · 请在 PDF 中查看**"

    safe_markdown = markdown or ""
    safe_markdown = re.sub(
        r"!\[(?P<alt>[^\]]*)\]\(data:image[^)]*\)",
        lambda match: placeholder_for_visual(match.group("alt")),
        safe_markdown,
        flags=re.IGNORECASE,
    )

    def replace_data_uri_link(match: re.Match[str]) -> str:
        return placeholder_for_visual(match.group("label"))

    safe_markdown = re.sub(
        r"\[(?P<label>[^\]]*)\]\(data:image[^)]*\)",
        replace_data_uri_link,
        safe_markdown,
        flags=re.IGNORECASE,
    )
    safe_markdown = re.sub(
        r"\[(?P<label>[^\]]*(?:此处|图|表|公式|image|figure|table|equation|formula)[^\]]*)\]\(\[\[PM_(?:DOC_)?PROTECTED_\d+\]\]\)",
        replace_data_uri_link,
        safe_markdown,
        flags=re.IGNORECASE,
    )

    def replace_markdown_image(match: re.Match[str]) -> str:
        raw_target = match.group("target").strip().strip("\"'")
        normalized = normalize_markdown_image_ref(raw_target)
        image = image_by_ref.get(normalized) or image_by_ref.get(Path(normalized).name)
        return placeholder_for_visual(match.group("alt"), image)

    safe_markdown = re.sub(
        r"!\[(?P<alt>[^\]]*)\]\((?P<target>[^)]+)\)",
        replace_markdown_image,
        safe_markdown,
    )

    def replace_html_image(match: re.Match[str]) -> str:
        tag = match.group(0)
        src_match = re.search(r"\bsrc\s*=\s*[\"']?([^\"'>\s]+)", tag, flags=re.IGNORECASE)
        image = None
        if src_match:
            normalized = normalize_markdown_image_ref(src_match.group(1))
            image = image_by_ref.get(normalized) or image_by_ref.get(Path(normalized).name)
        return placeholder_for_visual("", image)

    safe_markdown = re.sub(
        r"<img\b[^>]*>",
        replace_html_image,
        safe_markdown,
        flags=re.IGNORECASE,
    )
    return safe_markdown.strip()


def chunk_anchor_id(chunk_id: Any) -> str:
    """Build a browser-safe anchor id for one chunk."""
    raw_chunk_id = str(chunk_id or "").strip()
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", raw_chunk_id).strip("-")
    if not safe_id:
        safe_id = hashlib.sha1(raw_chunk_id.encode("utf-8")).hexdigest()[:12]
    return f"pm-source-{safe_id}"


def chunk_anchor_html(chunk_id: Any, fallback: bool = False) -> str:
    """Return an HTML anchor marker for chunk-level source navigation."""
    anchor_id = html.escape(chunk_anchor_id(chunk_id), quote=True)
    fallback_attr = ' data-anchor-fallback="true"' if fallback else ""
    return f'<span id="{anchor_id}" class="pm-source-anchor"{fallback_attr}></span>'


def add_chunk_anchors_to_markdown(
    markdown: str,
    chunks: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Insert chunk anchors into Markdown, with page/order fallbacks for misses."""
    if not markdown or not chunks:
        return markdown, chunks

    normalized_markdown, offset_map = normalize_with_offsets(markdown)
    inserts_by_position: dict[int, list[str]] = {}
    missing_chunks: list[dict[str, Any]] = []
    matched_chunks: list[dict[str, Any]] = []
    next_search_start = 0

    for ordinal, chunk in enumerate(chunks):
        chunk_id = str(chunk.get("chunk_id") or "").strip()
        if not chunk_id:
            missing_chunks.append(chunk)
            continue

        match = find_chunk_anchor_match(normalized_markdown, offset_map, chunk, next_search_start)
        if match is None:
            missing_chunks.append(chunk)
            continue

        original_position, normalized_position = match
        # Preserve Markdown structure for headings, lists and table rows.
        line_start = markdown.rfind("\n", 0, original_position) + 1
        if markdown.startswith(("#", "|", ">", "- ", "* ", "<table", "$$"), line_start):
            original_position = line_start
        inserts_by_position.setdefault(original_position, []).append(chunk_anchor_html(chunk_id))
        matched_chunks.append(
            {
                "chunk": chunk,
                "position": original_position,
                "chunk_index": chunk_sort_index(chunk, ordinal),
                "page_num": chunk_page_num(chunk),
            }
        )
        next_search_start = min(len(normalized_markdown), max(next_search_start, normalized_position + 1))

    for ordinal, chunk in enumerate(missing_chunks):
        chunk_id = str(chunk.get("chunk_id") or "").strip()
        if not chunk_id:
            continue
        position = fallback_chunk_anchor_position(chunk, matched_chunks, ordinal)
        inserts_by_position.setdefault(position, []).append(chunk_anchor_html(chunk_id, fallback=True))

    parts: list[str] = []
    cursor = 0
    for position, anchors in sorted(inserts_by_position.items()):
        separate = position == 0 or markdown[position - 1] == "\n"
        parts.append(markdown[cursor:position])
        if separate and position > 1 and markdown[position - 2] != "\n":
            parts.append("\n")
        parts.extend(("".join(anchors), "\n\n" if separate else ""))
        cursor = position
    parts.append(markdown[cursor:])
    return "".join(parts), missing_chunks


def find_chunk_anchor_match(
    normalized_markdown: str,
    offset_map: list[int],
    chunk: dict[str, Any],
    search_start: int = 0,
) -> tuple[int, int] | None:
    """Return original and normalized positions for a chunk text match."""
    if not normalized_markdown or not offset_map:
        return None

    for candidate in chunk_search_candidates(str(chunk.get("text") or "")):
        normalized_candidate, _ = normalize_with_offsets(candidate)
        if len(normalized_candidate) < 24:
            continue

        match_position = normalized_markdown.find(normalized_candidate, max(0, search_start))
        if match_position < 0 and search_start > 0:
            match_position = normalized_markdown.find(normalized_candidate)
        if match_position >= 0:
            return offset_map[match_position], match_position
    return None


def fallback_chunk_anchor_position(
    chunk: dict[str, Any],
    matched_chunks: list[dict[str, Any]],
    ordinal: int,
) -> int:
    """Pick the nearest already-located source position for an unmatched chunk."""
    if not matched_chunks:
        return 0

    chunk_index = chunk_sort_index(chunk, ordinal)
    page_num = chunk_page_num(chunk)
    candidates = [
        matched for matched in matched_chunks if page_num is not None and matched.get("page_num") == page_num
    ]
    if not candidates:
        candidates = matched_chunks

    nearest = min(
        candidates,
        key=lambda matched: (
            abs(int(matched.get("chunk_index", 0)) - chunk_index),
            int(matched.get("chunk_index", 0)),
        ),
    )
    return max(0, int(nearest.get("position") or 0))


def chunk_sort_index(chunk: dict[str, Any], fallback: int = 0) -> int:
    """Return a numeric chunk order for fallback anchor placement."""
    value = chunk.get("chunk_index")
    try:
        return int(value)
    except (TypeError, ValueError):
        pass

    match = re.search(r"(?:chunk[_-])?(\d+)\s*$", str(chunk.get("chunk_id") or ""))
    if match:
        return int(match.group(1))
    return int(fallback)


def chunk_page_num(chunk: dict[str, Any]) -> int | None:
    """Return a numeric page value when the chunk has one."""
    try:
        page_num = int(chunk.get("page_num") or 0)
    except (TypeError, ValueError):
        return None
    return page_num if page_num > 0 else None


def normalize_with_offsets(text: str) -> tuple[str, list[int]]:
    """Normalize text for fuzzy position search while keeping original offsets."""
    normalized_chars: list[str] = []
    offset_map: list[int] = []
    previous_space = True

    for index, char in enumerate(text):
        if char.isspace():
            if not previous_space and normalized_chars:
                normalized_chars.append(" ")
                offset_map.append(index)
            previous_space = True
            continue

        normalized_chars.append(char.lower())
        offset_map.append(index)
        previous_space = False

    if normalized_chars and normalized_chars[-1] == " ":
        normalized_chars.pop()
        offset_map.pop()

    return "".join(normalized_chars), offset_map


def chunk_search_candidate(text: str) -> str:
    """Pick a stable searchable prefix from a chunk."""
    candidates = chunk_search_candidates(text)
    return candidates[0] if candidates else ""


def chunk_search_candidates(text: str) -> list[str]:
    """Build searchable snippets from several positions inside a chunk."""
    cleaned = clean_chunk_search_text(text)
    if not cleaned:
        return []

    candidates: list[str] = []
    seen: set[str] = set()

    def add_candidate(candidate: str) -> None:
        normalized_candidate, _ = normalize_with_offsets(candidate)
        if len(normalized_candidate) < 24:
            return
        if normalized_candidate in seen:
            return
        seen.add(normalized_candidate)
        candidates.append(candidate.strip())

    for length in (220, 160, 120, 80, 48):
        add_candidate(cleaned[: min(length, len(cleaned))])

    words = cleaned.split()
    if len(words) >= 8:
        for window_size in (36, 28, 20, 14, 10):
            if len(words) < window_size:
                continue
            starts = {
                0,
                max(0, len(words) // 4),
                max(0, len(words) // 2),
                max(0, len(words) - window_size),
            }
            for start in sorted(starts):
                add_candidate(" ".join(words[start : start + window_size]))
    else:
        for length in (160, 120, 80, 48):
            if len(cleaned) <= length:
                continue
            starts = {
                0,
                max(0, len(cleaned) // 4),
                max(0, len(cleaned) // 2),
                max(0, len(cleaned) - length),
            }
            for start in sorted(starts):
                add_candidate(cleaned[start : start + length])

    return candidates


def clean_chunk_search_text(text: str) -> str:
    """Remove generated display notices before source-position matching."""
    cleaned = str(text or "")
    cleaned = re.sub(r"\*\*(?:此处图片|姝ゅ鍥剧墖)\d+[^*]*\*\*", " ", cleaned)
    cleaned = re.sub(r"\[(?:此处含有图|姝ゅ鍚湁鍥?)[^\]]*\]\([^)]*\)", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# Only document markup belongs in the reader. Links may be followed explicitly.
# External images, scripts, CSS, form controls and arbitrary element IDs are removed.
DOCUMENT_TAGS = set(
    "p div span a br hr h1 h2 h3 h4 h5 h6 b i s u em strong del pre code kbd cite sup sub "
    "ol ul li table thead tbody tfoot caption tr th td blockquote details summary "
    "math mrow mi mn mo mtext mspace mfrac mroot msqrt msub msup msubsup mmultiscripts "
    "mtable mtr mtd munderover mover munder mstyle mfenced mpadded menclose".split()
)


def _math(expression: str, options: dict[str, Any]) -> str:
    from latex2mathml.converter import convert

    if len(expression) <= 3000 and expression.count("{") <= 120:
        try:
            return convert(expression, display="block" if options.get("display_mode") else "inline")
        except Exception:
            # Unsupported LaTeX should remain readable instead of breaking the whole paper.
            pass
    return f"<code>{html.escape(expression)}</code>"


def _safe_attribute(tag: str, attribute: str, value: str) -> str | None:
    if attribute == "id" and not re.fullmatch(r"pm-source-[a-zA-Z0-9_-]+", value):
        return None
    if attribute == "href" and not re.match(r"(?i)^(?:https?://|mailto:|#)", value):
        return None
    return value


@lru_cache(maxsize=1)
def _markdown_parser() -> MarkdownIt:
    """Configure once. Each render creates independent tokens, state and environment."""
    from mdit_py_plugins.dollarmath import dollarmath_plugin

    parser = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
    return parser.use(dollarmath_plugin, renderer=_math, allow_labels=False, double_inline=True)


def render_markdown(markdown: str) -> str:
    """Sanitize after Markdown/MathML conversion, including HTML from papers."""
    source = re.sub(r"<!--\s*page\s+(\d+)\s*-->", r'<span class="pm-sheet">第 \1 页</span>', markdown)
    markup = _markdown_parser().render(source)
    return nh3.clean(
        markup,
        tags=DOCUMENT_TAGS,
        attributes={
            "a": {"href", "title"},
            "span": {"id", "data-anchor-fallback"},
            "td": {"rowspan", "colspan"},
            "th": {"rowspan", "colspan", "scope"},
            "math": {"display", "xmlns"},
            "mi": {"mathvariant"},
            "mo": {"stretchy", "fence"},
            "mstyle": {"displaystyle", "scriptlevel"},
            "mspace": {"width"},
        },
        allowed_classes={"span": {"pm-source-anchor", "pm-sheet"}},
        url_schemes={"https", "http", "mailto"},
        attribute_filter=_safe_attribute,
    )
