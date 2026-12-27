"""Audit and clean PaperMate runtime files that SQLite no longer references."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings

PAPER_ID = r"[0-9a-f]{32}"
UPLOAD_NAME = re.compile(rf"^({PAPER_ID})(?:_.+)?\.pdf$", re.IGNORECASE)
INDEX_NAME = re.compile(rf"^({PAPER_ID})_(?:payloads\.json|bm25\.pkl)$", re.IGNORECASE)
OUTPUT_NAME = re.compile(rf"^({PAPER_ID})$", re.IGNORECASE)
# A new upload is staged before SQLite commit. Ignore all recently changed files.
GRACE_PERIOD = 3600


@dataclass(frozen=True)
class CleanupItem:
    """A runtime file or directory that can be removed safely."""

    path: Path
    kind: str
    reason: str
    size_bytes: int
    modified_ns: int


def format_bytes(size_bytes: int) -> str:
    """Return a compact human-readable size."""
    units = ("B", "KB", "MB", "GB")
    size = float(size_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size_bytes} B"


def load_paper_ids(db_path: Path) -> set[str]:
    """Refuse to guess when a DB is absent, incomplete, corrupt or newly created."""
    if not db_path.is_file():
        raise ValueError("数据库不存在，无法判断哪些文件仍在使用。")
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        if conn.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
            raise ValueError("数据库完整性检查失败，已停止清理。")
        rows = conn.execute(
            "SELECT paper_id,save_path,markdown_path,translated_markdown_path FROM papers"
        ).fetchall()
    if not rows:
        raise ValueError("数据库中没有论文记录，无法确认文件归属。")
    protected = set()
    for paper_id, *paths in rows:
        if not paper_id:
            raise ValueError("发现无效论文记录，已停止清理。")
        protected.add(str(paper_id).lower())
        # Legacy databases may reference a directory/filename with a different ID.
        for path in paths:
            if path:
                protected.update(re.findall(PAPER_ID, str(path).lower()))
    return protected


def plain_path(path: Path) -> bool:
    return not path.is_symlink() and path.absolute() == path.resolve()


def inspect_item(path: Path, kind: str, reason: str) -> CleanupItem | None:
    """Reject indirect paths and active writes, including within output trees."""
    try:
        if not plain_path(path):
            return None
        stat = path.stat()
        size = stat.st_size if path.is_file() else 0
        cutoff = time.time() - GRACE_PERIOD
        if kind != "cache" and stat.st_mtime >= cutoff:
            return None
        if path.is_dir():
            for root, directories, files in os.walk(path, onerror=_raise_walk_error):
                for name in directories + files:
                    child = Path(root) / name
                    if not plain_path(child):
                        return None
                    info = child.stat()
                    if kind != "cache" and info.st_mtime >= cutoff:
                        return None
                    if child.is_file():
                        if kind == "cache" and child.suffix not in {".pyc", ".pyo"}:
                            return None
                        size += info.st_size
        return CleanupItem(path, kind, reason, size, stat.st_mtime_ns)
    except FileNotFoundError:
        return None


def _raise_walk_error(error: OSError) -> None:
    raise error


def collect_python_cache() -> list[CleanupItem]:
    """Visit only source directories, never data, virtual environments or user folders."""
    items: list[CleanupItem] = []
    roots = [PROJECT_ROOT / root for root in ("src", "ui", "scripts")]
    candidates = [PROJECT_ROOT / "__pycache__"]
    for root in roots:
        if not root.is_dir() or not plain_path(root):
            continue
        for directory, subdirs, _ in os.walk(root):
            if "__pycache__" in subdirs:
                candidates.append(Path(directory) / "__pycache__")
            subdirs[:] = [
                d
                for d in subdirs
                if d != "__pycache__" and not d.startswith(".") and plain_path(Path(directory) / d)
            ]
    for path in candidates:
        if path.is_dir() and (item := inspect_item(path, "cache", "Python bytecode cache")):
            items.append(item)
    return items


def collect_cleanup_items(include_cache: bool = False) -> list[CleanupItem]:
    protected = load_paper_ids(settings.db_path)
    bases = (
        ("upload", settings.upload_dir, UPLOAD_NAME),
        ("bm25", settings.bm25_dir, INDEX_NAME),
        ("markdown", settings.markdown_dir, OUTPUT_NAME),
        ("mineru", settings.mineru_output_dir, OUTPUT_NAME),
    )
    candidates: dict[Path, CleanupItem] = {}
    for kind, base, pattern in bases:
        if not base.is_dir():
            continue
        if not plain_path(base) or PROJECT_ROOT.resolve() not in base.resolve().parents:
            raise ValueError("清理范围必须在项目内，且不能经过链接或重定向目录。")
        for path in base.iterdir():
            match = pattern.fullmatch(path.name)
            if not match or match[1].lower() in protected:
                continue
            if kind in {"upload", "bm25"} and not path.is_file():
                continue
            if kind in {"markdown", "mineru"} and not path.is_dir():
                continue
            if item := inspect_item(path, kind, "generated ID is unreferenced for this database"):
                candidates[path] = item
    if include_cache:
        candidates.update({item.path: item for item in collect_python_cache()})
    return sorted(candidates.values(), key=lambda item: str(item.path).lower())


def apply_cleanup(items: list[CleanupItem], include_cache: bool = False) -> int:
    """Recompute the plan. New candidates are never added during apply."""
    if not items:
        return 0
    current = set(collect_cleanup_items(include_cache))
    if not set(items).issubset(current):
        raise ValueError("候选文件或数据库已变化，请重新检查清单。")
    for item in items:
        path = item.path
        if not plain_path(path) or PROJECT_ROOT.resolve() not in path.resolve().parents:
            raise ValueError("路径已变化，已停止清理。")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    return len(items)


def print_report(items: list[CleanupItem], apply: bool) -> None:
    """Print a dry-run or applied cleanup report."""
    mode = "APPLY" if apply else "DRY-RUN"
    total_size = sum(item.size_bytes for item in items)
    print(f"{mode}: {len(items)} cleanup candidate(s), {format_bytes(total_size)} total")
    for item in items:
        relative = item.path.resolve().relative_to(PROJECT_ROOT.resolve())
        print(f"- [{item.kind}] {relative} ({format_bytes(item.size_bytes)})")
        print(f"  reason: {item.reason}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Clean PaperMate runtime files that are not referenced by SQLite."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="delete the reported files; default is dry-run only",
    )
    parser.add_argument(
        "--include-cache",
        action="store_true",
        help="also remove Python __pycache__ directories and bytecode files",
    )
    return parser.parse_args()


def main() -> int:
    """Run the cleanup audit and optional deletion."""
    args = parse_args()
    try:
        items = collect_cleanup_items(include_cache=args.include_cache)
        print_report(items, apply=args.apply)
        if args.apply:
            count = apply_cleanup(items, include_cache=args.include_cache)
            print(f"Removed {count} item(s).")
        else:
            print("No files deleted. Use --apply only after reviewing the list.")
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Cleanup stopped: {exc}", file=sys.stderr)
        return 2

    print("Chroma is managed separately by the index worker.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
