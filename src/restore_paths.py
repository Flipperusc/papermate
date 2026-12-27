"""Rebase known file references in a verified, still-private restore directory.

Do not import application settings here. Reading the live database, consulting
the old location or resolving a foreign Windows path on Linux would be unsafe.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any

from src.files import is_paper_id

PAPER_FIELDS = ("save_path", "markdown_path", "translated_markdown_path", "content_list_path")
JOB_FIELDS = ("save_path", "markdown_path", "translated_markdown_path", "input_md_path", "output_md_path")


class PathMapping:
    def __init__(self, original: str, target: Path, files: set[str]):
        if not original or "\x00" in original:
            raise ValueError("请提供备份时 DATA_DIR 的完整绝对路径。")
        self.root: PurePath = (
            PureWindowsPath(original) if PureWindowsPath(original).drive else PurePosixPath(original)
        )
        if (
            not self.root.is_absolute()
            or ".." in self.root.parts
            or self.root.parent == self.root
            or (isinstance(self.root, PureWindowsPath) and len(self.root.drive) != 2)
            or (isinstance(self.root, PurePosixPath) and "\\" in original)
        ):
            raise ValueError("请提供备份时 DATA_DIR 的完整绝对路径，不能是盘符或根目录。")
        self.target = target
        self.files = files
        self.changes = 0

    def convert(
        self,
        value: str,
        pid: str,
        *,
        upload: bool = False,
        required: bool = True,
    ) -> str:
        if not isinstance(value, str) or "\x00" in value:
            raise ValueError("文件引用格式异常。")
        source = type(self.root)(value)
        if not source.is_relative_to(self.root) or ".." in source.parts:
            raise ValueError("存在原 DATA_DIR 之外的文件引用，请确认原目录和备份范围。")
        relative = source.relative_to(self.root)
        if len(relative.parts) < 2 or any("\\" in p or ":" in p for p in relative.parts):
            raise ValueError("迁移后的文件路径无效。")
        if upload:
            matches = relative.suffix.lower() == ".pdf" and (
                relative.stem == pid or relative.stem.startswith(pid + "_")
            )
        else:
            matches = pid in relative.parts[1:-1]
        if not is_paper_id(pid) or not matches:
            raise ValueError("文件路径与论文编号不一致，请检查备份。")
        if required and relative.as_posix() not in self.files:
            raise ValueError("备份缺少论文引用的文件，请先核查原资料库。")
        dest = self.target.joinpath(*relative.parts)
        if not dest.is_relative_to(self.target):
            raise ValueError("文件引用超出了恢复目录。")
        self.changes += int(str(dest) != value)
        return str(dest)

    def metadata(self, raw: str, pid: str, *, paper: bool = False) -> str:
        """Only alter file locators. Captions, extracted text and archive member names are evidence."""
        if not raw:
            return raw
        items = json.loads(raw)
        if not isinstance(items, list):
            raise ValueError("图片或表格元数据格式异常。")
        changed = False
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in ("path", "image_path", "img_path"):
                path = item.get(key)
                if not isinstance(path, str) or not path:
                    continue
                if not (PureWindowsPath(path).is_absolute() or PurePosixPath(path).is_absolute()):
                    if paper and key == "path":
                        raise ValueError("资料库含相对图片路径，请先确认图片来源。")
                    continue
                item[key] = self.convert(path, pid)
                changed = True
        return json.dumps(items, ensure_ascii=False) if changed else raw


def relocate_snapshot(database: Path, original: str, target: Path, files: set[str]) -> int:
    """Only called after verifying the archive and before publishing the restored tree."""
    paths = PathMapping(original, target, files)
    with closing(sqlite3.connect(database.as_uri() + "?mode=rw", uri=True)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.execute("BEGIN IMMEDIATE")
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if not {"papers", "chunks", "jobs"} <= tables:
            raise ValueError("当前备份缺少必要表，请按原路径恢复。")
        if conn.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone():
            raise ValueError("备份中仍有运行中的任务，无法迁移。")
        for row in conn.execute(
            "SELECT paper_id,save_path,markdown_path,translated_markdown_path,content_list_path,images_json FROM papers"
        ):
            pid = row["paper_id"]
            if not pid or not row["save_path"]:
                raise ValueError("有论文缺少原始 PDF 路径。")
            values = [
                paths.convert(row[field], pid, upload=field == "save_path") if row[field] else row[field]
                for field in PAPER_FIELDS
            ]
            conn.execute(
                """UPDATE papers SET save_path=?,markdown_path=?,translated_markdown_path=?,
                   content_list_path=?,images_json=? WHERE paper_id=?""",
                (*values, paths.metadata(row["images_json"], pid, paper=True), pid),
            )

        for row in conn.execute(
            """SELECT paper_id,chunk_id,images_json,tables_json FROM chunks
               WHERE images_json NOT IN ('','[]') OR tables_json NOT IN ('','[]')"""
        ):
            images = paths.metadata(row["images_json"], row["paper_id"])
            tables_json = paths.metadata(row["tables_json"], row["paper_id"])
            if (images, tables_json) != (row["images_json"], row["tables_json"]):
                conn.execute(
                    "UPDATE chunks SET images_json=?, tables_json=? WHERE chunk_id=?",
                    (images, tables_json, row["chunk_id"]),
                )

        # Failed or canceled jobs may be retried. Old output records are
        # historical facts, never inputs to a worker, and are left untouched.
        for row in conn.execute(
            """SELECT job_id,paper_id,payload_json,status FROM jobs WHERE paper_id IS NOT NULL
               AND status IN ('queued','failed','canceled')"""
        ):
            payload: dict[str, Any] = json.loads(row["payload_json"] or "{}")
            if not isinstance(payload, dict):
                raise ValueError("待恢复的任务参数无效。")
            changed = False
            for field in JOB_FIELDS:
                if payload.get(field):
                    payload[field] = paths.convert(
                        payload[field],
                        row["paper_id"],
                        upload=field == "save_path",
                        required=row["status"] == "queued" and field != "output_md_path",
                    )
                    changed = True
            if changed:
                conn.execute(
                    "UPDATE jobs SET payload_json=? WHERE job_id=?",
                    (json.dumps(payload, ensure_ascii=False), row["job_id"]),
                )
    return paths.changes
