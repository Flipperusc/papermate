"""Cold backups of the configured PaperMate data tree. No application database imports."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import stat
import tempfile
import zipfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, BinaryIO

from src.restore_paths import relocate_snapshot

if TYPE_CHECKING:
    from config import Settings

FORMAT = "papermate-data-v1"
MANIFEST = "manifest.json"
BLOCK = 1024 * 1024


def _check_name(name: str) -> str:
    """Reject ambiguous names before writing on either supported OS."""
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or ":" in name
        or any(ord(ch) < 32 for ch in name)
        or PurePosixPath(name).is_absolute()
        or any(
            p in {"", ".", ".."} or p.endswith((" ", ".")) or PureWindowsPath(p).is_reserved()
            for p in name.split("/")
        )
    ):
        raise ValueError("备份中包含不安全的文件路径。")
    return name


def _linked(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def _inventory(config: Settings) -> dict[str, tuple[int, int, int]]:
    root = config.data_dir.resolve()
    files: dict[str, tuple[int, int, int]] = {}
    folders = {
        config.upload_dir,
        config.bm25_dir,
        config.chroma_dir,
        config.markdown_dir,
        config.mineru_output_dir,
    }
    log = config.log_dir.resolve()
    for directory in folders:
        folder = directory.resolve()
        if root not in folder.parents or _linked(directory) or folder == log or log in folder.parents:
            raise ValueError("运行目录应是 DATA_DIR 内独立的普通子目录。自定义外部目录需另行备份。")
        if not folder.exists():
            continue
        if not folder.is_dir():
            raise ValueError("运行目录配置有误。")
        pending = [folder]
        while pending:
            for path in pending.pop().iterdir():
                if _linked(path):
                    raise ValueError("运行目录含符号链接或联接点，请先核对备份范围。")
                if (
                    path == log
                    or path.name.casefold() in {"secrets.toml", ".git", ".streamlit"}
                    or path.name.casefold().startswith(".env")
                    or path.suffix.lower() in {".lock", ".tmp", ".log"}
                ):
                    continue
                if path.is_dir():
                    pending.append(path)
                    continue
                if path == config.db_path.resolve() or path.name in {
                    config.db_path.name + s for s in ("-shm", "-wal", "-journal")
                }:
                    continue
                info = path.stat()
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("数据目录包含特殊文件，请先核对。")
                key = _check_name(path.relative_to(root).as_posix())
                files[key] = (info.st_size, info.st_mtime_ns, info.st_ino)
    return files


def _stream(reader: BinaryIO, writer: BinaryIO | None = None) -> dict[str, str | int]:
    digest = hashlib.sha256()
    length = 0
    while data := reader.read(BLOCK):
        digest.update(data)
        length += len(data)
        if writer:
            writer.write(data)
    return {"size": length, "sha256": digest.hexdigest()}


def _readonly(database: Path) -> sqlite3.Connection:
    return sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)


def _check_db(path: Path) -> int:
    with closing(_readonly(path)) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite 完整性检查失败。")
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("快照存在未解决的外键引用。")
        return db.execute("SELECT COUNT(*) FROM papers").fetchone()[0]


def _save_snapshot(config: Settings, temp: Path, target: Path) -> None:
    root = config.data_dir.resolve()
    database = config.db_path.resolve()
    if not database.is_file() or root not in database.parents or _linked(config.db_path):
        raise ValueError("未找到 DATA_DIR 下的独立数据库，未创建任何数据库。")
    name = _check_name(database.relative_to(root).as_posix())
    snapshot = temp / "snapshot.sqlite"
    with closing(_readonly(database)) as original:
        version = original.execute("PRAGMA data_version").fetchone()
        if original.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='jobs'").fetchone():
            if original.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone():
                raise ValueError("存在运行中或被中断的任务。请等待完成或恢复任务，再停服备份。")
        inventory = _inventory(config)
        with closing(sqlite3.connect(snapshot)) as copy:
            original.backup(copy, pages=512)
            copy.execute("PRAGMA journal_mode=DELETE")
        files = {}
        with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            for key in [name, *sorted(inventory)]:
                path = snapshot if key == name else root / key
                if path.resolve() != path or _linked(path):
                    raise ValueError("打包期间文件路径发生变化。")
                with path.open("rb") as src, archive.open(f"data/{key}", "w", force_zip64=True) as dest:
                    files[key] = _stream(src, dest)
            manifest = {
                "format": FORMAT,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "database": name,
                "files": files,
            }
            archive.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, sort_keys=True))
        if _inventory(config) != inventory or original.execute("PRAGMA data_version").fetchone() != version:
            raise ValueError("备份期间数据有变化。请停止 Web 和 worker 后重新备份。")


def _manifest(archive: zipfile.ZipFile) -> tuple[str, dict]:
    if MANIFEST not in archive.namelist() or archive.getinfo(MANIFEST).file_size > 64 * BLOCK:
        raise ValueError("找不到有效的备份清单。")
    manifest = json.loads(archive.read(MANIFEST))
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError("无法识别备份版本。")
    db = _check_name(manifest.get("database"))
    entries = manifest.get("files")
    if not isinstance(entries, dict) or db not in entries:
        raise ValueError("备份清单缺少数据库。")
    expected = {MANIFEST}
    names = set()
    for name, details in entries.items():
        member = "data/" + _check_name(name)
        if name.casefold() in names or not isinstance(details, dict):
            raise ValueError("备份中存在重名文件或格式错误。")
        names.add(name.casefold())
        expected.add(member)
    if len(expected) != len(archive.infolist()) or set(archive.namelist()) != expected:
        raise ValueError("文件列表与备份清单不一致。")
    for name, details in entries.items():
        entry = archive.getinfo("data/" + name)
        if (
            entry.file_size != details.get("size")
            or stat.S_ISLNK(entry.external_attr >> 16)
            or entry.flag_bits & 1
            or entry.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
        ):
            raise ValueError("压缩包成员类型或大小异常。")
    return db, entries


def check_backup(
    archive_path: Path, restore_to: Path | None = None, *, relocate_from: str | None = None
) -> dict[str, int]:
    """Stream-verify every byte. Restore only into a new directory, after all checks."""
    changes = {}
    if relocate_from is not None and restore_to is None:
        raise ValueError("迁移只适用于恢复到新目录。")
    if restore_to is not None:
        if os.path.lexists(restore_to):
            raise FileExistsError("目标已存在，请另选新目录。")
        restore_to = restore_to.resolve()
        restore_to.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as archive:
        db, entries = _manifest(archive)
        parent = restore_to.parent if restore_to else None
        with tempfile.TemporaryDirectory(prefix=".papermate-check-", dir=parent) as temporary:
            staged = Path(temporary) / "data"
            size = sum(entry["size"] for entry in entries.values())
            required = size if restore_to else entries[db]["size"]
            if required > shutil.disk_usage(temporary).free:
                raise ValueError("磁盘空间不足。")
            for name, info in entries.items():
                with archive.open("data/" + name) as reader:
                    if restore_to or name == db:
                        target = staged / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open("xb") as writer:
                            actual = _stream(reader, writer)
                    else:
                        actual = _stream(reader)
                if actual != info:
                    raise ValueError("文件校验失败。请使用其他完整备份。")
            count = _check_db(staged / db)
            if restore_to:
                if relocate_from is not None:
                    changes["relocated"] = relocate_snapshot(
                        staged / db,
                        relocate_from,
                        restore_to,
                        set(entries) - {db},
                    )
                    if _check_db(staged / db) != count:
                        raise ValueError("迁移后论文数量不一致。")
                if os.path.lexists(restore_to):
                    raise FileExistsError("恢复目标已存在。")
                staged.rename(restore_to)
    return {"papers": count, "files": len(entries), "bytes": size, **changes}


def create_backup(config: Settings, output: Path) -> dict[str, int]:
    """Publish only a complete, verified snapshot and refuse to replace any file."""
    if os.path.lexists(output):
        raise FileExistsError("备份目标已存在，请另选文件名。")
    output = output.resolve()
    if output.is_relative_to(config.data_dir.resolve()):
        raise ValueError("备份目标必须在 DATA_DIR 之外。")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".papermate-save-", dir=output.parent) as td:
        temp = Path(td)
        archived = temp / "snapshot.zip"
        _save_snapshot(config, temp, archived)
        report = check_backup(archived)
        archived.chmod(0o600)
        # Windows rename refuses an existing file. POSIX rename would overwrite it.
        if os.name == "nt":
            archived.rename(output)
        else:
            os.link(archived, output)
        return report
