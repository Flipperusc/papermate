"""Inspect or maintain the optional SQLite library search accelerator on a stopped instance."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings
from src.db import get_db_connection, read_only_db
from src.library_search import configure_index, index_status, references_consistent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "build", "disable"), nargs="?", default="status")
    args = parser.parse_args()
    if not settings.db_path.is_file():
        print("未找到已有数据库。请先初始化 PaperMate。", file=sys.stderr)
        return 1
    try:
        if args.action == "status":
            with read_only_db() as db:
                state = index_status(db)
                print(f"论文库正文加速索引 · {state}")
            return 0 if state in {"enabled", "disabled"} else 1
        with get_db_connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone():
                print("请等待运行中的任务结束，再停服维护。", file=sys.stderr)
                db.rollback()
                return 1
            configure_index(db, enabled=args.action == "build")
            count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
            state = index_status(db)
            if state != ("enabled" if args.action == "build" else "disabled") or not references_consistent(
                db
            ):
                raise RuntimeError("无法验证索引状态。")
        print(f"论文库正文加速索引 · {state} · 现有片段 {count} 个。")
    except (OSError, sqlite3.Error, RuntimeError, ValueError) as exc:
        print(f"索引维护失败。请核对 SQLite 的 FTS5 trigram 支持和数据库状态。{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
