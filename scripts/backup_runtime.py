"""Create and verify a stopped PaperMate instance's data archive, or restore it to a new directory."""

from __future__ import annotations

import argparse
import sqlite3
import sys
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backup import check_backup, create_backup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("create", help="stop web and worker first")
    create.add_argument("--output", type=Path, help="new ZIP outside DATA_DIR (defaults to backups/)")
    verify = sub.add_parser("verify", help="check archive, file digests, database and foreign keys")
    verify.add_argument("archive", type=Path)
    restore = sub.add_parser("restore", help="verify and unpack into a NEW directory only")
    restore.add_argument("archive", type=Path)
    restore.add_argument("--to", required=True, type=Path)
    restore.add_argument(
        "--relocate-from",
        help="old absolute DATA_DIR (Windows or POSIX). Rebase active references to --to in the new copy only",
    )
    args = parser.parse_args()
    try:
        if args.action == "create":
            from config import settings

            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            output = args.output or ROOT / "backups" / f"papermate-{stamp}.zip"
            report = create_backup(settings, output)
            print(f"已创建并验证备份 {output}。含用户和论文数据，请妥善保管。")
        else:
            report = check_backup(
                args.archive, getattr(args, "to", None), relocate_from=getattr(args, "relocate_from", None)
            )
            if "relocated" in report:
                print(f"已恢复到新目录 {args.to.resolve()}，更新 {report['relocated']} 处文件引用。")
                print("尚未切换服务。请核对 DATA_DIR 及自定义子目录，使用新配置进行只读巡检。")
            elif args.action == "restore":
                print(f"已恢复到新目录 {args.to}。请停服后按原数据路径切换，未修改服务配置。")
    except (OSError, ValueError, sqlite3.Error, zipfile.BadZipFile, zlib.error, EOFError) as exc:
        print(f"操作失败。{exc}", file=sys.stderr)
        return 1
    print(f"校验通过。共 {report['papers']} 篇论文，{report['files']} 个文件，{report['bytes']} 字节。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
