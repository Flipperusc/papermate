"""Provision one local account from an interactive operator terminal."""

from __future__ import annotations

import argparse
import getpass
import sqlite3
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.auth_service import PASSWORD_MIN_LENGTH, provision_local_user


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username", help="local username, 3 to 32 characters")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        print("请在交互式终端运行，密码只能通过隐藏输入读取。", file=sys.stderr)
        return 2
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            password = getpass.getpass(f"输入新密码（至少 {PASSWORD_MIN_LENGTH} 位） ")
            if password != getpass.getpass("再次输入密码 "):
                raise ValueError("两次输入不一致，没有创建账户。")
        user = provision_local_user(args.username, password)
    except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
        print("已中止。请使用支持隐藏输入的交互式终端。", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (sqlite3.Error, OSError):
        print("无法创建账户，请检查数据库和数据目录权限。", file=sys.stderr)
        return 1
    print(f"已创建本地账户 {user['username']}。首次登录时会初始化工作区。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
