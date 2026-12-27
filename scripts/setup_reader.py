"""Set up the local reader from a checkout or a verified wheel bundle, without opening a library."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READER = ("-c", "requirements.lock", "-r", "requirements-local.txt")
WHEEL = re.compile(r"([a-f0-9]{64})  ([\w.+-]+\.whl)", re.ASCII)


def verify_wheels(root: Path) -> Path | None:
    """An incomplete offline bundle must never silently switch to a network install."""
    folder = root / "offline-wheels"
    manifest = root / "PaperMate-Wheels.sha256"
    if not os.path.lexists(folder) and not os.path.lexists(manifest):
        return None
    if not folder.is_dir() or folder.resolve() != folder or not manifest.is_file():
        raise ValueError("离线安装文件不完整。请把压缩包全部解压到同一目录。")
    found = set()
    for line in manifest.read_text(encoding="ascii").splitlines():
        match = WHEEL.fullmatch(line)
        if not match or match[2].casefold() in found:
            raise ValueError("离线安装清单格式错误或文件重复。请重新解压原安装包。")
        expected, name = match.groups()
        found.add(name.casefold())
        path = folder / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"离线依赖缺失或路径异常，请重新解压安装包。文件为 {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"离线依赖校验失败，已停止安装。请重新解压 {name}")
    if not found or found != {p.name.casefold() for p in folder.iterdir()}:
        raise ValueError("离线依赖目录与清单不一致。请使用完整且未修改的安装包。")
    return folder


def prepare_environment(root: Path, *, check: bool) -> Path:
    env = root / ".venv312"
    if os.path.lexists(env) and (env.resolve() != env or not env.is_dir()):
        raise ValueError("目标 .venv312 必须是项目目录里的普通文件夹。")
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    config = env / "pyvenv.cfg"
    if not config.exists():
        if check:
            raise ValueError("尚未安装。请先运行 PaperMate-Setup.cmd。")
        if env.exists() and any(env.iterdir()):
            raise ValueError(".venv312 内有其他文件。请将项目解压到新目录再安装，已有目录未改动。")
        print("正在为此目录创建独立的 Python 环境…", flush=True)
        subprocess.run([sys.executable, "-I", "-m", "venv", str(env)], cwd=root, check=True)
    if not python.is_file() or not config.is_file() or config.resolve() != config:
        raise ValueError("项目环境不完整。请在新目录重新安装并保留原资料库。")
    if not re.search(
        r"^include-system-site-packages\s*=\s*false\s*$",
        config.read_text(encoding="utf-8"),
        re.MULTILINE | re.IGNORECASE,
    ):
        raise ValueError("此环境能访问全局软件包，请在新目录创建独立环境。")
    probe = (
        "import sys;from pathlib import Path;"
        "sys.exit(0 if sys.version_info[:2]==(3,12) and sys.prefix!=sys.base_prefix "
        "and Path(sys.prefix).resolve()==Path(sys.argv[1]) else 1)"
    )
    if subprocess.run([str(python), "-I", "-c", probe, str(env)], cwd=root).returncode:
        raise ValueError("请使用独立的 Python 3.12 虚拟环境。现有环境未被替换。")
    return python


def setup(root: Path, *, check: bool = False) -> None:
    if sys.version_info[:2] != (3, 12):
        raise ValueError("请使用 Python 3.12，可在 Windows 运行 py -3.12 scripts\\setup_reader.py。")
    root = root.resolve()
    wheels = None if check else verify_wheels(root)
    if wheels and os.name == "nt" and sys.maxsize < 2**32:
        raise ValueError("请使用 64 位 Python 3.12。")
    python = prepare_environment(root, check=check)
    # Do not inherit pip target folders or alternate interpreters from a developer shell.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PIP_")}
    env["PIP_CONFIG_FILE"] = os.devnull
    pip = [
        str(python),
        "-I",
        "-m",
        "pip",
        "--require-virtualenv",
        "--disable-pip-version-check",
        "--no-input",
    ]
    if not check:
        options = ["--no-index", "--find-links", str(wheels), "--no-cache-dir"] if wheels else []
        print("离线文件已核对，正在安装阅读版…" if wheels else "正在联网安装本地阅读版依赖…", flush=True)
        subprocess.run(
            [*pip, "install", "--only-binary=:all:", "--quiet", *options, *READER],
            cwd=root,
            env=env,
            check=True,
        )
    print("正在检查依赖版本及 PDF 阅读组件…", flush=True)
    for command in (
        [*pip, "install", "--quiet", "--dry-run", "--no-index", *READER],
        [*pip, "check"],
        [str(python), "-I", "-c", "import streamlit, pymupdf, nh3, psutil, PIL, markdown_it, latex2mathml"],
    ):
        subprocess.run(command, cwd=root, env=env, check=True)
    print("PaperMate 阅读版已就绪。安装检查没有启动应用或修改论文库。")
    if os.name == "nt":
        print("临时体验请双击 PaperMate-Preview.cmd。日常使用请双击 PaperMate-Local.cmd。")
    else:
        print("临时体验可运行 .venv312/bin/python scripts/run_local.py --preview")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="only check the environment, without network access"
    )
    args = parser.parse_args()
    try:
        setup(ROOT, check=args.check)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except subprocess.CalledProcessError:
        print("阅读版环境未就绪。请检查上方提示、磁盘空间及 Python 3.12 安装，再重试。", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("安装已中断。可以重新运行安装程序。", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
