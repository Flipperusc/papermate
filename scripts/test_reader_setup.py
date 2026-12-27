"""The desktop setup must stay in its own environment and fail closed on an incomplete bundle."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import setup_reader
from test_support import temporary_parent


def fail_setup(root: Path, expected: str, *, check: bool = False) -> None:
    with patch.object(setup_reader.subprocess, "run") as run:
        try:
            setup_reader.setup(root, check=check)
        except ValueError as error:
            assert expected in str(error), error
        else:
            raise AssertionError("setup did not stop")
        run.assert_not_called()


def check_bundle(root: Path) -> None:
    assert setup_reader.verify_wheels(root) is None
    fail_setup(root, "尚未安装", check=True)
    assert not (root / ".venv312").exists()
    wheel = root / "offline-wheels" / "reader-1-py3-none-any.whl"
    wheel.parent.mkdir()
    fail_setup(root, "不完整")
    data = b"synthetic, never installed"
    manifest = root / "PaperMate-Wheels.sha256"
    digest = hashlib.sha256(data).hexdigest()
    line = f"{digest}  {wheel.name}\n"
    manifest.write_text(line.replace(wheel.name, "../outside.whl"), encoding="ascii")
    fail_setup(root, "格式错误")
    manifest.write_text(line, encoding="ascii")
    fail_setup(root, "缺失")
    wheel.write_bytes(b"damaged")
    fail_setup(root, "校验失败")
    wheel.write_bytes(data)
    manifest.write_text(line * 2, encoding="ascii")
    fail_setup(root, "文件重复")
    manifest.write_text(line, encoding="ascii")
    assert setup_reader.verify_wheels(root) == wheel.parent
    venv_dir = root / ".venv312"
    venv_dir.mkdir()
    marker = venv_dir / "keep.txt"
    marker.write_bytes(b"untouched")
    fail_setup(root, "其他文件")
    assert marker.read_bytes() == b"untouched"
    python = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir()
    python.touch()
    cfg = venv_dir / "pyvenv.cfg"
    cfg.write_text("include-system-site-packages = true\n", encoding="utf8")
    fail_setup(root, "全局")
    cfg.write_text("include-system-site-packages = false\n", encoding="utf8")
    # No command is executed with the artificial interpreter or wheel.
    for check in (False, True):
        with (
            patch.dict(os.environ, {"PIP_TARGET": "outside", "PIP_PYTHON": "elsewhere"}),
            patch.object(setup_reader.subprocess, "run") as run,
        ):
            run.return_value.returncode = 0
            setup_reader.setup(root, check=check)
            calls = run.call_args_list
            assert all(c.args[0][0] == str(python) and c.kwargs["cwd"] == root for c in calls)
            installs = [c for c in calls if "install" in c.args[0]]
            assert len(installs) == (1 if check else 2)
            for install in installs:
                command = install.args[0]
                assert "--require-virtualenv" in command and "--no-index" in command
                assert "PIP_TARGET" not in install.kwargs["env"] and "PIP_PYTHON" not in install.kwargs["env"]
                if "--dry-run" not in command:
                    assert not check and str(wheel.parent) in command and "--only-binary=:all:" in command
        assert not (root / "data").exists() and marker.read_bytes() == b"untouched"
    (wheel.parent / "unexpected.whl").write_bytes(b"unlisted")
    fail_setup(root, "与清单不一致")


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory(dir=temporary_parent()) as tmp,
        patch.object(setup_reader.sys, "version_info", (3, 12, 0)),
    ):
        check_bundle(Path(tmp).resolve())
    print("Reader setup, offline manifest, corruption checks, pip isolation and local validation passed")
