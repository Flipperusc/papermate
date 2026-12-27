"""Launch the web UI and worker together, on loopback, for local use."""

from __future__ import annotations

import argparse
import http.client
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO
from uuid import uuid4

import psutil

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"


@dataclass(frozen=True)
class LocalApp:
    port: int
    web: subprocess.Popen
    worker: subprocess.Popen
    instance_id: str

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.port}"

    def owns_listener(self) -> bool:
        """Check the web subprocess, including any Windows interpreter launcher."""
        root = psutil.Process(self.web.pid)
        for process in [root, *root.children(recursive=True)]:
            with suppress(psutil.NoSuchProcess):
                for conn in process.net_connections(kind="tcp4"):
                    if conn.status == psutil.CONN_LISTEN and conn.laddr == (HOST, self.port):
                        return True
        return False

    def check(self) -> None:
        for name, child in (("Streamlit", self.web), ("worker", self.worker)):
            if child.poll() is not None:
                raise RuntimeError(f"{name} 进程提前退出，退出码 {child.returncode}。请查看上方日志。")


def free_port(port: int) -> int:
    """Zero asks the OS for a free port. Never terminate an existing listener."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if os.name == "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((HOST, port))
        except OSError as exc:
            raise RuntimeError(f"本机端口 {port} 不可用。请用 --port 指定其他端口。") from exc
        return int(sock.getsockname()[1])


def stop_process(child: subprocess.Popen) -> None:
    """Stop only this launcher's process tree, including Windows venv launchers."""
    if child.stdin is not None:
        # Closing this private pipe also works for Windows venv launcher processes.
        with suppress(OSError):
            child.stdin.close()
        if child.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                child.wait(timeout=20)
    if child.poll() is not None:
        return
    try:
        descendants = psutil.Process(child.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    for proc in reversed(descendants):
        with suppress(psutil.NoSuchProcess):
            proc.terminate()
    try:
        if not descendants:
            child.terminate()
        child.wait(timeout=4)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=5)
    _, alive = psutil.wait_procs(descendants, timeout=3)
    for proc in alive:
        with suppress(psutil.NoSuchProcess):
            proc.kill()
    if alive:
        psutil.wait_procs(alive, timeout=3)


def healthy(port: int) -> bool:
    connection = http.client.HTTPConnection(HOST, port, timeout=1)
    try:
        connection.request("GET", "/_stcore/health")
        response = connection.getresponse()
        return response.status == 200 and response.read(16).strip() == b"ok"
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


@contextmanager
def local_app(
    port: int,
    *,
    env: dict[str, str],
    output: IO | None = None,
    poll_interval: float = 1.0,
    reload: bool = False,
    runtime_python: str = sys.executable,
) -> Iterator[LocalApp]:
    port = free_port(port)
    processes = []

    instance_id = uuid4().hex

    def start(*args: str, worker: bool = False) -> subprocess.Popen:
        process_env = dict(env, PAPERMATE_WORKER_INSTANCE=instance_id) if worker else env
        proc = subprocess.Popen(
            [runtime_python, "-u", *args],
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=process_env,
            stdin=subprocess.PIPE if worker else subprocess.DEVNULL,
        )
        processes.append(proc)
        return proc

    try:
        web = start(
            "-m",
            "streamlit",
            "run",
            "app.py",
            f"--server.address={HOST}",
            f"--server.port={port}",
            "--server.headless=true",
            f"--server.fileWatcherType={'auto' if reload else 'none'}",
        )
        deadline = time.monotonic() + 45
        while not healthy(port):
            if web.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("网页服务未能启动。请检查依赖、端口和上方日志。")
            time.sleep(0.2)
        worker = start(
            "scripts/worker.py", "--poll-interval", str(poll_interval), "--stop-on-eof", worker=True
        )
        yield LocalApp(port, web, worker, instance_id)
    finally:
        # Stop accepting new web actions before draining active worker jobs.
        for process in processes:
            stop_process(process)


def wait_for_worker(app: LocalApp, database: Path, started: int, timeout: float = 60) -> None:
    """Report readiness only after fresh database heartbeats from every lane."""
    from scripts.worker_health import JOB_TYPES, missing_lanes

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.check()
        try:
            if not missing_lanes(database, JOB_TYPES, since=started, instance_id=app.instance_id):
                return
        except sqlite3.OperationalError:
            # The worker may still be migrating the schema.
            pass
        time.sleep(0.25)
    raise RuntimeError("后台任务进程尚未就绪。请检查数据库迁移、目录权限和上方日志。")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="local port (default PAPERMATE_HOST_PORT or 8501)")
    parser.add_argument(
        "--offline", action="store_true", help="disable all external document/model providers"
    )
    parser.add_argument(
        "--preview", action="store_true", help="isolated offline trial, removed on normal exit"
    )
    parser.add_argument("--reload", action="store_true", help="watch UI files in development")
    parser.add_argument(
        "--open", action="store_true", help="open the local URL after web and worker readiness checks"
    )
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    if args.preview:
        from scripts.isolated_runtime import preview_env

        port = args.port if args.port is not None else 0
        if not 0 <= port <= 65535:
            parser.error("端口范围为 0 到 65535，0 表示随机空闲端口。")
        with tempfile.TemporaryDirectory(prefix="papermate-preview-") as temp:
            env = preview_env(Path(temp))
            return launch(
                port,
                env,
                Path(env["DATA_DIR"]) / "papermate.db",
                "临时体验 · 离线模式，退出时清除体验数据",
                args.reload,
                open_browser=args.open,
            )

    if args.offline:
        os.environ["PAPERMATE_OFFLINE"] = "1"
    from config import settings

    port = args.port if args.port is not None else settings.host_port
    if not 0 <= port <= 65535:
        parser.error("端口范围为 0 到 65535，0 表示随机空闲端口。")
    mode = "离线模式" if settings.offline else "按配置使用服务"
    return launch(
        port, dict(os.environ, PYTHONUTF8="1"), settings.db_path, mode, args.reload, open_browser=args.open
    )


def open_local_page(app: LocalApp) -> bool:
    """Only open this instance's loopback listener. Browser launch is optional."""
    try:
        return app.owns_listener() and webbrowser.open_new_tab(app.url)
    except (OSError, psutil.Error, webbrowser.Error):
        return False


def launch(
    port: int, env: dict[str, str], database: Path, mode: str, reload: bool, *, open_browser: bool = False
) -> int:
    def interrupted(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        started = int(time.time())
        with local_app(port, env=env, reload=reload) as app:
            wait_for_worker(app, database, started)
            if open_browser and not open_local_page(app):
                print("未能自动打开浏览器，请手动打开下方地址。", file=sys.stderr)
            print(f"PaperMate · {mode} · {app.url} · 按 Ctrl+C 同时停止网页和后台进程。", flush=True)
            while True:
                app.check()
                time.sleep(1)
    except KeyboardInterrupt:
        print("PaperMate 已停止。")
        return 0
    except (RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
