"""Start the real loopback web and worker via the public CLI and exercise interrupt cleanup."""

from __future__ import annotations

import logging
import signal
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import psutil
from test_support import use_test_runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
runtime = use_test_runtime()

from config import settings
from scripts import run_local
from scripts.worker_health import JOB_TYPES, missing_lanes


def check_launch(preview: bool) -> None:
    assert settings.db_path.is_relative_to(Path(runtime.name))
    real_wait = run_local.wait_for_worker
    instance = None
    target = None
    processes: list[psutil.Process] = []
    messages = []

    def verify_ready(app, database, started):
        nonlocal instance, target
        target = database
        if preview:
            assert target != settings.db_path and target.parent.parent.name.startswith("papermate-preview-")
        else:
            assert target == settings.db_path
        real_wait(app, database, started)
        assert app.owns_listener() and run_local.healthy(app.port)
        assert not missing_lanes(database, JOB_TYPES, since=started)
        instance = app
        for child in (app.web, app.worker):
            root = psutil.Process(child.pid)
            processes.extend([root, *root.children(recursive=True)])

    def interrupt_on_ready(message, **_kwargs):
        messages.append(message)
        if instance and instance.url in message:
            raise KeyboardInterrupt

    previous = signal.getsignal(signal.SIGTERM)
    try:
        with (
            patch.object(
                sys,
                "argv",
                [
                    "scripts/run_local.py",
                    "--preview" if preview else "--offline",
                    "--port",
                    "0",
                    *(["--open"] if preview else []),
                ],
            ),
            patch.object(run_local, "wait_for_worker", side_effect=verify_ready),
            patch.object(run_local.webbrowser, "open_new_tab", return_value=True) as open_tab,
            patch.object(run_local, "print", side_effect=interrupt_on_ready, create=True),
        ):
            assert run_local.main() == 0, messages
    finally:
        signal.signal(signal.SIGTERM, previous)

    assert instance and "离线模式" in messages[0] and "已停止" in messages[-1]
    if preview:
        open_tab.assert_called_once_with(instance.url)
    else:
        open_tab.assert_not_called()
    assert instance.web.poll() is not None and instance.worker.poll() == 0
    assert target
    if preview:
        assert "临时体验" in messages[0] and not target.parent.parent.exists()
    else:
        assert missing_lanes(target, JOB_TYPES, instance_id=instance.instance_id) == JOB_TYPES
    assert not run_local.healthy(instance.port)
    _, alive = psutil.wait_procs(processes, timeout=5)
    assert not alive, "A process launched by PaperMate did not exit"


def main() -> None:
    with (
        patch.object(run_local.LocalApp, "owns_listener", return_value=False),
        patch.object(run_local.webbrowser, "open_new_tab") as open_tab,
    ):
        assert not run_local.open_local_page(run_local.LocalApp(8501, Mock(), Mock(), "unowned"))
        open_tab.assert_not_called()
    check_launch(False)
    before = settings.db_path.read_bytes()
    check_launch(True)
    assert settings.db_path.read_bytes() == before
    print("Loopback launcher, isolated preview, current lane heartbeats and interrupt cleanup passed")


if __name__ == "__main__":
    try:
        main()
    finally:
        logging.shutdown()
        runtime.cleanup()
