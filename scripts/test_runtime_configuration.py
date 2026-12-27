"""Local and container configuration, closed signup, probes and process ownership."""

from __future__ import annotations

import json
import logging
import secrets
import socket
import subprocess
import sys
import time
import tomllib
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import yaml
from test_support import isolated_env, use_test_runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
runtime = use_test_runtime()

from config import settings
from scripts import provision_user
from scripts.run_local import HOST, free_port
from scripts.worker_health import missing_lanes
from src.auth_service import authenticate_user
from src.db import get_db_connection, init_db
from src.job_service import JOB_TYPES, mark_worker_online
from src.logger import BoundedFileHandler, RedactingFormatter


def process(args: list[str], **environment: str) -> str:
    env = isolated_env(Path(runtime.name) / "subprocess")
    env.update(environment)
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=env,
        encoding="utf-8",
        capture_output=True,
        check=True,
        timeout=20,
    ).stdout


def test_retrieval_imports() -> None:
    # A running app has already imported most modules. Test both entry
    # points in fresh interpreters so an import cycle cannot hide in the cache.
    process(
        [
            "-c",
            """
import sys
from src.vector_store import VectorStore
from src import retrieval
from src.retrieval import HybridRetriever, VectorRetriever
assert HybridRetriever and VectorRetriever and VectorStore
assert all(name in dir(retrieval) and getattr(retrieval, name) is not None for name in retrieval.__all__)
assert not hasattr(retrieval, 'not_a_public_symbol')
assert 'chromadb' not in sys.modules
""",
        ]
    )
    process(
        [
            "-c",
            """
import sys
from src.retrieval import RETRIEVAL_INDEX_VERSION
assert RETRIEVAL_INDEX_VERSION and 'config' not in sys.modules
from src.retrieval import BM25Store
from src.retrieval.bm25_store import BM25Store as Direct
assert BM25Store is Direct
assert not {'src.retrieval.hybrid_retriever', 'src.vector_store', 'src.embedding_client', 'chromadb'} & sys.modules.keys()
""",
        ]
    )


def test_configuration() -> None:
    # Exercise the same alias problem even where Windows 8.3 names are disabled.
    probe = """
import os, sys, tempfile
from pathlib import Path
sys.path.insert(0, 'scripts')
from test_support import use_test_runtime
root = Path(tempfile.gettempdir())
tempfile.tempdir = str(root / 'child' / '..')
(root / 'child').mkdir(exist_ok=True)
with use_test_runtime() as folder:
    from config import settings
    assert Path(folder) == Path(folder).resolve()
    assert settings.db_path.is_relative_to(Path(folder))
    assert settings.log_dir.is_relative_to(Path(folder))
    assert 'RAG_TEST_CONTAMINATION' not in os.environ
    assert settings.offline and not settings.deepseek_api_key
"""
    alias_root = Path(runtime.name) / "alias"
    alias_root.mkdir()
    process(
        ["-c", probe],
        TEMP=str(alias_root),
        TMP=str(alias_root),
        TMPDIR=str(alias_root),
        RAG_TEST_CONTAMINATION="unexpected",
        DEEPSEEK_API_KEY="fixture",
    )
    check = """from config import settings as s
import json
print(json.dumps([s.allow_registration,s.password_min_length,s.pdf_parse_provider,
                  bool(s.deepseek_api_key),bool(s.embedding_api_key),s.vlm_enabled,s.translation_enabled]))
"""
    fake_key = secrets.token_urlsafe(21)
    env = {
        "APP_ENV": "production",
        "MINERU_API_TOKEN": fake_key,
        "DEEPSEEK_API_KEY": fake_key,
        "EMBEDDING_API_KEY": fake_key,
        "VLM_API_KEY": fake_key,
        "PDF_PARSE_PROVIDER": "auto",
        "TRANSLATION_ENABLED": "1",
        "VLM_ENABLED": "1",
    }
    assert json.loads(process(["-c", check], **env)) == [False, 12, "pymupdf", False, False, False, False]
    enabled = json.loads(
        process(["-c", check], **env, PAPERMATE_OFFLINE="0", PAPERMATE_ALLOW_REGISTRATION="1")
    )
    assert enabled == [True, 12, "mineru", True, True, True, True]
    for provider, alias in (("zhipu", "ZHIPU_API_KEY"), ("openai", "OPENAI_API_KEY")):
        for key in (alias, "EMBEDDING_API_KEY"):
            flags = {
                "PAPERMATE_OFFLINE": "0",
                "EMBEDDING_ENABLED": "0",
                "DEEPSEEK_API_KEY": fake_key,
                "EMBEDDING_PROVIDER": provider,
                key: fake_key,
            }
            assert json.loads(process(["-c", check], **flags))[3:5] == [True, False]
    local = json.loads(process(["-c", check], PAPERMATE_OFFLINE="0", PDF_PARSE_PROVIDER="auto"))
    assert local[:3] == [True, 8, "pymupdf"]
    report = process(["scripts/doctor_backend.py", "--json", "--strict"], **env)
    assert fake_key not in report and json.loads(report)["status"] == "ok"


def test_operator() -> None:
    value = secrets.token_urlsafe(24)
    out = StringIO()
    with (
        patch.object(sys, "argv", ["provision_user.py", "researcher"]),
        patch.object(sys.stdin, "isatty", return_value=True) as tty,
        patch.object(
            provision_user.getpass, "getpass", side_effect=[value, "different", value, value, value, value]
        ),
        redirect_stderr(out),
        redirect_stdout(out),
    ):
        assert provision_user.main() == 1
        assert not authenticate_user("researcher", value)
        assert provision_user.main() == 0 and authenticate_user("researcher", value)
        assert provision_user.main() == 1
        tty.return_value = False
        assert provision_user.main() == 2
    assert value not in out.getvalue()


def test_process_checks() -> None:
    assert missing_lanes(settings.db_path, JOB_TYPES) == JOB_TYPES
    assert not settings.db_path.exists()
    init_db()
    mark_worker_online(("parse",))
    assert missing_lanes(settings.db_path, JOB_TYPES) == JOB_TYPES - {"parse"}
    mark_worker_online(None)
    assert not missing_lanes(settings.db_path, JOB_TYPES)
    assert missing_lanes(settings.db_path, JOB_TYPES, since=int(time.time()) + 120) == JOB_TYPES
    with get_db_connection() as conn:
        conn.execute("UPDATE worker_presence SET last_seen=datetime('now','-120 seconds') WHERE lane='index'")
    assert missing_lanes(settings.db_path, JOB_TYPES) == {"index"}
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        try:
            free_port(port)
        except RuntimeError:
            pass
        else:
            raise AssertionError("An occupied port must be refused")
        assert sock.getsockname() == (HOST, port)


def test_rotating_log() -> None:
    directory = Path(runtime.name) / "rotating"
    handlers = [BoundedFileHandler(directory / "app.log", 180, 2) for _ in range(2)]
    token = secrets.token_hex(18)
    for handler in handlers:
        handler.setFormatter(RedactingFormatter("%(message)s"))
    for i in range(45):
        handlers[i % 2].emit(
            logging.LogRecord(
                "example",
                logging.WARNING,
                "test",
                1,
                "中文 %s token=%s",
                (i, token),
                None,
            )
        )
    files = [directory / name for name in ("app.log", "app.log.1", "app.log.2")]
    assert all(0 < f.stat().st_size <= 180 for f in files)
    assert not (directory / "app.log.3").exists()
    assert "中文 44" in files[0].read_text(encoding="utf-8")
    assert all(token not in f.read_text(encoding="utf-8") for f in files)
    with patch.object(Path, "mkdir", side_effect=PermissionError()), redirect_stderr(StringIO()) as err:
        handlers[0].emit(logging.LogRecord("error", logging.WARNING, "", 1, "%s", (token,), None))
        assert "unavailable" in err.getvalue() and token not in err.getvalue()


def test_deployment_files() -> None:
    with (ROOT / ".streamlit/config.toml").open("rb") as f:
        streamlit = tomllib.load(f)
    assert streamlit["server"]["address"] == HOST and streamlit["server"]["enableXsrfProtection"]
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    web, worker = compose["papermate"], compose["papermate-worker"]
    assert "ports" not in worker and web["ports"][0].startswith("127.0.0.1:")
    assert all(s["environment"]["APP_ENV"] == "production" for s in compose.values())
    assert web["volumes"] == worker["volumes"] == ["./data:/app/data", "./logs:/app/logs"]
    assert "scripts/worker_health.py" in worker["healthcheck"]["test"]
    assert web["user"] == worker["user"] and "10001" in web["user"]
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER papermate" in dockerfile and "COPY . " not in dockerfile
    assert "COPY ui/" in dockerfile and "-c requirements.lock" in dockerfile
    full = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    local = (ROOT / "requirements-local.txt").read_text(encoding="utf-8")
    models = (ROOT / "requirements-models.txt").read_text(encoding="utf-8")
    assert "-r requirements-models.txt" in full and "-r requirements-local.txt" in models
    assert "requirements-local.txt" in dockerfile and "requirements-models.txt" in dockerfile
    assert "openai" in models and "openai" not in local
    assert "chromadb" in full and "chromadb" not in models and "chromadb" not in local
    workflow = yaml.safe_load((ROOT / ".github/workflows/verify.yml").read_text(encoding="utf-8"))
    assert set(workflow["jobs"]) == {"verify", "compose"}


if __name__ == "__main__":
    try:
        test_configuration()
        test_retrieval_imports()
        test_process_checks()
        test_operator()
        test_rotating_log()
        test_deployment_files()
        print(
            "Production defaults, local operator, diagnostics, ports, heartbeats and deployment files passed"
        )
    finally:
        logging.shutdown()
        runtime.cleanup()
