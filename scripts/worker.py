"""Run PaperMate SQLite background jobs."""

from __future__ import annotations

import argparse
import os
import signal
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from src.card_pipeline import generate_literature_card
from src.chunker import ChunkingReport, chunk_pages
from src.db import (
    db_session,
    get_db_connection,
    get_paper_chunks,
    init_db,
    read_snapshot,
    save_paper_and_chunks,
    transaction,
)
from src.errors import AppError, ErrorCode
from src.external_call import RequestInterrupted, guard_requests
from src.files import StagedFile, paper_output_path
from src.job_profiles import matches_profile
from src.job_service import (
    DEFAULT_JOB_LEASE_SECONDS,
    LeaseLostError,
    claim_next_job_for_worker,
    complete_job,
    enqueue_job,
    fail_job,
    heartbeat_job,
    mark_worker_offline,
    mark_worker_online,
    requeue_expired_jobs,
    requeue_running_jobs,
    require_active_job,
)
from src.job_types import DEFAULT_WORKER_LANES
from src.literature_card_service import save_literature_card
from src.logger import get_logger
from src.markdown_translator import translate_markdown_to_chinese
from src.paper_service import update_paper_status
from src.pdf_integrity import parse_source
from src.pdf_parser import parse_pdf
from src.retrieval.bm25_store import BM25Store
from src.team_service import require_team_role
from src.vector_cleanup import clean_deleted_vectors
from src.vector_snapshots import publish_snapshot, start_snapshot
from src.vector_store import VectorStore
from src.vlm_client import QwenVLMClient

logger = get_logger(__name__)

DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 30.0
WORKER_INSTANCE = os.environ.get("PAPERMATE_WORKER_INSTANCE") or uuid4().hex


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run one claimed job and return its result payload."""
    _validate_attempt(job)
    with guard_requests(lambda: _validate_attempt(job)):
        return _dispatch_job(job)


def _dispatch_job(job: dict[str, Any]) -> dict[str, Any]:
    job_type = str(job["job_type"])
    if job_type == "parse":
        return run_parse_job(job)
    if job_type == "index":
        return run_index_job(job)
    if job_type == "translate":
        return run_translate_job(job)
    if job_type == "card":
        return run_card_job(job)
    if job_type == "eval":
        return evaluate_library(job)
    raise ValueError(f"Unsupported job type: {job_type}")


@read_snapshot()
def _validate_attempt(job: dict[str, Any]) -> None:
    require_active_job(job)
    if not matches_profile(job["job_type"], job["processing_profile"]):
        raise LeaseLostError("处理配置已变化。")
    _check_job_scope(job)


def _check_job_scope(job: dict[str, Any]) -> None:
    """Recheck team membership at execution and again before publication."""
    if not job.get("user_id") or not job.get("team_id"):
        raise PermissionError("任务所属的用户或团队已不存在。")
    require_team_role(job["user_id"], job["team_id"], "editor")
    if job.get("paper_id"):
        with db_session() as conn:
            paper = conn.execute(
                "SELECT 1 FROM live_papers WHERE paper_id=? AND team_id=? AND project_id IS ?",
                (job["paper_id"], job["team_id"], job["project_id"]),
            ).fetchone()
        if not paper:
            raise PermissionError("任务已不属于当前项目。")
    elif job["job_type"] != "eval":
        raise ValueError("任务缺少论文记录。")


def evaluate_library(job: dict[str, Any]) -> dict[str, Any]:
    """Measure coverage of parsed content and searchable papers in this project."""
    with get_db_connection() as conn:
        return dict(
            conn.execute(
                """SELECT COUNT(*) AS papers,
               COUNT(CASE WHEN parse_status = 'succeeded' THEN 1 END) AS parsed,
               COUNT(CASE WHEN index_status IN ('succeeded','partial') THEN 1 END) AS searchable,
               COUNT(CASE WHEN parse_status = 'succeeded' AND NOT EXISTS
                   (SELECT 1 FROM chunks c WHERE c.paper_id = p.paper_id) THEN 1 END) AS missing_chunks
               FROM live_papers p WHERE team_id = ? AND (? IS NULL OR project_id = ?)""",
                (job["team_id"], job["project_id"], job["project_id"]),
            ).fetchone()
        )


def run_parse_job(job: dict[str, Any]) -> dict[str, Any]:
    """Parse a saved PDF and persist chunks."""
    payload = job.get("payload") or {}
    paper_id = str(job.get("paper_id") or payload.get("paper_id") or "")
    if not paper_id:
        raise ValueError("parse job missing paper_id")

    paper = load_paper(paper_id)
    if not paper:
        raise ValueError(f"paper not found: {paper_id}")

    include_images = payload_bool(payload, "include_images", default=False)
    root = settings.mineru_output_dir if settings.pdf_parse_provider == "mineru" else settings.markdown_dir
    # Each attempt gets a private output directory. Only the winning lease
    # publishes a path, so a failed reparse leaves the old document intact.
    output = paper_output_path(root / paper_id / f"run-{job['job_id']}-{uuid4().hex[:12]}", paper_id)
    with parse_source(paper) as verified:
        parsed_pdf = parse_pdf(verified, paper_id, include_images=include_images, output_dir=output)
    _validate_attempt(job)
    report = ChunkingReport()
    chunks = chunk_pages(
        paper_id,
        parsed_pdf["pages"],
        chunk_size=settings.rag_chunk_size,
        overlap=settings.rag_chunk_overlap,
        elements=parsed_pdf.get("elements"),
        report=report,
        vlm_client=QwenVLMClient(timeout=settings.vlm_parse_timeout, asset_root=output)
        if include_images
        and settings.vlm_enabled
        and settings.vlm_api_key
        and settings.pdf_parse_provider == "mineru"
        else None,
        include_images=include_images,
    )
    total_chars = len("\n\n".join(page["text"] for page in parsed_pdf["pages"]))
    images = parsed_pdf.get("images", []) if include_images else []
    if not chunks:
        raise AppError(ErrorCode.CHUNK_EMPTY, recoverable=False)
    metadata = {
        "paper_id": paper_id,
        "file_name": paper["file_name"],
        "file_size_bytes": paper["file_size_bytes"],
        "save_path": paper["save_path"],
        "owner_user_id": paper.get("owner_user_id") or job.get("user_id"),
        "team_id": paper.get("team_id") or job.get("team_id"),
        "project_id": paper.get("project_id") or job.get("project_id"),
        "visibility": paper.get("visibility") or "team",
        "file_sha256": paper.get("file_sha256") or "",
        "parse_status": "succeeded",
        "index_status": paper.get("index_status") or "unknown",
        "translation_status": "not_started",
        "parser": parsed_pdf.get("parser", ""),
        "markdown_path": parsed_pdf.get("markdown_path"),
        "translated_markdown_path": parsed_pdf.get("translated_markdown_path"),
        "content_list_path": parsed_pdf.get("content_list_path"),
        "images": images,
        "page_count": parsed_pdf["page_count"],
        "total_chars": total_chars,
    }
    result = {
        "_parsed": (metadata, chunks),
        "paper_id": paper_id,
        "chunk_count": len(chunks),
        "page_count": parsed_pdf["page_count"],
        "markdown_path": parsed_pdf.get("markdown_path"),
        "include_images": include_images,
        "image_count": len(images),
        "warnings": report.warnings(),
    }
    return result


def publish_result(job: dict[str, Any], result: dict[str, Any]) -> None:
    """Fence worker writes and commit the result, paper and card atomically."""
    with transaction() as conn:
        _validate_attempt(job)
        if "_parsed" in result:
            metadata, chunks = result.pop("_parsed")
            pending = conn.execute(
                "SELECT job_id FROM jobs WHERE paper_id = ? AND job_type = 'index' AND status = 'queued'",
                (job["paper_id"],),
            ).fetchone()
            metadata["index_status"] = "queued" if pending else "unknown"
            save_paper_and_chunks(metadata, chunks)
            if payload_bool(job["payload"], "auto_index", False) and not pending:
                result["index_job_id"] = enqueue_job(
                    "index",
                    job["user_id"],
                    job["team_id"],
                    job.get("project_id"),
                    job["paper_id"],
                    {"paper_id": job["paper_id"], "auto_created_from_parse_job_id": job["job_id"]},
                )
        if "_card_markdown" in result:
            result["card_id"] = save_literature_card(
                job["paper_id"],
                result.pop("_card_markdown"),
                user_id=job["user_id"],
                library_id=job["payload"].get("library_id"),
                team_id=job["team_id"],
                project_id=job.get("project_id"),
            )
        if job["job_type"] == "translate":
            update_paper_status(job["paper_id"], translated_markdown_path=result["translated_markdown_path"])
        if result.get("_vector_snapshot"):
            publish_snapshot(job, result.pop("_vector_snapshot"))
        if not complete_job(job["job_id"], result, worker_id=job["worker_id"]):
            raise LeaseLostError("任务结果已过期。")
        # Only a rename remains under the SQLite lock. A canceled or outdated
        # attempt cannot replace a published translation or keyword index.
        if "_output" in job:
            job["_output"].publish()


def payload_bool(payload: dict[str, Any], key: str, default: bool = False) -> bool:
    """Read a boolean value from a job payload."""
    value = payload.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return default


def run_index_job(job: dict[str, Any]) -> dict[str, Any]:
    """Build vector and BM25 indexes for a paper."""
    paper_id = str(job.get("paper_id") or job.get("payload", {}).get("paper_id") or "")
    if not paper_id:
        raise ValueError("index job missing paper_id")

    chunks = get_paper_chunks(paper_id)
    if not chunks:
        raise AppError(ErrorCode.CHUNK_EMPTY, recoverable=False)
    vector_count = None
    bm25_result = None
    errors = []
    if settings.embedding_api_key:
        try:
            store = VectorStore()
            snapshot = start_snapshot(job, store.collection_name)
            vector_count = store.add_chunks(
                chunks, snapshot=snapshot, before_write=lambda: _validate_attempt(job)
            )
        except (LeaseLostError, RequestInterrupted, PermissionError):
            raise
        except Exception:
            logger.exception("Vector indexing failed for job %s", job["job_id"])
            errors.append("向量索引失败，请检查模型、连接和向量库。")
    _validate_attempt(job)
    try:
        bm25_result = BM25Store().build_index(paper_id, chunks, stage=job.get("_output"))
    except Exception:
        logger.exception("BM25 indexing failed for job %s", job["job_id"])
        errors.append("关键词索引失败，请检查索引文件和目录权限。")
    if vector_count is None and bm25_result is None:
        raise AppError(ErrorCode.BM25_INDEX_FAILED, user_message=" ".join(errors))
    status = "succeeded" if vector_count is not None and bm25_result is not None else "partial"
    return {
        "paper_id": paper_id,
        "index_status": status,
        **({"_vector_snapshot": snapshot} if vector_count else {}),
        "vector_count": vector_count,
        "vector_enabled": bool(settings.embedding_api_key),
        "bm25_count": bm25_result.get("chunk_count") if bm25_result else None,
        "errors": errors,
    }


def run_translate_job(job: dict[str, Any]) -> dict[str, Any]:
    """Translate one paper Markdown file."""
    payload = job.get("payload") or {}
    paper_id = str(job.get("paper_id") or payload.get("paper_id") or "")
    paper = load_paper(paper_id) if paper_id else None
    if not settings.translation_enabled or not settings.deepseek_api_key:
        raise AppError(ErrorCode.DEEPSEEK_API_KEY_MISSING, recoverable=False)
    if not paper or not paper.get("markdown_path"):
        raise ValueError("请先重新解析，生成原文文件。")
    input_md_path = paper_output_path(paper["markdown_path"], paper_id)
    output_md_path = Path(translated_output_path(str(input_md_path)))
    # Resolve both paths from the authorized paper. Never follow arbitrary
    # payload paths, including stale jobs created before a reparse.
    if any(
        key in payload and Path(payload[key]).resolve() != expected
        for key, expected in (("input_md_path", input_md_path), ("output_md_path", output_md_path))
    ):
        raise ValueError("原文已变化，请重新提交翻译任务。")
    force = payload_bool(payload, "force")
    translated_path = translate_markdown_to_chinese(
        input_md_path=str(input_md_path),
        output_md_path=str(output_md_path),
        model=settings.translation_model,
        chunk_size=settings.translation_chunk_size,
        force=force,
        timeout=settings.translation_timeout,
        before_publish=lambda: _validate_attempt(job),
        stage=job.get("_output"),
    )
    return {"paper_id": paper_id, "translated_markdown_path": translated_path}


def run_card_job(job: dict[str, Any]) -> dict[str, Any]:
    """Generate and save one literature card."""
    payload = job.get("payload") or {}
    paper_id = str(job.get("paper_id") or payload.get("paper_id") or "")
    if not paper_id:
        raise ValueError("card job missing paper_id")
    if not settings.deepseek_api_key:
        raise AppError(ErrorCode.DEEPSEEK_API_KEY_MISSING, recoverable=False)
    return {"paper_id": paper_id, "_card_markdown": generate_literature_card(paper_id)}


def load_paper(paper_id: str) -> dict[str, Any] | None:
    """Load one paper by id without permission filtering for worker use."""
    init_db()
    with db_session() as connection:
        row = connection.execute("SELECT * FROM live_papers WHERE paper_id = ?", (paper_id,)).fetchone()
    return dict(row) if row else None


def translated_output_path(markdown_path: str) -> str:
    """Return the non-destructive Chinese Markdown output path."""
    source = Path(markdown_path)
    if source.suffix.lower() == ".md":
        return str(source.with_name(f"{source.stem}.zh.md"))
    return str(source.with_name(f"{source.name}.zh.md"))


def parse_job_types(raw_types: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated job type lane filter."""
    if not raw_types:
        return None
    job_types = tuple(job_type.strip().lower() for job_type in raw_types.split(",") if job_type.strip())
    return job_types or None


def worker_lane_label(job_types: tuple[str, ...]) -> str:
    """Return a readable label for a worker lane."""
    return ",".join(job_types)


def run_worker_lane(
    job_types: tuple[str, ...], poll_interval: float, lease_seconds: int, shutdown: threading.Event
) -> None:
    """Run one named worker lane forever."""
    label = worker_lane_label(job_types)
    print(f"Worker lane started: {label}", flush=True)
    run_worker(
        poll_interval=poll_interval, job_types=job_types, lease_seconds=lease_seconds, shutdown=shutdown
    )


def run_worker_lanes(
    poll_interval: float = 3.0,
    recover_running: bool = False,
    lease_seconds: int = DEFAULT_JOB_LEASE_SECONDS,
    shutdown: threading.Event | None = None,
) -> int:
    """Run default lanes, stop taking work on shutdown and drain active attempts."""
    shutdown = shutdown or threading.Event()
    if recover_running:
        report_recovered_jobs(requeue_running_jobs())
    threads: list[threading.Thread] = []
    for job_types in DEFAULT_WORKER_LANES:
        thread = threading.Thread(
            target=run_worker_lane,
            args=(job_types, poll_interval, lease_seconds, shutdown),
            name=f"papermate-worker-{worker_lane_label(job_types)}",
            daemon=True,
        )
        thread.start()
        threads.append(thread)

    while not shutdown.wait(0.5):
        dead_threads = [thread.name for thread in threads if not thread.is_alive()]
        if dead_threads and not shutdown.is_set():
            shutdown.set()
            raise RuntimeError(f"worker lane stopped unexpectedly: {', '.join(dead_threads)}")
    for thread in threads:
        thread.join()
    return 0


def run_worker(
    once: bool = False,
    poll_interval: float = 3.0,
    limit: int | None = None,
    job_types: tuple[str, ...] | None = None,
    recover_running: bool = False,
    lease_seconds: int = DEFAULT_JOB_LEASE_SECONDS,
    shutdown: threading.Event | None = None,
) -> int:
    """Drain any currently claimed job, then release only this lane's presence."""
    init_db()
    shutdown = shutdown or threading.Event()
    try:
        return _consume_jobs(once, poll_interval, limit, job_types, recover_running, lease_seconds, shutdown)
    finally:
        if not once:
            try:
                mark_worker_offline(job_types, instance_id=WORKER_INSTANCE)
            except sqlite3.OperationalError:
                logger.warning("Could not unregister worker. Heartbeat will expire.")


def _consume_jobs(
    once: bool,
    poll_interval: float,
    limit: int | None,
    job_types: tuple[str, ...] | None,
    recover_running: bool,
    lease_seconds: int,
    shutdown: threading.Event,
) -> int:
    if recover_running:
        report_recovered_jobs(requeue_running_jobs(job_types=job_types))
    completed = 0
    next_presence = 0.0
    while not shutdown.is_set():
        if time.monotonic() >= next_presence:
            if not once:
                mark_worker_online(job_types, instance_id=WORKER_INSTANCE)
            if not job_types or "index" in job_types:
                clean_deleted_vectors()
            requeue_expired_jobs(job_types=job_types)
            next_presence = time.monotonic() + 15
        if shutdown.is_set():
            break
        worker_id = build_worker_id(job_types)
        job = claim_next_job_for_worker(
            job_types=job_types,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
        )
        if not job:
            if once:
                return completed
            shutdown.wait(min(15, max(0.5, poll_interval)))
            continue

        try:
            with StagedFile() as output:
                attempt = dict(job, _output=output)
                result = run_job_with_heartbeat(
                    attempt, worker_id=worker_id, lease_seconds=lease_seconds, job_types=job_types
                )
                publish_result(attempt, result)
        except LeaseLostError:
            logger.info("Discarded canceled or expired result for job %s", job["job_id"])
        except Exception as exc:
            logger.exception("Job execution failed #%s %s", job["job_id"], job["job_type"])
            code, message, retryable = classify_failure(exc)
            status = fail_job(
                job["job_id"], message, auto_retry=retryable, worker_id=worker_id, error_code=code
            )
            print(f"{status or 'discarded'} #{job['job_id']} {job['job_type']} ({code})", flush=True)
        else:
            print(f"DONE #{job['job_id']} {job['job_type']}", flush=True)
        completed += 1
        if once or (limit is not None and completed >= limit):
            return completed
    return completed


def classify_failure(exc: Exception) -> tuple[str, str, bool]:
    if isinstance(exc, AppError):
        permanent = {
            ErrorCode.MINERU_API_TOKEN_MISSING,
            ErrorCode.DEEPSEEK_API_KEY_MISSING,
            ErrorCode.EMBEDDING_API_KEY_MISSING,
            ErrorCode.PDF_NO_TEXT,
            ErrorCode.MARKDOWN_EMPTY,
            ErrorCode.ENCRYPTED_PDF,
            ErrorCode.CHUNK_EMPTY,
        }
        return exc.code.value, exc.user_message, exc.recoverable and exc.code not in permanent
    if isinstance(exc, PermissionError):
        return "ACCESS_DENIED", "团队或文件访问权限已变化，请联系管理员。", False
    if isinstance(exc, (ValueError, FileNotFoundError)):
        return "INVALID_INPUT", "任务参数或源文件已变化，请检查论文并重新提交。", False
    return "WORKER_ERROR", "任务处理遇到异常，请稍后重试或根据任务编号检查日志。", True


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run PaperMate SQLite background jobs.")
    parser.add_argument("--stop-on-eof", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--once", action="store_true", help="process at most one queued job and exit")
    parser.add_argument("--limit", type=int, default=None, help="process at most N jobs and exit")
    parser.add_argument("--poll-interval", type=float, default=3.0, help="seconds between polls")
    parser.add_argument(
        "--lease-seconds",
        type=int,
        default=DEFAULT_JOB_LEASE_SECONDS,
        help="seconds a claimed job lease remains valid without heartbeat",
    )
    parser.add_argument(
        "--serial",
        action="store_true",
        help="run the legacy single queue loop instead of default parse/index/other lanes",
    )
    parser.add_argument(
        "--types",
        default=None,
        help="comma-separated job types this worker may claim, for example parse or index",
    )
    parser.add_argument(
        "--recover-running",
        action="store_true",
        help="requeue jobs left running by an interrupted worker before processing",
    )
    return parser.parse_args()


def report_recovered_jobs(jobs: list[dict[str, Any]]) -> None:
    """Print a concise startup recovery summary."""
    if not jobs:
        print("Recovered 0 interrupted running jobs.", flush=True)
        return
    job_labels = ", ".join(f"#{job['job_id']} {job['job_type']}" for job in jobs[:10])
    suffix = "" if len(jobs) <= 10 else f", +{len(jobs) - 10} more"
    print(f"Recovered {len(jobs)} interrupted running job(s): {job_labels}{suffix}", flush=True)


def _watch_parent(stop: threading.Event) -> None:
    """A private, unbuffered pipe signals launcher shutdown even on Windows."""
    try:
        while os.read(sys.stdin.fileno(), 1):
            pass
    except (OSError, ValueError):
        pass
    finally:
        stop.set()


def main() -> int:
    """Worker entry point."""
    args = parse_args()
    job_types = parse_job_types(args.types)
    shutdown = threading.Event()

    def request_stop(_number, _frame):
        if shutdown.is_set():
            raise KeyboardInterrupt
        shutdown.set()

    previous = {signum: signal.signal(signum, request_stop) for signum in (signal.SIGTERM, signal.SIGINT)}
    if args.stop_on_eof:
        threading.Thread(
            target=_watch_parent, args=(shutdown,), name="papermate-launcher", daemon=True
        ).start()
    try:
        if job_types or args.once or args.limit is not None or args.serial:
            run_worker(
                once=args.once,
                poll_interval=args.poll_interval,
                limit=args.limit,
                job_types=job_types,
                recover_running=args.recover_running,
                lease_seconds=args.lease_seconds,
                shutdown=shutdown,
            )
        else:
            run_worker_lanes(
                poll_interval=args.poll_interval,
                recover_running=args.recover_running,
                lease_seconds=args.lease_seconds,
                shutdown=shutdown,
            )
    except KeyboardInterrupt:
        print("Worker interrupted. Unfinished leases will expire.", flush=True)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return 0


def run_job_with_heartbeat(
    job: dict[str, Any],
    *,
    worker_id: str,
    lease_seconds: int,
    job_types: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run one job while periodically extending its worker lease."""
    stop_event = threading.Event()
    heartbeat_interval = heartbeat_interval_for_lease(lease_seconds)
    thread = threading.Thread(
        target=heartbeat_loop,
        args=(int(job["job_id"]), worker_id, lease_seconds, heartbeat_interval, stop_event, job_types),
        name=f"papermate-heartbeat-{job['job_id']}",
        daemon=True,
    )
    thread.start()
    try:
        return run_job(job)
    finally:
        stop_event.set()
        thread.join(timeout=1.0)


def heartbeat_loop(
    job_id: int,
    worker_id: str,
    lease_seconds: int,
    heartbeat_interval: float,
    stop_event: threading.Event,
    job_types: tuple[str, ...] | None,
) -> None:
    """Keep a running job lease alive until the job finishes."""
    while not stop_event.wait(max(1.0, heartbeat_interval)):
        try:
            if not heartbeat_job(job_id, worker_id=worker_id, lease_seconds=lease_seconds):
                return
            mark_worker_online(job_types, instance_id=WORKER_INSTANCE)
        except sqlite3.OperationalError:
            logger.warning("Worker heartbeat delayed for job %s", job_id)


def heartbeat_interval_for_lease(lease_seconds: int) -> float:
    """Use a heartbeat interval safely below the lease duration."""
    lease = max(10, int(lease_seconds or DEFAULT_JOB_LEASE_SECONDS))
    return min(DEFAULT_HEARTBEAT_INTERVAL_SECONDS, max(5.0, lease / 3.0))


def build_worker_id(job_types: tuple[str, ...] | None) -> str:
    """Build a readable worker id for jobs claimed by this process/thread."""
    lane = worker_lane_label(job_types or ("all",))
    return f"{os.getpid()}:{threading.current_thread().name}:{lane}:{uuid4().hex[:8]}"


if __name__ == "__main__":
    raise SystemExit(main())
