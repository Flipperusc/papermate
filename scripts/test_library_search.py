"""Compare indexed library results to literal scoped reads in a disposable SQLite database."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import statistics
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

from test_support import use_test_runtime

runtime = use_test_runtime()

from config import settings
from src.auth_service import create_user
from src.backup import check_backup, create_backup
from src.db import get_db_connection, init_db, save_paper_and_chunks, transaction
from src.evidence_search import SearchCriteria, search_passages
from src.library_search import CANDIDATE_LIMIT, configure_index, index_status, references_consistent
from src.paper_service import list_accessible_papers
from src.reading_service import save_reading_notes
from src.team_service import ensure_user_workspace

ROOT = Path(__file__).resolve().parents[1]


def cli(action: str, expected: int = 0) -> str:
    result = subprocess.run(
        [sys.executable, "scripts/library_search_index.py", action],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        timeout=45,
    )
    assert result.returncode == expected, (result.stdout, result.stderr)
    return result.stdout


def account(name: str) -> dict[str, int]:
    uid = create_user(name, "local-fixture")["user_id"]
    scope = ensure_user_workspace(uid)
    return {"user_id": uid, "team_id": scope["team_id"], "project_id": scope["project_id"]}


def paper(scope: dict[str, int], pid: str, texts: list[str]) -> None:
    save_paper_and_chunks(
        {
            "paper_id": pid,
            "file_name": f"paper-{pid}.pdf",
            "file_size_bytes": 10,
            "save_path": "fixture",
            "team_id": scope["team_id"],
            "project_id": scope["project_id"],
            "owner_user_id": scope["user_id"],
            "page_count": len(texts),
            "total_chars": sum(map(len, texts)),
        },
        [
            {
                "paper_id": pid,
                "chunk_id": f"{pid}_{i}",
                "page_num": i,
                "section_title": "Results",
                "chunk_index": i,
                "text": text,
            }
            for i, text in enumerate(texts, 1)
        ],
    )


def lookup(scope: dict[str, int], word: str, **options):
    return list_accessible_papers(
        **scope, search_query=word, search_body=True, include_total=True, summary=True, **options
    )


def functional() -> None:
    assert not settings.db_path.exists()
    cli("status", 1)
    assert not settings.db_path.exists()
    init_db()
    primary, peer = account("sample"), account("other")
    rare = 'Alpha with "quotes" & 50%_done. 中英文对照和测试。 😀🌿🌤'
    operators = 'NEAR(x y) OR * \u2013 %__ AND NOT "a" """ 😀foo'
    paper(primary, "a", ["Introduction", rare, operators])
    paper(primary, "b", ["prefix", "alpha", "Marigold"])
    paper(primary, "c", ["shared marker"] * (CANDIDATE_LIMIT + 1))
    paper(primary, "d", ["shared marker", "alpha"])
    paper(peer, "peer", [rare, "privatephrase", "shared marker"])
    save_reading_notes(primary["user_id"], "b", "reading", "notebook phrase", revision=0, tags=["复现标签"])
    terms = [
        "a",
        "中文",
        "对照",
        "英文对照",
        "引文",
        "alpha",
        "AlPhA",
        "privatephrase",
        '"""',
        "50%_",
        "OR *",
        "AND NOT",
        '"quotes"',
        "NEAR(x y)",
        "%__",
        "notebook",
        "复现标签",
        "paper-a",
        "😀🌿🌤",
        "shared marker",
        "prefix",
        "x\x00y",
    ]
    baseline = {word: lookup(primary, word) for word in terms}
    assert not baseline["privatephrase"]
    assert baseline["shared marker"][0]["result_count"] == 2
    assert baseline['"quotes"'][0]["body_hit"]["page_num"] == 2
    page = lookup(primary, "alpha", limit=1, offset=1)
    assert "disabled" in cli("status")
    try:
        with transaction() as db:
            configure_index(db, enabled=True)
    except sqlite3.OperationalError as exc:
        if "no such module" not in str(exc) and "no such tokenizer" not in str(exc):
            raise
        assert "disabled" in cli("status")
        assert lookup(primary, "alpha") == baseline["alpha"]
        print("FTS5 trigram unavailable, literal search and clean rollback verified")
        return

    assert "enabled" in cli("status")
    # A lost trigger makes the index unusable. Keep all literal results
    # available until the operator requests an atomic rebuild.
    with transaction() as db:
        db.execute("DROP TRIGGER pm_text_update")
        assert index_status(db) == "incomplete"
    assert lookup(primary, "alpha") == baseline["alpha"]
    assert "enabled" in cli("build")
    backup = Path(runtime.name) / "archive.zip"
    restored = Path(runtime.name) / "restore"
    create_backup(settings, backup)
    check_backup(backup, restored)
    with closing(sqlite3.connect(restored / settings.db_path.name)) as copy:
        assert index_status(copy) == "enabled" and references_consistent(copy)
        copy.execute("DELETE FROM pm_text_refs WHERE paper_id='a'")
        assert not references_consistent(copy)
        copy.rollback()
        assert (
            copy.execute("SELECT count(*) FROM pm_text_v1 WHERE pm_text_v1 MATCH ?", ('"igo"',)).fetchone()[0]
            == 1
        )
    init_db(force=True)
    for word, rows in baseline.items():
        assert lookup(primary, word) == rows, repr(word)
    assert lookup(primary, "alpha", limit=1, offset=1) == page
    assert lookup(peer, "privatephrase")[0]["paper_id"] == "peer"

    with get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("UPDATE chunks SET text='rollback only' WHERE chunk_id='a_1'")
        conn.rollback()
        assert index_status(conn) == "enabled"
        conn.execute("VACUUM")
    assert not lookup(primary, "rollback only")
    assert lookup(primary, "Introduction")
    with transaction() as db:
        db.execute("UPDATE chunks SET text='updated title' WHERE chunk_id='a_1'")
    assert not lookup(primary, "Introduction")
    assert lookup(primary, "updated title")
    paper(primary, "a", ["replacement text"])
    assert not lookup(primary, "updated title") and not lookup(primary, "50%_")
    assert lookup(primary, "replacement")[0]["paper_id"] == "a"
    with transaction() as db:
        db.execute("DELETE FROM papers WHERE paper_id='a'")
        assert not db.execute("SELECT 1 FROM pm_text_refs WHERE paper_id='a'").fetchone()
    assert not lookup(primary, "replacement")
    assert "disabled" in cli("disable")
    assert "disabled" in cli("disable")
    assert lookup(primary, "Marigold")[0]["paper_id"] == "b"
    # A table with the same name and a different shape belongs to someone else.
    with transaction() as db:
        db.execute("CREATE TABLE pm_text_refs(custom TEXT)")
        db.execute("INSERT INTO pm_text_refs VALUES('keep')")
    for action in ("disable", "build"):
        cli(action, 1)
        with get_db_connection() as db:
            assert db.execute("SELECT custom FROM pm_text_refs").fetchone()[0] == "keep"
    print(
        "Literal search, FTS5 prefilter, common terms, scopes, pagination, rebuild, rollback and cleanup passed"
    )


def benchmark(output: Path) -> None:
    """Measure full service calls, including access, metadata, result counts and excerpts."""
    init_db()
    scope = account("benchmark")
    size = 600
    words = ["Marigold", "zed-0325-sample", "优化效率", "missing", "classification", "研究"]
    body = (
        "Original methods on natural language inference for 21 selected documents. "
        "Results include precision, recall, information gain and classification error. "
        "完全随机的测试文字。报告研究问题、使用的数据集以及研究局限。图三展示分类的结果。"
    ) * 4
    with transaction():
        for i in range(size):
            texts = [
                body + f" zed-{i:04}-sample." + (" Marigold 优化效率" if i % 80 == 3 and j == 39 else "")
                for j in range(40)
            ]
            paper(scope, f"sample{i:04}", texts)
    report = {"papers": size, "chunks": size * 40, "runs": 7, "page_size": 12}
    evidence = [
        SearchCriteria("优化效率"),
        SearchCriteria("Marigold | recall"),
        SearchCriteria("优化效率 | zed-0005", False),
        SearchCriteria("研究"),
        SearchCriteria("precision | recall", False),
        SearchCriteria("nope"),
        SearchCriteria("number | precision | recall | results | methods | 研究", False),
    ]
    report["passages"] = {}
    expected = {}
    documents = {}
    for phase in ("literal", "indexed"):
        if phase == "indexed":
            start = perf_counter()
            with transaction() as db:
                configure_index(db, enabled=True)
            report["build_ms"] = round((perf_counter() - start) * 1000, 2)
        report[phase] = {}
        for word in words:
            rows = lookup(scope, word, limit=12)
            if phase == "literal":
                expected[word] = rows
            assert rows == expected[word]
            durations = []
            for _ in range(report["runs"]):
                start = perf_counter()
                rows = lookup(scope, word, limit=12)
                durations.append((perf_counter() - start) * 1000)
                assert rows == expected[word]
            report[phase][word] = {
                "hits": rows[0]["result_count"] if rows else 0,
                "median_ms": round(statistics.median(durations), 3),
            }
        report[phase]["db_bytes"] = settings.db_path.stat().st_size
        report["passages"][phase] = {}
        for criteria in evidence:
            rows = search_passages(**scope, criteria=criteria)
            if phase == "literal":
                documents[criteria] = rows
            assert rows == documents[criteria]
            durations = []
            for _ in range(report["runs"]):
                start = perf_counter()
                rows = search_passages(**scope, criteria=criteria)
                durations.append((perf_counter() - start) * 1000)
                assert rows == documents[criteria]
            report["passages"][phase][criteria.text] = {
                "match_all": criteria.match_all,
                "papers": rows[0]["paper_count"] if rows else 0,
                "matches": rows[0]["hit_count"] if rows else 0,
                "median_ms": round(statistics.median(durations), 3),
            }
    data = json.dumps(report, ensure_ascii=False, indent=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", type=Path, help="instead run the optional synthetic performance comparison"
    )
    args = parser.parse_args()
    try:
        if args.benchmark:
            benchmark(args.benchmark)
        else:
            functional()
    finally:
        logging.shutdown()
        runtime.cleanup()
