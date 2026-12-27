"""Read-only liveness probe for the standard three-lane worker."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.job_types import JOB_TYPES


def missing_lanes(
    path: Path,
    lanes: set[str],
    max_age: int = 90,
    *,
    since: int = 0,
    instance_id: str | None = None,
    check_profile: bool = False,
) -> set[str]:
    """Do not create or migrate a DB from a health check."""
    if not path.is_file():
        return set(lanes)
    # A launcher watches its own child by ID even when the parent uses a
    # different environment (temporary preview). The CLI checks compatibility.
    if check_profile:
        from src.job_profiles import processing_profile

    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as conn:
        current = {
            row[0]
            for row in conn.execute(
                """SELECT lane,processing_profile FROM worker_presence WHERE last_seen > datetime('now', ?)
               AND last_seen >= datetime(?, 'unixepoch') AND (? IS NULL OR instance_id=?)""",
                (f"-{max(1, int(max_age))} seconds", int(since), instance_id, instance_id),
            )
            if row[0] in lanes and (not check_profile or row[1] == processing_profile(row[0]))
        }
    return lanes - current


def main() -> int:
    from config import settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--types", default=",".join(sorted(JOB_TYPES)))
    parser.add_argument("--max-age", type=int, default=90)
    args = parser.parse_args()
    lanes = {value.strip() for value in args.types.split(",") if value.strip()}
    if not lanes or not lanes.issubset(JOB_TYPES) or args.max_age < 1:
        parser.error("Select one or more of " + ", ".join(sorted(JOB_TYPES)) + " and a positive age")
    try:
        missing = missing_lanes(settings.db_path, lanes, args.max_age, check_profile=True)
    except (OSError, sqlite3.Error):
        print("Cannot read worker heartbeats.", file=sys.stderr)
        return 1
    if missing:
        print("Missing recent compatible heartbeat for " + ", ".join(sorted(missing)), file=sys.stderr)
        return 1
    print("Worker ready for " + ", ".join(sorted(lanes)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
