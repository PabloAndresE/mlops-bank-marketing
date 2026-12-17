"""Export a portable copy of the MLflow tracking database.

The live `mlruns.db` stores absolute artifact paths from the machine that produced it, so
committing it as-is gives a reviewer broken artifact links. This writes
`mlflow_tracking.db` with those paths rewritten relative to the repository root, so

    mlflow ui --backend-store-uri sqlite:///mlflow_tracking.db

works from a fresh clone. Metrics, parameters, tags, run hierarchy and dataset inputs are
all inside the database and browsable immediately. The binary artifacts (fitted pipelines,
per-run figures) are NOT included -- they are 1.5 GB -- and `make train` regenerates them.

Usage:
    python -m src.export_tracking
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

SOURCE = Path("mlruns.db")
DEST = Path("mlflow_tracking.db")
REPO_ROOT = str(Path.cwd().resolve())


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"{SOURCE} not found - run `make train` first")

    shutil.copy(SOURCE, DEST)
    con = sqlite3.connect(DEST)

    # `logged_models` is new in MLflow 3.x and holds the artifact location of every
    # registered model version. Missing it meant the exported database still pointed at
    # absolute paths on the machine that built it, so `models:/...@champion` could not be
    # resolved from a clone -- the one lookup the release verification depends on.
    tables = [
        ("runs", "artifact_uri"),
        ("experiments", "artifact_location"),
        ("logged_models", "artifact_location"),
    ]

    rewritten = 0
    skipped: list[str] = []
    for table, column in tables:
        try:
            cur = con.execute(
                f"SELECT rowid, {column} FROM {table} WHERE {column} IS NOT NULL"
            )
        except sqlite3.OperationalError:
            # Table absent on this MLflow schema version; record it rather than guess.
            skipped.append(table)
            continue
        for rowid, value in cur.fetchall():
            if value.startswith(REPO_ROOT):
                relative = "." + value[len(REPO_ROOT):]
                con.execute(
                    f"UPDATE {table} SET {column} = ? WHERE rowid = ?", (relative, rowid)
                )
                rewritten += 1
    con.commit()

    # Fail loudly rather than ship a database that only works on this machine.
    leftovers = 0
    for table, column in tables:
        if table in skipped:
            continue
        leftovers += con.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {column} LIKE ?", (REPO_ROOT + "%",)
        ).fetchone()[0]
    if leftovers:
        con.close()
        raise SystemExit(
            f"{leftovers} absolute paths remain in {DEST}; it would be broken in a clone"
        )

    n_runs = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    n_metrics = con.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
    n_params = con.execute("SELECT COUNT(*) FROM params").fetchone()[0]
    experiments = [r[0] for r in con.execute("SELECT name FROM experiments")]
    con.close()

    size_mb = DEST.stat().st_size / 1024 / 1024
    print(f"wrote {DEST} ({size_mb:.1f} MB)")
    print(f"  rewrote {rewritten} absolute paths to repository-relative")
    print(f"  0 absolute paths remain{' (skipped: ' + ', '.join(skipped) + ')' if skipped else ''}")
    print(f"  {n_runs} runs, {n_metrics} metrics, {n_params} params")
    print(f"  experiments: {experiments}")
    print(f"\n  mlflow ui --backend-store-uri sqlite:///{DEST}")


if __name__ == "__main__":
    main()
