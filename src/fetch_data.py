"""Fetch and verify the raw dataset.

Kept as a DVC stage rather than a shell one-liner so the integrity check is part of the
pipeline: if UCI ever republishes the file, the hash mismatch stops the run instead of
silently retraining on different bytes.

Usage:
    python -m src.fetch_data
    python -m src.fetch_data --force   # re-download even if present
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path


def _ssl_context():
    """Prefer certifi's CA bundle when it is installed.

    Standalone CPython builds ship without the system trust store, so a plain urlopen
    against an https host fails with CERTIFICATE_VERIFY_FAILED on them. certifi comes in
    transitively via requests (a dvc dependency), so this costs nothing to try.
    """
    import ssl

    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
RAW_DIR = Path("data/raw")
ZIP_PATH = RAW_DIR / "bank+marketing.zip"
UNZIP_DIR = RAW_DIR / "unzipped"
INNER_ZIP = UNZIP_DIR / "bank-additional.zip"
TARGET = UNZIP_DIR / "ba" / "bank-additional" / "bank-additional-full.csv"

# The exact bytes every reported number was produced from.
EXPECTED_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if TARGET.exists() and not args.force:
        digest = sha256(TARGET)
        if digest == EXPECTED_SHA256:
            print(f"already present and verified: {TARGET}")
            print(f"sha256 {digest}")
            return
        print(f"present but hash differs ({digest[:16]}...), re-downloading", file=sys.stderr)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    try:
        with urllib.request.urlopen(URL, timeout=120, context=_ssl_context()) as resp, (
            ZIP_PATH.open("wb")
        ) as out:
            shutil.copyfileobj(resp, out)
    except urllib.error.URLError as exc:
        if "CERTIFICATE_VERIFY_FAILED" in str(exc):
            raise SystemExit(
                "TLS verification failed while reaching archive.ics.uci.edu.\n"
                "This usually means the interpreter running this stage has no CA bundle, "
                "which happens when `dvc repro` is launched without the project's "
                "environment active, so `python` resolves to a different interpreter.\n"
                "Activate it first:\n"
                "    source .venv/bin/activate && dvc repro\n"
                f"\nUnderlying error: {exc}"
            ) from exc
        raise

    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(UNZIP_DIR)
    with zipfile.ZipFile(INNER_ZIP) as z:
        z.extractall(UNZIP_DIR / "ba")

    if not TARGET.exists():
        raise SystemExit(f"expected {TARGET} after extraction, not found")

    digest = sha256(TARGET)
    if digest != EXPECTED_SHA256:
        raise SystemExit(
            "DATASET INTEGRITY FAILURE\n"
            f"  expected {EXPECTED_SHA256}\n"
            f"  got      {digest}\n"
            "The upstream file changed. Every metric in this repository was computed on the "
            "expected bytes; do not proceed until the discrepancy is understood."
        )

    print(f"verified: {TARGET}")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
