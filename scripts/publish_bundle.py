#!/usr/bin/env python3
"""Publish the release bundle to private object storage, and recover it again.

Private storage here is a Hugging Face Hub repository created with `private=True`: it is
free, needs no payment instrument, and its token model fits least-privilege (a fine-grained
token scoped to this one repo). Any S3-compatible bucket would work the same way -- the
only thing the rest of the pipeline cares about is that the bundle is retrievable by name
and verifiable by digest.

The upload is not trusted on its own report. After pushing, the file is downloaded into a
clean cache and its SHA-256 is recomputed and compared with the sidecar. An upload that
"succeeded" while truncating the file is exactly the failure this guards.

Environment:
    HF_TOKEN   write-scoped token for the destination repository (required)
    HF_REPO    destination, e.g. "PabloAndresE/mlops-bank-marketing-releases"

Usage:
    python scripts/publish_bundle.py
    python scripts/publish_bundle.py --recover-only   # verify what is already stored
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

DIST = Path("dist")
DEFAULT_REPO = "mlops-bank-marketing-releases"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_index() -> dict:
    index = DIST / "bundle_index.json"
    if not index.exists():
        sys.exit("no dist/bundle_index.json; run `python -m src.bundle build` first")
    return json.loads(index.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recover-only", action="store_true",
                    help="skip the upload and verify the stored copy")
    args = ap.parse_args()

    # In CI the token arrives as a secret in the environment. Locally it is already in
    # the huggingface_hub credential store after `hf auth login`, and passing token=None
    # makes the library pick it up from there -- so the value never has to appear in a
    # command line, a shell history or a log.
    token = os.getenv("HF_TOKEN") or None

    repo_id = os.getenv("HF_REPO") or ""
    if not repo_id:
        sys.exit("HF_REPO is not set (expected '<user>/<repo>')")

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    try:
        whoami = api.whoami()
    except Exception as exc:
        sys.exit(f"no usable Hugging Face credentials: {exc}")
    print(f"  identidad: {whoami.get('name')}")
    index = load_index()
    name = index["bundle"]
    expected = index["sha256"]

    if not args.recover_only:
        local = DIST / name
        if not local.exists():
            sys.exit(f"{local} is missing; run `python -m src.bundle build`")
        if sha256(local) != expected:
            sys.exit("local bundle does not match its own index; refusing to publish")

        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        print(f"  repo     : {repo_id} (private)")

        for path in (local, local.with_suffix(local.suffix + ".sha256"),
                     DIST / "bundle_index.json"):
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=path.name,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"release {name} ({expected[:12]})",
            )
            print(f"  uploaded : {path.name}")

    # Recover into a clean cache and re-hash. The upload's own success report is not
    # evidence; a byte-for-byte match after a round trip is.
    with tempfile.TemporaryDirectory() as tmp:
        fetched = hf_hub_download(
            repo_id=repo_id, filename=name, repo_type="model",
            token=token, cache_dir=tmp,
        )
        actual = sha256(Path(fetched))

    print(f"  bundle   : {name}")
    print(f"  expected : {expected}")
    print(f"  recovered: {actual}")

    if actual != expected:
        print("\nSTORAGE ROUND-TRIP FAILED: the stored bundle is not what was built")
        return 1

    print("\nSTORAGE ROUND-TRIP PASSED")

    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("### Private storage\n")
            fh.write(f"- repo: `{repo_id}` (private)\n")
            fh.write(f"- bundle: `{name}`\n")
            fh.write(f"- sha256 verified after download: `{actual}`\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
