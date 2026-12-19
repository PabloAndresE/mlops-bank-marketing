"""Package the release as a single verifiable bundle, and recover it again.

Taller 3 adds a step the earlier manifest did not cover: the artifact has to leave this
machine and come back. A manifest that only describes files sitting in the working tree
proves nothing about what a deployment pipeline will actually pull.

So the bundle is a tarball carrying the model, the manifest, the serving contract and the
pinned dependencies, identified by the SHA-256 of the archive itself. That digest is the
release identity: CI publishes it, CD downloads it, and both verify it before trusting a
single byte. Recovery is tested the only way that means anything -- fetch into an empty
directory, unpack, and reproduce the manifest's control predictions.

Usage:
    python -m src.bundle build                 # build dist/<name>.tar.gz + .sha256
    python -m src.bundle verify  <tarball>     # verify digest and contents
    python -m src.bundle recover <tarball>     # unpack to a temp dir and re-score
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

DIST = Path("dist")
MANIFEST_PATH = Path("release_manifest.json")
CONTRACT_PATH = Path("service/contract.json")
ARTIFACT_PATH = Path("registry/champion/model.pkl")
EXAMPLE_PATH = Path("exports/input_example.json")
SERVICE_REQS = Path("requirements-service.txt")

# Everything a deployment needs and nothing else. The training pipeline, the dataset and
# the tracking store stay out: a service that needs them is not a service, it is a repo.
BUNDLE_MEMBERS = [
    (ARTIFACT_PATH, "model/model.pkl"),
    (MANIFEST_PATH, "release_manifest.json"),
    (CONTRACT_PATH, "contract.json"),
    (EXAMPLE_PATH, "input_example.json"),
    (SERVICE_REQS, "requirements-service.txt"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bundle_name(manifest: dict) -> str:
    model = manifest["model"]
    commit = manifest["lineage"]["git"]["short"]
    return f"{model['registered_name']}-v{model['version']}-{commit}.tar.gz"


def build() -> int:
    missing = [str(src) for src, _ in BUNDLE_MEMBERS if not src.exists()]
    if missing:
        print(f"cannot build the bundle, missing: {missing}", file=sys.stderr)
        print("run `make select && make release` first", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest["lineage"]["git"]["dirty"]:
        print("refusing to bundle a dirty tree: the manifest would name a commit that "
              "does not describe these bytes", file=sys.stderr)
        return 1

    DIST.mkdir(exist_ok=True)
    out = DIST / bundle_name(manifest)

    # Deterministic archive: fixed mtime, uid/gid and sorted order, so the same inputs
    # always produce the same digest. Without this the bundle hash changes on every build
    # and stops being a release identity at all.
    def normalise(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = "root"
        info.mtime = 0
        info.mode = 0o644
        return info

    # gzip stamps its own mtime into the header, which defeats the normalisation above --
    # the tar bytes match but the .gz wrapper differs on every build. Drive the compressor
    # explicitly with mtime=0 and no embedded filename.
    with open(out, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tar:
                for src, arcname in sorted(BUNDLE_MEMBERS, key=lambda m: m[1]):
                    tar.add(src, arcname=arcname, filter=normalise)

    digest = sha256(out)
    sidecar = out.with_suffix(out.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {out.name}\n", encoding="utf-8")

    index = {
        "bundle": out.name,
        "sha256": digest,
        "bytes": out.stat().st_size,
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "registered_name": manifest["model"]["registered_name"],
            "version": manifest["model"]["version"],
            "source_run_id": manifest["model"]["source_run_id"],
        },
        "git_commit": manifest["lineage"]["git"]["commit"],
        "dataset_sha256": manifest["lineage"]["dataset_sha256"],
        "artifact_sha256": manifest["artifact"]["sha256"],
        "members": [arc for _, arc in sorted(BUNDLE_MEMBERS, key=lambda m: m[1])],
    }
    (DIST / "bundle_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    print(f"  bundle   : {out}")
    print(f"  sha256   : {digest}")
    print(f"  size     : {index['bytes'] / 1e6:.1f} MB")
    print(f"  model    : {index['model']['registered_name']} v{index['model']['version']}")
    print(f"  commit   : {manifest['lineage']['git']['short']}")
    print(f"\nwrote {sidecar} and {DIST}/bundle_index.json")
    return 0


def _expected_digest(tarball: Path) -> str | None:
    sidecar = tarball.with_suffix(tarball.suffix + ".sha256")
    if sidecar.exists():
        return sidecar.read_text(encoding="utf-8").split()[0]
    index = tarball.parent / "bundle_index.json"
    if index.exists():
        data = json.loads(index.read_text(encoding="utf-8"))
        if data.get("bundle") == tarball.name:
            return data.get("sha256")
    return None


def verify(tarball: Path) -> int:
    if not tarball.exists():
        print(f"no such bundle: {tarball}", file=sys.stderr)
        return 1

    problems: list[str] = []
    actual = sha256(tarball)
    expected = _expected_digest(tarball)

    print(f"  bundle   : {tarball}")
    if expected is None:
        problems.append("no recorded digest to compare against (.sha256 sidecar missing)")
        print("  sha256   : NO REFERENCE")
    elif actual == expected:
        print(f"  sha256   : {actual[:32]}... OK")
    else:
        problems.append(f"digest mismatch: recorded {expected[:16]}, got {actual[:16]}")
        print(f"  sha256   : MISMATCH")

    with tarfile.open(tarball, "r:gz") as tar:
        names = sorted(tar.getnames())
        expected_members = sorted(arc for _, arc in BUNDLE_MEMBERS)
        if names != expected_members:
            problems.append(f"members differ: {names} vs {expected_members}")
        print(f"  members  : {len(names)} ({'as declared' if not problems else 'UNEXPECTED'})")

        mf = tar.extractfile("release_manifest.json")
        manifest = json.loads(mf.read().decode("utf-8")) if mf else {}

        # The artifact inside the bundle must be the artifact the manifest describes.
        # Otherwise the bundle is internally consistent and still ships the wrong model.
        member = tar.extractfile("model/model.pkl")
        h = hashlib.sha256()
        if member:
            for chunk in iter(lambda: member.read(1 << 20), b""):
                h.update(chunk)
        inner = h.hexdigest()
        declared = manifest.get("artifact", {}).get("sha256")
        if inner != declared:
            problems.append(f"the model inside the bundle is not the one the manifest "
                            f"declares ({inner[:16]} vs {str(declared)[:16]})")
        print(f"  artifact : {inner[:32]}... {'OK' if inner == declared else 'MISMATCH'}")

    if problems:
        print("\nBUNDLE VERIFICATION FAILED")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nBUNDLE VERIFICATION PASSED")
    return 0


def recover(tarball: Path) -> int:
    """Unpack into an empty directory and reproduce the manifest's control scores.

    Digest equality proves the bytes survived the round trip; it says nothing about
    whether they still predict the same thing. This is the check that does.
    """
    if verify(tarball) != 0:
        return 1

    import joblib
    import pandas as pd

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with tarfile.open(tarball, "r:gz") as tar:
            tar.extractall(root, filter="data")

        manifest = json.loads((root / "release_manifest.json").read_text(encoding="utf-8"))
        expected = manifest["integrity_check"]["scores"]

        pipe = joblib.load(root / "model" / "model.pkl")
        rows = json.loads((root / "input_example.json").read_text(encoding="utf-8"))
        scores = [round(float(s), 6) for s in pipe.predict_proba(pd.DataFrame(rows))[:, 1]]

        print(f"\n  recovered into a clean directory, no repository present")
        print(f"  control  : {scores}")
        print(f"  expected : {expected}")
        if scores != expected:
            print("\nRECOVERED BUNDLE CHECK FAILED: the model no longer predicts the same")
            return 1

    print("\nRECOVERED BUNDLE CHECK PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="build the release bundle")
    for name, helptext in (("verify", "verify a bundle's digest and contents"),
                           ("recover", "unpack a bundle and re-score it")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("tarball", type=Path)

    args = parser.parse_args()
    if args.command == "build":
        return build()
    if args.command == "verify":
        return verify(args.tarball)
    return recover(args.tarball)


if __name__ == "__main__":
    raise SystemExit(main())
