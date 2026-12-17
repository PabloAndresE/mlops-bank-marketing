"""Build and verify a release manifest for the registered model.

The manifest pins everything needed to answer "what exactly is serving?": registry
version, source run, metrics, dataset hash, git commit, dependency versions, and the
SHA-256 of the artifact itself.

Integrity is checked two ways, because a hash alone proves the bytes are intact but not
that they still behave:
  1. the artifact's SHA-256 matches the manifest, and
  2. reloading it reproduces the recorded control predictions exactly.

Usage:
    python -m src.release            # build the manifest
    python -m src.release --verify   # verify an existing manifest, exit 1 on mismatch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from .train import ARTIFACTS, EXPORTS, TRACKING_URI

MANIFEST_PATH = Path("release_manifest.json")
# The committed copy under registry/, not the exports/ duplicate: this is the one a clone
# actually has, so it is the one whose integrity is worth asserting.
ARTIFACT_PATH = Path("registry/champion/model.pkl")
REGISTERED_NAME = "bank-marketing-propensity"
ALIAS = "champion"

# Dependencies that change predictions if they move. Pinned here and checked at load.
CRITICAL_DEPS = ["scikit-learn", "numpy", "scipy", "pandas"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    # The manifest is itself an uncommitted file at the moment it is generated, so it
    # must be excluded or `dirty` is always true and carries no information.
    porcelain = run("git", "status", "--porcelain")
    dirty_paths = [
        line[3:].strip()
        for line in porcelain.splitlines()
        if line[3:].strip() and line[3:].strip() != MANIFEST_PATH.name
    ]

    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "short": run("git", "rev-parse", "--short", "HEAD"),
        "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(dirty_paths),
        "dirty_paths": dirty_paths,
    }


def installed_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in CRITICAL_DEPS:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "not-installed"
    return out


def control_predictions(pipe, sample_path: Path = EXPORTS / "input_example.json") -> dict:
    records = json.loads(sample_path.read_text(encoding="utf-8"))
    X = pd.DataFrame(records)
    scores = pipe.predict_proba(X)[:, 1]
    return {
        "input_example": str(sample_path),
        "n_rows": len(X),
        # Rounded to 6 decimals: tighter than any legitimate platform variation, looser
        # than float noise that would make the check flaky for no reason.
        "scores": [round(float(s), 6) for s in scores],
    }


def build() -> dict:
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(REGISTERED_NAME, ALIAS)
    if mv.run_id is None:
        raise SystemExit(
            f"{REGISTERED_NAME}@{ALIAS} has no source run recorded; the registry entry is "
            "unusable for lineage. Re-register with `python -m src.select`."
        )
    run = client.get_run(mv.run_id)

    schema = json.loads((ARTIFACTS / "serving_schema.json").read_text(encoding="utf-8"))
    pipe = joblib.load(ARTIFACT_PATH)

    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "registered_name": mv.name,
            "version": int(mv.version),
            "alias": ALIAS,
            "model_uri": f"models:/{REGISTERED_NAME}@{ALIAS}",
            "source_run_id": mv.run_id,
            "source_run_name": run.data.tags.get("mlflow.runName"),
            "estimator": run.data.params.get("estimator_class"),
            "model_family": run.data.params.get("model_family"),
        },
        "lineage": {
            "git": git_commit(),
            "dataset_sha256": run.data.tags.get("dataset_sha256"),
            "dataset_source": "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
            "dataset_license": "CC BY 4.0 (Moro, Rita & Cortez, 2014)",
            "dvc_stage": "fetch_data",
            "split_strategy": run.data.params.get("split_strategy"),
            "feature_regime": run.data.params.get("feature_regime"),
            "seed": run.data.params.get("seed"),
            "mlflow_tracking": "sqlite:///mlflow_tracking.db (committed)",
        },
        "metrics": {
            "primary": "average_precision (reported as lift over prevalence)",
            "validation": {
                k.removeprefix("val_"): v
                for k, v in sorted(run.data.metrics.items())
                if k.startswith("val_")
            },
            "test": {
                k.removeprefix("test_"): v
                for k, v in sorted(run.data.metrics.items())
                if k.startswith("test_")
            },
        },
        "artifact": {
            "path": str(ARTIFACT_PATH),
            "sha256": sha256_file(ARTIFACT_PATH),
            "size_bytes": ARTIFACT_PATH.stat().st_size,
            "format": "joblib (cloudpickle-compatible sklearn Pipeline)",
            "warning": "Deserialising executes code. Load only artifacts you produced.",
        },
        "dependencies": {
            "python": platform.python_version(),
            **installed_versions(),
        },
        "contract": {
            "n_features": len(schema["dtypes"]),
            "categorical": schema["input_features"]["categorical"],
            "numeric": schema["input_features"]["numeric"],
            "binary": schema["input_features"]["binary"],
            "output": "P(subscribes) in [0, 1]; rank-calibrated only",
        },
        "integrity_check": control_predictions(pipe),
    }
    return manifest


def verify(manifest: dict) -> list[str]:
    """Return a list of problems. Empty list means the artifact is intact and behaving."""
    problems: list[str] = []

    if not ARTIFACT_PATH.exists():
        return [f"artifact missing: {ARTIFACT_PATH}"]

    actual = sha256_file(ARTIFACT_PATH)
    expected = manifest["artifact"]["sha256"]
    if actual != expected:
        problems.append(f"artifact sha256 mismatch\n    expected {expected}\n    got      {actual}")

    try:
        pipe = joblib.load(ARTIFACT_PATH)
    except Exception as exc:
        return problems + [f"artifact failed to load: {type(exc).__name__}: {exc}"]

    recorded = manifest["integrity_check"]["scores"]
    current = control_predictions(pipe)["scores"]
    if current != recorded:
        problems.append(
            "control predictions changed — the artifact loads but no longer behaves "
            f"identically\n    recorded {recorded}\n    current  {current}"
        )

    for pkg, pinned in manifest["dependencies"].items():
        if pkg == "python":
            continue
        from importlib.metadata import PackageNotFoundError, version

        try:
            now = version(pkg)
        except PackageNotFoundError:
            problems.append(f"dependency {pkg} not installed (manifest pins {pinned})")
            continue
        if now != pinned:
            problems.append(f"dependency drift: {pkg} {now} != manifest {pinned}")

    return problems


def verify_recovered(manifest: dict) -> tuple[list[str], dict[str, str]]:
    """Verify the artifact RECOVERED FROM THE MODEL REGISTRY, not the local copy.

    `verify()` checks the file sitting in exports/, which proves it has not been edited
    on this machine. That is a weaker claim than it looks: it says nothing about what
    another person would get by resolving the registry URI the manifest publishes. This
    function closes that gap by downloading the model from
    `models:/<name>@<alias>` into a temporary directory and checking the recovered copy.

    The SHA-256 of the recovered files will NOT match the exported joblib: MLflow stores
    the model in its own layout with its own metadata. Byte equality is the wrong test.
    What must hold is behavioural equality -- the recovered model has to reproduce the
    control predictions recorded in the manifest exactly.
    """
    problems: list[str] = []
    mlflow.set_tracking_uri(TRACKING_URI)
    model_uri = manifest["model"]["model_uri"]

    with tempfile.TemporaryDirectory() as tmp:
        try:
            local_dir = mlflow.artifacts.download_artifacts(model_uri, dst_path=tmp)
        except Exception as exc:
            return ([f"could not recover {model_uri} from the registry: "
                     f"{type(exc).__name__}: {exc}"], {})

        try:
            recovered = mlflow.sklearn.load_model(model_uri)
        except Exception as exc:
            return (problems + [f"recovered artifact failed to load: "
                                f"{type(exc).__name__}: {exc}"], {})

        # Digest every file in the recovered model directory, so the check reports a
        # stable fingerprint of what the registry actually served.
        digests = {
            str(f.relative_to(local_dir)): sha256_file(f)
            for f in sorted(Path(local_dir).rglob("*")) if f.is_file()
        }

        recorded = manifest["integrity_check"]["scores"]
        current = control_predictions(recovered)["scores"]
        if current != recorded:
            problems.append(
                "recovered model does not reproduce the manifest's control predictions\n"
                f"    recorded {recorded}\n    recovered {current}"
            )

        # The recovered model must also agree with the local export, or the two copies
        # have diverged and the manifest describes only one of them.
        if ARTIFACT_PATH.exists():
            local_scores = control_predictions(joblib.load(ARTIFACT_PATH))["scores"]
            if local_scores != current:
                problems.append(
                    "recovered model and local export disagree\n"
                    f"    local     {local_scores}\n    recovered {current}"
                )

    return problems, digests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="verify the local artifact")
    ap.add_argument(
        "--verify-recovered", action="store_true",
        help="recover the model from the MLflow registry and verify that copy",
    )
    args = ap.parse_args()

    if args.verify_recovered:
        if not MANIFEST_PATH.exists():
            raise SystemExit(f"{MANIFEST_PATH} not found — run `python -m src.release` first")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        model = manifest["model"]
        print(f"recovering {model['model_uri']} from the registry")
        problems, digests = verify_recovered(manifest)
        if problems:
            print("\nRECOVERED ARTIFACT CHECK FAILED")
            for p in problems:
                print(f"  - {p}")
            sys.exit(1)
        print(f"  recovered files : {len(digests)}")
        for name, digest in list(digests.items())[:4]:
            print(f"    {name:<28} {digest[:16]}...")
        print(f"  control scores  : {manifest['integrity_check']['scores']} OK")
        print("  behaviour       : recovered copy matches the manifest and the local export")
        print("\nRECOVERED ARTIFACT CHECK PASSED")
        return

    if args.verify:
        if not MANIFEST_PATH.exists():
            raise SystemExit(f"{MANIFEST_PATH} not found — run `python -m src.release` first")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        problems = verify(manifest)
        model = manifest["model"]
        print(f"verifying {model['registered_name']} v{model['version']} "
              f"(run {model['source_run_id'][:12]}...)")
        if problems:
            print("\nINTEGRITY CHECK FAILED")
            for p in problems:
                print(f"  - {p}")
            sys.exit(1)
        print(f"  artifact sha256 : {manifest['artifact']['sha256'][:32]}... OK")
        print(f"  control scores  : {manifest['integrity_check']['scores']} OK")
        print(f"  dependencies    : {len(manifest['dependencies']) - 1} pinned, all match")
        print("\nINTEGRITY CHECK PASSED")
        return

    manifest = build()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {MANIFEST_PATH}")
    print(f"  model    : {manifest['model']['registered_name']} v{manifest['model']['version']}")
    print(f"  run      : {manifest['model']['source_run_id']}")
    print(f"  commit   : {manifest['lineage']['git']['short']} "
          f"({'dirty' if manifest['lineage']['git']['dirty'] else 'clean'})")
    print(f"  dataset  : {manifest['lineage']['dataset_sha256'][:32]}...")
    print(f"  artifact : {manifest['artifact']['sha256'][:32]}...")
    print(f"  test lift: {manifest['metrics']['test'].get('ap_lift_over_prevalence')}")


if __name__ == "__main__":
    main()
