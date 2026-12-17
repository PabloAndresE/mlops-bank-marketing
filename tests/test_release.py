"""Tests for the release manifest and its two integrity checks.

These guard the lineage claims the README makes. A manifest that nobody verifies is just
a JSON file with hashes in it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import release

MANIFEST = Path("release_manifest.json")

pytestmark = pytest.mark.skipif(
    not MANIFEST.exists(), reason="release_manifest.json absent; run `make release`"
)


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_has_the_lineage_fields_the_brief_requires(manifest):
    """Version, run, metrics, hash and dependencies — the brief names all five."""
    assert manifest["model"]["registered_name"] == "bank-marketing-propensity"
    assert isinstance(manifest["model"]["version"], int)
    assert len(manifest["model"]["source_run_id"]) == 32
    assert manifest["metrics"]["test"]
    assert len(manifest["artifact"]["sha256"]) == 64
    assert len(manifest["lineage"]["dataset_sha256"]) == 64
    assert "scikit-learn" in manifest["dependencies"]
    assert manifest["lineage"]["git"]["commit"]


def test_local_artifact_verifies(manifest):
    assert release.verify(manifest) == []


def test_recovered_artifact_verifies(manifest):
    """The copy pulled from the Model Registry must behave identically.

    This is the check the brief actually asks for ("verifique la integridad del artefacto
    recuperado"). Verifying the file in exports/ only proves nobody edited it locally; it
    says nothing about what the published registry URI resolves to.
    """
    problems, digests = release.verify_recovered(manifest)
    assert problems == [], problems
    assert digests, "no files recovered from the registry"
    assert "model.pkl" in digests


def test_recovery_failure_is_reported_not_raised(manifest):
    """A bad URI must come back as a problem, not an exception, and keep the tuple shape."""
    broken = json.loads(json.dumps(manifest))
    broken["model"]["model_uri"] = "models:/does-not-exist@champion"
    problems, digests = release.verify_recovered(broken)
    assert len(problems) == 1
    assert "could not recover" in problems[0]
    assert digests == {}


def test_manifest_records_a_clean_tree(manifest):
    """A manifest built from a dirty tree cannot be traced back to a commit."""
    assert manifest["lineage"]["git"]["dirty"] is False, (
        f"manifest built with uncommitted changes: {manifest['lineage']['git'].get('dirty_paths')}"
    )
