"""API tests: valid inputs, invalid inputs, and contract/manifest consistency.

The invalid cases are the point. An inference service that accepts anything and returns a
number is worse than one that refuses, because a wrong score is indistinguishable from a
right one downstream.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from service.app import app
from service.schemas import PredictRequest

VALID = {
    "job": "technician", "marital": "married", "education": "professional.course",
    "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
    "month": "may", "day_of_week": "mon", "poutcome": "nonexistent",
    "age": 41, "campaign": 2, "previous": 0,
    "pdays_since_contact": None, "was_contacted_before": 0,
    # Macro context: required under the "full" regime the selected model uses. Sent under
    # the dotted source names, which the schema exposes as aliases.
    "emp.var.rate": 1.1, "cons.price.idx": 93.994, "cons.conf.idx": -36.4,
    "euribor3m": 4.857, "nr.employed": 5191.0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# --------------------------------------------------------------------------- health


def test_health_reports_ok_and_provenance(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["integrity_verified"] is True
    # Provenance must be answerable from the service itself, not from a wiki.
    assert body["model_name"] == "bank-marketing-propensity"
    assert isinstance(body["model_version"], int)
    assert len(body["model_run_id"]) == 32
    assert len(body["artifact_sha256"]) == 64
    assert len(body["dataset_sha256"]) == 64


# ---------------------------------------------------------------------- valid input


def test_predict_valid_returns_score_and_version(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["decision"] in {"call", "skip"}
    assert body["model_version"] == 1
    assert body["model_run_id"]
    assert "rank-calibrated" in body["calibration_warning"]


def test_predict_is_deterministic(client):
    """Same input, same score. Guards against accidental randomness in serving."""
    a = client.post("/predict", json=VALID).json()["probability"]
    b = client.post("/predict", json=VALID).json()["probability"]
    assert a == b


def test_nulls_are_accepted_for_nullable_categoricals(client):
    """The source encodes missing as 'unknown'; the API takes null and imputes."""
    payload = VALID | {"job": None, "education": None, "default": None}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200


def test_every_contract_level_is_accepted(client):
    """Each level the contract allows must survive validation and reach the model.

    Under the random split the training fold sees every month, but the contract is still
    derived from the dataset domain rather than from one fold, so this pins that any
    legitimate level is accepted rather than rejected at the edge.
    """
    contract = json.loads(Path("service/contract.json").read_text(encoding="utf-8"))
    for level in contract["categorical"]["month"]["allowed"]:
        r = client.post("/predict", json=VALID | {"month": level})
        assert r.status_code == 200, f"month={level!r} rejected: {r.json()}"


def test_contacted_before_requires_pdays(client):
    payload = VALID | {"was_contacted_before": 1, "pdays_since_contact": 6.0}
    assert client.post("/predict", json=payload).status_code == 200


# -------------------------------------------------------------------- invalid input


@pytest.mark.parametrize(
    "mutation, field",
    [
        ({"job": "astronaut"}, "job"),
        ({"marital": "complicated"}, "marital"),
        ({"month": "smarch"}, "month"),
        ({"contact": "carrier-pigeon"}, "contact"),
        ({"default": "maybe"}, "default"),
    ],
)
def test_unknown_category_is_rejected(client, mutation, field):
    r = client.post("/predict", json=VALID | mutation)
    assert r.status_code == 422
    assert field in json.dumps(r.json())


@pytest.mark.parametrize(
    "mutation",
    [
        {"age": -1},
        {"age": 0},
        {"age": 200},
        {"campaign": 0},
        {"previous": -5},
        {"pdays_since_contact": -3},
        {"was_contacted_before": 2},
        {"was_contacted_before": -1},
    ],
)
def test_out_of_range_numeric_is_rejected(client, mutation):
    assert client.post("/predict", json=VALID | mutation).status_code == 422


@pytest.mark.parametrize(
    "mutation",
    [
        {"emp.var.rate": 99},
        {"cons.price.idx": 0},
        {"cons.conf.idx": 500},
        {"euribor3m": -1},
        {"nr.employed": 1},
    ],
)
def test_out_of_range_macro_is_rejected(client, mutation):
    """These are published series; a value far outside their range is a different signal."""
    assert client.post("/predict", json=VALID | mutation).status_code == 422


@pytest.mark.parametrize(
    "missing",
    ["age", "campaign", "previous", "was_contacted_before",
     "euribor3m", "nr.employed", "emp.var.rate"],
)
def test_missing_required_field_is_rejected(client, missing):
    payload = {k: v for k, v in VALID.items() if k != missing}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert missing in json.dumps(r.json())


def test_unknown_field_is_rejected(client):
    """extra='forbid': a typo'd field name must fail loudly, not be ignored."""
    r = client.post("/predict", json=VALID | {"agee": 41})
    assert r.status_code == 422


def test_wrong_type_is_rejected(client):
    assert client.post("/predict", json=VALID | {"age": "cuarenta"}).status_code == 422


def test_contradictory_contact_history_is_rejected(client):
    """was_contacted_before=0 with a pdays value is incoherent, not merely odd."""
    r = client.post("/predict", json=VALID | {"was_contacted_before": 0,
                                              "pdays_since_contact": 6.0})
    assert r.status_code == 422
    assert "pdays_since_contact" in json.dumps(r.json())

    r = client.post("/predict", json=VALID | {"was_contacted_before": 1,
                                              "pdays_since_contact": None})
    assert r.status_code == 422


def test_empty_and_malformed_bodies_are_rejected(client):
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", content=b"not json").status_code == 422


# ------------------------------------------------------------------- contract drift


def test_schema_matches_contract():
    """schemas.py spells out Literals for good OpenAPI docs; this catches the drift.

    If contract.json gains a level and the Literal does not, the API silently rejects a
    legitimate value. That is the failure this test exists to prevent.
    """
    contract = json.loads(Path("service/contract.json").read_text(encoding="utf-8"))
    for field, spec in contract["categorical"].items():
        annotation = PredictRequest.model_fields[field].annotation
        literal_values = set()
        for arg in getattr(annotation, "__args__", ()):
            literal_values.update(getattr(arg, "__args__", ()))
        assert literal_values == set(spec["allowed"]), (
            f"{field}: schema has {sorted(literal_values)}, "
            f"contract has {sorted(spec['allowed'])}"
        )


def test_service_reproduces_the_manifest_control_scores(client):
    """The served score must equal the manifest's control score, row for row.

    This is the check that catches representation drift between the offline artifact and
    the online path. It found a real one: a null field arrives as None, and a one-row
    DataFrame keeps None as an object literal, which SimpleImputer does not treat as
    missing -- so the service scored row 0 as 0.258489 while the manifest recorded
    0.250462 for the same input. Same model, same bytes, different answer, purely because
    of how the frame was built.
    """
    manifest = json.loads(Path("release_manifest.json").read_text(encoding="utf-8"))
    expected = manifest["integrity_check"]["scores"]
    rows = json.loads(Path("exports/input_example.json").read_text(encoding="utf-8"))
    assert len(rows) == len(expected)

    for i, (row, want) in enumerate(zip(rows, expected)):
        resp = client.post("/predict", json=row)
        assert resp.status_code == 200, f"row {i}: {resp.text}"
        got = resp.json()["probability"]
        assert got == pytest.approx(want, abs=1e-6), (
            f"row {i}: service returned {got}, manifest control score is {want}"
        )


def test_manifest_matches_served_model(client):
    manifest = json.loads(Path("release_manifest.json").read_text(encoding="utf-8"))
    health = client.get("/health").json()
    assert health["model_version"] == manifest["model"]["version"]
    assert health["model_run_id"] == manifest["model"]["source_run_id"]
    assert health["artifact_sha256"] == manifest["artifact"]["sha256"]


def test_input_example_is_strict_json():
    """The documented request example must be parseable by a strict JSON reader.

    pandas yields float('nan') for fields whose source value was 'unknown', and
    json.dumps writes those as a bare NaN token, which the JSON grammar does not define.
    Python reads it back without complaining, so the breakage is invisible locally -- but
    HTTP clients refuse to send it, which makes the example unusable for the one thing it
    exists for. The contract declares those fields nullable, so null is the right encoding.
    """
    raw = Path("exports/input_example.json").read_text(encoding="utf-8")

    def reject(constant):
        raise AssertionError(
            f"input_example.json contains the non-standard JSON token {constant!r}; "
            "nullable fields must be written as null"
        )

    json.loads(raw, parse_constant=reject)


def test_input_example_can_actually_be_posted(client):
    """Every row of the documented example must be accepted by the live service.

    Catches the gap where the example and the schema drift apart: the example is what a
    reader copies first, so if it does not round-trip, the contract is wrong somewhere.
    """
    rows = json.loads(Path("exports/input_example.json").read_text(encoding="utf-8"))
    for i, row in enumerate(rows):
        resp = client.post("/predict", json=row)
        assert resp.status_code == 200, f"row {i}: HTTP {resp.status_code} {resp.text}"
        body = resp.json()
        assert 0.0 <= body["probability"] <= 1.0
        assert body["decision"] in {"call", "skip"}


def test_null_is_accepted_where_the_contract_says_nullable():
    """'unknown' in the source becomes null on the wire, not a rejected value.

    20.9% of `default` is 'unknown'. If the schema refused null, a fifth of real clients
    could not be scored at all.
    """
    contract = json.loads(Path("service/contract.json").read_text(encoding="utf-8"))
    nullable = [f for f, s in contract["categorical"].items() if s.get("nullable")]
    assert nullable, "expected at least one nullable categorical in the contract"

    rows = json.loads(Path("exports/input_example.json").read_text(encoding="utf-8"))
    with TestClient(app) as c:
        for field in nullable:
            payload = dict(rows[0])
            payload[field] = None
            resp = c.post("/predict", json=payload)
            assert resp.status_code == 200, (
                f"{field}=null rejected with HTTP {resp.status_code}: {resp.text}"
            )


# --- the root endpoint ---------------------------------------------------------------
# Added after opening the deployed base URL in a browser returned FastAPI's bare
# `{"detail":"Not Found"}`. Every route worked; the one a human tries first did not
# exist. These pin that down so it cannot silently regress.


def test_root_is_not_a_404(client):
    response = client.get("/")
    assert response.status_code == 200, (
        "the base URL must not 404; it is the first thing anyone opens"
    )


def test_root_identifies_the_model_it_is_serving(client):
    body = client.get("/").json()
    contract = json.loads(Path("service/contract.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path("release_manifest.json").read_text(encoding="utf-8"))
    assert body["model"]["version"] == manifest["model"]["version"]
    assert body["model"]["run_id"] == manifest["model"]["source_run_id"]
    assert contract  # the contract must exist for the service to mean anything


def test_root_points_at_the_real_endpoints(client):
    body = client.get("/").json()
    for path in ("/health", "/docs"):
        assert client.get(path).status_code == 200, f"{path} is advertised but missing"
    assert body["endpoints"]["health"] == "/health"


# --- unhelpful errors ----------------------------------------------------------------
# A GET on /predict correctly returns 405, but FastAPI's bare body teaches nothing. The
# status code stays; the body now shows how to call it properly. These tests keep both
# halves of that: the code must not drift to 200, and the help must not disappear.


def test_get_on_predict_is_still_405(client):
    assert client.get("/predict").status_code == 405, (
        "/predict must stay POST-only; a GET that works would misrepresent the endpoint"
    )


def test_the_405_explains_how_to_call_predict(client):
    body = client.get("/predict").json()
    assert "POST" in body["hint"]
    assert "curl" in body["try"]
    assert "predict" in body["try"]["curl"]


def test_the_405_offers_a_body_that_actually_works(client):
    body = client.get("/predict").json()
    example = body.get("example_row")
    assert example, "the 405 should carry a working example row"
    # The advertised example must be accepted by the endpoint it documents.
    assert client.post("/predict", json=example).status_code == 200


def test_unknown_paths_point_at_the_real_endpoints(client):
    r = client.get("/no-such-route")
    assert r.status_code == 404
    assert "/health" in json.dumps(r.json())


# --- the description shown in /docs --------------------------------------------------
# The OpenAPI description is the first thing a reader sees, and it had gone stale: it
# still warned that the model "was validated on a period whose base rate differs
# sharply", which described the chronological split abandoned in D9. Under the current
# stratified random split the class rate is held constant, so the warning was false.
# Nothing tested the prose, so nothing caught it.


def test_docs_description_matches_the_selection_protocol():
    """The headline numbers in /docs must be the manifest's, to four decimals."""
    manifest = json.loads(Path("release_manifest.json").read_text(encoding="utf-8"))
    test = manifest["metrics"]["test"]
    description = app.description
    for value in (test["f1"], test["roc_auc"], test["brier"]):
        assert f"{value:.4f}" in description, (
            f"{value:.4f} missing from the API description; it may be stale"
        )
    assert f"{test['ap_lift_over_prevalence']:.2f}x" in description


def test_docs_description_does_not_claim_a_temporal_protocol():
    """D9 selects on a stratified random split; the docs must not say otherwise."""
    description = app.description.lower()
    assert "random" in description, "the description must state the selection protocol"
    assert "base rate differs sharply" not in description, (
        "stale claim from the chronological protocol"
    )


def test_docs_description_keeps_the_temporal_caveat():
    """Dropping the caveat would overstate what the metrics mean for deployment."""
    description = app.description.lower()
    assert "chronological" in description
    assert "0.5482" in app.description, "the measured temporal ROC-AUC must stay cited"
