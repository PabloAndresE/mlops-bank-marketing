"""FastAPI inference service for bank-marketing-propensity.

Loads the exported pipeline once at startup and verifies it against the release manifest
before serving anything. No training happens here and no training code is imported: the
service knows the artifact, the manifest and the contract, nothing else.

Run locally:
    uvicorn service.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from .schemas import HealthResponse, PredictRequest, PredictResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("service")

# Paths are overridable so the container can mount them elsewhere.
ARTIFACT_PATH = Path(os.getenv("MODEL_ARTIFACT", "registry/champion/model.pkl"))
MANIFEST_PATH = Path(os.getenv("RELEASE_MANIFEST", "release_manifest.json"))
THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))

# Fail fast on a hash mismatch by default. Set to "0" only for local experimentation.
STRICT_INTEGRITY = os.getenv("STRICT_INTEGRITY", "1") != "0"

STATE: dict[str, Any] = {
    "model": None,
    "manifest": None,
    "integrity_verified": False,
    "detail": None,
    # A request body known to satisfy the contract, used by the 405 handler to show a
    # working example instead of prose.
    "control_example": None,
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # `on_event` is deprecated in current FastAPI; lifespan is the supported hook and is
    # what TestClient triggers inside a `with` block.
    load_model()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Bank Marketing Propensity API",
    version="1.0.0",
    description=(
        "Scores the propensity of a contacted client to subscribe a term deposit.\n\n"
        "**The score is a ranking, not a probability.** The model was trained with "
        "`class_weight='balanced'`, which deliberately distorts probability levels "
        "(Brier 0.1196). Use it to order prospects, not to quote a chance of "
        "subscription.\n\n"
        "**Selected under a stratified random 60/20/20 split**, with the class rate held "
        "at 11.67% across train, validation and test. Test performance: F1 0.5150, "
        "ROC-AUC 0.8047, 4.15x lift over the base rate.\n\n"
        "**Caveat for real deployments:** under a chronological split the same pipeline "
        "scores val F1 0.0000 and ROC-AUC 0.5482, because the subscription rate drifts "
        "from 5.0% to 31.9% across the campaign. The figures above describe the course "
        "protocol, not behaviour on future time periods. See MODEL_CARD.md and "
        "DECISIONS.md (D9)."
    ),
)

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model() -> None:
    """Load the artifact and verify it against the manifest.

    Verification happens here rather than per-request so a tampered or truncated artifact
    is caught before the service reports itself healthy, instead of on the first customer.
    """
    if not ARTIFACT_PATH.exists():
        STATE["detail"] = f"artifact not found at {ARTIFACT_PATH}"
        log.error(STATE["detail"])
        return

    manifest = None
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        STATE["manifest"] = manifest

    digest = _sha256(ARTIFACT_PATH)
    if manifest is not None:
        expected = manifest["artifact"]["sha256"]
        if digest != expected:
            msg = (
                f"artifact sha256 mismatch: expected {expected[:16]}..., got {digest[:16]}..."
            )
            STATE["detail"] = msg
            log.error(msg)
            if STRICT_INTEGRITY:
                # Do not load. /health will report degraded and /predict will refuse.
                return
        else:
            STATE["integrity_verified"] = True
    else:
        STATE["detail"] = f"no manifest at {MANIFEST_PATH}; integrity not verified"
        log.warning(STATE["detail"])

    STATE["model"] = joblib.load(ARTIFACT_PATH)
    STATE["artifact_sha256"] = digest

    # Behavioural check: the manifest records control predictions, so a model that loads
    # but no longer behaves identically is caught at startup too.
    if manifest is not None and STATE["integrity_verified"]:
        try:
            recorded = manifest["integrity_check"]["scores"]
            example = json.loads(Path("exports/input_example.json").read_text())
            # Kept so the 405 handler can show a request body that is known to work,
            # rather than a hand-written snippet that might drift from the contract.
            if example:
                STATE["control_example"] = example[0]
            current = [
                round(float(s), 6)
                for s in STATE["model"].predict_proba(pd.DataFrame(example))[:, 1]
            ]
            if current != recorded:
                STATE["integrity_verified"] = False
                STATE["detail"] = "control predictions differ from the manifest"
                log.error(STATE["detail"])
                if STRICT_INTEGRITY:
                    STATE["model"] = None
                    return
        except FileNotFoundError:
            log.warning("input_example.json absent; skipped the behavioural check")

    mdl = (manifest or {}).get("model", {})
    log.info(
        "loaded %s v%s (run %s) sha256=%s verified=%s",
        mdl.get("registered_name"), mdl.get("version"),
        str(mdl.get("source_run_id"))[:12], digest[:16], STATE["integrity_verified"],
    )


@app.exception_handler(405)
async def method_not_allowed(request: Request, exc) -> JSONResponse:
    """Keep the 405, but make its body teach the correct call.

    Opening /predict in a browser is a GET, and the honest answer is 405 -- turning the
    endpoint into a GET to avoid the error would misrepresent what it does. What is worth
    fixing is the body: FastAPI's bare `{"detail":"Method Not Allowed"}` tells someone
    who already knows HTTP nothing they had not guessed, and tells everyone else nothing
    at all. This answers the question behind the mistake: how do I actually call it.
    """
    body: dict[str, Any] = {
        "detail": "Method Not Allowed",
        "path": request.url.path,
        "method_used": request.method,
    }
    if request.url.path.rstrip("/") == "/predict":
        body["hint"] = "/predict espera POST con un JSON que cumpla el contrato"
        body["try"] = {
            "curl": (
                f"curl -X POST {request.base_url}predict "
                "-H 'Content-Type: application/json' -d '<fila>'"
            ),
            "contract": "/docs",
            "interactive": f"{request.base_url}docs#/inference/predict_predict_post",
        }
        example = STATE.get("control_example")
        if example:
            body["example_row"] = example
    else:
        body["hint"] = "revise /docs para los métodos admitidos"
    return JSONResponse(status_code=405, content=body)


@app.exception_handler(404)
async def not_found(request: Request, exc) -> JSONResponse:
    """A 404 that says where the real endpoints are."""
    return JSONResponse(status_code=404, content={
        "detail": "Not Found",
        "path": request.url.path,
        "endpoints": {"root": "/", "health": "/health",
                      "predict": "POST /predict", "docs": "/docs"},
    })


@app.get("/", tags=["ops"])
def root() -> dict:
    """Service identity and where to go next.

    Without this, opening the base URL in a browser returns FastAPI's bare 404
    `{"detail":"Not Found"}`, which reads like a broken deployment to anyone who has not
    memorised the route table. The root is the first thing a human tries, so it answers
    the three questions they actually have: what is this, is it healthy, how do I call it.
    """
    manifest = STATE["manifest"] or {}
    model_info = manifest.get("model", {})
    return {
        "service": "bank-marketing-propensity-api",
        "description": "Propensión de contratación de un depósito a plazo (UCI Bank Marketing)",
        "course": "MMIA 6024 — MLOps, USFQ",
        "model": {
            "name": model_info.get("registered_name"),
            "version": model_info.get("version"),
            "run_id": model_info.get("source_run_id"),
        },
        "status": "ok" if STATE["model"] is not None else "degraded",
        "integrity_verified": STATE["integrity_verified"],
        "endpoints": {
            "health": "/health",
            "predict": "POST /predict",
            "docs": "/docs",
            "openapi": "/openapi.json",
        },
        "repository": "https://github.com/PabloAndresE/mlops-bank-marketing",
    }


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Liveness plus provenance: what exactly is loaded and did it verify."""
    manifest = STATE["manifest"] or {}
    model_info = manifest.get("model", {})
    lineage = manifest.get("lineage", {})
    loaded = STATE["model"] is not None

    return HealthResponse(
        status="ok" if loaded and STATE["integrity_verified"] else "degraded",
        model_loaded=loaded,
        model_name=model_info.get("registered_name"),
        model_version=model_info.get("version"),
        model_run_id=model_info.get("source_run_id"),
        artifact_sha256=STATE.get("artifact_sha256"),
        integrity_verified=STATE["integrity_verified"],
        dataset_sha256=lineage.get("dataset_sha256"),
        git_commit=(lineage.get("git") or {}).get("short"),
        detail=STATE["detail"],
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest) -> PredictResponse:
    if STATE["model"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=STATE["detail"] or "model not loaded",
        )

    manifest = STATE["manifest"] or {}
    model_info = manifest.get("model", {})

    # by_alias=True restores the dotted source names (emp.var.rate, nr.employed, ...)
    # that the fitted ColumnTransformer selects on. Dumping without it yields the Python
    # identifiers and every macro column silently goes missing.
    row = req.model_dump(by_alias=True)
    # None -> np.nan before the frame is built. A one-row DataFrame keeps None as an object
    # literal, and SimpleImputer only recognises np.nan as missing, so the pipeline would
    # score a null field as an unseen category instead of imputing it. The same payload
    # inside a multi-row frame gets coerced to nan by pandas and scores differently -- the
    # score would depend on batch shape, which is indefensible for a service that always
    # sends one row.
    X = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in row.items()}])

    try:
        proba = float(STATE["model"].predict_proba(X)[:, 1][0])
    except Exception as exc:  # pragma: no cover - defensive
        log.exception("inference failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"inference failed: {type(exc).__name__}",
        ) from exc

    return PredictResponse(
        probability=round(proba, 6),
        decision="call" if proba >= THRESHOLD else "skip",
        threshold=THRESHOLD,
        model_name=model_info.get("registered_name", "unknown"),
        model_version=int(model_info.get("version", 0)),
        model_run_id=model_info.get("source_run_id", "unknown"),
    )
