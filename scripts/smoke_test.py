#!/usr/bin/env python3
"""Smoke tests against a deployed instance.

Run against anything that speaks the contract: a container on localhost, a Space, a
Cloud Run revision. The brief asks for health, valid inference, invalid inference and
model version, so each is a named check with its own pass/fail line rather than one
opaque assertion.

The valid-inference check is the one that matters: it does not merely assert "a number
came back", it asserts the number equals the control score the release manifest recorded.
A deployment that answers 200 with a different number is broken in the way that is hardest
to notice and most expensive to ship.

Usage:
    python scripts/smoke_test.py --base-url https://my-service.example
    python scripts/smoke_test.py --base-url http://localhost:8000 --api-key "$KEY"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    return ok


def request(url: str, payload=None, api_key: str | None = None, timeout: int = 30):
    """Return (status, body). Does not raise on HTTP errors -- they are results here."""
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw[:300]}
    except Exception as exc:  # network-level failure
        return 0, {"error": f"{type(exc).__name__}: {exc}"}


def wait_for_health(base: str, api_key: str | None, attempts: int, delay: float) -> bool:
    """Cold starts are normal on scale-to-zero platforms; retry before judging."""
    for i in range(attempts):
        status, _ = request(f"{base}/health", api_key=api_key, timeout=30)
        if status == 200:
            if i:
                print(f"  (service answered after {i * delay:.0f}s of cold start)")
            return True
        time.sleep(delay)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default=None, help="sent as X-API-Key when set")
    ap.add_argument("--manifest", type=Path, default=Path("release_manifest.json"))
    ap.add_argument("--example", type=Path, default=Path("exports/input_example.json"))
    ap.add_argument("--attempts", type=int, default=30)
    ap.add_argument("--delay", type=float, default=5.0)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = json.loads(args.example.read_text(encoding="utf-8"))
    expected_scores = manifest["integrity_check"]["scores"]

    print(f"smoke testing {base}\n")

    if not wait_for_health(base, args.api_key, args.attempts, args.delay):
        record("el servicio responde", False,
               f"sin respuesta tras {args.attempts * args.delay:.0f}s")
        report(args.json_out, base)
        return 1
    record("el servicio responde", True)

    # --- root ---------------------------------------------------------------------
    # The base URL is what a human opens first. Before this endpoint existed it returned
    # FastAPI's bare 404, which looks like a dead deployment.
    status, root = request(f"{base}/", api_key=args.api_key)
    record("GET / no devuelve 404", status == 200, f"HTTP {status}")
    record("la raíz identifica el modelo servido",
           root.get("model", {}).get("version") == manifest["model"]["version"],
           f"v{root.get('model', {}).get('version')}")

    # --- health -------------------------------------------------------------------
    status, health = request(f"{base}/health", api_key=args.api_key)
    record("GET /health devuelve 200", status == 200, f"HTTP {status}")
    record("el modelo está cargado", bool(health.get("model_loaded")),
           str(health.get("detail") or ""))
    record("integridad verificada en el arranque", bool(health.get("integrity_verified")))

    # --- model version ------------------------------------------------------------
    want_version = manifest["model"]["version"]
    want_run = manifest["model"]["source_run_id"]
    record("la versión del modelo es la del manifiesto",
           health.get("model_version") == want_version,
           f"servido v{health.get('model_version')} vs manifiesto v{want_version}")
    record("el run de origen es el del manifiesto",
           health.get("model_run_id") == want_run,
           f"{str(health.get('model_run_id'))[:12]}...")
    record("el hash del artefacto es el del manifiesto",
           health.get("artifact_sha256") == manifest["artifact"]["sha256"],
           f"{str(health.get('artifact_sha256'))[:16]}...")

    # --- valid inference ----------------------------------------------------------
    matches, mismatches = 0, []
    for i, (row, want) in enumerate(zip(rows, expected_scores)):
        status, body = request(f"{base}/predict", payload=row, api_key=args.api_key)
        if status != 200:
            mismatches.append(f"fila {i}: HTTP {status}")
            continue
        got = body.get("probability")
        if got is not None and abs(got - want) < 1e-6:
            matches += 1
        else:
            mismatches.append(f"fila {i}: {got} != {want}")
    record("POST /predict acepta el ejemplo documentado",
           matches == len(rows), f"{matches}/{len(rows)} filas")
    record("las predicciones igualan los control scores del manifiesto",
           not mismatches, "; ".join(mismatches) if mismatches else "exactas a 1e-6")

    # --- invalid inference --------------------------------------------------------
    invalid_cases = {
        "categoría inexistente": {**rows[0], "job": "astronaut"},
        "edad fuera de rango": {**rows[0], "age": -1},
        "campo desconocido": {**rows[0], "agee": 41},
        "tipo incorrecto": {**rows[0], "age": "cuarenta"},
        "payload vacío": {},
    }
    rejected = []
    for label, payload in invalid_cases.items():
        status, _ = request(f"{base}/predict", payload=payload, api_key=args.api_key)
        rejected.append((label, status))
    all_422 = all(code == 422 for _, code in rejected)
    record("las entradas inválidas se rechazan con 422", all_422,
           ", ".join(f"{lbl}={code}" for lbl, code in rejected))

    return report(args.json_out, base)


def report(json_out: Path | None, base: str) -> int:
    width = max(len(n) for n, _, _ in RESULTS) + 2
    print()
    failed = 0
    for name, ok, detail in RESULTS:
        failed += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<{width}} {detail}")
    total = len(RESULTS)
    print(f"\n{'=' * (width + 14)}")
    print(f"{total - failed}/{total} smoke tests pasan")

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps({
            "target": base,
            "passed": total - failed,
            "total": total,
            "checks": [{"name": n, "passed": o, "detail": d} for n, o, d in RESULTS],
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"evidencia escrita en {json_out}")

    if failed:
        print(f"{failed} FALLAN")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
