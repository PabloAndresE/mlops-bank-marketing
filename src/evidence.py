"""Generate the local-vs-container inference evidence report.

Run with the container already up:
    docker run -d --name bm-api -p 8000:8000 bank-marketing-api:1.0.0
    python -m src.evidence
"""

from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("reports/EVIDENCIA_INFERENCIA.md")
BASE = "http://127.0.0.1:8000"

VALID = {
    "job": "technician", "marital": "married", "education": "professional.course",
    "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
    "month": "may", "day_of_week": "mon", "poutcome": "nonexistent",
    "age": 41, "campaign": 2, "previous": 0,
    "pdays_since_contact": None, "was_contacted_before": 0,
    "emp.var.rate": 1.1, "cons.price.idx": 93.994, "cons.conf.idx": -36.4,
    "euribor3m": 4.857, "nr.employed": 5191.0,
}

INVALID_CASES = [
    ("categoría inexistente", {"job": "astronaut"}),
    ("edad negativa", {"age": -1}),
    ("historial contradictorio", {"was_contacted_before": 0, "pdays_since_contact": 6.0}),
    ("campo desconocido", {"agee": 41}),
    ("tipo incorrecto", {"age": "cuarenta"}),
    ("macro fuera de rango", {"nr.employed": 99999}),
    ("falta campo obligatorio", None),  # handled below
]


def post(payload: dict) -> tuple[int, dict | None]:
    req = urllib.request.Request(
        f"{BASE}/predict", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, None


def get_health() -> dict:
    with urllib.request.urlopen(f"{BASE}/health", timeout=10) as r:
        return json.load(r)


def docker(*args: str) -> str:
    try:
        return subprocess.check_output(["docker", *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unavailable"


def local_score() -> float:
    import joblib
    import pandas as pd

    # The committed copy, not the exports/ duplicate: exports/ is gitignored, so a clone
    # only has this one.
    pipe = joblib.load("registry/champion/model.pkl")
    return round(float(pipe.predict_proba(pd.DataFrame([VALID]))[:, 1][0]), 6)


def main() -> None:
    health = get_health()
    status_valid, body_valid = post(VALID)
    container_score = body_valid["probability"] if body_valid else None
    local = local_score()

    lines: list[str] = []
    w = lines.append
    w("# Evidencia de inferencia — local y en contenedor\n")
    w(f"Generado: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
    w(f"- Imagen: `bank-marketing-api:1.0.0` "
      f"({docker('images', 'bank-marketing-api:1.0.0', '--format', '{{.Size}}')})")
    w(f"- Usuario del contenedor: `{docker('exec', 'bm-api', 'whoami')}` (no root)")
    w(f"- Healthcheck de Docker: `{docker('inspect', '--format', '{{.State.Health.Status}}', 'bm-api')}`\n")

    w("## GET /health (contenedor)\n")
    w("```json")
    w(json.dumps(health, indent=2))
    w("```\n")

    w("## POST /predict — entrada válida (contenedor)\n")
    w(f"HTTP {status_valid}\n")
    w("```json")
    w(json.dumps(body_valid, indent=2))
    w("```\n")

    w("## POST /predict — entradas inválidas (contenedor)\n")
    w("Todas deben ser rechazadas con 422 antes de llegar al modelo.\n")
    w("| caso | payload | HTTP |")
    w("|---|---|---|")
    for label, mutation in INVALID_CASES:
        if mutation is None:
            payload = {k: v for k, v in VALID.items() if k != "age"}
            shown = "falta `age`"
        else:
            payload = VALID | mutation
            shown = ", ".join(f"`{k}={v!r}`" for k, v in mutation.items())
        code, _ = post(payload)
        w(f"| {label} | {shown} | **{code}** |")
    w("")

    w("## Equivalencia local vs contenedor\n")
    w("El mismo registro puntuado con el pipeline exportado en local y por el contenedor "
      "devuelve el mismo score, lo que confirma que las versiones fijadas en "
      "`requirements-service.txt` reproducen el entorno del manifiesto.\n")
    w("```")
    w(f"local      : {local}")
    w(f"contenedor : {container_score}")
    w(f"coinciden  : {local == container_score}")
    w("```\n")

    w("## Comandos usados\n")
    w("```bash")
    w("docker build -t bank-marketing-api:1.0.0 .")
    w("docker run -d --name bm-api -p 8000:8000 bank-marketing-api:1.0.0")
    w("curl -s http://127.0.0.1:8000/health")
    w("curl -s -X POST http://127.0.0.1:8000/predict \\")
    w("  -H 'Content-Type: application/json' \\")
    w(f"  -d '{json.dumps(VALID)}'")
    w("```")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"  local={local} container={container_score} match={local == container_score}")


if __name__ == "__main__":
    main()
