"""Audit the repository against every literal requirement in the Taller 2 brief.

Each check maps to a sentence in the brief, not to a remembered intention. Run from a
clean clone to see what the grader sees:

    python scripts/audit_taller2.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `service` imports when run from scripts/
RESULTS: list[tuple[str, str, bool, str]] = []


def check(section: str, requirement: str, ok: bool, evidence: str = "") -> None:
    RESULTS.append((section, requirement, bool(ok), evidence))


def exists(*paths: str) -> bool:
    return all((ROOT / p).exists() for p in paths)


def text(path: str) -> str:
    p = ROOT / path
    return p.read_text(encoding="utf-8") if p.exists() else ""


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def main() -> int:
    manifest = json.loads(text("release_manifest.json") or "{}")
    contract = json.loads(text("service/contract.json") or "{}")
    readme = text("README.md")

    # --- Objetivo -------------------------------------------------------------------
    check("Objetivo", "Continúa el proyecto del Taller 1 (no churn sintético)",
          exists("DECISIONS.md") and "bank" in text("dvc.yaml").lower(),
          "mismo repositorio e historia de commits")

    # --- 1. Versionamiento de datos y código (20 pts) ---------------------------------
    s = "1. Versionamiento (20)"
    check(s, "Código registrado en Git", bool(git("rev-parse", "HEAD")),
          f"{len(git('log', '--oneline').splitlines())} commits")
    check(s, "Datos mediante DVC o equivalente", exists("dvc.yaml", "dvc.lock"),
          "stage fetch_data con verificación de hash")
    check(s, "Documenta el commit", bool(manifest.get("lineage", {}).get("git", {}).get("commit")),
          manifest.get("lineage", {}).get("git", {}).get("short", ""))
    ds = manifest.get("lineage", {}).get("dataset_sha256", "")
    check(s, "Documenta el hash del dataset", len(ds) == 64 and ds in readme, ds[:24] + "...")
    check(s, "Documenta el procedimiento de recuperación",
          "dvc pull" in readme and "dvc repro" in readme,
          "dvc pull / dvc repro documentados en README")
    check(s, "Descriptor de datos (entregable nombrado)", exists("DATA_DESCRIPTOR.md"))

    # --- 2. Registro y linaje del modelo (20 pts) -------------------------------------
    s = "2. Modelo y linaje (20)"
    m = manifest.get("model", {})
    check(s, "Modelo en MLflow Model Registry",
          bool(m.get("registered_name")) and exists("mlflow_tracking.db"),
          f"{m.get('registered_name')} v{m.get('version')} alias {m.get('alias', 'champion')}")
    check(s, "Identifica versión", isinstance(m.get("version"), int), f"v{m.get('version')}")
    check(s, "Identifica run", len(str(m.get("source_run_id", ""))) == 32,
          str(m.get("source_run_id", ""))[:12] + "...")
    check(s, "Identifica métricas", bool(manifest.get("metrics", {}).get("test")),
          f"{len(manifest.get('metrics', {}).get('test', {}))} métricas de test")
    check(s, "Identifica hash", len(manifest.get("artifact", {}).get("sha256", "")) == 64,
          manifest.get("artifact", {}).get("sha256", "")[:24] + "...")
    check(s, "Identifica dependencias", len(manifest.get("dependencies", {})) >= 4,
          ", ".join(manifest.get("dependencies", {})))
    check(s, "Genera manifiesto de release", exists("release_manifest.json"))
    check(s, "Verifica integridad del artefacto RECUPERADO",
          "--verify-recovered" in text("src/release.py")
          and "download_artifacts" in text("src/release.py"),
          "descarga models:/...@champion y comprueba comportamiento")

    # --- 3. Servicio de inferencia (25 pts) -------------------------------------------
    s = "3. API y contrato (25)"
    app = text("service/app.py")
    schemas = text("service/schemas.py")
    check(s, "Implementa FastAPI", "FastAPI(" in app)
    check(s, "GET /health", '@app.get("/health"' in app)
    check(s, "POST /predict", '@app.post("/predict"' in app)
    # Compare against the contract rather than a hardcoded count: the feature set changes
    # with the selection regime, and a literal here silently fails when it does.
    from service.schemas import PredictRequest

    declared = set(contract.get("feature_order", []))
    in_schema = {
        f.alias or n for n, f in PredictRequest.model_fields.items()
    }
    check(s, "Esquema Pydantic adaptado a las variables del proyecto",
          bool("BaseModel" in schemas and declared and declared == in_schema),
          f"{len(declared)} variables, idénticas al contrato")
    check(s, "Valida entradas",
          'extra="forbid"' in schemas and "model_validator" in schemas,
          "dominios, rangos, extra=forbid y regla cruzada")
    check(s, "Devuelve la predicción", "probability" in schemas)
    check(s, "Devuelve la versión del modelo", "model_version" in schemas)
    # Look at imports and calls, not prose: the docstrings legitimately mention training.
    code_lines = [l for l in app.splitlines() if not l.strip().startswith(("#", '"', "'"))]
    imports = [l for l in code_lines if l.startswith(("import ", "from "))]
    check(s, "No reentrena",
          not any("src.train" in l or "sklearn" in l for l in imports)
          and not any(".fit(" in l for l in code_lines),
          f"solo importa {len(imports)} módulos, ninguno de entrenamiento; cero llamadas .fit()")

    # --- 4. Contenedorización (20 pts) ------------------------------------------------
    s = "4. Docker (20)"
    dockerfile = text("Dockerfile")
    reqs = text("requirements-service.txt")
    check(s, "Imagen con Dockerfile", exists("Dockerfile"))
    pinned = [l for l in reqs.splitlines() if "==" in l and not l.startswith("#")]
    check(s, "Dependencias fijadas", len(pinned) >= 15 and "scikit-learn==" in reqs,
          f"{len(pinned)} paquetes con versión exacta")
    check(s, "Pins coinciden con el manifiesto",
          all(f"{k}=={v}" in reqs for k, v in manifest.get("dependencies", {}).items()
              if k != "python"),
          "scikit-learn, numpy, scipy y pandas iguales al manifiesto")
    evid = text("reports/EVIDENCIA_INFERENCIA.md")
    check(s, "Ejecuta el contenedor y comprueba inferencia válida",
          "healthy" in evid and "probability" in evid,
          "reports/EVIDENCIA_INFERENCIA.md")
    check(s, "Documenta comandos de construcción y ejecución",
          "docker build -t" in readme and "docker run -d" in readme,
          "comandos docker nativos, no solo los targets de make")

    # --- 5. Pruebas y gobernanza (15 pts) ---------------------------------------------
    s = "5. Pruebas y gobernanza (15)"
    api_tests = text("tests/test_api.py")
    check(s, "Pruebas automatizadas de entradas válidas",
          "def test_predict_valid" in api_tests)
    check(s, "Pruebas automatizadas de entradas inválidas",
          api_tests.count("422") >= 8,
          f"{api_tests.count('422')} aserciones de rechazo")
    card = text("MODEL_CARD.md")
    check(s, "Ficha del modelo: riesgos", "## Riesgos" in card)
    check(s, "Ficha del modelo: limitaciones", "## Limitaciones" in card)
    check(s, "Ficha del modelo: condiciones de uso", "## Condiciones de uso" in card)

    # --- Entregables listados ---------------------------------------------------------
    s = "Entregables"
    check(s, "README reproducible", exists("README.md", "Makefile", "requirements.txt"))
    check(s, "Evidencias de inferencia local Y en contenedor",
          "local" in evid and "contenedor" in evid and "coinciden" in evid)
    check(s, "Mecanismo autorizado de acceso a los artefactos",
          "Acceso a los artefactos" in readme and exists("mlflow_tracking.db"))
    check(s, "Documenta el uso de IAG", exists("USO_IA.md"))
    secrets = git("grep", "-lIE", r"(api[_-]?key|secret|password)\s*=\s*['\"][^'\"]{8,}")
    check(s, "No publica secretos", not secrets, "sin credenciales en el árbol")

    # --- Coherencia documentación <-> artefactos --------------------------------------
    # Every figure a document quotes must match what the artifacts actually say. Checks
    # that only assert "a commit is mentioned" pass happily while the mentioned commit is
    # two releases stale, which is how the lineage section ended up quoting the previous
    # artifact's SHA-256 and a commit the manifest had already superseded.
    s = "Coherencia docs/artefactos"
    docs = {
        name: Path(name).read_text(encoding="utf-8").replace("\u2212", "-")
        for name in ("README.md", "MODEL_CARD.md", "DECISIONS.md", "DATA_DESCRIPTOR.md")
        if Path(name).exists()
    }
    blob = "\n".join(docs.values())

    real_sha = manifest["artifact"]["sha256"]
    # Build the set of hashes that legitimately appear, straight from the artifacts, and
    # flag anything else. Comparing only against the artifact SHA flags the run id and the
    # dvc.lock md5, which are correct -- an auditor that cries wolf gets ignored, so it has
    # to know what the project's real identifiers are.
    legitimate = {
        real_sha,
        manifest["lineage"]["dataset_sha256"],
        manifest["model"]["source_run_id"],
        contract.get("dataset_sha256", ""),
    }
    if Path("dvc.lock").exists():
        legitimate |= set(re.findall(r"\b([0-9a-f]{32,64})\b", Path("dvc.lock").read_text()))
    # Taller 3 added two more legitimate identities to the chain: the release bundle's
    # digest and the published image's digest. They are derived from their own records,
    # not hardcoded, so this keeps working when a new release changes both.
    for extra, keys in ((Path("dist/bundle_index.json"), ("sha256",)),
                        (Path("reports/deployment_digest.json"), ("digest", "bundle_sha256"))):
        if extra.exists():
            try:
                data = json.loads(extra.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            for k in keys:
                value = str(data.get(k, "")).removeprefix("sha256:")
                if value:
                    legitimate.add(value)
    stale = [
        h for h in set(re.findall(r"\b([0-9a-f]{32,64})\b", blob))
        if not any(good.startswith(h) or h.startswith(good) for good in legitimate if good)
    ]
    check(s, "Ningún hash obsoleto en los documentos",
          not stale, f"artefacto {real_sha[:16]}..." if not stale
          else f"no corresponden a ningún artefacto: {[h[:12] for h in stale]}")

    real_commit = manifest["lineage"]["git"]["short"]
    quoted = set(re.findall(r"`([0-9a-f]{7,8})`", blob))
    wrong = [h for h in quoted if not (h.startswith(real_commit) or real_commit.startswith(h))]
    check(s, "El commit citado es el del manifiesto",
          not wrong, f"{real_commit}" if not wrong else f"los docs citan {wrong}")

    run_id = manifest["model"]["source_run_id"]
    check(s, "El run citado es el del manifiesto",
          run_id in blob, f"{run_id[:12]}...")

    scores = manifest["integrity_check"]["scores"]
    check(s, "Los control scores citados son los del manifiesto",
          str(scores) in blob, f"{scores[:2]}...")

    for label, value in (
        ("test F1", manifest["metrics"]["test"]["f1"]),
        ("val F1", manifest["metrics"]["validation"]["f1"]),
        ("test ROC-AUC", manifest["metrics"]["test"]["roc_auc"]),
    ):
        check(s, f"{label} documentado coincide con el manifiesto",
              f"{value:.4f}" in blob, f"{value:.4f}")

    check(s, "El contrato documentado tiene el nº de variables real",
          str(contract["n_features"]) in blob, f"{contract['n_features']} variables")


    # --- Report -----------------------------------------------------------------------
    width = max(len(r) for _, r, _, _ in RESULTS) + 2
    current = None
    failed = 0
    for section, req, ok, evidence in RESULTS:
        if section != current:
            print(f"\n{section}")
            print("-" * (width + 12))
            current = section
        mark = "PASS" if ok else "FAIL"
        failed += not ok
        print(f"  [{mark}] {req:<{width}} {evidence}")

    total = len(RESULTS)
    print(f"\n{'=' * (width + 12)}")
    print(f"{total - failed}/{total} verificaciones pasan")
    if failed:
        print(f"{failed} FALLAN — ver arriba")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
