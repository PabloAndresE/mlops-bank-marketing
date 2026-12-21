#!/usr/bin/env python3
"""Audit the Taller 3 deliverables against the brief, verifying rather than trusting.

The Taller 2 auditor taught a lesson worth repeating: checks that assert a value is
*mentioned* somewhere will happily pass while the value is stale. The README once cited
an artifact hash that had been dead for three commits and the audit was green. So every
check here compares a documented figure against its source of truth -- the manifest, the
deployment record, the live service -- and the identifiers are derived from artifacts
rather than hardcoded.

Usage:
    python scripts/audit_taller3.py
    python scripts/audit_taller3.py --skip-live    # no network
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    return bool(ok)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-live", action="store_true")
    ap.add_argument("--gcloud-account", default=None,
                    help="cuenta de gcloud con acceso al proyecto, si no es la activa")
    args = ap.parse_args()

    manifest = read_json(ROOT / "release_manifest.json") or {}
    digest_rec = read_json(ROOT / "reports" / "deployment_digest.json") or {}
    bundle_idx = read_json(ROOT / "dist" / "bundle_index.json") or {}
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    operacion = (ROOT / "OPERACION.md").read_text(encoding="utf-8") \
        if (ROOT / "OPERACION.md").exists() else ""
    cd = (ROOT / ".github/workflows/cd.yml").read_text(encoding="utf-8") \
        if (ROOT / ".github/workflows/cd.yml").exists() else ""
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8") \
        if (ROOT / ".github/workflows/ci.yml").exists() else ""

    # --- 1. Release verificable, almacenamiento y linaje ---------------------------
    print("\n[1] Release verificable, almacenamiento y linaje")

    check("src/bundle.py existe con build/verify/recover",
          all(re.search(rf"^def {k}\(", (ROOT / "src/bundle.py").read_text(encoding="utf-8"), re.M)
              for k in ("build", "verify", "recover"))
          if (ROOT / "src/bundle.py").exists() else False)

    src_bundle = (ROOT / "src/bundle.py").read_text(encoding="utf-8") \
        if (ROOT / "src/bundle.py").exists() else ""
    check("el bundle es determinista (gzip mtime=0)",
          "mtime=0" in src_bundle,
          "sin mtime=0 el digest cambia en cada build")

    # dist/ is build output and deliberately untracked, so a fresh clone has no
    # bundle_index.json until someone runs `python -m src.bundle build`. Falling back to
    # the deployment record, which is versioned and carries the same hash, lets the audit
    # mean something on a clean checkout instead of failing for a file that is absent by
    # design -- the exact state the evaluator will be in.
    bundle_sha = bundle_idx.get("sha256") or digest_rec.get("bundle_sha256", "")
    source = "dist/bundle_index.json" if bundle_idx.get("sha256") else "deployment_digest.json"
    check("el sha256 del bundle está registrado",
          bool(re.fullmatch(r"[0-9a-f]{64}", bundle_sha)),
          f"{bundle_sha[:16]}... (según {source})")

    if bundle_sha:
        check("el sha del bundle citado en el README es el real",
              bundle_sha in readme, f"esperado {bundle_sha[:16]}...")

    art_sha = manifest.get("artifact", {}).get("sha256", "")
    check("el sha del artefacto citado en el README es el del manifiesto",
          bool(art_sha) and art_sha in readme, f"{art_sha[:16]}...")

    # Markdown wraps, so a phrase can be split across lines. Normalise whitespace before
    # looking for one, or the check fails on formatting rather than on substance.
    operacion_flat = re.sub(r"\s+", " ", operacion.lower())
    check("el almacenamiento es privado (PAP + UBLA documentado)",
          "public access prevention" in operacion_flat
          and "uniform bucket-level access" in operacion_flat)

    check("CD verifica el round-trip del almacenamiento",
          "STORAGE ROUND-TRIP FAILED" in cd,
          "descarga el bundle y recalcula el hash")

    # --- 2. Pruebas automatizadas y CI ---------------------------------------------
    print("\n[2] Pruebas automatizadas y CI")

    check("existe el workflow de CI", bool(ci))
    check("CI corre en push y pull_request",
          "push:" in ci and "pull_request:" in ci)
    check("CI tiene permisos mínimos declarados",
          "permissions:" in ci and "contents: read" in ci)
    check("CI conserva evidencias", "upload-artifact" in ci)

    # `-p no:cacheprovider` avoids writing to .pytest_cache during an audit, and the
    # count is parsed from the explicit "collected N items" line rather than from the
    # quiet summary, whose format changes with addopts.
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only",
                              "-p", "no:cacheprovider"],
                             cwd=ROOT, capture_output=True, text=True, timeout=180)
        m = (re.search(r"collected (\d+) items?", out.stdout)
             or re.search(r"(\d+) tests? collected", out.stdout))
        n_tests = int(m.group(1)) if m else 0
    except Exception:
        n_tests = 0
    check("la suite tiene tests y se puede recolectar", n_tests > 0, f"{n_tests} tests")

    cited = re.search(r"(\d+)\s+tests", readme)
    if cited and n_tests:
        check("el conteo de tests citado en el README es el real",
              int(cited.group(1)) == n_tests,
              f"README dice {cited.group(1)}, hay {n_tests}")

    check("pytest.ini pone la raíz en sys.path",
          (ROOT / "pytest.ini").exists()
          and "pythonpath" in (ROOT / "pytest.ini").read_text(encoding="utf-8"),
          "sin esto, `pytest` a secas falla aunque `python -m pytest` pase")

    # --- 3. CD, identidad federada y registro --------------------------------------
    print("\n[3] CD automatizado, identidad y registro de imagen")

    check("existe el workflow de CD", bool(cd))
    check("CD se dispara por tag de versión", 'tags: ["v*"]' in cd)
    check("CD usa identidad federada (WIF)",
          "google-github-actions/auth@v2" in cd and "workload_identity_provider" in cd)
    check("CD pide id-token: write (OIDC)", "id-token: write" in cd)
    check("no hay claves de cuenta de servicio en el repositorio",
          not any(p.name.endswith(".json") and "service_account" in p.read_text(errors="ignore")[:500]
                  for p in ROOT.glob("*.json")),
          "WIF existe precisamente para no tener claves")
    check("CD despliega por digest, no por tag",
          "@${{ needs.publish.outputs.digest }}" in cd)
    check("CD verifica que la revisión corriendo use el digest",
          "DIGEST MISMATCH" in cd,
          "sin esto el deploy podría dejar una revisión vieja y reportar éxito")

    digest = digest_rec.get("digest", "")
    check("el registro de despliegue tiene un digest sha256",
          digest.startswith("sha256:"), digest[:24])
    if digest:
        check("el digest citado en el README es el desplegado",
              digest in readme, f"{digest[:24]}...")

    # The committed record and the prose quoting it must name the same image. They drifted
    # once: the sync job rewrote the markdown but not reports/deployment_digest.json, so a
    # fresh clone carried a record naming one release and a README naming the next. Both
    # files were internally valid, which is why only a cross-check catches it.
    readme_digests = set(re.findall(r"sha256:[0-9a-f]{64}", readme))
    if digest and readme_digests:
        check("el registro y la documentación citan la misma imagen",
              readme_digests == {digest},
              f"registro {digest[:19]}... vs README {sorted(readme_digests)[0][:19]}..."
              if readme_digests != {digest} else "coinciden")

    # The documented digest must match what Cloud Run is actually serving. Every release
    # rebuilds the image, so a document that names a digest goes stale the moment the next
    # tag ships -- and nothing else in the audit would notice, because the hash is
    # perfectly well-formed and belongs to a real image. Only the live service can settle
    # it.
    #
    # If gcloud cannot answer, this reports FAIL rather than quietly skipping. "Could not
    # verify" is not "verified": an earlier version skipped on error and the audit showed
    # a clean 42/42 while this check had never run at all.
    if not args.skip_live:
        cmd = ["gcloud", "run", "services", "describe", "bank-marketing-api",
               "--region=us-central1", "--project=mlops-taller3-usfq",
               "--format=value(spec.template.spec.containers[0].image)"]
        if args.gcloud_account:
            cmd.append(f"--account={args.gcloud_account}")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            running, err = proc.stdout.strip(), proc.stderr.strip()
        except Exception as exc:
            running, err = "", f"{type(exc).__name__}: {exc}"

        if running:
            live_digest = running.split("@")[-1] if "@" in running else ""
            check("el digest documentado es el que Cloud Run sirve",
                  bool(live_digest) and live_digest in readme,
                  f"sirviendo {live_digest[:24]}...")
            check("la revisión activa está desplegada por digest, no por tag",
                  "@sha256:" in running, running.split("/")[-1][:40])
        else:
            hint = "reautentique gcloud o use --gcloud-account" \
                if "auth" in err.lower() or "reauth" in err.lower() else err[:90]
            check("el digest documentado es el que Cloud Run sirve", False,
                  f"no se pudo consultar el servicio: {hint}")

    # --- 4. Servicio desplegado, smoke test y acceso -------------------------------
    print("\n[4] Servicio desplegado, smoke test y acceso")

    url_match = re.search(r"https://[a-z0-9-]+\.a\.run\.app", readme)
    check("el README publica la URL del servicio", bool(url_match),
          url_match.group(0) if url_match else "")

    check("existe scripts/smoke_test.py", (ROOT / "scripts/smoke_test.py").exists())
    smoke_src = (ROOT / "scripts/smoke_test.py").read_text(encoding="utf-8") \
        if (ROOT / "scripts/smoke_test.py").exists() else ""
    check("el smoke test compara contra los control scores",
          "integrity_check" in smoke_src and "expected_scores" in smoke_src,
          "no basta con que devuelva 200")
    check("el smoke test cubre entradas inválidas",
          "invalid_cases" in smoke_src and "422" in smoke_src)

    smoke_ev = read_json(ROOT / "reports" / "smoke_cloud.json")
    if smoke_ev:
        total, passed = smoke_ev.get("total", 0), smoke_ev.get("passed", 0)
        check("la evidencia de smoke test está completa y en verde",
              total > 0 and passed == total, f"{passed}/{total}")

    if url_match and not args.skip_live:
        try:
            # Build the TLS context from certifi when available. The default context
            # depends on how the interpreter was installed, and on this machine a stale
            # SSL_CERT_FILE pointing at a deleted venv broke every Python TLS client --
            # an auditor that fails for that reason reports a problem the service does
            # not have.
            try:
                import certifi
                ctx = __import__("ssl").create_default_context(cafile=certifi.where())
            except ImportError:
                ctx = None
            with urllib.request.urlopen(f"{url_match.group(0)}/health",
                                        timeout=45, context=ctx) as r:
                live = json.loads(r.read().decode())
            check("el servicio responde en vivo", r.status == 200, f"HTTP {r.status}")
            check("el servicio en vivo reporta integridad verificada",
                  bool(live.get("integrity_verified")))
            check("el artefacto servido es el del manifiesto",
                  live.get("artifact_sha256") == art_sha,
                  f"{str(live.get('artifact_sha256'))[:16]}...")
            check("la versión servida es la del manifiesto",
                  live.get("model_version") == manifest.get("model", {}).get("version"))
        except Exception as exc:
            check("el servicio responde en vivo", False, f"{type(exc).__name__}: {exc}")

    # --- 5. Escalabilidad, rollback y documentación --------------------------------
    print("\n[5] Escalabilidad, rollback y documentación")

    check("existe OPERACION.md", bool(operacion))
    check("documenta el diagrama de arquitectura híbrida",
          "arquitectura híbrida" in operacion.lower() and "┌" in operacion)
    check("documenta el análisis de costos",
          "## Costos" in operacion and "$" in operacion)
    check("documenta el procedimiento de rollback",
          "## Rollback" in operacion and "update-traffic" in operacion)
    check("distingue rollback de reconstrucción",
          "NO es rollback" in operacion,
          "repointar a un digest != reconstruir desde el código")
    check("documenta concurrencia con cifras medidas",
          "rps" in operacion and "p95" in operacion)
    check("documenta los bloqueos encontrados",
          "## Bloqueos" in operacion and "delinquent" in operacion)

    load_ev = read_json(ROOT / "reports" / "load_test_cloud.json")
    if load_ev:
        wrong = sum(l.get("wrong_answers", 0) for l in load_ev.get("levels", []))
        errs = sum(l.get("errors", 0) for l in load_ev.get("levels", []))
        check("la prueba de carga en la nube no tuvo respuestas incorrectas",
              wrong == 0, f"{wrong} incorrectas")
        check("la prueba de carga en la nube no tuvo errores", errs == 0, f"{errs} errores")

    # --- transversal: sin secretos -------------------------------------------------
    print("\n[*] Gobernanza")
    leaked = []
    for pat, label in [(r"hf_[A-Za-z0-9]{30,}", "token de HF"),
                       (r"ghp_[A-Za-z0-9]{30,}", "token de GitHub"),
                       (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "clave privada")]:
        for p in list(ROOT.glob("*.md")) + list(ROOT.glob("**/*.yml")) + list(ROOT.glob("scripts/*.py")):
            if ".venv" in str(p) or ".git/" in str(p):
                continue
            if re.search(pat, p.read_text(errors="ignore")):
                leaked.append(f"{label} en {p.name}")
    check("no hay secretos en el repositorio", not leaked, "; ".join(leaked))

    # --- report --------------------------------------------------------------------
    width = max(len(n) for n, _, _ in RESULTS) + 2
    print("\n" + "=" * (width + 16))
    failed = 0
    for name, ok, detail in RESULTS:
        failed += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<{width}} {detail}")
    total = len(RESULTS)
    print("=" * (width + 16))
    print(f"{total - failed}/{total} verificaciones")
    if failed:
        print(f"{failed} FALLAN")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
