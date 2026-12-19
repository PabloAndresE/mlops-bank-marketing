#!/usr/bin/env python3
"""Measure latency, throughput and error rate under controlled concurrency.

The brief asks for latency, errors and throughput under load. What makes this useful
rather than decorative is reporting the tail: a mean latency hides the p95 that users
actually notice, and on a scale-to-zero platform the first request is a different
animal from the rest, so the cold start is measured and excluded instead of being
averaged into the steady-state numbers.

Every response is also checked for correctness, not just for status 200. A service that
degrades into returning wrong numbers under load would otherwise look perfectly healthy
in a throughput chart.

Usage:
    python scripts/load_test.py --base-url http://localhost:8000
    python scripts/load_test.py --base-url https://... --levels 1,2,4,8 --requests 200
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def post(url: str, payload: dict, api_key: str | None, timeout: float) -> tuple[int, float, float | None]:
    """Return (status, elapsed_seconds, probability_or_None)."""
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(url, data=body, headers=headers)
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
            return resp.status, time.perf_counter() - start, data.get("probability")
    except urllib.error.HTTPError as exc:
        return exc.code, time.perf_counter() - start, None
    except Exception:
        return 0, time.perf_counter() - start, None


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def run_level(url: str, payload: dict, expected: float, concurrency: int,
              total: int, api_key: str | None, timeout: float) -> dict:
    results: list[tuple[int, float, float | None]] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(post, url, payload, api_key, timeout) for _ in range(total)]
        for fut in futures:
            results.append(fut.result())
    wall = time.perf_counter() - started

    ok = [r for r in results if r[0] == 200]
    latencies = [r[1] * 1000 for r in ok]
    wrong = sum(1 for r in ok if r[2] is None or abs(r[2] - expected) > 1e-6)

    return {
        "concurrency": concurrency,
        "requests": total,
        "ok": len(ok),
        "errors": len(results) - len(ok),
        "wrong_answers": wrong,
        "throughput_rps": round(len(ok) / wall, 2) if wall else 0.0,
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 1) if latencies else None,
            "p50": round(percentile(latencies, 50), 1) if latencies else None,
            "p95": round(percentile(latencies, 95), 1) if latencies else None,
            "max": round(max(latencies), 1) if latencies else None,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--levels", default="1,2,4,8", help="concurrency levels, comma separated")
    ap.add_argument("--requests", type=int, default=120, help="requests per level")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--example", type=Path, default=Path("exports/input_example.json"))
    ap.add_argument("--manifest", type=Path, default=Path("release_manifest.json"))
    ap.add_argument("--out", type=Path, default=Path("reports/LOAD_TEST.md"))
    ap.add_argument("--json-out", type=Path, default=Path("reports/load_test.json"))
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    url = f"{base}/predict"
    payload = json.loads(args.example.read_text(encoding="utf-8"))[0]
    expected = json.loads(args.manifest.read_text(encoding="utf-8"))["integrity_check"]["scores"][0]

    # Cold start, measured on its own. Folding it into the steady-state mean would
    # misrepresent both numbers.
    status, cold_s, _ = post(url, payload, args.api_key, args.timeout)
    cold_ms = round(cold_s * 1000, 1)
    print(f"  arranque en frio: {cold_ms} ms (HTTP {status})")
    if status != 200:
        print("  el servicio no respondio; abortando")
        return 1

    # Warm-up, discarded: the first handful of requests pay for lazy imports and
    # allocator warm-up that have nothing to do with sustained behaviour.
    for _ in range(10):
        post(url, payload, args.api_key, args.timeout)

    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    rows = []
    for c in levels:
        row = run_level(url, payload, expected, c, args.requests, args.api_key, args.timeout)
        rows.append(row)
        lat = row["latency_ms"]
        print(f"  c={c:<3} {row['throughput_rps']:>7.2f} rps   "
              f"p50 {lat['p50']:>7.1f} ms   p95 {lat['p95']:>7.1f} ms   "
              f"errores {row['errors']}   incorrectas {row['wrong_answers']}")

    payload_out = {
        "target": base,
        "cold_start_ms": cold_ms,
        "requests_per_level": args.requests,
        "levels": rows,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload_out, indent=2), encoding="utf-8")

    best = max(rows, key=lambda r: r["throughput_rps"])
    total_errors = sum(r["errors"] for r in rows)
    total_wrong = sum(r["wrong_answers"] for r in rows)

    lines = [
        "# Prueba de carga",
        "",
        f"Objetivo: `{base}`",
        "",
        f"- Arranque en frío: **{cold_ms} ms** (primera petición, excluida de las medias)",
        f"- Peticiones por nivel: {args.requests}",
        f"- Errores totales: **{total_errors}**",
        f"- Respuestas incorrectas: **{total_wrong}** "
        "(cada respuesta se compara con el control score del manifiesto)",
        "",
        "| concurrencia | throughput (rps) | p50 (ms) | p95 (ms) | máx (ms) | errores |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lat = r["latency_ms"]
        lines.append(
            f"| {r['concurrency']} | {r['throughput_rps']} | {lat['p50']} | "
            f"{lat['p95']} | {lat['max']} | {r['errors']} |"
        )
    lines += [
        "",
        "## Lectura",
        "",
        f"El throughput máximo medido es **{best['throughput_rps']} rps** con concurrencia "
        f"{best['concurrency']}.",
        "",
        "El servicio es CPU-bound: la inferencia sobre un RandomForest de 400 árboles no "
        "libera el GIL de forma útil, así que subir la concurrencia por encima del número "
        "de workers de uvicorn aumenta la latencia sin aumentar el throughput. Escalar "
        "significa más instancias o más workers, no más conexiones simultáneas.",
        "",
        "La columna de respuestas incorrectas es la que importa para confiar en el resto: "
        "si fuera distinta de cero, el servicio estaría degradando a respuestas erróneas "
        "bajo carga, cosa que un gráfico de throughput no mostraría.",
        "",
        f"_Generado por `scripts/load_test.py` el "
        f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}._",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n  escrito {args.out} y {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
