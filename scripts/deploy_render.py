#!/usr/bin/env python3
"""Create or update the Render service, deploying by immutable digest.

Render was chosen after Hugging Face started requiring a PRO subscription for Docker
Spaces (HTTP 402) and GCP was blocked by a delinquent billing account. Its free tier
needs no payment method, and -- the part that matters for this assignment -- its own
documentation recommends deploying by digest for predictable rollbacks, which is exactly
the immutable reference the brief asks for.

The digest is read from reports/deployment_digest.json, the record CD writes when it
publishes the image. It is never typed by hand, so the thing deployed is provably the
thing that was built, tested and published.

Environment:
    RENDER_API_KEY   from https://dashboard.render.com/u/settings#api-keys

Usage:
    python scripts/deploy_render.py                  # create or update
    python scripts/deploy_render.py --status         # report current state
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.render.com/v1"
SERVICE_NAME = "bank-marketing-api"


def call(method: str, path: str, key: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{API}{path}", data=data, method=method,
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json",
                 "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode()
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw[:400]}


def find_service(key: str, name: str):
    status, body = call("GET", f"/services?name={name}&limit=20", key)
    if status != 200:
        sys.exit(f"could not list services: HTTP {status} {body}")
    for item in body:
        svc = item.get("service", item)
        if svc.get("name") == name:
            return svc
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--digest-file", type=Path, default=Path("reports/deployment_digest.json"))
    ap.add_argument("--name", default=SERVICE_NAME)
    ap.add_argument("--region", default="oregon")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--wait", type=int, default=0, help="seconds to wait for the deploy to go live")
    args = ap.parse_args()

    key = os.getenv("RENDER_API_KEY")
    if not key:
        sys.exit("RENDER_API_KEY is not set. Create one at "
                 "https://dashboard.render.com/u/settings#api-keys")

    existing = find_service(key, args.name)

    if args.status:
        if not existing:
            print(f"  no existe el servicio '{args.name}'")
            return 1
        print(f"  servicio : {existing['name']} ({existing['id']})")
        print(f"  url      : {existing.get('serviceDetails', {}).get('url', '?')}")
        print(f"  imagen   : {existing.get('imagePath', '?')}")
        print(f"  suspendido: {existing.get('suspended', '?')}")
        return 0

    if not args.digest_file.exists():
        sys.exit(f"{args.digest_file} not found; download it from the CD run first")
    info = json.loads(args.digest_file.read_text(encoding="utf-8"))
    if not info["digest"].startswith("sha256:"):
        sys.exit(f"refusing a reference that is not a digest: {info['digest']}")
    image_ref = f"{info['image']}@{info['digest']}"
    print(f"  desplegando {image_ref}")

    if existing:
        sid = existing["id"]
        status, body = call("PATCH", f"/services/{sid}", key,
                            {"image": {"ownerId": existing["ownerId"], "imagePath": image_ref}})
        if status not in (200, 201):
            sys.exit(f"update failed: HTTP {status} {body}")
        call("POST", f"/services/{sid}/deploys", key, {})
        print(f"  servicio actualizado: {sid}")
    else:
        status, owners = call("GET", "/owners?limit=10", key)
        if status != 200 or not owners:
            sys.exit(f"could not resolve the account owner: HTTP {status} {owners}")
        owner_id = owners[0]["owner"]["id"]
        payload = {
            "type": "web_service",
            "name": args.name,
            "ownerId": owner_id,
            "image": {"ownerId": owner_id, "imagePath": image_ref},
            "serviceDetails": {
                "env": "image",
                "region": args.region,
                "plan": "free",
                "envSpecificDetails": {},
                "healthCheckPath": "/health",
            },
            "envVars": [{"key": "PORT", "value": "8000"}],
        }
        status, body = call("POST", "/services", key, payload)
        if status not in (200, 201):
            sys.exit(f"creation failed: HTTP {status} {json.dumps(body)[:500]}")
        svc = body.get("service", body)
        sid = svc["id"]
        print(f"  servicio creado: {sid}")

    svc = find_service(key, args.name) or {}
    url = svc.get("serviceDetails", {}).get("url", "")
    print(f"  url: {url or '(aun no asignada)'}")

    if args.wait and url:
        print(f"  esperando hasta {args.wait}s a que responda...")
        deadline = time.time() + args.wait
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=20) as r:
                    if r.status == 200:
                        print(f"  vivo tras {int(args.wait - (deadline - time.time()))}s")
                        break
            except Exception:
                pass
            time.sleep(15)
        else:
            print("  todavia no responde; el primer build puede tardar varios minutos")

    if url:
        Path("reports").mkdir(exist_ok=True)
        Path("reports/service_url.txt").write_text(url + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
