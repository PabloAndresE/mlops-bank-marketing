# syntax=docker/dockerfile:1

# --- build stage ------------------------------------------------------------------
# Dependencies are installed here and only the resulting site-packages travels to the
# runtime stage, so pip, its wheels cache and the build toolchain never ship.
FROM python:3.12-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements-service.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-service.txt

# The scientific wheels ship their own test suites and C headers, which are dead weight
# in a serving image: numpy, scipy, pandas and sklearn together carry well over a hundred
# megabytes of them. Removing them does not touch any import path the service uses -- the
# startup integrity check reproduces the manifest's control predictions, so if this ever
# removed something load-bearing the container would refuse to report healthy.
RUN set -eux; \
    find /install -type d -name tests -prune -exec rm -rf {} + ; \
    find /install -type d -name test -prune -exec rm -rf {} + ; \
    find /install -type d -name "__pycache__" -prune -exec rm -rf {} + ; \
    find /install -type f -name "*.pyc" -delete ; \
    find /install -type f -name "*.pyx" -delete ; \
    find /install -type f -name "*.pxd" -delete ; \
    find /install -type d -name "include" -path "*/numpy/*" -prune -exec rm -rf {} + ; \
    find /install -type f -name "*.so" -exec strip --strip-unneeded {} + 2>/dev/null || true

# --- runtime stage ----------------------------------------------------------------
# Pinned to the distro-patch tag: `python:3.12-slim` would silently move under us, and the
# release manifest pins the interpreter as part of what produced the recorded predictions.
FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.title="bank-marketing-propensity-api" \
      org.opencontainers.image.description="Inference service for the MMIA 6024 term-deposit propensity model" \
      org.opencontainers.image.source="https://github.com/PabloAndresE/mlops-bank-marketing" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY --from=builder /install /usr/local

# The model artifact, its manifest and the input contract. Copied explicitly rather than
# with `COPY . .` so nothing unexpected (datasets, mlruns, notebooks) lands in the image.
COPY registry/champion/model.pkl            registry/champion/model.pkl
COPY exports/input_example.json             exports/input_example.json
COPY release_manifest.json                  release_manifest.json
COPY service/                               service/

# Run as a non-root user. The service reads its artifact and writes nothing, so it does
# not need ownership of /app.
RUN useradd --create-home --uid 10001 appuser
USER appuser

# Cloud Run, Render and HF Spaces all inject the port through $PORT and each picks a
# different default, so the service must honour it instead of hardcoding 8000.
ENV PORT=8000
EXPOSE 8000

# Integrity is verified at startup, so a failing healthcheck also catches a tampered
# artifact, not just a dead process. --start-period covers model load on a cold start.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request,sys,json; \
r=json.load(urllib.request.urlopen(f\"http://127.0.0.1:{os.getenv('PORT','8000')}/health\", timeout=4)); \
sys.exit(0 if r['status']=='ok' and r['integrity_verified'] else 1)"

CMD ["sh", "-c", "exec uvicorn service.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
