# Pinned to the patch version: `python:3.12-slim` would silently move under us, and the
# release manifest pins Python 3.12.0 as part of what produced the recorded predictions.
FROM python:3.12-slim-bookworm

# --- build-time metadata, surfaced by `docker inspect` -----------------------------
LABEL org.opencontainers.image.title="bank-marketing-propensity-api" \
      org.opencontainers.image.description="Inference service for the MMIA 6024 term-deposit propensity model" \
      org.opencontainers.image.source="https://github.com/PabloAndresE/mlops-bank-marketing" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first so the layer caches independently of the application code and the
# model artifact, which change far more often than the pins do.
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt

# The model artifact, its manifest and the input contract. Copied explicitly rather than
# with `COPY . .` so nothing unexpected (datasets, mlruns, notebooks) lands in the image.
COPY exports/bank_marketing_pipeline.joblib exports/bank_marketing_pipeline.joblib
COPY exports/input_example.json             exports/input_example.json
COPY release_manifest.json                  release_manifest.json
COPY service/                               service/

# Run as a non-root user. The service reads its artifact and writes nothing, so it does
# not need ownership of /app.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

# Integrity is verified at startup, so a failing healthcheck also catches a tampered
# artifact, not just a dead process. --start-period covers model load on a cold start.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys,json; \
r=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)); \
sys.exit(0 if r['status']=='ok' and r['integrity_verified'] else 1)"

CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
