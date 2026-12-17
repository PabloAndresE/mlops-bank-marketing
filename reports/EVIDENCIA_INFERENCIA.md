# Evidencia de inferencia — local y en contenedor

Generado: 2026-12-17T19:30:48+00:00

- Imagen: `bank-marketing-api:1.0.0` (803MB)
- Usuario del contenedor: `appuser` (no root)
- Healthcheck de Docker: `healthy`

## GET /health (contenedor)

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "bank-marketing-propensity",
  "model_version": 1,
  "model_run_id": "074cc9be0eeb400ea9c7f6f486bd78c2",
  "artifact_sha256": "fdfdaf1f4a9f669ddd9b986fd09801c34dbc3f1fe69021a7d2e5ab81880ec9e9",
  "integrity_verified": true,
  "dataset_sha256": "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8",
  "git_commit": "5692910",
  "detail": null
}
```

## POST /predict — entrada válida (contenedor)

HTTP 200

```json
{
  "probability": 0.217653,
  "decision": "skip",
  "threshold": 0.5,
  "model_name": "bank-marketing-propensity",
  "model_version": 1,
  "model_run_id": "074cc9be0eeb400ea9c7f6f486bd78c2",
  "calibration_warning": "Score is rank-calibrated only; do not read it as a probability of subscription."
}
```

## POST /predict — entradas inválidas (contenedor)

Todas deben ser rechazadas con 422 antes de llegar al modelo.

| caso | payload | HTTP |
|---|---|---|
| categoría inexistente | `job='astronaut'` | **422** |
| edad negativa | `age=-1` | **422** |
| historial contradictorio | `was_contacted_before=0`, `pdays_since_contact=6.0` | **422** |
| campo desconocido | `agee=41` | **422** |
| tipo incorrecto | `age='cuarenta'` | **422** |
| macro fuera de rango | `nr.employed=99999` | **422** |
| falta campo obligatorio | falta `age` | **422** |

## Equivalencia local vs contenedor

El mismo registro puntuado con el pipeline exportado en local y por el contenedor devuelve el mismo score, lo que confirma que las versiones fijadas en `requirements-service.txt` reproducen el entorno del manifiesto.

```
local      : 0.217653
contenedor : 0.217653
coinciden  : True
```

## Comandos usados

```bash
docker build -t bank-marketing-api:1.0.0 .
docker run -d --name bm-api -p 8000:8000 bank-marketing-api:1.0.0
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"job": "technician", "marital": "married", "education": "professional.course", "default": "no", "housing": "yes", "loan": "no", "contact": "cellular", "month": "may", "day_of_week": "mon", "poutcome": "nonexistent", "age": 41, "campaign": 2, "previous": 0, "pdays_since_contact": null, "was_contacted_before": 0, "emp.var.rate": 1.1, "cons.price.idx": 93.994, "cons.conf.idx": -36.4, "euribor3m": 4.857, "nr.employed": 5191.0}'
```