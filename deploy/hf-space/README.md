---
title: Bank Marketing Propensity API
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Bank Marketing Propensity API

Servicio de inferencia del Taller 3 de MLOps (MMIA 6024, USFQ). Predice la propensión de
un cliente a contratar un depósito a plazo, sobre el dataset UCI Bank Marketing.

El contenedor **no se construye aquí**: se obtiene por digest desde el registro, de modo
que lo que corre es exactamente lo que el pipeline de CD construyó, probó y publicó.

| | |
|---|---|
| Imagen | `ghcr.io/pabloandrese/mlops-bank-marketing` |
| Digest | `sha256:4030a45c97054b89ddfd5b2bf33a8403af10e9cb70b0b89297648c656e70b5ca` |
| Modelo | versión 1, run `074cc9be0eeb400ea9c7f6f486bd78c2` |
| Bundle | `190061186ddc9e260e48f3b2633982694aa5a93411da4aa31059fccb66bf84e7` |
| Commit | `c9f9d768241c8fac8fb489c888ebea8ce4c70d3a` |
| Código | https://github.com/PabloAndresE/mlops-bank-marketing |

## Endpoints

- `GET /health` — estado, versión del modelo y verificación de integridad del artefacto
- `POST /predict` — inferencia; el contrato está en `service/contract.json`
- `GET /docs` — OpenAPI interactivo

## Ejemplo

```bash
curl -s https://pabloandrese-bank-marketing-api.hf.space/health

curl -s -X POST https://pabloandrese-bank-marketing-api.hf.space/predict \
  -H 'Content-Type: application/json' \
  -d @exports/input_example.json
```

## Verificación

El servicio comprueba al arrancar que el SHA-256 del artefacto coincide con el del
manifiesto del release y que reproduce las predicciones de control registradas. Si
cualquiera de las dos falla, `/health` reporta `integrity_verified: false` y el
healthcheck del contenedor lo marca como no sano.
