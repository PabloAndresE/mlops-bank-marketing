# Operación: arquitectura, costos, rollback y escalabilidad

Documento de operación del Taller 3. Describe cómo se despliega el servicio, qué cuesta,
cómo se revierte y qué se midió bajo carga.

## Arquitectura híbrida

El proyecto es deliberadamente híbrido: el entrenamiento ocurre fuera de la nube y solo
el artefacto verificado cruza la frontera.

```
  LOCAL (estación de trabajo)                NUBE / SaaS gratuito
  ───────────────────────────                ─────────────────────────────────

  dataset UCI ──DVC──► pipeline
                         │
                         ▼
                   MLflow Registry            ┌─────────────────────────────┐
                   (sqlite, versionado)       │  GitHub                     │
                         │                    │  ┌───────────────────────┐  │
                         ▼                    │  │ Actions: CI           │  │
                 release_manifest.json        │  │  tests del contrato   │  │
                         │                    │  └───────────────────────┘  │
                         ▼                    │  ┌───────────────────────┐  │
                 bundle .tar.gz ──────push───►│  │ Actions: CD           │  │
                 (sha256 determinista)        │  │  verify → test →      │  │
                                              │  │  build → push         │  │
                                              │  └───────────┬───────────┘  │
                                              │              ▼              │
                                              │       ghcr.io (imagen)      │
                                              │       referenciada por      │
                                              │       @sha256:<digest>      │
                                              └──────────────┬──────────────┘
                                                             │ pull por digest
                                   ┌─────────────────────────▼──────────────┐
      almacenamiento privado       │  Servicio de inferencia                │
      del bundle (HF Hub,          │  FastAPI + uvicorn, escala a cero      │
      repo privado) ◄──────────────│  /health  /predict                     │
                                   └────────────────────────────────────────┘
```

**Por qué híbrido y no todo en la nube.** El entrenamiento necesita el dataset completo,
MLflow y 28 corridas; nada de eso tiene que vivir en producción. Lo que se despliega es un
único artefacto de 59 MB con su manifiesto, y el servicio arranca sin el pipeline presente
— propiedad que se verifica en cada clone limpio. La frontera entre los dos mundos es el
bundle, y es verificable por digest en ambos lados.

**Qué cruza la frontera y cómo se verifica.**

| Artefacto | Identidad | Quién la verifica |
|---|---|---|
| Dataset | SHA-256 en `dvc.lock` | `src/fetch_data.py` en cada `dvc repro` |
| Modelo | SHA-256 en `release_manifest.json` | `src/release.py --verify` |
| Bundle | SHA-256 del tarball | `src/bundle.py verify` y la descarga desde storage |
| Imagen | digest OCI `@sha256:` | el job de smoke de CD, que hace pull por digest |

Ningún paso del despliegue referencia una etiqueta mutable. `latest` se publica por
comodidad humana, pero lo que se prueba y lo que se despliega es el digest.

## Costos

Todo el camino corre en capas gratuitas, sin instrumento de pago.

| Componente | Servicio | Límite gratuito | Uso del proyecto | Costo |
|---|---|---|---|---|
| CI/CD | GitHub Actions | ilimitado en repos públicos | ~8 min por release | $0 |
| Registro de imagen | ghcr.io | gratis con el repo público | 595 MB por versión | $0 |
| Storage del bundle | HF Hub (repo privado) | sin límite declarado para repos privados pequeños | 20 MB por release | $0 |
| Cómputo del servicio | HF Space (Docker, CPU basic) | 2 vCPU / 16 GB, escala a cero | 1 instancia | $0 |

**Qué pasaría en GCP**, que era la opción por defecto del enunciado, para tener la
comparación honesta:

| Componente | Servicio | Costo mensual estimado |
|---|---|---|
| Imagen 595 MB | Artifact Registry | ~$0.06 (0.5 GB gratis, luego $0.10/GB) |
| Bundle 20 MB | Cloud Storage | $0 (5 GB gratis) |
| Servicio | Cloud Run | $0 con el free tier (2 M req/mes, 360k GB-s) |

Es decir: GCP también habría costado centavos. La razón de no usarlo no fue el precio sino
la fricción de habilitar facturación; queda documentado en `USO_IA.md` y abajo.

**Costo real de escalar.** El free tier aguanta un taller, no tráfico. A 1 req/s sostenida
durante un mes, Cloud Run costaría del orden de $5–15/mes según la memoria asignada, y
HF Spaces exigiría pasar a un tier de pago (desde $9/mes por CPU upgrade). El modelo no es
el costo dominante: lo es mantener una instancia caliente para evitar los arranques en frío.

## Rollback

Cada release es inmutable y está identificado por tres digests encadenados: bundle →
imagen → revisión desplegada. Revertir es volver a apuntar al digest anterior; no hay
reconstrucción, ni rebuild, ni riesgo de que el artefacto haya cambiado.

**Procedimiento.**

1. Identificar el digest bueno conocido:
   ```bash
   gh run list --workflow=cd.yml --limit 10
   gh run download <run-id> -n deployment-digest-<sha>
   cat deployment_digest.json      # trae image, digest y bundle_sha256
   ```
2. Verificar que ese artefacto sigue siendo el que dice ser, antes de revertir hacia él:
   ```bash
   docker pull ghcr.io/pabloandrese/mlops-bank-marketing@sha256:<digest>
   docker run -d -p 8000:8000 ghcr.io/pabloandrese/mlops-bank-marketing@sha256:<digest>
   python scripts/smoke_test.py --base-url http://localhost:8000
   ```
3. Repuntar el despliegue a ese digest (en el Space, editar el `FROM` del Dockerfile; en
   Cloud Run, `gcloud run services update --image ...@sha256:<digest>`).
4. Confirmar con smoke tests contra la URL pública y archivar el resultado.

**Tiempo estimado:** 3–5 minutos, dominado por el pull de la imagen.

**Qué NO es rollback.** Volver a correr el pipeline sobre un commit anterior reconstruye el
artefacto y produce bytes distintos (el entrenamiento no es bit-reproducible entre
plataformas). Eso es un release nuevo que se parece al viejo, no una reversión. Por eso el
procedimiento parte del digest publicado y nunca del código.

**Criterio de disparo.** Revertir si los smoke tests fallan tras un despliegue, si
`/health` reporta `integrity_verified: false`, o si las predicciones dejan de igualar los
control scores del manifiesto. Los tres son automáticos y los tres son binarios.

## Escalabilidad y rendimiento

Mediciones en `reports/LOAD_TEST.md`, generadas por `scripts/load_test.py`.

**Concurrencia.** El servicio es CPU-bound: `predict_proba` sobre un RandomForest de 400
árboles no libera el GIL de forma útil, así que la concurrencia real la da el número de
workers de uvicorn, no el event loop. Con 1 worker la latencia crece linealmente con la
concurrencia a partir de ~2 peticiones simultáneas.

**Arranque en frío.** Con escala a cero, la primera petición paga la carga del modelo y la
verificación de integridad del arranque. Es el costo deliberado de verificar: se prefiere
un arranque más lento a servir un artefacto no verificado.

**Límite conocido.** El modelo pesa 59 MB en memoria por worker, así que escalar por
workers multiplica la RAM. En una instancia de 512 MB caben 2–3 workers; más allá de eso
hay que escalar por instancias, no por procesos.

## Bloqueos encontrados

El enunciado pide documentarlos explícitamente.

- **Facturación de GCP.** `gcloud billing accounts list` reporta las dos cuentas del
  usuario con `open: False`. Habilitar `run.googleapis.com` sí funcionó, de modo que el
  billing no estaba realmente muerto, pero la señal contradictoria y la necesidad de
  vincular un instrumento de pago motivaron el cambio a proveedores con capa gratuita sin
  tarjeta, que el enunciado autoriza ("Se permite otro proveedor con capacidades
  equivalentes").
- **Acceso autenticado al servicio.** Se optó por un servicio público. El enunciado pide
  acceso autenticado; esta decisión la tomó el estudiante conscientemente y se documenta
  aquí en lugar de disimularse.
