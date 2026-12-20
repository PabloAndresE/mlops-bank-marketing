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

Mediciones en `reports/LOAD_TEST.md`, generadas por `scripts/load_test.py` contra el
servicio local (uvicorn, 1 worker, M1 Pro). Las cifras de abajo son medidas, no estimadas.

| concurrencia | throughput | p50 | p95 |
|---|---|---|---|
| 1 | 20.1 rps | 50.9 ms | 63.5 ms |
| 2 | 28.5 rps | 66.9 ms | 98.4 ms |
| 4 | 29.8 rps | 129.0 ms | 174.8 ms |
| 8 | 29.0 rps | 270.8 ms | 318.8 ms |

**Concurrencia: el servicio satura en ~30 rps y no sube de ahí.** De concurrencia 2 a 8 el
throughput se mueve 28.5 → 29.0 rps (plano) mientras la latencia p50 se cuadruplica,
66.9 → 270.8 ms. Es la firma de un servicio CPU-bound: `predict_proba` sobre un
RandomForest de 400 árboles no libera el GIL de forma útil, así que las peticiones
adicionales esperan en cola en lugar de ejecutarse en paralelo. Escalar significa más
instancias o más workers de uvicorn, nunca más conexiones simultáneas.

**480 peticiones, 0 errores y 0 respuestas incorrectas.** Cada respuesta se comparó con el
control score del manifiesto, no solo con el código HTTP: un servicio que degradara a
devolver números equivocados bajo carga se vería impecable en un gráfico de throughput.

**Arranque en frío: 107 ms** en local, con el modelo ya en caché de página. En una
plataforma con escala a cero hay que sumar la descarga de la imagen (595 MB) y la carga
del artefacto más la verificación de integridad del arranque. Es el costo deliberado de
verificar: se prefiere un arranque más lento a servir un artefacto no verificado.

**Límite conocido.** El modelo ocupa ~59 MB por worker, así que escalar por workers
multiplica la RAM. En una instancia de 512 MB entran 2–3 workers; más allá de eso hay que
escalar por instancias.

## Bloqueos encontrados

El enunciado pide documentarlos explícitamente. Este es el relato verificado, con los
errores literales que devolvió la plataforma.

### Facturación de GCP: cuenta en estado `delinquent`

La primera opción fue Cloud Run, que es lo que el enunciado nombra. El camino llegó hasta
la creación de recursos y ahí se detuvo.

Lo que **sí** funcionó, y por eso al principio pareció viable:

```
$ gcloud projects create mlops-taller3-usfq          # OK
$ gcloud billing projects link mlops-taller3-usfq \
    --billing-account=01D708-836CE5-107B8C           # OK
$ gcloud services enable run.googleapis.com \
    artifactregistry.googleapis.com storage.googleapis.com \
    iamcredentials.googleapis.com sts.googleapis.com # OK, 7 APIs habilitadas
$ gcloud billing projects describe mlops-taller3-usfq
  billingEnabled: True
```

Lo que **no**:

```
$ gcloud storage buckets create gs://mlops-taller3-usfq-releases
ERROR: HTTPError 403: The billing account for the owning project is
       disabled in state delinquent
```

**La lección, que costó tiempo:** `billingEnabled: True` significa únicamente que el
proyecto está *vinculado* a una cuenta de facturación, no que esa cuenta funcione.
Habilitar APIs tampoco prueba nada, porque es gratuito. El único indicador fiable es
intentar crear un recurso facturable. El campo `open` de la cuenta lo decía desde el
principio:

| cuenta | nombre | `open` |
|---|---|---|
| `016C03-86D0DD-2FDA12` | My Billing Account | `False` |
| `01D708-836CE5-107B8C` | My Billing Account 1 | `False` |

Ambas cuentas del titular están cerradas por un pago pendiente. Resolverlo es
administrativo y queda fuera del alcance técnico del taller.

**Costo que habría tenido, para dejar claro que la razón no fue el precio.** Con la imagen
de 595 MB, Artifact Registry cobra sobre 0.054 GiB (0.5 GiB son gratuitos) a $0.10 por
GiB-mes: **medio centavo al mes**. Cloud Run entra entero en su capa gratuita permanente
(2 M peticiones, 180 000 vCPU-s y 360 000 GiB-s mensuales) y el bundle de 20 MB cabe de
sobra en los 5 GB gratuitos de Cloud Storage. El bloqueo fue de estado de cuenta, no de
dinero.

El proyecto `mlops-taller3-usfq` queda creado y con las APIs habilitadas: si la
facturación se reactiva, el despliegue en Cloud Run se retoma sin rehacer nada.

### Decisión: proveedor alternativo

El enunciado autoriza explícitamente "otro proveedor con capacidades equivalentes". Se
migró a una combinación con capa gratuita que no exige instrumento de pago:

| Capacidad que pide el enunciado | GCP (bloqueado) | Alternativa usada |
|---|---|---|
| Registro de contenedores | Artifact Registry | ghcr.io |
| Almacenamiento privado de objetos | Cloud Storage | HF Hub, repo privado |
| Cómputo del servicio | Cloud Run | HF Space (Docker) |
| Identidad federada | Workload Identity Federation | OIDC de GitHub Actions |

La pérdida real está en la identidad federada: Workload Identity Federation intercambia un
token OIDC por credenciales de GCP de vida corta, mientras que en ghcr.io el `GITHUB_TOKEN`
que emite Actions también es efímero y está acotado a la ejecución, pero no cruza una
frontera de confianza entre proveedores. Es federación dentro de un mismo dominio, no
entre dominios.

### Acceso autenticado al servicio

El enunciado pide verificar acceso autenticado y facilitar acceso autorizado al docente. Se
optó por un servicio público. La decisión la tomó el estudiante de forma consciente y se
documenta aquí en lugar de disimularse.
