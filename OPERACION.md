# Operación: arquitectura, costos, rollback y escalabilidad

Documento de operación del Taller 3. Describe cómo se despliega el servicio, qué cuesta,
cómo se revierte y qué se midió bajo carga.

**Servicio desplegado:** https://bank-marketing-api-fvzmlob4zq-uc.a.run.app

| | |
|---|---|
| Plataforma | Google Cloud Run (`us-central1`, proyecto `mlops-taller3-usfq`) |
| Imagen | `us-central1-docker.pkg.dev/mlops-taller3-usfq/bank-marketing/bank-marketing-api` |
| Digest desplegado | `sha256:bd5a046c121c1edfa25bf26b9f23cfe42203321b8b554dea0644887fb4d36c91` (release `v1.5.0`) |
| Bundle | `190061186ddc9e260e48f3b2633982694aa5a93411da4aa31059fccb66bf84e7` |
| Modelo | `bank-marketing-propensity` v1, run `074cc9be0eeb400ea9c7f6f486bd78c2` |
| Artefacto | `fdfdaf1f4a9f669ddd9b986fd09801c34dbc3f1fe69021a7d2e5ab81880ec9e9` |

## Arquitectura híbrida

El proyecto es deliberadamente híbrido: el entrenamiento ocurre fuera de la nube y solo
el artefacto verificado cruza la frontera.

```
  LOCAL (estación de trabajo)              GITHUB                    GOOGLE CLOUD
  ───────────────────────────              ──────                    ────────────

  dataset UCI ──DVC──► pipeline
                         │
                         ▼
                  MLflow Registry
                  (sqlite, versionado)
                         │
                         ▼
               release_manifest.json
                         │
                         ▼
                 bundle .tar.gz
                 (sha256 determinista)
                         │
                         │ git push --tags
                         ▼
                              ┌────────────────────────┐
                              │ Actions: CI            │
                              │  tests del contrato    │
                              │  en cada push/PR       │
                              └────────────────────────┘
                              ┌────────────────────────┐
                              │ Actions: CD (tag v*)   │      ┌──────────────────┐
                              │                        │      │ Cloud Storage    │
                              │ 1. build+verify bundle │─────►│ bucket privado   │
                              │ 2. descarga y re-hash  │◄─────│ (PAP + UBLA)     │
                              │ 3. tests del contrato  │      └──────────────────┘
                              │ 4. docker build        │      ┌──────────────────┐
                              │ 5. push ───────────────│─────►│ Artifact Registry│
                              │ 6. deploy por digest   │      │  @sha256:...     │
                              │ 7. verifica la revisión│      └────────┬─────────┘
                              │ 8. smoke + carga       │               │ por digest
                              └───────────┬────────────┘               ▼
                                          │              ┌──────────────────────────┐
                              OIDC ───────┘              │  Cloud Run               │
                              (sin claves)               │  FastAPI + uvicorn       │
                                   ▲                     │  escala a cero, máx 4    │
                                   │                     │  /health  /predict       │
                     Workload Identity Federation        └──────────────────────────┘
                     pool `github` ─ provider OIDC
                     condición: repository == PabloAndresE/mlops-bank-marketing
```

**Por qué híbrido y no todo en la nube.** El entrenamiento necesita el dataset completo,
MLflow y 28 corridas; nada de eso tiene que vivir en producción. Lo que se despliega es un
único artefacto de 59 MB con su manifiesto, y el servicio arranca sin el pipeline presente
— propiedad que se verifica en cada clone limpio. La frontera entre los dos mundos es el
bundle, y es verificable por digest en ambos lados.

**Almacenamiento privado:** el bucket `mlops-taller3-usfq-releases` tiene *public access
prevention* en modo `enforced` y *uniform bucket-level access* habilitado. Lo primero
impide que el bucket u objeto se vuelva público aunque alguien lo intente; lo segundo
elimina las ACL por objeto, de modo que IAM es el único camino de acceso y no existe un
permiso suelto que pueda exponer un release por accidente.

```bash
gcloud storage buckets describe gs://mlops-taller3-usfq-releases \
  --format="value(public_access_prevention, uniform_bucket_level_access.enabled)"
```

**Qué cruza la frontera y cómo se verifica.**

| Artefacto | Identidad | Quién la verifica |
|---|---|---|
| Dataset | SHA-256 en `dvc.lock` | `src/fetch_data.py` en cada `dvc repro` |
| Modelo | SHA-256 en `release_manifest.json` | `src/release.py --verify` |
| Bundle | SHA-256 del tarball | `src/bundle.py verify`, y CD lo re-descarga de GCS y lo vuelve a hashear |
| Imagen | digest OCI `@sha256:` | el job de deploy, que compara la revisión corriendo contra el digest publicado |

Ningún paso del despliegue referencia una etiqueta mutable. `latest` se publica por
comodidad humana, pero lo que se despliega y lo que se prueba es el digest.

## Identidad federada y permisos

No existe ninguna clave de cuenta de servicio, ni en el repositorio ni en los secrets de
GitHub. La autenticación es Workload Identity Federation: GitHub emite un token OIDC
válido solo para esa ejecución, Google lo intercambia por credenciales que expiran con el
job.

| Elemento | Valor |
|---|---|
| Pool | `projects/8769327364/locations/global/workloadIdentityPools/github` |
| Provider | `github-provider`, issuer `https://token.actions.githubusercontent.com` |
| Condición de atributo | `assertion.repository == 'PabloAndresE/mlops-bank-marketing'` |
| Cuenta de servicio | `github-deployer@mlops-taller3-usfq.iam.gserviceaccount.com` |
| Roles | `artifactregistry.writer`, `run.admin`, `storage.objectAdmin` |

La condición de atributo es la parte que suele faltar: sin ella, **cualquier** repositorio
de GitHub puede presentar un token OIDC válido y asumir la identidad, porque todos los
tokens los firma el mismo emisor. Con ella, el intercambio solo procede si el token
declara este repositorio.

Lo que hay en el repositorio son *variables*, no secretos: el ID del proyecto, la región,
la ruta del provider y el correo de la cuenta de servicio. Ninguno es confidencial;
conocerlos no permite usarlos.

## Costos

Medidos contra los precios publicados, con el uso real del proyecto.

| Componente | Servicio | Capa gratuita | Uso real | Costo |
|---|---|---|---|---|
| CI/CD | GitHub Actions | ilimitado en repos públicos | ~10 min por release | $0 |
| Registro | Artifact Registry | 0.5 GiB/mes por cuenta | 0.554 GiB (imagen de 595 MB) | **~$0.005/mes** |
| Bundle | Cloud Storage | 5 GB | 20 MB por release | $0 |
| Servicio | Cloud Run | 2 M req, 180 000 vCPU-s, 360 000 GiB-s al mes | muy por debajo | $0 |

**Total: menos de un centavo al mes.** El único rubro que excede su capa gratuita es el
registro, y por 0.054 GiB.

**Costo real de escalar.** La capa gratuita aguanta un taller, no tráfico sostenido. A
1 req/s durante un mes, Cloud Run costaría del orden de $5–15 según la memoria asignada.
El modelo no es el costo dominante: lo es mantener una instancia caliente para evitar los
arranques en frío. Con `--min-instances 1` se paga la instancia completa aunque no reciba
tráfico; la configuración actual (`min-instances 0`) cambia dinero por latencia en la
primera petición, que para un servicio evaluado por un docente es el trato correcto.

**Reducción aplicada.** La imagen pasó de 803 MB a 595 MB con un build multi-stage que
descarta las suites de pruebas y los headers que numpy, scipy, pandas y scikit-learn
traen dentro de sus wheels. El contenedor sigue devolviendo exactamente los control
scores del manifiesto, así que la poda no tocó nada que el servicio use.

## Rollback

Cada release es inmutable y está identificado por dos digests encadenados: bundle →
imagen. Revertir es repuntar al digest anterior; no hay reconstrucción.

**Procedimiento.**

1. Listar las revisiones y ver qué digest sirve cada una:
   ```bash
   gcloud run revisions list --service=bank-marketing-api --region=us-central1 \
     --format="table(name, status.conditions[0].lastTransitionTime, spec.containers[0].image)"
   ```
2. Recuperar el registro del release al que se quiere volver:
   ```bash
   gh run list --workflow=cd.yml --limit 10
   gh run download <run-id> --pattern "deployment-digest-*"
   cat deployment_digest.json      # image, digest, bundle_sha256, commit
   ```
3. Verificar ese artefacto **antes** de revertir hacia él:
   ```bash
   docker run -d -p 8000:8000 <image>@sha256:<digest>
   python scripts/smoke_test.py --base-url http://localhost:8000
   ```
4. Repuntar el tráfico. Dos variantes:
   ```bash
   # a una revisión que ya existe: instantáneo, sin pull
   gcloud run services update-traffic bank-marketing-api \
     --region=us-central1 --to-revisions=<revision>=100

   # a un digest concreto
   gcloud run deploy bank-marketing-api --region=us-central1 \
     --image <image>@sha256:<digest>
   ```
5. Confirmar contra la URL pública y archivar la evidencia:
   ```bash
   python scripts/smoke_test.py --base-url https://bank-marketing-api-fvzmlob4zq-uc.a.run.app \
     --json-out reports/smoke_rollback.json
   ```

**Tiempo estimado:** segundos con `update-traffic` sobre una revisión existente, 2–3
minutos si hay que desplegar un digest que Cloud Run aún no tiene.

**Qué NO es rollback.** Volver a correr el pipeline sobre un commit anterior reconstruye
el artefacto y produce bytes distintos; el entrenamiento no es bit-reproducible entre
plataformas. Eso es un release nuevo que se parece al viejo, no una reversión. Por eso el
procedimiento parte del digest publicado y nunca del código.

**Criterio de disparo.** Revertir si los smoke tests fallan tras un despliegue, si
`/health` reporta `integrity_verified: false`, o si las predicciones dejan de igualar los
control scores del manifiesto. Los tres son automáticos y los tres son binarios.

## Escalabilidad y rendimiento

Dos mediciones, porque miden cosas distintas. Ambas generadas por `scripts/load_test.py`,
que además de latencia y errores compara **cada** respuesta con el control score del
manifiesto.

### Local — uvicorn, 1 worker, M1 Pro (`reports/LOAD_TEST.md`)

Mide el servicio sin red de por medio.

| concurrencia | throughput | p50 | p95 |
|---|---|---|---|
| 1 | 20.1 rps | 50.9 ms | 63.5 ms |
| 2 | 28.5 rps | 66.9 ms | 98.4 ms |
| 4 | 29.8 rps | 129.0 ms | 174.8 ms |
| 8 | 29.0 rps | 270.8 ms | 318.8 ms |

**Satura en ~30 rps y no sube.** De concurrencia 2 a 8 el throughput se mueve 28.5 → 29.0
rps (plano) mientras la p50 se cuadruplica, 66.9 → 270.8 ms. Es la firma de un servicio
CPU-bound: `predict_proba` sobre un RandomForest de 400 árboles no libera el GIL de forma
útil, así que las peticiones adicionales hacen cola en lugar de ejecutarse en paralelo.

### Cloud Run — medido desde GitHub Actions (`reports/LOAD_TEST_CLOUD.md`)

| concurrencia | throughput | p50 | p95 | errores |
|---|---|---|---|---|
| 1 | 4.83 rps | 202.2 ms | 239.4 ms | 0 |
| 2 | 3.95 rps | 202.2 ms | 239.9 ms | 0 |
| 4 | 5.53 rps | 714.0 ms | 948.7 ms | 0 |
| 8 | 12.91 rps | 765.0 ms | 865.9 ms | 0 |

**Las dos tablas no son comparables, y la diferencia es informativa.** La p50 de 202 ms
con concurrencia 1 incluye el ida y vuelta de red entre el runner de Actions y
`us-central1`; la medición local no tiene ese término. Lo que sí se lee aquí es el
comportamiento de escalado: a diferencia del caso local, donde el throughput queda plano,
en Cloud Run **sube** de 5.53 a 12.91 rps al pasar de concurrencia 4 a 8, porque el
autoescalador levanta instancias adicionales. El techo ya no es el GIL de un proceso sino
`--max-instances 4`.

**`--concurrency 8` en vez del default 80.** La medición local mostró que una instancia
satura cerca de 30 rps; admitir 80 peticiones simultáneas por instancia solo inflaría la
latencia de cola y retrasaría la decisión de escalar. Con 8, Cloud Run levanta una
instancia nueva antes de que la actual se degrade.

**Arranque en frío: 246 ms** en Cloud Run contra 107 ms en local. Con escala a cero y el
contenedor ya en caché de la plataforma, ese es el costo de la primera petición. Un
arranque desde cero suma la descarga de la imagen de 595 MB más la verificación de
integridad del arranque, que es un costo deliberado: se prefiere arrancar más lento a
servir un artefacto no verificado.

**720 peticiones entre las dos campañas, 0 errores y 0 respuestas incorrectas.** La
columna de respuestas incorrectas es la que sostiene a las demás: si fuera distinta de
cero, el servicio estaría degradando a números equivocados bajo carga, cosa que ningún
gráfico de throughput mostraría.

**Límite conocido.** El modelo ocupa ~59 MB por proceso. La instancia está configurada con
1 GiB, suficiente con holgura para un worker; escalar por workers dentro de una instancia
multiplicaría esa huella, así que se escala por instancias.

## Bloqueos encontrados

El enunciado pide documentarlos explícitamente. Ambos se resolvieron, pero quedan
registrados porque condicionaron el diseño durante buena parte del trabajo.

### Facturación de GCP en estado `delinquent` (resuelto)

El primer intento de usar Cloud Run se detuvo al crear el primer recurso facturable:

```
$ gcloud storage buckets create gs://mlops-taller3-usfq-releases
ERROR: HTTPError 403: The billing account for the owning project is
       disabled in state delinquent
```

Lo engañoso fue que todo lo anterior había funcionado: crear el proyecto, vincular la
facturación y habilitar siete APIs.

**La lección:** `billingEnabled: True` significa solo que el proyecto está *vinculado* a
una cuenta de facturación, no que esa cuenta funcione. Habilitar APIs tampoco prueba nada,
porque es gratuito. El único indicador fiable es intentar crear un recurso facturable. El
campo `open: False` de la cuenta lo decía desde el principio y se interpretó mal.

Se resolvió regularizando el pago. Ambas cuentas pasaron a `open: True` y el bucket se
creó al primer intento.

### Hugging Face Spaces dejó de ser gratuito para Docker

Mientras la facturación de GCP estaba bloqueada se preparó una alternativa con ghcr.io
más Hugging Face. El almacenamiento privado del bundle funcionó, pero crear el Space no:

```
HTTP 402 Payment Required
Static Spaces are free for everyone, but hosting Gradio and Docker Spaces
on free cpu-basic requires a PRO subscription
```

Los Static Spaces siguen siendo gratuitos pero no ejecutan FastAPI. La alternativa
siguiente era Render, cuya capa gratuita no exige medio de pago; quedó descartada al
reactivarse la facturación de GCP.

**Qué dejó ese rodeo.** Nada se perdió: el camino ghcr.io completó un CD verde con la
imagen publicada y smoke-testeada por digest, lo que demostró que la cadena
bundle → imagen → digest es portable entre proveedores. El `scripts/deploy_render.py`
queda en el repositorio como plan de contingencia documentado.

### Acceso autenticado al servicio

El enunciado pide verificar acceso autenticado y facilitar acceso autorizado al docente.
**El servicio se dejó público y sin autenticación**, por decisión explícita del estudiante
para simplificar la evaluación.

La alternativa estaba disponible y no se usó: en Cloud Run son dos comandos.

```bash
gcloud run services update bank-marketing-api --region=us-central1 \
  --no-allow-unauthenticated
gcloud run services add-iam-policy-binding bank-marketing-api --region=us-central1 \
  --member="user:<correo-del-docente>" --role=roles/run.invoker
```

El docente invocaría entonces con un token de identidad:

```bash
curl -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  https://bank-marketing-api-fvzmlob4zq-uc.a.run.app/health
```

Se documenta aquí en lugar de disimularse: este criterio del enunciado queda cubierto
parcialmente y por elección, no por incapacidad técnica.
