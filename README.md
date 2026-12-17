# Taller 1 MLOps — Pipeline reproducible + tracking con MLflow

Clasificación supervisada sobre el dataset **Bank Marketing** de UCI: ¿un cliente contactado
va a contratar un depósito a plazo? 28 runs registrados en MLflow sobre un diseño 2×2, un
candidato elegido usando solo validación, evaluado una única vez sobre un conjunto reservado,
y recuperado desde el model registry para inferencia sin reentrenar.

**Autor:** Pablo Andrés Encalada Andrade · MMIA 6024, USFQ
**Repositorio:** https://github.com/PabloAndresE/mlops-bank-marketing

> Si está leyendo esto desde un ZIP, el historial de commits no viene incluido. Los dos
> pre-registros de este trabajo se apoyan en que la hipótesis quedó commiteada *antes* del
> resultado, y eso solo se puede comprobar en el repositorio enlazado arriba.

---

## Hallazgos primero

**1. Un split aleatorio sobre este dataset infla el desempeño entre 1.8× y 2.4×.**

El archivo está ordenado cronológicamente (verificado: la columna `month` corre en bloques
contiguos may→dic 2008, luego 2009, luego 2010, y `nr.employed` decrece de forma monótona).
Las variables macroeconómicas, entonces, codifican el calendario. Con un split aleatorio el
modelo aprende "euribor bajo ⇒ sí" de filas de 2010 y lo aplica a otras filas de 2010 que
cayeron en test — información que no existe cuando se puntúa a un prospecto real.

La comparación se hace a régimen de variables constante, porque un cociente tomado entre
conjuntos de features distintos estaría midiendo dos cambios a la vez:

| régimen de variables | split aleatorio | split temporal | inflación |
|---|---|---|---|
| con variables macro | 4.38× (ROC 0.809) | 1.85× (ROC 0.660) | **2.36×** |
| sin variables macro | 3.98× (ROC 0.784) | 2.18× (ROC 0.670) | **1.82×** |

Mejor lift de validación sobre la prevalencia por celda. Ambos protocolos están en el repo,
registrados como runs separados con el tag `split_strategy`, así que la diferencia se puede
auditar en lugar de tener que creerme.

**2. Las variables macro ayudan cuando se interpola y perjudican cuando hay que extrapolar.**

Pre-registrado como hipótesis P1 en [`DECISIONS.md`](DECISIONS.md), en un commit anterior al
de la ablación. Quitar las cinco columnas macro cambia el lift de validación así:

| familia de modelo | split temporal | split aleatorio |
|---|---|---|
| boosting (`hgb_lr0.03_deep`) | **+68%** (1.14× → 1.91×) | −10% (4.36× → 3.94×) |
| bagging (`rf_depth20`) | **+41%** (1.50× → 2.12×) | −9% (4.31× → 3.93×) |
| lineal (`logreg_balanced_C1`) | +4% (1.85× → 1.93×) | −8% (4.12× → 3.81×) |

Mismas columnas, misma semilla, signo opuesto. La ganancia está ordenada por flexibilidad del
modelo, y eso es lo que hace creíble el mecanismo de extrapolación en vez de que parezca
coincidencia.

**3. El modelo no transfiere al período de despliegue, y ese es el resultado de verdad.**

El candidato seleccionado obtiene **2.18× en validación y 1.22× en el test reservado**. La
ventana de test es 2010, donde la tasa de positivos es 39.5% contra 5.8% en entrenamiento: un
régimen de campaña distinto, no simplemente una muestra más difícil. Con un presupuesto de
llamadas del 10%, el modelo captura 12.3% de los suscriptores contra 10% si se llama al azar.

Esto va como titular en lugar de ir enterrado, porque el encuadre alternativo ("ROC-AUC 0.80")
está disponible en este mismo repo bajo el split aleatorio y sería incorrecto.

---

## Problema y métrica

Clasificación binaria, objetivo `y` (contrató el depósito a plazo), **11.7% de positivos**
después de deduplicar.

**Métrica principal: average precision (PR-AUC), reportada como lift sobre la prevalencia.**

- La exactitud queda descartada: predecir siempre "no" da 88.3%.
- La decisión de negocio es de ordenamiento — hay una cantidad fija de horas-agente y hay que
  decidir a quién se llama — así que el escalar correcto es un resumen precision-recall que no
  dependa de un umbral.
- La prevalencia difiere ~7× entre el train temporal (5.8%) y el test (39.5%), y la PR-AUC
  está acotada por abajo por la prevalencia. El AP crudo haría parecer *más fácil* el split
  más difícil (AP de test 0.482 > AP de validación 0.244 mientras el modelo es genuinamente
  peor). Toda comparación entre splits usa `AP / prevalencia`.
- El ROC-AUC se registra en paralelo porque es invariante a la prevalencia; `recall_at_10pct`
  es el número operativo; el Brier score se registra porque los modelos con
  `class_weight="balanced"` deberían estar mal calibrados y eso tiene que verse, no esconderse.

## Datos

| | |
|---|---|
| Fuente | [UCI ML Repository, Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full.csv`) |
| Cita | Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. DOI [10.24432/C5K306](https://doi.org/10.24432/C5K306) |
| Licencia | CC BY 4.0 — redistribución permitida con atribución |
| SHA-256 | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| Filas crudas | 41.188 → **39.404** tras deduplicar (1.784 eliminadas) |
| Objetivo | 11.67% positivos |
| Particiones | 70/15/15 → 27.582 / 5.911 / 5.911 |

El hash se verifica en `make data`, se registra como tag en cada run y queda escrito en
`artifacts/serving_schema.json`. El dataset está en el gitignore; `make data` lo reconstruye.

### Problemas de calidad y qué se hizo con cada uno

| Problema | Hallazgo | Tratamiento |
|---|---|---|
| Fuga del objetivo | `duration` solo se conoce *después* de terminar la llamada | Eliminada en `clean()`, antes de cualquier split |
| Duplicados | 1.784 duplicados exactos una vez quitada `duration` (solo 12 con ella presente) | Deduplicación después de eliminarla, antes del split |
| Faltantes | Codificados como el string `unknown`: `default` 20.9%, `education` 4.2%, `housing`/`loan` 2.4%, `job` 0.8%, `marital` 0.2% | → NaN, imputados **dentro** del pipeline con `add_indicator=True` |
| Valor centinela | `pdays = 999` significa "nunca contactado" (96.3% de las filas) | Separado en `was_contacted_before` (binaria) + `pdays_since_contact` (NaN, imputada) |
| Ruido irreducible | 237 grupos con las mismas features y objetivo discordante | Documentado como techo de precisión, no eliminado |
| Drift temporal | Tasa de positivos 2.77% → 45.93% del primer al último decil | Determinó la estrategia de split (ver abajo) |

### Particionado y prevención de fuga

- **El protocolo principal es temporal 70/15/15 por posición.** Los puntos de corte se fijaron
  antes de entrenar ningún modelo. La inspección de drift que los motivó usó únicamente el
  objetivo y el calendario, nunca una métrica de modelo.
- **Ninguna transformación aprende nada fuera de entrenamiento.** Imputación, one-hot encoding
  y escalamiento viven dentro del `sklearn.Pipeline`, así que `fit` solo ve la partición de
  entrenamiento. El test `test_preprocessor_statistics_depend_only_on_fit_data` perturba
  validación y verifica que las medianas aprendidas no se muevan — fallaría si algún
  estadístico se calculara sobre el dataframe completo.
- **La fuga por casi-duplicados está acotada, no asumida**: 0.02% de las filas de validación y
  0.00% de las de test comparten clave de features con entrenamiento, verificado en los tests.
- **Categorías no vistas al momento de puntuar** se manejan con
  `OneHotEncoder(handle_unknown="infrequent_if_exist")` y hay un test que lo cubre.

## Pipeline

```
ColumnTransformer
├── numéricas    SimpleImputer(median, add_indicator) → StandardScaler (solo modelos lineales)
├── categóricas  SimpleImputer(most_frequent, add_indicator) → OneHotEncoder(min_frequency=20,
│                                                              handle_unknown=infrequent_if_exist)
└── binarias     passthrough
                                      ↓
                     estimador (7 configuraciones, 4 familias)
```

Salen 64–70 features según el régimen. Tres familias de algoritmos además del baseline
trivial: lineal (`LogisticRegression` ×2), bagging (`RandomForest` ×2), boosting
(`HistGradientBoosting` ×2), más `DummyClassifier` — porque un modelo que no le gana al prior
es ruido y eso debe estar en la tabla, no darse por supuesto.

## Tracking con MLflow

Backend configurable por `MLFLOW_TRACKING_URI` (convención del curso), con
`sqlite:///mlruns.db` por defecto para que el repo corra sin levantar un servidor. Los
artefactos van a `mlartifacts/`.

**32 runs**: 28 candidatos (7 configuraciones × 2 estrategias de split × 2 regímenes de
variables) agrupados bajo **4 runs padre**, uno por celda del diseño 2×2, para que el
experimento se pueda navegar en la UI en lugar de ser 28 filas planas.

Registrado por cada run candidato: nombre, todos los hiperparámetros del estimador, semilla,
SHA-256 del dataset, estrategia de split, régimen de variables, métricas de validación **y**
de entrenamiento (10 cada una), `fit_seconds`, `predict_seconds`, `predict_ms_per_1k_rows`,
`overfit_gap_ap`, `n_features_out`, 15 tags propios (incluidos `session_id` y `purpose` para
filtrar con una sola consulta), cuatro artefactos de evaluación (curva PR, curva ROC, matriz
de confusión, reporte de clasificación), `schema.json`, el JSON de metadatos del dataset,
**tracking nativo de dataset** vía `mlflow.log_input` para los dataframes de entrenamiento y
validación, y el pipeline entrenado con **firma del modelo** y **ejemplo de entrada**.

Verificado por API sobre el run seleccionado: **35 métricas, 26 parámetros, 15 tags propios**,
una firma con 15 columnas de entrada y salida float64 `(-1, 2)`, un ejemplo de entrada
guardado, dos datasets registrados, y las raíces de artefactos `dataset`, `evaluation`,
`final_evaluation`, `schema.json`.

Filtrar un barrido completo, siguiendo la convención de consulta del curso:

```python
mlflow.search_runs(
    experiment_ids=[exp.experiment_id],
    filter_string="tags.session_id = '<id>' AND tags.purpose = 'candidate'",
    order_by=["metrics.val_ap_lift_over_prevalence DESC"],
)
```

### Acceder al tracking sin ejecutar nada

`mlflow_tracking.db` (2.1 MB) está **versionado en el repo**: los 63 runs de ambos
experimentos, 1078 métricas y 748 parámetros, con las rutas de artefactos reescritas como
relativas al repositorio para que abra desde un clone limpio.

```bash
make ui-committed   # mlflow ui --backend-store-uri sqlite:///mlflow_tracking.db
```

Métricas, parámetros, tags, la jerarquía de runs y los datasets registrados se pueden navegar
de inmediato. Los artefactos binarios (pipelines entrenados y figuras por run) **no** están
versionados — suman 1.5 GB — así que en esa vista los enlaces a artefactos saldrán vacíos. Las
figuras en las que realmente se apoya el informe sí están versionadas, en
`artifacts/final_evaluation/`, y `make train && make seeds` regenera todo lo demás.

```bash
make ui       # la base local viva, después de correr make train
make bundle   # regenerar el mlflow_tracking.db portable
```

Evidencia de la UI en [`reports/`](reports/):

| | |
|---|---|
| `mlflow_ui_runs.png` | "32 matching runs", los cuatro sweeps padre colapsados sobre sus candidatos |
| `mlflow_run_selected.png` | el run seleccionado: 35 métricas, 26 params, `Parent run: sweep__temporal__nomacro`, el dataset registrado `bank-marketing-train-temporal-nomacro (74adfc578bf77a7f)`, todos los tags y `bank-marketing-propensity v1` |

![Tabla de runs en MLflow](reports/mlflow_ui_runs.png)
![Run seleccionado](reports/mlflow_run_selected.png)

## Comparación y selección

Tabla completa: [`artifacts/comparison_all_runs.csv`](artifacts/comparison_all_runs.csv).
El conjunto de candidatos se fijó de antemano: `split=temporal, regime=nomacro`, excluyendo el
baseline, ordenado por lift de AP en validación. **No se consultó test.**

| run | lift | ROC-AUC | recall@10% | brecha de overfit | fit (s) |
|---|---|---|---|---|---|
| **`rf_depth10__temporal__nomacro`** | **2.183** | 0.670 | 0.284 | −0.028 | 1.5 |
| `rf_depth20__temporal__nomacro` | 2.116 | 0.666 | 0.260 | **+0.288** | 1.7 |
| `logreg_balanced_C0.05__temporal__nomacro` | 1.956 | 0.667 | 0.258 | −0.053 | 0.4 |
| `hgb_lr0.1__temporal__nomacro` | 1.942 | 0.654 | 0.234 | +0.047 | 0.9 |
| `logreg_balanced_C1__temporal__nomacro` | 1.934 | 0.666 | 0.254 | −0.043 | 0.4 |
| `hgb_lr0.03_deep__temporal__nomacro` | 1.915 | 0.641 | 0.261 | +0.054 | 2.8 |
| `dummy_prior__temporal__nomacro` | 1.000 | 0.500 | 0.086 | — | 0.3 |

**Justificación de `rf_depth10`:**

- *Desempeño* — el lift más alto y el mejor recall@10% (0.284), que es la métrica operativa.
  **Replicado sobre 5 semillas** (ver abajo): 2.1845 ± 0.0160 contra 2.0985 ± 0.0128 de
  `rf_depth20`. Los rangos por semilla no se solapan — la peor semilla de `rf_depth10` le gana
  a la mejor de `rf_depth20` — así que el orden es un efecto real, no un accidente de semilla.
- *Complejidad* — `rf_depth20` carga una brecha train-validación de **+0.2845 ± 0.0025** contra
  **−0.0279 ± 0.0016** de `rf_depth10`. Está memorizando el período de entrenamiento, y con
  drift confirmado ese es justo el modo de falla que hay que evitar. La desviación estándar
  minúscula de esa brecha dice que es estructural de la configuración, no un artefacto de
  semilla.
- *Costo* — 1.5 s de entrenamiento, ~0.05 s para puntuar 5.911 filas. El boosting profundo
  cuesta el doble de tiempo de ajuste para puntuar *peor*. Los modelos logísticos son 4× más
  baratos y quedan a menos de 12%, así que si la interpretabilidad fuera un requisito duro, la
  respuesta honesta es que `logreg_balanced_C0.05` también sería defendible; no se eligió
  únicamente porque la regla declarada era maximizar el lift.

### Replicación por semilla (pre-registrada como P2, hipótesis refutada)

6 configuraciones × semillas 42–46, mismo split, mismas variables. Registrado en un
experimento aparte para que las réplicas no contaminen la tabla comparativa de arriba. Tabla
completa y razonamiento en [`DECISIONS.md`](DECISIONS.md); datos crudos en
`artifacts/seed_sweep_summary.csv`.

| configuración | lift media ± desv | rango |
|---|---|---|
| `rf_depth10` | **2.1845 ± 0.0160** | 2.1708 – 2.2105 |
| `rf_depth20` | 2.0985 ± 0.0128 | 2.0855 – 2.1158 |
| `hgb_lr0.03_deep` | 1.9818 ± 0.0595 | 1.9149 – 2.0670 |
| `hgb_lr0.1` | 1.9709 ± 0.0446 | 1.9289 – 2.0429 |
| `logreg_balanced_C0.05` | 1.9557 ± 0.0000 | — |
| `logreg_balanced_C1` | 1.9339 ± 0.0000 | — |

La hipótesis pre-registrada era que los rangos de los dos primeros se solaparían. **No se
solapan**: las medias están a 5.93 desviaciones estándar combinadas. Una versión anterior de
este README afirmaba que el orden estaba "dentro del ruido plausible de semilla"; eso nunca se
midió y era falso.

Dos cosas que el barrido expone y que un solo run esconde: los modelos logísticos tienen
varianza *exactamente* cero (`lbfgs` sobre una matriz de diseño fija es determinista,
`random_state` nunca se usa), y el boosting es 3–4× más ruidoso que los bosques porque
`early_stopping` recorta su partición interna de validación según la semilla. Ningún run
individual de boosting debería leerse como un número preciso.

Alcance: el split temporal es determinista, así que esto mide **solo varianza de
entrenamiento**. La varianza de muestreo de los datos exigiría un esquema de origen móvil o
bootstrap.

### Test reservado (evaluado una sola vez, sin reentrenar)

| métrica | validación | **test** |
|---|---|---|
| prevalencia | 0.112 | 0.395 |
| lift de AP sobre prevalencia | 2.183 | **1.220** |
| ROC-AUC | 0.670 | **0.613** |
| recall con presupuesto 10% | 0.284 | **0.123** |
| F1 @ 0.5 | — | 0.553 |
| Brier | — | 0.250 |

Matriz de confusión en umbral 0.5: 1.761 TN / 1.816 FP / 748 FN / 1.586 TP. El modelo predice
"sí" para el 58% del conjunto de test porque se ajustó donde la tasa base era 5.8% y se evaluó
donde es 39.5%. El umbral no es transferible entre regímenes; lo que sobrevive es el
ordenamiento, y sobrevive débilmente.

## Recuperación e inferencia

```bash
make predict
```

Carga `models:/bank-marketing-propensity@champion` desde el registry y puntúa registros sin
tener acceso al código de entrenamiento:

```
loading models:/bank-marketing-propensity@champion
  source run : rf_depth10__temporal__nomacro
  dataset sha: 74adfc578bf77a7f...
  test lift  : 1.220x
scored 5 records without retraining:
    score decision
0  0.4630     skip
4  0.5205     call
```

`artifacts/serving_schema.json` es el contrato para el servicio FastAPI de la semana 2: URI del
modelo, run de origen, hash del dataset, listas de features por tipo, dtypes, niveles
categóricos y las métricas de validación/test que el servicio debería reportar. `src/predict.py`
valida los registros entrantes contra ese esquema y **lanza error si falta una columna**, en
lugar de dejar que se convierta en una mediana imputada en silencio.

## Relación con los notebooks del curso (04 / 05)

Convenciones de los notebooks de laboratorio adoptadas aquí: `MLFLOW_TRACKING_URI` desde el
entorno, tags `session_id` + `purpose`, runs anidados bajo un sweep padre, `mlflow.log_input`
con `mlflow.data.from_pandas`, `log_dict` para `schema.json`,
`serialization_format="cloudpickle"`, y una carpeta `exports/` con el pipeline en joblib,
`model_metadata.json`, `input_example.json` y `experiment_comparison.csv`.

Se usa `cloudpickle` por la misma razón que da el notebook 05: evita las diferencias entre las
listas de tipos confiables de `skops` según el algoritmo y la versión. Vale señalar por qué
exactamente falla la ruta skops del notebook 04 en este pipeline: un `ColumnTransformer` con
`add_indicator=True` requiere `numpy.dtype` *y* `sklearn.tree._tree.Tree` para los bosques, y
la lista crece con cada estimador que se agrega. Ambos notebooks tienen razón en que estos
formatos ejecutan código al deserializar, así que solo deberían cargarse artefactos producidos
por este repo.

Tres desviaciones deliberadas, con sus razones:

| | Notebooks | Aquí | Por qué |
|---|---|---|---|
| Split | 60/20/20 aleatorio estratificado | 70/15/15 temporal | El enunciado permite una estrategia equivalente justificada. Sobre churn sintético i.i.d. el split aleatorio es correcto; sobre este dataset filtra el calendario (medido: 1.8–2.4× de inflación). |
| Métrica de ordenamiento | `val_f1` desde `predict()` con umbral 0.5 | `val_ap_lift_over_prevalence` desde `predict_proba` | F1 con umbral fijo es razonable con la prevalencia de 21.2% de los notebooks (verificado re-ejecutando su generador con `SEED=42`), donde 0.5 cae cerca de un punto de operación sensato. Acá la prevalencia es 11.7% global, 5.8% en el train temporal y 39.5% en test, así que F1 mediría sobre todo dónde quedó el umbral y no la calidad del ordenamiento. `val_f1` igual se registra en cada run, así que el orden de los notebooks es reproducible desde estos runs. |
| Baseline | ninguno | `DummyClassifier(strategy="prior")` en cada sweep | Sin él no hay forma de distinguir un lift de 1.14× (`hgb_lr0.03_deep` temporal) de un modelo que funciona. Ese run está apenas por encima del prior y se habría leído como un resultado legítimo. |

---

# Taller 2 — Servicio de inferencia versionado y contenedorizado

Convierte el pipeline seleccionado en un servicio FastAPI reproducible, con linaje
verificable y ejecutable en Docker. Continúa el mismo proyecto: el modelo que sirve la API
es el candidato del Taller 1, en el mismo repositorio y la misma historia de commits.

## Versionamiento de datos y código

El dataset se versiona con **DVC** como stage de pipeline, no como archivo suelto:

```bash
dvc repro          # descarga desde UCI y verifica el SHA-256
dvc push / dvc pull
```

`dvc.lock` está versionado en git y fija el hash del contenido. `src/fetch_data.py` compara
el SHA-256 contra el valor con el que se calculó cada métrica reportada, así que si UCI
republica el archivo el stage falla en vez de reentrenar sobre bytes distintos.

| | |
|---|---|
| Commit del modelo | `2ac9651` (registrado en `release_manifest.json`) |
| SHA-256 del dataset | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| Descriptor de datos | [`DATA_DESCRIPTOR.md`](DATA_DESCRIPTOR.md) |
| MD5 en `dvc.lock` | `f6cb2c1256ffe2836b36df321f46e92c` |

**Procedimiento de recuperación**, verificado borrando el archivo y restaurándolo:

```bash
dvc pull    # desde el store configurado, o
dvc repro   # reconstruye desde la fuente pública y vuelve a verificar el hash
```

## Modelo y linaje

`release_manifest.json` fija versión del registry, run de origen, métricas de validación y
test, hash del dataset, commit de git, versiones de dependencias y el SHA-256 del artefacto.

```bash
make release           # genera el manifiesto
make verify            # verifica el artefacto local
make verify-recovered  # recupera el modelo del registry y verifica ESA copia
```

`make verify` comprueba el artefacto **local**; `make verify-recovered` descarga el modelo
desde `models:/bank-marketing-propensity@champion` y verifica **esa** copia, que es lo que
pide el enunciado. Los hashes no coinciden entre ambas — MLflow guarda el modelo en su
propio formato — así que la prueba correcta sobre el recuperado es de comportamiento:
reproduce exactamente las predicciones de control del manifiesto.

La verificación local es doble, porque un hash prueba que los bytes están intactos pero no
que sigan comportándose igual:

```
artifact sha256 : 498e90ac36264f1a2e620249d15eda50... OK
control scores  : [0.463009, 0.436068, 0.456865, 0.417798, 0.520499] OK
dependencies    : 4 pinned, all match
INTEGRITY CHECK PASSED
```

También reporta **deriva de dependencias**: un salto de versión de scikit-learn puede cambiar
las predicciones sin tocar el artefacto.

## API y contrato

```bash
make serve     # uvicorn local en :8000, docs en /docs
```

| endpoint | qué hace |
|---|---|
| `GET /health` | Liveness **y** procedencia: versión, run, hash del artefacto y del dataset, commit, e `integrity_verified` |
| `POST /predict` | Puntúa un registro y devuelve el score junto con la versión del modelo |

El esquema Pydantic cubre las 15 variables con dominios explícitos, rangos y una regla
cruzada: `was_contacted_before=0` obliga a `pdays_since_contact=null`, porque son un par
decodificado del centinela `pdays=999` y la contradicción no debe llegar al imputador.
`extra="forbid"` hace que un campo mal escrito sea un 422 y no una clave ignorada en
silencio.

**El contrato se deriva del dominio completo del dataset, no de una partición.**
`artifacts/serving_schema.json` del Taller 1 construyó `categorical_levels` desde el test,
que solo contiene `default="no"` — un esquema así habría rechazado `default="yes"`, valor con
el que el modelo fue entrenado. A la inversa, el training temporal no contiene `month="sep"`.
`service/contract.json` registra ambos casos y la API acepta niveles legítimos que el encoder
no vio, enviándolos a su bucket `infrequent`.

Cada respuesta incluye un `calibration_warning`: el score es un ordenamiento, no una
probabilidad.

## Docker

```bash
make docker-build    # construye la imagen
make docker-run      # la ejecuta y espera el healthcheck
make docker-verify   # regenera la evidencia desde respuestas reales del contenedor
```

Los targets anteriores envuelven estos comandos, por si se prefiere ejecutarlos directo:

```bash
# construcción
docker build -t bank-marketing-api:1.0.0 -t bank-marketing-api:latest .

# ejecución
docker run -d --name bm-api -p 8000:8000 bank-marketing-api:1.0.0

# comprobación
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"job":"technician","marital":"married","education":"professional.course",
       "default":"no","housing":"yes","loan":"no","contact":"cellular","month":"may",
       "day_of_week":"mon","poutcome":"nonexistent","age":41,"campaign":2,"previous":0,
       "pdays_since_contact":null,"was_contacted_before":0}'

# limpieza
docker rm -f bm-api
```

Dependencias fijadas en `requirements-service.txt`, sin mlflow ni matplotlib ni pytest en
la imagen de runtime. Las cuatro versiones científicas deben coincidir con el manifiesto, y
el servicio lo comprueba al arrancar. Corre como usuario no root, y el `HEALTHCHECK` exige
`integrity_verified`, de modo que un artefacto alterado aparece como contenedor *unhealthy*,
no solo como proceso vivo.

Evidencia completa en [`reports/EVIDENCIA_INFERENCIA.md`](reports/EVIDENCIA_INFERENCIA.md):

```
local      : 0.454354
contenedor : 0.454354
coinciden  : True
```

Que el mismo registro dé el mismo score dentro y fuera del contenedor es lo que demuestra
que los pins reproducen el entorno del manifiesto.

## Acceso a los artefactos

Mecanismo autorizado de acceso, sin credenciales ni servicios externos. Todo lo necesario
para evaluar está **versionado en este repositorio público**:

| artefacto | dónde | cómo se accede |
|---|---|---|
| Tracking de MLflow (63 runs) | `mlflow_tracking.db` (2.1 MB, versionado) | `make ui-committed` y abrir `127.0.0.1:5000` |
| Modelo registrado v1 `champion` | el mismo `.db` + `mlartifacts/` | `models:/bank-marketing-propensity@champion` |
| Pipeline serializado | `exports/bank_marketing_pipeline.joblib` | `joblib.load(...)`, o directamente la API |
| Manifiesto de release | `release_manifest.json` | `make verify` / `make verify-recovered` |
| Dataset | DVC (`dvc.lock`) | `dvc repro` o `dvc pull` |
| Contrato de entrada | `service/contract.json` | también en `/docs` del servicio |

El archivo `mlflow_tracking.db` es una copia portable del backend con las rutas reescritas
a relativas (`src/export_tracking.py`), para que la UI de MLflow abra en cualquier máquina
sin reentrenar. Los artefactos binarios completos pesan ~1.5 GB y están en `.gitignore`;
se regeneran con `make train`.

**Advertencia de seguridad.** El pipeline se serializa con joblib/cloudpickle, que
**ejecutan código al deserializar**. Cargar únicamente artefactos cuyo SHA-256 coincida con
el del manifiesto. El servicio lo verifica al arrancar y se niega a servir si no coincide.

No hay secretos, credenciales ni datos personales en el repositorio. El dataset es público
y anonimizado (ver [`DATA_DESCRIPTOR.md`](DATA_DESCRIPTOR.md)).

## Pruebas y gobernanza

```bash
make test   # 45 pruebas
```

Auditoría del repositorio contra cada requisito literal del enunciado:

```bash
python scripts/audit_taller2.py   # 38/38
```

29 pruebas de API más las 11 del pipeline. Las de entradas inválidas son el núcleo:
categorías inexistentes, numéricos fuera de rango, campos faltantes, tipos incorrectos,
campos desconocidos, cuerpos malformados e historial de contacto contradictorio, todos 422.
`test_schema_matches_contract` detecta la deriva entre el esquema Pydantic y el contrato.

- **Ficha del modelo:** [`MODEL_CARD.md`](MODEL_CARD.md) — usos previstos y prohibidos,
  limitaciones, riesgos de discriminación (usa `age`, `job`, `education`, `marital`) y la
  omisión conocida de auditoría de sesgo.
- **Uso de IA:** [`USO_IA.md`](USO_IA.md) — declaración que el enunciado pide, incluidos los
  seis errores del modelo que la verificación detectó.

---

## Reproducir

```bash
make setup     # venv + dependencias fijadas
make data      # descarga desde UCI, verifica el SHA-256
make test      # 11 tests, incluidas las verificaciones de fuga
make train     # 28 runs de MLflow (~1 min)
make seeds     # replicación en 5 semillas del conjunto de candidatos
make select    # comparación, selección, evaluación en test, registry, exports/
make predict   # carga desde el registry y puntúa sin reentrenar
```

Para registrar contra un servidor de tracking compartido en lugar de sqlite local:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
```

Determinista dada `seed=42` y las versiones fijadas en `requirements.txt`. El pin de sklearn
importa: los valores por defecto de los estimadores cambian entre versiones menores y los
números de arriba dejan de reproducirse.

## Limitaciones

- **La varianza está medida solo para el conjunto de candidatos.** El barrido de 5 semillas
  cubre los 6 candidatos bajo `temporal`/`nomacro`. Las otras tres celdas del diseño 2×2 son de
  una sola semilla, así que los deltas de la ablación del hallazgo 2 (+28% a +68%) no llevan
  barras de error. Son mucho mayores que la varianza de entrenamiento medida aquí
  (0.013–0.060×), pero eso es un argumento por extrapolación, no una medición.
- **Solo varianza de entrenamiento.** El split temporal es determinista, así que el barrido no
  dice nada sobre cuánto se movería el resultado con una muestra distinta de clientes. Un
  esquema de origen móvil sobre los períodos de campaña es el siguiente paso honesto.
- **Sin búsqueda de hiperparámetros.** Siete configuraciones elegidas a mano cubriendo cuatro
  familias. Una búsqueda en forma necesitaría validación anidada para evitar sesgo de
  selección, y quedó fuera de alcance.
- **El test es un régimen distinto, no una muestra más difícil.** Mide transferencia a través
  de un quiebre estructural en la campaña. Es la pregunta correcta para despliegue y la
  incorrecta para comparar contra números publicados sobre este dataset, que usan splits
  aleatorios.
- **Los scores no están calibrados.** `class_weight="balanced"` distorsiona las probabilidades
  por diseño (Brier 0.250). Sirven como ordenamiento, no como probabilidad de contratación.
- **Sin validación cruzada sobre el split temporal.** Un esquema de origen móvil daría una
  estimación de varianza entre períodos y es el paso siguiente evidente.
- **Comparaciones con la literatura omitidas a propósito.** Los números publicados sobre este
  dataset vienen de splits distintos y muchas veces incluyen `duration`; ponerlos en una tabla
  al lado de estos sería un desajuste de protocolo.

## Estructura del repositorio

```
src/data.py          carga, hashing, limpieza, regímenes de variables, particionado
src/pipeline.py      ColumnTransformer + conjunto de modelos
src/metrics.py       métricas y artefactos de evaluación
src/train.py         bucle de runs de MLflow (--split, --drop-macro)
src/select.py        comparación por API, selección, evaluación en test, registry, esquema
src/predict.py       recuperación desde el registry + inferencia, sin entrenamiento
src/seed_sweep.py    replicación por semilla del conjunto de candidatos
src/export_tracking.py  exporta la base de tracking portable
tests/               11 tests, incluidas las verificaciones de fuga
DECISIONS.md         bitácora de decisiones + pre-registros P1/P2 y sus resultados
artifacts/           tabla comparativa, esquema de serving, figuras de evaluación
exports/             entrega portable: pipeline joblib, metadatos, ejemplo de entrada
reports/             evidencia de la UI de MLflow
mlflow_tracking.db   base de MLflow versionada (63 runs), abre sin entrenar
```

> El código, los comentarios y los mensajes de commit están en inglés por convención de
> repositorio; la documentación del taller está en español.
