# Taller 1 MLOps — Pipeline reproducible + tracking con MLflow

Clasificación supervisada sobre el dataset **Bank Marketing** de UCI: ¿un cliente contactado
va a contratar un depósito a plazo? 28 runs registrados en MLflow sobre un diseño 2×2, un
candidato elegido usando solo validación, evaluado una única vez sobre un conjunto reservado,
y recuperado desde el model registry para inferencia sin reentrenar.

**Protocolo de selección: split aleatorio estratificado 60/20/20 y ranking por F1 de
validación**, siguiendo los notebooks del curso. El corte temporal y el lift de PR-AUC se
calculan y registran para los 28 runs y se reportan como contraste medido, pero no deciden
qué modelo se registra. La sección "Hallazgos" explica por qué ese contraste importa.

**Autor:** Pablo Andrés Encalada Andrade · MMIA 6024, USFQ
**Repositorio:** https://github.com/PabloAndresE/mlops-bank-marketing
**Servicio desplegado (Taller 3):** https://bank-marketing-api-fvzmlob4zq-uc.a.run.app

```bash
# el servicio está público; no requiere credenciales
curl -s https://bank-marketing-api-fvzmlob4zq-uc.a.run.app/health
```

> Si está leyendo esto desde un ZIP, el historial de commits no viene incluido. Los dos
> pre-registros de este trabajo se apoyan en que la hipótesis quedó commiteada *antes* del
> resultado, y eso solo se puede comprobar en el repositorio enlazado arriba.

---

## Hallazgos primero

**1. El modelo entregado rinde 4.15× sobre la prevalencia en el test reservado.**

Seleccionado por F1 de validación bajo split aleatorio 60/20/20: `rf_depth20__random__full`,
F1 0.5028 en validación y **0.5150 en test**, ROC-AUC 0.8047, y con un presupuesto de
llamadas del 10% captura el **46.0%** de los suscriptores contra el 10% del azar.

**2. Ese número no sobrevive a un cambio de período, y está medido en este mismo repo.**

El archivo está ordenado cronológicamente (verificado: la columna `month` corre en bloques
contiguos may→dic 2008, luego 2009, luego 2010, y `nr.employed` decrece de forma monótona).
Las variables macroeconómicas, entonces, codifican el calendario. Con un split aleatorio el
modelo aprende "euribor bajo ⇒ sí" de filas de 2010 y lo aplica a otras filas de 2010 que
cayeron en test — información que no existe cuando se puntúa a un prospecto real.

La comparación se hace a régimen de variables constante, porque un cociente tomado entre
conjuntos de features distintos estaría midiendo dos cambios a la vez:

| régimen de variables | split aleatorio | split temporal | inflación |
|---|---|---|---|
| con variables macro | 4.21× (ROC 0.796) | 1.08× (ROC 0.548) | **3.90×** |
| sin variables macro | 3.79× (ROC 0.770) | 1.80× (ROC 0.643) | **2.11×** |

Mejor lift de validación sobre la prevalencia por celda. Ambos protocolos están en el repo,
registrados como runs separados con el tag `split_strategy`, así que la diferencia se puede
auditar en lugar de tener que creerme.

**3. Las variables macro ayudan cuando se interpola y perjudican cuando hay que extrapolar.**

Pre-registrado como hipótesis P1 en [`DECISIONS.md`](DECISIONS.md), en un commit anterior al
de la ablación. Quitar las cinco columnas macro cambia el lift de validación así:

| familia de modelo | split temporal | split aleatorio |
|---|---|---|
| boosting (`hgb_lr0.03_deep`) | **+13%** (0.87× → 0.98×) | −10% (4.20× → 3.78×) |
| bagging (`rf_depth20`) | **+13%** (1.08× → 1.22×) | −9% (4.17× → 3.79×) |
| lineal (`logreg_balanced_C1`) | **+87%** (0.96× → 1.80×) | −9% (3.99× → 3.62×) |

Mismas columnas, misma semilla, signo opuesto en los dos protocolos. Bajo corte temporal
varios modelos caen **por debajo de 1.0×**, es decir, peor que el prior.

**Qué significa para el entregable.** El modelo registrado usa el régimen `full` porque es el
que gana bajo el protocolo de selección. Esa es la respuesta correcta a la pregunta "¿cuál es
el mejor modelo bajo split aleatorio?". No es la respuesta a "¿cuánto rendiría prediciendo el
próximo trimestre?", y la ficha del modelo lo dice explícitamente en sus limitaciones.

---

## Problema y métrica

Clasificación binaria, objetivo `y` (contrató el depósito a plazo), **11.7% de positivos**
después de deduplicar.

**Métrica de selección: F1 de validación al umbral 0.5**, como en los notebooks del curso.
La exactitud queda descartada: predecir siempre "no" da 88.3%.

Junto a F1 se registra en cada run la **average precision como lift sobre la prevalencia**,
por dos razones:

- La decisión de negocio es de ordenamiento — hay una cantidad fija de horas-agente y hay que
  decidir a quién se llama — así que conviene tener también un resumen precision-recall que no
  dependa de un umbral.
- La PR-AUC está acotada por abajo por la prevalencia, así que `AP / prevalencia` es lo único
  comparable entre conjuntos con tasas base distintas. Bajo el split aleatorio estratificado
  las tres particiones tienen la misma prevalencia (11.7%) y F1 es comparable entre ellas;
  bajo el corte temporal no lo es, y por eso el contraste se lee en lift y no en F1.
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
| Particiones | 60/20/20 aleatorio estratificado → 23.642 / 7.881 / 7.881 |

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

- **El protocolo principal es aleatorio estratificado 60/20/20**, el de los notebooks del
  curso. La estratificación mantiene la prevalencia en 11.67% en las tres particiones, que es
  lo que hace comparable una métrica de umbral como F1 entre validación y test.
- **El corte temporal 60/20/20 por posición se entrena en paralelo como contraste.** Los
  puntos de corte se fijaron antes de entrenar ningún modelo, y la inspección de drift que los
  motivó usó únicamente el objetivo y el calendario, nunca una métrica de modelo.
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
El conjunto de candidatos se fijó de antemano: `split=random, regime=full`, excluyendo el
baseline, ordenado por **F1 de validación**. **No se consultó test.**

| run | F1 | precisión | recall | ROC-AUC | lift AP | brecha de overfit | fit (s) |
|---|---|---|---|---|---|---|---|
| **`rf_depth20__random__full`** | **0.5028** | 0.4361 | 0.5935 | 0.792 | 4.165 | +0.1981 | 1.6 |
| `rf_depth10__random__full` | 0.4701 | 0.3740 | 0.6326 | 0.793 | 4.157 | +0.0216 | 1.6 |
| `logreg_balanced_C1__random__full` | 0.4481 | 0.3425 | 0.6478 | 0.786 | 3.994 | −0.0240 | 0.5 |
| `logreg_balanced_C0.05__random__full` | 0.4411 | 0.3335 | 0.6511 | 0.787 | 3.995 | −0.0255 | 0.4 |
| `hgb_lr0.1__random__full` | 0.3944 | 0.6836 | 0.2772 | 0.796 | 4.205 | +0.0620 | 1.2 |
| `hgb_lr0.03_deep__random__full` | 0.3828 | 0.6806 | 0.2663 | 0.797 | 4.196 | +0.0670 | 3.6 |
| `dummy_prior__random__full` | 0.0000 | 0.0000 | 0.0000 | 0.500 | 1.000 | — | 0.3 |

**La métrica elegida cambia el ganador, y conviene decirlo.** Por F1 gana `rf_depth20`; por
lift de AP ganaría `hgb_lr0.1` (4.205 contra 4.165). Los dos boosting tienen mucha más
precisión (0.68) y mucho menos recall (0.27), así que F1 al umbral 0.5 los castiga. Cuál de
los dos criterios conviene depende de si el costo dominante es llamar de más o dejar de
llamar; acá se usa F1 porque es el criterio del curso, y el lift queda registrado en cada run
para que la comparación alternativa sea reproducible.

**Justificación de `rf_depth20`:**

- *Desempeño* — el F1 de validación más alto (0.5028), que es la regla declarada.
  **Replicado sobre 5 semillas** (ver abajo): 0.5040 ± 0.0049 contra 0.4819 ± 0.0075 de
  `rf_depth10`. Los rangos no se solapan, así que el orden es un efecto real y no un
  accidente de partición.
- *Complejidad* — es la contracara incómoda de esta elección: `rf_depth20` carga una brecha
  train-validación de **+0.2129 ± 0.0134** contra **+0.0381 ± 0.0135** de `rf_depth10`. Está
  memorizando bastante más. Bajo split aleatorio eso no le cuesta desempeño porque validación
  y test provienen del mismo período; bajo corte temporal sí (1.08× contra 1.22×). Se
  registra `rf_depth20` porque la regla era maximizar F1 de validación, y cambiarla después
  de ver los resultados sería elegir a posteriori.
- *Costo* — 1.6 s de entrenamiento, ~0.05 s para puntuar 7.881 filas. Los modelos logísticos
  son 3× más baratos y quedan 11% abajo en F1, así que si la interpretabilidad fuera un
  requisito duro, `logreg_balanced_C1` sería defendible.

### Replicación por semilla

6 configuraciones × semillas 42–46. **La semilla re-parte el split además de reinicializar el
estimador**, así que esto mide varianza de partición y de entrenamiento juntas — posible acá
porque el protocolo es aleatorio, a diferencia de un corte temporal que es determinista por
posición. Experimento aparte para no contaminar la tabla de arriba; datos crudos en
`artifacts/seed_sweep_summary.csv`.

| configuración | F1 media ± desv | rango | brecha de overfit |
|---|---|---|---|
| **`rf_depth20`** | **0.5040 ± 0.0049** | 0.4998 – 0.5112 | +0.2129 ± 0.0134 |
| `rf_depth10` | 0.4819 ± 0.0075 | 0.4701 – 0.4893 | +0.0381 ± 0.0135 |
| `logreg_balanced_C1` | 0.4556 ± 0.0060 | 0.4481 – 0.4631 | −0.0066 ± 0.0174 |
| `logreg_balanced_C0.05` | 0.4497 ± 0.0073 | 0.4411 – 0.4608 | −0.0074 ± 0.0175 |
| `hgb_lr0.1` | 0.3747 ± 0.0119 | 0.3621 – 0.3944 | +0.0809 ± 0.0151 |
| `hgb_lr0.03_deep` | 0.3632 ± 0.0124 | 0.3514 – 0.3828 | +0.0842 ± 0.0156 |

Los dos primeros están separados por **3.49 desviaciones estándar combinadas** y sus rangos no
se solapan: la selección es estable y no depende de la partición que tocó.

El barrido también muestra que por **lift de AP** el orden es casi el inverso en la parte alta
(boosting 4.10 contra 4.09 de los bosques, dentro del ruido), lo que confirma que la diferencia
entre los candidatos es sobre todo dónde queda el umbral 0.5, no la calidad del ordenamiento.

### Test reservado (evaluado una sola vez, sin reentrenar)

| métrica | validación | **test** |
|---|---|---|
| prevalencia | 0.1167 | 0.1166 |
| **F1 @ 0.5** | 0.5028 | **0.5150** |
| precisión | 0.4361 | **0.4425** |
| recall | 0.5935 | **0.6159** |
| ROC-AUC | 0.7922 | **0.8047** |
| lift de AP sobre prevalencia | 4.1655 | **4.1495** |
| recall con presupuesto 10% | 0.4598 | **0.4603** |
| Brier | 0.1190 | **0.1196** |

Validación y test coinciden estrechamente. Bajo un split aleatorio estratificado eso es lo
esperable —ambos son muestras de la misma distribución— y **no** constituye evidencia de que
el modelo generalice a un período futuro. Para eso está el contraste temporal de la sección de
hallazgos.

## Recuperación e inferencia

```bash
make predict
```

Carga `models:/bank-marketing-propensity@champion` desde el registry y puntúa registros sin
tener acceso al código de entrenamiento:

```
loading models:/bank-marketing-propensity@champion
  source run : rf_depth20__random__full
  dataset sha: 74adfc578bf77a7f...
  test lift  : 4.149x

scored 5 records without retraining:
    score decision
0  0.2505     skip
1  0.2602     skip
2  0.2001     skip
3  0.1885     skip
4  0.2868     skip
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

El protocolo de selección es el del curso: **split aleatorio estratificado 60/20/20, todas
las variables salvo la fuga `duration`, ranking por `val_f1` al umbral 0.5**. También se
adoptan de los notebooks los runs anidados, `mlflow.log_input`, los tags `session_id` y
`purpose`, `log_dict` para el esquema, `MLFLOW_TRACKING_URI` por entorno, la carpeta
`exports/` y `cloudpickle` como formato de serialización (misma razón que el notebook 05:
las listas de tipos confiables de skops difieren entre algoritmos y versiones).

Dos **adiciones** sobre lo que hacen los notebooks, ninguna de las cuales reemplaza nada:

| | Notebooks | Aquí | Por qué |
|---|---|---|---|
| Baseline | ninguno | `DummyClassifier(strategy="prior")` en cada sweep | Sin él no hay forma de distinguir un lift de 1.08× de un modelo que funciona. Varios runs del brazo temporal quedan apenas por encima del prior y se habrían leído como resultados legítimos. |
| Brazo de contraste | solo el split aleatorio | los 28 runs se entrenan además bajo corte temporal | El enunciado del Taller 1 paga 15 puntos por prevención de fuga. El archivo está ordenado cronológicamente, así que medir el mismo modelo bajo ambos cortes es la evidencia de que esa fuga se buscó. No cambia qué modelo se registra. |

Ambas son aditivas: cualquier número que produzcan los notebooks sobre este dataset es
reproducible desde estos mismos runs, porque `val_f1` y las métricas del split aleatorio
están registradas en todos.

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
| Commit del modelo | `3c0af2e` (registrado en `release_manifest.json`) |
| SHA-256 del dataset | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| Descriptor de datos | [`DATA_DESCRIPTOR.md`](DATA_DESCRIPTOR.md) |
| MD5 en `dvc.lock` | `f6cb2c1256ffe2836b36df321f46e92c` |

**Procedimiento de recuperación**, verificado borrando el archivo y restaurándolo:

```bash
dvc pull    # desde el store configurado, o
dvc repro   # reconstruye desde la fuente pública y vuelve a verificar el hash
```

## Modelo y linaje

Referencia completa del modelo entregado:

| | |
|---|---|
| **Modelo registrado** | `bank-marketing-propensity` |
| **Versión / alias** | **v1** / `champion` |
| **URI** | `models:/bank-marketing-propensity@champion` |
| **Run de origen** | `074cc9be0eeb400ea9c7f6f486bd78c2` (`rf_depth20__random__full`) |
| **Experimento** | `bank_marketing_taller1` (28 runs candidatos + 4 padres) |
| **Regla de selección** | `max metrics.val_f1 within split=random, regime=full` |
| **SHA-256 del artefacto** | `fdfdaf1f4a9f669ddd9b986fd09801c34dbc3f1fe69021a7d2e5ab81880ec9e9` |
| Commit del release | `3c0af2e` (el que el manifiesto registra) |
| **Manifiesto** | [`release_manifest.json`](release_manifest.json) |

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
artifact sha256 : fdfdaf1f4a9f669ddd9b986fd09801c3... OK
control scores  : [0.250462, 0.26016, 0.200107, 0.18848, 0.286779] OK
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

El esquema Pydantic cubre las 20 variables con dominios explícitos, rangos y una regla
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
local      : 0.217653
contenedor : 0.217653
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
| Pipeline serializado | `registry/champion/model.pkl` (versionado) | `joblib.load(...)`, o directamente la API |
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
make test   # 60 pruebas
```

Auditoría del repositorio contra cada requisito literal del enunciado:

```bash
python scripts/audit_taller2.py   # 38/38
```

44 pruebas de API, 11 del pipeline y 5 del release. Las de entradas inválidas son el núcleo:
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
make test      # 60 tests, incluidas las verificaciones de fuga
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
src/release.py       manifiesto de release, --verify y --verify-recovered
src/bundle.py        empaquetado determinista: build / verify / recover
src/seed_sweep.py    replicación por semilla del conjunto de candidatos
src/export_tracking.py  exporta la base de tracking portable
service/             FastAPI: app, esquemas Pydantic, contrato
scripts/smoke_test.py   smoke tests contra cualquier URL desplegada
scripts/load_test.py    latencia, throughput y errores bajo concurrencia
scripts/audit_taller2.py  auditoría de los requisitos del enunciado
.github/workflows/   ci.yml (tests del contrato) y cd.yml (release → deploy)
tests/               60 tests, incluidas las verificaciones de fuga
DECISIONS.md         bitácora de decisiones + pre-registros P1/P2 y sus resultados
OPERACION.md         arquitectura, costos, rollback, escalabilidad, bloqueos
artifacts/           tabla comparativa, esquema de serving, figuras de evaluación
exports/             entrega portable: metadatos, ejemplo de entrada
registry/champion/   artefacto del modelo registrado (versionado en git)
reports/             evidencia: inferencia, smoke tests, pruebas de carga
mlflow_tracking.db   base de MLflow versionada (63 runs), abre sin entrenar
```

> El código, los comentarios y los mensajes de commit están en inglés por convención de
> repositorio; la documentación del taller está en español.

---

# Taller 3 — Despliegue en la nube con CI/CD

El servicio del Taller 2 desplegado en Cloud Run mediante un pipeline automatizado, con
identidad federada, almacenamiento privado del release y referencia inmutable por digest.

**URL:** https://bank-marketing-api-fvzmlob4zq-uc.a.run.app · pública, sin autenticación

Abrir esa URL en el navegador devuelve la identidad del servicio y sus endpoints. La
documentación interactiva está en [`/docs`](https://bank-marketing-api-fvzmlob4zq-uc.a.run.app/docs).

```bash
curl -s https://bank-marketing-api-fvzmlob4zq-uc.a.run.app/
curl -s https://bank-marketing-api-fvzmlob4zq-uc.a.run.app/health

curl -s -X POST https://bank-marketing-api-fvzmlob4zq-uc.a.run.app/predict \
  -H 'Content-Type: application/json' \
  -d "$(python -c "import json;print(json.dumps(json.load(open('exports/input_example.json'))[0]))")"
```

## Identidad del release

Toda la cadena está encadenada por hashes, y cada eslabón se verifica en el pipeline.

| Eslabón | Identidad |
|---|---|
| Dataset | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| Artefacto del modelo | `fdfdaf1f4a9f669ddd9b986fd09801c34dbc3f1fe69021a7d2e5ab81880ec9e9` |
| Bundle del release | `190061186ddc9e260e48f3b2633982694aa5a93411da4aa31059fccb66bf84e7` |
| Imagen | `sha256:a4f7ce468f014efd87e64abe2a1c4f1ac8e9ae15e988f6f8d81d0e273cf171ab` |
| Modelo | `bank-marketing-propensity` v1, run `074cc9be0eeb400ea9c7f6f486bd78c2` |

**Referencia inmutable desplegada** (release `v1.2.0`):

```
us-central1-docker.pkg.dev/mlops-taller3-usfq/bank-marketing/bank-marketing-api@sha256:a4f7ce468f014efd87e64abe2a1c4f1ac8e9ae15e988f6f8d81d0e273cf171ab
```

El digest de la imagen es el único eslabón que cambia con cada release: el dataset, el
artefacto del modelo y el bundle son los mismos mientras el modelo no se reentrene, pero
la imagen se reconstruye en cada tag. El de arriba corresponde a `v1.2.0`. Para ver cuál
está sirviendo en este momento, sin creerle a este documento:

```bash
gcloud run services describe bank-marketing-api --region=us-central1 \
  --format="value(spec.template.spec.containers[0].image)"
```

## Bundle del release y su recuperación

`src/bundle.py` empaqueta modelo, manifiesto, contrato y dependencias en un tarball
identificado por su propio SHA-256.

```bash
python -m src.bundle build                  # dist/<nombre>.tar.gz + .sha256 + índice
python -m src.bundle verify dist/<bundle>   # hash y contenido
python -m src.bundle recover dist/<bundle>  # desempaqueta y re-puntúa
```

**El build es determinista.** Dos ejecuciones producen el mismo digest: las entradas del
tar van en orden alfabético con `mtime`, uid y gid en cero, y gzip se invoca con
`mtime=0`. Sin eso el digest cambiaba en cada build —  gzip estampa la hora en su
cabecera —  y una identidad de release que cambia sola no es una identidad.

**La recuperación se prueba de verdad:** `recover` desempaqueta en un directorio vacío,
sin el repositorio presente, carga el modelo y reproduce las predicciones de control del
manifiesto. Un digest solo probaría que los bytes sobrevivieron; esto prueba que siguen
prediciendo lo mismo.

**Almacenamiento privado:** bucket de Cloud Storage con *public access prevention* y
*uniform bucket-level access*, así que no hay ACL por objeto que pueda exponer un release
por accidente. El CD sube el bundle, **lo vuelve a descargar y recalcula el hash**: el
reporte de éxito de una subida no es evidencia, un round-trip byte a byte sí.

```bash
gcloud storage ls gs://mlops-taller3-usfq-releases/releases/
```

## CI

`.github/workflows/ci.yml` corre en cada push y PR a `main`: recupera el dataset con DVC
verificando su hash, ejecuta los 60 tests del contrato, verifica el manifiesto, comprueba
que el bundle hace round-trip y pasa la auditoría del enunciado. Las evidencias quedan
como artefactos del workflow.

## CD

`.github/workflows/cd.yml` corre al empujar un tag `v*`. Cinco jobs encadenados:

| # | Job | Qué hace |
|---|---|---|
| 1 | release | construye el bundle, lo recupera y re-puntúa, lo sube a GCS y verifica el round-trip |
| 2 | tests | 60 tests del contrato contra el release |
| 3 | publish | build y push a Artifact Registry; registra el digest |
| 4 | deploy | `gcloud run deploy` **por digest** y verifica que la revisión corriendo lo use |
| 5 | smoke | smoke tests y medición de carga contra la URL pública |

**Identidad federada, sin claves.** La autenticación con Google es Workload Identity
Federation: GitHub emite un token OIDC válido solo para esa ejecución y Google lo
intercambia por credenciales que expiran con el job. No existe ninguna clave de cuenta de
servicio que robar, rotar o commitear.

El provider lleva una condición de atributo que lo fija a este repositorio:

```
assertion.repository == 'PabloAndresE/mlops-bank-marketing'
```

Sin esa condición, cualquier repositorio de GitHub podría presentar un token OIDC válido
—  todos los firma el mismo emisor —  y asumir la identidad. La cuenta de servicio tiene
tres roles y ninguno más: `artifactregistry.writer`, `run.admin`, `storage.objectAdmin`.

**Despliegue por digest, verificado.** Después del deploy, un paso compara la imagen de la
revisión activa contra el digest publicado y falla si no coinciden. Sin esa comprobación
el pipeline reportaría éxito aunque Cloud Run se hubiera quedado con una revisión vieja.

## Smoke tests

`scripts/smoke_test.py` corre contra cualquier URL. **10/10** contra el servicio
desplegado (`reports/smoke_cloud.json`):

| Verificación | Resultado |
|---|---|
| `GET /health` devuelve 200 | PASS |
| El modelo está cargado | PASS |
| Integridad verificada en el arranque | PASS |
| La versión del modelo es la del manifiesto | PASS, v1 |
| El run de origen es el del manifiesto | PASS, `074cc9be0eeb` |
| El hash del artefacto es el del manifiesto | PASS, `fdfdaf1f4a9f669d` |
| `POST /predict` acepta el ejemplo documentado | PASS, 5/5 filas |
| Las predicciones igualan los control scores | PASS, exactas a 1e-6 |
| Las entradas inválidas se rechazan con 422 | PASS, 5 casos |

La penúltima es la que importa: no comprueba que "volvió un número", comprueba que volvió
**el** número que el manifiesto registró.

```bash
python scripts/smoke_test.py --base-url https://bank-marketing-api-fvzmlob4zq-uc.a.run.app
```

## Rendimiento

Medido con `scripts/load_test.py` contra el servicio desplegado, desde GitHub Actions.

| concurrencia | throughput | p50 | p95 | errores | respuestas incorrectas |
|---|---|---|---|---|---|
| 1 | 4.83 rps | 202.2 ms | 239.4 ms | 0 | 0 |
| 2 | 3.95 rps | 202.2 ms | 239.9 ms | 0 | 0 |
| 4 | 5.53 rps | 714.0 ms | 948.7 ms | 0 | 0 |
| 8 | 12.91 rps | 765.0 ms | 865.9 ms | 0 | 0 |

Arranque en frío 246 ms. El throughput **sube** de 5.53 a 12.91 rps entre concurrencia 4
y 8 porque el autoescalador levanta instancias; en local, donde no hay autoescalado, la
misma prueba da una curva plana en ~30 rps. El análisis completo, con la comparación entre
ambos entornos y por qué `--concurrency 8` en vez del default 80, está en
[`OPERACION.md`](OPERACION.md).

## Operación

[`OPERACION.md`](OPERACION.md) documenta el diagrama de arquitectura híbrida, el análisis
de costos (**menos de un centavo al mes**, con el desglose por servicio), el procedimiento
de rollback paso a paso, las mediciones de escalabilidad y los bloqueos encontrados.

**Rollback en una línea**, porque cada release es un digest inmutable:

```bash
gcloud run services update-traffic bank-marketing-api \
  --region=us-central1 --to-revisions=<revision-anterior>=100
```

Volver a correr el pipeline sobre un commit viejo **no** es rollback: reconstruye el
artefacto y produce bytes distintos. Es un release nuevo que se parece al anterior.

## Acceso del docente

El servicio es **público y no requiere autenticación**, por decisión explícita para
simplificar la evaluación. El enunciado pide acceso autenticado; esto lo cubre
parcialmente y a propósito.

La alternativa, documentada en `OPERACION.md`, son dos comandos: `--no-allow-unauthenticated`
más un binding de `roles/run.invoker` al correo del docente.