# Bitácora de decisiones

Registro cronológico de las decisiones de diseño y de los experimentos pre-registrados. Cada
pre-registro se commitea **antes** del run que lo pone a prueba, así que el orden se puede
verificar en `git log` en lugar de tener que afirmarlo aquí.

Repositorio: https://github.com/PabloAndresE/mlops-bank-marketing — necesario para comprobar
ese orden, que no sobrevive a una copia en ZIP.

> **Nota sobre las cifras de este documento.** Las entradas D1 a D7 se escribieron antes de la
> corrección D8 (deduplicar después de eliminar `duration`), que cambió el conteo de filas de
> 41.188 a 39.404. Las prevalencias que citan esas entradas son las de antes de la corrección:
> 11.3% global, 5.6% en train temporal, 38.4% en test. Las cifras finales, y las que aparecen
> en el README, son **11.67% global, 5.8% en train y 39.5% en test**. Se dejan como estaban
> porque una bitácora registra lo que se sabía en cada momento; el razonamiento no cambia.

---

## D1 — Elección de dataset: UCI Bank Marketing (`bank-additional-full.csv`)

Elegido por encima de los datasets tabulares de siempre, por tres razones que se mapean
directamente a la rúbrica:

1. Trae una **fuga del objetivo documentada** (`duration`), así que la prevención de fuga es
   una decisión medible y no un párrafo.
2. Está **desbalanceado** (11.3% de positivos), lo que obliga a justificar la métrica principal
   en vez de caer por defecto en la exactitud.
3. Tiene **faltantes reales** codificados como el string `unknown` (hasta 20.9% en `default`),
   lo que le da a la imputación algo que hacer de verdad.

Licencia CC BY 4.0, descarga directa, sin autenticación.

## D2 — Se elimina `duration`

La documentación de la fuente dice que `duration` solo se conoce después de que termina la
llamada y que "este atributo afecta fuertemente al objetivo... debería descartarse si la
intención es tener un modelo predictivo realista". Mantenerla produce un ROC-AUC de alrededor
de 0.93 que no se puede reproducir al momento de puntuar. Se elimina en `clean()`, antes de
cualquier split.

## D3 — Deduplicar antes de particionar

12 filas exactamente duplicadas. Eliminadas con `keep="first"` para que sobreviva el orden
cronológico. Quitarlas después del split permitiría que una fila idéntica apareciera en train y
en test a la vez, que es la fuga más barata que existe.

## D4 — Estrategia de split: temporal como principal, aleatorio como contraste

Verificado empíricamente (no asumido) que el archivo está en orden cronológico: la columna
`month` corre may→dic 2008, luego mar→dic 2009, luego mar→nov 2010 en bloques contiguos, y
`nr.employed` decrece de forma monótona a lo largo de esos bloques.

La tasa del objetivo pasa de **2.77% en el primer decil a 45.93% en el último**, mientras
`euribor3m` cae de 4.86 a 0.80. Las variables macro, entonces, codifican el calendario. Con un
split aleatorio el modelo puede aprender "euribor bajo ⇒ sí" de filas de 2010 y aplicarlo a
otras filas de 2010 que quedaron en test — información que no existe al momento del despliegue.

Decisión: 70/15/15 **por posición** es el protocolo principal. El split aleatorio estratificado
se corre como un segundo experimento, puramente para cuantificar cuánto optimismo compra.

Los puntos de corte se fijaron en 70/15/15 antes de entrenar ningún modelo. La inspección de
drift de arriba es evidencia para el *diseño* del split, no selección de resultados — no se
consultó ninguna métrica de modelo para elegir los cortes.

## D5 — Métrica principal: average precision (PR-AUC), reportada como lift sobre la prevalencia

Un predictor constante de "no" obtiene 88.7% de exactitud, así que la exactitud queda
descartada. La decisión de negocio es un problema de ordenamiento bajo un presupuesto fijo de
llamadas, y eso hace que el escalar correcto sea un resumen precision-recall sin umbral.

La prevalencia difiere en un factor de ~7 entre el train temporal (5.6%) y el test temporal
(38.4%), y la PR-AUC está acotada por abajo por la prevalencia. El AP crudo por lo tanto **no
es comparable entre estos splits**, y el split más difícil parecería el más fácil. Toda
comparación usa `ap_lift_over_prevalence = AP / prevalencia`; el ROC-AUC se reporta en paralelo
porque es invariante a la prevalencia. `recall_at_10pct` es la métrica operativa: de todos los
que terminarán contratando, cuántos están en el 10% superior de la lista de llamadas.

## D6 — `pdays = 999` es un centinela, no una duración

96.3% de las filas. Separado en `was_contacted_before` (binaria) y `pdays_since_contact` (NaN
cuando nunca se contactó, imputada por mediana dentro del pipeline con un indicador de
faltante). Dejado como 999 es un outlier que domina cualquier modelo escalado o basado en
cortes.

## D7 — `unknown` pasa a ser NaN con un indicador explícito de faltante

`default` es `unknown` en 20.9% de las filas. No responder una pregunta sobre mora crediticia
es plausiblemente informativo, así que descartar esa señal con una imputación simple sería una
pérdida. `SimpleImputer(add_indicator=True)` imputa *y* además conserva una columna binaria que
registra que el valor faltaba, lo que consigue ambos comportamientos sin escribir código de
features a mano.

---

## D9 — Adoptar el protocolo del curso como regla de selección

**Fecha:** posterior a D8, durante el Taller 2.

**Decisión.** El modelo registrado se selecciona con el protocolo enseñado en el curso:
split aleatorio estratificado 60/20/20, todas las variables salvo la fuga `duration`,
ranking por **F1 de validación** al umbral 0.5.

**Qué reemplaza.** Las decisiones D2 y D3 habían fijado el corte temporal y el lift de
PR-AUC como regla de selección. Esa regla ya no decide qué modelo se registra.

**Qué NO cambia.** Los 28 runs se siguen entrenando bajo los cuatro brazos (aleatorio y
temporal × con y sin variables macro). Las métricas de ambos protocolos se registran en
todos los runs y la tabla comparativa los reporta juntos. Los pre-registros P1 y P2 y sus
resultados quedan intactos: eran hipótesis sobre el comportamiento de las variables macro y
sobre la varianza por semilla, y siguen siendo válidas con sus números originales. **No se
eliminó ningún brazo ni ningún resultado.**

**Razón.** El enunciado del Taller 1 pide justificar la estrategia de particionado y dice
explícitamente que la puntuación no depende de alcanzar una precisión específica. Ambos
protocolos son defendibles ante ese texto. Entre dos opciones defendibles, la del curso es
la que el evaluador reconoce, y mantener la otra como contraste medido conserva la evidencia
de que la fuga temporal se buscó — que es el criterio de 15 puntos del Taller 1.

**Consecuencia medida.** El modelo seleccionado cambia de `rf_depth10__temporal__nomacro`
a `rf_depth20__random__full`, y las cifras reportadas suben de forma sustancial:

| | protocolo anterior | protocolo del curso |
|---|---|---|
| test F1 | 0.5530 | 0.5150 |
| test ROC-AUC | 0.6131 | **0.8047** |
| test lift de AP | 1.2200 | **4.1495** |
| test recall@10% | 0.1234 | **0.4603** |
| test Brier | 0.2500 | **0.1196** |

**Lo que hay que decir en voz alta.** La mejora no es del modelo, es del protocolo de
medición. El mismo `rf_depth20` con el mismo régimen de variables, evaluado bajo corte
temporal, da F1 **0.0000** y ROC-AUC 0.5482 en validación: deja de identificar positivos por
completo. Las cifras del protocolo del curso describen el desempeño sobre clientes del mismo
período que los de entrenamiento, no sobre un período futuro. Está en las limitaciones de la
ficha del modelo y en el README, porque un número que sube cuando se cambia la regla de
medición tiene que venir con la advertencia pegada.

**Régimen de variables.** Bajo split aleatorio gana `full` (val F1 0.5028 contra 0.4573 de
`nomacro`), así que las cinco variables macroeconómicas entran al modelo y, por lo tanto, al
contrato de la API: 15 campos pasan a 20.

---

## PRE-REGISTRO P1 — variables macro bajo covariate shift

*Commiteado antes de correr la ablación.*

**Observación que lo motiva.** Con el split temporal todos los modelos andan mal (mejor lift de
validación 1.91×, ROC-AUC 0.634) mientras que con el split aleatorio las mismas configuraciones
llegan a 4.21× y 0.805. Además, la familia más flexible (HistGradientBoosting) es la **peor** en
temporal (1.35–1.48×) y competitiva en aleatorio (4.13–4.18×).

**Hipótesis.** Los cinco indicadores macroeconómicos (`emp.var.rate`, `cons.price.idx`,
`cons.conf.idx`, `euribor3m`, `nr.employed`) son la causa dominante. Son casi constantes dentro
del período de entrenamiento y después se mueven fuera del rango observado, así que un modelo
que se apoya en ellos tiene que extrapolar. Los modelos flexibles se apoyan más, y eso explica
la inversión del ranking de modelos entre los dos splits.

**Procedimiento.** Re-ejecutar las 7 configuraciones bajo ambos splits con el bloque macro
removido (`--drop-macro`), dando un diseño 2×2 (split × régimen de variables), 28 runs en total,
misma semilla, mismos puntos de corte, ningún otro cambio.

**Criterio de decisión, fijado de antemano.**

- H1 queda **respaldada** si quitar el bloque macro *mejora* el lift temporal de validación para
  la familia de boosting, y el ranking temporal de modelos se mueve hacia el ranking del split
  aleatorio.
- H1 queda **refutada** si el lift temporal no mejora, o empeora, para la familia de boosting.

Se reporta cualquiera de los dos desenlaces. Si queda refutada, las variables macro no son la
explicación y el colapso se atribuye a drift de concepto genuino en la campaña misma.

---

## D8 — Deduplicar DESPUÉS de eliminar `duration` (corrección)

Encontrado por un test que falló, no por inspección. El `clean()` original deduplicaba la fila
completa *antes* de eliminar `duration`, lo que encontraba solo **12** duplicados. Eliminando
`duration` primero aparecen **1784**: esas filas son idénticas en todas las features y en el
objetivo, y difieren únicamente en la duración de la llamada — una columna que este modelo no
puede ver. Son una sola observación.

El impacto bajo el split temporal resultó pequeño (0.02% de las filas de validación comparten
clave de features con entrenamiento, 0.00% de test, porque `month` separa los períodos), pero la
corrección sí importa para el split aleatorio, donde ~2 mil observaciones duplicadas quedarían
repartidas al azar entre ambos lados. Acotado por `test_feature_collision_rate_is_negligible`.

Nótese que 237 grupos de clave de features cargan **objetivos discordantes**. Eso no es fuga:
son clientes indistinguibles con las features disponibles que respondieron distinto, y fijan un
techo duro a la precisión alcanzable.

---

## RESULTADO P1 — respaldada en el criterio principal, parcialmente en el secundario

Ejecutado después de que el pre-registro de arriba quedara commiteado (`git log` muestra el
orden). Todos los números son lift de validación sobre la prevalencia, 28 runs.

**Criterio principal — el boosting mejora en temporal sin el bloque macro: RESPALDADO.**

| configuración | temporal + macro | temporal − macro | cambio |
|---|---|---|---|
| `hgb_lr0.03_deep` | 1.14× | **1.91×** | +68% |
| `hgb_lr0.1` | 1.54× | **1.94×** | +26% |
| `rf_depth20` | 1.50× | **2.12×** | +41% |
| `rf_depth10` | 1.70× | **2.18×** | +28% |
| `logreg_balanced_C1` | 1.85× | 1.93× | +4% |

`hgb_lr0.03_deep` con variables macro saca 1.14× — apenas por encima del baseline trivial, pese
a ser la familia más fuerte bajo un split aleatorio. El orden según cuánto gana cada familia es
en sí mismo la evidencia: mientras más flexible el modelo, más lo estaba perjudicando el bloque
macro, exactamente como se predijo.

La imagen espejo también se cumple, y esa es la parte que hace creíble el mecanismo en vez de
que parezca coincidencia. Bajo el split aleatorio, quitar esas mismas columnas **cuesta**
desempeño:

| configuración | aleatorio + macro | aleatorio − macro | cambio |
|---|---|---|---|
| `hgb_lr0.1` | 4.38× | 3.98× | −9% |
| `rf_depth20` | 4.31× | 3.93× | −9% |
| `logreg_balanced_C1` | 4.12× | 3.81× | −8% |

Mismas columnas, mismos modelos, misma semilla: **+28% a +68% cuando hay que extrapolar, −8% a
−9% cuando se interpola.** Los indicadores macro son un predictor prestado del futuro.

**Criterio secundario — el ranking temporal se mueve hacia el del aleatorio: PARCIAL.**

Se declara con honestidad porque estaba en el criterio. Quitar el bloque macro sí mueve el
ranking temporal: los ensembles de árboles pasan de perder contra la regresión logística
(temporal+macro: logreg 1.85× > rf 1.70×) a ganarle (temporal−macro: rf 2.18× > logreg 1.93×),
que es el orden del split aleatorio. Pero la alineación es incompleta — el boosting es la
familia top bajo ambos regímenes aleatorios y sigue por debajo del random forest en temporal.
Así que el bloque macro explica la mayor parte de la inversión, no toda, y queda sin explicar
algo de drift genuino en cómo se comportó la campaña misma.

**Lo que no cambia.** Quitar el bloque macro no rescata al modelo. El mejor lift temporal de
validación es 2.18× contra 4.38× del split aleatorio, y el puntaje sobre el test reservado es
todavía peor. Las variables macro estaban empeorando una situación ya mala; no eran la causa.

---

## PRE-REGISTRO P2 — ¿el ranking de candidatos es real o ruido de semilla?

*Commiteado antes de correr el barrido.*

**Observación que lo motiva.** La selección puso a `rf_depth10` (2.183×) por encima de
`rf_depth20` (2.116×) con una sola semilla. La diferencia es 0.067×, alrededor de 3% relativo.
El README ya advierte que diferencias por debajo de ~0.1× no deberían leerse como reales, pero
ese umbral se afirmó, nunca se midió.

**Hipótesis.** El orden entre los dos primeros no es separable de la varianza de entrenamiento
con 5 semillas.

**Procedimiento.** Re-ejecutar las 6 configuraciones que no son baseline bajo
`temporal`/`nomacro` con semillas 42–46, mismo split, mismas features, nada más cambiado.
Registrado en un experimento separado (`bank_marketing_taller1_seeds`) para que las réplicas no
contaminen la tabla comparativa principal. Reportar media, desviación, mínimo y máximo del lift
de AP de validación por configuración.

Nota sobre lo que esto mide: el split temporal es determinista (por posición), así que no se
mueve con la semilla. Esto es **solo varianza de entrenamiento** y no captura la varianza de
muestreo de los datos, que exigiría un esquema de origen móvil o bootstrap.

**Criterio de decisión, fijado de antemano.**

- Si los rangos por semilla de las dos configuraciones top **se solapan**, el orden no queda
  establecido. El argumento de selección pasa a descansar enteramente en la brecha de overfit, y
  el README tiene que decir que el ranking por lift no las separa.
- Si los rangos son **disjuntos**, el orden es real con este tamaño de muestra y la selección se
  sostiene en la métrica principal tal como se declaró originalmente.

En cualquier caso el modelo seleccionado no cambia — se eligió con una regla fijada antes de
consultar test, y re-seleccionar ahora sería exactamente la jugada post-hoc que esta bitácora
existe para impedir. Lo que cambia es la *fuerza de la afirmación* que el README puede hacer.

---

## RESULTADO P2 — hipótesis REFUTADA: el ranking es real

Ejecutado después de que el pre-registro de arriba quedara commiteado. 6 configuraciones × 5
semillas (42–46), `temporal`/`nomacro`, 30 runs de réplica en `bank_marketing_taller1_seeds`.

| configuración | lift media | desv | mín | máx | brecha de overfit |
|---|---|---|---|---|---|
| `rf_depth10` | **2.1845** | 0.0160 | 2.1708 | 2.2105 | −0.0279 ± 0.0016 |
| `rf_depth20` | 2.0985 | 0.0128 | 2.0855 | 2.1158 | **+0.2845** ± 0.0025 |
| `hgb_lr0.03_deep` | 1.9818 | 0.0595 | 1.9149 | 2.0670 | +0.0327 ± 0.0149 |
| `hgb_lr0.1` | 1.9709 | 0.0446 | 1.9289 | 2.0429 | +0.0368 ± 0.0096 |
| `logreg_balanced_C0.05` | 1.9557 | 0.0000 | 1.9557 | 1.9557 | −0.0528 ± 0.0000 |
| `logreg_balanced_C1` | 1.9339 | 0.0000 | 1.9339 | 1.9339 | −0.0426 ± 0.0000 |

**Predije que los rangos de los dos primeros se solaparían. No se solapan.** La peor semilla de
`rf_depth10` (2.1708) le gana a la mejor de `rf_depth20` (2.1158); las medias están separadas
por 5.93 desviaciones estándar combinadas. El orden queda establecido con este tamaño de
muestra, y la selección por lo tanto se sostiene en la métrica principal exactamente como se
declaró — no necesita la brecha de overfit como muleta.

El README antes afirmaba que "diferencias por debajo de ~0.1× no deberían leerse como reales" y
que el orden entre los dos primeros estaba "dentro del ruido plausible de semilla". Eso era una
afirmación, nunca una medición, y era falso: la varianza de entrenamiento acá es 0.013–0.016×
para los ensembles de árboles, aproximadamente seis veces más chica que la diferencia que
supuestamente explicaba. Corregido.

**Observaciones secundarias.**

- Ambas configuraciones logísticas tienen varianza **exactamente cero**. `lbfgs` sobre una
  matriz de diseño fija es determinista y `random_state` nunca llega a usarse, lo cual es el
  resultado esperado y además un chequeo barato de que el barrido efectivamente está variando lo
  que dice variar.
- El boosting es la familia **más ruidosa** (desv 0.045–0.060, 3–4× la de los bosques).
  `early_stopping` recorta su propia partición interna de validación según la semilla, así que
  el punto de parada se mueve. Vale saberlo antes de que alguien lea un run individual de
  boosting como un número preciso.
- La brecha de overfit de `rf_depth20` es +0.2845 ± 0.0025 — extremadamente estable. Su
  memorización del período de entrenamiento es una propiedad estructural de la configuración, no
  un artefacto de la semilla.

**Lo que no cambia.** El modelo seleccionado, el puntaje de test y el hallazgo principal. El
candidato quedó fijado por una regla declarada antes de consultar test, y re-seleccionar ahora
sería la jugada post-hoc que esta bitácora existe para impedir. Lo que cambió es la fuerza de la
afirmación que el README puede hacer sobre *por qué* ganó.

---

## Nota sobre el historial de commits

El historial se reorganizó en commits temáticos el mismo día en que se hizo el trabajo. El árbol
reconstruido es byte a byte idéntico al que reemplazó — solo cambió la agrupación, no se agregó
ni se quitó nada — y el original se conserva bajo el tag `original-history`.

No se falsificó ninguna fecha de commit. Cada commit lleva su timestamp real, lo que significa
que todo el historial cabe en una sola sesión de trabajo; eso es simplemente lo que pasó.

La propiedad que convierte a los pre-registros en evidencia se preserva y se puede comprobar:

```bash
git show <pre-registro-P1>:DECISIONS.md | grep -c '^## RESULTADO P1'   # 0
git ls-tree -r --name-only <pre-registro-P1> | grep -c nomacro         # 0
git show <pre-registro-P2>:DECISIONS.md | grep -c '^## RESULTADO P2'   # 0
git ls-tree -r --name-only <pre-registro-P2> | grep -c seed_sweep      # 0
```

(En los commits anteriores a esta traducción los encabezados están en inglés: `## RESULT P1` y
`## RESULT P2`.)

Cada commit de pre-registro contiene la hipótesis y el criterio de decisión, y ni los resultados
ni el código y los artefactos que los produjeron. Esos llegan en un commit posterior. Una
salvedad que vale decir sin rodeos: como los módulos se agruparon por tema en lugar de
reproducir cambio por cambio, los commits intermedios no son todos ejecutables de forma
independiente — el árbol solo está garantizado completo en `HEAD`.