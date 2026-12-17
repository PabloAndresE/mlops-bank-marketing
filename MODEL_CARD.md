# Ficha del modelo — `bank-marketing-propensity` v1

| | |
|---|---|
| **Nombre registrado** | `bank-marketing-propensity` |
| **Versión / alias** | v1 / `champion` |
| **Run de origen** | `33920cae87fb4fc5b0b50dccf9d5dedf` (`rf_depth10__temporal__nomacro`) |
| **Algoritmo** | `RandomForestClassifier` (400 árboles, `max_depth=10`, `min_samples_leaf=20`, `class_weight="balanced_subsample"`) |
| **Tarea** | Clasificación binaria: probabilidad de que un cliente contactado contrate un depósito a plazo |
| **Dataset** | UCI Bank Marketing, SHA-256 `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| **Licencia del dataset** | CC BY 4.0 (Moro, Rita & Cortez, 2014) |
| **Artefacto** | `exports/bank_marketing_pipeline.joblib`, SHA-256 en `release_manifest.json` |
| **Contacto** | Pablo Andrés Encalada Andrade — MMIA 6024, USFQ |

## Uso previsto

**Para qué sirve.** Ordenar una lista de clientes por propensión a contratar, cuando hay un
presupuesto fijo de llamadas. La salida es un **ranking**: su utilidad es decidir a quién
llamar primero, no cuánto vale cada cliente.

**Para qué NO sirve.**

- **No es una probabilidad.** El modelo se entrenó con `class_weight="balanced_subsample"`,
  que distorsiona los niveles de probabilidad a propósito. El Brier score en test es 0.250.
  Un score de 0.46 no significa "46% de probabilidad de contratar".
- **No sirve para decidir sobre una persona individual.** El desempeño sostiene una
  priorización agregada, no un juicio caso por caso.
- **No sirve para negar un producto, fijar precios ni evaluar riesgo crediticio.** Nunca se
  evaluó para eso y usa variables sensibles que lo harían indefendible.
- **No sirve fuera del contexto de una campaña telefónica bancaria portuguesa 2008–2010.**

## Desempeño

Métrica principal: *average precision* reportada como **lift sobre la prevalencia**. La
exactitud está descartada porque predecir siempre "no" da 88.3%.

| métrica | validación | **test reservado** |
|---|---|---|
| prevalencia | 0.112 | 0.395 |
| lift de AP sobre prevalencia | 2.183 | **1.220** |
| ROC-AUC | 0.670 | **0.613** |
| recall con presupuesto 10% | 0.284 | **0.123** |
| F1 @ 0.5 | — | 0.553 |
| Brier | — | 0.250 |

Replicado sobre 5 semillas en validación: 2.1845 ± 0.0160.

**Lectura honesta de estos números.** Con un presupuesto de llamadas del 10%, el modelo
captura 12.3% de los suscriptores contra 10% que capturaría llamar al azar. Es una mejora
de 1.23×, pequeña. La decisión de usarlo o no debería compararse contra el costo de
mantenerlo, no solo contra el azar.

## Limitaciones

1. **El modelo no transfiere al período de evaluación.** Entrenado con datos de 2008–2009
   y evaluado en 2010, donde la tasa de contratación pasa de 5.8% a 39.5%. No es una
   muestra más difícil: es otro régimen de campaña. El lift cae de 2.18× a 1.22×.
2. **El umbral 0.5 no es transferible.** En test el modelo predice "sí" para el 58% de los
   casos porque se ajustó donde la tasa base era 5.8%. Cualquier despliegue debe recalibrar
   el umbral contra su propia tasa base.
3. **Se excluyeron las variables macroeconómicas** (`euribor3m`, `nr.employed`, etc.) porque
   codifican el calendario y obligan al modelo a extrapolar fuera del rango visto. Incluirlas
   mejora el desempeño aparente bajo un split aleatorio y lo empeora bajo uno temporal.
4. **Techo de precisión por ruido irreducible.** 237 grupos de clientes con idénticas
   variables observables tienen respuestas distintas.
5. **Sin búsqueda de hiperparámetros.** Siete configuraciones elegidas a mano.
6. **Varianza medida solo para el conjunto de candidatos** y solo de entrenamiento: el split
   temporal es determinista, así que no se midió la varianza de muestreo de los datos.
7. **Los datos tienen más de 15 años.** El comportamiento financiero, los canales de contacto
   y el marco regulatorio cambiaron.

## Riesgos y consideraciones éticas

**Variables sensibles o correlacionadas con atributos protegidos.** El modelo usa `age`,
`job`, `education`, `marital` y `housing`. Son proxies directos o cercanos de edad, clase
social y situación familiar.

- **Riesgo de discriminación.** Priorizar llamadas por estas variables puede concentrar
  sistemáticamente la oferta en ciertos grupos y excluir a otros. El efecto es acumulativo:
  si el grupo excluido nunca recibe la oferta, nunca genera datos positivos, y el siguiente
  modelo lo excluye con más confianza.
- **No se hizo auditoría de sesgo.** No se midió la paridad de tasas de selección ni el
  desempeño por subgrupo. **Esta es una omisión conocida, no una ausencia de riesgo.** Antes
  de cualquier uso real hay que medirlo por grupo de edad y ocupación como mínimo.
- **`age` es legalmente delicada.** En varias jurisdicciones la edad es atributo protegido
  en el acceso a servicios financieros. Usarla para priorizar contacto comercial puede ser
  defendible o no según el país; no es una decisión técnica.

**Riesgo de sobreinterpretación.** El riesgo más probable en la práctica es que alguien lea
el score como probabilidad. La API devuelve un `calibration_warning` explícito en cada
respuesta por esta razón.

**Privacidad.** El dataset es público y anonimizado. El servicio no persiste las entradas:
puntúa en memoria y responde. Si se desplegara con logging de payloads, esos registros
contendrían datos personales y cambiarían por completo el análisis de privacidad.

**Seguridad del artefacto.** El pipeline se serializa con joblib/cloudpickle, que **ejecutan
código al deserializar**. Cargar solo artefactos propios, verificados contra el SHA-256 del
manifiesto. El servicio lo verifica al arrancar y se niega a servir si no coincide.

## Condiciones de uso

El modelo es aceptable si se cumplen todas:

1. Se usa para **ordenar** una lista de contacto, no para decidir sobre individuos.
2. El umbral se **recalibra** contra la tasa base del período de aplicación.
3. Se monitorea el **drift**: si la tasa base o las condiciones macro se mueven, el modelo
   pierde validez rápido, como demuestra la caída de 2.18× a 1.22×.
4. Se ejecuta una **auditoría de sesgo por subgrupo** antes de cualquier uso con clientes
   reales.
5. Existe una **vía de contacto que no depende del modelo**, para que un cliente mal
   rankeado no quede permanentemente sin oferta.
6. Nunca se usa para **negar** un producto o servicio.

## Mantenimiento

- **Reentrenamiento:** ante cualquier cambio de régimen de campaña. El decaimiento observado
  entre 2009 y 2010 sugiere que una ventana de un año ya es demasiado vieja.
- **Verificación de integridad:** `make verify` compara el hash del artefacto local y
  reproduce predicciones de control; `make verify-recovered` hace lo propio con la copia
  descargada del Model Registry.
- **Trazabilidad:** `release_manifest.json` fija versión, run, commit, hash del dataset y
  versiones de dependencias. `GET /health` expone lo mismo en caliente.

## Referencias

- Decisiones de diseño y pre-registros: [`DECISIONS.md`](DECISIONS.md)
- Resultados completos y metodología: [`README.md`](README.md)
- Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5K306
