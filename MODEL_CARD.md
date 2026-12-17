# Ficha del modelo — `bank-marketing-propensity` v1

| | |
|---|---|
| **Nombre registrado** | `bank-marketing-propensity` |
| **Versión / alias** | v1 / `champion` |
| **Run de origen** | `074cc9be0eeb400ea9c7f6f486bd78c2` (`rf_depth20__random__full`) |
| **Algoritmo** | `RandomForestClassifier` (400 árboles, `max_depth=20`, `min_samples_leaf=20`, `class_weight="balanced_subsample"`) |
| **Protocolo de selección** | Split aleatorio estratificado 60/20/20, ranking por F1 de validación @ 0.5 |
| **Tarea** | Clasificación binaria: probabilidad de que un cliente contactado contrate un depósito a plazo |
| **Dataset** | UCI Bank Marketing, SHA-256 `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| **Licencia del dataset** | CC BY 4.0 (Moro, Rita & Cortez, 2014) |
| **Artefacto** | `registry/champion/model.pkl`, SHA-256 en `release_manifest.json` |
| **Contacto** | Pablo Andrés Encalada Andrade — MMIA 6024, USFQ |

## Uso previsto

**Para qué sirve.** Ordenar una lista de clientes por propensión a contratar, cuando hay un
presupuesto fijo de llamadas. La salida es un **ranking**: su utilidad es decidir a quién
llamar primero, no cuánto vale cada cliente.

**Para qué NO sirve.**

- **No es una probabilidad calibrada.** El modelo se entrenó con
  `class_weight="balanced_subsample"`, que distorsiona los niveles a propósito.
- **No sirve para decidir sobre una persona individual.** El desempeño sostiene una
  priorización agregada, no un juicio caso por caso.
- **No sirve para negar un producto, fijar precios ni evaluar riesgo crediticio.** Nunca se
  evaluó para eso y usa variables sensibles que lo harían indefendible.
- **No sirve fuera del contexto de una campaña telefónica bancaria portuguesa 2008–2010.**
- **No sirve para proyectar a un período futuro sin revalidar.** La evaluación usa un split
  aleatorio, que supone estabilidad temporal; ver Limitaciones 1.
- **No sirve para predecir un período futuro distinto al de entrenamiento.** Ver la primera
  limitación: está medido y el desempeño cae a menos de la mitad.

## Desempeño

Seleccionado bajo el protocolo del curso: split aleatorio estratificado 60/20/20, todas las
variables salvo la fuga `duration`, ranking por **F1 en validación**.

| métrica | validación | **test reservado** |
|---|---|---|
| prevalencia | 0.1167 | 0.1166 |
| **F1 @ 0.5** | **0.5028** | **0.5150** |
| precisión | 0.4361 | 0.4425 |
| recall | 0.5935 | 0.6159 |
| ROC-AUC | 0.7922 | 0.8047 |
| lift de AP sobre prevalencia | 4.1655 | 4.1495 |
| recall con presupuesto 10% | 0.4598 | 0.4603 |
| recall con presupuesto 20% | 0.6348 | 0.6529 |
| Brier | 0.1190 | 0.1196 |

Validación y test coinciden de cerca, que es lo esperable: la estratificación mantiene la
prevalencia constante y el split aleatorio no introduce cambio de régimen entre particiones.

**Lectura de estos números.** Con un presupuesto de llamadas del 10%, el modelo captura
46.0% de los suscriptores contra 10% que capturaría llamar al azar: una mejora de 4.6×.

**Advertencia sobre la comparabilidad.** Estas cifras asumen que los clientes futuros
provienen de la misma distribución que los pasados. El **mismo modelo y el mismo régimen de
variables**, entrenado y validado con un corte temporal en lugar de aleatorio, da esto
(métricas de validación, los cuatro brazos corren en la misma sesión):

| `rf_depth20`, régimen `full` | val F1 | val ROC-AUC | val lift de AP |
|---|---|---|---|
| split aleatorio (seleccionado) | 0.5028 | 0.7922 | 4.1655 |
| split temporal | **0.0000** | **0.5482** | **1.0781** |

No es una degradación gradual: el modelo deja de identificar positivos por completo. El
archivo está ordenado cronológicamente y la tasa de contratación pasa de 2.77% a 45.93%
entre el primer y el último decil, mientras el euríbor cae de 4.86 a 0.80. Ver
`DECISIONS.md`.

## Limitaciones

1. **La evaluación supone una distribución estable en el tiempo.** El split aleatorio mezcla
   2008, 2009 y 2010 en las tres particiones, así que el modelo ve el futuro durante el
   entrenamiento. El mismo modelo bajo corte temporal baja a F1 **0.000** y ROC-AUC 0.548,
   indistinguible del azar. **Las cifras reportadas son el techo optimista, no el desempeño
   esperable al predecir un período que el modelo no vio.**
2. **Las variables macroeconómicas codifican el calendario.** `euribor3m` y `nr.employed`
   decrecen monótonamente a lo largo del archivo, así que bajo un split aleatorio funcionan
   en parte como identificador del período. Es parte de por qué el régimen `full` supera al
   `nomacro` (val F1 0.503 vs 0.457) y parte de por qué ese margen no sobrevive al tiempo.
3. **El umbral 0.5 está atado a la prevalencia de entrenamiento (11.67%).** Cualquier
   despliegue con una tasa base distinta debe recalibrarlo.
4. **El score no es una probabilidad.** Entrenado con `class_weight="balanced_subsample"`,
   que distorsiona los niveles a propósito. Brier 0.120.
5. **Techo de precisión por ruido irreducible.** 237 grupos de clientes con idénticas
   variables observables tienen respuestas distintas.
6. **Sin búsqueda de hiperparámetros.** Siete configuraciones elegidas a mano.
7. **Varianza medida solo sobre semillas de entrenamiento**, no sobre el remuestreo de las
   particiones.
8. **Los datos tienen más de 15 años.** El comportamiento financiero, los canales de contacto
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

**Riesgo de sobreinterpretación.** El riesgo más probable aquí no es que alguien lea mal un
score individual, sino que alguien lleve el 4.15× de esta ficha a una decisión de inversión.
Ese número vale bajo split aleatorio; el mismo pipeline bajo corte temporal rinde mucho
menos. La API devuelve un `calibration_warning` explícito en cada respuesta.

**Privacidad.** El dataset es público y anonimizado. El servicio no persiste las entradas:
puntúa en memoria y responde. Si se desplegara con logging de payloads, esos registros
contendrían datos personales y cambiarían por completo el análisis de privacidad.

**Seguridad del artefacto.** El pipeline se serializa con joblib/cloudpickle, que **ejecutan
código al deserializar**. Cargar solo artefactos propios, verificados contra el SHA-256 del
manifiesto. El servicio lo verifica al arrancar y se niega a servir si no coincide.

## Condiciones de uso

El modelo es aceptable si se cumplen todas:

1. Se usa para **ordenar** una lista de contacto, no para decidir sobre individuos.
2. Antes de un despliegue real se **revalida con corte temporal**, porque la cifra de esta
   ficha es optimista para predecir un período futuro.
3. El umbral se **recalibra** contra la tasa base de la población de aplicación.
4. Se monitorea el **drift** de las variables macro: son las que más aportan y las que más
   se mueven.
5. Se ejecuta una **auditoría de sesgo por subgrupo** antes de cualquier uso con clientes
   reales.
6. Existe una **vía de contacto que no depende del modelo**, para que un cliente mal
   rankeado no quede permanentemente sin oferta.
7. Nunca se usa para **negar** un producto o servicio.

## Mantenimiento

- **Reentrenamiento:** ante cualquier cambio de régimen de campaña o de condiciones macro.
- **Verificación de integridad:** `make verify` compara el hash del artefacto local y
  reproduce predicciones de control; `make verify-recovered` hace lo propio con la copia
  descargada del Model Registry.
- **Trazabilidad:** `release_manifest.json` fija versión, run, commit, hash del dataset y
  versiones de dependencias. `GET /health` expone lo mismo en caliente.

## Referencias

- Decisiones de diseño y pre-registros: [`DECISIONS.md`](DECISIONS.md)
- Descriptor del dataset: [`DATA_DESCRIPTOR.md`](DATA_DESCRIPTOR.md)
- Resultados completos y metodología: [`README.md`](README.md)
- Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5K306