# Uso de IA generativa

El enunciado del Taller 2 indica: *"Se autoriza IAG; documente su uso y verifique sus
resultados."* Este documento cumple esa segunda parte.

## Qué se usó

Un agente de IA (Claude, vía Hermes) como par de programación a lo largo de los Talleres 1
y 2: exploración de datos, redacción de código, redacción de documentación, y revisión
crítica de las decisiones de diseño.

## Qué hizo la IA y qué verifiqué yo

El criterio que se siguió es que **ningún número de este repositorio proviene de una
afirmación del modelo de lenguaje**. Todos salen de ejecutar código, y la verificación
está automatizada donde fue posible.

| Área | Aporte de la IA | Cómo se verificó |
|---|---|---|
| Elección de dataset | Propuso UCI Bank Marketing por su fuga documentada y su desbalance | Se descargó, se calculó el hash y se confirmó el drift midiéndolo por decil |
| Orden cronológico del archivo | Hipótesis de que las filas estaban ordenadas por fecha | Verificado con código: bloques contiguos de `month` y `nr.employed` decreciendo |
| Pipeline y métricas | Escribió `src/` casi completo | 53 pruebas automatizadas, incluidas las que verifican los controles de fuga |
| Hipótesis P1 y P2 | Formuló ambas y propuso el criterio | Pre-registradas en commits anteriores al resultado; **P2 resultó refutada y se reportó así** |
| Protocolo de evaluación | Defendió el corte temporal; el estudiante decidió usar el del curso | Se cambió la regla de selección y se midió la consecuencia: las cifras suben porque cambia el protocolo, no el modelo, y eso quedó escrito en D9 y en las limitaciones de la ficha |
| Cifras de la documentación | Redactó README, bitácora y ficha | Script que compara cada número del texto contra los artefactos generados |
| Servicio y contenedor | Escribió FastAPI y Dockerfile | Imagen construida y ejecutada; inferencia verificada dentro del contenedor |

## Errores que cometió la IA y que fueron corregidos

Se listan porque son la evidencia de que la verificación no fue decorativa.

1. **Comparación cruzada de protocolos.** Afirmó una inflación de "2.3×" comparando el mejor
   run aleatorio con el mejor temporal, que eran regímenes de variables distintos. Corregido
   a 2.36× y 1.82× medidos a régimen constante.
2. **Orden de deduplicación.** Deduplicaba antes de eliminar `duration`, lo que encontraba
   12 duplicados en vez de 1784. Lo detectó una prueba que falló, no una revisión.
3. **Afirmación sin medir.** Escribió que el orden entre los dos mejores candidatos estaba
   "dentro del ruido plausible de semilla". El barrido de 5 semillas demostró lo contrario:
   la varianza real era seis veces menor que la diferencia. Corregido.
4. **Contrato derivado del split equivocado.** `categorical_levels` se construyó del conjunto
   de test, que solo contiene `default="no"`. Un esquema así habría rechazado `default="yes"`,
   un valor legítimo. Se rehizo desde el dominio completo del dataset.
5. **Repositorio roto en clone limpio.** `make test` no declaraba dependencia de `data`, así
   que 8 de 11 pruebas fallaban. Se detectó clonando el repositorio publicado y siguiendo el
   README literalmente.
6. **Hook deprecado de FastAPI.** Usó `@app.on_event("startup")`, que no se dispara con
   `TestClient` y está deprecado. Migrado a `lifespan`.
7. **Dependencias ausentes en un clone limpio.** `dvc` y `httpx2` estaban instalados a mano
   en la máquina de desarrollo pero no en `requirements.txt`, así que las pruebas pasaban
   localmente y fallaban para cualquier otra persona. Se detectó clonando el repositorio
   publicado.
8. **Escribió una comparación cruzada de protocolos, otra vez.** Al documentar el cambio al
   protocolo del curso, atribuyó al modelo nuevo las cifras del contraste temporal del modelo
   *anterior* (1.22× / ROC 0.613). Verificado contra la tabla, el mismo modelo bajo corte
   temporal da F1 0.0000 y ROC 0.5482 — peor de lo que había escrito. Corregido.
9. **Corrompió la base de tracking versionada.** El fallback que había introducido para que
   el registry resolviera en un clone se aplicaba también a la escritura, así que borrar
   `mlruns.db` para reentrenar limpio hizo que el barrido escribiera *dentro* de
   `mlflow_tracking.db`, mezclando runs nuevos con los commiteados. Se restauró desde git y
   ahora lectura y escritura resuelven por separado.
10. **Verificó el artefacto equivocado.** `--verify` comprobaba la copia local en `exports/`,
   lo que no demuestra nada sobre lo que sirve el registry. El enunciado pide verificar el
   artefacto *recuperado*. Se añadió `--verify-recovered`, que lo descarga desde
   `models:/...@champion` y comprueba que reproduce las predicciones de control.

## Qué NO se delegó

- **Fechas de commit.** Se pidió al agente simular un historial más extenso; se negó. Todos
  los commits llevan su marca de tiempo real.
- **Resultados.** No hay ninguna cifra inventada ni ninguna salida de ejecución fabricada.
  Cuando algo falló, se reportó el fallo.
- **El juicio sobre las desviaciones del material de clase.** Usar split temporal en lugar
  de aleatorio y PR-AUC en lugar de F1 son decisiones argumentadas y medidas, y se sostienen
  o caen por su evidencia, no por quién las escribió.

## Reproducibilidad de la verificación

```bash
make test              # 53 pruebas
make verify            # integridad del artefacto local
make verify-recovered  # integridad del artefacto recuperado del registry
make docker-verify     # inferencia en contenedor
```
