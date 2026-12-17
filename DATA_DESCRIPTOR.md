# Descriptor de datos — UCI Bank Marketing

Descriptor de la versión exacta del dataset con la que se produjo cada métrica reportada.

## Identificación

| | |
|---|---|
| **Nombre** | Bank Marketing (`bank-additional-full.csv`) |
| **Fuente** | UCI Machine Learning Repository, dataset 222 |
| **URL** | `https://archive.ics.uci.edu/static/public/222/bank+marketing.zip` |
| **Cita** | Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI ML Repository. https://doi.org/10.24432/C5K306 |
| **Licencia** | CC BY 4.0 |
| **SHA-256** | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| **Tamaño** | 5 834 924 bytes |
| **MD5 en `dvc.lock`** | `f6cb2c1256ffe2836b36df321f46e92c` |
| **Separador** | `;` |
| **Filas crudas** | 41 188 (más cabecera) |

## Procedencia y recuperación

El dataset **no se versiona por copia en git**, sino por un stage de pipeline DVC que lo
descarga de la fuente pública y verifica su SHA-256:

```bash
dvc repro          # descarga desde UCI y verifica el hash
dvc pull           # o lo restaura desde el store configurado
```

`src/fetch_data.py` compara el hash contra el valor fijado arriba y **falla el stage** si
no coincide. Si UCI republica el archivo, el pipeline se detiene en vez de reentrenar en
silencio sobre bytes distintos.

Verificación manual:

```bash
shasum -a 256 data/raw/unzipped/ba/bank-additional/bank-additional-full.csv
```

## Contenido

Campaña de telemarketing de un banco portugués, mayo 2008 – noviembre 2010. Cada fila es un
contacto telefónico. La etiqueta `y` indica si el cliente contrató un depósito a plazo.

**El archivo está ordenado cronológicamente.** No trae columna de fecha, pero el orden es
verificable: los bloques de `month` son contiguos y `nr.employed` decrece de forma monótona
(5191 → 4963.6). Este hecho es la base del protocolo de evaluación temporal.

### Variables usadas por el modelo (20)

| variable | tipo | dominio |
|---|---|---|
| `age` | entero | 17–98 |
| `job` | categórica | 11 niveles + `unknown` |
| `marital` | categórica | divorced, married, single + `unknown` |
| `education` | categórica | 7 niveles + `unknown` |
| `default` | categórica | no, yes + `unknown` (20.9% desconocido) |
| `housing` | categórica | no, yes + `unknown` |
| `loan` | categórica | no, yes + `unknown` |
| `contact` | categórica | cellular, telephone |
| `month` | categórica | 10 niveles (sin ene ni feb) |
| `emp.var.rate` | real | −3.4 a 1.4 (trimestral) |
| `cons.price.idx` | real | 92.201 a 94.767 (mensual) |
| `cons.conf.idx` | real | −50.8 a −26.9 (mensual) |
| `euribor3m` | real | 0.634 a 5.045 (diaria) |
| `nr.employed` | real | 4963.6 a 5228.1 (trimestral) |
| `day_of_week` | categórica | mon–fri |
| `campaign` | entero | contactos en esta campaña |
| `previous` | entero | contactos en campañas previas |
| `poutcome` | categórica | failure, nonexistent, success |
| `pdays_since_contact` | real, nulable | días desde el contacto previo |
| `was_contacted_before` | binaria | derivada del centinela `pdays=999` |

El contrato de servicio completo, con los niveles permitidos y cuáles vio el encoder
durante el entrenamiento, está en [`service/contract.json`](service/contract.json).

### Variables excluidas deliberadamente

| variable | por qué se excluye |
|---|---|
| `duration` | **Fuga.** Solo se conoce después de terminar la llamada; si dura 0 segundos, `y="no"` por construcción. No puede usarse para decidir a quién llamar. Se excluye en todos los regímenes. |

Los cinco indicadores macroeconómicos **sí** se usan (régimen `full`). Codifican el
calendario, lo que bajo split aleatorio aporta desempeño y bajo split temporal obliga a
extrapolar fuera del rango visto; el régimen `nomacro` que los excluye está entrenado y
reportado como contraste.

### Codificación de faltantes

El archivo **no tiene celdas vacías**: los faltantes vienen como la cadena `"unknown"`, y
`pdays=999` es un centinela de "nunca contactado". `src/data.py` traduce ambos a `NaN`
reales y, en el caso de `pdays`, a un par explícito (bandera + valor nulable). La API recibe
`null`, no `"unknown"`.

## Transformaciones antes del entrenamiento

1. `"unknown"` → `NaN`; `pdays=999` → `was_contacted_before=0`, `pdays_since_contact=NaN`
2. Eliminación de `duration`
3. **Deduplicación posterior al paso 2**: 1 784 duplicados (237 grupos con etiquetas
   discordantes). El orden importa — deduplicar antes de eliminar `duration` encuentra
   solo 12. Ver D8 en la bitácora.
4. Resultado: **39 404 filas**

## Particiones

Protocolo de selección: split **aleatorio estratificado** 60/20/20, como en los notebooks
del curso.

| partición | filas | prevalencia de `y="yes"` |
|---|---|---|
| entrenamiento | 23 642 | 11.67% |
| validación | 7 881 | 11.67% |
| test reservado | 7 881 | 11.66% |
| **total** | **39 404** | **11.67%** |

La estratificación mantiene la prevalencia constante en las tres particiones, que es la
condición bajo la cual F1 al umbral 0.5 es comparable entre ellas.

### Contraste temporal (reportado, no usado para seleccionar)

El mismo código corre con `--split temporal`, cortando por posición en las mismas
proporciones 60/20/20. Ahí las prevalencias se separan: 5.0% / 11.4% / 31.9%. No es un
error de muestreo, es el fenómeno que el archivo contiene — la tasa de contratación sube
del 2.77% en el primer decil cronológico al 45.93% en el último, mientras el euríbor cae de
4.86 a 0.80.

Ese contraste es la razón por la que el desempeño bajo split aleatorio (lift de AP 4.15×)
no debe leerse como una estimación de lo que el modelo haría prediciendo un período futuro
(entre 0.80× y 1.80× según el algoritmo). Ambos conjuntos de runs están en
`artifacts/comparison_all_runs.csv`.

## Limitaciones conocidas

- **Antigüedad.** Los datos tienen más de 15 años.
- **Un solo banco, un solo país.** No hay base para asumir transferencia.
- **Ruido irreducible.** 237 grupos de clientes con variables observables idénticas y
  respuestas distintas acotan la precisión alcanzable.
- **Sin identificador de cliente.** No se puede saber si una persona aparece varias veces,
  así que no se puede descartar fuga por repetición entre particiones más allá de la
  deduplicación exacta.

## Privacidad

El dataset es público y anonimizado: no contiene nombres, identificadores ni datos de
contacto. El servicio de inferencia no persiste las entradas que recibe.
