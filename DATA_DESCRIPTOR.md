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

### Variables usadas por el modelo (15)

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
| `duration` | **Fuga.** Solo se conoce después de terminar la llamada; si dura 0 segundos, `y="no"` por construcción. No puede usarse para decidir a quién llamar. |
| `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` | Codifican el calendario. Bajo split temporal obligan a extrapolar fuera del rango visto; medido en D3 de la bitácora. |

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

Split **temporal** (respeta el orden del archivo), 70/15/15:

| partición | filas | prevalencia de `y="yes"` |
|---|---|---|
| entrenamiento | 27 582 | 5.8% |
| validación | 5 911 | 11.2% |
| test reservado | 5 911 | 39.5% |
| **total** | **39 404** | **11.67%** |

La disparidad de prevalencias no es un error de muestreo: es el fenómeno que el trabajo
estudia. La tasa de contratación sube del 2.77% en el primer decil cronológico al 45.93% en
el último, mientras el euríbor cae de 4.86 a 0.80.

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
