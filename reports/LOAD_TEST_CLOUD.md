# Prueba de carga

Objetivo: `https://bank-marketing-api-fvzmlob4zq-uc.a.run.app`

- Arranque en frío: **252.1 ms** (primera petición, excluida de las medias)
- Peticiones por nivel: 60
- Errores totales: **0**
- Respuestas incorrectas: **0** (cada respuesta se compara con el control score del manifiesto)

| concurrencia | throughput (rps) | p50 (ms) | p95 (ms) | máx (ms) | errores |
|---|---|---|---|---|---|
| 1 | 3.53 | 285.2 | 317.9 | 341.7 | 0 |
| 2 | 5.08 | 387.6 | 465.7 | 487.6 | 0 |
| 4 | 7.39 | 489.4 | 806.9 | 1102.2 | 0 |
| 8 | 8.67 | 1060.6 | 1488.8 | 1559.0 | 0 |

## Lectura

El throughput máximo medido es **8.67 rps** con concurrencia 8.

El servicio es CPU-bound: la inferencia sobre un RandomForest de 400 árboles no libera el GIL de forma útil, así que subir la concurrencia por encima del número de workers de uvicorn aumenta la latencia sin aumentar el throughput. Escalar significa más instancias o más workers, no más conexiones simultáneas.

La columna de respuestas incorrectas es la que importa para confiar en el resto: si fuera distinta de cero, el servicio estaría degradando a respuestas erróneas bajo carga, cosa que un gráfico de throughput no mostraría.

_Generado por `scripts/load_test.py` el 2026-12-21 00:19:33 UTC._
