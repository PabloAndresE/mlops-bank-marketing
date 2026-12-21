# Prueba de carga

Objetivo: `https://bank-marketing-api-fvzmlob4zq-uc.a.run.app`

- Arranque en frío: **246.0 ms** (primera petición, excluida de las medias)
- Peticiones por nivel: 60
- Errores totales: **0**
- Respuestas incorrectas: **0** (cada respuesta se compara con el control score del manifiesto)

| concurrencia | throughput (rps) | p50 (ms) | p95 (ms) | máx (ms) | errores |
|---|---|---|---|---|---|
| 1 | 4.83 | 202.2 | 239.4 | 271.5 | 0 |
| 2 | 3.95 | 202.2 | 239.9 | 15174.3 | 0 |
| 4 | 5.53 | 714.0 | 948.7 | 960.0 | 0 |
| 8 | 12.91 | 765.0 | 865.9 | 868.9 | 0 |

## Lectura

El throughput máximo medido es **12.91 rps** con concurrencia 8.

El servicio es CPU-bound: la inferencia sobre un RandomForest de 400 árboles no libera el GIL de forma útil, así que subir la concurrencia por encima del número de workers de uvicorn aumenta la latencia sin aumentar el throughput. Escalar significa más instancias o más workers, no más conexiones simultáneas.

La columna de respuestas incorrectas es la que importa para confiar en el resto: si fuera distinta de cero, el servicio estaría degradando a respuestas erróneas bajo carga, cosa que un gráfico de throughput no mostraría.

_Generado por `scripts/load_test.py` el 2026-12-20 20:06:16 UTC._
