# Prueba de carga

Objetivo: `http://localhost:8013`

- Arranque en frío: **107.2 ms** (primera petición, excluida de las medias)
- Peticiones por nivel: 120
- Errores totales: **0**
- Respuestas incorrectas: **0** (cada respuesta se compara con el control score del manifiesto)

| concurrencia | throughput (rps) | p50 (ms) | p95 (ms) | máx (ms) | errores |
|---|---|---|---|---|---|
| 1 | 20.1 | 50.9 | 63.5 | 70.4 | 0 |
| 2 | 28.46 | 66.9 | 98.4 | 106.8 | 0 |
| 4 | 29.84 | 129.0 | 174.8 | 189.6 | 0 |
| 8 | 29.04 | 270.8 | 318.8 | 380.7 | 0 |

## Lectura

El throughput máximo medido es **29.84 rps** con concurrencia 4.

El servicio es CPU-bound: la inferencia sobre un RandomForest de 400 árboles no libera el GIL de forma útil, así que subir la concurrencia por encima del número de workers de uvicorn aumenta la latencia sin aumentar el throughput. Escalar significa más instancias o más workers, no más conexiones simultáneas.

La columna de respuestas incorrectas es la que importa para confiar en el resto: si fuera distinta de cero, el servicio estaría degradando a respuestas erróneas bajo carga, cosa que un gráfico de throughput no mostraría.

_Generado por `scripts/load_test.py` el 2026-12-19 08:59:58 -05._
