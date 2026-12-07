# Manual técnico · Proyecto Oráculo · Grupo G01

Juan Manuel Carmona Villegas · Análisis y Diseño de Algoritmos · Universidad de Caldas · 2026-2

Versión de la **entrega final**: algoritmo 3 (búsqueda por coordenadas, primera entrega) más los algoritmos 1, 2 y 4, cada uno con una variante.

## 1. Entorno

| Elemento | Valor |
|---|---|
| GPU (oráculo real) | Google Colab con NVIDIA T4 (16 GB) |
| Lenguaje | Python 3.12 en Colab; Python ≥ 3.10 para las partes sin GPU |
| Modelo | `Qwen/Qwen3-1.7B` en fp16 (alias `qwen17b`), modo pensamiento apagado |
| Dependencias GPU | transformers, accelerate, bitsandbytes, nltk, spacy, emoji, langdetect, immutabledict; verificadores de `allenai/open-instruct` (e IFBench al evaluar) |
| Dependencias CPU | numpy, pandas, matplotlib, pytest (experimentos y pruebas) |
| Lista completa | `requirements.txt` |

## 2. Arquitectura

```
ADA-2026-2-GP01/
├── algoritmos.py              Los 4 algoritmos + variantes (código propio)
├── presupuesto.py             Contador con corte duro por B; adaptador al oráculo real
├── oraculo_sintetico.py       Oráculo en CPU para los experimentos de tiempo
├── utilidades.py              Validación de entrega.json y lectura de instancias
├── algoritmos_gpu_G01.ipynb   Corre los algoritmos 1, 2 y 4 con el oráculo real (GPU)
├── experimentos_G01.ipynb     Validación experimental de T(n) (CPU)
├── evaluacion_G01.ipynb       Evalúa todas las entregas sobre datos de prueba
├── busqueda_G01.ipynb         Algoritmo 3 (primera entrega)
├── entrega.json               Configuración del algoritmo 3 (primera entrega)
├── entregas/                  Un JSON por algoritmo de la entrega final
│   ├── entrega_backtracking.json
│   ├── entrega_successive_halving.json
│   └── entrega_ucb1.json
├── resultados_gpu/            Detalle de cada corrida en GPU (+ el reparto uniforme)
├── resultados_experimentos/   Tablas CSV de los experimentos
├── figuras/                   Gráficas de los experimentos
├── registro_busqueda.csv      Bitácora del algoritmo 3
├── tests/                     Pruebas sin GPU (test_utilidades.py, test_algoritmos.py)
├── oraculo.py, ayudas.py, datos_visibles.json, proyecto_oraculo.ipynb   (curso, sin modificar)
└── docs/                      Manual técnico e informes
```

| Módulo | Responsabilidad |
|---|---|
| `presupuesto.py` | `Contador`: envuelve cualquier evaluador, cuenta consultas (pares configuración-instancia nuevos), **lanza `PresupuestoAgotado` antes de gastar** si la petición no cabe en B, mide aparte el tiempo dentro del evaluador (G(N)) y permite restringir el espacio a un subespacio. `AdaptadorOraculo`: convierte el `Oraculo` del curso al formato 0/1 por instancia y genera en lotes llenos varias configuraciones a la vez (`exitos_lote`), usando el mismo caché del curso |
| `algoritmos.py` | `backtracking`, `recocido`, `successive_halving` (+ `costo_sh`), `coordenadas`, `reparto_uniforme`, `ucb1`, `espacio`, `precision_real` |
| `oraculo_sintetico.py` | Generador reproducible de instancias con la misma estructura de la reducción: familias de reglas, opciones que las cubren, conflictos entre ranuras y ruido por temperatura. Ofrece `cota_superior` para la poda estructural |
| `oraculo.py` (curso) | Arma el prompt, genera, verifica y guarda en caché. No se modifica |

**Interfaz común.** Todo evaluador expone `ranuras`, `opciones`, `temperaturas`, `instancias` y `exitos(config, instancias) → [0/1, …]`. Por eso los mismos algoritmos corren sin cambios sobre el oráculo sintético (CPU) y sobre el real (GPU).

## 3. Algoritmos

Notación: k ranuras, kᵢ opciones en la ranura i, |T| temperaturas, |C| = ∏kᵢ·|T| configuraciones, n instancias, B presupuesto de consultas. Las deducciones completas están en el informe.

| # | Algoritmo + variante | Idea | Consultas (costo en GPU) | Tiempo del algoritmo |
|---|---|---|---|---|
| 1 | Backtracking con poda + **recocido simulado** | Árbol de decisiones ranura por ranura. Poda estructural en nodos internos (solo sintético) y poda por instancias en las hojas: si una hoja lleva *a* aciertos y le faltan *r* instancias y a + r ≤ mejor, se abandona. El recocido da el incumbente inicial | Peor caso \|C\|·n | O(\|C\|·n) peor caso |
| 2 | Successive Halving + **temperatura** | Rondas: evaluar los sobrevivientes con nᵣ = min(n₀·2ʳ, n) instancias y pasar la mejor mitad (techo). Con 3 temperaturas el espacio se triplica | Σᵣ \|Cᵣ\|·(nᵣ − nᵣ₋₁) ≤ \|C\|·n₀·⌈log₂\|C\|⌉ | O(\|C\| log \|C\|) |
| 3 | Búsqueda por coordenadas | Cambiar una ranura a la vez y quedarse con la mejor; para en un óptimo local | ≤ I·Σkᵢ·n | O(I·Σkᵢ·n) |
| 4 | Reparto uniforme vs. **UCB1** | Uniforme: m = ⌊B/\|C\|⌋ instancias a cada candidato. UCB1: índice media + √(2 ln t / nⱼ); versión por lotes con 16 brazos por paso | Ambos ≤ B | Uniforme O(B); UCB1 O(B·K/b) |

**Corte por B.** Los algoritmos 2 y 4 y el recocido reciben un `Contador(…, B=…)`. Si la siguiente petición no cabe, se detienen sin gastar nada, devuelven lo mejor que tenían y marcan `agotado=True`. Esto corrige la observación de la primera entrega: antes solo se registraba el gasto.

## 4. Uso

### 4.1 Algoritmos con el oráculo real (`algoritmos_gpu_G01.ipynb`, GPU)

Requisitos en Google Drive: carpeta `ADA_G01` con `algoritmos.py` y `presupuesto.py`; el caché `oraculo_cache.json` en la raíz de "Mi unidad" (opcionalmente un segundo caché `oraculo_cache_2.json`, que se fusiona una sola vez).

1. Abrir en Colab con GPU T4. Celda 1 (instalación) y *Reiniciar sesión*.
2. Celda 2 (modelo) y las dos celdas de la sección 3 (Drive, oráculo, subespacios y función `guardar`).
3. Correr **una** sesión por vez; cada una es independiente:

| Sesión | Algoritmo | Espacio | B | Salida en `ADA_G01/resultados/` |
|---|---|---|---|---|
| 1 | Successive Halving + temperatura | 140 configuraciones sobrevivientes del cribado × 3 temperaturas = 420 | 3 300 | `entrega_successive_halving.json`, `resultado_successive_halving.json` |
| 2 | Uniforme y UCB1 | las mismas 420 | 3 360 cada uno | `entrega_uniforme.json`, `entrega_ucb1.json` y sus `resultado_*.json` |
| 3 | Recocido + backtracking | espacio podado de la primera entrega: 27 configuraciones, T = 0 | sin límite (exacto) | `entrega_backtracking.json`, `resultado_backtracking.json` |
| 4 | Robustez frente a la semilla | la configuración con T = 0.7 de los algoritmos 2 y 4 con semillas 1–5, la misma con T = 0.0 y la del backtracking | 435 consultas de validación | `robustez_semillas.json` |

Si Colab se desconecta, se repiten los pasos 1–2 y la sesión: lo ya generado sale del caché.

**Formato de `resultado_*.json`:** `config`, `precision_busqueda`, `precision_validacion` (con `oraculo.validar`, 87 instancias no usadas para elegir), `B`, `consultas`, `generadas_gpu` (las que no estaban en caché), `segundos_gpu` (G(N)), `segundos_algoritmo`, `agotado`, `historial` (cada consulta nueva con su precisión y tiempo) y campos propios (`rondas`, `nodos`, `hojas`, `podas`, `abandonos`, `m`, `tiros`, `medias`, `recocido`, `teoria`).

### 4.2 Experimentos (`experimentos_G01.ipynb`, CPU)

*Ejecutar todo* con `oraculo_sintetico.py`, `presupuesto.py` y `algoritmos.py` en la misma carpeta (unos 2 minutos). Genera `figuras/*.png` y `resultados_experimentos/*.csv`. Columnas principales: `C` (\|C\|), `n`, `consultas`, `seg_total`, `seg_evaluador`, `seg_algoritmo`, y según el experimento `nodos`, `hojas`, `teoria_con_reuso`, `precision_real`, `optimo`, `brecha`, `arrep_uniforme`, `arrep_ucb1`.

### 4.3 Evaluación (`evaluacion_G01.ipynb`, GPU)

1. Abrir en Colab con GPU T4 y *Ejecutar todo* (la primera vez se reinicia solo; repetir *Ejecutar todo*).
2. Datos de prueba: un `.json`/`.jsonl` en `/content`, o subirlo cuando se pida; sin datos, modo demostración con las 87 de validación.
3. Opcional: verificadores adicionales como archivos `.py` con `INSTRUCTION_DICT` en `/content/verificadores/`.

Evalúa `entrega.json` y los tres archivos de `entregas/` (las configuraciones repetidas salen del caché). Las instancias sin verificador **no se descartan**: se generan sus respuestas y se guardan para calificarlas aparte. Salidas: `resultados_evaluacion_G01.json` (precisión sobre calificables y sobre el archivo completo, por algoritmo) y `resultados_evaluacion_G01.csv` (una fila por algoritmo e instancia: acierto, primera restricción violada, o la respuesta si no hay verificador).

### 4.4 Casos de control (`controles_G01.py`, CPU)

`python controles_G01.py {sh|recocido|ucb1|todos} [opciones]`. Los comandos y resultados esperados están en el README. Salidas en `resultados_controles/`: `<caso>_<fecha>.json` (llaves `caso`, `parametros`, `corridas`; en `ucb1` también `resumen`) y `<caso>_<fecha>.log`. En `sh`, cada corrida trae `rondas` (por ronda: `candidatos`, `n_r`, `pasan`, `mejor_ronda`, `consultas_ronda`), `consultas_sin_reuso`, `consultas`, `teoria` y tiempos. `successive_halving` acepta `redondeo="piso"|"techo"` y `ucb1` acepta la constante de exploración `c`.

### 4.5 Pruebas (sin GPU)

```bash
pip install -r requirements.txt   # o solo: pip install pytest numpy
python -m pytest -q tests
```

40 pruebas: formato de las entregas, corte por B sin gasto de más, caché sin cobro doble, exactitud del backtracking frente a fuerza bruta (con y sin cota estructural), costo de Successive Halving igual a la fórmula, respeto de B en uniforme y UCB1, equivalencia entre la evaluación por lotes y la individual, y los controles de la guía (280 376 y 841 428 consultas).

## 5. Resultados de la ejecución entregada (GPU T4)

| Algoritmo | Configuración (rol, estr., formato, estilo, cierre, T) | Búsqueda | Validación | Consultas | Nuevas en GPU | G(N) | Algoritmo |
|---|---|---|---|---|---|---|---|
| 1 · Backtracking + recocido | 3, 2, 0, 2, 3, 0.0 | 17,0 % (100 inst.) | **21,8 %** | 2 700 | 1 337 | 49,1 min | 0,01 s |
| 2 · Successive Halving + T | 0, 2, 0, 6, 3, 0.7 | 19,0 % (100 inst.) | 16,1 % | 3 236 | 2 858 | 72,1 min | 0,03 s |
| 4 · Uniforme (comparación) | 0, 2, 0, 6, 3, 0.7 | 25,0 % (8 inst.) | 16,1 % | 3 360 | 1 586 | 36,7 min | 0,01 s |
| 4 · UCB1 | 0, 2, 0, 6, 3, 0.7 | 27,3 % (11 inst.) | 16,1 % | 3 348 | 1 737 | 13,7 min | 0,53 s |
| 3 · Coordenadas (1.ª entrega) | 3, 2, 0, 3, 3, 0.0 | 18,0 % (100 inst.) | 21,8 % | 12 400 | — | ≈ 6,6 h (124 × 3,2 min) | — |

Línea base sin instrucciones: 16 % en búsqueda y 17,2 % en validación.

## 6. Limitaciones

- **El exacto solo es viable en un subespacio.** El espacio completo (32 768 configuraciones a T = 0) costaría 3,3 millones de consultas, unos 57 días de GPU a 1,5 s cada una. Por eso el backtracking se corrió sobre las 27 configuraciones del espacio podado: es exacto **respecto a ese subespacio y a las 100 instancias de búsqueda**, no respecto al espacio completo.
- **Sin cota estructural en la GPU.** El oráculo real es una caja negra, así que la poda estructural solo existe en el oráculo sintético. En la GPU queda la poda por instancias, que con precisiones de alrededor del 17 % no puede activarse: con bloques de 25, el último punto de control deja 25 instancias por evaluar, y a + 25 ≤ 17 es imposible. En la corrida hubo 0 podas y 0 abandonos (27 hojas, 2 700 consultas = \|C\|·n).
- **Ruido y maldición del ganador.** Con 100 instancias el error típico es de unos 4 puntos, y con 87 de unos 4,4. Elegir el máximo entre muchas estimaciones ruidosas sobreestima al ganador: la configuración elegida por los algoritmos 2 y 4 bajó de 19–27 % en búsqueda a 16,1 % en validación.
- **Pocas instancias por candidato en el algoritmo 4.** Con m = 8, la precisión del reparto uniforme solo toma 9 valores posibles y hay muchos empates, que se rompen por el orden de los candidatos.
- **UCB1 necesita B ≫ \|C\| para aprovechar su ventaja.** En la GPU, con B/\|C\| = 8, cada brazo recibió entre 7 y 11 instancias: el término de exploración √(2 ln t / nⱼ) ≈ 1,4 domina sobre diferencias de medias de unos 0,2, así que UCB1 se comporta casi como el reparto uniforme. En el experimento sintético la ventaja de UCB1 aparece con B/\|C\| = 32 (arrepentimiento 0,5 contra 5,3 puntos).
- **Temperatura > 0 es aleatoria.** Durante la búsqueda, las configuraciones con T = 0,3 o 0,7 se evaluaron con una sola semilla (1). Para medir ese efecto, la Sesión 4 validó la configuración ganadora con T = 0.7 con las semillas 1 a 5: 16,1 % ± 1,8 (mín. 13,8 %, máx. 18,4 %), siempre por debajo del 21,8 % de la configuración del backtracking con T = 0.0. La misma configuración con T = 0.0 dio 17,2 %, igual a la línea base: su ventaja en búsqueda fue sesgo de selección.
- **Tiempo de GPU no comparable entre algoritmos.** G(N) depende del tamaño de los lotes: UCB1 manda 16 configuraciones por llamada (0,47 s por consulta), mientras el backtracking evalúa una configuración por bloque (2,2 s por consulta). El costo comparable es el número de consultas.
- **Dependencia del modelo.** Las configuraciones se buscaron con `qwen17b`; con otro modelo pueden rendir distinto.
