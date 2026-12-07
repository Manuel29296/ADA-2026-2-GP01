# Proyecto Oráculo · Grupo G01

**Análisis y Diseño de Algoritmos · Ingeniería de Sistemas y Computación · Universidad de Caldas · 2026-2**

| | |
|---|---|
| Integrante | Juan Manuel Carmona Villegas |
| Grupo / subproyecto | G01 · Proyecto Oráculo (búsqueda de configuración de prompt) |
| Entrega | **Entrega final**: algoritmos 1, 2 y 4 con una variante cada uno (el algoritmo 3 es el de la primera entrega) |
| Versión entregada | rama `main` |
| Repositorio base | Fork de [JuManoel/ADA-2026-2-GP01](https://github.com/JuManoel/ADA-2026-2-GP01) |

## El problema

Elegir un índice (0–7) para cada una de las cinco ranuras del prompt (`rol`, `estrategia`, `formato`, `estilo`, `cierre`) y una temperatura (0.0, 0.3 o 0.7), para que el modelo Qwen3-1.7B cumpla el mayor número posible de restricciones verificables. Hay 8⁵ × 3 = 98 304 configuraciones y cada consulta (una configuración sobre una instancia) cuesta entre 0,5 y 2 s de GPU T4, así que el costo que importa es el **número de consultas**, limitado por un presupuesto B.

## Algoritmos y resultados

| # | Algoritmo + variante | Entrega | Validación (87 inst.) | Consultas |
|---|---|---|---|---|
| 1 | Backtracking con poda + recocido simulado | `entregas/entrega_backtracking.json` | **21,8 %** | 2 700 |
| 2 | Successive Halving + temperatura | `entregas/entrega_successive_halving.json` | 16,1 % | 3 236 (B = 3 300) |
| 3 | Búsqueda por coordenadas (primera entrega) | `entrega.json` | 21,8 % | 12 400 |
| 4 | Reparto adaptativo UCB1 (comparado con uniforme) | `entregas/entrega_ucb1.json` | 16,1 % | 3 348 (B = 3 360) |

Línea base sin instrucciones: 17,2 % en validación. **Robustez frente a la semilla (Sesión 4):** la configuración con T = 0.7 elegida por los algoritmos 2 y 4 se validó con 5 semillas y dio 16,1 % ± 1,8 (mín. 13,8 %, máx. 18,4 %), siempre por debajo del 21,8 % de la configuración con T = 0.0 del backtracking (`resultados_gpu/robustez_semillas.json`). La configuración más confiable del proyecto es la de temperatura 0.0.

El detalle de cada corrida (consultas, tiempo de GPU G(N), tiempo del algoritmo, historial) está en `resultados_gpu/`. La validación experimental de las funciones de eficiencia, con el oráculo sintético, está en `experimentos_G01.ipynb`, `figuras/` y `resultados_experimentos/`.

La nota de cada configuración la da la profesora con `evaluacion_G01.ipynb` sobre su conjunto de prueba privado.

## Archivos

| Archivo | Qué es |
|---|---|
| `algoritmos.py` | Los algoritmos: `backtracking`, `recocido`, `successive_halving`, `coordenadas`, `reparto_uniforme`, `ucb1` |
| `presupuesto.py` | `Contador` con corte duro por B y separación del tiempo de GPU; `AdaptadorOraculo` para el oráculo real |
| `oraculo_sintetico.py` | Oráculo en CPU con óptimo conocido, para medir tiempos con tamaños crecientes |
| `algoritmos_gpu_G01.ipynb` | **Corridas en GPU** de los algoritmos 1, 2 y 4, y la Sesión 4 de robustez frente a la semilla (con sus salidas) |
| `experimentos_G01.ipynb` | **Validación experimental**: consultas y tiempos medidos contra la T(n) teórica (CPU) |
| `evaluacion_G01.ipynb` | **Notebook de evaluación**: evalúa las 4 entregas sobre los datos de prueba, sin editar nada |
| `busqueda_G01.ipynb` | Algoritmo 3 (primera entrega) |
| `entrega.json`, `entregas/` | Una configuración por algoritmo |
| `resultados_gpu/` | Resultado de cada corrida en GPU (incluido el reparto uniforme de comparación) |
| `figuras/`, `resultados_experimentos/` | Gráficas y tablas de los experimentos |
| `registro_busqueda.csv` | Bitácora del algoritmo 3 |
| `utilidades.py` | Validación de las entregas y lectura de datos de prueba |
| `controles_G01.ipynb` | Los mismos controles en **Colab, sin GPU** (CPU basta), con celda para el cambio pedido y descarga del historial |
| `controles_G01.py` | **Casos de control** de la segunda entrega por línea de comandos, con historial en `resultados_controles/` |
| `tests/` | 40 pruebas sin GPU |
| `docs/MANUAL_TECNICO.md` | Manual técnico |
| `docs/` | Informes de la primera entrega y de la entrega final (`Informe_Final_G01.pdf`) |
| `oraculo.py`, `ayudas.py`, `datos_visibles.json`, `proyecto_oraculo.ipynb` | Archivos del curso, sin modificar |

## Casos de control (sin GPU, semilla fija)

`controles_G01.py` corre cada control con el oráculo sintético y guarda en `resultados_controles/` un `.json` (parámetros, resultado, tiempos y traza) y un `.log` (el historial que sale en pantalla). Solo necesita `numpy` (`pip install numpy`). En Colab: abrir `controles_G01.ipynb` con entorno CPU y *Ejecutar todo*.

| Variante | Comando | Resultado esperado | Tiempo aprox. |
|---|---|---|---|
| Successive Halving, 32 768 configuraciones (T = 0.0) | `python controles_G01.py sh --temperaturas 0.0` | **280 376** consultas (Σ\|Cᵣ\|·nᵣ), 15 rondas | 1 s |
| Successive Halving + temperatura, 98 304 configuraciones | `python controles_G01.py sh --temperaturas 0.0 0.3 0.7` | **841 428** consultas, 16 rondas | 5 s |
| Los dos anteriores | `python controles_G01.py sh` | 280 376 y 841 428 | 6 s |
| Backtracking + recocido simulado | `python controles_G01.py recocido` | BT+RC = óptimo en 10/10 semillas; hojas medias 5,4 → 2,9 | 6 s |
| Uniforme vs. UCB1 (5 valores de B, 100 repeticiones) | `python controles_G01.py ucb1` | UCB1 con menor arrepentimiento medio en todos los B | 50 s |
| Todo | `python controles_G01.py todos` | lo anterior | 1 min |

Successive Halving se queda con la mejor mitad con piso, `max(1, ⌊|Cᵣ|/2⌋)`, como en la guía (`--redondeo techo` usa ⌈|Cᵣ|/2⌉, el redondeo de la corrida en GPU). El programa reporta las dos cuentas: Σ|Cᵣ|·nᵣ (la de la guía) y las consultas que de verdad se pagan con el caché, Σ|Cᵣ|·(nᵣ − nᵣ₋₁).

**Cambiar parámetros** (no hace falta editar el código): `--n0`, `--n`, `--m`, `--k`, `--semilla`, `--temperaturas`, `--redondeo`, `--B`, `--iteraciones`, `--tau0`, `--alfa`, `--K`, `--c`, `--lote`, `--brazos-por-paso`, `--repeticiones`. También se pueden pasar en un JSON: `python controles_G01.py sh --parametros datos.json`. `python controles_G01.py -h` muestra la ayuda.

## Cómo ejecutar

**Evaluación** (Colab, GPU T4): abrir `evaluacion_G01.ipynb` y usar *Ejecutar todo* (dos veces la primera vez, porque se reinicia solo tras instalar). Toma los datos de prueba de `/content` o pide subirlos; sin datos, corre en modo demostración con las 87 instancias de validación.

**Algoritmos en GPU** (Colab, GPU T4): ver la sección 4.1 del manual técnico. Requiere en Drive la carpeta `ADA_G01` con `algoritmos.py` y `presupuesto.py`. Cada algoritmo es una sesión independiente; el caché en Drive evita repetir consultas.

**Experimentos** (cualquier computador, sin GPU, unos 2 minutos):

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute experimentos_G01.ipynb
```

**Pruebas** (sin GPU):

```bash
python -m pytest -q tests
```

Resultado esperado: `40 passed`.

## Versiones

Python 3.12 (Colab) · modelo `Qwen/Qwen3-1.7B` (alias `qwen17b`) · semilla 1 · GPU NVIDIA T4.
