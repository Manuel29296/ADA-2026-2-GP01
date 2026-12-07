"""algoritmos.py — Grupo G01 · Proyecto Oráculo (segunda entrega).

Algoritmos de búsqueda de configuración. Todos reciben un `Contador`
(presupuesto.py), que corta en seco al llegar a B consultas; si eso pasa,
el algoritmo devuelve lo mejor que tenía y marca `agotado=True`.

  Algoritmo 1  backtracking ........ exacto, poda por cota superior
     + Variante 3  recocido ........ recocido simulado; su resultado sirve de
                                     incumbente inicial para el backtracking
  Algoritmo 2  successive_halving .. divide y vencerás por rondas
     + Variante 1  temperatura ..... el espacio incluye 3 temperaturas
  Algoritmo 3  coordenadas ......... búsqueda local (primera entrega)
  Algoritmo 4  reparto_uniforme .... mismo m para todas las configuraciones
     + Variante 2  ucb1 ............ reparto adaptativo por bandidos

Cada función devuelve un diccionario con: `config` (la elegida),
`precision` (estimada con lo que el algoritmo midió), `consultas`,
`segundos`, `agotado` y datos propios del algoritmo.
"""

import itertools
import math
import random
import time

import numpy as np

from presupuesto import PresupuestoAgotado, id_config


# ──────────────────────────────────────────────────────────────────────────
#  Utilidades comunes
# ──────────────────────────────────────────────────────────────────────────

def espacio(cont, temperaturas=None):
    """Todas las configuraciones completas: prod(k_i) · |T|."""
    temps = cont.temperaturas if temperaturas is None else temperaturas
    listas = [cont.opciones[r] for r in cont.ranuras]
    return [dict(zip(cont.ranuras, combo), temperatura=t)
            for *combo, t in itertools.product(*listas, temps)]


def orden_fijo(instancias, semilla=0):
    """Copia barajada con semilla: define qué instancias se usan primero."""
    orden = list(instancias)
    random.Random(semilla).shuffle(orden)
    return orden


def _resultado(cont, t0, config, precision, agotado, **extra):
    """Empaqueta la salida. Separa tiempo de evaluador (GPU, G(N)) y de algoritmo."""
    total = time.perf_counter() - t0
    gpu = cont.segundos_evaluador - cont._t_eval0
    return {"config": config, "precision": precision, "consultas": cont.gastado,
            "segundos": total, "segundos_evaluador": gpu,
            "segundos_algoritmo": total - gpu, "agotado": agotado, **extra}


def _inicio(cont):
    """Marca el inicio de un algoritmo (para medir sus tiempos)."""
    cont._t_eval0 = cont.segundos_evaluador
    return time.perf_counter()


# ──────────────────────────────────────────────────────────────────────────
#  Algoritmo 1 · Backtracking con poda por cota superior (exacto)
# ──────────────────────────────────────────────────────────────────────────

def backtracking(cont, incumbente=None, temperatura=0.0, podar=True, bloque=20):
    """Recorre el árbol de decisiones ranura por ranura.

    En cada nodo calcula una cota superior optimista del número de
    instancias que aún podrían cumplirse. Si la cota no SUPERA al mejor
    encontrado, la rama se poda (no puede mejorarlo).

    Dos podas:
      * Poda ESTRUCTURAL en nodos internos (solo si el evaluador ofrece
        `cota_superior`, es decir, el oráculo sintético; no gasta consultas).
      * Poda POR INSTANCIAS en las hojas (vale para cualquier oráculo, también
        el real): la hoja se evalúa en bloques; si lleva `a` aciertos y le
        faltan `r` instancias, a lo sumo llegará a a + r. Si a + r no supera
        al mejor, se abandona sin gastar el resto.
    Solo las HOJAS gastan consultas: a lo sumo n cada una.

    incumbente: (config, aciertos) inicial, p. ej. el de `recocido`. Con un
    incumbente bueno desde el principio, la poda corta más (Variante 3).
    podar=False: recorre el árbol completo (peor caso, |C| hojas). Sirve para
    medir la T(|C|, n) sin poda y compararla con la versión con poda.
    """
    ev = cont.ev
    estructural = podar and hasattr(ev, "cota_superior")
    t0 = _inicio(cont)
    inst = cont.instancias
    ranuras = cont.ranuras
    mejor = {"config": None, "aciertos": -1}
    if incumbente is not None:
        mejor["config"], mejor["aciertos"] = dict(incumbente[0]), incumbente[1]
    stats = {"nodos": 0, "podas": 0, "hojas": 0, "abandonos": 0}

    def explorar(i, parcial):
        stats["nodos"] += 1
        if i == len(ranuras):                      # hoja: se consulta
            config = dict(parcial, temperatura=temperatura)
            stats["hojas"] += 1
            aciertos, j = 0, 0
            while j < len(inst):
                aciertos += sum(cont.exitos(config, inst[j:j + bloque]))
                j += bloque
                restantes = len(inst) - j
                if podar and j < len(inst) and aciertos + restantes <= mejor["aciertos"]:
                    stats["abandonos"] += 1           # ya no puede ganar
                    return
            if aciertos > mejor["aciertos"]:
                mejor["config"], mejor["aciertos"] = config, aciertos
            return
        r = ranuras[i]
        hijos = []
        if not estructural:
            hijos = [(math.inf, o) for o in cont.opciones[r]]
        else:
            hijos = []
            for o in cont.opciones[r]:
                parcial[r] = o
                hijos.append((ev.cota_superior(parcial, inst), o))
                del parcial[r]
            hijos.sort(key=lambda h: -h[0])        # primero las más prometedoras
        for cota, o in hijos:
            if cota <= mejor["aciertos"]:          # no puede mejorar: poda
                stats["podas"] += 1
                continue
            parcial[r] = o
            explorar(i + 1, parcial)
            del parcial[r]

    agotado = False
    try:
        explorar(0, {})
    except PresupuestoAgotado:
        agotado = True
    prec = mejor["aciertos"] / len(inst) if mejor["config"] else 0.0
    return _resultado(cont, t0, mejor["config"], prec, agotado,
                      exacto=not agotado, **stats)


# ──────────────────────────────────────────────────────────────────────────
#  Variante 3 · Recocido simulado
# ──────────────────────────────────────────────────────────────────────────

def recocido(cont, inicial=None, iteraciones=200, tau0=0.05, alfa=0.97,
             n_eval=None, semilla=0):
    """Recocido simulado sobre la tupla (ranuras + temperatura).

    Vecino: cambiar UNA dimensión a otro valor al azar.
    Acepta si mejora; si empeora en delta, acepta con prob. exp(delta/tau).
    tau se enfría geométricamente: tau_{t+1} = alfa · tau_t.
    Costo: a lo sumo (iteraciones + 1) · n_eval consultas.
    """
    t0 = _inicio(cont)
    rng = random.Random(semilla)
    inst = cont.instancias[:n_eval] if n_eval else cont.instancias
    dims = list(cont.ranuras) + (["temperatura"] if len(cont.temperaturas) > 1 else [])
    valores = {r: list(cont.opciones[r]) for r in cont.ranuras}
    valores["temperatura"] = list(cont.temperaturas)
    movibles = [d for d in dims if len(valores[d]) > 1]   # una sola opción: fija

    actual = dict(inicial) if inicial else {d: rng.choice(valores[d]) for d in dims}
    actual.setdefault("temperatura", cont.temperaturas[0])
    curva, aceptados = [], 0
    agotado = False
    try:
        p_act = cont.precision(actual, inst)
        mejor, p_mejor = dict(actual), p_act
        tau = tau0
        for _ in range(iteraciones):
            d = rng.choice(movibles)
            vecino = dict(actual)
            vecino[d] = rng.choice([v for v in valores[d] if v != actual[d]])
            p_vec = cont.precision(vecino, inst)
            delta = p_vec - p_act
            if delta >= 0 or rng.random() < math.exp(delta / tau):
                actual, p_act = vecino, p_vec
                aceptados += 1
                if p_act > p_mejor:
                    mejor, p_mejor = dict(actual), p_act
            tau *= alfa
            curva.append((cont.gastado, p_mejor))
    except PresupuestoAgotado:
        agotado = True
        if "mejor" not in locals():
            return _resultado(cont, t0, None, 0.0, True, aceptados=0, curva=curva)
    return _resultado(cont, t0, mejor, p_mejor, agotado,
                      aciertos=round(p_mejor * len(inst)),
                      aceptados=aceptados, curva=curva)


# ──────────────────────────────────────────────────────────────────────────
#  Algoritmo 2 · Successive Halving (+ Variante 1: espacio con temperatura)
# ──────────────────────────────────────────────────────────────────────────

def successive_halving(cont, candidatos=None, n0=2, semilla=0, redondeo="techo",
                       regla1=False, limite_segundos=None):
    """Ronda r: evaluar los |C_r| sobrevivientes con n_r = min(n0·2^r, n)
    instancias y quedarse con la mejor mitad. Termina con 1.

    redondeo: cuántos pasan a la siguiente ronda.
      "techo" -> ceil(|C_r|/2)          (el que se usó en la corrida en GPU)
      "piso"  -> max(1, floor(|C_r|/2)) (el de la guía de la 2.ª entrega:
                 da 280 376 con 32 768 y 841 428 con 98 304, n0=1, n=100)

    Las instancias de la ronda r incluyen las de la ronda r-1 (mismo orden
    fijo), así que con el caché solo se pagan las n_r - n_{r-1} nuevas.
    Se reportan los dos conteos:
      consultas            lo que de verdad se pagó (con caché)
      consultas_sin_reuso  sum_r |C_r|·n_r  (la fórmula de la guía)

    regla1 (sustentación individual, Regla 1): al salir de la última ronda se
    prueba cambiar el índice de UNA sola ranura de la ganadora; si la
    precisión sobre todas las instancias (las 100) sube, se acepta, y se
    sigue hasta que ningún cambio suba. Ver `_mejora_una_ranura`.
    """
    if redondeo not in ("techo", "piso"):
        raise ValueError('redondeo debe ser "techo" o "piso"')
    t0 = _inicio(cont)
    if candidatos is None:
        candidatos = espacio(cont)
    orden = orden_fijo(cont.instancias, semilla)
    n = len(orden)
    vivos = [(0.0, c) for c in candidatos]
    rondas, r, agotado = [], 0, False
    try:
        while len(vivos) > 1:
            nr = min(n0 * 2 ** r, n)
            muestra = orden[:nr]
            antes = cont.gastado
            # toda la ronda en una sola llamada (lotes llenos en la GPU)
            res = cont.exitos_lote([(c, muestra) for _, c in vivos])
            puntuados = [(sum(r) / nr, c) for r, (_, c) in zip(res, vivos)]
            # orden estable: ante empate se conserva el orden previo
            puntuados.sort(key=lambda t: -t[0])
            if redondeo == "techo":
                pasan = math.ceil(len(puntuados) / 2)
            else:
                pasan = max(1, len(puntuados) // 2)
            vivos = puntuados[:pasan]
            rondas.append({"ronda": r, "candidatos": len(puntuados), "n_r": nr,
                           "pasan": pasan, "mejor_ronda": puntuados[0][0],
                           "consultas_ronda": cont.gastado - antes})
            r += 1
    except PresupuestoAgotado:
        agotado = True
    p, mejor = max(vivos, key=lambda t: t[0])
    sin_reuso = sum(x["candidatos"] * x["n_r"] for x in rondas)
    extra = {}
    if regla1 and not agotado:
        ganadora_sh = dict(mejor)
        mejor, p, pasos, agotado = _mejora_una_ranura(cont, mejor, limite_segundos)
        extra = {"regla1": {"ganadora_sh": ganadora_sh, "termino_por_tope": agotado,
                            "precision_ganadora_sh": pasos[0]["precision"] if pasos else p,
                            "pasos": pasos}}
    return _resultado(cont, t0, mejor, p, agotado, rondas=rondas,
                      consultas_sin_reuso=sin_reuso, redondeo=redondeo, **extra)


def _mejora_una_ranura(cont, config, limite_segundos=None):
    """Regla 1: mejora local sobre la ganadora, una ranura a la vez.

    Con todas las instancias de búsqueda (las 100): para cada ranura y cada
    índice distinto del actual, se arma la vecina que cambia SOLO esa ranura.
    Si su precisión es mayor, se acepta y se vuelve a empezar desde ella.
    Termina cuando ninguna vecina sube (óptimo local), se acaba B o se pasa
    `limite_segundos` (útil con la GPU: cada vecina nueva son 100 respuestas).
    Devuelve (config, precision, pasos, agotado).
    """
    tope = None if limite_segundos is None else time.perf_counter() + limite_segundos
    actual = dict(config)
    agotado = False
    try:
        p_act = cont.precision(actual)
    except PresupuestoAgotado:
        return actual, 0.0, [], True
    pasos = [{"paso": 0, "config": dict(actual), "precision": p_act, "cambio": None}]
    mejoro = True
    try:
        while mejoro:
            mejoro = False
            for ranura in cont.ranuras:
                for valor in cont.opciones[ranura]:
                    if valor == actual[ranura]:
                        continue
                    if tope is not None and time.perf_counter() > tope:
                        raise PresupuestoAgotado("límite de tiempo")
                    vecina = dict(actual, **{ranura: valor})
                    p = cont.precision(vecina)
                    if p > p_act:
                        cambio = f"{ranura}: {actual[ranura]} -> {valor}"
                        actual, p_act, mejoro = vecina, p, True
                        pasos.append({"paso": len(pasos), "config": dict(actual),
                                      "precision": p_act, "cambio": cambio})
                        break
                if mejoro:
                    break
    except PresupuestoAgotado:
        agotado = True
    return actual, p_act, pasos, agotado


def costo_sh(C, n0, n=None, redondeo="techo"):
    """Costo teórico de Successive Halving (mismo redondeo que el algoritmo).

    sin_reuso: sum_r |C_r| · n_r            (fórmula del enunciado si n no limita)
    con_reuso: sum_r |C_r| · (n_r - n_{r-1}) (lo que de verdad se paga con caché)
    """
    sin, con, r, vivos, previo = 0, 0, 0, C, 0
    while vivos > 1:
        nr = n0 * 2 ** r if n is None else min(n0 * 2 ** r, n)
        sin += vivos * nr
        con += vivos * (nr - previo)
        pasan = math.ceil(vivos / 2) if redondeo == "techo" else max(1, vivos // 2)
        previo, vivos, r = nr, pasan, r + 1
    return {"rondas": r, "sin_reuso": sin, "con_reuso": con}


# ──────────────────────────────────────────────────────────────────────────
#  Algoritmo 3 · Búsqueda local por coordenadas (primera entrega)
# ──────────────────────────────────────────────────────────────────────────

def coordenadas(cont, inicial, max_pasadas=3, n_eval=None, regla1=False,
                limite_segundos=None):
    """Fija todas las dimensiones menos una, prueba todos sus valores y se
    queda con el mejor; pasa a la siguiente. Para cuando una pasada completa
    no cambia nada (óptimo local) o al llegar a max_pasadas.
    Costo por pasada: sum_i k_i · n_eval consultas (menos lo ya cacheado).

    regla1 (sustentación individual, Regla 1 de búsqueda local): al terminar
    cada pasada se prueba un índice nuevo en CUALQUIER ranura (no solo en la
    del turno), partiendo de la configuración con la que quedó la pasada; si
    la precisión sube, se acepta el mejor de esos cambios. Ver `_regla1_pasada`.
    limite_segundos: tope de tiempo (útil con la GPU); al pasarlo se devuelve
    lo mejor que se tenga.
    """
    t0 = _inicio(cont)
    tope = None if limite_segundos is None else time.perf_counter() + limite_segundos
    inst = cont.instancias[:n_eval] if n_eval else cont.instancias
    dims = list(cont.ranuras) + (["temperatura"] if len(cont.temperaturas) > 1 else [])
    valores = {r: list(cont.opciones[r]) for r in cont.ranuras}
    valores["temperatura"] = list(cont.temperaturas)
    actual = dict(inicial)
    actual.setdefault("temperatura", cont.temperaturas[0])
    pasadas, agotado, cambios_regla1 = 0, False, []
    try:
        p_act = cont.precision(actual, inst)
        for _ in range(max_pasadas):
            pasadas += 1
            cambio = False
            for d in dims:
                for v in valores[d]:
                    if tope is not None and time.perf_counter() > tope:
                        raise PresupuestoAgotado("límite de tiempo")
                    prueba = dict(actual, **{d: v})
                    p = cont.precision(prueba, inst)
                    if p > p_act:
                        actual, p_act, cambio = prueba, p, True
            if regla1:
                nuevo = _regla1_pasada(cont, actual, p_act, dims, valores, inst, tope)
                if nuevo is not None:
                    d, v, p = nuevo
                    cambios_regla1.append({"pasada": pasadas, "cambio": f"{d}: {actual[d]} -> {v}",
                                           "antes": p_act, "despues": p})
                    actual, p_act, cambio = dict(actual, **{d: v}), p, True
            if not cambio:
                break
    except PresupuestoAgotado:
        agotado = True
        if "p_act" not in locals():
            return _resultado(cont, t0, None, 0.0, True, pasadas=0)
    extra = {"regla1": cambios_regla1} if regla1 else {}
    return _resultado(cont, t0, actual, p_act, agotado, pasadas=pasadas, **extra)


def _regla1_pasada(cont, actual, p_act, dims, valores, inst, tope=None):
    """Regla 1 (búsqueda local): con la configuración que dejó la pasada,
    prueba un índice nuevo en cualquier ranura (no solo la del turno).
    Devuelve (ranura, valor, precision) del cambio que más sube, o None."""
    mejor = None
    for d in dims:
        for v in valores[d]:
            if v == actual[d]:
                continue
            if tope is not None and time.perf_counter() > tope:
                raise PresupuestoAgotado("límite de tiempo")
            p = cont.precision(dict(actual, **{d: v}), inst)
            if p > p_act and (mejor is None or p > mejor[2]):
                mejor = (d, v, p)
    return mejor


# ──────────────────────────────────────────────────────────────────────────
#  Algoritmo 4 · Reparto del presupuesto: uniforme vs. UCB1 (Variante 2)
# ──────────────────────────────────────────────────────────────────────────

def reparto_uniforme(cont, candidatos, m=None, semilla=0):
    """Mismas m instancias para cada candidato; gana la mayor precisión.
    Si no se da m, se usa m = floor(saldo / |C|) para no pasarse de B."""
    t0 = _inicio(cont)
    if m is None:
        m = int(cont.saldo // len(candidatos))
    if m < 1:
        raise ValueError("el presupuesto no alcanza ni para 1 consulta por candidato")
    muestra = orden_fijo(cont.instancias, semilla)[:m]
    mejor, p_mejor, agotado = None, -1.0, False
    try:
        res = cont.exitos_lote([(c, muestra) for c in candidatos])
        for c, r in zip(candidatos, res):
            p = sum(r) / m
            if p > p_mejor:
                mejor, p_mejor = c, p
    except PresupuestoAgotado:
        agotado = True
    return _resultado(cont, t0, mejor, p_mejor, agotado, m=m)


def ucb1(cont, candidatos, lote=1, brazos_por_paso=1, semilla=0, c=2.0):
    """Bandido multi-brazo: cada candidato es un brazo; "tirar" un brazo es
    evaluarlo en sus siguientes `lote` instancias (recompensa 0/1 cada una).

    Índice UCB1 (Auer et al., 2002):  media_j + sqrt(c · ln t / n_j), c = 2
    (c es la constante de exploración: más grande = explora más).
    t = instancias evaluadas en total, n_j = instancias evaluadas al brazo j.
    Primero se tira cada brazo una vez; luego siempre el de mayor índice,
    hasta agotar B. Un brazo que ya usó las n instancias no se vuelve a tirar.
    Al final se elige el brazo MÁS tirado (desempate: mayor media).

    brazos_por_paso = b > 1 es la versión POR LOTES: en cada paso se tiran
    a la vez los b brazos de mayor índice (distintos). Con b = 1 es el UCB1
    clásico. En la GPU se usa b = 16 para llenar los lotes del modelo.
    """
    t0 = _inicio(cont)
    orden = orden_fijo(cont.instancias, semilla)
    n, K = len(orden), len(candidatos)
    tiros = np.zeros(K)
    exitos = np.zeros(K)

    def tirar(brazos):
        bloques = [orden[int(tiros[j]):int(tiros[j]) + lote] for j in brazos]
        res = cont.exitos_lote([(candidatos[j], b) for j, b in zip(brazos, bloques)])
        for j, b, r in zip(brazos, bloques, res):
            tiros[j] += len(b)
            exitos[j] += sum(r)

    agotado = False
    try:
        tirar(list(range(K)))                     # cada brazo una vez
        while True:
            activos = tiros < n
            if not activos.any():
                break
            t = tiros.sum()
            indice = exitos / tiros + np.sqrt(c * np.log(t) / tiros)
            indice[~activos] = -np.inf
            b = min(brazos_por_paso, int(activos.sum()))
            elegidos = np.argsort(-indice, kind="stable")[:b]
            tirar([int(j) for j in elegidos])
    except PresupuestoAgotado:
        agotado = True
    evaluados = tiros > 0
    if not evaluados.any():
        return _resultado(cont, t0, None, 0.0, agotado, tiros=tiros.tolist())
    medias = np.where(evaluados, exitos / np.maximum(tiros, 1), -1)
    j = max(range(K), key=lambda i: (tiros[i], medias[i]))
    return _resultado(cont, t0, candidatos[j], float(medias[j]), agotado,
                      tiros=tiros.tolist(), medias=medias.tolist())


def precision_real(evaluador, config):
    """Precisión verdadera sobre TODAS las instancias, sin pasar por el
    contador (solo para el oráculo sintético, donde es gratis)."""
    r = evaluador.exitos(config, evaluador.instancias)
    return sum(r) / len(r)
