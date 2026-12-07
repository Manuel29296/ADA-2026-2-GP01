"""controles_G01.py — Grupo G01 · Proyecto Oráculo (segunda entrega).

Corre los CASOS DE CONTROL de la guía sin GPU, con el oráculo sintético y
semilla fija. Cada corrida guarda en `resultados_controles/`:

  <caso>_<fecha>.json   parámetros, resultado, tiempos y traza completa
  <caso>_<fecha>.log    lo mismo que se imprime en pantalla (historial)

Casos (uno por variante):

  sh         Algoritmo 2 + Variante 1 (temperatura): Successive Halving sobre
             el espacio completo. Control de la guía, n0 = 1 y n = 100:
               32 768 configuraciones (T = 0.0)            -> 280 376 consultas
               98 304 configuraciones (T = 0.0, 0.3, 0.7)  -> 841 428 consultas
  recocido   Algoritmo 1 + Variante 3: recocido simulado comparado con el
             backtracking exacto que lo recibe como incumbente.
  ucb1       Algoritmo 4 + Variante 2: UCB1 contra reparto uniforme, varios B
             y al menos 100 repeticiones.
  todos      Los tres anteriores con los valores por defecto.

Ejemplos:
  python controles_G01.py sh                         # 32 768 y 98 304
  python controles_G01.py sh --temperaturas 0.0      # solo 32 768
  python controles_G01.py sh --n0 2 --n 50           # otro n0 / n
  python controles_G01.py recocido --iteraciones 100 --alfa 0.9
  python controles_G01.py ucb1 --B 400 800 1600 --repeticiones 100 --c 1
  python controles_G01.py todos
  python controles_G01.py sh --parametros mis_datos.json   # valores desde un JSON

Todo parámetro se puede cambiar por línea de comandos o con --parametros
(un JSON cuyas llaves tienen el mismo nombre que las opciones, con _ en vez
de -). Lo que venga por línea de comandos manda sobre el JSON.
"""

import argparse
import datetime as dt
import json
import math
import os
import random
import sys
import time

import algoritmos as A
from oraculo_sintetico import OraculoSintetico
from presupuesto import Contador

CARPETA = "resultados_controles"


# ──────────────────────────────────────────────────────────────────────────
#  Registro: imprime en pantalla y guarda el mismo texto en el .log
# ──────────────────────────────────────────────────────────────────────────

class Registro:
    def __init__(self, caso):
        os.makedirs(CARPETA, exist_ok=True)
        sello = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base = os.path.join(CARPETA, f"{caso}_{sello}")
        self.lineas = []

    def __call__(self, *partes):
        texto = " ".join(str(p) for p in partes)
        print(texto, flush=True)
        self.lineas.append(texto)

    def guardar(self, datos):
        with open(self.base + ".log", "w", encoding="utf-8") as f:
            f.write("\n".join(self.lineas) + "\n")
        with open(self.base + ".json", "w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=1, default=str)
        print(f"\nGuardado: {self.base}.json y {self.base}.log")


def encabezado(log, caso, params):
    log("=" * 72)
    log(f"Proyecto Oráculo · G01 · control '{caso}'")
    log(f"Fecha: {dt.datetime.now():%Y-%m-%d %H:%M:%S}   Python {sys.version.split()[0]}")
    log("Comando: python " + " ".join(sys.argv))
    log("Parámetros: " + json.dumps(params, ensure_ascii=False))
    log("=" * 72)


# ──────────────────────────────────────────────────────────────────────────
#  Caso 1 · Successive Halving + temperatura
# ──────────────────────────────────────────────────────────────────────────

def caso_sh(p):
    log = Registro("sh")
    encabezado(log, "sh", p)
    if p["temperaturas"] is None:
        espacios = [(0.0,), (0.0, 0.3, 0.7)]          # los dos controles de la guía
    else:
        espacios = [tuple(p["temperaturas"])]
    salidas = []
    for temps in espacios:
        ev = OraculoSintetico(k=p["k"], m=p["m"], n=p["n"], temperaturas=temps,
                              semilla=p["semilla"])
        cont = Contador(ev, B=p["B"] if p["B"] else math.inf)
        C = len(A.espacio(cont))
        teoria = A.costo_sh(C, p["n0"], p["n"], p["redondeo"])
        log(f"\n--- Espacio: {p['m']}^{p['k']} x {len(temps)} temperatura(s) "
            f"{list(temps)} = {C:,} configuraciones ---")
        t = time.perf_counter()
        r = A.successive_halving(cont, n0=p["n0"], semilla=p["semilla"],
                                 redondeo=p["redondeo"], regla1=p["regla1"])
        seg = time.perf_counter() - t
        log(f"{'ronda':>5} {'|C_r|':>8} {'n_r':>5} {'pasan':>7} "
            f"{'|C_r|·n_r':>11} {'pagadas':>9} {'mejor':>6}")
        for x in r["rondas"]:
            log(f"{x['ronda']:>5} {x['candidatos']:>8,} {x['n_r']:>5} {x['pasan']:>7,} "
                f"{x['candidatos'] * x['n_r']:>11,} {x['consultas_ronda']:>9,} "
                f"{x['mejor_ronda']:>6.2f}")
        if "regla1" in r:
            log("Regla 1 (cambiar una ranura de la ganadora mientras suba la precisión):")
            for x in r["regla1"]["pasos"]:
                log(f"  paso {x['paso']}: {x['cambio'] or 'ganadora de SH'} -> {x['precision']:.2%}")
        real = A.precision_real(ev, r["config"])
        log(f"Consultas (fórmula Σ|C_r|·n_r) ... {r['consultas_sin_reuso']:,}"
            f"   teoría: {teoria['sin_reuso']:,}")
        log(f"Consultas pagadas con caché ...... {r['consultas']:,}"
            f"   teoría: {teoria['con_reuso']:,}")
        log(f"Rondas: {len(r['rondas'])}   agotado: {r['agotado']}")
        log(f"Configuración elegida: {r['config']}")
        log(f"Precisión estimada {r['precision']:.2%}   precisión real (n={p['n']}) {real:.2%}")
        log(f"Tiempo total {seg:.2f} s  (evaluador {r['segundos_evaluador']:.2f} s, "
            f"algoritmo {r['segundos_algoritmo']:.2f} s)")
        ok = r["consultas_sin_reuso"] == teoria["sin_reuso"]
        log(f"¿Coincide con la teoría? {'SÍ' if ok else 'NO'}")
        salidas.append({"temperaturas": list(temps), "C": C, "teoria": teoria,
                        "precision_real": real, "segundos": seg,
                        **{k: v for k, v in r.items()}})
    log.guardar({"caso": "sh", "parametros": p, "corridas": salidas})


# ──────────────────────────────────────────────────────────────────────────
#  Caso 1b · Búsqueda local por coordenadas (Algoritmo 3), con o sin Regla 1
# ──────────────────────────────────────────────────────────────────────────

def caso_local(p):
    log = Registro("local")
    encabezado(log, "local", p)
    temps = tuple(p["temperaturas"]) if p["temperaturas"] else (0.0,)
    ev = OraculoSintetico(k=p["k"], m=p["m"], n=p["n"], temperaturas=temps, semilla=p["semilla"])
    ranuras = Contador(ev).ranuras
    inicial = {r: 0 for r in ranuras}
    inicial["temperatura"] = temps[0]
    log(f"Espacio: {p['m']}^{p['k']} x {len(temps)} = {p['m'] ** p['k'] * len(temps):,} configuraciones")
    log(f"Inicial: {inicial}")
    salidas = []
    for r1 in ([False, True] if p["regla1"] else [False]):
        cont = Contador(ev)
        t = time.perf_counter()
        r = A.coordenadas(cont, inicial, max_pasadas=p["pasadas"], regla1=r1)
        seg = time.perf_counter() - t
        log(f"\n[{'Con Regla 1' if r1 else 'Sin Regla 1'}] pasadas: {r['pasadas']}")
        for x in r.get("regla1", []):
            log(f"  Regla 1 tras la pasada {x['pasada']}: {x['cambio']}  "
                f"{x['antes']:.2%} -> {x['despues']:.2%}")
        log(f"Configuración elegida: {r['config']}")
        log(f"Precisión sobre las {p['n']} instancias: {r['precision']:.2%}   "
            f"consultas: {r['consultas']:,}   tiempo: {seg:.2f} s")
        salidas.append({"regla1": r1, **r})
    log.guardar({"caso": "local", "parametros": p, "corridas": salidas})


# ──────────────────────────────────────────────────────────────────────────
#  Caso 2 · Backtracking + recocido simulado
# ──────────────────────────────────────────────────────────────────────────

def caso_recocido(p):
    log = Registro("recocido")
    encabezado(log, "recocido", p)
    temps = tuple(p["temperaturas"]) if p["temperaturas"] else (0.0,)
    filas = []
    log(f"{'sem':>4} {'óptimo':>7} {'recoc.':>7} {'BT+RC':>7} {'hojas BT':>9} "
        f"{'hojas BT+RC':>12} {'nodos BT':>9} {'nodos BT+RC':>12} {'cons. RC':>9} {'seg':>6}")
    for s in range(p["semilla"], p["semilla"] + p["repeticiones"]):
        ev = OraculoSintetico(k=p["k"], m=p["m"], n=p["n"], temperaturas=temps, semilla=s)
        t = time.perf_counter()
        solo = A.backtracking(Contador(ev), temperatura=temps[0])      # exacto, sin ayuda
        cont = Contador(ev, B=p["B"] if p["B"] else math.inf)
        rc = A.recocido(cont, iteraciones=p["iteraciones"], tau0=p["tau0"],
                        alfa=p["alfa"], semilla=s)
        cont.B = math.inf                                   # el exacto no tiene tope
        inc = (rc["config"], rc["aciertos"]) if rc["config"] else None
        bt = A.backtracking(cont, incumbente=inc, temperatura=temps[0])
        seg = time.perf_counter() - t
        fila = {"semilla": s, "optimo": solo["precision"], "recocido": rc["precision"],
                "bt_rc": bt["precision"], "config_recocido": rc["config"],
                "config_optima": solo["config"],
                "hojas_bt": solo["hojas"], "hojas_bt_rc": bt["hojas"],
                "nodos_bt": solo["nodos"], "nodos_bt_rc": bt["nodos"],
                "podas_bt": solo["podas"], "podas_bt_rc": bt["podas"],
                "consultas_recocido": rc["consultas"], "aceptados": rc["aceptados"],
                "curva_recocido": rc["curva"], "segundos": seg}
        filas.append(fila)
        log(f"{s:>4} {fila['optimo']:>7.2f} {fila['recocido']:>7.2f} {fila['bt_rc']:>7.2f} "
            f"{fila['hojas_bt']:>9} {fila['hojas_bt_rc']:>12} {fila['nodos_bt']:>9} "
            f"{fila['nodos_bt_rc']:>12} {fila['consultas_recocido']:>9} {seg:>6.2f}")
    n = len(filas)
    igual = sum(f["optimo"] == f["bt_rc"] for f in filas)
    llega = sum(f["recocido"] == f["optimo"] for f in filas)
    log(f"\nBT+RC da el mismo óptimo que BT solo: {igual}/{n}")
    log(f"El recocido solo llega al óptimo: {llega}/{n}   "
        f"brecha media {sum(f['optimo'] - f['recocido'] for f in filas) / n:.3f}")
    log(f"Hojas medias: BT {sum(f['hojas_bt'] for f in filas) / n:.1f}  "
        f"BT+RC {sum(f['hojas_bt_rc'] for f in filas) / n:.1f}")
    log.guardar({"caso": "recocido", "parametros": p, "corridas": filas})


# ──────────────────────────────────────────────────────────────────────────
#  Caso 3 · Reparto uniforme vs. UCB1
# ──────────────────────────────────────────────────────────────────────────

def caso_ucb1(p):
    log = Registro("ucb1")
    encabezado(log, "ucb1", p)
    temps = tuple(p["temperaturas"]) if p["temperaturas"] else (0.0, 0.3, 0.7)
    Bs = p["B_lista"] or [p["K"] * x for x in (2, 4, 8, 16, 32)]
    acum = {B: {"u": [], "b": [], "su": 0.0, "sb": 0.0, "gana": 0, "empata": 0} for B in Bs}
    filas = []
    for s in range(p["semilla"], p["semilla"] + p["repeticiones"]):
        ev = OraculoSintetico(k=p["k"], m=p["m"], n=p["n"], temperaturas=temps, semilla=s)
        todas = A.espacio(Contador(ev))
        cand = random.Random(s).sample(todas, min(p["K"], len(todas)))
        verdad = [A.precision_real(ev, c) for c in cand]
        mejor = max(verdad)
        for B in Bs:
            u = A.reparto_uniforme(Contador(ev, B), cand, semilla=s)
            b = A.ucb1(Contador(ev, B), cand, semilla=s, c=p["c"],
                       lote=p["lote"], brazos_por_paso=p["brazos_por_paso"])
            ru = mejor - A.precision_real(ev, u["config"])
            rb = mejor - A.precision_real(ev, b["config"])
            a = acum[B]
            a["u"].append(ru); a["b"].append(rb)
            a["su"] += u["segundos"]; a["sb"] += b["segundos"]
            a["gana"] += rb < ru; a["empata"] += rb == ru
            assert u["consultas"] <= B and b["consultas"] <= B
            filas.append({"semilla": s, "B": B, "arrep_uniforme": ru, "arrep_ucb1": rb,
                          "consultas_uniforme": u["consultas"], "consultas_ucb1": b["consultas"],
                          "m_uniforme": u["m"], "seg_uniforme": u["segundos"],
                          "seg_ucb1": b["segundos"]})
        if (s - p["semilla"] + 1) % 25 == 0:
            log(f"  ... {s - p['semilla'] + 1} repeticiones")
    log(f"\nK = {len(cand)} candidatos, {p['repeticiones']} repeticiones, c = {p['c']}")
    log(f"{'B':>7} {'B/K':>5} {'arrep. unif.':>13} {'arrep. UCB1':>12} "
        f"{'UCB1 mejor':>11} {'empate':>7} {'seg unif.':>10} {'seg UCB1':>9}")
    resumen = []
    for B in Bs:
        a = acum[B]
        r = len(a["u"])
        fila = {"B": B, "B/K": B / p["K"], "arrep_uniforme": sum(a["u"]) / r,
                "arrep_ucb1": sum(a["b"]) / r, "ucb1_mejor": a["gana"], "empates": a["empata"],
                "seg_uniforme": a["su"] / r, "seg_ucb1": a["sb"] / r}
        resumen.append(fila)
        log(f"{B:>7} {fila['B/K']:>5.0f} {fila['arrep_uniforme'] * 100:>12.2f}% "
            f"{fila['arrep_ucb1'] * 100:>11.2f}% {a['gana']:>11} {a['empata']:>7} "
            f"{fila['seg_uniforme']:>10.4f} {fila['seg_ucb1']:>9.4f}")
    log("Ninguna corrida pasó de B (verificado con assert).")
    log.guardar({"caso": "ucb1", "parametros": p, "resumen": resumen, "corridas": filas})


# ──────────────────────────────────────────────────────────────────────────
#  Línea de comandos
# ──────────────────────────────────────────────────────────────────────────

DEFAULTS = {
    "sh":       {"k": 5, "m": 8, "n": 100, "n0": 1, "semilla": 1, "B": None,
                 "temperaturas": None, "redondeo": "piso", "regla1": False},
    "local":    {"k": 5, "m": 8, "n": 100, "semilla": 1, "temperaturas": None,
                 "pasadas": 1, "regla1": False},
    "recocido": {"k": 5, "m": 8, "n": 100, "semilla": 0, "B": None, "temperaturas": None,
                 "repeticiones": 10, "iteraciones": 40, "tau0": 0.05, "alfa": 0.97},
    "ucb1":     {"k": 5, "m": 8, "n": 100, "semilla": 0, "temperaturas": None,
                 "repeticiones": 100, "K": 200, "B_lista": None, "c": 2.0,
                 "lote": 1, "brazos_por_paso": 1},
}


def parsear():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("caso", choices=["sh", "local", "recocido", "ucb1", "todos"])
    ap.add_argument("--parametros", help="JSON con valores para las opciones")
    ap.add_argument("--k", type=int, help="ranuras (5)")
    ap.add_argument("--m", type=int, help="opciones por ranura (8)")
    ap.add_argument("--n", type=int, help="instancias (100)")
    ap.add_argument("--n0", type=int, help="SH: instancias de la ronda 0 (1)")
    ap.add_argument("--regla1", action="store_true", default=None,
                    help="sh / local: aplicar la Regla 1")
    ap.add_argument("--redondeo", choices=["piso", "techo"], help="SH: cuántos pasan (piso)")
    ap.add_argument("--semilla", type=int, help="semilla (o primera semilla)")
    ap.add_argument("--temperaturas", type=float, nargs="+",
                    help="temperaturas del espacio, p. ej. 0.0 0.3 0.7")
    ap.add_argument("--pasadas", type=int, help="local: pasadas de coordenadas (1)")
    ap.add_argument("--repeticiones", type=int, help="recocido / ucb1: semillas a correr")
    ap.add_argument("--iteraciones", type=int, help="recocido: iteraciones (40)")
    ap.add_argument("--tau0", type=float, help="recocido: temperatura inicial (0.05)")
    ap.add_argument("--alfa", type=float, help="recocido: enfriamiento geométrico (0.97)")
    ap.add_argument("--K", type=int, help="ucb1: candidatos (200)")
    ap.add_argument("--B", type=int, nargs="+", dest="B_cli",
                    help="presupuesto(s): en sh/recocido uno; en ucb1 una lista")
    ap.add_argument("--c", type=float, help="ucb1: constante de exploración (2)")
    ap.add_argument("--lote", type=int, help="ucb1: instancias por tiro (1)")
    ap.add_argument("--brazos-por-paso", type=int, dest="brazos_por_paso",
                    help="ucb1: brazos por paso (1 = clásico)")
    return ap.parse_args()


def armar(caso, args, desde_json):
    p = dict(DEFAULTS[caso])
    p.update({k: v for k, v in desde_json.items() if k in p})
    cli = {k: v for k, v in vars(args).items()
           if v is not None and k not in ("caso", "parametros", "B_cli")}
    p.update({k: v for k, v in cli.items() if k in p})
    if args.B_cli:
        if caso == "ucb1":
            p["B_lista"] = args.B_cli
        else:
            p["B"] = args.B_cli[0]
    if caso == "ucb1" and "B" in desde_json and not args.B_cli:
        p["B_lista"] = desde_json["B"] if isinstance(desde_json["B"], list) else [desde_json["B"]]
    return p


def main():
    args = parsear()
    desde_json = {}
    if args.parametros:
        with open(args.parametros, encoding="utf-8") as f:
            desde_json = json.load(f)
        desde_json = desde_json.get("parametros", desde_json)
    casos = ["sh", "recocido", "ucb1"] if args.caso == "todos" else [args.caso]
    funcion = {"sh": caso_sh, "local": caso_local, "recocido": caso_recocido, "ucb1": caso_ucb1}
    for caso in casos:
        funcion[caso](armar(caso, args, desde_json))


if __name__ == "__main__":
    main()
