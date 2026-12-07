"""Pruebas sin GPU de presupuesto.py, oraculo_sintetico.py y algoritmos.py.

    python -m pytest -q tests
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import algoritmos as A  # noqa: E402
from oraculo_sintetico import OraculoSintetico  # noqa: E402
from presupuesto import Contador, PresupuestoAgotado  # noqa: E402


def chico(semilla=0, **kw):
    return OraculoSintetico(k=4, m=4, n=40, semilla=semilla, **kw)


# ---- presupuesto ---------------------------------------------------------

def test_contador_corta_sin_gastar():
    ev = chico()
    cont = Contador(ev, B=50)
    cont.exitos({"rol": 0}, ev.instancias)            # 40 consultas
    with pytest.raises(PresupuestoAgotado):
        cont.exitos({"rol": 1}, ev.instancias)        # pediría 40 más
    assert cont.gastado == 40                         # no gastó nada de más


def test_contador_no_cobra_lo_repetido():
    ev = chico()
    cont = Contador(ev, B=40)
    cont.exitos({"rol": 0}, ev.instancias)
    cont.exitos({"rol": 0}, ev.instancias[:10])       # ya visto: gratis
    assert cont.gastado == 40


# ---- algoritmo 1 + variante 3 ---------------------------------------------

@pytest.mark.parametrize("semilla", range(5))
def test_backtracking_es_exacto(semilla):
    ev = chico(semilla)
    optimo = max(A.precision_real(ev, c) for c in ev.espacio())
    assert A.backtracking(Contador(ev))["precision"] == pytest.approx(optimo)


def test_backtracking_sin_poda_visita_todo():
    ev = chico()
    r = A.backtracking(Contador(ev), podar=False)
    assert r["hojas"] == 4 ** 4
    assert r["consultas"] == 4 ** 4 * 40              # T = |C| · n exacto


def test_incumbente_del_recocido_no_cambia_el_optimo():
    ev = chico(3)
    rc = A.recocido(Contador(ev), iteraciones=30)
    solo = A.backtracking(Contador(ev))
    con = A.backtracking(Contador(ev), incumbente=(rc["config"], rc["aciertos"]))
    assert con["precision"] == pytest.approx(solo["precision"])
    assert con["hojas"] <= solo["hojas"]


def test_recocido_respeta_cota_de_costo():
    ev = chico()
    r = A.recocido(Contador(ev), iteraciones=25)
    assert r["consultas"] <= (25 + 1) * 40


# ---- algoritmo 2 + variante 1 ---------------------------------------------

def test_successive_halving_costo_igual_a_teoria():
    ev = chico(temperaturas=(0.0, 0.3, 0.7))
    cont = Contador(ev)
    C = A.espacio(cont)
    assert len(C) == 4 ** 4 * 3
    r = A.successive_halving(cont, n0=2)
    assert r["consultas"] == A.costo_sh(len(C), 2, 40)["con_reuso"]


def test_costo_sh_formula_enunciado():
    # Sin límite de n y |C| potencia de 2: |C| · n0 · log2|C|
    assert A.costo_sh(1024, 2)["sin_reuso"] == 1024 * 2 * 10


def test_successive_halving_corta_en_B():
    ev = chico(temperaturas=(0.0, 0.3, 0.7))
    r = A.successive_halving(Contador(ev, B=500), n0=2)
    assert r["agotado"] and r["consultas"] <= 500 and r["config"] is not None


# ---- algoritmo 4 + variante 2 ---------------------------------------------

def test_uniforme_y_ucb1_respetan_B():
    ev = chico()
    cand = ev.espacio()[:30]
    u = A.reparto_uniforme(Contador(ev, B=300), cand)
    b = A.ucb1(Contador(ev, B=300), cand)
    assert u["m"] == 10 and u["consultas"] == 300
    assert b["consultas"] <= 300 and b["config"] in cand


def test_coordenadas_no_empeora():
    ev = chico(1)
    inicio = {r: 0 for r in ev.ranuras}
    r = A.coordenadas(Contador(ev), inicio)
    assert r["precision"] >= A.precision_real(ev, dict(inicio, temperatura=0.0))


# ---- modo "caja negra" (como el oráculo real) --------------------------------

class CajaNegra:
    """Oculta la cota estructural: el algoritmo solo ve exitos(), como en GPU."""
    def __init__(self, ev):
        self.ev = ev
        self.ranuras, self.opciones = ev.ranuras, ev.opciones
        self.temperaturas, self.instancias = ev.temperaturas, ev.instancias

    def exitos(self, config, instancias):
        return self.ev.exitos(config, instancias)


@pytest.mark.parametrize("semilla", range(3))
def test_backtracking_caja_negra_en_subespacio(semilla):
    ev = chico(semilla)
    sub = {"rol": [0, 1], "estrategia": [0, 2, 3], "formato": [1], "estilo": [0, 3]}
    cont = Contador(CajaNegra(ev), opciones=sub)
    r = A.backtracking(cont, bloque=10)
    todas = A.espacio(cont)
    optimo = max(A.precision_real(ev, c) for c in todas)
    assert len(todas) == 12
    assert r["precision"] == pytest.approx(optimo)
    assert r["consultas"] <= 12 * 40
    assert r["segundos_evaluador"] >= 0 and r["segundos_algoritmo"] >= 0


def test_ucb1_por_lotes_respeta_B():
    ev = chico(2)
    cand = ev.espacio()[:40]
    r = A.ucb1(Contador(ev, B=400), cand, lote=2, brazos_por_paso=8)
    assert r["consultas"] <= 400 and r["config"] in cand


def test_exitos_lote_igual_a_exitos():
    ev = chico()
    c1, c2 = Contador(ev), Contador(ev)
    pares = [(cfg, ev.instancias[:7]) for cfg in ev.espacio()[:5]]
    assert c1.exitos_lote(pares) == [c2.exitos(c, i) for c, i in pares]
    assert c1.gastado == c2.gastado == 35


def test_controles_de_la_guia_successive_halving():
    """Controles de la guía (n0 = 1, n = 100, la mejor mitad con piso)."""
    assert A.costo_sh(32768, 1, 100, "piso")["sin_reuso"] == 280376
    assert A.costo_sh(98304, 1, 100, "piso")["sin_reuso"] == 841428


@pytest.mark.parametrize("redondeo", ["piso", "techo"])
def test_successive_halving_cuenta_sin_reuso(redondeo):
    ev = OraculoSintetico(k=3, m=5, n=40, temperaturas=(0.0, 0.3, 0.7), semilla=2)
    r = A.successive_halving(Contador(ev), n0=1, redondeo=redondeo)
    teoria = A.costo_sh(5 ** 3 * 3, 1, 40, redondeo)
    assert r["consultas_sin_reuso"] == teoria["sin_reuso"]
    assert r["consultas"] == teoria["con_reuso"]


def test_ucb1_constante_c_respeta_B():
    ev = OraculoSintetico(k=3, m=4, n=50, semilla=1)
    cand = A.espacio(Contador(ev))
    for c in (0.5, 2.0, 8.0):
        r = A.ucb1(Contador(ev, 300), cand, c=c)
        assert r["consultas"] <= 300


def test_regla1_no_empeora_y_termina_en_optimo_local():
    for s in range(5):
        ev = OraculoSintetico(k=4, m=5, n=60, semilla=s)
        base = A.successive_halving(Contador(ev), n0=1, redondeo="piso")
        cont = Contador(ev)
        r = A.successive_halving(cont, n0=1, redondeo="piso", regla1=True)
        assert r["config"] == r["regla1"]["pasos"][-1]["config"]
        assert r["precision"] >= cont.precision(base["config"])
        for ranura in cont.ranuras:          # ninguna vecina de una ranura sube
            for v in cont.opciones[ranura]:
                assert cont.precision(dict(r["config"], **{ranura: v})) <= r["precision"]


def test_regla1_busqueda_local_no_empeora():
    for s in range(5):
        ev = OraculoSintetico(k=4, m=5, n=60, semilla=s)
        ini = {r: 0 for r in Contador(ev).ranuras}
        a = A.coordenadas(Contador(ev), ini, max_pasadas=1)
        b = A.coordenadas(Contador(ev), ini, max_pasadas=1, regla1=True)
        assert b["precision"] >= a["precision"]
