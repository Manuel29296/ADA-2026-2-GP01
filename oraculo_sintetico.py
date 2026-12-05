"""oraculo_sintetico.py — Grupo G01 · Proyecto Oráculo (segunda entrega).

Oráculo de juguete que corre en CPU en milisegundos. Sirve para:
  * medir tiempos y consultas con tamaños crecientes (k, m, n) y
    compararlos con las T(n) deducidas, cosa imposible con la GPU;
  * conocer el ÓPTIMO REAL (con el algoritmo exacto) y así medir qué tan
    lejos quedan las heurísticas.

Modelo (es el mismo esquema de la reducción de la primera entrega):
  * Hay R familias de reglas (como `change_case`, `last_word`, ...).
  * Cada instancia exige entre 1 y 3 familias.
  * Cada opción (ranura s, opción o) "cubre" un subconjunto de familias.
  * Hay CONFLICTOS: ciertos pares de opciones de ranuras distintas rompen
    una familia si se eligen juntas. Esto crea interacción entre ranuras,
    igual que en el oráculo real (las mejores opciones sueltas, combinadas,
    pueden empeorar).
  * Todo-o-nada: la instancia se cumple si TODAS sus familias quedan
    cubiertas y ninguna está rota por un conflicto.
  * Temperatura t > 0 agrega ruido reproducible: un éxito se pierde con
    probabilidad 0.4·t y un fallo se salva con probabilidad 0.15·t.

Todo depende de una semilla, así que cada instancia es reproducible.
"""

import hashlib
import itertools
import random

RANURAS_CURSO = ["rol", "estrategia", "formato", "estilo", "cierre"]


class OraculoSintetico:
    """Generador + evaluador de instancias sintéticas.

    Parameters
    ----------
    k: número de ranuras (5 en el proyecto).
    m: opciones por ranura (8 en el proyecto).
    n: número de instancias.
    familias: número R de familias de reglas.
    p_cubre: probabilidad de que una opción cubra una familia.
    conflictos: número de pares de opciones en conflicto (por defecto 2·k·m).
    p_base: fracción de familias que el modelo ya cumple SIN instrucciones
        (da una línea base > 0, como el 16 % del oráculo real).
    temperaturas: niveles de temperatura del espacio (variante 1).
    semilla: fija toda la generación.
    """

    def __init__(self, k=5, m=8, n=100, familias=24, p_cubre=0.08,
                 conflictos=None, p_base=0.15, temperaturas=(0.0,), semilla=0):
        rng = random.Random(semilla)
        self.k, self.m, self.n = k, m, n
        self.semilla = semilla
        self.ranuras = RANURAS_CURSO[:k] if k <= 5 else [f"r{i}" for i in range(k)]
        self.opciones = {r: list(range(m)) for r in self.ranuras}
        self.temperaturas = tuple(temperaturas)
        self.familias = list(range(familias))

        # cubre[(ranura, opción)] = conjunto de familias que cubre
        self.cubre = {
            (r, o): {f for f in self.familias if rng.random() < p_cubre}
            for r in self.ranuras for o in range(m)
        }
        # conflictos: ((r1,o1), (r2,o2), familia que rompen)
        self.base = {f for f in self.familias if rng.random() < p_base}
        if conflictos is None:
            conflictos = 2 * k * m
        self.conflictos = []
        for _ in range(conflictos):
            r1, r2 = rng.sample(self.ranuras, 2)
            self.conflictos.append(
                ((r1, rng.randrange(m)), (r2, rng.randrange(m)), rng.choice(self.familias))
            )
        # Instancias: cada una exige 1..3 familias
        self.instancias = [
            {"id": f"s{semilla}-{i}",
             "familias": rng.sample(self.familias, rng.choice((1, 1, 2, 2, 3)))}
            for i in range(n)
        ]

    # ---- evaluación (lo que "cuesta GPU" en el oráculo real) -----------------

    def rotas(self, config):
        """Familias rotas por conflictos entre las opciones elegidas."""
        elegidas = {(r, config[r]) for r in self.ranuras if r in config}
        return {f for a, b, f in self.conflictos if a in elegidas and b in elegidas}

    def cubiertas(self, config):
        """Familias cubiertas por al menos una opción elegida."""
        out = set(self.base)
        for r in self.ranuras:
            if r in config:
                out |= self.cubre[(r, config[r])]
        return out

    def _ruido(self, config, instancia, umbral):
        """Moneda reproducible: depende solo de (config, instancia, semilla)."""
        h = hashlib.md5(f"{sorted(config.items())}|{instancia['id']}".encode()).hexdigest()
        return int(h[:8], 16) / 0xFFFFFFFF < umbral

    def exitos(self, config, instancias):
        cub, rot = self.cubiertas(config), self.rotas(config)
        t = float(config.get("temperatura", 0.0))
        res = []
        for x in instancias:
            ok = all(f in cub and f not in rot for f in x["familias"])
            if t > 0:
                if ok and self._ruido(config, x, 0.4 * t):
                    ok = False
                elif not ok and self._ruido(config, x, 0.15 * t):
                    ok = True
            res.append(int(ok))
        return res

    # ---- cota superior optimista (solo posible porque el modelo es conocido) --

    def cota_superior(self, parcial, instancias=None):
        """Máximo número de instancias que AÚN podrían cumplirse si se
        completan las ranuras que faltan en `parcial` de la mejor forma.

        Una instancia queda descartada si:
          (a) una de sus familias ya está rota por un conflicto entre
              opciones fijadas (agregar opciones nunca arregla un conflicto), o
          (b) una de sus familias no está cubierta y ninguna opción de las
              ranuras libres la puede cubrir.
        Es optimista: supone que se pueden cubrir todas las familias que
        faltan a la vez y sin conflictos nuevos. Por eso nunca subestima.
        Solo vale con temperatura 0 (sin ruido).
        """
        instancias = self.instancias if instancias is None else instancias
        rot = self.rotas(parcial)
        cub = self.cubiertas(parcial)
        libres = [r for r in self.ranuras if r not in parcial]
        alcanzables = set(cub)
        for r in libres:
            for o in range(self.m):
                alcanzables |= self.cubre[(r, o)]
        return sum(
            all(f in alcanzables and f not in rot for f in x["familias"])
            for x in instancias
        )

    def espacio(self, temperaturas=None):
        """Todas las configuraciones completas: m^k · |T|."""
        temps = self.temperaturas if temperaturas is None else temperaturas
        return [
            dict(zip(self.ranuras, combo), temperatura=t)
            for *combo, t in itertools.product(*[range(self.m)] * self.k, temps)
        ]
