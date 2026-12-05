"""presupuesto.py — Grupo G01 · Proyecto Oráculo (segunda entrega).

Control del presupuesto de consultas B del modelo formal:

        sum_j m_j <= B

Una CONSULTA es un par (configuración, instancia) evaluado por primera vez.
Si el mismo par se vuelve a pedir, no cuesta nada: el oráculo del curso lo
saca de su caché, así que no se gasta GPU otra vez.

Piezas:
    PresupuestoAgotado      excepción que corta la búsqueda en seco
    Contador                envuelve un evaluador y NO deja pasar de B
    AdaptadorOraculo        conecta el `Oraculo` real (GPU) con los algoritmos

Todos los algoritmos de `algoritmos.py` reciben un `Contador`. Por eso el
corte por B es real: antes de consultar, el contador revisa si alcanza el
saldo y, si no alcanza, lanza `PresupuestoAgotado` SIN gastar nada.
"""

import json
import math
import time


class PresupuestoAgotado(Exception):
    """Se pidió evaluar algo que haría pasar el gasto por encima de B."""


def id_config(config):
    """Texto único de una configuración (sirve de llave en diccionarios)."""
    return json.dumps(config, sort_keys=True)


class Contador:
    """Evaluador con presupuesto: cuenta consultas y corta al llegar a B.

    Parameters
    ----------
    evaluador:
        Objeto con `exitos(config, instancias) -> list[int]` (1 = la instancia
        cumplió todas sus restricciones, 0 = falló) y los atributos
        `ranuras`, `opciones`, `temperaturas` e `instancias`.
        Sirven `OraculoSintetico` y `AdaptadorOraculo`.
    B:
        Presupuesto máximo de consultas. `math.inf` = sin límite (solo para
        las corridas de referencia del algoritmo exacto).
    opciones, temperaturas:
        Restringen la búsqueda a un SUBESPACIO (p. ej. las opciones que
        sobrevivieron al cribado). Por defecto, el espacio completo.

    Tiempos (lo que pidió el monitor): `segundos_evaluador` acumula el tiempo
    pasado DENTRO del evaluador (en el oráculo real es la inferencia en GPU,
    G(N)); el resto del tiempo es del algoritmo.
    """

    def __init__(self, evaluador, B=math.inf, opciones=None, temperaturas=None):
        self.ev = evaluador
        self.B = B
        self._opciones = opciones
        self._temperaturas = tuple(temperaturas) if temperaturas else None
        self.segundos_evaluador = 0.0
        self.gastado = 0
        self.memo = {}          # (id_config, id_instancia) -> 0/1
        self.historial = []     # una fila por llamada que gastó consultas
        self.inicio = time.perf_counter()

    # Atributos del espacio, para que los algoritmos no dependan del evaluador
    @property
    def ranuras(self):
        return self.ev.ranuras

    @property
    def opciones(self):
        return self._opciones or self.ev.opciones

    @property
    def temperaturas(self):
        return self._temperaturas or self.ev.temperaturas

    @property
    def instancias(self):
        return self.ev.instancias

    @property
    def saldo(self):
        return self.B - self.gastado

    def costo(self, config, instancias):
        """Cuántas consultas NUEVAS costaría evaluar esto (sin gastarlas)."""
        k = id_config(config)
        return sum((k, x["id"]) not in self.memo for x in instancias)

    def exitos(self, config, instancias):
        """Resultado 0/1 por instancia. Gasta solo los pares no vistos.

        Corte duro: si las consultas nuevas no caben en el saldo, lanza
        `PresupuestoAgotado` y no evalúa nada (ni siquiera una parte).
        """
        k = id_config(config)
        faltan = [x for x in instancias if (k, x["id"]) not in self.memo]
        if faltan:
            if self.gastado + len(faltan) > self.B:
                raise PresupuestoAgotado(
                    f"faltan {len(faltan)} consultas y el saldo es {self.saldo}"
                )
            t = time.perf_counter()
            resultados = self.ev.exitos(config, faltan)
            self.segundos_evaluador += time.perf_counter() - t
            for x, r in zip(faltan, resultados):
                self.memo[(k, x["id"])] = int(r)
            self.gastado += len(faltan)
        res = [self.memo[(k, x["id"])] for x in instancias]
        if faltan:
            self.historial.append({
                "consultas": self.gastado,
                "config": dict(config),
                "n": len(instancias),
                "precision": sum(res) / len(res),
                "segundos": time.perf_counter() - self.inicio,
            })
        return res

    def exitos_lote(self, pares):
        """Como `exitos`, pero para varias (config, instancias) a la vez.

        En la GPU, una llamada cuesta casi lo mismo con 2 prompts que con 16:
        juntar configuraciones en una sola llamada llena los lotes del modelo.
        El corte por B es igual de estricto: si el total nuevo no cabe, no se
        evalúa NADA del grupo.
        """
        llaves = [id_config(c) for c, _ in pares]
        faltan = [[x for x in inst if (k, x["id"]) not in self.memo]
                  for k, (_, inst) in zip(llaves, pares)]
        nuevas = sum(len(f) for f in faltan)
        if self.gastado + nuevas > self.B:
            raise PresupuestoAgotado(
                f"faltan {nuevas} consultas y el saldo es {self.saldo}")
        pendientes = [(c, f) for (c, _), f in zip(pares, faltan) if f]
        if pendientes:
            t = time.perf_counter()
            if hasattr(self.ev, "exitos_lote"):
                salidas = self.ev.exitos_lote(pendientes)
            else:
                salidas = [self.ev.exitos(c, f) for c, f in pendientes]
            self.segundos_evaluador += time.perf_counter() - t
            for (c, f), res in zip(pendientes, salidas):
                k = id_config(c)
                for x, r in zip(f, res):
                    self.memo[(k, x["id"])] = int(r)
            self.gastado += nuevas
        out = []
        for k, (c, inst), f in zip(llaves, pares, faltan):
            res = [self.memo[(k, x["id"])] for x in inst]
            out.append(res)
            if f:
                self.historial.append({
                    "consultas": self.gastado, "config": dict(c), "n": len(inst),
                    "precision": sum(res) / max(1, len(res)),
                    "segundos": time.perf_counter() - self.inicio,
                })
        return out

    def precision(self, config, instancias=None):
        """Fracción de éxitos de `config` sobre `instancias` (todas por defecto)."""
        instancias = self.instancias if instancias is None else instancias
        r = self.exitos(config, instancias)
        return sum(r) / len(r)


class AdaptadorOraculo:
    """Deja usar el `Oraculo` del curso (GPU) con los algoritmos de este repo.

    El oráculo real devuelve `Resultado(precision, trazas, n)`, y en `trazas`
    vienen solo las instancias que fallaron (con su `id`). Con eso se arma el
    vector 0/1 por instancia que necesitan los algoritmos.

    `generadas` cuenta las consultas que de verdad pasaron por la GPU (las
    que no estaban en el caché del oráculo, que se comparte entre algoritmos).
    """

    def __init__(self, oraculo, instancias, temperaturas=(0.0,), semilla=1):
        from oraculo import CATALOGO, RANURAS  # solo existe en Colab
        self.oraculo = oraculo
        self.instancias = list(instancias)
        self.ranuras = list(RANURAS)
        self.opciones = {r: list(range(len(CATALOGO[r]))) for r in RANURAS}
        self.temperaturas = tuple(temperaturas)
        self.semilla = semilla
        self.generadas = 0

    def _llave(self, config, x):
        from oraculo import _id_config
        return (f"{self.oraculo.nombre_modelo}|{_id_config(config)}"
                f"|{x['id']}|{self.semilla}")

    def exitos_lote(self, pares):
        """Genera en la GPU, en lotes llenos, todo lo que falte del caché del
        oráculo para varias configuraciones a la vez (agrupadas por
        temperatura, porque el muestreo es por lote). Reusa los métodos y el
        formato de caché del `Oraculo` del curso, así que lo generado aquí lo
        aprovechan también `evaluar` y `validar`."""
        import torch
        from oraculo import armar
        orc = self.oraculo
        por_temp = {}
        for c, inst in pares:
            for x in inst:
                llave = self._llave(c, x)
                if llave not in orc.cache:
                    por_temp.setdefault(float(c["temperatura"]), {})[llave] = (c, x)
        for temp, trabajos in por_temp.items():
            items = list(trabajos.items())
            self.generadas += len(items)
            torch.manual_seed(self.semilla)
            prompts = [armar(c, x) for _, (c, x) in items]
            for indices, respuestas in orc._generar(prompts, temp, desc=f"T={temp}"):
                for i, resp in zip(indices, respuestas):
                    llave, (_, x) = items[i]
                    r, violo = orc._verificar(x, resp)
                    orc.cache[llave] = [r, violo, resp]
                orc._guardar(forzar=False)
            orc._guardar()
        return [[orc.cache[self._llave(c, x)][0] for x in inst] for c, inst in pares]

    def exitos(self, config, instancias):
        """Una sola configuración: mismo camino que `exitos_lote`."""
        return self.exitos_lote([(config, instancias)])[0]
