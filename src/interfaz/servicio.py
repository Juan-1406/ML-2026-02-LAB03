"""Reconocimiento sobre fotografías de TEST con pipelines ya entrenados por ``main.py``.

El servicio nunca ajusta modelos: solo carga el ``.joblib`` y aplica
``predict_proba``. Las fotografías de prueba salen de los índices TEST
guardados en ``particion.json``, los mismos que se usaron para evaluar.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.clasificadores.fabrica import FabricaClasificadores
from src.config import DATASETS, EMBEDDINGS, ENSAMBLES, ESTRATEGIAS_BUSQUEDA
from src.datos.base import CargadorRostros
from src.datos.lfw import CargadorLFW
from src.datos.olivetti import CargadorOlivetti
from src.evaluacion.persistencia import AlmacenResultados
from src.modelos import ConjuntoRostros, Prediccion


class ModeloNoEntrenado(FileNotFoundError):
    """El pipeline pedido no existe: hay que ejecutar ``python main.py`` primero."""


CARGADORES: dict[str, Callable[[], CargadorRostros]] = {
    "olivetti": CargadorOlivetti,
    "lfw": CargadorLFW,
}


class ServicioReconocimiento:

    def __init__(self, almacen: AlmacenResultados | None = None,
                 cargadores: dict[str, Callable[[], CargadorRostros]] | None = None) -> None:
        self.almacen = almacen or AlmacenResultados()
        self.cargadores = cargadores or CARGADORES
        self._datos: dict[str, tuple[ConjuntoRostros, np.ndarray]] = {}
        self._modelos: dict[tuple, dict] = {}

    # ---------- qué hay disponible ----------
    def bases_disponibles(self) -> list[str]:
        return [d for d in DATASETS if d in self.cargadores and self.almacen.ruta_particion(d).exists()]

    def modelos_disponibles(self, dataset: str) -> list[tuple[str, str, str]]:
        return [(e, a, b) for e in EMBEDDINGS for a in ENSAMBLES for b in ESTRATEGIAS_BUSQUEDA
                if self.almacen.ruta_modelo(dataset, e, a, b).exists()]

    def resumen(self, dataset: str) -> pd.DataFrame | None:
        return self.almacen.leer_resumen(dataset)

    def metricas(self, dataset: str, embedding: str, algoritmo: str, estrategia: str) -> dict | None:
        tabla = self.resumen(dataset)
        if tabla is None:
            return None
        fila = tabla[(tabla["embedding"] == embedding) & (tabla["algoritmo"] == algoritmo)
                     & (tabla["busqueda"] == estrategia)]
        return None if fila.empty else fila.iloc[0].to_dict()

    # ---------- fotografías de TEST ----------
    def n_prueba(self, dataset: str) -> int:
        return len(self._cargar_datos(dataset)[1])

    def etiquetas_prueba(self, dataset: str) -> list[str]:
        conjunto, indices = self._cargar_datos(dataset)
        return [f"Prueba {i} · {conjunto.nombres_identidades[int(conjunto.y[j])]}"
                for i, j in enumerate(indices)]

    def imagen_prueba(self, dataset: str, indice: int) -> np.ndarray:
        conjunto, indices = self._cargar_datos(dataset)
        return conjunto.images[indices[self._exigir_indice(indice, len(indices))]]

    # ---------- predicción ----------
    def predecir(self, dataset: str, embedding: str, algoritmo: str, estrategia: str,
                 indice: int) -> Prediccion:
        conjunto, indices = self._cargar_datos(dataset)
        fila = indices[self._exigir_indice(indice, len(indices))]
        pipeline = self.cargar_modelo(dataset, embedding, algoritmo, estrategia)["pipeline"]

        x = conjunto.X[fila: fila + 1]
        probabilidad = np.asarray(pipeline.predict_proba(x)[0], dtype=float)
        clases = np.asarray(pipeline.classes_)
        predicha = int(pipeline.predict(x)[0])
        real = int(conjunto.y[fila])
        orden = np.argsort(-probabilidad, kind="stable")
        nombres = conjunto.nombres_identidades
        return Prediccion(
            indice=indice,
            identidad_real=real,
            identidad_predicha=predicha,
            nombre_real=nombres[real],
            nombre_predicho=nombres[predicha],
            probabilidad=float(probabilidad[np.flatnonzero(clases == predicha)[0]]),
            acierto=predicha == real,
            probabilidades=[(nombres[int(clases[i])], float(probabilidad[i])) for i in orden],
            nota_probabilidad=FabricaClasificadores.nota_probabilidad(algoritmo),
        )

    def cargar_modelo(self, dataset: str, embedding: str, algoritmo: str, estrategia: str) -> dict:
        clave = (dataset, embedding, algoritmo, estrategia)
        if clave not in self._modelos:
            ruta = self.almacen.ruta_modelo(*clave)
            if not ruta.exists():
                raise ModeloNoEntrenado(
                    f"No existe {ruta}. Ejecute `python main.py {dataset}` para entrenarlo."
                )
            self._modelos[clave] = self.almacen.cargar_modelo(*clave)
        return self._modelos[clave]

    # ---------- utilidades ----------
    def _cargar_datos(self, dataset: str) -> tuple[ConjuntoRostros, np.ndarray]:
        if dataset not in self._datos:
            if not self.almacen.ruta_particion(dataset).exists():
                raise ModeloNoEntrenado(f"No hay partición guardada para {dataset}. "
                                        f"Ejecute `python main.py {dataset}`.")
            particion = self.almacen.leer_particion(dataset)
            conjunto = self.cargadores[dataset]().cargar()
            if conjunto.X.shape[0] != particion["n_imagenes"] or conjunto.n_clases != particion["n_clases"]:
                raise ValueError(f"La base {dataset} no coincide con la usada en el experimento.")
            self._datos[dataset] = (conjunto, np.asarray(particion["indices_test"], dtype=int))
        return self._datos[dataset]

    @staticmethod
    def _exigir_indice(indice: int, n: int) -> int:
        if indice < 0 or indice >= n:
            raise IndexError(f"La prueba {indice} no existe. Hay {n} fotografías de TEST.")
        return indice
