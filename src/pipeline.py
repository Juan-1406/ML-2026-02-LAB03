"""Orquestación del protocolo experimental del LAB 03.

Por cada base: split 75/25 fijo → 3 folds fijos → 18 búsquedas solo con TRAIN →
recién entonces evaluación en TEST → persistencia de resultados y figuras.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.clasificadores.fabrica import FabricaClasificadores
from src.config import (CV_FOLDS, EMBEDDINGS, ENSAMBLES, ESTRATEGIAS_BUSQUEDA,
                        NOMBRES_EMBEDDINGS, NOMBRES_ENSAMBLES, NOMBRES_ESTRATEGIAS,
                        asegurar_directorios)
from src.datos.base import CargadorRostros
from src.datos.division import DivisorEstratificado
from src.datos.lfw import CargadorLFW
from src.datos.olivetti import CargadorOlivetti
from src.embeddings.fabrica import FabricaExtractores
from src.evaluacion.metricas import Evaluador
from src.evaluacion.persistencia import AlmacenResultados, nombre_busqueda
from src.evaluacion.visualizacion import Visualizador, titulo_confusion
from src.modelos import ConjuntoRostros, Particion, ResultadoExperimento
from src.optimizacion import OptimizadorHiperparametros


@dataclass
class BusquedaEntrenada:
    embedding: str
    algoritmo: str
    estrategia: str
    d: int
    busqueda: GridSearchCV | RandomizedSearchCV
    segundos: float


class PipelineExperimentos:
    """Realiza todas las búsquedas de una base antes de consultar TEST."""

    def __init__(
        self,
        divisor: DivisorEstratificado | None = None,
        fabrica_extractores: FabricaExtractores | None = None,
        fabrica_clasificadores: FabricaClasificadores | None = None,
        evaluador: Evaluador | None = None,
        almacen: AlmacenResultados | None = None,
        visualizador: Visualizador | None = None,
    ) -> None:
        self.divisor = divisor or DivisorEstratificado()
        self.fabrica_extractores = fabrica_extractores or FabricaExtractores()
        self.fabrica_clasificadores = fabrica_clasificadores or FabricaClasificadores()
        self.evaluador = evaluador or Evaluador()
        self.almacen = almacen or AlmacenResultados()
        self.visualizador = visualizador or Visualizador()

    def ejecutar_olivetti(self) -> list[ResultadoExperimento]:
        return self.ejecutar_cargador(CargadorOlivetti())

    def ejecutar_lfw(self) -> list[ResultadoExperimento]:
        return self.ejecutar_cargador(CargadorLFW())

    def ejecutar_experimentos(self) -> list[ResultadoExperimento]:
        return self.ejecutar_olivetti() + self.ejecutar_lfw()

    def ejecutar_cargador(self, cargador: CargadorRostros) -> list[ResultadoExperimento]:
        asegurar_directorios()
        resultados = self.ejecutar_conjunto(cargador.cargar())
        self.almacen.consolidar()
        return resultados

    def ejecutar_conjunto(self, conjunto: ConjuntoRostros) -> list[ResultadoExperimento]:
        inicio = datetime.now()
        particion = self.divisor.dividir(conjunto)
        folds = self.divisor.generar_folds(particion)
        self.almacen.guardar_particion(conjunto, particion, folds)

        print(f"== {conjunto.nombre}: TRAIN={len(particion.y_train)}, "
              f"TEST={len(particion.y_test)}, C={conjunto.n_clases}, "
              f"pixeles={conjunto.X.shape[1]} ==", flush=True)

        ganadores = self._entrenar(conjunto, particion, folds)
        resultados = self._evaluar(conjunto, particion, ganadores)

        resumen = self.almacen.guardar_resumen(conjunto.nombre, resultados)
        self.almacen.guardar_entorno(conjunto.nombre, inicio, datetime.now())
        self._figuras(conjunto, particion, resumen, ganadores)
        print(f"Resultados en {self.almacen.dir_base(conjunto.nombre)}", flush=True)
        return resultados

    def _entrenar(self, conjunto: ConjuntoRostros, particion: Particion, folds) -> list[BusquedaEntrenada]:
        optimizador = OptimizadorHiperparametros(folds)
        representaciones = self.fabrica_extractores.para_protocolo(conjunto.n_clases)
        clasificadores = self.fabrica_clasificadores.para_protocolo()
        total = len(EMBEDDINGS) * len(ENSAMBLES) * len(ESTRATEGIAS_BUSQUEDA)
        ganadores: list[BusquedaEntrenada] = []

        for rep in EMBEDDINGS:
            d = self.fabrica_extractores.dimension(rep, conjunto.n_clases)
            for alg in ENSAMBLES:
                pipe = Pipeline([
                    ("embedding", clone(representaciones[rep])),
                    ("clasificador", clone(clasificadores[alg])),
                ])
                for estrategia in ESTRATEGIAS_BUSQUEDA:
                    print(f"[{len(ganadores) + 1}/{total}] {NOMBRES_EMBEDDINGS[rep]} + "
                          f"{NOMBRES_ENSAMBLES[alg]} + {NOMBRES_ESTRATEGIAS[estrategia]}", flush=True)
                    nombre = nombre_busqueda(rep, alg, estrategia)
                    bus, segundos = optimizador.ejecutar(pipe, alg, estrategia,
                                                         particion.X_train, particion.y_train)
                    self.almacen.guardar_cv_results(conjunto.nombre, nombre, bus.cv_results_)
                    ganadores.append(BusquedaEntrenada(rep, alg, estrategia, d, bus, segundos))
                    print(f"    macro-F1 CV={bus.best_score_:.4f}  ({segundos:.1f} s)", flush=True)
        return ganadores

    def _evaluar(self, conjunto: ConjuntoRostros, particion: Particion,
                 ganadores: list[BusquedaEntrenada]) -> list[ResultadoExperimento]:
        """TEST se consulta una sola vez, cuando todas las búsquedas terminaron."""
        resultados = []
        print("== Evaluación final en TEST ==", flush=True)
        for g in ganadores:
            bus = g.busqueda
            medicion = self.evaluador.evaluar(bus.best_estimator_, particion.X_test, particion.y_test)
            i = bus.best_index_
            n_candidatos = len(bus.cv_results_["params"])
            fila = ResultadoExperimento(
                dataset=conjunto.nombre,
                n_clases=conjunto.n_clases,
                embedding=g.embedding,
                algoritmo=g.algoritmo,
                busqueda=g.estrategia,
                d=g.d,
                mejores_parametros=bus.best_params_,
                n_candidatos=n_candidatos,
                n_ajustes_cv=n_candidatos * CV_FOLDS,
                n_reajustes=1,
                f1_cv=float(bus.best_score_),
                de_cv=float(bus.cv_results_["std_test_f1_macro"][i]),
                accuracy_cv=float(bus.cv_results_["mean_test_accuracy"][i]),
                f1_train_cv=float(bus.cv_results_["mean_train_f1_macro"][i]),
                accuracy_test=medicion.accuracy,
                f1_test=medicion.macro_f1,
                errores_test=int((medicion.predicciones != particion.y_test).sum()),
                tiempo_busqueda_s=g.segundos,
                tiempo_prediccion_s=medicion.tiempo_prediccion_s,
            )
            resultados.append(fila)

            nombre = nombre_busqueda(g.embedding, g.algoritmo, g.estrategia)
            self.almacen.guardar_modelo(fila, bus.best_estimator_, conjunto)
            self.almacen.guardar_confusion(conjunto.nombre, nombre, medicion.matriz, medicion.etiquetas)
            self.almacen.guardar_errores(conjunto.nombre, nombre,
                                         self.evaluador.errores_por_identidad(medicion, conjunto.nombres_identidades))
            print(f"  {nombre}: macro-F1 TEST={fila.f1_test:.4f}, accuracy={fila.accuracy_test:.4f}", flush=True)
        return resultados

    def _figuras(self, conjunto, particion, resumen, ganadores) -> None:
        """La confusión se muestra para el pipeline con mejor macro-F1 de CV (no de TEST)."""
        orden = resumen.sort_values(["f1_cv", "busqueda"], ascending=[False, True])
        mejor = orden.iloc[0]
        ganador = next(g for g in ganadores if (g.embedding, g.algoritmo, g.estrategia)
                       == (mejor["embedding"], mejor["algoritmo"], mejor["busqueda"]))
        medicion = self.evaluador.evaluar(ganador.busqueda.best_estimator_, particion.X_test, particion.y_test)
        self.visualizador.generar(conjunto.nombre, resumen, medicion.matriz, titulo_confusion(mejor))
