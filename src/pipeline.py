"""Orquestación del protocolo experimental del LAB 03."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.clasificadores.fabrica import FabricaClasificadores
from src.config import ESTRATEGIAS_BUSQUEDA, LDA_MAX_COMPONENTS, PCA_COMPONENTS
from src.datos.division import DivisorEstratificado
from src.datos.lfw import CargadorLFW
from src.datos.olivetti import CargadorOlivetti
from src.embeddings.fabrica import FabricaExtractores
from src.evaluacion.metricas import Evaluador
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

    def __init__(self,
        divisor: DivisorEstratificado | None = None,
        fabrica_extractores: FabricaExtractores | None = None,
        fabrica_clasificadores: FabricaClasificadores | None = None,
        evaluador: Evaluador | None = None
    ) -> None:
        self.divisor = divisor or DivisorEstratificado()
        self.fabrica_extractores = fabrica_extractores or FabricaExtractores()
        self.fabrica_clasificadores = fabrica_clasificadores or FabricaClasificadores()
        self.evaluador = evaluador or Evaluador()

    def ejecutar_olivetti(self) -> list[ResultadoExperimento]:
        return self._ejecutar(CargadorOlivetti().cargar())

    def ejecutar_lfw(self) -> list[ResultadoExperimento]:
        return self._ejecutar(CargadorLFW().cargar())

    def ejecutar_experimentos(self) -> list[ResultadoExperimento]:
        return self.ejecutar_olivetti() + self.ejecutar_lfw()

    def _ejecutar(self, conjunto: ConjuntoRostros) -> list[ResultadoExperimento]:
        
        particion = self.divisor.dividir(conjunto)
        folds = self.divisor.generar_folds(particion)
        
        print(f"== {conjunto.nombre}: "
              f"TRAIN = {len(particion.y_train)}, "
              f"TEST = {len(particion.y_test)}, "
              f"C={conjunto.n_clases} ==", flush=True)

        ganadores = self._entrenar(conjunto, particion, folds)
        return self._evaluar(conjunto, particion, ganadores)

    def _entrenar(self, conjunto, particion, folds) -> list[BusquedaEntrenada]:
        
        optimizador = OptimizadorHiperparametros(folds)
        representaciones = self.fabrica_extractores.para_protocolo(conjunto.n_clases)
        clasificadores = self.fabrica_clasificadores.para_protocolo()
        total = len(representaciones) * len(clasificadores) * len(ESTRATEGIAS_BUSQUEDA)
        ganadores = []
        
        for rep, embedding in representaciones.items():
            d = PCA_COMPONENTS if rep == "pca" else min(LDA_MAX_COMPONENTS, conjunto.n_clases - 1)
            for alg, clasificador in clasificadores.items():
                pipe = Pipeline([
                    ("embedding", clone(embedding)),
                    ("clasificador", clone(clasificador)),
                ])
                
                for estrategia in ESTRATEGIAS_BUSQUEDA:
                    print(f"[{len(ganadores)+1}/{total}] {rep} + {alg} + {estrategia}", flush=True)
                    
                    bus, segundos = optimizador.ejecutar(pipe, alg, estrategia, particion.X_train, particion.y_train)
                    ganador = BusquedaEntrenada(rep, alg, estrategia, d, bus, segundos)
                    ganadores.append(ganador)
                    print(f"  F1 CV={bus.best_score_:.4f} ({segundos:.2f} s)", flush=True)
                    
        return ganadores

    def _evaluar(self, conjunto: ConjuntoRostros, particion: Particion,
                 ganadores: list[BusquedaEntrenada]) -> list[ResultadoExperimento]:
        
        resultados = []
        print("== Evaluación final en TEST ==", flush=True)
        
        for ganador in ganadores:
            bus = ganador.busqueda
            medicion = self.evaluador.evaluar(bus.best_estimator_, particion.X_test, particion.y_test)
            i = bus.best_index_
            
            fila = ResultadoExperimento(
                dataset=conjunto.nombre,
                embedding=ganador.embedding,
                algoritmo=ganador.algoritmo,
                busqueda=ganador.estrategia,
                d=ganador.d,
                mejores_parametros=bus.best_params_,
                n_candidatos=len(bus.cv_results_["params"]),
                f1_cv=float(bus.best_score_),
                de_cv=float(bus.cv_results_["std_test_f1_macro"][i]),
                accuracy_cv=float(bus.cv_results_["mean_test_accuracy"][i]),
                accuracy_test=medicion.accuracy,
                f1_test=medicion.macro_f1,
                tiempo_busqueda_s=ganador.segundos,
                tiempo_prediccion_s=medicion.tiempo_prediccion_s,
            )
            
            resultados.append(fila)
            
            print(f"  {fila.embedding} + {fila.algoritmo} + {fila.busqueda}: "
                  f"F1 TEST={fila.f1_test:.4f}, accuracy={fila.accuracy_test:.4f}", flush=True)
        return resultados