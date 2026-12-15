"""Busqueda de hiperparametros utilizando solo TRAIN"""

from __future__ import annotations
from time import perf_counter
import numpy as np

from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.config import (CV_FOLDS, N_JOBS, RANDOM_SEARCH_ITERATIONS,
                        RANDOM_STATE, REFIT_METRIC, SCORING)
                    
from src.optimizacion.espacios import espacio_hiperparametros

class OptimizadorHiperparametros:
    """Reutiliza los mismos folds en todas las busquedas."""
    
    def __init__(self, cv_folds: list[tuple[np.ndarray, np.ndarray]]) -> None:
        if len(cv_folds) != CV_FOLDS:
            raise ValueError(f"Se requieren {CV_FOLDS} folds.")
        
        self.cv_folds = cv_folds


    def crear(self, pipeline: Pipeline, algoritmo: str, estrategia: str) -> GridSearchCV | RandomizedSearchCV:
        espacio = espacio_hiperparametros(algoritmo)
        
        comun = dict(
            cv=self.cv_folds,
            scoring=SCORING,
            refit=REFIT_METRIC,
            n_jobs=N_JOBS,
            return_train_score=True,
            error_score="raise"
        )
        
        if estrategia == "grid":
            return GridSearchCV(clone(pipeline), espacio, **comun)
        
        if estrategia == "random":
            return RandomizedSearchCV(clone(pipeline), espacio,
                                      n_iter=RANDOM_SEARCH_ITERATIONS,
                                      random_state=RANDOM_STATE, **comun)
        
        raise ValueError(f"Estrategia desconocida: {estrategia}")
    
    def ejecutar(self, pipeline: Pipeline, algoritmo: str, estrategia: str,
                 X_train: np.ndarray, y_train: np.ndarray) -> tuple[GridSearchCV | RandomizedSearchCV, float]:
        
        """Devuelve la búsqueda ajustada y su tiempo total."""
        
        busqueda = self.crear(pipeline, algoritmo, estrategia)
        
        inicio = perf_counter()
        busqueda.fit(X_train, y_train)
        segundos = perf_counter() - inicio
        return busqueda, segundos