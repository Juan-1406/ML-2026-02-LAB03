"""Evaluación final de pipeline ya ajustados (nunca entrena)."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from src.modelos import ResultadoClasificacion


class Evaluador:
    
    def evaluar(self, pipeline: Pipeline, X_test: np.ndarray, y_test: np.ndarray) -> ResultadoClasificacion:
        
        check_is_fitted(pipeline)
        etiquetas = np.asarray(pipeline.classes_)
        
        inicio = perf_counter()
        predicciones = np.asarray(pipeline.predict(X_test))
        segundos = perf_counter() - inicio
        
        if predicciones.shape != y_test.shape:
            raise ValueError("Las predicciones no coinciden con las etiquetas TEST.")
        
        return ResultadoClasificacion(
            accuracy=float(accuracy_score(y_test, predicciones)),
            macro_f1=float(f1_score(y_test, predicciones, labels=etiquetas, average="macro", zero_division=0)),
            tiempo_prediccion_s=segundos,
            predicciones=predicciones,
            matriz=confusion_matriz(y_test, predicciones, labels=etiquetas),
            etiquetas=etiquetas
        )
