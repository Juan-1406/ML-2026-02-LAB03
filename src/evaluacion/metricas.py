"""Evaluación final de pipelines ya ajustados (nunca entrena)."""

from __future__ import annotations

from time import process_time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.modelos import ResultadoClasificacion


class Evaluador:

    def evaluar(self, pipeline: Pipeline, X_test: np.ndarray, y_test: np.ndarray) -> ResultadoClasificacion:
        check_is_fitted(pipeline)
        etiquetas = np.asarray(pipeline.classes_)

        inicio = process_time()
        predicciones = np.asarray(pipeline.predict(X_test))
        segundos = process_time() - inicio

        if predicciones.shape != y_test.shape:
            raise ValueError("Las predicciones no coinciden con las etiquetas TEST.")

        return ResultadoClasificacion(
            accuracy=float(accuracy_score(y_test, predicciones)),
            macro_f1=float(f1_score(y_test, predicciones, labels=etiquetas, average="macro", zero_division=0)),
            tiempo_prediccion_s=segundos,
            predicciones=predicciones,
            matriz=confusion_matrix(y_test, predicciones, labels=etiquetas),
            etiquetas=etiquetas,
        )

    @staticmethod
    def errores_por_identidad(resultado: ResultadoClasificacion, nombres: list[str]) -> pd.DataFrame:
        """Una fila por identidad: fotos de TEST, aciertos, errores y con quién se confunde más."""
        matriz = resultado.matriz.astype(int)
        etiquetas = resultado.etiquetas
        aciertos = np.diag(matriz)
        n_reales = matriz.sum(axis=1)
        n_predichas = matriz.sum(axis=0)
        recall = np.divide(aciertos, n_reales, out=np.zeros(len(aciertos)), where=n_reales > 0)
        precision = np.divide(aciertos, n_predichas, out=np.zeros(len(aciertos)), where=n_predichas > 0)
        suma = precision + recall
        f1 = np.divide(2 * precision * recall, suma, out=np.zeros(len(aciertos)), where=suma > 0)
        fuera_diagonal = matriz.copy()
        np.fill_diagonal(fuera_diagonal, 0)

        def nombre(identidad: int) -> str:
            return nombres[identidad] if 0 <= identidad < len(nombres) else str(identidad)

        filas = []
        for i, identidad in enumerate(etiquetas):
            j = int(np.argmax(fuera_diagonal[i]))
            veces = int(fuera_diagonal[i, j])
            filas.append({
                "id": int(identidad),
                "identidad": nombre(int(identidad)),
                "fotos_test": int(n_reales[i]),
                "aciertos": int(aciertos[i]),
                "errores": int(n_reales[i] - aciertos[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "mas_confundida_con": nombre(int(etiquetas[j])) if veces else "",
                "veces_confundida": veces,
            })
        return pd.DataFrame(filas)
