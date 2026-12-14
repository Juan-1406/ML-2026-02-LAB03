"""Contratos de datos del laboratorio."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConjuntoRostros:
    """Fotografías, matriz de píxeles y etiquetas de identidad, alineadas."""

    nombre: str
    images: np.ndarray
    X: np.ndarray
    y: np.ndarray
    nombres_identidades: list[str]
    alto: int
    ancho: int

    @property
    def n_clases(self) -> int:
        return int(np.unique(self.y).size)


@dataclass
class Particion:
    """TRAIN y TEST disjuntos. Las imágenes siguen el mismo orden que X e y."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    images_train: np.ndarray
    images_test: np.ndarray
    indices_train: np.ndarray
    indices_test: np.ndarray


@dataclass
class ResultadoExperimento:
    """Una fila por dataset, embedding, ensamble y búsqueda."""

    dataset: str
    n_clases: int
    embedding: str
    algoritmo: str
    busqueda: str
    d: int
    mejores_parametros: dict
    n_candidatos: int
    n_ajustes_cv: int
    n_reajustes: int
    f1_cv: float
    de_cv: float
    accuracy_cv: float
    f1_train_cv: float
    accuracy_test: float
    f1_test: float
    errores_test: int
    tiempo_busqueda_s: float
    tiempo_prediccion_s: float


@dataclass
class ResultadoClasificacion:
    """Métricas de TEST de un pipeline previamente ajustado."""

    accuracy: float
    macro_f1: float
    tiempo_prediccion_s: float
    predicciones: np.ndarray
    matriz: np.ndarray
    etiquetas: np.ndarray


@dataclass
class Prediccion:
    """Identidad asignada a una fotografía que no entró al entrenamiento."""

    indice: int
    identidad_real: int
    identidad_predicha: int
    nombre_real: str
    nombre_predicho: str
    probabilidad: float
    acierto: bool
    probabilidades: list[tuple[str, float]] = field(default_factory=list)
    nota_probabilidad: str = ""
