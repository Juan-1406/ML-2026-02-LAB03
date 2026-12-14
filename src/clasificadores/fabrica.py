"""Random Forest, AdaBoost y Gradient Boosting con los parámetros fijos del laboratorio."""

from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import ENSAMBLES, N_JOBS, RANDOM_STATE

_NOTAS_PROBABILIDAD = {
    "rf": (
        "Random Forest: promedio de las probabilidades de los árboles. En cada árbol, "
        "la probabilidad es la proporción de esa identidad en la hoja alcanzada."
    ),
    "ada": (
        "AdaBoost (SAMME): las puntuaciones vienen de la suma de votos ponderados de los "
        "árboles, normalizada para sumar 1. No es una probabilidad calibrada."
    ),
    "gb": (
        "Gradient Boosting: softmax de la puntuación acumulada de cada identidad "
        "(un árbol por identidad en cada etapa, pérdida log_loss)."
    ),
}


class FabricaClasificadores:
    """Entrega un ensamble nuevo en cada llamada, listo para ``fit``."""

    def crear(self, nombre: str) -> ClassifierMixin:
        if nombre == "rf":
            return RandomForestClassifier(
                bootstrap=True, max_features="sqrt",
                n_jobs=N_JOBS, random_state=RANDOM_STATE,
            )
        if nombre == "ada":
            return AdaBoostClassifier(
                estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                random_state=RANDOM_STATE,
            )
        if nombre == "gb":
            return GradientBoostingClassifier(
                loss="log_loss", subsample=1.0, random_state=RANDOM_STATE,
            )
        raise ValueError(f"Ensamble desconocido: {nombre}")

    def para_protocolo(self) -> dict[str, ClassifierMixin]:
        """Ensambles sin ajustar para el protocolo del LAB03."""
        return {nombre: self.crear(nombre) for nombre in ENSAMBLES}

    @staticmethod
    def nota_probabilidad(nombre: str) -> str:
        """Qué significa el número que muestra la interfaz."""
        if nombre not in _NOTAS_PROBABILIDAD:
            raise ValueError(f"Ensamble desconocido: {nombre}")
        return _NOTAS_PROBABILIDAD[nombre]
