"""SVM, k-NN y árbol con los mismos hiperparámetros en todo el laboratorio."""

from __future__ import annotations

import warnings

from sklearn.base import ClassifierMixin
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier

from src.config import CLASIFICADORES, ENSAMBLES, N_JOBS, RANDOM_STATE

# scikit-learn 1.9 depreca probability=True dentro de fit.
# El aviso se silencia solo para ese mensaje: predict debe seguir el margen.
# CalibratedClassifierCV cambia la identidad elegida.
warnings.filterwarnings(
    "ignore",
    message=r"The `probability` parameter was deprecated",
    category=FutureWarning,
)


class FabricaClasificadores:
    """Entrega un clasificador nuevo en cada llamada, listo para ``fit``."""

    def disponibles(self) -> tuple[str, ...]:
        return CLASIFICADORES

    def crear(self, nombre: str) -> ClassifierMixin:
        #Clasificadores del LAB03
        
        if nombre == "rf":
            return RandomForestClassifier(
                bootstrap=True, max_features="sqrt",
                n_jobs=N_JOBS, random_state=RANDOM_STATE
            )
            
        if nombre == "ada":
            return AdaBoostClassifier(
                estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                random_state=RANDOM_STATE
            )
        
        if nombre == "gb":
            return GradientBoostingClassifier(
                loss="log_loss", subsample=1.0, random_state=RANDOM_STATE
            )
        
        # Clasificadores LAB02: Conservar temporalmente
        
        if nombre == "svm":
            return SVC(
                kernel="linear", C=1.0,
                probability=True, random_state=RANDOM_STATE,
            )

        if nombre == "knn":
            return KNeighborsClassifier(n_neighbors=3)

        if nombre == "arbol":
            return DecisionTreeClassifier(
                max_depth=8,
                random_state=RANDOM_STATE,
            )
        
        raise ValueError(f"Clasificador desconocido: {nombre}")

    def parametros(self, nombre: str) -> str:
        texto = {
            "svm": "kernel=linear, C=1.0, probability=True",
            "knn": "n_neighbors=3, metric=euclidean",
            "arbol": "max_depth=8, criterion=gini",
        }
        if nombre not in texto:
            raise ValueError(f"Clasificador desconocido: {nombre}")
        return texto[nombre]

    def nota_probabilidad(self, nombre: str) -> str:
        """Qué significa el número que muestra la interfaz."""
        notas = {
            "svm": (
                "SVM lineal: probabilidad calibrada (escalado de Platt) "
                "a partir del margen. No es una frecuencia de votos."
            ),
            "knn": (
                "k-NN con k=3: la probabilidad es la fracción de vecinos "
                "más cercanos que votan por esa identidad."
            ),
            "arbol": (
                "Árbol con profundidad máxima 8: la probabilidad es la "
                "proporción de esa identidad en la hoja alcanzada."
            ),
        }
        if nombre not in notas:
            raise ValueError(f"Clasificador desconocido: {nombre}")
        return notas[nombre]
    
    def para_protocolo(self) -> dict[str, ClassifierMixin]:
        """Ensambles sin ajustar para el protocolo del LAB03"""
        
        return {nombre: self.crear(nombre) for nombre in ENSAMBLES}
