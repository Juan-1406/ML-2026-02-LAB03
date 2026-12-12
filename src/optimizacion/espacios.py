"""Espacios de hiperparametros fijos del laboratorio"""

from __future__ import annotations
from sklearn.model_selection import ParameterGrid
from src.config import GRID_CANDIDATES

def espacio_hiperparametros(algoritmo: str) -> dict:
    p = "clasificador__"
    
    espacios = {
        "rf": {p + "n_estimators": [100, 200],
               p + "max_depth": [10, 20, None],
               p + "min_samples_leaf": [1, 2]
        },
        "ada": {p + "n_estimators": [100, 200],
                p + "learning_rate": [0.05, 0.1, 1.0],
                p + "estimator__max_depth": [1, 2]
        },
        "gb": {p + "n_estimators": [50, 100],
               p + "learning_rate": [0.05, 0.1],
               p + "max_depth": [1, 2, 3]
        }
    }
    
    if algoritmo not in espacios:
        raise ValueError(f"Ensamble desconocido: {algoritmo}")
    
    espacio = espacios[algoritmo]
    
    if len(ParameterGrid(espacio)) != GRID_CANDIDATES:
        raise ValueError("El espacio debe contener 12 candidatos.")
    
    return espacio