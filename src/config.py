"""Rutas y constantes compartidas del laboratorio.

Toda ruta se calcula desde la raíz del repositorio para que el pipeline
funcione igual si se ejecuta `python main.py` desde cualquier cwd.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Raíz del repositorio (un nivel sobre src/).
RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

DATA_DIR = RAIZ / "data"
DIR_RESULTADOS = DATA_DIR / "resultados"
DIR_MODELOS = DATA_DIR / "modelos"
DIR_FIGURAS = RAIZ / "figuras"

_cache = os.getenv("SKLEARN_DATA_HOME", "data/cache").strip() or "data/cache"
DIR_CACHE = Path(_cache) if Path(_cache).is_absolute() else RAIZ / _cache

# Protocolo del LAB03
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.25"))
CV_FOLDS = 3

# LFW: como en el LAB02
LFW_MIN_FOTOS = 20
LFW_MAX_IDENTIDADES = 50
LFW_RESIZE = 0.5

# Representaciones con dimensión fija
PCA_COMPONENTS = 20
LDA_MAX_COMPONENTS = 20
FISHER_PCA_COMPONENTS = 100

# Búsqueda de hiperparámetros
GRID_CANDIDATES = 12
RANDOM_SEARCH_ITERATIONS = 6
N_JOBS = 1

SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy"}
REFIT_METRIC = "f1_macro"

DATASETS = ("olivetti", "lfw")
EMBEDDINGS = ("pca", "lda", "fisherfaces")
ENSAMBLES = ("rf", "ada", "gb")
ESTRATEGIAS_BUSQUEDA = ("grid", "random")

NOMBRES_EMBEDDINGS = {"pca": "PCA", "lda": "LDA", "fisherfaces": "Fisherfaces"}
NOMBRES_ENSAMBLES = {"rf": "Random Forest", "ada": "AdaBoost", "gb": "Gradient Boosting"}
NOMBRES_ESTRATEGIAS = {"grid": "GridSearchCV", "random": "RandomizedSearchCV"}
NOMBRES_DATASETS = {"olivetti": "Olivetti", "lfw": "LFW"}


def asegurar_directorios() -> None:
    """Crea caché, modelos, resultados y figuras si todavía no existen."""
    for ruta in (DIR_CACHE, DIR_MODELOS, DIR_RESULTADOS, DIR_FIGURAS):
        ruta.mkdir(parents=True, exist_ok=True)
