"""Fixtures comunes: una base sintética pequeña y una ejecución completa del protocolo.

La base sintética imita el contrato de Olivetti/LFW (images, X, y, nombres) pero
con pocas fotos y píxeles, para que las 18 búsquedas terminen en segundos.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datos.base import CargadorRostros, validar_conjunto  # noqa: E402
from src.embeddings.fabrica import FabricaExtractores  # noqa: E402
from src.evaluacion.persistencia import AlmacenResultados  # noqa: E402
from src.evaluacion.visualizacion import Visualizador  # noqa: E402
from src.modelos import ConjuntoRostros  # noqa: E402
from src.pipeline import PipelineExperimentos  # noqa: E402

N_CLASES = 4
FOTOS_POR_CLASE = 24
ALTO, ANCHO = 8, 8


class CargadorSintetico(CargadorRostros):
    """Rostros de mentira: un prototipo por identidad más ruido."""

    nombre = "sintetico"

    def cargar(self) -> ConjuntoRostros:
        rng = np.random.RandomState(0)
        prototipos = rng.rand(N_CLASES, ALTO * ANCHO)
        y = np.repeat(np.arange(N_CLASES), FOTOS_POR_CLASE)
        X = np.clip(prototipos[y] + 0.25 * rng.randn(len(y), ALTO * ANCHO), 0, 1)
        orden = rng.permutation(len(y))
        X, y = X[orden], y[orden]
        conjunto = ConjuntoRostros(
            nombre=self.nombre,
            images=X.reshape(-1, ALTO, ANCHO),
            X=X,
            y=y,
            nombres_identidades=[f"Persona {i}" for i in range(N_CLASES)],
            alto=ALTO,
            ancho=ANCHO,
        )
        validar_conjunto(conjunto)
        return conjunto


def fabrica_pequena() -> FabricaExtractores:
    """Mismas representaciones, con dimensiones que caben en 48 fotos por fold."""
    return FabricaExtractores(pca_components=5, lda_max_components=20, fisher_pca_components=10)


@pytest.fixture(scope="session")
def conjunto() -> ConjuntoRostros:
    return CargadorSintetico().cargar()


@pytest.fixture(scope="session")
def ejecucion(tmp_path_factory):
    """Corre las 18 búsquedas una sola vez y comparte los artefactos entre pruebas."""
    raiz = tmp_path_factory.mktemp("lab03")
    almacen = AlmacenResultados(raiz / "resultados", raiz / "modelos")
    pipeline = PipelineExperimentos(
        fabrica_extractores=fabrica_pequena(),
        almacen=almacen,
        visualizador=Visualizador(raiz / "figuras"),
    )
    resultados = pipeline.ejecutar_cargador(CargadorSintetico())
    return {"raiz": raiz, "almacen": almacen, "resultados": resultados, "pipeline": pipeline}
