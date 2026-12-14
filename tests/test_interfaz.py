"""El servicio web carga pipelines entrenados y nunca reajusta."""

import numpy as np
import pytest

from src.interfaz.servicio import ModeloNoEntrenado, ServicioReconocimiento
from tests.conftest import CargadorSintetico

BASE = "sintetico"


@pytest.fixture
def servicio(ejecucion):
    return ServicioReconocimiento(almacen=ejecucion["almacen"], cargadores={BASE: CargadorSintetico})


def test_modelos_disponibles(servicio):
    assert len(servicio.modelos_disponibles(BASE)) == 18
    assert servicio.metricas(BASE, "lda", "rf", "grid")["n_candidatos"] == 12


def test_prediccion_con_probabilidades_por_clase(servicio, conjunto):
    n = servicio.n_prueba(BASE)
    assert len(servicio.etiquetas_prueba(BASE)) == n
    aciertos = 0
    for i in range(n):
        pred = servicio.predecir(BASE, "lda", "gb", "grid", i)
        assert len(pred.probabilidades) == conjunto.n_clases
        valores = [v for _, v in pred.probabilidades]
        assert sum(valores) == pytest.approx(1, abs=1e-6)
        assert valores == sorted(valores, reverse=True)
        assert pred.acierto == (pred.identidad_real == pred.identidad_predicha)
        aciertos += pred.acierto
        assert pred.nota_probabilidad
    assert aciertos > 0
    assert servicio.imagen_prueba(BASE, 0).shape == (conjunto.alto, conjunto.ancho)


def test_no_entrena_si_falta_el_modelo(servicio, ejecucion):
    ruta = ejecucion["almacen"].ruta_modelo(BASE, "pca", "ada", "random")
    respaldo = ruta.read_bytes()
    ruta.unlink()
    try:
        with pytest.raises(ModeloNoEntrenado):
            servicio.predecir(BASE, "pca", "ada", "random", 0)
        assert not ruta.exists()
    finally:
        ruta.write_bytes(respaldo)


def test_indice_fuera_de_rango(servicio):
    with pytest.raises(IndexError):
        servicio.predecir(BASE, "pca", "rf", "grid", 10_000)
