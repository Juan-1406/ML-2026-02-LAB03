"""Espacios, representaciones y búsquedas configurados como exige el laboratorio."""

import pytest
from sklearn.model_selection import ParameterGrid, ParameterSampler

from src.clasificadores.fabrica import FabricaClasificadores
from src.config import (ENSAMBLES, GRID_CANDIDATES, RANDOM_SEARCH_ITERATIONS, RANDOM_STATE,
                        REFIT_METRIC, SCORING)
from src.embeddings.fabrica import FabricaExtractores
from src.optimizacion import espacio_hiperparametros


def test_refit_es_una_metrica_del_scoring():
    assert REFIT_METRIC in SCORING
    assert SCORING[REFIT_METRIC] == "f1_macro"


@pytest.mark.parametrize("algoritmo", ENSAMBLES)
def test_espacio_de_doce_y_random_toma_seis_de_el(algoritmo):
    espacio = espacio_hiperparametros(algoritmo)
    grid = list(ParameterGrid(espacio))
    assert len(grid) == GRID_CANDIDATES
    muestra = list(ParameterSampler(espacio, n_iter=RANDOM_SEARCH_ITERATIONS, random_state=RANDOM_STATE))
    assert len(muestra) == RANDOM_SEARCH_ITERATIONS
    assert all(m in grid for m in muestra)
    assert len({tuple(sorted(m.items(), key=str)) for m in muestra}) == RANDOM_SEARCH_ITERATIONS


def test_representaciones_fijas():
    fabrica = FabricaExtractores()
    olivetti = fabrica.para_protocolo(40)
    assert olivetti["pca"].n_components == 20 and olivetti["pca"].svd_solver == "full"
    assert olivetti["lda"].n_components == 20 and olivetti["lda"].solver == "svd"
    fisher = olivetti["fisherfaces"]
    assert fisher.named_steps["pca"].n_components == 100
    assert fisher.named_steps["pca"].svd_solver == "full"
    assert fabrica.dimension("lda", 10) == 9  # min(20, C-1)


def test_ensambles_con_parametros_fijos():
    fabrica = FabricaClasificadores()
    rf = fabrica.crear("rf")
    assert rf.bootstrap and rf.max_features == "sqrt" and rf.random_state == 42
    ada = fabrica.crear("ada")
    assert ada.random_state == 42 and ada.estimator.random_state == 42
    gb = fabrica.crear("gb")
    assert gb.loss == "log_loss" and gb.subsample == 1.0 and gb.random_state == 42
    with pytest.raises(ValueError):
        fabrica.crear("svm")
