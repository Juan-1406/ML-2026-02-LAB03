"""Ejecución completa del protocolo sobre una base sintética.

Comprueba que las 18 búsquedas terminan, que la evidencia de calidad, costo y
reproducibilidad queda en disco y que los pipelines guardados se pueden usar
sin volver a entrenar.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.config import CV_FOLDS, EMBEDDINGS, ENSAMBLES, ESTRATEGIAS_BUSQUEDA, GRID_CANDIDATES, RANDOM_SEARCH_ITERATIONS
from src.datos.division import DivisorEstratificado
from src.evaluacion.persistencia import comparar_grid_random, nombre_busqueda
from src.optimizacion import OptimizadorHiperparametros
from tests.conftest import CargadorSintetico, fabrica_pequena

BASE = "sintetico"
COMBINACIONES = [(e, a, b) for e in EMBEDDINGS for a in ENSAMBLES for b in ESTRATEGIAS_BUSQUEDA]


def test_dieciocho_busquedas_en_el_resumen(ejecucion):
    resumen = pd.read_csv(ejecucion["almacen"].ruta_resumen(BASE))
    assert len(resumen) == 18
    assert set(zip(resumen.embedding, resumen.algoritmo, resumen.busqueda)) == set(COMBINACIONES)
    columnas = {"f1_cv", "de_cv", "f1_test", "accuracy_test", "tiempo_busqueda_s",
                "tiempo_prediccion_s", "n_candidatos", "n_ajustes_cv", "mejores_parametros"}
    assert columnas <= set(resumen.columns)
    assert resumen[["f1_cv", "f1_test", "accuracy_test"]].apply(lambda c: c.between(0, 1)).all().all()
    assert (resumen.tiempo_busqueda_s > 0).all()
    candidatos = resumen.set_index("busqueda")["n_candidatos"]
    assert (candidatos.loc["grid"] == GRID_CANDIDATES).all()
    assert (candidatos.loc["random"] == RANDOM_SEARCH_ITERATIONS).all()
    assert (resumen.n_ajustes_cv == resumen.n_candidatos * CV_FOLDS).all()


@pytest.mark.parametrize("carpeta", ["cv_results", "confusion", "errores"])
def test_detalle_por_busqueda_en_disco(ejecucion, carpeta):
    base = ejecucion["almacen"].dir_base(BASE) / carpeta
    for combo in COMBINACIONES:
        assert (base / f"{nombre_busqueda(*combo)}.csv").exists()


def test_cv_results_completos_y_grid_iguala_o_supera_a_random(ejecucion):
    base = ejecucion["almacen"].dir_base(BASE) / "cv_results"
    for e in EMBEDDINGS:
        for a in ENSAMBLES:
            grid = pd.read_csv(base / f"{nombre_busqueda(e, a, 'grid')}.csv")
            azar = pd.read_csv(base / f"{nombre_busqueda(e, a, 'random')}.csv")
            assert len(grid) == GRID_CANDIDATES and len(azar) == RANDOM_SEARCH_ITERATIONS
            assert {"mean_test_f1_macro", "std_test_f1_macro", "mean_train_f1_macro",
                    "mean_test_accuracy", "mean_fit_time"} <= set(grid.columns)
            # Random explora un subconjunto del mismo espacio con los mismos folds.
            assert set(azar.params) <= set(grid.params)
            puntajes = grid.set_index("params")["mean_test_f1_macro"]
            np.testing.assert_allclose(azar.set_index("params")["mean_test_f1_macro"],
                                       puntajes.loc[azar.params].values)
            assert grid.mean_test_f1_macro.max() >= azar.mean_test_f1_macro.max() - 1e-12


def test_comparacion_grid_random(ejecucion):
    tabla = pd.read_csv(ejecucion["almacen"].ruta_comparacion(BASE))
    assert len(tabla) == 9
    assert (tabla.ganancia_f1_cv >= -1e-12).all()
    assert {"ahorro_tiempo_s", "ahorro_tiempo_pct", "mismos_hiperparametros","random_encontro_optimo"} <= set(tabla.columns)

    np.testing.assert_array_equal(tabla["random_encontro_optimo"],
                                  np.isclose(tabla["f1_cv_grid"], tabla["f1_cv_random"], rtol=0, atol= 1e-12))


    np.testing.assert_array_equal(tabla["mismos_hiperparametros"],
                                  tabla["mejores_hiperparametros"] == tabla["mejores_parametros_random"])
    
    assert ejecucion["almacen"].ruta_comparacion().exists()


@pytest.mark.parametrize("f1_random, esperado", [(0.8, True), (0.79, False)])
def test_optimo_random_con_parametros_distintos(f1_random, esperado):

    comun = dict(dataset="sintetico", embedding="pca", algoritmo="rf", de_cv=0.01, f1_test=0.75, accuracy_test=0.75)

    resumen = pd.DataFrame([
        dict(comun, busqueda="grid", f1_cv=0.8, tiempo_busqueda_s=2.0, n_candidatos=12, mejores_parametros='{"max_depth": 10}'),
        dict(comun, busqueda="random", f1_cv=f1_random, tiempo_busqueda_s=1.0, n_candidatos=6, mejores_parametros='{"max_depth": 20}')
    ])

    fila = comparar_grid_random(resumen).iloc[0]

    assert not bool(fila["mismos_hiperparametros"])
    assert bool(fila["random_encontro_optimo"]) == esperado


def test_particion_y_entorno_guardados(ejecucion, conjunto):
    almacen = ejecucion["almacen"]
    guardada = almacen.leer_particion(BASE)
    divisor = DivisorEstratificado()
    p = divisor.dividir(conjunto)
    assert guardada["indices_test"] == p.indices_test.tolist()
    assert guardada["random_state"] == 42 and guardada["n_clases"] == conjunto.n_clases
    for fold, (tr, va) in zip(guardada["folds"], divisor.generar_folds(p)):
        assert fold["entrenar"] == tr.tolist() and fold["validar"] == va.tolist()
    entorno = json.loads((almacen.dir_base(BASE) / "entorno.json").read_text())
    assert entorno["versiones"]["scikit-learn"]
    assert entorno["equipo"]["nucleos_logicos"]
    assert entorno["protocolo"]["refit"] == "f1_macro"
    assert entorno["ejecucion"]["duracion_s"] > 0


def test_modelos_guardados_predicen_sin_reentrenar(ejecucion, conjunto):
    almacen = ejecucion["almacen"]
    resumen = pd.read_csv(almacen.ruta_resumen(BASE)).set_index(["embedding", "algoritmo", "busqueda"])
    p = DivisorEstratificado().dividir(conjunto)
    for combo in COMBINACIONES:
        bundle = joblib.load(almacen.ruta_modelo(BASE, *combo))
        pipeline = bundle["pipeline"]
        antes = joblib.hash(pipeline)
        pred = pipeline.predict(p.X_test)
        assert joblib.hash(pipeline) == antes  # predecir no modifica el pipeline
        assert f1_score(p.y_test, pred, average="macro") == pytest.approx(resumen.loc[combo, "f1_test"])
        proba = pipeline.predict_proba(p.X_test)
        assert proba.shape == (len(p.y_test), conjunto.n_clases)
        np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)


def test_errores_por_identidad_suman_los_errores_de_test(ejecucion):
    almacen = ejecucion["almacen"]
    resumen = pd.read_csv(almacen.ruta_resumen(BASE)).set_index(["embedding", "algoritmo", "busqueda"])
    for combo in COMBINACIONES:
        nombre = nombre_busqueda(*combo)
        errores = pd.read_csv(almacen.dir_base(BASE) / "errores" / f"{nombre}.csv")
        confusion = pd.read_csv(almacen.dir_base(BASE) / "confusion" / f"{nombre}.csv", index_col=0)
        assert errores.errores.sum() == resumen.loc[combo, "errores_test"]
        assert confusion.values.sum() == errores.fotos_test.sum()


def test_figuras_generadas(ejecucion):
    carpeta = ejecucion["raiz"] / "figuras" / BASE
    for nombre in ("f1_grid_vs_random.png", "tiempo_grid_vs_random.png", "confusion_mejor_pipeline.png"):
        assert (carpeta / nombre).stat().st_size > 0


def test_busqueda_reproducible(conjunto):
    """Dos ejecuciones con la misma semilla entregan los mismos puntajes y ganador."""
    from sklearn.pipeline import Pipeline
    from src.clasificadores.fabrica import FabricaClasificadores

    divisor = DivisorEstratificado()
    p = divisor.dividir(conjunto)
    puntajes = []
    for _ in range(2):
        pipe = Pipeline([("embedding", fabrica_pequena().crear("pca", conjunto.n_clases)),
                         ("clasificador", FabricaClasificadores().crear("rf"))])
        bus, _ = OptimizadorHiperparametros(divisor.generar_folds(p)).ejecutar(
            pipe, "rf", "random", p.X_train, p.y_train)
        puntajes.append((bus.cv_results_["mean_test_f1_macro"], bus.best_params_))
    np.testing.assert_array_equal(puntajes[0][0], puntajes[1][0])
    assert puntajes[0][1] == puntajes[1][1]
