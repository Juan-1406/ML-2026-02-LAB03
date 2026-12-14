"""Partición 75/25 y folds: disjuntos, estratificados y reproducibles."""

import numpy as np

from src.config import CV_FOLDS, TEST_SIZE
from src.datos.division import DivisorEstratificado


def test_split_disjunto_y_estratificado(conjunto):
    p = DivisorEstratificado().dividir(conjunto)
    assert np.intersect1d(p.indices_train, p.indices_test).size == 0
    assert len(p.indices_train) + len(p.indices_test) == len(conjunto.y)
    assert len(p.indices_test) == int(np.ceil(TEST_SIZE * len(conjunto.y)))
    # Misma proporción de cada identidad en TEST (estratificado).
    _, por_clase = np.unique(p.y_test, return_counts=True)
    assert por_clase.max() - por_clase.min() <= 1
    np.testing.assert_array_equal(p.X_train, conjunto.X[p.indices_train])
    np.testing.assert_array_equal(p.images_test, conjunto.images[p.indices_test])


def test_split_y_folds_reproducibles(conjunto):
    a, b = DivisorEstratificado(), DivisorEstratificado()
    pa, pb = a.dividir(conjunto), b.dividir(conjunto)
    np.testing.assert_array_equal(pa.indices_test, pb.indices_test)
    for (tra, vaa), (trb, vab) in zip(a.generar_folds(pa), b.generar_folds(pb)):
        np.testing.assert_array_equal(tra, trb)
        np.testing.assert_array_equal(vaa, vab)


def test_folds_cubren_train_sin_solaparse(conjunto):
    divisor = DivisorEstratificado()
    p = divisor.dividir(conjunto)
    folds = divisor.generar_folds(p)
    assert len(folds) == CV_FOLDS
    validaciones = np.concatenate([va for _, va in folds])
    np.testing.assert_array_equal(np.sort(validaciones), np.arange(len(p.y_train)))
    for tr, va in folds:
        assert np.intersect1d(tr, va).size == 0
        # Cada fold de validación contiene todas las identidades (estratificar no separa personas).
        assert set(p.y_train[va]) == set(p.y_train)
