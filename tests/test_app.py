"""La página Streamlit se renderiza sin errores con pipelines ya guardados."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.interfaz import servicio as modulo_servicio  # noqa: E402
from tests.conftest import CargadorSintetico  # noqa: E402

RAIZ = __import__("pathlib").Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def cache_limpia():
    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


@pytest.fixture
def app(ejecucion, monkeypatch):
    almacen = ejecucion["almacen"]
    monkeypatch.setattr(modulo_servicio, "CARGADORES", {"olivetti": CargadorSintetico})
    # La app busca 'olivetti': se renombran los artefactos sintéticos a esa base.
    for carpeta in (almacen.dir_resultados, almacen.dir_modelos):
        origen, destino = carpeta / "sintetico", carpeta / "olivetti"
        if not destino.exists():
            destino.symlink_to(origen, target_is_directory=True)
    monkeypatch.setattr(modulo_servicio, "AlmacenResultados", lambda: almacen)
    return AppTest.from_file(str(RAIZ / "app.py"), default_timeout=60)


def test_app_reconoce_y_muestra_probabilidades(app):
    app.run()
    assert not app.exception, app.exception
    assert any("Acierto" in m.value or "Error" in m.value for m in [*app.success, *app.error])
    assert len(app.metric) >= 3
    app.sidebar.radio[2].set_value("gb").run()   # cambiar de ensamble
    assert not app.exception
    assert len(app.dataframe) >= 2   # probabilidades + tabla de resultados


def test_app_sin_modelos_avisa(monkeypatch, tmp_path):
    from src.evaluacion.persistencia import AlmacenResultados
    vacio = AlmacenResultados(tmp_path / "r", tmp_path / "m")
    monkeypatch.setattr(modulo_servicio, "AlmacenResultados", lambda: vacio)
    app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.warning and "main.py" in app.warning[0].value
