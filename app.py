#!/usr/bin/env python3
"""Interfaz web: reconocer fotografías de TEST con los pipelines entrenados por ``main.py``.

Uso (con el entorno conda activado y después de ``python main.py experimentos``):

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from threading import Lock
from src.pipeline import PipelineExperimentos

sys.path.insert(0, str(Path(__file__).resolve().parent))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (DIR_FIGURAS, EMBEDDINGS, ENSAMBLES, ESTRATEGIAS_BUSQUEDA, NOMBRES_DATASETS,
                        NOMBRES_EMBEDDINGS, NOMBRES_ENSAMBLES, NOMBRES_ESTRATEGIAS)
from src.interfaz.servicio import ModeloNoEntrenado, ServicioReconocimiento

st.set_page_config(page_title="Ensambles faciales · LAB03", layout="wide")

COLOR_PREDICHA = "#257de0"
COLOR_REAL = "#00b894"
COLOR_OTRA = "#c9c9c9"
TOP_GRAFICO = 10


@st.cache_resource
def obtener_servicio() -> ServicioReconocimiento:
    return ServicioReconocimiento()

@st.cache_resource
def bloqueo_entrenamiento():
    return Lock()

@st.cache_data(show_spinner=False)
def predicciones_test(dataset: str, embedding: str, algoritmo: str, estrategia: str) -> list[bool]:
    """Acierto de cada foto de TEST (solo predice; no reajusta)."""
    servicio = obtener_servicio()
    return [servicio.predecir(dataset, embedding, algoritmo, estrategia, i).acierto
            for i in range(servicio.n_prueba(dataset))]


def main() -> None:
    servicio = obtener_servicio()

    st.title("Reconocimiento facial con embeddings y ensambles")

    bases = list(servicio.cargadores)

    with st.sidebar:
        st.header("Modelo")

        dataset = st.radio(
            "Base", bases,
            format_func=lambda d: NOMBRES_DATASETS.get(d, d),
            horizontal=True
        )

        embedding = st.radio(
            "Representación", EMBEDDINGS,
            format_func=NOMBRES_EMBEDDINGS.get
        )

        algoritmo = st.radio(
            "Ensamble", ENSAMBLES,
            format_func=NOMBRES_ENSAMBLES.get
        )

        estrategia = st.radio(
            "Búsqueda de hiperparámetros",
            ESTRATEGIAS_BUSQUEDA,
            format_func=NOMBRES_ESTRATEGIAS.get
        )

    total_modelos = (
        len(EMBEDDINGS)
        * len(ENSAMBLES)
        * len(ESTRATEGIAS_BUSQUEDA)
    )

    with bloqueo_entrenamiento():
        if (
            dataset not in servicio.bases_disponibles()
            or len(servicio.modelos_disponibles(dataset)) != total_modelos
            or servicio.resumen(dataset) is None
        ):
            with st.spinner(
                f"Entrenando los modelos de {dataset}. "
                "Esto puede tardar varios minutos..."
            ):
                pipeline = PipelineExperimentos(
                    almacen=servicio.almacen
                )
                pipeline.ejecutar_cargador(
                    servicio.cargadores[dataset]()
                )
                st.cache_data.clear()

    with st.spinner("Cargando fotografías de TEST..."):
        etiquetas = servicio.etiquetas_prueba(dataset)

    pestana_reconocer, pestana_resultados = st.tabs([
        "Reconocer una foto de TEST",
        "Resultados de la base"
    ])

    with pestana_reconocer:
        reconocer(
            servicio, dataset, embedding,
            algoritmo, estrategia, etiquetas
        )

    with pestana_resultados:
        resultados(servicio, dataset)


def reconocer(servicio: ServicioReconocimiento, dataset: str, embedding: str, algoritmo: str,
              estrategia: str, etiquetas: list[str]) -> None:
    aciertos = predicciones_test(dataset, embedding, algoritmo, estrategia)
    filtro = st.segmented_control(
        "Fotografías", ["Todas", "Aciertos", "Errores"], default="Todas",
        help="Filtra las fotos de TEST según lo que predice este pipeline.",
    ) or "Todas"
    opciones = [i for i, ok in enumerate(aciertos)
                if filtro == "Todas" or (filtro == "Aciertos") == ok]
    st.caption(f"{sum(aciertos)} de {len(aciertos)} fotografías de TEST bien reconocidas por este pipeline.")
    if not opciones:
        st.info("No hay fotografías en esta categoría.")
        return
    indice = st.selectbox("Fotografía de TEST", opciones, format_func=lambda i: etiquetas[i])

    try:
        prediccion = servicio.predecir(dataset, embedding, algoritmo, estrategia, indice)
    except ModeloNoEntrenado as error:
        st.error(str(error))
        return

    columna_foto, columna_resultado = st.columns([1, 2], gap="large")
    with columna_foto:
        st.image(ampliar(servicio.imagen_prueba(dataset, indice)), clamp=True,
                 caption=f"Identidad real: {prediccion.nombre_real}", width="stretch")

    with columna_resultado:
        if prediccion.acierto:
            st.success(f"Acierto: el pipeline reconoce a **{prediccion.nombre_real}**.")
        else:
            st.error(f"Error: el pipeline predice **{prediccion.nombre_predicho}**, "
                     f"pero la foto es de **{prediccion.nombre_real}**.")
        real, predicha, probabilidad = st.columns(3)
        real.metric("Identidad real", prediccion.nombre_real)
        predicha.metric("Identidad predicha", prediccion.nombre_predicho)
        probabilidad.metric("Probabilidad de la predicha", f"{prediccion.probabilidad:.1%}")

        metricas = servicio.metricas(dataset, embedding, algoritmo, estrategia)
        if metricas:
            cv, test, tiempo, candidatos = st.columns(4)
            cv.metric("Macro-F1 CV", f"{metricas['f1_cv']:.3f}", help=f"± {metricas['de_cv']:.3f} (DE en 3 folds)")
            test.metric("Macro-F1 TEST", f"{metricas['f1_test']:.3f}")
            tiempo.metric("Tiempo de búsqueda", f"{metricas['tiempo_busqueda_s']:.1f} s")
            candidatos.metric("Candidatos evaluados", int(metricas["n_candidatos"]))
            st.caption(f"Mejores hiperparámetros: `{metricas['mejores_parametros']}`")

    st.subheader("Probabilidades por identidad")
    st.caption(prediccion.nota_probabilidad)
    tabla = pd.DataFrame(prediccion.probabilidades, columns=["identidad", "probabilidad"])
    tabla["papel"] = np.where(tabla["identidad"] == prediccion.nombre_predicho, "Predicha",
                              np.where(tabla["identidad"] == prediccion.nombre_real, "Real", "Otra"))
    grafico, lista = st.columns([3, 2], gap="large")
    with grafico:
        st.altair_chart(grafico_probabilidades(tabla), width="stretch")
    with lista:
        st.dataframe(
            tabla.drop(columns="papel"), hide_index=True, width="stretch", height=360,
            column_config={
                "identidad": st.column_config.TextColumn("Identidad"),
                "probabilidad": st.column_config.ProgressColumn(
                    "Probabilidad", format="percent", min_value=0.0, max_value=1.0),
            },
        )


def grafico_probabilidades(tabla: pd.DataFrame) -> alt.Chart:
    """Las identidades más probables; si la real queda fuera del top, se agrega igual."""
    top = tabla.head(TOP_GRAFICO)
    if "Real" in set(tabla["papel"]) and "Real" not in set(top["papel"]):
        top = pd.concat([top, tabla[tabla["papel"] == "Real"]])
    escala = alt.Scale(domain=["Predicha", "Real", "Otra"], range=[COLOR_PREDICHA, COLOR_REAL, COLOR_OTRA])
    return (
        alt.Chart(top)
        .mark_bar(cornerRadiusEnd=4, height={"band": 0.75})
        .encode(
            x=alt.X("probabilidad:Q", title="Probabilidad", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, max(0.05, float(top["probabilidad"].max()))])),
            y=alt.Y("identidad:N", sort="-x", title=None),
            color=alt.Color("papel:N", scale=escala, legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("identidad:N", title="Identidad"),
                     alt.Tooltip("probabilidad:Q", title="Probabilidad", format=".1%"),
                     alt.Tooltip("papel:N", title="Papel")],
        )
        .properties(height=max(220, 28 * len(top)))
    )


def resultados(servicio: ServicioReconocimiento, dataset: str) -> None:
    resumen = servicio.resumen(dataset)
    if resumen is None:
        st.info("No hay resumen guardado para esta base.")
        return
    st.caption(f"{NOMBRES_DATASETS.get(dataset, dataset)}: C = {int(resumen['n_clases'].iloc[0])} identidades. "
               "La selección usa macro-F1 de CV; TEST solo evalúa.")
    vista = resumen.assign( embedding=resumen["embedding"].map(NOMBRES_EMBEDDINGS), algoritmo=resumen["algoritmo"].map(NOMBRES_ENSAMBLES), 
        busqueda=resumen["busqueda"].map(NOMBRES_ESTRATEGIAS),
    )[["embedding", "algoritmo", "busqueda", "f1_cv", "de_cv", "f1_test", "accuracy_test",
       "tiempo_busqueda_s", "n_candidatos", "mejores_parametros"]]
    st.dataframe(vista, hide_index=True, width="stretch", column_config={
        "embedding": "Representación", "algoritmo": "Ensamble", "busqueda": "Búsqueda",
        "f1_cv": st.column_config.NumberColumn("Macro-F1 CV", format="%.3f"),
        "de_cv": st.column_config.NumberColumn("DE CV", format="%.3f"),
        "f1_test": st.column_config.NumberColumn("Macro-F1 TEST", format="%.3f"),
        "accuracy_test": st.column_config.NumberColumn("Accuracy TEST", format="%.3f"),
        "tiempo_busqueda_s": st.column_config.NumberColumn("Búsqueda (s)", format="%.1f"),
        "n_candidatos": "Candidatos", "mejores_parametros": "Mejores hiperparámetros",
    })
    for nombre, titulo in [("f1_grid_vs_random.png", "Calidad: Grid frente a Random"),
                           ("tiempo_grid_vs_random.png", "Costo: Grid frente a Random"),
                           ("confusion_mejor_pipeline.png", "Confusión del mejor pipeline según CV")]:
        ruta = DIR_FIGURAS / dataset / nombre
        if ruta.exists():
            st.markdown(f"**{titulo}**")
            st.image(str(ruta), width="stretch")


def ampliar(imagen: np.ndarray, factor: int = 4) -> np.ndarray:
    """Agranda la foto sin suavizar para que se vea nítida en pantalla."""
    return np.kron(imagen, np.ones((factor, factor)))


main()
