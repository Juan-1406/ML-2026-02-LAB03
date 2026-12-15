"""Persistencia de la evidencia del laboratorio (slides 42 y 49).

Estructura por base de datos:

    data/resultados/<base>/
        resumen_busquedas.csv          una fila por embedding × ensamble × búsqueda
        comparacion_grid_random.csv    calidad y costo de Grid frente a Random
        particion.json                 semillas, índices TRAIN/TEST y folds
        entorno.json                   equipo, versiones y protocolo
        cv_results/<emb>_<alg>_<busq>.csv
        confusion/<emb>_<alg>_<busq>.csv
        errores/<emb>_<alg>_<busq>.csv
    data/modelos/<base>/<emb>_<alg>_<busq>.joblib
    data/resultados/resumen_busquedas.csv y comparacion_grid_random.csv (ambas bases)
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.modelos import ConjuntoRostros, Particion, ResultadoExperimento

PAQUETES = ("scikit-learn", "numpy", "pandas", "joblib", "matplotlib", "streamlit", "python-dotenv")


def nombre_busqueda(embedding: str, algoritmo: str, estrategia: str) -> str:
    return f"{embedding}_{algoritmo}_{estrategia}"


class AlmacenResultados:
    """Escribe y lee los artefactos de una ejecución."""

    def __init__(self, dir_resultados: Path = config.DIR_RESULTADOS,
                 dir_modelos: Path = config.DIR_MODELOS) -> None:
        self.dir_resultados = Path(dir_resultados)
        self.dir_modelos = Path(dir_modelos)

    # ---------- rutas ----------
    def dir_base(self, dataset: str) -> Path:
        return self.dir_resultados / dataset

    def ruta_modelo(self, dataset: str, embedding: str, algoritmo: str, estrategia: str) -> Path:
        return self.dir_modelos / dataset / f"{nombre_busqueda(embedding, algoritmo, estrategia)}.joblib"

    def ruta_resumen(self, dataset: str | None = None) -> Path:
        base = self.dir_base(dataset) if dataset else self.dir_resultados
        return base / "resumen_busquedas.csv"

    def ruta_comparacion(self, dataset: str | None = None) -> Path:
        base = self.dir_base(dataset) if dataset else self.dir_resultados
        return base / "comparacion_grid_random.csv"

    def ruta_particion(self, dataset: str) -> Path:
        return self.dir_base(dataset) / "particion.json"

    def _ruta_detalle(self, dataset: str, carpeta: str, nombre: str) -> Path:
        ruta = self.dir_base(dataset) / carpeta / f"{nombre}.csv"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        return ruta

    # ---------- reproducibilidad ----------
    def guardar_particion(self, conjunto: ConjuntoRostros, particion: Particion,
                          folds: list[tuple[np.ndarray, np.ndarray]]) -> Path:
        datos = {
            "dataset": conjunto.nombre,
            "random_state": config.RANDOM_STATE,
            "test_size": config.TEST_SIZE,
            "cv_folds": config.CV_FOLDS,
            "n_imagenes": int(conjunto.X.shape[0]),
            "n_pixeles": int(conjunto.X.shape[1]),
            "alto": conjunto.alto,
            "ancho": conjunto.ancho,
            "n_clases": conjunto.n_clases,
            "nombres_identidades": list(conjunto.nombres_identidades),
            "indices_train": particion.indices_train.tolist(),
            "indices_test": particion.indices_test.tolist(),
            "folds": [
                {"fold": k + 1, "entrenar": tr.tolist(), "validar": va.tolist()}
                for k, (tr, va) in enumerate(folds)
            ],
            "nota_folds": "Índices relativos al arreglo TRAIN (posición dentro de indices_train).",
        }
        return self._escribir_json(self.ruta_particion(conjunto.nombre), datos)

    def leer_particion(self, dataset: str) -> dict:
        return json.loads(self.ruta_particion(dataset).read_text(encoding="utf-8"))

    def guardar_entorno(self, dataset: str, inicio: datetime, fin: datetime) -> Path:
        datos = describir_entorno()
        datos["ejecucion"] = {
            "inicio": inicio.isoformat(timespec="seconds"),
            "fin": fin.isoformat(timespec="seconds"),
            "duracion_s": round((fin - inicio).total_seconds(), 2),
            "comando": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        }
        return self._escribir_json(self.dir_base(dataset) / "entorno.json", datos)

    # ---------- resultados por búsqueda ----------
    def guardar_cv_results(self, dataset: str, nombre: str, cv_results: dict) -> Path:
        tabla = pd.DataFrame(cv_results)
        tabla["params"] = tabla["params"].map(_texto_parametros)
        ruta = self._ruta_detalle(dataset, "cv_results", nombre)
        tabla.to_csv(ruta, index=False)
        return ruta

    def guardar_confusion(self, dataset: str, nombre: str, matriz: np.ndarray,
                          etiquetas: np.ndarray) -> Path:
        tabla = pd.DataFrame(matriz, index=[f"real_{int(e)}" for e in etiquetas],
                             columns=[f"pred_{int(e)}" for e in etiquetas])
        ruta = self._ruta_detalle(dataset, "confusion", nombre)
        tabla.to_csv(ruta)
        return ruta

    def guardar_errores(self, dataset: str, nombre: str, tabla: pd.DataFrame) -> Path:
        ruta = self._ruta_detalle(dataset, "errores", nombre)
        tabla.to_csv(ruta, index=False)
        return ruta

    def guardar_modelo(self, fila: ResultadoExperimento, pipeline, conjunto: ConjuntoRostros) -> Path:
        ruta = self.ruta_modelo(fila.dataset, fila.embedding, fila.algoritmo, fila.busqueda)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "pipeline": pipeline,
            "dataset": fila.dataset,
            "embedding": fila.embedding,
            "algoritmo": fila.algoritmo,
            "busqueda": fila.busqueda,
            "mejores_parametros": fila.mejores_parametros,
            "f1_cv": fila.f1_cv,
            "f1_test": fila.f1_test,
            "random_state": config.RANDOM_STATE,
            "test_size": config.TEST_SIZE,
            "nombres_identidades": list(conjunto.nombres_identidades),
            "alto": conjunto.alto,
            "ancho": conjunto.ancho,
        }, ruta)
        return ruta

    def cargar_modelo(self, dataset: str, embedding: str, algoritmo: str, estrategia: str) -> dict:
        return joblib.load(self.ruta_modelo(dataset, embedding, algoritmo, estrategia))

    # ---------- tablas resumen ----------
    def guardar_resumen(self, dataset: str, resultados: list[ResultadoExperimento]) -> pd.DataFrame:
        tabla = tabla_resumen(resultados)
        self.dir_base(dataset).mkdir(parents=True, exist_ok=True)
        tabla.to_csv(self.ruta_resumen(dataset), index=False)
        comparar_grid_random(tabla).to_csv(self.ruta_comparacion(dataset), index=False)
        return tabla

    def consolidar(self) -> pd.DataFrame | None:
        """Une los resúmenes de todas las bases ya ejecutadas."""
        bases = sorted((r.parent.name for r in self.dir_resultados.glob("*/resumen_busquedas.csv")),
                       key=lambda d: (config.DATASETS.index(d) if d in config.DATASETS else len(config.DATASETS), d))
        tablas = [pd.read_csv(self.ruta_resumen(d)) for d in bases]
        if not tablas:
            return None
        tabla = pd.concat(tablas, ignore_index=True)
        tabla.to_csv(self.ruta_resumen(), index=False)
        comparar_grid_random(tabla).to_csv(self.ruta_comparacion(), index=False)
        return tabla

    def leer_resumen(self, dataset: str | None = None) -> pd.DataFrame | None:
        ruta = self.ruta_resumen(dataset)
        return pd.read_csv(ruta) if ruta.exists() else None

    @staticmethod
    def _escribir_json(ruta: Path, datos: dict) -> Path:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
        return ruta


def tabla_resumen(resultados: list[ResultadoExperimento]) -> pd.DataFrame:
    filas = []
    for r in resultados:
        fila = asdict(r)
        fila["mejores_parametros"] = _texto_parametros(r.mejores_parametros)
        filas.append(fila)
    return pd.DataFrame(filas)


def comparar_grid_random(resumen: pd.DataFrame) -> pd.DataFrame:
    """Una fila por base × embedding × ensamble: cuánto gana Grid y cuánto ahorra Random."""
    claves = ["dataset", "embedding", "algoritmo"]
    columnas = ["f1_cv", "de_cv", "f1_test", "accuracy_test", "tiempo_busqueda_s",
                "n_candidatos", "mejores_parametros"]
    grid = resumen.loc[resumen["busqueda"] == "grid", claves + columnas]
    azar = resumen.loc[resumen["busqueda"] == "random", claves + columnas]
    tabla = grid.merge(azar, on=claves, how="inner", suffixes=("_grid", "_random"))
    tabla["ganancia_f1_cv"] = tabla["f1_cv_grid"] - tabla["f1_cv_random"]
    tabla["ganancia_f1_test"] = tabla["f1_test_grid"] - tabla["f1_test_random"]
    tabla["ahorro_tiempo_s"] = tabla["tiempo_busqueda_s_grid"] - tabla["tiempo_busqueda_s_random"]
    tabla["ahorro_tiempo_pct"] = 100 * tabla["ahorro_tiempo_s"] / tabla["tiempo_busqueda_s_grid"]
    tabla["mismos_hiperparametros"] = (tabla["mejores_parametros_grid"] == tabla["mejores_parametros_random"])
    tabla["random_encontro_optimo"] = np.isclose(tabla["f1_cv_grid"], tabla["f1_cv_random"], rtol=0, atol=1e-12)
    return tabla


def describir_entorno() -> dict:
    """Equipo y versiones con que se obtuvieron los resultados."""
    versiones = {}
    for paquete in PAQUETES:
        try:
            versiones[paquete] = metadata.version(paquete)
        except metadata.PackageNotFoundError:
            versiones[paquete] = None
    return {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "equipo": {
            "sistema": platform.platform(),
            "arquitectura": platform.machine(),
            "procesador": _procesador(),
            "nucleos_logicos": os.cpu_count(),
            "memoria_gb": _memoria_gb(),
        },
        "python": sys.version.split()[0],
        "versiones": versiones,
        "conda_env": os.getenv("CONDA_DEFAULT_ENV"),
        "protocolo": {
            "random_state": config.RANDOM_STATE,
            "test_size": config.TEST_SIZE,
            "cv_folds": config.CV_FOLDS,
            "pca_components": config.PCA_COMPONENTS,
            "lda_max_components": config.LDA_MAX_COMPONENTS,
            "fisher_pca_components": config.FISHER_PCA_COMPONENTS,
            "grid_candidatos": config.GRID_CANDIDATES,
            "random_n_iter": config.RANDOM_SEARCH_ITERATIONS,
            "n_jobs": config.N_JOBS,
            "scoring": list(config.SCORING),
            "refit": config.REFIT_METRIC,
        },
    }


def _procesador() -> str:
    if platform.system() == "Darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or "desconocido"


def _memoria_gb() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _texto_parametros(parametros: dict) -> str:
    """Parámetros sin el prefijo del pipeline, en JSON estable."""
    limpio = {k.replace("clasificador__", ""): (None if v is None else v)
              for k, v in sorted(parametros.items())}
    return json.dumps(limpio, ensure_ascii=False, default=str)
