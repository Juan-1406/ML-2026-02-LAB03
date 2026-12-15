#!/usr/bin/env python3
"""Orquestador de experimentos (punto de entrada).

Uso (con el entorno conda activado):

    python main.py olivetti       # 18 búsquedas sobre Olivetti
    python main.py lfw            # 18 búsquedas sobre LFW
    python main.py experimentos   # Olivetti y LFW (36 búsquedas)
    python main.py resumen        # muestra la comparación Grid vs Random ya guardada
    python main.py figuras        # regenera las figuras desde los CSV (sin entrenar)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permite `python main.py` sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from src.evaluacion.persistencia import AlmacenResultados  # noqa: E402
from src.pipeline import PipelineExperimentos  # noqa: E402


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ensambles y búsqueda de hiperparámetros (LAB03).")
    parser.add_argument("etapa", choices=["olivetti", "lfw", "experimentos", "resumen", "figuras"],
                        help="Base a evaluar; 'experimentos' ejecuta ambas; 'resumen' solo imprime resultados.")
    return parser


def imprimir_resumen(almacen: AlmacenResultados) -> None:
    tabla = almacen.consolidar()
    if tabla is None:
        print("Aún no hay resultados. Ejecute `python main.py experimentos`.")
        return
    columnas = ["dataset", "embedding", "algoritmo", "busqueda", "f1_cv", "de_cv",
                "f1_test", "accuracy_test", "tiempo_busqueda_s"]
    with pd.option_context("display.width", 160, "display.max_rows", 100, "display.precision", 4):
        print(tabla[columnas].to_string(index=False))
        comparacion = pd.read_csv(almacen.ruta_comparacion())
        print("\nGrid frente a Random:")
        print(comparacion[["dataset", "embedding", "algoritmo", "ganancia_f1_cv", "ganancia_f1_test",
                           "ahorro_tiempo_s", "ahorro_tiempo_pct", "mismos_hiperparametros","random_encontro_optimo"]].to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    almacen = AlmacenResultados()
    if args.etapa == "figuras":
        from src.config import DATASETS
        from src.evaluacion.visualizacion import Visualizador
        for dataset in DATASETS:
            for ruta in Visualizador().desde_disco(dataset, almacen):
                print(ruta)
        return 0
    if args.etapa == "resumen":
        imprimir_resumen(almacen)
        return 0
    pipeline = PipelineExperimentos(almacen=almacen)
    acciones = {
        "olivetti": pipeline.ejecutar_olivetti,
        "lfw": pipeline.ejecutar_lfw,
        "experimentos": pipeline.ejecutar_experimentos,
    }
    acciones[args.etapa]()
    imprimir_resumen(almacen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
