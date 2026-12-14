"""Figuras para el informe: Grid frente a Random y la confusión del mejor pipeline."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (DIR_FIGURAS, EMBEDDINGS, ENSAMBLES, NOMBRES_DATASETS,
                        NOMBRES_EMBEDDINGS, NOMBRES_ENSAMBLES)

# Paleta categórica validada (slots 1 y 2): una identidad fija por estrategia.
COLORES = {"grid": "#257de0", "random": "#f47230"}
ETIQUETAS = {"grid": "GridSearchCV (12)", "random": "RandomizedSearchCV (6)"}
TEXTO = "#191919"
TEXTO_SECUNDARIO = "#666666"
GRILLA = "#e6e6e6"


class Visualizador:
    """Guarda las figuras de una base en ``figuras/<base>/``."""

    def __init__(self, directorio: Path = DIR_FIGURAS) -> None:
        self.directorio = Path(directorio)

    def generar(self, dataset: str, resumen: pd.DataFrame,
                matriz: np.ndarray, titulo_confusion: str) -> list[Path]:
        return [
            self.f1_grid_random(dataset, resumen),
            self.tiempo_grid_random(dataset, resumen),
            self.confusion(dataset, matriz, titulo_confusion),
        ]

    def desde_disco(self, dataset: str, almacen) -> list[Path]:
        """Regenera las figuras desde los CSV guardados, sin entrenar ni predecir."""
        resumen = almacen.leer_resumen(dataset)
        if resumen is None:
            return []
        mejor = resumen.sort_values(["f1_cv", "busqueda"], ascending=[False, True]).iloc[0]
        nombre = f"{mejor['embedding']}_{mejor['algoritmo']}_{mejor['busqueda']}"
        matriz = pd.read_csv(almacen.dir_base(dataset) / "confusion" / f"{nombre}.csv", index_col=0).values
        return self.generar(dataset, resumen, matriz, titulo_confusion(mejor))

    def f1_grid_random(self, dataset: str, resumen: pd.DataFrame) -> Path:
        """Macro-F1 de CV (± DE) y de TEST por combinación, Grid frente a Random."""
        fig, ejes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        for ax, (columna, error, titulo) in zip(ejes, [
            ("f1_cv", "de_cv", "Macro-F1 en validación cruzada (media ± DE)"),
            ("f1_test", None, "Macro-F1 en TEST"),
        ]):
            self._barras(ax, resumen, columna, error)
            ax.set_title(titulo, fontsize=10, color=TEXTO, loc="left")
        ejes[0].set_ylabel("Macro-F1", color=TEXTO_SECUNDARIO)
        ejes[0].set_ylim(0, 1.05)
        self._leyenda(fig)
        fig.suptitle(f"{NOMBRES_DATASETS.get(dataset, dataset)} · calidad por embedding y ensamble",
                     fontsize=12, color=TEXTO, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        return self._guardar(fig, dataset, "f1_grid_vs_random.png")

    def tiempo_grid_random(self, dataset: str, resumen: pd.DataFrame) -> Path:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        self._barras(ax, resumen, "tiempo_busqueda_s", None, formato="{:.0f}")
        ax.set_ylabel("Tiempo total de búsqueda (s)", color=TEXTO_SECUNDARIO)
        self._leyenda(fig)
        fig.suptitle(f"{NOMBRES_DATASETS.get(dataset, dataset)} · costo de cada búsqueda",
                     fontsize=12, color=TEXTO, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        return self._guardar(fig, dataset, "tiempo_grid_vs_random.png")

    def confusion(self, dataset: str, matriz: np.ndarray, titulo: str) -> Path:
        fig, ax = plt.subplots(figsize=(7, 6.2))
        imagen = ax.imshow(matriz, cmap="Blues")
        ax.set_xlabel("Identidad predicha", color=TEXTO_SECUNDARIO)
        ax.set_ylabel("Identidad real", color=TEXTO_SECUNDARIO)
        ax.set_title(titulo, fontsize=10, color=TEXTO, loc="left")
        fig.colorbar(imagen, ax=ax, fraction=0.046, label="Fotografías de TEST")
        fig.tight_layout()
        return self._guardar(fig, dataset, "confusion_mejor_pipeline.png")

    # ---------- utilidades ----------
    def _barras(self, ax, resumen: pd.DataFrame, columna: str, error: str | None,
                formato: str = "{:.2f}") -> None:
        combinaciones = [(e, a) for e in EMBEDDINGS for a in ENSAMBLES]
        x = np.arange(len(combinaciones))
        ancho = 0.38
        for k, estrategia in enumerate(("grid", "random")):
            datos = resumen[resumen["busqueda"] == estrategia].set_index(["embedding", "algoritmo"])
            valores = [datos.loc[c, columna] if c in datos.index else np.nan for c in combinaciones]
            errores = ([datos.loc[c, error] if c in datos.index else 0 for c in combinaciones]
                       if error else None)
            posiciones = x + (k - 0.5) * ancho
            barras = ax.bar(posiciones, valores, width=ancho - 0.04, color=COLORES[estrategia],
                            yerr=errores, error_kw={"ecolor": TEXTO_SECUNDARIO, "elinewidth": 1, "capsize": 2},
                            zorder=2)
            ax.bar_label(barras, labels=[formato.format(v) if np.isfinite(v) else "" for v in valores],
                         fontsize=6.5, color=TEXTO_SECUNDARIO, padding=2)
        ax.set_xticks(x, [_corto(a) for _, a in combinaciones], fontsize=8)
        for i in (3, 6):
            ax.axvline(i - 0.5, color=GRILLA, linewidth=1, zorder=1)
        for k, embedding in enumerate(EMBEDDINGS):
            ax.text(3 * k + 1, -0.13, NOMBRES_EMBEDDINGS[embedding], transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=9, color=TEXTO)
        ax.grid(True, axis="y", color=GRILLA, linewidth=0.8, zorder=0)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        ax.tick_params(colors=TEXTO_SECUNDARIO)

    @staticmethod
    def _leyenda(fig) -> None:
        manejadores = [plt.Rectangle((0, 0), 1, 1, color=COLORES[e]) for e in ("grid", "random")]
        fig.legend(manejadores, [ETIQUETAS[e] for e in ("grid", "random")], loc="upper right",
                   ncol=2, frameon=False, fontsize=9)

    def _guardar(self, fig, dataset: str, nombre: str) -> Path:
        ruta = self.directorio / dataset / nombre
        ruta.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta, dpi=150)
        plt.close(fig)
        return ruta


def titulo_confusion(mejor) -> str:
    from src.config import NOMBRES_ESTRATEGIAS
    return (f"Confusión en TEST · {NOMBRES_EMBEDDINGS[mejor['embedding']]} + "
            f"{NOMBRES_ENSAMBLES[mejor['algoritmo']]} ({NOMBRES_ESTRATEGIAS[mejor['busqueda']]})\n"
            f"mejor macro-F1 de CV = {mejor['f1_cv']:.3f}; macro-F1 TEST = {mejor['f1_test']:.3f}")


def _corto(algoritmo: str) -> str:
    return {"rf": "RF", "ada": "AdaBoost", "gb": "GB"}.get(algoritmo, NOMBRES_ENSAMBLES.get(algoritmo, algoritmo))
