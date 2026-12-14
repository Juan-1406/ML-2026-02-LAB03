"""Representaciones PCA, LDA y Fisherfaces con dimensión fija (slide 34).

Se entregan sin ajustar: el ``Pipeline`` las vuelve a aprender en cada fold.
"""

from __future__ import annotations

from sklearn.base import TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.config import FISHER_PCA_COMPONENTS, LDA_MAX_COMPONENTS, PCA_COMPONENTS


class FabricaExtractores:
    """Crea las tres representaciones del protocolo para una base con C identidades."""

    def __init__(
        self,
        pca_components: int = PCA_COMPONENTS,
        lda_max_components: int = LDA_MAX_COMPONENTS,
        fisher_pca_components: int = FISHER_PCA_COMPONENTS,
    ) -> None:
        self.pca_components = pca_components
        self.lda_max_components = lda_max_components
        self.fisher_pca_components = fisher_pca_components

    def dimension_lda(self, n_clases: int) -> int:
        """LDA entrega a lo sumo C − 1 coordenadas."""
        if n_clases < 2:
            raise ValueError("El protocolo requiere al menos dos identidades.")
        return min(self.lda_max_components, n_clases - 1)

    def dimension(self, nombre: str, n_clases: int) -> int:
        """Dimensión del embedding que recibe el ensamble."""
        if nombre == "pca":
            return self.pca_components
        if nombre in ("lda", "fisherfaces"):
            return self.dimension_lda(n_clases)
        raise ValueError(f"Embedding desconocido: {nombre}")

    def crear(self, nombre: str, n_clases: int) -> TransformerMixin:
        d_lda = self.dimension_lda(n_clases)
        if nombre == "pca":
            return PCA(n_components=self.pca_components, svd_solver="full")
        if nombre == "lda":
            return LinearDiscriminantAnalysis(n_components=d_lda, solver="svd")
        if nombre == "fisherfaces":
            return Pipeline([
                ("pca", PCA(n_components=self.fisher_pca_components, svd_solver="full")),
                ("lda", LinearDiscriminantAnalysis(n_components=d_lda, solver="svd")),
            ])
        raise ValueError(f"Embedding desconocido: {nombre}")

    def para_protocolo(self, n_clases: int) -> dict[str, TransformerMixin]:
        return {nombre: self.crear(nombre, n_clases) for nombre in ("pca", "lda", "fisherfaces")}
