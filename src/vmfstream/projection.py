"""From sentence embeddings to points on the unit sphere."""

from pathlib import Path

import numpy as np


class Projection:
    """Centre, keep the leading principal directions, and scale to unit length.

    Sentence embeddings share a large common component that would put every text on the same
    side of the sphere; removing the mean of a reference sample takes it away. The projection is
    fitted once, by principal components, on data that is not the stream to be read.

    Args:
        dim: Number of principal directions kept, the dimension ``d`` of the sphere.

    Attributes:
        mean: Mean of the reference sample, ``[D]``.
        components: The kept principal directions, leading first, ``[d, D]``.
        explained: Share of the sample's variance along each kept direction, ``[d]``.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.mean: np.ndarray | None = None
        self.components: np.ndarray | None = None  # [d, D]
        self.explained: np.ndarray | None = None  # [d], share of the sample's variance along each direction

    @property
    def fitted(self) -> bool:
        return self.components is not None

    def fit(self, embeddings: np.ndarray) -> "Projection":
        """Fit the mean and the ``dim`` leading principal directions of a sample.

        Args:
            embeddings: Reference sample ``[n, D]``, for instance a development stream.
        """
        x = np.asarray(embeddings, dtype=np.float64)
        if x.shape[1] < self.dim:
            raise ValueError(f"embeddings have {x.shape[1]} dimensions, fewer than dim={self.dim}")
        self.mean = x.mean(0)
        centred = x - self.mean
        values, vectors = np.linalg.eigh(centred.T @ centred)  # ascending eigenvalues
        self.components = vectors[:, -self.dim :][:, ::-1].T  # leading direction first
        self.explained = values[-self.dim :][::-1] / values.sum()
        return self

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Project embeddings ``[n, D]`` (or one ``[D]``) to unit vectors ``[n, d]`` (or ``[d]``)."""
        if not self.fitted:
            raise RuntimeError("the projection is not fitted: call fit() first")
        x = np.asarray(embeddings, dtype=np.float64)
        z = (x - self.mean) @ self.components.T
        return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)

    def save(self, path: str | Path) -> None:
        np.savez(path, dim=self.dim, mean=self.mean, components=self.components, explained=self.explained)

    @classmethod
    def load(cls, path: str | Path) -> "Projection":
        data = np.load(path)
        projection = cls(int(data["dim"]))
        projection.mean, projection.components = data["mean"], data["components"]
        projection.explained = data["explained"] if "explained" in data else None
        return projection
