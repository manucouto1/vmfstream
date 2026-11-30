"""The memory's space in 3-D: the items placed on an ordinary sphere."""

import numpy as np

from vmfstream.history import History


def sphere_layout(history: History, n_neighbors: int = 30, min_dist: float = 0.05, seed: int = 0) -> np.ndarray:
    """Place the items of a history on the surface of a 3-D sphere.

    A spherical UMAP (output metric haversine) takes the items from the memory's sphere of
    ``d`` dimensions to the surface of an ordinary sphere. It keeps which items are neighbours,
    not distances or angles.

    Returns:
        Unit vectors ``[n, 3]``.
    """
    import umap

    angles = umap.UMAP(n_components=2, output_metric="haversine", metric="cosine", n_neighbors=n_neighbors,
                       min_dist=min_dist, random_state=seed).fit(history.points).embedding_
    return np.stack([np.sin(angles[:, 0]) * np.cos(angles[:, 1]), np.sin(angles[:, 0]) * np.sin(angles[:, 1]),
                     np.cos(angles[:, 0])], 1)
