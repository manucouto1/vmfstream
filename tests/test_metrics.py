import numpy as np

from vmfstream import Projection


def test_windowed_bcubed_averages_windows():
    from vmfstream.metrics import windowed_bcubed

    labels = np.array([0, 0, 1, 1, 2, 2])
    days = np.array([0, 0, 1, 1, 9, 9])
    perfect = windowed_bcubed(labels, labels, days)
    assert perfect == (1.0, 1.0, 1.0)
    merged = windowed_bcubed(labels, np.zeros(6), days)  # window ending day 1: two labels in one node
    assert merged[1] == 1.0 and merged[0] < 1.0


def test_projection_explained_variance():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 20)) * np.linspace(5, 0.1, 20)
    p = Projection(5).fit(x)
    assert np.all(np.diff(p.explained) <= 0) and 0 < p.explained.sum() < 1
    assert np.allclose(np.linalg.norm(p.transform(x), axis=1), 1)
