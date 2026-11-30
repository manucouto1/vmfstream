"""The von Mises-Fisher density on the unit sphere S^{d-1}.

    log f(z) = kappa * (mu . z) + log C_d(kappa)
"""

import math

import numpy as np


def log_normalizer(kappa: np.ndarray | float, dim: int) -> np.ndarray:
    """Log normaliser ``log C_d(kappa)`` of the vMF density on S^{d-1}.

    The modified Bessel function uses its uniform asymptotic expansion for large order
    (Abramowitz and Stegun 9.7.7, with the first correction term), written so that it stays
    finite at ``kappa = 0``, where the density is uniform.

    Args:
        kappa: Concentration, one value or an array.
        dim: Dimension ``d`` of the ambient space.

    Returns:
        ``log C_d(kappa)``, with the shape of ``kappa``.
    """
    kappa = np.asarray(kappa, dtype=np.float64)
    nu = dim / 2 - 1
    root = np.sqrt(1 + (kappa / nu) ** 2)
    correction = (3 / root - 5 / root**3) / 24
    return (
        nu * math.log(nu)
        - nu * (root - np.log1p(root))
        + 0.5 * math.log(2 * math.pi * nu)
        + 0.5 * np.log(root)
        - np.log1p(correction / nu)
        - (nu + 1) * math.log(2 * math.pi)
    )


def log_uniform(dim: int) -> float:
    """Log density of the uniform distribution on S^{d-1}."""
    return math.lgamma(dim / 2) - math.log(2) - (dim / 2) * math.log(math.pi)


def concentration(resultant: np.ndarray | float, dim: int, maximum: float) -> np.ndarray:
    """Concentration from the mean resultant length (Banerjee et al., 2005), capped at ``maximum``.

    Args:
        resultant: Mean resultant length ``R``, in ``[0, 1)``.
        dim: Dimension ``d`` of the ambient space.
        maximum: Cap on the concentration.
    """
    resultant = np.minimum(np.asarray(resultant, dtype=np.float64), 1 - 1e-6)
    return np.minimum(resultant * (dim - resultant**2) / (1 - resultant**2), maximum)
