"""Legacy GBM v1/Round-2 Baselines package (DEPRECATED in GBM v2.0).

.. deprecated:: 2.0.0
    Retained solely for historical Round-1/Round-2 reproducibility.
    All scale-invariant, gable-masked v2.0 comparators (``GBM-SV-MS``, ``GBM-MS``,
    ``GBM-Mapper-MS``, ``BCD-Unconstrained-MS``, ``SA-MS``, ``GA-MS``, ``PSO-MS``,
    ``Greedy-MS``, ``POD-QR``, ``fit_pod_qr_ridge``, ``Uniform``, ``Centroidal-KM``,
    ``Random``, and two-stage baselines) live in :mod:`gbm.methods`.
"""

import warnings

warnings.warn(
    "gbm.baselines is deprecated in GBM v2.0; use gbm.methods (run_method, fit_pod_qr_ridge, solve_bcd) instead.",
    DeprecationWarning,
    stacklevel=2,
)

from . import (
    kmedoids,
    random,
    uniform,
    greedy,
    simulated_annealing,
    genetic,
    PSO,
    monte_carlo,
)

__all__ = [
    "kmedoids",
    "random",
    "uniform",
    "greedy",
    "simulated_annealing",
    "genetic",
    "PSO",
    "monte_carlo",
]
