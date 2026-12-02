"""
GBM — Spatially Stratified Multi-Scenario Discrete Optimisation (v2.0.2).

Core v2 API:
    run_method, solve_bcd, prepare_objective,
    build_d_minus_1_cover, build_soft_voronoi_cover, build_data_driven_mapper_cover,
    load_beluva_lw, extract_domain, compute_metrics, make_beluva_splits
Legacy compatibility wrappers:
    find_optimal_k_points_gbm_2D, find_optimal_k_points_gbm_3D
"""

__version__ = "2.0.2"

from .core import find_optimal_k_points_gbm_2D, find_optimal_k_points_gbm_3D  # noqa: F401
from .covers import (  # noqa: F401
    build_coordinate_cover,
    build_d_minus_1_cover,
    build_data_driven_mapper_cover,
    build_soft_voronoi_cover,
    factor_k_aspect,
    measure_cover_overlap,
)
from .geometry import (  # noqa: F401
    BarnEnsemble,
    compute_metrics,
    extract_domain,
    fit_gable_roof_mask,
    load_beluva_lw,
)
from .methods import (  # noqa: F401
    aggregate_2stage_from_precomputed,
    fit_nnls_simplex_weights,
    fit_pod_qr_ridge,
    fit_pod_qr_ridge_cv,
    precompute_2stage_coords,
    prepare_objective,
    run_method,
    solve_bcd,
)
from .splits import make_beluva_splits  # noqa: F401

__all__ = [
    "__version__",
    "BarnEnsemble",
    "aggregate_2stage_from_precomputed",
    "build_coordinate_cover",
    "build_d_minus_1_cover",
    "build_data_driven_mapper_cover",
    "build_soft_voronoi_cover",
    "compute_metrics",
    "extract_domain",
    "factor_k_aspect",
    "find_optimal_k_points_gbm_2D",
    "find_optimal_k_points_gbm_3D",
    "fit_gable_roof_mask",
    "fit_nnls_simplex_weights",
    "fit_pod_qr_ridge",
    "fit_pod_qr_ridge_cv",
    "load_beluva_lw",
    "make_beluva_splits",
    "measure_cover_overlap",
    "precompute_2stage_coords",
    "prepare_objective",
    "run_method",
    "solve_bcd",
]
