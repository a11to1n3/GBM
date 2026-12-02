"""
GBM — Spatially Stratified Multi-Scenario Discrete Optimisation (v2.2.0).

Core v2.2 API:
    run_method, solve_bcd, solve_bcd_magnitude, solve_bcd_morse, prune_pools_by_morse,
    prepare_objective, build_d_minus_1_cover, build_soft_voronoi_cover,
    build_data_driven_mapper_cover, load_beluva_lw, extract_domain, compute_metrics,
    make_beluva_splits, has_perseus, has_perseus_magnitude, compute_cubical_persistence,
    featurize_perseus_barcodes, compute_topological_scenario_weights,
    select_perseus_coreset, compute_flag_nerve_homology, compute_cubical_morse_prominence,
    compute_cubical_morse_extremality, compute_graph_morse_extremality,
    normalize_unit_coords, auto_magnitude_scale, compute_metric_magnitude,
    compute_magnitude_homology
Legacy compatibility wrappers:
    find_optimal_k_points_gbm_2D, find_optimal_k_points_gbm_3D
"""

__version__ = "2.2.0"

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
    prune_pools_by_morse,
    run_method,
    solve_bcd,
    solve_bcd_magnitude,
    solve_bcd_morse,
)
from .splits import make_beluva_splits  # noqa: F401
from .topology import (  # noqa: F401
    auto_magnitude_scale,
    build_cover_nerve_filtration,
    build_intrinsic_geodesic_mapper_cover,
    compute_cubical_morse_extremality,
    compute_cubical_morse_prominence,
    compute_cubical_persistence,
    compute_flag_nerve_homology,
    compute_graph_morse_extremality,
    compute_magnitude_homology,
    compute_metric_magnitude,
    compute_topological_scenario_weights,
    featurize_cubical_field,
    featurize_perseus_barcodes,
    fit_barcode_bounds,
    has_perseus,
    has_perseus_magnitude,
    normalize_unit_coords,
    select_perseus_coreset,
)

__all__ = [
    "__version__",
    "BarnEnsemble",
    "aggregate_2stage_from_precomputed",
    "auto_magnitude_scale",
    "build_coordinate_cover",
    "build_cover_nerve_filtration",
    "build_d_minus_1_cover",
    "build_data_driven_mapper_cover",
    "build_intrinsic_geodesic_mapper_cover",
    "build_soft_voronoi_cover",
    "compute_cubical_morse_extremality",
    "compute_cubical_morse_prominence",
    "compute_cubical_persistence",
    "compute_flag_nerve_homology",
    "compute_graph_morse_extremality",
    "compute_magnitude_homology",
    "compute_metric_magnitude",
    "compute_metrics",
    "compute_topological_scenario_weights",
    "extract_domain",
    "factor_k_aspect",
    "featurize_cubical_field",
    "featurize_perseus_barcodes",
    "find_optimal_k_points_gbm_2D",
    "find_optimal_k_points_gbm_3D",
    "fit_barcode_bounds",
    "fit_gable_roof_mask",
    "fit_nnls_simplex_weights",
    "fit_pod_qr_ridge",
    "fit_pod_qr_ridge_cv",
    "has_perseus",
    "has_perseus_magnitude",
    "load_beluva_lw",
    "make_beluva_splits",
    "measure_cover_overlap",
    "normalize_unit_coords",
    "precompute_2stage_coords",
    "prepare_objective",
    "prune_pools_by_morse",
    "run_method",
    "select_perseus_coreset",
    "solve_bcd",
    "solve_bcd_magnitude",
    "solve_bcd_morse",
]
