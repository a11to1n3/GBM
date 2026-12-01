"""Clean 3D Gradient-Based Mapper wrapper backed by overlapping D-1 covers & discrete BCD."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..covers import build_d_minus_1_cover, build_soft_voronoi_cover
from ..methods import prepare_objective, solve_bcd


def find_optimal_k_points_gbm_3D(
    nodes_df: pd.DataFrame,
    barn_inside_points: np.ndarray,
    k: int,
    in_CO2_avg: float,
    cross_section: str = "XZ",
    overlap: float = 50.0,
    lr: float = 0.0,
    epochs: int = 25,
    sampling_budget: int = 200,
    neighborhood_numbers: int = 5,
    barn_LW_ratio: int = 2,
    cover_type: str = "sv",
) -> Optional[Tuple[float, float, float, List[List[float]]]]:
    """
    Run clean v2 GBM on a 3D building volume using D-1 spatial covers & exact BCD.

    Preserves legacy tuple return `(best_loss, mean_sens, std_sens, positions)` while
    fixing grid indexing, true overlaps, and gas scale invariance.
    """
    del lr  # Unused in scale-invariant discrete BCD
    mask = np.asarray(barn_inside_points, dtype=bool)
    if len(mask) != len(nodes_df):
        raise ValueError("barn_inside_points length must match nodes_df")

    sub = nodes_df.loc[mask]
    if len(sub) < k:
        return None

    coords = sub[["X", "Y", "Z"]].to_numpy(dtype=np.float32)
    c_vec = sub["Carbon"].to_numpy(dtype=np.float32)[None, :]
    mu_arr = np.array([float(in_CO2_avg)], dtype=np.float64)

    variant = cross_section.upper()
    if cover_type.lower() == "sv" or variant == "SV":
        pools = build_soft_voronoi_cover(
            coords[:, [0, 2]], k, overlap_pct=float(overlap), seed=0
        )
    else:
        if variant == "ZX":
            variant = "XZ"
        if variant not in ("X", "Z", "XZ", "XYZ"):
            variant = "XZ"
        pools = build_d_minus_1_cover(
            coords, k, dim="3D", lw=int(barn_LW_ratio), overlap_pct=float(overlap), variant=variant
        )

    M, target = prepare_objective(c_vec, mu_arr, objective="rel")
    sel, _ = solve_bcd(M, target, coords, pools, max_sweeps=max(int(epochs), 5), n_starts=3)

    best_loss = float(abs(c_vec[0, sel].mean(dtype=np.float64) - float(in_CO2_avg)))

    n_draws = max(1, min(int(sampling_budget), 200))
    k_nn = min(int(neighborhood_numbers) + 1, len(coords))
    tree = cKDTree(coords)
    _, nn = tree.query(coords[sel], k=k_nn)
    if nn.ndim == 1:
        nn = nn[:, None]
    rng = np.random.default_rng(0)
    sens_losses = np.empty(n_draws, dtype=np.float64)
    for d in range(n_draws):
        jit = np.array([nn[j, int(rng.integers(k_nn))] for j in range(k)], dtype=np.int32)
        sens_losses[d] = abs(c_vec[0, jit].mean(dtype=np.float64) - float(in_CO2_avg))

    return (
        best_loss,
        float(sens_losses.mean()),
        float(sens_losses.std()),
        coords[sel].tolist(),
    )
