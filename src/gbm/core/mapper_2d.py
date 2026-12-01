"""Clean 2D Gradient-Based Mapper wrapper backed by overlapping covers & discrete BCD."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..covers import build_d_minus_1_cover, build_soft_voronoi_cover
from ..methods import prepare_objective, solve_bcd


def find_optimal_k_points_gbm_2D(
    nodes_df: pd.DataFrame,
    barn_inside_points: np.ndarray,
    k: int,
    in_CO2_avg: float,
    cross_section: str = "XZ",
    barn_section: float = 3.1500001,
    overlap: float = 50.0,
    lr: float = 0.0,
    epochs: int = 25,
    sampling_budget: int = 200,
    neighborhood_numbers: int = 5,
    barn_LW_ratio: int = 2,
    cover_type: str = "rect",
) -> Optional[Tuple[float, float, float, List[List[float]]]]:
    """
    Run clean v2 GBM on a 2D horizontal monitoring plane.

    Preserves legacy tuple return `(best_loss, mean_sens, std_sens, positions)` while
    using true overlapping covers (`rect` or `sv`) and scale-invariant exact BCD.
    """
    del lr  # Unused in scale-invariant discrete BCD
    mask = np.asarray(barn_inside_points, dtype=bool)
    if len(mask) != len(nodes_df):
        raise ValueError("barn_inside_points length must match nodes_df")

    y_vals = nodes_df["Y"].to_numpy(dtype=np.float64)
    if np.ptp(y_vals) > 1e-6:
        y_unique = np.unique(y_vals)
        y_target = y_unique[int(np.argmin(np.abs(y_unique - float(barn_section))))]
        mask = mask & (np.abs(y_vals - y_target) <= 1e-4)

    sub = nodes_df.loc[mask]
    if len(sub) < k:
        return None

    coords = sub[["X", "Z"]].to_numpy(dtype=np.float32)
    c_vec = sub["Carbon"].to_numpy(dtype=np.float32)[None, :]
    mu_arr = np.array([float(in_CO2_avg)], dtype=np.float64)

    variant = cross_section.upper()
    if cover_type.lower() == "sv" or variant == "SV":
        pools = build_soft_voronoi_cover(coords, k, overlap_pct=float(overlap), seed=0)
    else:
        if variant not in ("X", "Z", "XZ"):
            variant = "XZ"
        pools = build_d_minus_1_cover(
            coords, k, dim="2D", lw=int(barn_LW_ratio), overlap_pct=float(overlap), variant=variant
        )

    M, target = prepare_objective(c_vec, mu_arr, objective="rel")
    sel, _ = solve_bcd(M, target, coords, pools, max_sweeps=max(int(epochs), 5), n_starts=3)

    best_loss = float(abs(c_vec[0, sel].mean(dtype=np.float64) - float(in_CO2_avg)))

    # Local spatial sensitivity (neighbor jitter)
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
