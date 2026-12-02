"""GBM command-line interface (v2.2.0): single-field smoke run & multi-scenario barn design.

Subcommands
-----------
- ``gbm run <csv>``: Fit one layout on a single CSV concentration field (`X,Y,Z,Carbon`).
- ``gbm design --scenarios s1.csv ...``: Jointly optimise a fixed equal-weight stationary
  sensor or pneumatic-manifold layout across multiple CFD/empirical scenario CSVs with
  true gable/interior domain masking, cell-volume weighting, Leave-One-Scenario-Out CV,
  barn mounting zones (`full`, `overhead`, `overhead_4m_alley`, `overhead_truss`,
  `overhead_truss_alley`, `roof_near`, `animal`), optional multi-gas concatenation
  (`--conc-col CO2,NH3`), wind-rose / Perseus topological scenario weights, Discrete Morse
  extremality pruning & regularisation (`--morse-prune-pct`, `--morse-reg`), metric-space
  Magnitude regularisation & optional Perseus Magnitude Homology telemetry (`--magnitude-reg`,
  `--magnitude-scale-mult`), dropout & tubing routing estimate, and direct CSV export.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from .covers import build_soft_voronoi_cover
from .geometry import compute_metrics
from .methods import (
    prepare_objective,
    prune_pools_by_morse,
    run_method,
    solve_bcd_magnitude,
    solve_bcd_morse,
)
from .topology import (
    compute_graph_morse_extremality,
    compute_magnitude_homology,
    compute_topological_scenario_weights,
    has_perseus_magnitude,
)

KNOWN_METHODS = [
    "GBM-SV-MS",
    "GBM-MS",
    "GBM-Mapper-MS",
    "BCD-Unconstrained-MS",
    "Greedy-MS",
    "POD-QR",
    "SA-MS",
    "GA-MS",
    "PSO-MS",
    "Uniform",
    "Centroidal-KM",
    "Random",
    "GBM-2Stage",
    "Greedy-2Stage",
    "KMC-2Stage",
]

MOUNTING_ZONES = [
    "full",
    "overhead",
    "overhead_4m_alley",
    "overhead_truss",
    "overhead_truss_alley",
    "roof_near",
    "animal",
]


def _build_zone_mask_and_ceiling(
    coords: np.ndarray,
    dim: str,
    zone: str,
    eave_y: float,
    ridge_y: float,
    min_y: float,
    alley_half_width: float,
    alley_min_y: float,
    truss_spacing: float,
    truss_tol: float,
    truss_offset: Optional[float] = None,
    interior_col_mask: Optional[np.ndarray] = None,
    no_gable_filter: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute true interior domain mask, mounting zone mask, gable ceiling height, and ridge X."""
    n = len(coords)
    interior_mask = np.ones(n, dtype=bool)
    if interior_col_mask is not None:
        interior_mask &= interior_col_mask

    if dim == "2D":
        if zone != "full":
            raise ValueError(f"3D mounting zone '--zone {zone}' requires --dim 3D; use '--zone full' for 2D planes.")
        return interior_mask, interior_mask.copy(), np.full(n, float(ridge_y), dtype=np.float32), 0.0

    xs = coords[:, 0]
    ys = coords[:, 1]
    zs = coords[:, 2]
    x_min, x_max = float(xs.min()), float(xs.max())
    x_ridge = 0.5 * (x_min + x_max)
    half_w = max(0.5 * (x_max - x_min), 1e-6)
    roof_y = (eave_y + (ridge_y - eave_y) * np.maximum(0.0, 1.0 - np.abs(xs - x_ridge) / half_w)).astype(np.float32)

    if not no_gable_filter:
        interior_mask &= ys <= roof_y + 1e-3

    req_y = np.where(np.abs(xs - x_ridge) <= alley_half_width, alley_min_y, min_y)
    z_min, z_max = float(zs.min()), float(zs.max())
    offset_val = float(truss_spacing) if truss_offset is None else float(truss_offset)
    z_bays = np.arange(z_min + offset_val, z_max - 1.0, truss_spacing, dtype=np.float32)
    if len(z_bays) == 0:
        z_bays = np.array([0.5 * (z_min + z_max)], dtype=np.float32)
    near_truss = np.min(np.abs(zs[:, None] - z_bays[None, :]), axis=1) <= truss_tol

    if zone == "full":
        zone_mask = interior_mask.copy()
    elif zone == "overhead":
        zone_mask = interior_mask & (ys >= min_y) & (ys <= roof_y - 0.35)
    elif zone == "overhead_4m_alley":
        zone_mask = interior_mask & (ys >= req_y) & (ys <= roof_y - 0.35)
    elif zone == "overhead_truss":
        zone_mask = interior_mask & (ys >= min_y) & (ys <= roof_y - 0.35) & near_truss
    elif zone == "overhead_truss_alley":
        zone_mask = interior_mask & (ys >= req_y) & (ys <= roof_y - 0.35) & near_truss
    elif zone == "roof_near":
        zone_mask = interior_mask & (ys >= min_y) & (ys >= roof_y - 1.50) & (ys <= roof_y - 0.25)
    elif zone == "animal":
        zone_mask = interior_mask & (ys >= 1.0) & (ys <= 2.5)
    else:
        raise ValueError(f"Unknown zone={zone}")
    return interior_mask, zone_mask, roof_y, x_ridge


def _load_scenario_matrix(
    paths: List[str],
    coord_cols: List[str],
    conc_cols: List[str],
    interior_col: Optional[str] = None,
    volume_col: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Load multiple scenario CSVs and stack (S_eff, N) concentrations alongside per-scenario masks & cell volumes."""
    coords_ref: Optional[np.ndarray] = None
    interior_rows: List[np.ndarray] = []
    vol_ref: Optional[np.ndarray] = None
    per_col_rows: Dict[str, List[np.ndarray]] = {col: [] for col in conc_cols}

    for p in paths:
        df = pd.read_csv(p)
        coords = df[coord_cols].to_numpy(dtype=np.float32)
        if coords_ref is None:
            coords_ref = coords
        elif coords.shape != coords_ref.shape or not np.allclose(coords, coords_ref, atol=1e-4):
            raise ValueError(f"Coordinate mismatch in scenario CSV '{p}' vs '{paths[0]}'")
        if interior_col is not None:
            if interior_col not in df.columns:
                raise ValueError(f"Interior mask column '{interior_col}' missing in '{p}'.")
            cur_in = df[interior_col].to_numpy()
            cur_bool = cur_in.astype(bool) if cur_in.dtype == bool else (cur_in.astype(np.float64) > 0.5)
            interior_rows.append(cur_bool)
        if volume_col is not None:
            if volume_col not in df.columns:
                raise ValueError(f"Cell volume column '{volume_col}' missing in '{p}'.")
            cur_vol = df[volume_col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(cur_vol)) or np.any(cur_vol < 0.0):
                raise ValueError(f"Cell volumes in '{volume_col}' ('{p}') must be finite and >= 0.")
            if vol_ref is None:
                vol_ref = cur_vol
            elif not np.allclose(vol_ref, cur_vol, rtol=1e-4, atol=1e-9):
                raise ValueError(f"Cell volume mismatch in '{p}' vs '{paths[0]}'")
        for col in conc_cols:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' missing in '{p}'. Available: {list(df.columns)}")
            per_col_rows[col].append(df[col].to_numpy(dtype=np.float32))

    assert coords_ref is not None
    blocks = [np.stack(per_col_rows[col], axis=0) for col in conc_cols]
    interior_per_sc = np.stack(interior_rows, axis=0) if interior_rows else None
    return np.vstack(blocks), coords_ref, interior_per_sc, vol_ref


def _dropout_rel_mae(C_mat: np.ndarray, mu_vec: np.ndarray, sel: np.ndarray, n_drop: int) -> float:
    k = len(sel)
    if k <= n_drop or n_drop <= 0:
        return float("nan")
    errs = []
    denom = np.maximum(np.abs(mu_vec), 1e-30)
    for sub in itertools.combinations(range(k), k - n_drop):
        preds = C_mat[:, sel[list(sub)]].mean(axis=1, dtype=np.float64)
        errs.append(float(np.mean(np.abs(preds - mu_vec) / denom) * 100.0))
    return float(np.mean(errs))


def _tubing_estimates(pts: np.ndarray, x_ridge: float, manifold_y: float, z_mid: float) -> Tuple[float, float]:
    """Estimate Manhattan star manifold tubing length and Euclidean trunk MST length (m)."""
    if len(pts) == 0:
        return 0.0, 0.0
    manifold = np.array([x_ridge, manifold_y, z_mid], dtype=np.float64)
    star_m = float(np.sum(np.abs(pts.astype(np.float64) - manifold[None, :])))
    if len(pts) == 1:
        return star_m, 0.0
    mst_m = float(minimum_spanning_tree(squareform(pdist(pts.astype(np.float64)))).sum())
    return star_m, mst_m


def _apply_scenario_weights_training(
    C_train: np.ndarray, mu_train: np.ndarray, n_species: int, w_sc: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Replicate scenario rows proportionally for wind-rose weighted L1 training."""
    if w_sc is None:
        return C_train, mu_train
    n_sc = len(w_sc)
    w_pos = w_sc / np.maximum(w_sc.min(), 1e-12)
    reps = np.maximum(1, np.round(w_pos).astype(int))
    total_target = int(reps.sum())
    max_total = max(25, 5 * n_sc)
    if total_target > max_total:
        scale = float(max_total) / float(total_target)
        reps = np.maximum(1, np.round(reps * scale).astype(int))
    # Build index map preserving species stacking
    row_indices: List[int] = []
    for sp_i in range(n_species):
        base = sp_i * n_sc
        for s_i in range(n_sc):
            row_indices.extend([base + s_i] * int(reps[s_i]))
    idx_arr = np.asarray(row_indices, dtype=np.int32)
    return C_train[idx_arr], mu_train[idx_arr]


def _fields_to_cubical_grids(
    c_mat: np.ndarray, coords: np.ndarray, dim: str
) -> List[np.ndarray]:
    """Rasterize scenario vectors onto regular 2D/3D NaN-masked cubical arrays."""
    axes = [0, 1] if dim == "2D" else [0, 1, 2]
    uniques = [np.unique(np.round(coords[:, ax].astype(np.float64), 4)) for ax in axes]
    shape = tuple(len(u) for u in uniques)
    n_pts = len(coords)
    prod_sz = int(np.prod(shape))
    if prod_sz > 0 and prod_sz <= max(200_000, 8 * n_pts):
        idx_per_ax = [
            np.searchsorted(u, np.round(coords[:, ax].astype(np.float64), 4))
            for ax, u in zip(axes, uniques)
        ]
        flat_idx = np.ravel_multi_index(idx_per_ax, shape)
        grids: List[np.ndarray] = []
        for s in range(c_mat.shape[0]):
            g = np.full(prod_sz, np.nan, dtype=np.float64)
            g[flat_idx] = c_mat[s].astype(np.float64)
            grids.append(g.reshape(shape))
        return grids

    bins_shape = (32, 32) if dim == "2D" else (24, 16, 24)
    norm_ax = []
    for ax, nb in zip(axes, bins_shape):
        lo = float(coords[:, ax].min())
        span = max(float(coords[:, ax].max() - lo), 1e-6)
        b = np.clip(np.floor((coords[:, ax] - lo) / span * nb).astype(int), 0, nb - 1)
        norm_ax.append(b)
    flat_idx = np.ravel_multi_index(norm_ax, bins_shape)
    counts = np.bincount(flat_idx, minlength=int(np.prod(bins_shape))).astype(np.float64)
    nz = counts > 0
    grids = []
    for s in range(c_mat.shape[0]):
        sums = np.bincount(
            flat_idx, weights=c_mat[s].astype(np.float64), minlength=int(np.prod(bins_shape))
        )
        g = np.full(int(np.prod(bins_shape)), np.nan, dtype=np.float64)
        g[nz] = sums[nz] / counts[nz]
        grids.append(g.reshape(bins_shape))
    return grids


def _combine_perseus_scenario_weights(
    c_zone_rows: np.ndarray,
    coords: np.ndarray,
    dim: str,
    n_species: int,
    base_weights: Optional[np.ndarray],
    perseus_alpha: float,
) -> Optional[np.ndarray]:
    """Combine user wind-rose weights with leak-free Perseus persistence weights."""
    n_sc = c_zone_rows.shape[0] // max(int(n_species), 1)
    if float(perseus_alpha) == 0.0:
        return base_weights
    from .topology import _require_perseus

    _require_perseus()
    w_accum = np.zeros(n_sc, dtype=np.float64)
    for sp_i in range(n_species):
        sl = slice(sp_i * n_sc, (sp_i + 1) * n_sc)
        grids = _fields_to_cubical_grids(c_zone_rows[sl], coords, dim)
        w_sp = compute_topological_scenario_weights(
            grids, gamma=float(perseus_alpha), coeff="Q", maxdim=1
        )
        w_accum += w_sp
    w_pers = w_accum / max(float(n_species), 1.0)
    w_pers /= float(w_pers.sum())
    if base_weights is None:
        return w_pers
    w_comb = base_weights * w_pers
    return w_comb / float(w_comb.sum())


def _fit_design_layout(
    method: str,
    c_fit: np.ndarray,
    mu_fit: np.ndarray,
    coords: np.ndarray,
    k: int,
    dim: str,
    lw: int,
    seed: int,
    morse_prune_pct: float = 0.0,
    morse_reg: float = 0.0,
    magnitude_reg: float = 0.0,
    magnitude_scale_mult: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Dispatch sensor design optimization with optional Graph-Morse or Magnitude regularisation."""
    if float(magnitude_reg) > 0.0:
        if float(morse_reg) > 0.0 or float(morse_prune_pct) > 0.0:
            raise ValueError("Cannot combine --magnitude-reg with --morse-reg or --morse-prune-pct.")
        if method != "GBM-SV-MS":
            raise ValueError("--magnitude-reg requires --method GBM-SV-MS in gbm design.")
        proj = coords[:, [0, 2]] if (dim.upper() == "3D" and coords.shape[1] == 3) else coords
        pools = build_soft_voronoi_cover(proj, k=k, overlap_pct=50.0, seed=seed)
        M, target = prepare_objective(c_fit, mu_fit, objective="rel")
        return solve_bcd_magnitude(
            M,
            target,
            coords,
            pools,
            lam_mag=float(magnitude_reg),
            t_mult=float(magnitude_scale_mult),
            n_starts=3,
            max_sweeps=15,
        )

    if float(morse_prune_pct) <= 0.0 and float(morse_reg) <= 0.0:
        return run_method(method, c_fit, mu_fit, coords, k=k, dim=dim, lw=lw, seed=seed)

    tau = compute_graph_morse_extremality(coords, c_fit, k_nn=6)
    if method == "GBM-SV-MS":
        proj = coords[:, [0, 2]] if (dim.upper() == "3D" and coords.shape[1] == 3) else coords
        pools = build_soft_voronoi_cover(proj, k=k, overlap_pct=50.0, seed=seed)
        if float(morse_prune_pct) > 0.0:
            pools = prune_pools_by_morse(pools, tau, prune_pct=float(morse_prune_pct))
        M, target = prepare_objective(c_fit, mu_fit, objective="rel")
        return solve_bcd_morse(
            M,
            target,
            coords,
            pools,
            extremality=tau,
            morse_reg=float(morse_reg),
        )

    if float(morse_reg) > 0.0:
        raise ValueError("--morse-reg requires --method GBM-SV-MS in gbm design.")

    # Prune top extreme candidate subset for general baseline comparison
    thresh = float(np.quantile(tau, 1.0 - float(morse_prune_pct) / 100.0))
    keep = (tau < thresh) | (tau <= 0.0)
    min_keep = min(len(coords), max(int(k), 2 * int(k)))
    if int(keep.sum()) < min_keep:
        keep_idx = np.sort(np.argsort(tau, kind="mergesort")[:min_keep])
    else:
        keep_idx = np.flatnonzero(keep)
    sel_sub, info = run_method(
        method,
        c_fit[:, keep_idx],
        mu_fit,
        coords[keep_idx],
        k=k,
        dim=dim,
        lw=lw,
        seed=seed,
    )
    return keep_idx[sel_sub], info


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gbm",
        description="Spatially stratified multi-scenario sensor placement CLI (v2.2.0) for ventilated livestock buildings",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Fit on one CSV with X,Y,Z,Carbon columns (single-field smoke CLI)")
    p_run.add_argument("csv")
    p_run.add_argument("--method", "-m", default="GBM-SV-MS", choices=KNOWN_METHODS)
    p_run.add_argument("--dim", "-d", choices=["2D", "3D"], default="3D")
    p_run.add_argument("--gas", choices=["CO2", "NH3", "other"], default="CO2")
    p_run.add_argument("--lw", type=int, default=2)
    p_run.add_argument("--k", type=int, default=10)
    p_run.add_argument("--seed", type=int, default=0)

    p_des = sub.add_parser(
        "design",
        help="Optimise a stationary layout across multiple scenario CSVs with interior masking, LOSO CV & CSV export",
    )
    p_des.add_argument("--scenarios", "-s", nargs="+", required=True, help="One or more scenario CSV paths")
    p_des.add_argument(
        "--conc-col",
        default="Carbon",
        help="Concentration column(s), comma-separated for joint multi-gas placement (e.g. CO2,NH3)",
    )
    p_des.add_argument("--method", "-m", default="GBM-SV-MS", choices=KNOWN_METHODS)
    p_des.add_argument("--dim", "-d", choices=["2D", "3D"], default="3D")
    p_des.add_argument("--zone", default="full", choices=MOUNTING_ZONES)
    p_des.add_argument("--k", type=int, default=10)
    p_des.add_argument("--lw", type=int, default=0, help="Aspect ratio LW (0 = infer from Z/X span)")
    p_des.add_argument("--eave-y", type=float, default=5.5, help="Symmetric centred gable sidewall eave height (m)")
    p_des.add_argument("--ridge-y", type=float, default=11.5, help="Symmetric centred gable ridge height (m)")
    p_des.add_argument("--min-y", type=float, default=3.0, help="Minimum overhead clearance (m)")
    p_des.add_argument("--alley-half-width", type=float, default=3.5, help="Half-width |X - X_ridge| of feed alley (m)")
    p_des.add_argument("--alley-min-y", type=float, default=4.0, help="Raised feed-alley clearance (m)")
    p_des.add_argument("--truss-spacing", type=float, default=5.7, help="Roof-truss bay spacing along Z (m)")
    p_des.add_argument("--truss-offset", type=float, default=None, help="First truss bay offset from Z_min (m)")
    p_des.add_argument("--truss-tol", type=float, default=0.55, help="Allowed +/- axial offset from truss bay (m)")
    p_des.add_argument("--interior-col", default=None, help="Optional boolean/0-1 column marking true interior cells (per-fold isolated in CV)")
    p_des.add_argument("--volume-col", default=None, help="Optional positive cell-volume column for domain target mean")
    p_des.add_argument(
        "--no-gable-filter",
        action="store_true",
        help="Disable automatic exclusion of 3D rows above the inferred eave-to-ridge roof line",
    )
    p_des.add_argument(
        "--scenario-weights",
        default=None,
        help="Optional comma-separated positive weights matching --scenarios order (applied uniformly via capped integer row replication)",
    )
    p_des.add_argument(
        "--perseus-weights",
        type=float,
        default=0.0,
        help="Perseus persistence scenario-weighting exponent alpha (0 disables; requires perseus-tda; applied via capped integer row replication)",
    )
    p_des.add_argument(
        "--morse-prune-pct",
        type=float,
        default=0.0,
        help="Prune top X%% highest Graph-Morse extremality candidate cells before cover optimization (0 disables)",
    )
    p_des.add_argument(
        "--morse-reg",
        type=float,
        default=0.0,
        help="Discrete Morse extremality regularization weight lambda >= 0 in BCD objective (0 disables)",
    )
    p_des.add_argument(
        "--magnitude-reg",
        type=float,
        default=0.0,
        help="Metric-space Magnitude regularisation weight lambda >= 0 in BCD objective (0 disables; e.g. 0.15)",
    )
    p_des.add_argument(
        "--magnitude-scale-mult",
        type=float,
        default=1.0,
        help="Scale multiplier for automatic Magnitude length-scale t (default 1.0)",
    )
    p_des.add_argument("--no-cv", action="store_true", help="Skip Leave-One-Scenario-Out cross-validation check")
    p_des.add_argument("--seed", type=int, default=0)
    p_des.add_argument("--out-csv", default=None, help="Optional path to export installable sensor coordinates CSV")

    args = parser.parse_args(argv)

    if args.cmd == "run":
        df = pd.read_csv(args.csv)
        coord_cols = ["X", "Z"] if args.dim == "2D" else ["X", "Y", "Z"]
        coords = df[coord_cols].to_numpy(dtype=np.float32)
        c_mat = df["Carbon"].to_numpy(dtype=np.float32)[None, :]
        mu_vec = np.array([float(c_mat.mean())], dtype=np.float64)
        sel, info = run_method(
            args.method,
            c_mat,
            mu_vec,
            coords,
            k=args.k,
            dim=args.dim,
            lw=args.lw,
            seed=args.seed,
        )
        metrics = compute_metrics(c_mat, mu_vec, sel, gas=args.gas)
        print(f"method={args.method} k={args.k} dim={args.dim} rel_mae={metrics['rel_mae_pct']:.3f}% info={info}")
        print(f"selected_indices={sel.tolist()}")
        return 0

    if args.cmd == "design":
        coord_cols = ["X", "Z"] if args.dim == "2D" else ["X", "Y", "Z"]
        conc_cols = [c.strip() for c in args.conc_col.split(",") if c.strip()]
        scenario_paths = list(args.scenarios)
        if args.scenario_weights is not None:
            sc_weights = np.array([float(x) for x in args.scenario_weights.split(",") if x.strip()], dtype=np.float64)
            if len(sc_weights) != len(scenario_paths) or np.any(~np.isfinite(sc_weights)) or np.any(sc_weights <= 0.0):
                raise ValueError("--scenario-weights must provide one positive finite weight per scenario CSV.")
            sc_weights /= sc_weights.sum()
        else:
            sc_weights = None
            scenario_paths = sorted(scenario_paths)

        if float(args.magnitude_reg) < 0.0:
            raise ValueError(f"--magnitude-reg must be >= 0, got {args.magnitude_reg}")
        if float(args.magnitude_scale_mult) <= 0.0:
            raise ValueError(f"--magnitude-scale-mult must be > 0, got {args.magnitude_scale_mult}")
        if float(args.magnitude_reg) > 0.0 and float(args.morse_reg) > 0.0:
            raise ValueError("Cannot combine --magnitude-reg and --morse-reg simultaneously.")
        if float(args.magnitude_reg) > 0.0 and float(args.morse_prune_pct) > 0.0:
            raise ValueError("Cannot combine --magnitude-reg and --morse-prune-pct simultaneously.")
        if float(args.magnitude_reg) > 0.0 and args.method != "GBM-SV-MS":
            raise ValueError("--magnitude-reg requires --method GBM-SV-MS in gbm design.")

        try:
            if float(args.perseus_weights) != 0.0:
                from .topology import _require_perseus

                _require_perseus()

            c_raw, coords_raw, interior_per_sc, vol_weights = _load_scenario_matrix(
                scenario_paths,
                coord_cols,
                conc_cols,
                interior_col=args.interior_col,
                volume_col=args.volume_col,
            )

            interior_col_all = np.all(interior_per_sc, axis=0) if interior_per_sc is not None else None
            interior_mask, zone_mask, roof_y_raw, x_ridge = _build_zone_mask_and_ceiling(
                coords_raw,
                args.dim,
                args.zone,
                eave_y=args.eave_y,
                ridge_y=args.ridge_y,
                min_y=args.min_y,
                alley_half_width=args.alley_half_width,
                alley_min_y=args.alley_min_y,
                truss_spacing=args.truss_spacing,
                truss_tol=args.truss_tol,
                truss_offset=args.truss_offset,
                interior_col_mask=interior_col_all,
                no_gable_filter=args.no_gable_filter,
            )

            n_interior = int(interior_mask.sum())
            n_excluded = int((~interior_mask).sum())
            if n_interior == 0:
                raise ValueError("Zero interior points remain after domain masking.")
            if n_excluded > 0:
                print(
                    f"[gbm design] excluded {n_excluded} exterior/masked rows outside domain bounds; "
                    f"mu_full computed over {n_interior} interior points.",
                    file=sys.stderr,
                )

            def _domain_mu(c_rows: np.ndarray, in_mask: np.ndarray) -> np.ndarray:
                if vol_weights is not None:
                    w_in = vol_weights[in_mask]
                    if float(w_in.sum()) <= 0.0:
                        raise ValueError("Sum of interior cell volumes must be > 0.")
                    w_in = w_in / float(w_in.sum())
                    return (c_rows[:, in_mask].astype(np.float64) * w_in[None, :]).sum(axis=1, dtype=np.float64)
                return c_rows[:, in_mask].mean(axis=1, dtype=np.float64)

            mu_full = _domain_mu(c_raw, interior_mask)

            if int(zone_mask.sum()) < args.k:
                raise ValueError(f"Zone '{args.zone}' leaves {int(zone_mask.sum())} feasible candidates (< k={args.k}).")

            coords = coords_raw[zone_mask]
            c_zone = c_raw[:, zone_mask]
            roof_y = roof_y_raw[zone_mask]

            z_ax = 1 if args.dim == "2D" else 2
            lw = args.lw if args.lw > 0 else max(1, int(round(np.ptp(coords[:, z_ax]) / max(float(np.ptp(coords[:, 0])), 1e-6))))

            coords_in = coords_raw[interior_mask]
            c_in = c_raw[:, interior_mask]
            sc_weights_eff = _combine_perseus_scenario_weights(
                c_in,
                coords_in,
                args.dim,
                len(conc_cols),
                sc_weights,
                args.perseus_weights,
            )
            c_fit, mu_fit = _apply_scenario_weights_training(c_zone, mu_full, len(conc_cols), sc_weights_eff)
            sel, info = _fit_design_layout(
                args.method,
                c_fit,
                mu_fit,  # Always evaluate against true interior domain mean mu_full!
                coords,
                k=args.k,
                dim=args.dim,
                lw=lw,
                seed=args.seed,
                morse_prune_pct=args.morse_prune_pct,
                morse_reg=args.morse_reg,
                magnitude_reg=args.magnitude_reg,
                magnitude_scale_mult=args.magnitude_scale_mult,
            )

            # Evaluate in-sample error AND Leave-One-Scenario-Out / 10-fold CV error when n_scenarios >= 2
            n_sc = len(scenario_paths)
            overall_in = compute_metrics(c_zone, mu_full, sel, gas="other")
            d1 = _dropout_rel_mae(c_zone, mu_full, sel, 1)
            d2 = _dropout_rel_mae(c_zone, mu_full, sel, 2)

            loso_overall_str = "N/A (single scenario)" if n_sc < 2 else "N/A (CV disabled)"
            per_species_cv: List[float] = []
            if n_sc >= 2 and not args.no_cv:
                folds: List[Tuple[np.ndarray, np.ndarray]] = []
                if n_sc <= 10:
                    for te_s in range(n_sc):
                        tr_s = np.array([i for i in range(n_sc) if i != te_s], dtype=np.int32)
                        folds.append((tr_s, np.array([te_s], dtype=np.int32)))
                else:
                    edges = np.linspace(0, n_sc, 11, dtype=int)
                    for fi in range(10):
                        te_s_arr = np.arange(edges[fi], edges[fi + 1], dtype=np.int32)
                        tr_s_arr = np.concatenate([np.arange(0, edges[fi]), np.arange(edges[fi + 1], n_sc)]).astype(np.int32)
                        folds.append((tr_s_arr, te_s_arr))

                cv_per_sp_errs: List[List[float]] = [[] for _ in conc_cols]
                cv_sc_w: List[float] = []
                for tr_s, te_s in folds:
                    tr_rows = np.array([ci * n_sc + int(s) for ci in range(len(conc_cols)) for s in tr_s], dtype=np.int32)
                    in_col_tr = np.all(interior_per_sc[tr_s], axis=0) if interior_per_sc is not None else None
                    in_mask_tr, zone_mask_tr, _, _ = _build_zone_mask_and_ceiling(
                        coords_raw,
                        args.dim,
                        args.zone,
                        eave_y=args.eave_y,
                        ridge_y=args.ridge_y,
                        min_y=args.min_y,
                        alley_half_width=args.alley_half_width,
                        alley_min_y=args.alley_min_y,
                        truss_spacing=args.truss_spacing,
                        truss_tol=args.truss_tol,
                        truss_offset=args.truss_offset,
                        interior_col_mask=in_col_tr,
                        no_gable_filter=args.no_gable_filter,
                    )
                    if int(zone_mask_tr.sum()) < args.k:
                        raise ValueError(f"Training fold leaves {int(zone_mask_tr.sum())} feasible candidates (< k={args.k}).")
                    coords_tr = coords_raw[zone_mask_tr]
                    coords_in_tr = coords_raw[in_mask_tr]
                    c_in_tr = c_raw[tr_rows][:, in_mask_tr]
                    c_zone_tr = c_raw[tr_rows][:, zone_mask_tr]
                    mu_tr_fold = _domain_mu(c_raw[tr_rows], in_mask_tr)
                    lw_tr = args.lw if args.lw > 0 else max(1, int(round(np.ptp(coords_tr[:, z_ax]) / max(float(np.ptp(coords_tr[:, 0])), 1e-6))))

                    w_tr = sc_weights[tr_s] if sc_weights is not None else None
                    w_tr_eff = _combine_perseus_scenario_weights(
                        c_in_tr,
                        coords_in_tr,
                        args.dim,
                        len(conc_cols),
                        w_tr,
                        args.perseus_weights,
                    )
                    c_f_tr, mu_f_tr = _apply_scenario_weights_training(c_zone_tr, mu_tr_fold, len(conc_cols), w_tr_eff)
                    sel_cv, _ = _fit_design_layout(
                        args.method,
                        c_f_tr,
                        mu_f_tr,
                        coords_tr,
                        k=args.k,
                        dim=args.dim,
                        lw=lw_tr,
                        seed=args.seed,
                        morse_prune_pct=args.morse_prune_pct,
                        morse_reg=args.morse_reg,
                        magnitude_reg=args.magnitude_reg,
                        magnitude_scale_mult=args.magnitude_scale_mult,
                    )
                    raw_sel_cv = np.flatnonzero(zone_mask_tr)[sel_cv]
                    for s in te_s:
                        cv_sc_w.append(float(sc_weights[int(s)]) if sc_weights is not None else 1.0)
                    for ci in range(len(conc_cols)):
                        for s in te_s:
                            te_row = ci * n_sc + int(s)
                            in_col_s = interior_per_sc[int(s)] if interior_per_sc is not None else None
                            in_mask_s, _, _, _ = _build_zone_mask_and_ceiling(
                                coords_raw,
                                args.dim,
                                args.zone,
                                eave_y=args.eave_y,
                                ridge_y=args.ridge_y,
                                min_y=args.min_y,
                                alley_half_width=args.alley_half_width,
                                alley_min_y=args.alley_min_y,
                                truss_spacing=args.truss_spacing,
                                truss_tol=args.truss_tol,
                                truss_offset=args.truss_offset,
                                interior_col_mask=in_col_s,
                                no_gable_filter=args.no_gable_filter,
                            )
                            mu_te_s = float(_domain_mu(c_raw[te_row : te_row + 1], in_mask_s)[0])
                            pred_s = float(c_raw[te_row, raw_sel_cv].mean(dtype=np.float64))
                            err_s = abs(pred_s - mu_te_s) / max(abs(mu_te_s), 1e-30) * 100.0
                            cv_per_sp_errs[ci].append(err_s)
                w_arr = np.asarray(cv_sc_w, dtype=np.float64)
                w_arr /= w_arr.sum()
                per_species_cv = [float(np.sum(w_arr * np.asarray(lst))) for lst in cv_per_sp_errs]
                loso_overall_str = f"{float(np.mean(per_species_cv)):.2f}%"
        except ImportError as exc:
            print(f"[gbm design] error: {exc}", file=sys.stderr)
            return 2

        mag_tag = (
            f" magnitude={float(info['magnitude']):.3f} mag_per_k={float(info['mag_per_k']):.3f}"
            if float(args.magnitude_reg) > 0.0 and "magnitude" in info
            else ""
        )
        print(
            f"method={args.method} zone={args.zone} k={args.k} n_scenarios={n_sc} interior={n_interior} feasible={len(coords)} "
            f"in_sample_rel_mae={overall_in['rel_mae_pct']:.2f}% loso_cv_rel_mae={loso_overall_str} "
            f"p95={overall_in['rel_p95_pct']:.2f}% drop1={d1:.2f}% drop2={d2:.2f}%{mag_tag}"
        )
        if float(args.magnitude_reg) > 0.0 and has_perseus_magnitude():
            mh = compute_magnitude_homology(coords[sel], lmax=3, normalize=True)
            print(
                f"  perseus.magnitude (l<=3): MH_00={mh['mh_00']} MH_11={mh['mh_11']} "
                f"off_diag={mh['off_diagonal_rank']} torsion={mh['n_torsion_groups']} "
                f"euler_ok={mh['euler_exact_match']}"
            )
        for ci, col in enumerate(conc_cols):
            sl = slice(ci * n_sc, (ci + 1) * n_sc)
            cm = compute_metrics(c_zone[sl], mu_full[sl], sel, gas="other")
            cv_tag = f" loso_cv_rel_mae={per_species_cv[ci]:.2f}%" if per_species_cv else ""
            print(f"  species={col}: in_sample_rel_mae={cm['rel_mae_pct']:.2f}%{cv_tag} p95={cm['rel_p95_pct']:.2f}%")

        pts = coords[sel]
        if args.dim == "3D":
            y_sel = pts[:, 1]
            drops = np.maximum(0.0, roof_y[sel] - y_sel)
            z_mid = 0.5 * (float(coords[:, 2].min()) + float(coords[:, 2].max()))
            man_y = min(args.min_y + 1.0, args.ridge_y - 0.5)
            star_m, mst_m = _tubing_estimates(pts, x_ridge=x_ridge, manifold_y=man_y, z_mid=z_mid)
            print(
                f"  elevation Y: median={np.median(y_sel):.2f} m, IQR=[{np.percentile(y_sel,25):.2f}, "
                f"{np.percentile(y_sel,75):.2f}] m, drop_length_range=[{drops.min():.2f}, {drops.max():.2f}] m, "
                f"tubing_star_m={star_m:.1f}, tubing_mst_m={mst_m:.1f}"
            )
            out_df = pd.DataFrame({
                "sensor_id": np.arange(1, args.k + 1),
                "X_m": np.round(pts[:, 0], 3),
                "Y_m": np.round(y_sel, 3),
                "Z_m": np.round(pts[:, 2], 3),
                "ceiling_y_m": np.round(roof_y[sel], 3),
                "drop_length_m": np.round(drops, 3),
                "zone": args.zone,
            })
        else:
            out_df = pd.DataFrame({
                "sensor_id": np.arange(1, args.k + 1),
                "X_m": np.round(pts[:, 0], 3),
                "Z_m": np.round(pts[:, 1], 3),
                "zone": args.zone,
            })

        if args.out_csv:
            os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
            out_df.to_csv(args.out_csv, index=False)
            print(f"  exported installable layout -> {args.out_csv}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
