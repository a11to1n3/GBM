"""GBM command-line interface (v2.0): single-field smoke run & multi-scenario barn design.

Subcommands
-----------
- ``gbm run <csv>``: Fit one layout on a single CSV concentration field (`X,Y,Z,Carbon`).
- ``gbm design --scenarios s1.csv ...``: Jointly optimise a fixed equal-weight stationary
  sensor or pneumatic-manifold layout across multiple CFD/empirical scenario CSVs with
  practical barn mounting zones (`full`, `overhead`, `overhead_4m_alley`, `overhead_truss`,
  `roof_near`), optional multi-gas concatenation (`--conc-col CO2,NH3`), dropout check,
  and direct CSV export (`sensor_id, X_m, Y_m, Z_m, ceiling_y_m, drop_length_m, zone`).
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .geometry import compute_metrics
from .methods import run_method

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

MOUNTING_ZONES = ["full", "overhead", "overhead_4m_alley", "overhead_truss", "roof_near"]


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
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute admissible mounting mask and linear gable-roof ceiling height per candidate point."""
    n = len(coords)
    if dim == "2D":
        return np.ones(n, dtype=bool), np.full(n, float(ridge_y), dtype=np.float32)

    xs = coords[:, 0]
    ys = coords[:, 1]
    zs = coords[:, 2]
    half_w = max(float(np.max(np.abs(xs))), 1e-6)
    x_ridge = 0.5 * (float(xs.min()) + float(xs.max()))
    roof_y = (eave_y + (ridge_y - eave_y) * np.maximum(0.0, 1.0 - np.abs(xs - x_ridge) / half_w)).astype(np.float32)
    roof_y = np.maximum(roof_y, ys)

    if zone == "full":
        mask = np.ones(n, dtype=bool)
    elif zone == "overhead":
        mask = (ys >= min_y) & (ys <= roof_y - 0.35)
    elif zone == "overhead_4m_alley":
        req_y = np.where(np.abs(xs - x_ridge) <= alley_half_width, alley_min_y, min_y)
        mask = (ys >= req_y) & (ys <= roof_y - 0.35)
    elif zone == "overhead_truss":
        z_min, z_max = float(zs.min()), float(zs.max())
        z_bays = np.arange(z_min + truss_spacing, z_max - 1.0, truss_spacing, dtype=np.float32)
        if len(z_bays) == 0:
            z_bays = np.array([0.5 * (z_min + z_max)], dtype=np.float32)
        near_truss = np.min(np.abs(zs[:, None] - z_bays[None, :]), axis=1) <= truss_tol
        mask = (ys >= min_y) & (ys <= roof_y - 0.35) & near_truss
    elif zone == "roof_near":
        mask = (ys >= min_y) & (ys >= roof_y - 1.50) & (ys <= roof_y - 0.25)
    else:
        raise ValueError(f"Unknown zone={zone}")
    return mask, roof_y


def _load_scenario_matrix(
    paths: List[str], coord_cols: List[str], conc_cols: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load multiple scenario CSVs and stack (S_eff, N) concentrations alongside true domain means."""
    coords_ref: Optional[np.ndarray] = None
    per_col_rows: dict[str, List[np.ndarray]] = {col: [] for col in conc_cols}
    for p in paths:
        df = pd.read_csv(p)
        coords = df[coord_cols].to_numpy(dtype=np.float32)
        if coords_ref is None:
            coords_ref = coords
        elif coords.shape != coords_ref.shape or not np.allclose(coords, coords_ref, atol=1e-4):
            raise ValueError(f"Coordinate mismatch in scenario CSV '{p}' vs '{paths[0]}'")
        for col in conc_cols:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' missing in '{p}'. Available: {list(df.columns)}")
            per_col_rows[col].append(df[col].to_numpy(dtype=np.float32))

    assert coords_ref is not None
    blocks, mu_blocks, gas_tags = [], [], []
    for col in conc_cols:
        mat = np.stack(per_col_rows[col], axis=0)
        blocks.append(mat)
        mu_blocks.append(mat.mean(axis=1, dtype=np.float64))
        gas_tags.extend([col] * len(paths))
    return np.vstack(blocks), np.concatenate(mu_blocks), coords_ref, gas_tags


def _dropout_rel_mae(C_mat: np.ndarray, mu_vec: np.ndarray, sel: np.ndarray, n_drop: int) -> float:
    k = len(sel)
    if k <= n_drop or n_drop <= 0:
        return float("nan")
    errs = []
    denom = np.maximum(mu_vec, 1e-30)
    for sub in itertools.combinations(range(k), k - n_drop):
        preds = C_mat[:, sel[list(sub)]].mean(axis=1, dtype=np.float64)
        errs.append(float(np.mean(np.abs(preds - mu_vec) / denom) * 100.0))
    return float(np.mean(errs))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gbm",
        description="Spatially stratified multi-scenario sensor placement CLI for ventilated livestock buildings",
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
        help="Optimise a stationary layout across multiple scenario CSVs with barn mounting zones & CSV export",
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
    p_des.add_argument("--eave-y", type=float, default=5.5, help="Gable sidewall eave height (m) for drop lengths")
    p_des.add_argument("--ridge-y", type=float, default=11.5, help="Gable ridge height (m) for drop lengths")
    p_des.add_argument("--min-y", type=float, default=3.0, help="Minimum overhead clearance (m)")
    p_des.add_argument("--alley-half-width", type=float, default=3.5, help="Half-width |X| of feed alley (m)")
    p_des.add_argument("--alley-min-y", type=float, default=4.0, help="Raised feed-alley clearance (m)")
    p_des.add_argument("--truss-spacing", type=float, default=5.7, help="Roof-truss bay spacing along Z (m)")
    p_des.add_argument("--truss-tol", type=float, default=0.55, help="Allowed +/- axial offset from truss bay (m)")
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
        c_full, mu_full, coords_full, _ = _load_scenario_matrix(sorted(args.scenarios), coord_cols, conc_cols)

        mask, roof_y_full = _build_zone_mask_and_ceiling(
            coords_full,
            args.dim,
            args.zone,
            eave_y=args.eave_y,
            ridge_y=args.ridge_y,
            min_y=args.min_y,
            alley_half_width=args.alley_half_width,
            alley_min_y=args.alley_min_y,
            truss_spacing=args.truss_spacing,
            truss_tol=args.truss_tol,
        )
        if int(mask.sum()) < args.k:
            raise ValueError(f"Zone '{args.zone}' leaves {int(mask.sum())} feasible candidates (< k={args.k}).")

        coords = coords_full[mask]
        c_zone = c_full[:, mask]
        roof_y = roof_y_full[mask]

        z_ax = 1 if args.dim == "2D" else 2
        lw = args.lw if args.lw > 0 else max(1, int(round(np.ptp(coords[:, z_ax]) / max(float(np.ptp(coords[:, 0])), 1e-6))))

        sel, info = run_method(
            args.method,
            c_zone,
            mu_full,  # Always evaluate against true full-domain interior mean mu_full!
            coords,
            k=args.k,
            dim=args.dim,
            lw=lw,
            seed=args.seed,
        )

        # Print per-species & combined Rel MAE + dropout resilience
        n_sc = len(args.scenarios)
        overall_m = compute_metrics(c_zone, mu_full, sel, gas="other")
        d1 = _dropout_rel_mae(c_zone, mu_full, sel, 1)
        d2 = _dropout_rel_mae(c_zone, mu_full, sel, 2)
        print(
            f"method={args.method} zone={args.zone} k={args.k} n_scenarios={n_sc} feasible={len(coords)} "
            f"rel_mae={overall_m['rel_mae_pct']:.2f}% p95={overall_m['rel_p95_pct']:.2f}% "
            f"drop1={d1:.2f}% drop2={d2:.2f}%"
        )
        for ci, col in enumerate(conc_cols):
            sl = slice(ci * n_sc, (ci + 1) * n_sc)
            cm = compute_metrics(c_zone[sl], mu_full[sl], sel, gas="other")
            print(f"  species={col}: rel_mae={cm['rel_mae_pct']:.2f}% p95={cm['rel_p95_pct']:.2f}%")

        pts = coords[sel]
        if args.dim == "3D":
            y_sel = pts[:, 1]
            drops = np.maximum(0.0, roof_y[sel] - y_sel)
            print(
                f"  elevation Y: median={np.median(y_sel):.2f} m, IQR=[{np.percentile(y_sel,25):.2f}, "
                f"{np.percentile(y_sel,75):.2f}] m, drop_length_range=[{drops.min():.2f}, {drops.max():.2f}] m"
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
