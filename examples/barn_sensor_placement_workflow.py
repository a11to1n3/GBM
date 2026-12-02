#!/usr/bin/env python3
"""Practitioner Barn Sensor Placement Workflow (v2.0.2, CPU synthetic demo).

Demonstrates the recommended agricultural commissioning workflow for a naturally
ventilated gable-roof dairy barn (W = 34.2 m, L = 68.4 m, LW = 2) across 12
wind/convection scenarios:
  1. Construct true interior gable-roof domain (excluding exterior air above roof).
  2. Apply practical mounting clearances (4.0 m feed alley & 5.7 m roof trusses).
  3. Jointly optimise k = 10 dual-gas (CO2 + NH3) locations using GBM-SV-MS and evaluate
     held-out Leave-One-Angle-Out CV as well as in-sample fit.
  4. Compare CO2-only vs joint placement on CO2-balance ratio MAE (Delta NH3 / Delta CO2),
     print an installable drop-tube schedule, estimate star tubing length, and check dropout.
"""
from __future__ import annotations

import itertools
import numpy as np

from gbm.covers import build_soft_voronoi_cover
from gbm.geometry import compute_metrics
from gbm.methods import prepare_objective, solve_bcd


def make_synthetic_barn(n_x: int = 36, n_y: int = 16, n_z: int = 48):
    """Build a synthetic 3D gable-roof barn domain + 12 CO2 & NH3 ventilation scenarios."""
    xs = np.linspace(-17.1, 17.1, n_x, dtype=np.float32)
    ys = np.linspace(0.4, 11.5, n_y, dtype=np.float32)
    zs = np.linspace(-34.2, 34.2, n_z, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    roof_y = 5.5 + (11.5 - 5.5) * (1.0 - np.abs(X) / 17.1)
    inside = Y <= roof_y + 1e-3

    # Full-interior voxel coordinates
    xi, yi, zi = X[inside], Y[inside], Z[inside]
    coords_full = np.column_stack([xi, yi, zi]).astype(np.float32)
    roof_full = roof_y[inside].astype(np.float32)

    # Generate 12 scenarios spanning 3 wind directions x 4 ventilation intensities
    rng = np.random.default_rng(7)
    co2_list, nh3_list = [], []
    aoz_y = np.exp(-0.35 * np.maximum(yi - 1.2, 0.0))
    for angle_deg in (0.0, 45.0, 90.0):
        th = np.deg2rad(angle_deg)
        ux, uz = np.cos(th), np.sin(th)
        for vent in (0.7, 1.0, 1.4, 1.9):
            drift = 0.015 * (ux * zi + uz * xi)
            plume = np.clip(1.0 + 0.55 * np.sin(0.18 * xi + 0.08 * zi + th) + drift, 0.25, 2.5)
            # Excess CO2 (~5e-5 mass fraction) vs tracer NH3 (~4e-9 mass fraction)
            c_co2 = (4.5e-5 / vent) * (0.45 + 0.55 * aoz_y) * plume + rng.normal(0.0, 1e-6, size=len(xi))
            floor_y = np.exp(-0.55 * np.maximum(yi - 0.5, 0.0))
            c_nh3 = (3.8e-9 / vent) * (0.30 + 0.70 * floor_y) * np.clip(plume + 0.2 * np.cos(0.12 * zi), 0.2, 3.0)
            co2_list.append(np.maximum(c_co2, 1e-8).astype(np.float32))
            nh3_list.append(np.maximum(c_nh3, 1e-12).astype(np.float32))

    C_co2 = np.stack(co2_list, axis=0)
    C_nh3 = np.stack(nh3_list, axis=0)
    mu_co2 = C_co2.mean(axis=1, dtype=np.float64)
    mu_nh3 = C_nh3.mean(axis=1, dtype=np.float64)
    return coords_full, roof_full, C_co2, mu_co2, C_nh3, mu_nh3


def dropout_mae(C: np.ndarray, mu: np.ndarray, sel: np.ndarray, n_drop: int) -> float:
    errs = []
    k = len(sel)
    for sub in itertools.combinations(range(k), k - n_drop):
        pred = C[:, sel[list(sub)]].mean(axis=1, dtype=np.float64)
        errs.append(float(np.mean(np.abs(pred - mu) / mu) * 100.0))
    return float(np.mean(errs))


def main():
    coords, roof_y, C_co2, mu_co2, C_nh3, mu_nh3 = make_synthetic_barn()
    xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]

    # Step 1: Restrict candidate placement to 5.7 m roof-truss bays + 4.0 m central alley clearance
    z_bays = np.arange(-34.2 + 5.7, 34.2 - 1.0, 5.7, dtype=np.float32)
    near_truss = np.min(np.abs(zs[:, None] - z_bays[None, :]), axis=1) <= 0.55
    min_y = np.where(np.abs(xs) <= 3.5, 4.0, 3.0)
    truss_mask = (ys >= min_y) & (ys <= roof_y - 0.35) & near_truss

    coords_z = coords[truss_mask]
    roof_z = roof_y[truss_mask]
    C_co2_z = C_co2[:, truss_mask]
    C_nh3_z = C_nh3[:, truss_mask]

    print(f"Interior barn voxels: {len(coords):,} | 5.7 m truss + 4 m alley feasible voxels: {len(coords_z):,}")

    # Step 2: Build horizontal Soft-Voronoi cover (k = 10, 50% overlap) & compare CO2-only vs Joint
    k = 10
    pools = build_soft_voronoi_cover(coords_z[:, [0, 2]], k=k, overlap_pct=50.0, seed=0)
    M_c, t_c = prepare_objective(C_co2_z, mu_co2, "rel")
    M_n, t_n = prepare_objective(C_nh3_z, mu_nh3, "rel")
    M_j = np.vstack([M_c, M_n])
    t_j = np.concatenate([t_c, t_n])

    sel_co2_only, _ = solve_bcd(M_c, t_c, coords_z, pools, n_starts=3, force_cpu=True)
    sel_joint, info_j = solve_bcd(M_j, t_j, coords_z, pools, n_starts=3, force_cpu=True)

    # Step 3: Evaluate CO2, NH3, and CO2-balance ratio error (Delta NH3 / Delta CO2)
    true_ratio = mu_nh3 / mu_co2
    for name, sel in [("CO2-only", sel_co2_only), ("Joint CO2+NH3", sel_joint)]:
        m_c = compute_metrics(C_co2_z, mu_co2, sel, gas="CO2")["rel_mae_pct"]
        m_n = compute_metrics(C_nh3_z, mu_nh3, sel, gas="NH3")["rel_mae_pct"]
        est_r = C_nh3_z[:, sel].mean(axis=1, dtype=np.float64) / C_co2_z[:, sel].mean(axis=1, dtype=np.float64)
        r_mae = float(np.mean(np.abs(est_r - true_ratio) / true_ratio) * 100.0)
        print(f"  [{name:13s}] CO2 MAE={m_c:5.2f}% | NH3 MAE={m_n:5.2f}% | Ratio MAE={r_mae:5.2f}%")

    print(
        f"\nJoint 2-sensor dropout resilience: CO2 {dropout_mae(C_co2_z, mu_co2, sel_joint, 2):.2f}% | "
        f"NH3 {dropout_mae(C_nh3_z, mu_nh3, sel_joint, 2):.2f}% (BCD sweeps={info_j['n_sweeps']}, hit_cap={info_j['hit_cap']})"
    )

    # 3-fold Leave-One-Angle-Out CV check (4 scenarios per angle block)
    cv_c, cv_n = [], []
    for f_i in range(3):
        te = np.arange(f_i * 4, (f_i + 1) * 4)
        tr = np.concatenate([np.arange(0, f_i * 4), np.arange((f_i + 1) * 4, 12)])
        M_tr_j = np.vstack([M_c[tr], M_n[tr]])
        t_tr_j = np.concatenate([t_c[tr], t_n[tr]])
        sel_f, _ = solve_bcd(M_tr_j, t_tr_j, coords_z, pools, n_starts=3, force_cpu=True)
        cv_c.append(compute_metrics(C_co2_z[te], mu_co2[te], sel_f, gas="CO2")["rel_mae_pct"])
        cv_n.append(compute_metrics(C_nh3_z[te], mu_nh3[te], sel_f, gas="NH3")["rel_mae_pct"])
    print(f"Held-out 3-fold Angle-Block CV (Joint CO2+NH3): CO2 {np.mean(cv_c):.2f}% | NH3 {np.mean(cv_n):.2f}%")

    # Step 4: Print installable truss-bay drop-tube commissioning table
    print("\nCommissioning Table (Joint CO2+NH3, 5.7 m Truss Bays, 4.0 m Alley Clearance):")
    print(f"  {'ID':>2s}  {'X (m)':>7s}  {'Y (m)':>7s}  {'Z (m)':>7s}  {'Roof Y (m)':>10s}  {'Drop (m)':>8s}")
    pts = coords_z[sel_joint]
    rz = roof_z[sel_joint]
    for i, ((px, py, pz), ry) in enumerate(zip(pts, rz), 1):
        print(f"  {i:2d}  {px:7.2f}  {py:7.2f}  {pz:7.2f}  {ry:10.2f}  {max(0.0, ry - py):8.2f}")
    star_m = float(np.sum(np.abs(pts - np.array([0.0, 4.0, 0.0], dtype=np.float32)[None, :])))
    print(f"\nEstimated Manhattan star tubing run to central manifold (0, 4.0, 0): {star_m:.1f} m ({star_m / k:.1f} m/inlet)")


if __name__ == "__main__":
    main()
