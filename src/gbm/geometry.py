"""Canonical BeLuVa CFD grid loading, verified interior roof mask, and metrics."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

CO2_MASS_TO_PPM = (28.97 / 44.01) * 1e6
NH3_MASS_TO_PPM = (28.97 / 17.031) * 1e6
NH3_MASS_TO_PPB = NH3_MASS_TO_PPM * 1e3


@dataclass
class BarnEnsemble:
    lw: int
    xs: np.ndarray          # (nx,)
    ys: np.ndarray          # (ny,)
    zs: np.ndarray          # (nz,)
    inside_roof: np.ndarray # (nx, ny, nz) bool - strictly inside walls & gable roof
    roof_y_x: np.ndarray    # (nx,) roof ceiling height Y(x) along cross-section X
    y_plane_idx: int        # index closest to 3.15 m
    keys: List[str]
    regimes: List[str]
    openings: List[str]
    angles: List[str]
    co2: np.ndarray         # (S, nx, ny, nz) float32
    nh3: np.ndarray         # (S, nx, ny, nz) float32


def fit_gable_roof_mask(
    xs: np.ndarray, ys: np.ndarray, zv_union: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Derive deterministic interior barn mask and roof ceiling profile Y_roof(x)
    from permanent roof/wall zero-velocity cells.
    Returns (inside_mask (nx, ny, nz) bool, roof_y_x (nx,) float32).
    """
    nx, ny, nz = zv_union.shape
    pts_l, pts_r = [], []
    iy_start = min(max(1, int(0.4 * ny)), max(1, ny - 2))
    for iy in range(iy_start, ny):
        frac = zv_union[:, iy, :].mean(axis=1)
        lh = np.where((xs < -0.5) & (frac > 0.15))[0]
        rh = np.where((xs > 0.5) & (frac > 0.15))[0]
        if len(lh) > 0:
            pts_l.append((float(xs[lh].mean()), float(ys[iy])))
        if len(rh) > 0:
            pts_r.append((float(xs[rh].mean()), float(ys[iy])))
    if len(pts_l) < 2 or len(pts_r) < 2:
        roof_y_x = np.full(nx, float(ys.max()), dtype=np.float32)
    else:
        pts_l_arr = np.asarray(pts_l, dtype=np.float64)
        pts_r_arr = np.asarray(pts_r, dtype=np.float64)
        sl_l, ic_l = np.polyfit(pts_l_arr[:, 0], pts_l_arr[:, 1], 1)
        sl_r, ic_r = np.polyfit(pts_r_arr[:, 0], pts_r_arr[:, 1], 1)
        denom = sl_l - sl_r
        x_ridge = (ic_r - ic_l) / denom if abs(denom) > 1e-8 else 0.0
        roof_y_x = np.where(xs < x_ridge, sl_l * xs + ic_l, sl_r * xs + ic_r).astype(np.float32)
    Y_g = ys[None, :, None]
    inside = (Y_g <= roof_y_x[:, None, None] + 1e-3) & (~zv_union)
    return np.broadcast_to(inside, (nx, ny, nz)).copy(), roof_y_x


def load_beluva_lw(
    lw: int,
    npz_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
) -> BarnEnsemble:
    """Load all usable scenarios for one LW ratio into canonical (S, nx, ny, nz) arrays.

    Note: ``zv_union`` infers the single shared physical building-structure roof mask
    from structural zero-velocity cells once across the fixed barn geometry for a given
    ``lw`` rather than varying across cross-validation splits.
    """
    if npz_dir is None:
        npz_dir = os.environ.get("GBM_CFD_NPZ_DIR", os.path.join("data", "cfd_npz"))
    if manifest_path is None:
        manifest_path = os.environ.get("GBM_MANIFEST_PATH", os.path.join("data", "beluva_manifest.json"))
    with open(manifest_path) as f:
        valid = [r for r in json.load(f)["valid"] if int(r["lw"]) == int(lw)]
    valid.sort(key=lambda r: r["key"])

    first = np.load(os.path.join(npz_dir, f"{valid[0]['key']}.npz"))
    xs, ys, zs = first["xs"].astype(np.float32), first["ys"].astype(np.float32), first["zs"].astype(np.float32)
    nx, ny, nz = len(xs), len(ys), len(zs)
    S = len(valid)

    co2 = np.empty((S, nx, ny, nz), dtype=np.float32)
    nh3 = np.empty((S, nx, ny, nz), dtype=np.float32)
    zv_union = np.zeros((nx, ny, nz), dtype=bool)
    keys, regimes, openings, angles = [], [], [], []

    for i, r in enumerate(valid):
        d = np.load(os.path.join(npz_dir, f"{r['key']}.npz"))
        if not (np.allclose(xs, d["xs"]) and np.allclose(ys, d["ys"]) and np.allclose(zs, d["zs"])):
            raise ValueError(f"Coordinate mismatch in {r['key']}")
        co2[i] = d["co2"]
        nh3[i] = d["nh3"]
        zv_union |= d["zero_vel"]
        keys.append(r["key"])
        regimes.append(r["regime"])
        openings.append(r["opening"])
        angles.append(r["angle"])

    inside_roof, roof_y_x = fit_gable_roof_mask(xs, ys, zv_union)
    y_plane_idx = int(np.argmin(np.abs(ys - 3.15)))
    return BarnEnsemble(
        lw=lw, xs=xs, ys=ys, zs=zs, inside_roof=inside_roof, roof_y_x=roof_y_x,
        y_plane_idx=y_plane_idx, keys=keys, regimes=regimes, openings=openings, angles=angles,
        co2=co2, nh3=nh3,
    )


def extract_domain(
    ens: BarnEnsemble, gas: str = "CO2", dim: str = "3D", zone: str = "full"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract (C_mat, mu_vec, coords) for a given (gas, dim, zone).
    Note: mu_vec is ALWAYS the true 3D interior barn volume mean (inside_roof).
    Returns:
      C_mat: (S, N_feas) float32
      mu_vec: (S,) float64
      coords: (N_feas, d) float32 where d=3 (X,Y,Z) for 3D or d=2 (X,Z) for 2D.
    """
    field = ens.co2 if gas.upper() == "CO2" else ens.nh3
    mask_3d = ens.inside_roof
    mu_vec = field[:, mask_3d].mean(axis=1, dtype=np.float64)

    X_3d, Y_3d, Z_3d = np.meshgrid(ens.xs, ens.ys, ens.zs, indexing="ij")

    if dim.upper() == "2D":
        iy = ens.y_plane_idx
        mask_2d = mask_3d[:, iy, :]
        C_mat = field[:, :, iy, :][:, mask_2d].astype(np.float32, copy=True)
        coords = np.column_stack([X_3d[:, iy, :][mask_2d], Z_3d[:, iy, :][mask_2d]]).astype(np.float32)
        return C_mat, mu_vec, coords

    roof_y_3d = ens.roof_y_x[:, None, None]
    if zone == "full":
        feas = mask_3d
    elif zone == "overhead":
        # Mounted above animal/machinery zone (Y >= 3.0m) with >= 0.35m clearance below gable roof
        feas = mask_3d & (Y_3d >= 3.0) & (Y_3d <= roof_y_3d - 0.35)
    elif zone == "overhead_4m_alley":
        # Raised 4.0m clearance over central drive-through feed alley (|X| <= 3.5m), 3.0m elsewhere
        min_y = np.where(np.abs(X_3d) <= 3.5, 4.0, 3.0)
        feas = mask_3d & (Y_3d >= min_y) & (Y_3d <= roof_y_3d - 0.35)
    elif zone == "overhead_truss":
        # Overhead drop-tubes mounted only within +/- 0.55m of 5.7m structural truss bays
        z_min, z_max = float(ens.zs.min()), float(ens.zs.max())
        z_bays = np.arange(z_min + 5.7, z_max - 1.0, 5.7, dtype=np.float32)
        near_truss = np.min(np.abs(ens.zs[:, None] - z_bays[None, :]), axis=1) <= 0.55
        feas = mask_3d & (Y_3d >= 3.0) & (Y_3d <= roof_y_3d - 0.35) & near_truss[None, None, :]
    elif zone == "overhead_truss_alley":
        # Combines 5.7m roof-truss bays with >= 4.0m central drive-through feed-alley clearance
        min_y = np.where(np.abs(X_3d) <= 3.5, 4.0, 3.0)
        z_min, z_max = float(ens.zs.min()), float(ens.zs.max())
        z_bays = np.arange(z_min + 5.7, z_max - 1.0, 5.7, dtype=np.float32)
        near_truss = np.min(np.abs(ens.zs[:, None] - z_bays[None, :]), axis=1) <= 0.55
        feas = mask_3d & (Y_3d >= min_y) & (Y_3d <= roof_y_3d - 0.35) & near_truss[None, None, :]
    elif zone == "roof_near":
        # Purlin/truss-mounted band directly beneath gable roof (0.25m to 1.50m below ceiling, Y >= 3.0m)
        feas = mask_3d & (Y_3d >= 3.0) & (Y_3d >= roof_y_3d - 1.50) & (Y_3d <= roof_y_3d - 0.25)
    elif zone == "animal":
        feas = mask_3d & (Y_3d >= 1.0) & (Y_3d <= 2.5)
    else:
        raise ValueError(f"Unknown zone={zone}")

    C_mat = field[:, feas].astype(np.float32, copy=True)
    coords = np.column_stack([X_3d[feas], Y_3d[feas], Z_3d[feas]]).astype(np.float32)
    return C_mat, mu_vec, coords


def compute_metrics(
    C_test: np.ndarray, mu_test: np.ndarray, selected_idx: np.ndarray, gas: str = "CO2"
) -> Dict[str, float]:
    """Compute held-out Relative MAE (%), P95 Relative Error (%), Bias (%), and physical MAE."""
    preds = C_test[:, selected_idx].mean(axis=1, dtype=np.float64)
    abs_err = np.abs(preds - mu_test)
    rel_err = abs_err / np.maximum(mu_test, 1e-30) * 100.0
    signed_rel = (preds - mu_test) / np.maximum(mu_test, 1e-30) * 100.0

    g = gas.upper()
    if g == "CO2":
        scale = CO2_MASS_TO_PPM
    elif g == "NH3":
        scale = NH3_MASS_TO_PPB
    else:
        scale = 1.0

    return {
        "rel_mae_pct": float(np.mean(rel_err)),
        "rel_med_pct": float(np.median(rel_err)),
        "rel_p95_pct": float(np.percentile(rel_err, 95)),
        "rel_max_pct": float(np.max(rel_err)),
        "bias_pct": float(np.mean(signed_rel)),
        "abs_mae": float(np.mean(abs_err)),
        "phys_mae": float(np.mean(abs_err) * scale),
    }
