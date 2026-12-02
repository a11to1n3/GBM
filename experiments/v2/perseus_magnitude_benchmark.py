"""Full v2.2.0 Metric-Space Magnitude & Perseus Magnitude Homology Benchmark (Blocks M1-M4).

Evaluates strictly without test-set leakage across all 36 BeLuVa cells,
9 Yi et al. (2026) wind-tunnel tasks, BeLuVa 3D k=10 mounting zones & NH3 stress,
and a true heterogeneous-mesh multi-barn pooled coreset benchmark (LW2+LW3+LW4):
  Block M1: 36-cell BeLuVa benchmark (20 Stratified 80/20 splits + 3-fold LRO + LAO)
            comparing GBM-SV-MS against warm-started GBM-SV-Mag(0.10, 0.15,
            0.15 t=1.5, 0.25) and non-Magnitude diversity controls GBM-SV-DPP(0.15)
            and GBM-SV-Riesz(0.15), plus perseus.magnitude integral MH_{k,l}(Z)
            certification and Leinster Magnitude curve Mag(t*q)/k.
  Block M2: All 9 Yi (2026) wind-tunnel tasks (6-fold LOCO + 15-fold L2CO) using
            the exact same canonical hyperparameters (zero dataset tuning) + MH_{k,l}.
  Block M3: BeLuVa 3D k=10 mounting zones (overhead, overhead_truss) and NH3 stress.
  Block M4: True heterogeneous-mesh multi-barn pooled coreset (LW2 659k + LW3 992k
            + LW4 1.33M voxels; 193 train -> 49 held-out, 20 splits, 3D CO2 & NH3)
            comparing full-resolution coeff='Q' Perseus-FPS & Perseus-KMedoids
            against Resampled-Voxel-PCA-FPS and Random-Sub.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import math
import multiprocessing as mp
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA

try:
    import torch
except Exception:
    torch = None

from gbm.covers import build_soft_voronoi_cover
from gbm.geometry import compute_metrics, extract_domain, load_beluva_lw
from gbm.methods import (
    _as_MT,
    _centroid_start,
    _unique_snap,
    prepare_objective,
    solve_bcd,
    solve_bcd_magnitude,
)
from gbm.splits import make_beluva_splits
from gbm.topology import (
    auto_magnitude_scale,
    compute_magnitude_homology,
    compute_metric_magnitude,
    featurize_cubical_field,
    normalize_unit_coords,
    select_perseus_coreset,
)


CONDS = ["3D CO2", "2D CO2", "3D NH3", "2D NH3"]
KS = [5, 10, 20]
LWS = [2, 3, 4]

MAG_SPECS: List[Tuple[str, str, float, float]] = [
    ("GBM-SV-Mag(0.10)", "mag", 0.10, 1.0),
    ("GBM-SV-Mag(0.15)", "mag", 0.15, 1.0),
    ("GBM-SV-Mag(0.15,t=1.5)", "mag", 0.15, 1.5),
    ("GBM-SV-Mag(0.25)", "mag", 0.25, 1.0),
    ("GBM-SV-DPP(0.15)", "dpp", 0.15, 1.0),
    ("GBM-SV-Riesz(0.15)", "riesz", 0.15, 1.0),
]
ALL_M_NAMES = ["GBM-SV-MS"] + [s[0] for s in MAG_SPECS]


def _sync_cuda() -> None:
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def _check_no_nan_inf(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_no_nan_inf(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_no_nan_inf(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{path}={obj}")
    return bad


def _per_row_equal(C: np.ndarray, mu: np.ndarray, sel: np.ndarray) -> np.ndarray:
    preds = C[:, sel].mean(axis=1, dtype=np.float64)
    return np.abs(preds - mu) / np.maximum(np.abs(mu), 1e-30) * 100.0


def _summarize_splits(
    per_split: List[Dict[str, float]],
    train_maes: List[float],
    warm_times: List[float],
    scenario_lists: List[List[float]],
    mag_per_ks: List[float],
    hit_caps: List[int],
) -> Dict[str, Any]:
    arr = np.array([r["rel_mae_pct"] for r in per_split], dtype=np.float64)
    tr_arr = np.array(train_maes, dtype=np.float64)
    p95 = np.array([r["rel_p95_pct"] for r in per_split], dtype=np.float64)
    bias = np.array([r["bias_pct"] for r in per_split], dtype=np.float64)
    phys = np.array([r["phys_mae"] for r in per_split], dtype=np.float64)
    n = len(arr)
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    scen_means = [float(np.mean(vals)) if len(vals) > 0 else None for vals in scenario_lists]
    return {
        "rel_mae_mean": float(arr.mean()),
        "rel_mae_std": std,
        "train_rel_mae_mean": float(tr_arr.mean()),
        "train_test_gap": float(arr.mean() - tr_arr.mean()),
        "rel_p95_mean": float(p95.mean()),
        "bias_mean": float(bias.mean()),
        "phys_mae_mean": float(phys.mean()),
        "warm_fit_time_s": float(np.mean(warm_times)),
        "mag_per_k_mean": float(np.mean(mag_per_ks)),
        "hit_cap_frac": float(np.mean(hit_caps)),
        "per_split_rel_mae": [float(x) for x in arr],
        "per_scenario_rel_mae": scen_means,
    }


def _select_perseus_kmedoids(vectors: np.ndarray, m: int) -> np.ndarray:
    """Deterministic medoid-initialised k-medoids coreset in Perseus PI space."""
    X = np.asarray(vectors, dtype=np.float64)
    if m >= len(X):
        return np.arange(len(X), dtype=np.int64)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    init_idx, _ = select_perseus_coreset(X, m=m, standardize=False)
    meds = init_idx.tolist()
    for _ in range(10):
        assign = np.argmin(D[:, meds], axis=1)
        changed = False
        for c_i in range(m):
            mem = np.where(assign == c_i)[0]
            if len(mem) > 0:
                best_m = int(mem[int(np.argmin(D[np.ix_(mem, mem)].sum(axis=1)))])
                if best_m != meds[c_i]:
                    meds[c_i] = best_m
                    changed = True
        if not changed:
            break
    return np.asarray(meds, dtype=np.int64)


def _featurize_vol_worker(vol: np.ndarray) -> Tuple[np.ndarray, bool, int]:
    """Compute proved-Q Perseus cubical PI for one 3D scalar field."""
    fd = featurize_cubical_field(vol, maxdim=2, coeff="Q", mean_normalize=False)
    return fd["vec"], bool(fd["proof"]), int(fd["n_bad_primes"])


def _summarize_mh(certs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not certs:
        return {"n_layouts": 0}
    return {
        "n_layouts": int(len(certs)),
        "n_euler_exact_match": int(sum(1 for c in certs if c["euler_exact_match"])),
        "euler_exact_rate": float(np.mean([1.0 if c["euler_exact_match"] else 0.0 for c in certs])),
        "mean_mh00": float(np.mean([c["mh_00"] for c in certs])),
        "mean_mh11": float(np.mean([c["mh_11"] for c in certs])),
        "mean_diag_rank": float(np.mean([c["diagonal_rank"] for c in certs])),
        "mean_off_diag_rank": float(np.mean([c["off_diagonal_rank"] for c in certs])),
        "total_torsion_groups": int(sum(c["n_torsion_groups"] for c in certs)),
        "mean_seconds": float(np.mean([c["seconds"] for c in certs])),
    }


def run_block_m1_beluva36(
    ensembles: Dict[int, Any],
    splits_by_lw: Dict[int, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]],
    beluva_ref: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    print("\n=== Block M1: 36-Cell BeLuVa Magnitude vs DPP/Riesz + Perseus MH Certs ===", flush=True)
    has_gpu = bool(torch is not None and torch.cuda.is_available())
    cells_out: Dict[str, Any] = {c: {f"k={k}": {} for k in KS} for c in CONDS}
    max_sv_diff = 0.0
    n_sv_parity_gt_1e5 = 0
    mh_certs: Dict[str, List[Dict[str, Any]]] = {"GBM-SV-MS": [], "GBM-SV-Mag(0.15)": [], "GBM-SV-DPP(0.15)": []}
    mag_curve: Dict[str, Any] = {}

    for lw in LWS:
        ens = ensembles[lw]
        n_sc = len(ens.keys)
        splits = splits_by_lw[lw]
        lwkey = f"LW{lw}"

        for cond in CONDS:
            dim = "3D" if cond.startswith("3D") else "2D"
            gas = "CO2" if cond.endswith("CO2") else "NH3"
            C_all, mu_all, coords = extract_domain(ens, gas=gas, dim=dim, zone="full")
            proj = coords[:, [0, 2]] if dim == "3D" else coords
            cn = normalize_unit_coords(coords)
            use_gpu = has_gpu and (len(coords) >= 10000)
            cn_gpu = torch.as_tensor(cn, dtype=torch.float64, device="cuda") if use_gpu else None

            for k in KS:
                kkey = f"k={k}"
                cells_out[cond][kkey][lwkey] = {}
                pools_sv = build_soft_voronoi_cover(proj, k, overlap_pct=50.0, seed=0)
                c_start_sv = _centroid_start(coords, pools_sv)
                gp_g = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools_sv] if use_gpu else None
                t_auto = auto_magnitude_scale(cn, k=k, t_mult=1.0)

                for sp_name, sp_list in [
                    ("Stratified_80_20", splits["Stratified_80_20"]),
                    ("LeaveRegimeOut_3fold", splits["LeaveRegimeOut_3fold"]),
                    ("LeaveAngleOut_3fold", splits["LeaveAngleOut_3fold"]),
                ]:
                    per_b: Dict[str, List[Dict[str, float]]] = {m: [] for m in ALL_M_NAMES}
                    tr_b: Dict[str, List[float]] = {m: [] for m in ALL_M_NAMES}
                    warm_b: Dict[str, List[float]] = {m: [] for m in ALL_M_NAMES}
                    mag_b: Dict[str, List[float]] = {m: [] for m in ALL_M_NAMES}
                    cap_b: Dict[str, List[int]] = {m: [] for m in ALL_M_NAMES}
                    scen_b: Dict[str, List[List[float]]] = {m: [[] for _ in range(n_sc)] for m in ALL_M_NAMES}

                    for sp_i, (tr_idx, te_idx) in enumerate(sp_list):
                        C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
                        C_te, mu_te = C_all[te_idx], mu_all[te_idx]
                        M_tr, tgt_tr = prepare_objective(C_tr, mu_tr, "rel")
                        M_T_tr = _as_MT(M_tr)
                        MT_g = torch.from_numpy(M_T_tr).to("cuda") if use_gpu else None
                        tgt_g = torch.as_tensor(tgt_tr, dtype=torch.float32, device="cuda") if use_gpu else None

                        def _record(mname: str, sel: np.ndarray, info: Dict[str, Any], dt: float) -> None:
                            per_b[mname].append(compute_metrics(C_te, mu_te, sel, gas=gas))
                            tr_b[mname].append(compute_metrics(C_tr, mu_tr, sel, gas=gas)["rel_mae_pct"])
                            warm_b[mname].append(dt)
                            mpk = float(info["mag_per_k"]) if "mag_per_k" in info else compute_metric_magnitude(cn[sel], t_scale=t_auto) / float(k)
                            mag_b[mname].append(mpk)
                            cap_b[mname].append(int(info.get("hit_cap", 0)))
                            row_e = _per_row_equal(C_te, mu_te, sel)
                            for lj, gi in enumerate(te_idx):
                                scen_b[mname][int(gi)].append(float(row_e[lj]))

                        _sync_cuda()
                        t0 = time.perf_counter()
                        sel_sv, info_sv = solve_bcd(
                            M_tr,
                            tgt_tr,
                            coords,
                            pools_sv,
                            n_starts=3,
                            M_T=M_T_tr,
                            M_T_gpu=MT_g,
                            target_gpu=tgt_g,
                            gpu_pools=gp_g,
                            centroid_start_cache=c_start_sv,
                        )
                        _sync_cuda()
                        _record("GBM-SV-MS", sel_sv, info_sv, time.perf_counter() - t0)

                        sels_map: Dict[str, np.ndarray] = {"GBM-SV-MS": sel_sv}
                        for mname, d_kind, lam_v, t_mult in MAG_SPECS:
                            _sync_cuda()
                            t0 = time.perf_counter()
                            sel_m, info_m = solve_bcd_magnitude(
                                M_tr,
                                tgt_tr,
                                coords,
                                pools_sv,
                                lam_mag=lam_v,
                                t_mult=t_mult,
                                warm_start_sel=sel_sv,
                                diversity_kind=d_kind,
                                max_sweeps=15,
                                M_T=M_T_tr,
                                M_T_gpu=MT_g,
                                target_gpu=tgt_g,
                                gpu_pools=gp_g,
                                norm_coords=cn,
                                norm_coords_gpu=cn_gpu,
                            )
                            _sync_cuda()
                            _record(mname, sel_m, info_m, time.perf_counter() - t0)
                            sels_map[mname] = sel_m

                        # Perseus Magnitude Homology MH_{k,l}(Z) certification on Split 0 across all 36 cells
                        if sp_name == "Stratified_80_20" and sp_i == 0:
                            for cert_m in ("GBM-SV-MS", "GBM-SV-Mag(0.15)", "GBM-SV-DPP(0.15)"):
                                mh_certs[cert_m].append(
                                    compute_magnitude_homology(coords[sels_map[cert_m]], lmax=3, normalize=True)
                                )
                            if lw == 4 and cond == "3D CO2" and k == 10:
                                mults = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]
                                mag_curve = {
                                    "domain": "LW4_3D_CO2_k10_split0",
                                    "t_auto": float(t_auto),
                                    "multipliers": mults,
                                    "t_values": [float(t_auto * mv) for mv in mults],
                                    "methods": {
                                        cm: [
                                            float(compute_metric_magnitude(cn[sels_map[cm]], t_scale=t_auto * mv) / float(k))
                                            for mv in mults
                                        ]
                                        for cm in ("GBM-SV-MS", "GBM-SV-Mag(0.15)", "GBM-SV-Mag(0.15,t=1.5)", "GBM-SV-DPP(0.15)", "GBM-SV-Riesz(0.15)")
                                    },
                                }

                    cells_out[cond][kkey][lwkey][sp_name] = {
                        m: _summarize_splits(per_b[m], tr_b[m], warm_b[m], scen_b[m], mag_b[m], cap_b[m])
                        for m in ALL_M_NAMES
                    }
                    if beluva_ref is not None:
                        ref_v = float(beluva_ref[cond][kkey][lwkey][sp_name]["GBM-SV-MS"]["rel_mae_mean"])
                        cur_v = float(cells_out[cond][kkey][lwkey][sp_name]["GBM-SV-MS"]["rel_mae_mean"])
                        diff = abs(cur_v - ref_v)
                        max_sv_diff = max(max_sv_diff, diff)
                        if diff >= 1e-5:
                            n_sv_parity_gt_1e5 += 1
                            print(
                                f"  [parity note] {cond} {kkey} {lwkey} {sp_name}: "
                                f"cur={cur_v:.6f} vs ref={ref_v:.6f} (diff={diff:.2e})",
                                flush=True,
                            )

        print(
            f"  Completed Block M1 for LW{lw} (max GBM-SV-MS diff vs pilot_beluva={max_sv_diff:.2e}, "
            f"diffs>=1e-5: {n_sv_parity_gt_1e5})",
            flush=True,
        )

    return {
        "cells": cells_out,
        "max_sv_parity_diff": float(max_sv_diff),
        "n_sv_parity_gt_1e5": int(n_sv_parity_gt_1e5),
        "mh_certification_36cell_split0": {m: _summarize_mh(v) for m, v in mh_certs.items()},
        "mag_curve": mag_curve,
    }


def run_block_m2_yi(yi_dir: str) -> Dict[str, Any]:
    print("\n=== Block M2: All 9 Yi (2026) Wind-Tunnel Magnitude & Controls (Zero Tuning) ===", flush=True)
    cases = [f"Case{c}" for c in range(1, 7)]
    loco_folds = [(np.array([j for j in range(6) if j != i]), np.array([i])) for i in range(6)]
    l2co_folds = [(np.array([j for j in range(6) if j not in pr]), np.array(list(pr))) for pr in itertools.combinations(range(6), 2)]
    tasks = [
        ("3D_all_planes", ("Plane2", "Plane3", "Plane4"), "3D"),
        ("2D_Plane2", ("Plane2",), "2D"),
        ("2D_Plane3", ("Plane3",), "2D"),
    ]
    out_tasks: Dict[str, Any] = {}
    mh_yi: Dict[str, List[Dict[str, Any]]] = {"GBM-SV-MS": [], "GBM-SV-Mag(0.15)": [], "GBM-SV-DPP(0.15)": []}

    for dom, planes, dim_tag in tasks:
        frames, coords = [], None
        for c in cases:
            cat = pd.concat(
                [pd.read_csv(os.path.join(yi_dir, f"Concentration_{c}_{p}", f"Concentration_{c}{p}_TimeAveraged.csv")) for p in planes],
                ignore_index=True,
            )
            if coords is None:
                pts = cat[["X [mm]", "Y [mm]", "Z [mm]"]].values.astype(np.float32) / 1000.0
                if dim_tag == "3D":
                    coords = pts
                else:
                    keep_ax = np.sort(np.argsort(np.std(pts, axis=0))[-2:])
                    coords = pts[:, keep_ax]
            frames.append(cat["C [ppm]"].values.astype(np.float32))
        assert coords is not None
        C = np.stack(frames, axis=0)
        mu = C.mean(axis=1, dtype=np.float64)
        cn = normalize_unit_coords(coords)
        proj = coords[:, [0, 2]] if (dim_tag == "3D" and coords.shape[1] == 3) else coords
        out_tasks[dom] = {"n_points": int(len(coords))}

        for k in KS:
            pools_sv = build_soft_voronoi_cover(proj, k, overlap_pct=50.0, seed=0)
            t_auto = auto_magnitude_scale(cn, k=k, t_mult=1.0)
            k_res: Dict[str, Any] = {}
            for sp_name, flds in [("LOCO_6fold", loco_folds), ("L2CO_15fold", l2co_folds)]:
                acc_e: Dict[str, List[float]] = {m: [] for m in ALL_M_NAMES}
                acc_mag: Dict[str, List[float]] = {m: [] for m in ALL_M_NAMES}
                acc_cap: Dict[str, List[int]] = {m: [] for m in ALL_M_NAMES}
                for tr_idx, te_idx in flds:
                    M_tr, tgt_tr = prepare_objective(C[tr_idx], mu[tr_idx], "rel")
                    sel_sv, info_sv = solve_bcd(M_tr, tgt_tr, coords, pools_sv, n_starts=3, force_cpu=True)
                    acc_e["GBM-SV-MS"].append(compute_metrics(C[te_idx], mu[te_idx], sel_sv, gas="other")["rel_mae_pct"])
                    acc_mag["GBM-SV-MS"].append(compute_metric_magnitude(cn[sel_sv], t_scale=t_auto) / float(k))
                    acc_cap["GBM-SV-MS"].append(int(info_sv.get("hit_cap", 0)))

                    sels_map = {"GBM-SV-MS": sel_sv}
                    for mname, d_kind, lam_v, t_mult in MAG_SPECS:
                        sel_m, info_m = solve_bcd_magnitude(
                            M_tr,
                            tgt_tr,
                            coords,
                            pools_sv,
                            lam_mag=lam_v,
                            t_mult=t_mult,
                            warm_start_sel=sel_sv,
                            diversity_kind=d_kind,
                            max_sweeps=15,
                            norm_coords=cn,
                            force_cpu=True,
                        )
                        acc_e[mname].append(compute_metrics(C[te_idx], mu[te_idx], sel_m, gas="other")["rel_mae_pct"])
                        acc_mag[mname].append(float(info_m["mag_per_k"]))
                        acc_cap[mname].append(int(info_m["hit_cap"]))
                        sels_map[mname] = sel_m

                    for cert_m in ("GBM-SV-MS", "GBM-SV-Mag(0.15)", "GBM-SV-DPP(0.15)"):
                        mh_yi[cert_m].append(compute_magnitude_homology(coords[sels_map[cert_m]], lmax=3, normalize=True))

                k_res[sp_name] = {
                    m: {
                        "rel_mae_mean": float(np.mean(acc_e[m])),
                        "rel_mae_std": float(np.std(acc_e[m], ddof=1)),
                        "per_fold": [float(x) for x in acc_e[m]],
                        "mag_per_k_mean": float(np.mean(acc_mag[m])),
                        "hit_cap_frac": float(np.mean(acc_cap[m])),
                    }
                    for m in ALL_M_NAMES
                }
            out_tasks[dom][f"k={k}"] = k_res
            print(
                f"  Yi {dom} k={k}: LOCO SV={k_res['LOCO_6fold']['GBM-SV-MS']['rel_mae_mean']:.2f}% | "
                f"Mag0.15={k_res['LOCO_6fold']['GBM-SV-Mag(0.15)']['rel_mae_mean']:.2f}% | "
                f"DPP={k_res['LOCO_6fold']['GBM-SV-DPP(0.15)']['rel_mae_mean']:.2f}%",
                flush=True,
            )

    return {
        "tasks": out_tasks,
        "mh_certification_all_189_folds": {m: _summarize_mh(v) for m, v in mh_yi.items()},
    }


def run_block_m3_zones_and_stress(
    ensembles: Dict[int, Any],
    splits_by_lw: Dict[int, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]],
) -> Dict[str, Any]:
    print("\n=== Block M3: BeLuVa 3D k=10 Mounting Zones & NH3 Stress ===", flush=True)
    k = 10
    has_gpu = bool(torch is not None and torch.cuda.is_available())
    m3_specs = [
        ("GBM-SV-Mag(0.15)", "mag", 0.15, 1.0),
        ("GBM-SV-Mag(0.15,t=1.5)", "mag", 0.15, 1.5),
        ("GBM-SV-DPP(0.15)", "dpp", 0.15, 1.0),
        ("GBM-SV-Riesz(0.15)", "riesz", 0.15, 1.0),
    ]
    m3_names = ["GBM-SV-MS"] + [s[0] for s in m3_specs]

    # 1. Physical Mounting Zones (overhead, overhead_truss) across CO2 & NH3, 10 Stratified + 3 LRO + 3 LAO
    zones_out: Dict[str, Any] = {}
    for lw in LWS:
        ens = ensembles[lw]
        splits = splits_by_lw[lw]
        zones_out[f"LW{lw}"] = {}
        for gas in ("CO2", "NH3"):
            zones_out[f"LW{lw}"][gas] = {}
            for z in ("overhead", "overhead_truss"):
                C_all, mu_all, coords = extract_domain(ens, gas=gas, dim="3D", zone=z)
                cn = normalize_unit_coords(coords)
                pools_sv = build_soft_voronoi_cover(coords[:, [0, 2]], k, overlap_pct=50.0, seed=0)
                c_start_sv = _centroid_start(coords, pools_sv)
                use_gpu = has_gpu and (len(coords) >= 10000)
                gp_g = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools_sv] if use_gpu else None
                cn_g = torch.as_tensor(cn, dtype=torch.float64, device="cuda") if use_gpu else None
                z_res: Dict[str, Any] = {"n_feasible": int(len(coords))}

                for sp_name in ("Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"):
                    flds = splits[sp_name][:10] if sp_name == "Stratified_80_20" else splits[sp_name]
                    acc_z = {m: [] for m in m3_names}
                    for tr_idx, te_idx in flds:
                        C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
                        C_te, mu_te = C_all[te_idx], mu_all[te_idx]
                        M_tr, tgt_tr = prepare_objective(C_tr, mu_tr, "rel")
                        M_T_tr = _as_MT(M_tr)
                        MT_g = torch.from_numpy(M_T_tr).to("cuda") if use_gpu else None
                        tgt_g = torch.as_tensor(tgt_tr, dtype=torch.float32, device="cuda") if use_gpu else None

                        sel_sv, _ = solve_bcd(
                            M_tr, tgt_tr, coords, pools_sv, n_starts=3,
                            M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_g,
                            centroid_start_cache=c_start_sv,
                        )
                        acc_z["GBM-SV-MS"].append(compute_metrics(C_te, mu_te, sel_sv, gas=gas)["rel_mae_pct"])
                        for mname, d_kind, lam_v, t_mult in m3_specs:
                            sel_m, _ = solve_bcd_magnitude(
                                M_tr, tgt_tr, coords, pools_sv, lam_mag=lam_v, t_mult=t_mult,
                                warm_start_sel=sel_sv, diversity_kind=d_kind, max_sweeps=15,
                                M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_g,
                                norm_coords=cn, norm_coords_gpu=cn_g,
                            )
                            acc_z[mname].append(compute_metrics(C_te, mu_te, sel_m, gas=gas)["rel_mae_pct"])

                    z_res[sp_name] = {
                        m: {
                            "rel_mae_mean": float(np.mean(v)),
                            "rel_mae_std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                            "per_split": [float(x) for x in v],
                        }
                        for m, v in acc_z.items()
                    }
                zones_out[f"LW{lw}"][gas][z] = z_res
                print(
                    f"  Zone LW{lw} {gas} {z}: LAO SV={z_res['LeaveAngleOut_3fold']['GBM-SV-MS']['rel_mae_mean']:.2f}% | "
                    f"Mag0.15={z_res['LeaveAngleOut_3fold']['GBM-SV-Mag(0.15)']['rel_mae_mean']:.2f}% | "
                    f"Mag1.5={z_res['LeaveAngleOut_3fold']['GBM-SV-Mag(0.15,t=1.5)']['rel_mae_mean']:.2f}%",
                    flush=True,
                )

    # 2. 3D k=10 NH3 Uncertainty Stress (10 Stratified_80_20 splits, exact seeds matching Block D of pilot_perseus_tda)
    subs_d2 = [np.array(c, dtype=np.int32) for c in itertools.combinations(range(k), k - 2)]
    stress_out: Dict[str, Any] = {}
    for lw in LWS:
        ens = ensembles[lw]
        splits_10 = splits_by_lw[lw]["Stratified_80_20"][:10]
        C_all, mu_all, coords = extract_domain(ens, gas="NH3", dim="3D", zone="full")
        cn = normalize_unit_coords(coords)
        tree = cKDTree(coords)
        pools_sv = build_soft_voronoi_cover(coords[:, [0, 2]], k, overlap_pct=50.0, seed=0)
        c_start_sv = _centroid_start(coords, pools_sv)
        gp_g = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools_sv] if has_gpu else None
        cn_g = torch.as_tensor(cn, dtype=torch.float64, device="cuda") if has_gpu else None

        acc = {m: {"clean": [], "jitter_1.0": [], "dropout_2": []} for m in m3_names}
        for sp_i, (tr_idx, te_idx) in enumerate(splits_10):
            C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
            C_te, mu_te = C_all[te_idx], mu_all[te_idx]
            M_tr, tgt_tr = prepare_objective(C_tr, mu_tr, "rel")
            M_T_tr = _as_MT(M_tr)
            MT_g = torch.from_numpy(M_T_tr).to("cuda") if has_gpu else None
            tgt_g = torch.as_tensor(tgt_tr, dtype=torch.float32, device="cuda") if has_gpu else None

            sels: Dict[str, np.ndarray] = {}
            sels["GBM-SV-MS"], _ = solve_bcd(
                M_tr, tgt_tr, coords, pools_sv, n_starts=3,
                M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_g,
                centroid_start_cache=c_start_sv,
            )
            for mname, d_kind, lam_v, t_mult in m3_specs:
                sels[mname], _ = solve_bcd_magnitude(
                    M_tr, tgt_tr, coords, pools_sv, lam_mag=lam_v, t_mult=t_mult,
                    warm_start_sel=sels["GBM-SV-MS"], diversity_kind=d_kind, max_sweeps=15,
                    M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_g,
                    norm_coords=cn, norm_coords_gpu=cn_g,
                )

            rng_jit = np.random.default_rng(200000 * lw + 1000 * sp_i + 500)
            z_jit = rng_jit.normal(0.0, 1.0, size=(10, k, 3)).astype(np.float32)
            for m in m3_names:
                acc[m]["clean"].append(compute_metrics(C_te, mu_te, sels[m], gas="NH3")["rel_mae_pct"])
                sub2 = np.stack([C_te[:, sels[m][sub]].mean(axis=1, dtype=np.float64) for sub in subs_d2], axis=0)
                acc[m]["dropout_2"].append(float(np.mean(np.abs(sub2 - mu_te[None, :]) / np.maximum(mu_te[None, :], 1e-30)) * 100.0))
                base_pts = coords[sels[m]]
                j_errs = [compute_metrics(C_te, mu_te, _unique_snap(tree, base_pts + 1.0 * z_jit[di], coords), gas="NH3")["rel_mae_pct"] for di in range(10)]
                acc[m]["jitter_1.0"].append(float(np.mean(j_errs)))

        stress_out[f"LW{lw}"] = {
            m: {st: {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "per_split": [float(v) for v in vals]} for st, vals in st_map.items()}
            for m, st_map in acc.items()
        }

    return {"mounting_zones": zones_out, "nh3_stress": stress_out}


def run_block_m4_heterogeneous_coreset(
    ensembles: Dict[int, Any],
    splits_by_lw: Dict[int, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]],
    pis_by_dom: Dict[Tuple[int, str], np.ndarray],
) -> Dict[str, Any]:
    print("\n=== Block M4: True Heterogeneous-Mesh Multi-Barn Pooled Coreset (LW2+LW3+LW4) ===", flush=True)
    has_gpu = bool(torch is not None and torch.cuda.is_available())
    k = 10
    budgets = [6, 10, 15, 20]
    c_methods = ["Perseus-FPS", "Perseus-KMedoids", "Resampled-Voxel-PCA-FPS", "Random-Sub", "Full-Train"]

    # Build a completely symmetric canonical gable candidate lattice in normalised [0, 1]^3 space
    # independent of any individual barn's Z-resolution (LW2 659k vs LW3 992k vs LW4 1.33M).
    xs2 = ensembles[2].xs[::2]
    ys2 = ensembles[2].ys[::2]
    common_xy = np.ones((len(xs2), len(ys2)), dtype=bool)
    for lw in LWS:
        # Majority across Z avoids end-wall structural columns while isolating the true gable cross-section (~847 pts)
        in_lw_xy = np.mean(ensembles[lw].inside_roof[::2, ::2, :], axis=2) >= 0.5
        common_xy &= in_lw_xy
    ix_c, iy_c = np.where(common_xy)
    # Normalise using exact interior bounding box so cn_cand[:, 1] aligns 1-to-1 with normalize_unit_coords(crdl)
    _, _, crd_ref = extract_domain(ensembles[2], dim="3D", gas="CO2", zone="full")
    ref_lo = np.min(crd_ref, axis=0).astype(np.float64)
    ref_span = np.maximum(np.max(crd_ref, axis=0).astype(np.float64) - ref_lo, 1e-6)
    xy_norm = np.column_stack([
        np.clip((xs2[ix_c] - ref_lo[0]) / ref_span[0], 0.0, 1.0),
        np.clip((ys2[iy_c] - ref_lo[1]) / ref_span[1], 0.0, 1.0),
    ])
    zs_norm = np.linspace(0.0, 1.0, 100, dtype=np.float64)
    cn_cand = np.column_stack([
        np.repeat(xy_norm[:, 0], len(zs_norm)),
        np.repeat(xy_norm[:, 1], len(zs_norm)),
        np.tile(zs_norm, len(xy_norm)),
    ]).astype(np.float64)
    pools_u = build_soft_voronoi_cover(cn_cand[:, [0, 2]].astype(np.float32), k, overlap_pct=50.0, seed=0)
    gp_u = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools_u] if has_gpu else None
    c_start_u = _centroid_start(cn_cand.astype(np.float32), pools_u)

    # Shared coarse bin spec for engineering Resampled-Voxel-PCA-FPS control (strictly training-fitted PCA)
    coarse_shape = (16, 12, 32)
    out_m4: Dict[str, Any] = {
        "canonical_grid_points": int(len(cn_cand)),
        "lw_mesh_voxels": {f"LW{lw}": int(ensembles[lw].inside_roof.sum()) for lw in LWS},
        "coarse_resample_shape": list(coarse_shape),
        "gases": {},
    }

    for gas in ("CO2", "NH3"):
        M_by_lw, V_by_lw, R_by_lw, C_by_lw, mu_by_lw, cn_by_lw, tree_by_lw = {}, {}, {}, {}, {}, {}, {}
        for lw in LWS:
            ens = ensembles[lw]
            Cl, mul, crdl = extract_domain(ens, dim="3D", gas=gas, zone="full")
            cnl = normalize_unit_coords(crdl)
            tree_l = cKDTree(cnl)
            _, nn_cand = tree_l.query(cn_cand)
            Ml, _ = prepare_objective(Cl[:, nn_cand], mul, "rel")
            M_by_lw[lw] = Ml
            V_by_lw[lw] = pis_by_dom[(lw, gas)]
            C_by_lw[lw] = Cl
            mu_by_lw[lw] = mul
            cn_by_lw[lw] = cnl
            tree_by_lw[lw] = tree_l

            # Coarse resampled normalised-space representation for non-topological PCA-FPS control
            b_idx = np.column_stack([
                np.clip(np.floor(cnl[:, ax] * coarse_shape[ax]).astype(int), 0, coarse_shape[ax] - 1)
                for ax in range(3)
            ])
            flat_b = np.ravel_multi_index((b_idx[:, 0], b_idx[:, 1], b_idx[:, 2]), coarse_shape)
            cnt_b = np.bincount(flat_b, minlength=int(np.prod(coarse_shape))).astype(np.float64)
            nz_b = cnt_b > 0
            r_rows = np.zeros((len(mul), int(np.prod(coarse_shape))), dtype=np.float64)
            for s in range(len(mul)):
                m_s = Cl[s].astype(np.float64) / max(float(mul[s]), 1e-30)
                sums = np.bincount(flat_b, weights=m_s, minlength=int(np.prod(coarse_shape)))
                r_rows[s, nz_b] = sums[nz_b] / cnt_b[nz_b]
            R_by_lw[lw] = r_rows

        acc_splits: Dict[int, Dict[str, List[float]]] = {mb: {cm: [] for cm in c_methods} for mb in budgets}
        barn_cov: Dict[int, Dict[str, List[int]]] = {mb: {cm: [] for cm in c_methods} for mb in budgets}

        for si in range(20):
            M_tr_parts, V_tr_parts, R_tr_parts, lw_labels = [], [], [], []
            for lw in LWS:
                tr_i = splits_by_lw[lw]["Stratified_80_20"][si][0]
                M_tr_parts.append(M_by_lw[lw][tr_i])
                V_tr_parts.append(V_by_lw[lw][tr_i])
                R_tr_parts.append(R_by_lw[lw][tr_i])
                lw_labels.extend([lw] * len(tr_i))
            M_tr_all = np.vstack(M_tr_parts)
            V_tr_all = np.vstack(V_tr_parts)
            R_tr_all = np.vstack(R_tr_parts)
            lw_arr = np.asarray(lw_labels, dtype=np.int32)
            # Fit PCA strictly on the 193 pooled training scenarios for this split (zero test leakage)
            U_pca_tr = PCA(n_components=15, random_state=0).fit_transform(R_tr_all)
            rng_r = np.random.default_rng(777 + si + (0 if gas == "CO2" else 100))

            def _eval_univ(sub_idx: np.ndarray) -> float:
                n_s = len(sub_idx)
                tgt_s = np.ones(n_s, dtype=np.float32)
                sel_u, _ = solve_bcd(
                    M_tr_all[sub_idx],
                    tgt_s,
                    cn_cand.astype(np.float32),
                    pools_u,
                    n_starts=3,
                    gpu_pools=gp_u,
                    centroid_start_cache=c_start_u,
                )
                # Snap universal normalised [0, 1]^3 layout cleanly to each held-out barn's native mesh
                tot_err, tot_sc = 0.0, 0
                for lw in LWS:
                    te_i = splits_by_lw[lw]["Stratified_80_20"][si][1]
                    sel_lw = _unique_snap(tree_by_lw[lw], cn_cand[sel_u], cn_by_lw[lw])
                    e_lw = compute_metrics(C_by_lw[lw][te_i], mu_by_lw[lw][te_i], sel_lw, gas=gas)["rel_mae_pct"]
                    tot_err += e_lw * len(te_i)
                    tot_sc += len(te_i)
                return float(tot_err / max(tot_sc, 1))

            full_err = _eval_univ(np.arange(len(M_tr_all)))
            for mb in budgets:
                acc_splits[mb]["Full-Train"].append(full_err)
                barn_cov[mb]["Full-Train"].append(3)

                idx_pf, _ = select_perseus_coreset(V_tr_all, m=mb, standardize=False)
                acc_splits[mb]["Perseus-FPS"].append(_eval_univ(idx_pf))
                barn_cov[mb]["Perseus-FPS"].append(int(len(set(lw_arr[idx_pf].tolist()))))

                idx_pk = _select_perseus_kmedoids(V_tr_all, m=mb)
                acc_splits[mb]["Perseus-KMedoids"].append(_eval_univ(idx_pk))
                barn_cov[mb]["Perseus-KMedoids"].append(int(len(set(lw_arr[idx_pk].tolist()))))

                idx_rp, _ = select_perseus_coreset(U_pca_tr, m=mb, standardize=False)
                acc_splits[mb]["Resampled-Voxel-PCA-FPS"].append(_eval_univ(idx_rp))
                barn_cov[mb]["Resampled-Voxel-PCA-FPS"].append(int(len(set(lw_arr[idx_rp].tolist()))))

                r_e, r_c = [], []
                for _ in range(10):
                    idx_rn = rng_r.choice(len(M_tr_all), size=mb, replace=False)
                    r_e.append(_eval_univ(idx_rn))
                    r_c.append(len(set(lw_arr[idx_rn].tolist())))
                acc_splits[mb]["Random-Sub"].append(float(np.mean(r_e)))
                barn_cov[mb]["Random-Sub"].append(int(round(float(np.mean(r_c)))))

        g_res: Dict[str, Any] = {}
        print(f"  Heterogeneous-Mesh 3D {gas} (193 train -> 49 held-out, 20 splits; Full={np.mean(acc_splits[budgets[0]]['Full-Train']):.2f}%):", flush=True)
        for mb in budgets:
            g_res[f"m={mb}"] = {
                cm: {
                    "rel_mae_mean": float(np.mean(acc_splits[mb][cm])),
                    "rel_mae_std": float(np.std(acc_splits[mb][cm], ddof=1)),
                    "per_split": [float(x) for x in acc_splits[mb][cm]],
                    "n_barns_covered_mean": float(np.mean(barn_cov[mb][cm])),
                }
                for cm in c_methods
            }
            pf_m = g_res[f"m={mb}"]["Perseus-FPS"]["rel_mae_mean"]
            rn_m = g_res[f"m={mb}"]["Random-Sub"]["rel_mae_mean"]
            rp_m = g_res[f"m={mb}"]["Resampled-Voxel-PCA-FPS"]["rel_mae_mean"]
            print(f"    m={mb:2d}: Perseus-FPS={pf_m:5.2f}% | Resampled-PCA-FPS={rp_m:5.2f}% | Random-Sub={rn_m:5.2f}%", flush=True)
        out_m4["gases"][gas] = g_res

    return out_m4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full v2.2.0 Magnitude & Cross-Mesh Coreset benchmark.")
    parser.add_argument("--npz-dir", default=os.environ.get("GBM_CFD_NPZ_DIR", "data/cfd_npz"))
    parser.add_argument("--manifest", default=os.environ.get("GBM_MANIFEST_PATH", "data/beluva_manifest.json"))
    parser.add_argument("--yi-dir", default=os.environ.get("GBM_YI_DIR", "data/yi2026/4.Concentration"))
    parser.add_argument("--beluva-ref", default=os.environ.get("GBM_BELUVA_REF_JSON", "results/v2/pilot_beluva.json"))
    parser.add_argument("--n-splits", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--out", default="results/v2/pilot_perseus_magnitude.json")
    args = parser.parse_args()

    t_all = time.perf_counter()
    beluva_ref = json.load(open(args.beluva_ref)) if (args.beluva_ref and os.path.isfile(args.beluva_ref)) else None
    ckpt_dir = args.checkpoint_dir.strip() or os.path.join(os.path.dirname(args.out) or ".", "_ckpt_v220")
    os.makedirs(ckpt_dir, exist_ok=True)

    ensembles = {lw: load_beluva_lw(lw, npz_dir=args.npz_dir, manifest_path=args.manifest) for lw in LWS}
    splits_by_lw = {lw: make_beluva_splits(ensembles[lw].regimes, ensembles[lw].angles, n_random=args.n_splits, seed=42) for lw in LWS}

    # Precompute full-resolution 3D Perseus Q PIs in CPU worker pool BEFORE GPU CUDA kernels initialise
    pi_cache_path = os.path.join(ckpt_dir, "pis_fullres_q_maxdim2.npz")
    if os.path.isfile(pi_cache_path):
        z_pi = np.load(pi_cache_path)
        pis_by_dom = {(lw, gas): z_pi[f"LW{lw}_{gas}"] for lw in LWS for gas in ("CO2", "NH3")}
        proved_cnt = int(z_pi["proved_cnt"])
        total_cnt = int(z_pi["total_cnt"])
        bad_prime_cnt = int(z_pi["bad_prime_cnt"])
        print(f"\nLoaded cached full-res 3D coeff='Q' PIs: {proved_cnt}/{total_cnt} (bad_primes={bad_prime_cnt}).", flush=True)
    else:
        print("\n=== Precomputing Full-Resolution 3D Perseus Q PIs (coeff='Q', maxdim=2) ===", flush=True)
        t_pi = time.perf_counter()
        pis_by_dom = {}
        proved_cnt = 0
        total_cnt = 0
        bad_prime_cnt = 0
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max(1, int(args.workers)), mp_context=ctx) as ex:
            for lw in LWS:
                ens = ensembles[lw]
                in3 = ens.inside_roof
                for gas in ("CO2", "NH3"):
                    field = ens.co2 if gas == "CO2" else ens.nh3
                    mu = field[:, in3].mean(axis=1, dtype=np.float64)
                    m3_all = field.astype(np.float64) / np.maximum(mu[:, None, None, None], 1e-30)
                    vols = [np.where(in3, m3_all[s], np.nan) for s in range(len(ens.keys))]
                    res_list = list(ex.map(_featurize_vol_worker, vols, chunksize=4))
                    pis_by_dom[(lw, gas)] = np.stack([r[0] for r in res_list], axis=0)
                    proved_cnt += sum(int(r[1]) for r in res_list)
                    bad_prime_cnt += sum(int(r[2] > 0) for r in res_list)
                    total_cnt += len(res_list)
        np.savez(
            pi_cache_path,
            proved_cnt=np.array(proved_cnt),
            total_cnt=np.array(total_cnt),
            bad_prime_cnt=np.array(bad_prime_cnt),
            **{f"LW{lw}_{gas}": pis_by_dom[(lw, gas)] for lw in LWS for gas in ("CO2", "NH3")},
        )
        print(f"  Completed {proved_cnt}/{total_cnt} full-res 3D coeff='Q' PIs in {time.perf_counter() - t_pi:.1f}s (bad_primes={bad_prime_cnt}).", flush=True)

    def _run_or_load(name: str, fn):
        p = os.path.join(ckpt_dir, f"{name}.json")
        if os.path.isfile(p):
            print(f"  Loaded checkpoint {p}", flush=True)
            with open(p) as fh:
                return json.load(fh)
        res = fn()
        with open(p, "w") as fh:
            json.dump(res, fh)
        return res

    block_m4 = _run_or_load("block_m4", lambda: run_block_m4_heterogeneous_coreset(ensembles, splits_by_lw, pis_by_dom))
    block_m2 = _run_or_load("block_m2", lambda: run_block_m2_yi(args.yi_dir))
    block_m3 = _run_or_load("block_m3", lambda: run_block_m3_zones_and_stress(ensembles, splits_by_lw))
    block_m1 = _run_or_load("block_m1", lambda: run_block_m1_beluva36(ensembles, splits_by_lw, beluva_ref=beluva_ref))

    import perseus  # type: ignore[import-not-found]

    out_payload: Dict[str, Any] = {
        "meta": {
            "version": "2.2.0",
            "perseus_version": str(getattr(perseus, "__version__", "unknown")),
            "beluva_ref_verified": bool(beluva_ref is not None),
            "max_sv_parity_diff": float(block_m1["max_sv_parity_diff"]),
            "n_sv_parity_gt_1e5": int(block_m1["n_sv_parity_gt_1e5"]),
            "m4_q_proved_fields": f"{proved_cnt}/{total_cnt}",
            "m4_q_bad_primes": int(bad_prime_cnt),
            "total_elapsed_s": float(time.perf_counter() - t_all),
        },
        "beluva_36cell": block_m1["cells"],
        "mh_certification_36cell_split0": block_m1["mh_certification_36cell_split0"],
        "mag_curve": block_m1["mag_curve"],
        "yi_9task": block_m2["tasks"],
        "mh_certification_yi_all_189": block_m2["mh_certification_all_189_folds"],
        "zones_and_stress": block_m3,
        "heterogeneous_mesh_coreset": block_m4,
    }

    bad = _check_no_nan_inf(out_payload)
    assert not bad, f"Found NaN/Inf in Magnitude benchmark output: {bad[:10]}"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(
        f"\nSaved {args.out} in {out_payload['meta']['total_elapsed_s']:.1f}s "
        f"(0 NaN/Inf, max_sv_parity_diff={out_payload['meta']['max_sv_parity_diff']:.2e}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
