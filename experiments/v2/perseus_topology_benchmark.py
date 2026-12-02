"""Full v2.1.0 Vidit Nanda Perseus TDA & Discrete Morse Benchmark (Blocks A-E).

Evaluates strictly without test-set leakage across all 36 BeLuVa cells,
12 coreset cells, 3D k=10 CFD uncertainty/mounting-zone stress tests,
obstructed two-compartment BeLuVa, and all 9 Yi wind-tunnel tasks:
  Block A: Proved-Q Perseus cubical persistence, regime/angle classification,
           and Forced 0 deg vs Natural 90 deg barcode snapshots (Fig. 8a).
  Block B: 36-cell BeLuVa benchmark (GBM-SV-MS parity check, PerseusW KDE
           reweighting + nested CV, and Chebyshev-1 Morse prune/regularization).
  Block C: 12-cell BeLuVa k=10 coreset curves (m = 6, 10, 15, 20) comparing
           Perseus-FPS, Perseus-KMedoids, Voxel-PCA-FPS, Random-Sub, Full-Train.
  Block D: 3D k=10 uncertainty stress, physical mounting zones (overhead,
           overhead_4m_alley, overhead_truss), and obstructed Perseus Flag nerve.
  Block E: All 9 Yi (2026) wind-tunnel Graph-Morse tasks + 3D Flag nerve.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

try:
    import torch
except Exception:
    torch = None

from gbm.covers import build_soft_voronoi_cover
from gbm.geometry import compute_metrics, extract_domain, load_beluva_lw
from gbm.methods import (
    _as_MT,
    _centroid_start,
    _init_cover_starts,
    _unique_snap,
    prepare_objective,
    prune_pools_by_morse,
    run_method,
    solve_bcd,
    solve_bcd_morse,
)
from gbm.splits import make_beluva_splits
from gbm.topology import (
    _normalize_extremality,
    build_intrinsic_geodesic_mapper_cover,
    compute_cubical_morse_prominence,
    compute_graph_morse_extremality,
    compute_topological_scenario_weights,
    featurize_cubical_field,
    select_perseus_coreset,
)


CONDS = ["3D CO2", "2D CO2", "3D NH3", "2D NH3"]
KS = [5, 10, 20]
LWS = [2, 3, 4]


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


def summarize_splits(
    per_split: List[Dict[str, float]],
    train_maes: List[float],
    cold_times: List[float],
    warm_times: List[float],
    scenario_lists: List[List[float]],
    hit_caps: Optional[List[int]] = None,
) -> Dict[str, Any]:
    arr = np.array([r["rel_mae_pct"] for r in per_split], dtype=np.float64)
    tr_arr = np.array(train_maes, dtype=np.float64)
    p95 = np.array([r["rel_p95_pct"] for r in per_split], dtype=np.float64)
    bias = np.array([r["bias_pct"] for r in per_split], dtype=np.float64)
    phys = np.array([r["phys_mae"] for r in per_split], dtype=np.float64)
    absm = np.array([r["abs_mae"] for r in per_split], dtype=np.float64)
    n = len(arr)
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = float(std / np.sqrt(n)) if n > 1 else 0.0
    scen_means = [float(np.mean(vals)) if len(vals) > 0 else None for vals in scenario_lists]

    out: Dict[str, Any] = {
        "rel_mae_mean": float(arr.mean()),
        "rel_mae_std": std,
        "rel_mae_ci95": float(1.96 * se),
        "rel_mae_med": float(np.median(arr)),
        "rel_mae_iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "train_rel_mae_mean": float(tr_arr.mean()),
        "train_test_gap": float(arr.mean() - tr_arr.mean()),
        "rel_p95_mean": float(p95.mean()),
        "bias_mean": float(bias.mean()),
        "phys_mae_mean": float(phys.mean()),
        "abs_mae_mean": float(absm.mean()),
        "cold_fit_time_s": float(np.mean(cold_times)) if cold_times else float(np.mean(warm_times)),
        "warm_fit_time_s": float(np.mean(warm_times)) if warm_times else float(np.mean(cold_times)),
        "fit_time_s": float(np.mean(warm_times)) if warm_times else float(np.mean(cold_times)),
        "per_split_rel_mae": [float(x) for x in arr],
        "per_scenario_rel_mae": scen_means,
    }
    if hit_caps is not None and len(hit_caps) > 0:
        out["hit_cap_frac"] = float(np.mean(hit_caps))
    return out


def _solve_bcd_weighted(
    M_tr: np.ndarray,
    tgt_tr: np.ndarray,
    coords: np.ndarray,
    pools: List[np.ndarray],
    weights: Optional[np.ndarray],
    centroid_start_cache: Optional[np.ndarray] = None,
    M_T_tr: Optional[np.ndarray] = None,
    M_T_gpu: Optional["torch.Tensor"] = None,
    target_gpu: Optional["torch.Tensor"] = None,
    gpu_pools: Optional[List["torch.Tensor"]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if weights is None:
        return solve_bcd(
            M_tr,
            tgt_tr,
            coords,
            pools,
            n_starts=3,
            M_T=M_T_tr,
            M_T_gpu=M_T_gpu,
            target_gpu=target_gpu,
            gpu_pools=gpu_pools,
            centroid_start_cache=centroid_start_cache,
        )
    w = np.asarray(weights, dtype=np.float32)
    M_w = (M_tr * w[:, None]).astype(np.float32, copy=False)
    t_w = (tgt_tr * w).astype(np.float32, copy=False)
    return solve_bcd(
        M_w,
        t_w,
        coords,
        pools,
        n_starts=3,
        gpu_pools=gpu_pools,
        centroid_start_cache=centroid_start_cache,
    )


def _select_perseus_kmedoids(vectors: np.ndarray, m: int) -> np.ndarray:
    """Deterministic medoid-initialized k-medoids coreset in Perseus PI space."""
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


def _pack_finite_bars(bc: List[np.ndarray], dim: int, min_pers: float = 1e-8) -> List[List[float]]:
    if dim >= len(bc) or bc[dim].size == 0:
        return []
    arr = bc[dim]
    fin = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1]) & ((arr[:, 1] - arr[:, 0]) > min_pers)
    bars = arr[fin]
    if len(bars) == 0:
        return []
    return [[round(float(b), 6), round(float(d), 6)] for b, d in bars]


def _build_grid_graph(mask_3d: np.ndarray) -> Tuple[np.ndarray, csr_matrix]:
    n = int(mask_3d.sum())
    idx_map = np.full(mask_3d.shape, -1, dtype=np.int32)
    idx_map[mask_3d] = np.arange(n, dtype=np.int32)
    rows, cols = [], []
    for ax in range(3):
        sl0 = [slice(None)] * 3
        sl0[ax] = slice(0, -1)
        sl1 = [slice(None)] * 3
        sl1[ax] = slice(1, None)
        m = mask_3d[tuple(sl0)] & mask_3d[tuple(sl1)]
        u = idx_map[tuple(sl0)][m]
        v = idx_map[tuple(sl1)][m]
        rows.extend([u, v])
        cols.extend([v, u])
    rr = np.concatenate(rows)
    cc = np.concatenate(cols)
    adj = csr_matrix((np.ones(len(rr), dtype=np.float32), (rr, cc)), shape=(n, n))
    return idx_map, adj


def run_block_a_cubical(ensembles: Dict[int, Any]) -> Tuple[Dict[str, Any], Dict[Tuple[int, str, str], np.ndarray]]:
    print("\n=== Block A: Proved-Q Perseus Cubical Homology & Classification ===", flush=True)
    p1_pis: Dict[Tuple[int, str, str], np.ndarray] = {}
    domains: Dict[str, Any] = {}
    rep_barcodes: Dict[str, Any] = {}
    t_start = time.perf_counter()

    for lw in LWS:
        ens = ensembles[lw]
        n_sc = len(ens.keys)
        in3 = ens.inside_roof
        in2 = ens.inside_roof[:, ens.y_plane_idx, :]
        for gas in ("CO2", "NH3"):
            field = ens.co2 if gas == "CO2" else ens.nh3
            mu = field[:, in3].mean(axis=1, dtype=np.float64)
            m3_all = field.astype(np.float64) / np.maximum(mu[:, None, None, None], 1e-30)
            for dim in ("3D", "2D"):
                t0 = time.perf_counter()
                vecs: List[np.ndarray] = []
                bad_cnt = 0
                proved_cnt = 0
                stat_rows: List[Dict[str, float]] = []
                maxdim = 2 if dim == "3D" else 1
                got_forced0 = False
                got_nat90 = False
                for s in range(n_sc):
                    if dim == "3D":
                        vol = np.where(in3, m3_all[s], np.nan)
                    else:
                        vol = np.where(in2, m3_all[s, :, ens.y_plane_idx, :], np.nan)
                    fd = featurize_cubical_field(vol, maxdim=maxdim, coeff="Q", mean_normalize=False)
                    vecs.append(fd["vec"])
                    bad_cnt += int(fd["n_bad_primes"] > 0)
                    proved_cnt += int(fd["proof"])
                    stat_rows.append(fd["stats"])

                    if lw == 4 and dim == "3D" and gas == "CO2":
                        reg = str(ens.regimes[s])
                        ang_str = str(ens.angles[s])
                        ang = float(ang_str.lower().replace("deg", "").strip())
                        if (not got_forced0) and ("for" in reg.lower()) and abs(ang - 0.0) < 1e-3:
                            got_forced0 = True
                            rep_barcodes["LW4_3D_CO2_Forced_0deg"] = {
                                "key": str(ens.keys[s]),
                                "regime": reg,
                                "angle": ang_str,
                                "proved": bool(fd["proof"]),
                                "n_bad_primes": int(fd["n_bad_primes"]),
                                "sub_H0": _pack_finite_bars(fd["barcode_sub"], 0),
                                "sup_H0": _pack_finite_bars(fd["barcode_sup"], 0),
                                "sub_H1": _pack_finite_bars(fd["barcode_sub"], 1),
                                "sup_H1": _pack_finite_bars(fd["barcode_sup"], 1),
                            }
                        if (not got_nat90) and ("nat" in reg.lower()) and abs(ang - 90.0) < 1e-3:
                            got_nat90 = True
                            rep_barcodes["LW4_3D_CO2_Natural_90deg"] = {
                                "key": str(ens.keys[s]),
                                "regime": reg,
                                "angle": ang_str,
                                "proved": bool(fd["proof"]),
                                "n_bad_primes": int(fd["n_bad_primes"]),
                                "sub_H0": _pack_finite_bars(fd["barcode_sub"], 0),
                                "sup_H0": _pack_finite_bars(fd["barcode_sup"], 0),
                                "sub_H1": _pack_finite_bars(fd["barcode_sub"], 1),
                                "sup_H1": _pack_finite_bars(fd["barcode_sup"], 1),
                            }

                p1_pis[(lw, dim, gas)] = np.stack(vecs, axis=0)
                dt_dom = time.perf_counter() - t0
                mean_stats = {k: float(np.mean([r[k] for r in stat_rows])) for k in stat_rows[0]}
                domains[f"LW{lw}_{dim}_{gas}"] = {
                    "n_scenarios": int(n_sc),
                    "elapsed_total_s": float(dt_dom),
                    "elapsed_per_scen_s": float(dt_dom / n_sc),
                    "n_proved": int(proved_cnt),
                    "proof_fraction": float(proved_cnt / n_sc),
                    "n_torsion_bad_primes": int(bad_cnt),
                    "mean_stats": mean_stats,
                }
                print(
                    f"  A LW{lw} {dim} {gas}: {n_sc} scens in {dt_dom:.2f}s ({dt_dom/n_sc:.3f}s/scen), "
                    f"proved={proved_cnt}/{n_sc}, bad_primes={bad_cnt}, "
                    f"H0-={mean_stats['sub_H0_cnt']:.1f}, H0+={mean_stats['sup_H0_cnt']:.1f}, H1-={mean_stats['sub_H1_cnt']:.1f}",
                    flush=True,
                )

    cls_summary: Dict[str, Any] = {}
    for gas in ("CO2", "NH3"):
        x_pi_all = np.vstack([p1_pis[(lw, "3D", gas)] for lw in LWS])
        regs_all = np.array([r for lw in LWS for r in ensembles[lw].regimes])
        angs_all = np.array([a for lw in LWS for a in ensembles[lw].angles])
        lws_all = np.array([lw for lw in LWS for _ in ensembles[lw].regimes])

        x_vox_r = []
        for lw in LWS:
            ens = ensembles[lw]
            f = ens.co2 if gas == "CO2" else ens.nh3
            mu = f[:, ens.inside_roof].mean(axis=1, dtype=np.float64)[:, None, None, None]
            m3 = np.where(ens.inside_roof[None, :, :, :], f.astype(np.float64) / np.maximum(mu, 1e-30), 0.0)
            xs_i = np.linspace(0, m3.shape[1] - 1, 20).astype(int)
            ys_i = np.linspace(0, m3.shape[2] - 1, 10).astype(int)
            zs_i = np.linspace(0, m3.shape[3] - 1, 40).astype(int)
            x_vox_r.append(m3[np.ix_(np.arange(len(ens.keys)), xs_i, ys_i, zs_i)].reshape(len(ens.keys), -1))
        x_vox_mat = np.vstack(x_vox_r)

        tr_m = lws_all != 4
        te_m = lws_all == 4
        clf_pi = LogisticRegression(max_iter=1000, C=5.0).fit(x_pi_all[tr_m], regs_all[tr_m])
        cross_pi_reg = float(accuracy_score(regs_all[te_m], clf_pi.predict(x_pi_all[te_m])))
        clf_pi_a = LogisticRegression(max_iter=1000, C=5.0).fit(x_pi_all[tr_m], angs_all[tr_m])
        cross_pi_ang = float(accuracy_score(angs_all[te_m], clf_pi_a.predict(x_pi_all[te_m])))

        pca_x = PCA(n_components=20, random_state=0).fit(x_vox_mat[tr_m])
        clf_vx = LogisticRegression(max_iter=1000, C=5.0).fit(pca_x.transform(x_vox_mat[tr_m]), regs_all[tr_m])
        cross_vx_reg = float(accuracy_score(regs_all[te_m], clf_vx.predict(pca_x.transform(x_vox_mat[te_m]))))

        reg_acc_pi, ang_acc_pi, reg_acc_vox, ang_acc_vox = [], [], [], []
        for lw in LWS:
            idx_lw = np.where(lws_all == lw)[0]
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            for tr, te in skf.split(x_pi_all[idx_lw], regs_all[idx_lw]):
                g_tr, g_te = idx_lw[tr], idx_lw[te]
                c_p = LogisticRegression(max_iter=1000, C=5.0).fit(x_pi_all[g_tr], regs_all[g_tr])
                reg_acc_pi.append(accuracy_score(regs_all[g_te], c_p.predict(x_pi_all[g_te])))
                c_a = LogisticRegression(max_iter=1000, C=5.0).fit(x_pi_all[g_tr], angs_all[g_tr])
                ang_acc_pi.append(accuracy_score(angs_all[g_te], c_a.predict(x_pi_all[g_te])))
                pca_w = PCA(n_components=min(20, len(g_tr) - 1), random_state=0).fit(x_vox_mat[g_tr])
                c_vr = LogisticRegression(max_iter=1000, C=5.0).fit(pca_w.transform(x_vox_mat[g_tr]), regs_all[g_tr])
                reg_acc_vox.append(accuracy_score(regs_all[g_te], c_vr.predict(pca_w.transform(x_vox_mat[g_te]))))
                c_va = LogisticRegression(max_iter=1000, C=5.0).fit(pca_w.transform(x_vox_mat[g_tr]), angs_all[g_tr])
                ang_acc_vox.append(accuracy_score(angs_all[g_te], c_va.predict(pca_w.transform(x_vox_mat[g_te]))))

        cls_summary[gas] = {
            "within_lw_5fold_regime_acc_perseus_pi": float(np.mean(reg_acc_pi)),
            "within_lw_5fold_regime_acc_voxel_pca": float(np.mean(reg_acc_vox)),
            "within_lw_5fold_angle_acc_perseus_pi": float(np.mean(ang_acc_pi)),
            "within_lw_5fold_angle_acc_voxel_pca": float(np.mean(ang_acc_vox)),
            "cross_lw23_to_lw4_regime_acc_perseus_pi": cross_pi_reg,
            "cross_lw23_to_lw4_regime_acc_voxel_pca": cross_vx_reg,
            "cross_lw23_to_lw4_angle_acc_perseus_pi": cross_pi_ang,
        }
        print(f"  A Classif {gas}: {cls_summary[gas]}", flush=True)

    return {
        "elapsed_s": float(time.perf_counter() - t_start),
        "domains": domains,
        "classification": cls_summary,
        "fig8a_barcodes": rep_barcodes,
    }, p1_pis


def run_blocks_bc(
    ensembles: Dict[int, Any],
    splits_by_lw: Dict[int, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]],
    p1_pis: Dict[Tuple[int, str, str], np.ndarray],
    morse_so: Optional[str],
    beluva_ref: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[Tuple[int, str], np.ndarray]]:
    print("\n=== Blocks B (36-cell Weights/Morse) & C (12-cell Coreset Curves) ===", flush=True)
    b_methods = [
        "GBM-SV-MS",
        "GBM-SV-PerseusW(0.5)",
        "GBM-SV-PerseusW(1.0)",
        "GBM-SV-PerseusW(-0.5)",
        "GBM-SV-PerseusW-CV",
        "Morse-Prune(10%)",
        "Morse-Prune(20%)",
        "Morse-Reg(0.02)",
        "Morse-Reg(0.05)",
        "Morse-Reg(0.10)",
    ]
    c_budgets = [6, 10, 15, 20]
    c_methods = ["Perseus-FPS", "Perseus-KMedoids", "Voxel-PCA-FPS", "Random-Sub", "Full-Train"]

    beluva_36cell: Dict[str, Any] = {c: {f"k={k}": {} for k in KS} for c in CONDS}
    coreset_curve: Dict[str, Any] = {c: {} for c in CONDS}
    tau_3d_cache: Dict[Tuple[int, str], np.ndarray] = {}

    has_gpu = bool(torch is not None and torch.cuda.is_available())
    max_sv_diff = 0.0

    for lw in LWS:
        ens = ensembles[lw]
        splits = splits_by_lw[lw]
        n_sc = len(ens.keys)
        in3 = ens.inside_roof
        in2 = ens.inside_roof[:, ens.y_plane_idx, :]

        for gas in ("CO2", "NH3"):
            field = ens.co2 if gas == "CO2" else ens.nh3
            mu_3d = field[:, in3].mean(axis=1, dtype=np.float64)
            m3_all = field.astype(np.float64) / np.maximum(mu_3d[:, None, None, None], 1e-30)

            t_m = time.perf_counter()
            tau_3d = np.empty((n_sc, int(in3.sum())), dtype=np.float32)
            tau_2d = np.empty((n_sc, int(in2.sum())), dtype=np.float32)
            for s in range(n_sc):
                v3 = np.where(in3, m3_all[s], np.nan)
                p3_min, _ = compute_cubical_morse_prominence(v3, sign=1, lib_path=morse_so, essential_mode="span", aggregation="basin")
                p3_max, _ = compute_cubical_morse_prominence(v3, sign=-1, lib_path=morse_so, essential_mode="span", aggregation="basin")
                tau_3d[s] = (p3_min[in3] + p3_max[in3]).astype(np.float32)

                v2 = np.where(in2, m3_all[s, :, ens.y_plane_idx, :], np.nan)
                p2_min, _ = compute_cubical_morse_prominence(v2, sign=1, lib_path=morse_so, essential_mode="span", aggregation="basin")
                p2_max, _ = compute_cubical_morse_prominence(v2, sign=-1, lib_path=morse_so, essential_mode="span", aggregation="basin")
                tau_2d[s] = (p2_min[in2] + p2_max[in2]).astype(np.float32)
            tau_3d_cache[(lw, gas)] = tau_3d
            print(f"  B/C Morse precompute LW{lw} {gas}: {time.perf_counter()-t_m:.2f}s", flush=True)

            for dim in ("3D", "2D"):
                cond = f"{dim} {gas}"
                C_all, mu_all, coords = extract_domain(ens, gas=gas, dim=dim, zone="full")
                tau_mat = tau_3d if dim == "3D" else tau_2d
                v_pi = p1_pis[(lw, dim, gas)]
                proj = coords[:, [0, 2]] if dim == "3D" else coords

                for k in KS:
                    kkey = f"k={k}"
                    lwkey = f"LW{lw}"
                    beluva_36cell[cond][kkey][lwkey] = {"scenario_keys": list(ens.keys)}
                    pools_sv = build_soft_voronoi_cover(proj, k, overlap_pct=50.0, seed=0)
                    c_start_sv = _centroid_start(coords, pools_sv)
                    use_gpu = has_gpu and (len(coords) >= 10000)
                    gp_g = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools_sv] if use_gpu else None

                    # Cache centroid start & pool init tensor via dummy first split when needed
                    if k == 10:
                        coreset_curve[cond][lwkey] = {
                            "scenario_keys": list(ens.keys),
                            **{f"m={mb}": {cm: None for cm in c_methods} for mb in c_budgets},
                        }
                        c_per = {mb: {cm: [] for cm in c_methods} for mb in c_budgets}
                        c_tr = {mb: {cm: [] for cm in c_methods} for mb in c_budgets}
                        c_warm = {mb: {cm: [] for cm in c_methods} for mb in c_budgets}
                        c_scen = {mb: {cm: [[] for _ in range(n_sc)] for cm in c_methods} for mb in c_budgets}

                    for sp_name, sp_list in splits.items():
                        per_b = {m: [] for m in b_methods}
                        tr_b = {m: [] for m in b_methods}
                        cold_b = {m: [] for m in b_methods}
                        warm_b = {m: [] for m in b_methods}
                        scen_b = {m: [[] for _ in range(n_sc)] for m in b_methods}
                        cap_b = {m: [] for m in b_methods}

                        for sp_i, (tr_idx, te_idx) in enumerate(sp_list):
                            C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
                            C_te, mu_te = C_all[te_idx], mu_all[te_idx]
                            M_tr, tgt_tr = prepare_objective(C_tr, mu_tr, "rel")
                            M_T_tr = _as_MT(M_tr)
                            if use_gpu:
                                MT_g = torch.from_numpy(M_T_tr).to("cuda")
                                tgt_g = torch.as_tensor(tgt_tr, dtype=torch.float32, device="cuda")
                            else:
                                MT_g = tgt_g = None

                            is_cold = (sp_i == 0 and sp_name == "Stratified_80_20")

                            def _record_b(mname: str, sel: np.ndarray, info: Dict[str, Any], dt: float) -> None:
                                per_b[mname].append(compute_metrics(C_te, mu_te, sel, gas=gas))
                                tr_b[mname].append(compute_metrics(C_tr, mu_tr, sel, gas=gas)["rel_mae_pct"])
                                if is_cold:
                                    cold_b[mname].append(dt)
                                else:
                                    warm_b[mname].append(dt)
                                row_e = _per_row_equal(C_te, mu_te, sel)
                                for lj, gi in enumerate(te_idx):
                                    scen_b[mname][int(gi)].append(float(row_e[lj]))
                                cap_b[mname].append(int(info.get("hit_cap", 0)))

                            # Base GBM-SV-MS (exact parity comparator)
                            _sync_cuda(); t0 = time.perf_counter()
                            sel_sv, info_sv = solve_bcd(
                                M_tr, tgt_tr, coords, pools_sv, n_starts=3,
                                M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_g,
                                centroid_start_cache=c_start_sv,
                            )
                            _sync_cuda()
                            _record_b("GBM-SV-MS", sel_sv, info_sv, time.perf_counter() - t0)

                            # PerseusW inverse KDE density weights strictly inside tr_idx
                            for gamma, mname in [(0.5, "GBM-SV-PerseusW(0.5)"), (1.0, "GBM-SV-PerseusW(1.0)"), (-0.5, "GBM-SV-PerseusW(-0.5)")]:
                                _sync_cuda(); t0 = time.perf_counter()
                                w_top = compute_topological_scenario_weights(v_pi[tr_idx], gamma=gamma)
                                sel_w, info_w = _solve_bcd_weighted(
                                    M_tr, tgt_tr, coords, pools_sv, w_top,
                                    centroid_start_cache=c_start_sv, gpu_pools=gp_g,
                                )
                                _sync_cuda()
                                _record_b(mname, sel_w, info_w, time.perf_counter() - t0)

                            # Nested 3-fold inner CV over gamma in (-0.5, 0.0, 0.5, 1.0) strictly inside tr_idx
                            _sync_cuda(); t0 = time.perf_counter()
                            folds_in = np.array_split(np.arange(len(tr_idx)), 3)
                            best_g, best_cv = 0.0, float("inf")
                            for g_cand in (-0.5, 0.0, 0.5, 1.0):
                                errs_in = []
                                for fi in range(3):
                                    iva = folds_in[fi]
                                    itr = np.concatenate([folds_in[j] for j in range(3) if j != fi])
                                    w_in = compute_topological_scenario_weights(v_pi[tr_idx[itr]], gamma=g_cand) if g_cand != 0.0 else None
                                    s_in, _ = _solve_bcd_weighted(
                                        M_tr[itr], tgt_tr[itr], coords, pools_sv, w_in,
                                        centroid_start_cache=c_start_sv, gpu_pools=gp_g,
                                    )
                                    errs_in.append(compute_metrics(C_tr[iva], mu_tr[iva], s_in, gas=gas)["rel_mae_pct"])
                                if float(np.mean(errs_in)) < best_cv:
                                    best_cv, best_g = float(np.mean(errs_in)), g_cand
                            if best_g == 0.0:
                                sel_cv, info_cv = sel_sv, info_sv
                            else:
                                w_cv = compute_topological_scenario_weights(v_pi[tr_idx], gamma=best_g)
                                sel_cv, info_cv = _solve_bcd_weighted(
                                    M_tr, tgt_tr, coords, pools_sv, w_cv,
                                    centroid_start_cache=c_start_sv, gpu_pools=gp_g,
                                )
                            _sync_cuda()
                            _record_b("GBM-SV-PerseusW-CV", sel_cv, info_cv, time.perf_counter() - t0)

                            # Discrete Morse Pruning & Regularization strictly inside tr_idx
                            tau_tr = _normalize_extremality(tau_mat[tr_idx].mean(axis=0), mode="p99_clip").astype(np.float32)
                            for pct, mname in [(10.0, "Morse-Prune(10%)"), (20.0, "Morse-Prune(20%)")]:
                                _sync_cuda(); t0 = time.perf_counter()
                                pruned_pools = prune_pools_by_morse(pools_sv, tau_tr, prune_pct=pct)
                                gp_pr = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pruned_pools] if use_gpu else None
                                s_mp, info_mp = solve_bcd(
                                    M_tr, tgt_tr, coords, pruned_pools, n_starts=3,
                                    M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_pr,
                                )
                                _sync_cuda()
                                _record_b(mname, s_mp, info_mp, time.perf_counter() - t0)

                            for lam_val, mname in [(0.02, "Morse-Reg(0.02)"), (0.05, "Morse-Reg(0.05)"), (0.10, "Morse-Reg(0.10)")]:
                                _sync_cuda(); t0 = time.perf_counter()
                                s_mr, info_mr = solve_bcd_morse(
                                    M_tr, tgt_tr, coords, pools_sv,
                                    extremality=tau_tr, morse_reg=lam_val,
                                    n_starts=3, M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_g,
                                    centroid_start_cache=c_start_sv,
                                )
                                _sync_cuda()
                                _record_b(mname, s_mr, info_mr, time.perf_counter() - t0)

                            # Block C Coreset Curves (k=10, Stratified_80_20)
                            if k == 10 and sp_name == "Stratified_80_20":
                                n_comp = min(15, len(tr_idx) - 1)
                                x_m_sub = M_tr[:, ::max(1, M_tr.shape[1] // 4000)]
                                u_pca = PCA(n_components=n_comp, random_state=0).fit_transform(x_m_sub)
                                rng_p3 = np.random.default_rng(1000 + sp_i)

                                def _rec_c(mb: int, cm: str, sel: np.ndarray, dt: float) -> None:
                                    c_per[mb][cm].append(compute_metrics(C_te, mu_te, sel, gas=gas))
                                    c_tr[mb][cm].append(compute_metrics(C_tr, mu_tr, sel, gas=gas)["rel_mae_pct"])
                                    c_warm[mb][cm].append(dt)
                                    row_e = _per_row_equal(C_te, mu_te, sel)
                                    for lj, gi in enumerate(te_idx):
                                        c_scen[mb][cm][int(gi)].append(float(row_e[lj]))

                                for mb in c_budgets:
                                    if mb >= len(tr_idx):
                                        continue
                                    _rec_c(mb, "Full-Train", sel_sv, warm_b["GBM-SV-MS"][-1] if warm_b["GBM-SV-MS"] else cold_b["GBM-SV-MS"][-1])

                                    _sync_cuda(); t0 = time.perf_counter()
                                    idx_pf, _ = select_perseus_coreset(v_pi[tr_idx], m=mb, standardize=False)
                                    s_pf, _ = solve_bcd(M_tr[idx_pf], tgt_tr[idx_pf], coords, pools_sv, n_starts=3, gpu_pools=gp_g)
                                    _sync_cuda()
                                    _rec_c(mb, "Perseus-FPS", s_pf, time.perf_counter() - t0)

                                    _sync_cuda(); t0 = time.perf_counter()
                                    idx_pk = _select_perseus_kmedoids(v_pi[tr_idx], m=mb)
                                    s_pk, _ = solve_bcd(M_tr[idx_pk], tgt_tr[idx_pk], coords, pools_sv, n_starts=3, gpu_pools=gp_g)
                                    _sync_cuda()
                                    _rec_c(mb, "Perseus-KMedoids", s_pk, time.perf_counter() - t0)

                                    _sync_cuda(); t0 = time.perf_counter()
                                    idx_vp, _ = select_perseus_coreset(u_pca, m=mb, standardize=False)
                                    s_vp, _ = solve_bcd(M_tr[idx_vp], tgt_tr[idx_vp], coords, pools_sv, n_starts=3, gpu_pools=gp_g)
                                    _sync_cuda()
                                    _rec_c(mb, "Voxel-PCA-FPS", s_vp, time.perf_counter() - t0)

                                    _sync_cuda(); t0 = time.perf_counter()
                                    r_met, r_tr, r_sc = [], [], []
                                    for _ in range(5):
                                        idx_rn = rng_p3.choice(len(tr_idx), size=mb, replace=False)
                                        s_rn, _ = solve_bcd(M_tr[idx_rn], tgt_tr[idx_rn], coords, pools_sv, n_starts=3, gpu_pools=gp_g)
                                        r_met.append(compute_metrics(C_te, mu_te, s_rn, gas=gas))
                                        r_tr.append(compute_metrics(C_tr, mu_tr, s_rn, gas=gas)["rel_mae_pct"])
                                        r_sc.append(_per_row_equal(C_te, mu_te, s_rn))
                                    _sync_cuda()
                                    dt_r = (time.perf_counter() - t0) / 5.0
                                    c_per[mb]["Random-Sub"].append({key: float(np.mean([d[key] for d in r_met])) for key in r_met[0]})
                                    c_tr[mb]["Random-Sub"].append(float(np.mean(r_tr)))
                                    c_warm[mb]["Random-Sub"].append(dt_r)
                                    mean_sc = np.mean(r_sc, axis=0)
                                    for lj, gi in enumerate(te_idx):
                                        c_scen[mb]["Random-Sub"][int(gi)].append(float(mean_sc[lj]))

                        beluva_36cell[cond][kkey][lwkey][sp_name] = {
                            m: summarize_splits(per_b[m], tr_b[m], cold_b[m], warm_b[m], scen_b[m], hit_caps=cap_b[m])
                            for m in b_methods
                        }
                        if beluva_ref is not None:
                            ref_val = float(beluva_ref[cond][kkey][lwkey][sp_name]["GBM-SV-MS"]["rel_mae_mean"])
                            cur_val = float(beluva_36cell[cond][kkey][lwkey][sp_name]["GBM-SV-MS"]["rel_mae_mean"])
                            diff = abs(cur_val - ref_val)
                            max_sv_diff = max(max_sv_diff, diff)
                            assert diff < 1e-5, f"GBM-SV-MS parity fail at {cond} {kkey} {lwkey} {sp_name}: {cur_val} vs {ref_val}"

                    if k == 10:
                        for mb in c_budgets:
                            if len(c_per[mb]["Full-Train"]) == 0:
                                continue
                            coreset_curve[cond][lwkey][f"m={mb}"] = {
                                cm: summarize_splits(c_per[mb][cm], c_tr[mb][cm], [], c_warm[mb][cm], c_scen[mb][cm])
                                for cm in c_methods
                            }

        print(f"  Completed Blocks B/C for LW{lw} (max GBM-SV-MS diff so far: {max_sv_diff:.2e})", flush=True)

    return {"cells": beluva_36cell, "max_sv_parity_diff": float(max_sv_diff)}, coreset_curve, tau_3d_cache


def run_block_d_stress_and_zones(
    ensembles: Dict[int, Any],
    splits_by_lw: Dict[int, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]],
    p1_pis: Dict[Tuple[int, str, str], np.ndarray],
    tau_3d_cache: Dict[Tuple[int, str], np.ndarray],
) -> Dict[str, Any]:
    print("\n=== Block D: 3D k=10 Uncertainty Stress, Mounting Zones & Obstructed Nerve ===", flush=True)
    k = 10
    has_gpu = bool(torch is not None and torch.cuda.is_available())

    # 1. Uncertainty Stress (3D k=10, 10 Stratified_80_20 splits)
    d_methods = ["GBM-SV-MS", "GBM-SV-PerseusW(1.0)", "Morse-Prune(10%)", "Morse-Prune(20%)", "Morse-Reg(0.02)"]
    subs_d1 = [np.array(c, dtype=np.int32) for c in itertools.combinations(range(k), k - 1)]
    subs_d2 = [np.array(c, dtype=np.int32) for c in itertools.combinations(range(k), k - 2)]
    unc_out: Dict[str, Any] = {}

    for lw in LWS:
        ens = ensembles[lw]
        splits_10 = splits_by_lw[lw]["Stratified_80_20"][:10]
        unc_out[f"LW{lw}"] = {}
        for gas in ("CO2", "NH3"):
            C_all, mu_all, coords = extract_domain(ens, gas=gas, dim="3D", zone="full")
            tree = cKDTree(coords)
            coords_gpu = torch.as_tensor(coords, dtype=torch.float32, device="cuda") if has_gpu else None
            pools_sv = build_soft_voronoi_cover(coords[:, [0, 2]], k, overlap_pct=50.0, seed=0)
            gp_g = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools_sv] if has_gpu else None
            tau_mat = tau_3d_cache[(lw, gas)]
            v_pi = p1_pis[(lw, "3D", gas)]

            acc: Dict[str, Dict[str, List[float]]] = {
                m: {"clean": [], "mult_noise_0.2": [], "cfd_bias_0.3": [], "jitter_1.0": [], "dropout_1": [], "dropout_2": []}
                for m in d_methods
            }
            for sp_i, (tr_idx, te_idx) in enumerate(splits_10):
                C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
                C_te, mu_te = C_all[te_idx], mu_all[te_idx]
                M_tr, tgt_tr = prepare_objective(C_tr, mu_tr, "rel")
                M_T_tr = _as_MT(M_tr)
                MT_g = torch.from_numpy(M_T_tr).to("cuda") if has_gpu else None
                tgt_g = torch.as_tensor(tgt_tr, dtype=torch.float32, device="cuda") if has_gpu else None

                sels: Dict[str, np.ndarray] = {}
                sels["GBM-SV-MS"], _ = solve_bcd(M_tr, tgt_tr, coords, pools_sv, n_starts=3, M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_g)
                w_top = compute_topological_scenario_weights(v_pi[tr_idx], gamma=1.0)
                sels["GBM-SV-PerseusW(1.0)"], _ = _solve_bcd_weighted(M_tr, tgt_tr, coords, pools_sv, w_top, gpu_pools=gp_g)

                tau_tr = _normalize_extremality(tau_mat[tr_idx].mean(axis=0), mode="p99_clip").astype(np.float32)
                for pct, mn in [(10.0, "Morse-Prune(10%)"), (20.0, "Morse-Prune(20%)")]:
                    pr_p = prune_pools_by_morse(pools_sv, tau_tr, prune_pct=pct)
                    gp_pr = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pr_p] if has_gpu else None
                    sels[mn], _ = solve_bcd(M_tr, tgt_tr, coords, pr_p, n_starts=3, M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_pr)
                sels["Morse-Reg(0.02)"], _ = solve_bcd_morse(M_tr, tgt_tr, coords, pools_sv, extremality=tau_tr, morse_reg=0.02, n_starts=3, M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_g)

                for m in d_methods:
                    acc[m]["clean"].append(compute_metrics(C_te, mu_te, sels[m], gas=gas)["rel_mae_pct"])
                    sub1 = np.stack([C_te[:, sels[m][sub]].mean(axis=1, dtype=np.float64) for sub in subs_d1], axis=0)
                    acc[m]["dropout_1"].append(float(np.mean(np.abs(sub1 - mu_te[None, :]) / np.maximum(mu_te[None, :], 1e-30)) * 100.0))
                    sub2 = np.stack([C_te[:, sels[m][sub]].mean(axis=1, dtype=np.float64) for sub in subs_d2], axis=0)
                    acc[m]["dropout_2"].append(float(np.mean(np.abs(sub2 - mu_te[None, :]) / np.maximum(mu_te[None, :], 1e-30)) * 100.0))

                S_te = len(te_idx)
                rng_noise = np.random.default_rng(100000 * lw + 1000 * sp_i + (0 if gas == "CO2" else 500))
                mult = np.clip(1.0 + 0.20 * rng_noise.normal(0.0, 1.0, size=(10, S_te, k)), 0.1, 3.0)
                for m in d_methods:
                    preds = (C_te[:, sels[m]][None, :, :] * mult).mean(axis=2, dtype=np.float64)
                    acc[m]["mult_noise_0.2"].append(float(np.mean(np.abs(preds - mu_te[None, :]) / np.maximum(mu_te[None, :], 1e-30)) * 100.0))

                rng_jit = np.random.default_rng(200000 * lw + 1000 * sp_i + (0 if gas == "CO2" else 500))
                z_jit = rng_jit.normal(0.0, 1.0, size=(10, k, 3)).astype(np.float32)
                for m in d_methods:
                    base_pts = coords[sels[m]]
                    j_errs = [compute_metrics(C_te, mu_te, _unique_snap(tree, base_pts + 1.0 * z_jit[di], coords), gas=gas)["rel_mae_pct"] for di in range(10)]
                    acc[m]["jitter_1.0"].append(float(np.mean(j_errs)))

                rng_cfd = np.random.default_rng(300000 * lw + 1000 * sp_i + (0 if gas == "CO2" else 500))
                if has_gpu and coords_gpu is not None:
                    C_te_gpu = torch.as_tensor(C_te, dtype=torch.float32, device="cuda")
                    sels_t = {m: torch.as_tensor(sels[m], dtype=torch.int64, device="cuda") for m in d_methods}
                    b_errs = {m: [] for m in d_methods}
                    for _ in range(10):
                        wl = rng_cfd.uniform(6.0, 12.0, size=6)
                        dirs = rng_cfd.normal(size=(6, 3))
                        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
                        k_vecs = (dirs * (2.0 * np.pi / wl)[:, None]).astype(np.float32)
                        phases = rng_cfd.uniform(0.0, 2.0 * np.pi, size=6).astype(np.float32)
                        amps = rng_cfd.normal(size=6).astype(np.float32)
                        g_raw = torch.cos(coords_gpu @ torch.as_tensor(k_vecs, device="cuda").T + torch.as_tensor(phases, device="cuda").unsqueeze(0)) @ torch.as_tensor(amps, device="cuda")
                        g_std = (g_raw - g_raw.mean()) / g_raw.std().clamp(min=1e-6)
                        scale = torch.clamp(1.0 + 0.30 * g_std, 0.15, 3.0)
                        C_pert = C_te_gpu * scale.unsqueeze(0)
                        mu_pert = C_pert.mean(dim=1, dtype=torch.float64)
                        denom = torch.clamp(mu_pert, min=1e-30)
                        for m in d_methods:
                            pr = C_pert[:, sels_t[m]].mean(dim=1, dtype=torch.float64)
                            b_errs[m].append(float((torch.mean(torch.abs(pr - mu_pert) / denom) * 100.0).item()))
                    for m in d_methods:
                        acc[m]["cfd_bias_0.3"].append(float(np.mean(b_errs[m])))
                else:
                    b_errs = {m: [] for m in d_methods}
                    for _ in range(10):
                        wl = rng_cfd.uniform(6.0, 12.0, size=6)
                        dirs = rng_cfd.normal(size=(6, 3))
                        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
                        k_vecs = (dirs * (2.0 * np.pi / wl)[:, None]).astype(np.float32)
                        phases = rng_cfd.uniform(0.0, 2.0 * np.pi, size=6).astype(np.float32)
                        amps = rng_cfd.normal(size=6).astype(np.float32)
                        g_raw = np.cos(coords @ k_vecs.T + phases[None, :]) @ amps
                        g_std = (g_raw - g_raw.mean()) / max(float(g_raw.std()), 1e-6)
                        scale = np.clip(1.0 + 0.30 * g_std, 0.15, 3.0).astype(np.float32)
                        C_pert = C_te * scale[None, :]
                        mu_pert = C_pert.mean(axis=1, dtype=np.float64)
                        for m in d_methods:
                            b_errs[m].append(compute_metrics(C_pert, mu_pert, sels[m], gas=gas)["rel_mae_pct"])
                    for m in d_methods:
                        acc[m]["cfd_bias_0.3"].append(float(np.mean(b_errs[m])))

            unc_out[f"LW{lw}"][gas] = {
                m: {st: {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "per_split": [float(v) for v in vals]} for st, vals in st_map.items()}
                for m, st_map in acc.items()
            }
            print(f"  D1 Uncertainty LW{lw} {gas}: SV clean={unc_out[f'LW{lw}'][gas]['GBM-SV-MS']['clean']['mean']:.2f}% | Morse-Reg0.02={unc_out[f'LW{lw}'][gas]['Morse-Reg(0.02)']['clean']['mean']:.2f}%", flush=True)

    # 2. Physical Mounting Zones (overhead, overhead_4m_alley, overhead_truss) at k=10 3D
    z_methods = ["GBM-SV-MS", "GBM-SV-PerseusW(1.0)", "Morse-Prune(10%)", "Morse-Reg(0.02)"]
    zones_out: Dict[str, Any] = {}
    for lw in LWS:
        ens = ensembles[lw]
        splits = splits_by_lw[lw]
        zones_out[f"LW{lw}"] = {}
        _, _, coords_full = extract_domain(ens, gas="CO2", dim="3D", zone="full")
        tree_full = cKDTree(coords_full)

        for gas in ("CO2", "NH3"):
            zones_out[f"LW{lw}"][gas] = {}
            tau_full = tau_3d_cache[(lw, gas)]
            v_pi = p1_pis[(lw, "3D", gas)]

            for z in ("overhead", "overhead_4m_alley", "overhead_truss"):
                C_all, mu_all, coords = extract_domain(ens, gas=gas, dim="3D", zone=z)
                dists_z, map_idx = tree_full.query(coords)
                assert float(np.max(dists_z)) < 1e-4, f"Zone coordinate mismatch for {z}"
                tau_zone = tau_full[:, map_idx]

                pools_sv = build_soft_voronoi_cover(coords[:, [0, 2]], k, overlap_pct=50.0, seed=0)
                use_gpu = has_gpu and (len(coords) >= 10000)
                gp_g = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools_sv] if use_gpu else None
                z_res: Dict[str, Any] = {"n_feasible": int(len(coords))}

                for sp_name in ("Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"):
                    flds = splits[sp_name][:10] if sp_name == "Stratified_80_20" else splits[sp_name]
                    acc_z = {m: [] for m in z_methods}
                    for tr_idx, te_idx in flds:
                        C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
                        C_te, mu_te = C_all[te_idx], mu_all[te_idx]
                        M_tr, tgt_tr = prepare_objective(C_tr, mu_tr, "rel")
                        M_T_tr = _as_MT(M_tr)
                        MT_g = torch.from_numpy(M_T_tr).to("cuda") if use_gpu else None
                        tgt_g = torch.as_tensor(tgt_tr, dtype=torch.float32, device="cuda") if use_gpu else None

                        s_sv, _ = solve_bcd(M_tr, tgt_tr, coords, pools_sv, n_starts=3, M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_g)
                        acc_z["GBM-SV-MS"].append(compute_metrics(C_te, mu_te, s_sv, gas=gas)["rel_mae_pct"])

                        w_top = compute_topological_scenario_weights(v_pi[tr_idx], gamma=1.0)
                        s_w, _ = _solve_bcd_weighted(M_tr, tgt_tr, coords, pools_sv, w_top, gpu_pools=gp_g)
                        acc_z["GBM-SV-PerseusW(1.0)"].append(compute_metrics(C_te, mu_te, s_w, gas=gas)["rel_mae_pct"])

                        tau_tr = _normalize_extremality(tau_zone[tr_idx].mean(axis=0), mode="p99_clip").astype(np.float32)
                        pr_p = prune_pools_by_morse(pools_sv, tau_tr, prune_pct=10.0)
                        gp_pr = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pr_p] if use_gpu else None
                        s_mp, _ = solve_bcd(M_tr, tgt_tr, coords, pr_p, n_starts=3, M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_pr)
                        acc_z["Morse-Prune(10%)"].append(compute_metrics(C_te, mu_te, s_mp, gas=gas)["rel_mae_pct"])

                        s_mr, _ = solve_bcd_morse(M_tr, tgt_tr, coords, pools_sv, extremality=tau_tr, morse_reg=0.02, n_starts=3, M_T=M_T_tr, M_T_gpu=MT_g, target_gpu=tgt_g, gpu_pools=gp_g)
                        acc_z["Morse-Reg(0.02)"].append(compute_metrics(C_te, mu_te, s_mr, gas=gas)["rel_mae_pct"])

                    z_res[sp_name] = {
                        m: {"rel_mae_mean": float(np.mean(v)), "rel_mae_std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "per_split": [float(x) for x in v]}
                        for m, v in acc_z.items()
                    }
                zones_out[f"LW{lw}"][gas][z] = z_res
                print(
                    f"  D2 Zone LW{lw} {gas} {z} (N={len(coords)}): LRO SV={z_res['LeaveRegimeOut_3fold']['GBM-SV-MS']['rel_mae_mean']:.2f}%, "
                    f"Morse-P10={z_res['LeaveRegimeOut_3fold']['Morse-Prune(10%)']['rel_mae_mean']:.2f}%, "
                    f"LAO Morse-R0.02={z_res['LeaveAngleOut_3fold']['Morse-Reg(0.02)']['rel_mae_mean']:.2f}%",
                    flush=True,
                )

    # 3. Obstructed BeLuVa 3D (Central Partition Wall w/ Asymmetric Doorway, LW2 & LW4)
    obs_out: Dict[str, Any] = {}
    for lw in (2, 4):
        ens = ensembles[lw]
        splits = splits_by_lw[lw]
        nx, ny, nz = ens.inside_roof.shape
        cx, cy, cz = nx // 2, ny // 2, nz // 2
        in_2x = ens.inside_roof[: cx * 2 : 2, : cy * 2 : 2, : cz * 2 : 2].copy()
        xs2 = ens.xs[: cx * 2 : 2]
        ys2 = ens.ys[: cy * 2 : 2]
        zs2 = ens.zs[: cz * 2 : 2]
        X2, Y2, Z2 = np.meshgrid(xs2, ys2, zs2, indexing="ij")
        wall_mask = (np.abs(Z2) <= 2.5) & (X2 <= 6.5) & (Y2 <= 6.5)
        feas_2x = in_2x & (~wall_mask)
        _, adj_obs = _build_grid_graph(feas_2x)
        coords_obs = np.column_stack([X2[feas_2x], Y2[feas_2x], Z2[feas_2x]]).astype(np.float32)

        for gas in ("CO2", "NH3"):
            field = ens.co2 if gas == "CO2" else ens.nh3
            mu_full = field[:, ens.inside_roof].mean(axis=1, dtype=np.float64)
            f_2x = field[:, : cx * 2 : 2, : cy * 2 : 2, : cz * 2 : 2]
            C_obs = f_2x[:, feas_2x].astype(np.float32)

            pools_sv_o = build_soft_voronoi_cover(coords_obs[:, [0, 2]], k, overlap_pct=50.0, seed=0)
            sv_disc = sum(1 for p in pools_sv_o if connected_components(adj_obs[p][:, p], directed=False)[0] > 1)
            pools_nerve_o, nerve_info_o = build_intrinsic_geodesic_mapper_cover(adj_obs, k, overlap_pct=50.0, seed=0)

            res_key = f"LW{lw}_{gas}_k10"
            obs_out[res_key] = {"n_feas": int(len(coords_obs)), "sv_disconnected_pools": int(sv_disc), "nerve_info": nerve_info_o}
            for sp_name in ("Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"):
                flds = splits[sp_name][:10] if sp_name == "Stratified_80_20" else splits[sp_name]
                e_sv, e_nv, e_unc = [], [], []
                for tr_idx, te_idx in flds:
                    M_tr, tgt_tr = prepare_objective(C_obs[tr_idx], mu_full[tr_idx], "rel")
                    s_sv, _ = solve_bcd(M_tr, tgt_tr, coords_obs, pools_sv_o, n_starts=3)
                    s_nv, _ = solve_bcd(M_tr, tgt_tr, coords_obs, pools_nerve_o, n_starts=3)
                    s_un, _ = solve_bcd(M_tr, tgt_tr, coords_obs, [np.arange(len(coords_obs), dtype=np.int32)] * k, n_starts=3)
                    e_sv.append(compute_metrics(C_obs[te_idx], mu_full[te_idx], s_sv, gas=gas)["rel_mae_pct"])
                    e_nv.append(compute_metrics(C_obs[te_idx], mu_full[te_idx], s_nv, gas=gas)["rel_mae_pct"])
                    e_unc.append(compute_metrics(C_obs[te_idx], mu_full[te_idx], s_un, gas=gas)["rel_mae_pct"])
                obs_out[res_key][sp_name] = {
                    "GBM-SV-MS": float(np.mean(e_sv)),
                    "Perseus-Nerve-GBM": float(np.mean(e_nv)),
                    "BCD-Unconstrained": float(np.mean(e_unc)),
                }

    return {"uncertainty": unc_out, "mounting_zones": zones_out, "obstructed_nerve": obs_out}


def run_block_e_yi(yi_dir: str) -> Dict[str, Any]:
    print("\n=== Block E: All 9 Yi (2026) Wind-Tunnel Graph-Morse + 3D Flag Nerve ===", flush=True)
    cases = [f"Case{c}" for c in range(1, 7)]
    loco_folds = [(np.array([j for j in range(6) if j != i]), np.array([i])) for i in range(6)]
    l2co_folds = [(np.array([j for j in range(6) if j not in pr]), np.array(list(pr))) for pr in itertools.combinations(range(6), 2)]
    yi_methods = ["GBM-SV-MS", "Morse-Prune(10%)", "Morse-Prune(20%)", "Morse-Reg(0.02)", "Morse-Reg(0.05)"]

    out: Dict[str, Any] = {}
    tasks = [
        ("3D_all_planes", ("Plane2", "Plane3", "Plane4"), "3D"),
        ("2D_Plane2", ("Plane2",), "2D"),
        ("2D_Plane3", ("Plane3",), "2D"),
    ]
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
        C = np.stack(frames, axis=0)
        mu = C.mean(axis=1, dtype=np.float64)

        adj_3d = None
        if dom == "3D_all_planes":
            nn = NearestNeighbors(n_neighbors=9).fit(coords)
            dists_y, nbrs_y = nn.kneighbors(coords)
            ry, cy, wy = [], [], []
            for i in range(len(coords)):
                for d_ij, j in zip(dists_y[i, 1:], nbrs_y[i, 1:]):
                    ry.extend([i, int(j)])
                    cy.extend([int(j), i])
                    wy.extend([float(d_ij), float(d_ij)])
            adj_3d = csr_matrix((wy, (ry, cy)), shape=(len(coords), len(coords)))
            adj_3d = adj_3d.maximum(adj_3d.T)

        out[dom] = {"n_points": int(len(coords))}
        for k in KS:
            proj = coords[:, [0, 2]] if (dim_tag == "3D" and coords.shape[1] == 3) else coords
            pools_sv = build_soft_voronoi_cover(proj, k, overlap_pct=50.0, seed=0)
            k_res: Dict[str, Any] = {}
            if adj_3d is not None:
                pools_nerve, nerve_info = build_intrinsic_geodesic_mapper_cover(adj_3d, k, overlap_pct=50.0, seed=0)
                sv_disc = sum(1 for p in pools_sv if connected_components(adj_3d[p][:, p], directed=False)[0] > 1)
                k_res["nerve_info"] = nerve_info
                k_res["sv_disconnected_pools"] = int(sv_disc)
            else:
                pools_nerve = None

            for sp_name, flds in [("LOCO_6fold", loco_folds), ("L2CO_15fold", l2co_folds)]:
                acc_y: Dict[str, List[float]] = {m: [] for m in yi_methods}
                if pools_nerve is not None:
                    acc_y["Perseus-Nerve-GBM"] = []
                for tr_idx, te_idx in flds:
                    M_tr, tgt_tr = prepare_objective(C[tr_idx], mu[tr_idx], "rel")
                    s_sv, _ = solve_bcd(M_tr, tgt_tr, coords, pools_sv, n_starts=3)
                    acc_y["GBM-SV-MS"].append(compute_metrics(C[te_idx], mu[te_idx], s_sv, gas="other")["rel_mae_pct"])

                    tau_tr = compute_graph_morse_extremality(coords, C[tr_idx], k_nn=6, normalize="p99_clip", mean_normalize=True)
                    for pct, mn in [(10.0, "Morse-Prune(10%)"), (20.0, "Morse-Prune(20%)")]:
                        pr_p = prune_pools_by_morse(pools_sv, tau_tr, prune_pct=pct)
                        s_mp, _ = solve_bcd(M_tr, tgt_tr, coords, pr_p, n_starts=3)
                        acc_y[mn].append(compute_metrics(C[te_idx], mu[te_idx], s_mp, gas="other")["rel_mae_pct"])

                    for lam_val, mn in [(0.02, "Morse-Reg(0.02)"), (0.05, "Morse-Reg(0.05)")]:
                        s_mr, _ = solve_bcd_morse(M_tr, tgt_tr, coords, pools_sv, extremality=tau_tr, morse_reg=lam_val, n_starts=3)
                        acc_y[mn].append(compute_metrics(C[te_idx], mu[te_idx], s_mr, gas="other")["rel_mae_pct"])

                    if pools_nerve is not None:
                        s_nv, _ = solve_bcd(M_tr, tgt_tr, coords, pools_nerve, n_starts=3)
                        acc_y["Perseus-Nerve-GBM"].append(compute_metrics(C[te_idx], mu[te_idx], s_nv, gas="other")["rel_mae_pct"])

                k_res[sp_name] = {
                    m: {"rel_mae_mean": float(np.mean(v)), "rel_mae_std": float(np.std(v, ddof=1)), "per_fold": [float(x) for x in v]}
                    for m, v in acc_y.items()
                }
            out[dom][f"k={k}"] = k_res
            print(
                f"  E Yi {dom} k={k}: LOCO SV={k_res['LOCO_6fold']['GBM-SV-MS']['rel_mae_mean']:.2f}% | "
                f"Morse-P10={k_res['LOCO_6fold']['Morse-Prune(10%)']['rel_mae_mean']:.2f}% | "
                f"Morse-R0.02={k_res['LOCO_6fold']['Morse-Reg(0.02)']['rel_mae_mean']:.2f}%",
                flush=True,
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full v2.1.0 Perseus TDA & Discrete Morse benchmark.")
    parser.add_argument("--npz-dir", default=os.environ.get("GBM_CFD_NPZ_DIR", "data/cfd_npz"))
    parser.add_argument("--manifest", default=os.environ.get("GBM_MANIFEST_PATH", "data/beluva_manifest.json"))
    parser.add_argument("--yi-dir", default=os.environ.get("GBM_YI_DIR", "data/yi2026/4.Concentration"))
    parser.add_argument("--morse-so", default=os.environ.get("GBM_MORSE_SO", ""))
    parser.add_argument("--beluva-ref", default=os.environ.get("GBM_BELUVA_REF_JSON", "results/v2/pilot_beluva.json"))
    parser.add_argument("--n-splits", type=int, default=20)
    parser.add_argument("--out", default="results/v2/pilot_perseus_tda.json")
    args = parser.parse_args()

    t_all = time.perf_counter()
    morse_so = args.morse_so.strip() or None
    beluva_ref = json.load(open(args.beluva_ref)) if (args.beluva_ref and os.path.isfile(args.beluva_ref)) else None

    ensembles = {lw: load_beluva_lw(lw, npz_dir=args.npz_dir, manifest_path=args.manifest) for lw in LWS}
    splits_by_lw = {lw: make_beluva_splits(ensembles[lw].regimes, ensembles[lw].angles, n_random=args.n_splits, seed=42) for lw in LWS}

    import perseus  # type: ignore[import-not-found]

    block_a, p1_pis = run_block_a_cubical(ensembles)
    block_b, block_c, tau_3d_cache = run_blocks_bc(ensembles, splits_by_lw, p1_pis, morse_so=morse_so, beluva_ref=beluva_ref)
    block_d = run_block_d_stress_and_zones(ensembles, splits_by_lw, p1_pis, tau_3d_cache)
    block_e = run_block_e_yi(args.yi_dir)

    out_payload: Dict[str, Any] = {
        "meta": {
            "version": "2.1.0",
            "perseus_version": str(getattr(perseus, "__version__", "unknown")),
            "used_morse_so": bool(morse_so),
            "beluva_ref_verified": bool(beluva_ref is not None),
            "max_sv_parity_diff": float(block_b["max_sv_parity_diff"]),
            "total_elapsed_s": float(time.perf_counter() - t_all),
        },
        "cubical_homology": block_a,
        "beluva_36cell": block_b["cells"],
        "coreset_curve": block_c,
        "stress_and_zones": block_d,
        "yi_graph_morse_and_nerve": block_e,
    }

    bad = _check_no_nan_inf(out_payload)
    assert not bad, f"Found NaN/Inf in Perseus benchmark output: {bad[:10]}"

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
