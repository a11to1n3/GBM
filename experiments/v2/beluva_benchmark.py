"""Pilot 1: Full BeLuVa CFD held-out benchmark across all 15 equal-weight methods + 3 weighted comparators."""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
from scipy.spatial import cKDTree

try:
    import torch
except Exception:
    torch = None

from gbm.covers import build_d_minus_1_cover, build_soft_voronoi_cover
from gbm.geometry import compute_metrics, extract_domain, load_beluva_lw
from gbm.methods import (
    aggregate_2stage_from_precomputed,
    fit_nnls_simplex_weights,
    fit_pod_qr_ridge,
    fit_pod_qr_ridge_cv,
    precompute_2stage_coords,
    run_method,
)
from gbm.splits import make_beluva_splits


EQUAL_METHODS = [
    "GBM-MS", "GBM-SV-MS", "GBM-Mapper-MS", "BCD-Unconstrained-MS",
    "Greedy-MS", "POD-QR", "SA-MS", "GA-MS", "PSO-MS",
    "Uniform", "Centroidal-KM", "Random",
    "GBM-2Stage", "Greedy-2Stage", "KMC-2Stage",
]
WEIGHTED_METHODS = ["POD-QR-Ridge", "POD-QR-Ridge-CV", "GBM-SV-NNLS"]
ALL_METHODS = EQUAL_METHODS + WEIGHTED_METHODS


def _sync_cuda():
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def _eval_weighted(C: np.ndarray, mu: np.ndarray, sel: np.ndarray, w: np.ndarray, gas: str) -> Dict[str, float]:
    from gbm.geometry import CO2_MASS_TO_PPM, NH3_MASS_TO_PPB

    preds = C[:, sel].astype(np.float64) @ w
    abs_err = np.abs(preds - mu)
    rel_err = abs_err / np.maximum(mu, 1e-30) * 100.0
    signed_rel = (preds - mu) / np.maximum(mu, 1e-30) * 100.0
    g = gas.upper()
    scale = CO2_MASS_TO_PPM if g == "CO2" else (NH3_MASS_TO_PPB if g == "NH3" else 1.0)
    return {
        "rel_mae_pct": float(np.mean(rel_err)),
        "rel_p95_pct": float(np.percentile(rel_err, 95)),
        "bias_pct": float(np.mean(signed_rel)),
        "abs_mae": float(np.mean(abs_err)),
        "phys_mae": float(np.mean(abs_err) * scale),
        "per_row_rel_err": rel_err,
    }


def _per_row_equal(C: np.ndarray, mu: np.ndarray, sel: np.ndarray) -> np.ndarray:
    preds = C[:, sel].mean(axis=1, dtype=np.float64)
    return np.abs(preds - mu) / np.maximum(mu, 1e-30) * 100.0


def summarize_splits(
    per_split: List[Dict[str, float]],
    train_maes: List[float],
    cold_times: List[float],
    warm_times: List[float],
    scenario_lists: List[List[float]],
    hit_caps: List[int] | None = None,
    weights_list: List[np.ndarray] | None = None,
) -> Dict:
    arr = np.array([r["rel_mae_pct"] for r in per_split], dtype=np.float64)
    tr_arr = np.array(train_maes, dtype=np.float64)
    p95 = np.array([r["rel_p95_pct"] for r in per_split], dtype=np.float64)
    bias = np.array([r["bias_pct"] for r in per_split], dtype=np.float64)
    phys = np.array([r["phys_mae"] for r in per_split], dtype=np.float64)
    absm = np.array([r["abs_mae"] for r in per_split], dtype=np.float64)
    n = len(arr)
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = float(std / np.sqrt(n)) if n > 1 else 0.0
    scen_means = [float(np.mean(vals)) if len(vals) > 0 else float("nan") for vals in scenario_lists]

    out = {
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
    if hit_caps:
        out["hit_cap_frac"] = float(np.mean(hit_caps))
    if weights_list:
        out["neg_w_mean"] = float(np.mean([int((w < 0).sum()) for w in weights_list]))
        out["l1_w_mean"] = float(np.mean([float(np.abs(w).sum()) for w in weights_list]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-dir", default=os.environ.get("GBM_CFD_NPZ_DIR", "data/cfd_npz"))
    parser.add_argument("--manifest", default=os.environ.get("GBM_MANIFEST_PATH", "data/beluva_manifest.json"))
    parser.add_argument("--lws", default="2,3,4")
    parser.add_argument("--n-splits", type=int, default=20)
    parser.add_argument("--out", default="results/v2/pilot_beluva.json")
    args = parser.parse_args()

    lws = [int(x) for x in args.lws.split(",")]
    ks = [5, 10, 20]
    results: Dict = {}
    t_total = time.perf_counter()

    for lw in lws:
        t_load = time.perf_counter()
        ens = load_beluva_lw(lw, npz_dir=args.npz_dir, manifest_path=args.manifest)
        S_total = len(ens.keys)
        splits = make_beluva_splits(ens.regimes, ens.angles, n_random=args.n_splits, seed=42)
        print(f"\n=== Loaded LW{lw} (S={S_total}) in {time.perf_counter()-t_load:.1f}s ===", flush=True)

        for dim in ["3D", "2D"]:
            for gas in ["CO2", "NH3"]:
                cond = f"{dim} {gas}"
                results.setdefault(cond, {})
                C_all, mu_all, coords = extract_domain(ens, gas=gas, dim=dim)
                tree = cKDTree(coords)
                cover_cache: Dict = {"_tree": tree}

                for k in ks:
                    kkey = f"k={k}"
                    results[cond].setdefault(kkey, {})
                    results[cond][kkey][f"LW{lw}"] = {"scenario_keys": list(ens.keys)}

                    # Precompute leakage-free per-scenario Stage 1 coordinates with synchronized timing
                    _sync_cuda()
                    t_s1 = time.perf_counter()
                    pools_xz = build_d_minus_1_cover(coords, k, dim=dim, lw=lw, overlap_pct=50.0, variant="XZ")
                    proj_kmc = coords[:, [0, 2]] if (dim == "3D" and coords.shape[1] == 3) else coords
                    pools_sv0 = build_soft_voronoi_cover(proj_kmc, k, overlap_pct=0.0, seed=0)
                    st1_coords = {
                        "GBM-2Stage": precompute_2stage_coords(C_all, mu_all, coords, k, dim=dim, lw=lw, pools=pools_xz, method="GBM-2Stage"),
                        "Greedy-2Stage": precompute_2stage_coords(C_all, mu_all, coords, k, dim=dim, lw=lw, method="Greedy-2Stage"),
                        "KMC-2Stage": precompute_2stage_coords(C_all, mu_all, coords, k, dim=dim, lw=lw, pools=pools_sv0, method="KMC-2Stage"),
                    }
                    _sync_cuda()
                    s1_avg_time = (time.perf_counter() - t_s1) / 3.0

                    for sp_name, sp_list in splits.items():
                        per_m = {m: [] for m in ALL_METHODS}
                        tr_m = {m: [] for m in ALL_METHODS}
                        cold_t = {m: [] for m in ALL_METHODS}
                        warm_t = {m: [] for m in ALL_METHODS}
                        scen_m = {m: [[] for _ in range(S_total)] for m in ALL_METHODS}
                        cap_m = {m: [] for m in ("GBM-MS", "GBM-SV-MS", "GBM-Mapper-MS", "BCD-Unconstrained-MS")}
                        w_m = {m: [] for m in WEIGHTED_METHODS}

                        for sp_i, (tr_idx, te_idx) in enumerate(sp_list):
                            C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
                            C_te, mu_te = C_all[te_idx], mu_all[te_idx]
                            split_cache: Dict = {}
                            sel_sv_for_nnls = None

                            for m in EQUAL_METHODS:
                                is_cold = (sp_i == 0 and sp_name == "Stratified_80_20")
                                _sync_cuda()
                                t0 = time.perf_counter()
                                if m == "Random":
                                    draws, dr_tr, dr_sc = [], [], []
                                    for d_i in range(20):
                                        sel, _ = run_method(m, C_tr, mu_tr, coords, k, dim=dim, lw=lw, seed=1000 * sp_i + d_i)
                                        draws.append(compute_metrics(C_te, mu_te, sel, gas=gas))
                                        dr_tr.append(compute_metrics(C_tr, mu_tr, sel, gas=gas)["rel_mae_pct"])
                                        dr_sc.append(_per_row_equal(C_te, mu_te, sel))
                                    _sync_cuda()
                                    dt = (time.perf_counter() - t0) / 20.0
                                    per_m[m].append({key: float(np.mean([dr[key] for dr in draws])) for key in draws[0]})
                                    tr_m[m].append(float(np.mean(dr_tr)))
                                    mean_sc = np.mean(dr_sc, axis=0)
                                    for loc_j, g_idx in enumerate(te_idx):
                                        scen_m[m][int(g_idx)].append(float(mean_sc[loc_j]))
                                elif m in st1_coords:
                                    sel = aggregate_2stage_from_precomputed(
                                        st1_coords[m], tr_idx, coords, k, seed=0, tree=tree
                                    )
                                    _sync_cuda()
                                    dt = (time.perf_counter() - t0) + (s1_avg_time if is_cold else s1_avg_time / len(sp_list))
                                    per_m[m].append(compute_metrics(C_te, mu_te, sel, gas=gas))
                                    tr_m[m].append(compute_metrics(C_tr, mu_tr, sel, gas=gas)["rel_mae_pct"])
                                    row_sc = _per_row_equal(C_te, mu_te, sel)
                                    for loc_j, g_idx in enumerate(te_idx):
                                        scen_m[m][int(g_idx)].append(float(row_sc[loc_j]))
                                else:
                                    use_cc = {"_tree": tree} if is_cold else cover_cache
                                    use_sc = {} if is_cold else split_cache
                                    sel, info = run_method(
                                        m, C_tr, mu_tr, coords, k, dim=dim, lw=lw,
                                        seed=sp_i, cover_cache=use_cc, split_cache=use_sc,
                                    )
                                    _sync_cuda()
                                    dt = time.perf_counter() - t0
                                    if is_cold:
                                        cover_cache.update(use_cc)
                                    if m == "GBM-SV-MS":
                                        sel_sv_for_nnls = sel
                                    if m in cap_m and "hit_cap" in info:
                                        cap_m[m].append(int(info["hit_cap"]))
                                    per_m[m].append(compute_metrics(C_te, mu_te, sel, gas=gas))
                                    tr_m[m].append(compute_metrics(C_tr, mu_tr, sel, gas=gas)["rel_mae_pct"])
                                    row_sc = _per_row_equal(C_te, mu_te, sel)
                                    for loc_j, g_idx in enumerate(te_idx):
                                        scen_m[m][int(g_idx)].append(float(row_sc[loc_j]))

                                if is_cold:
                                    cold_t[m].append(dt)
                                else:
                                    warm_t[m].append(dt)

                            # Weighted comparators
                            is_cold = (sp_i == 0 and sp_name == "Stratified_80_20")
                            for wm in WEIGHTED_METHODS:
                                _sync_cuda()
                                t0 = time.perf_counter()
                                if wm == "POD-QR-Ridge":
                                    sel_w, w_vec = fit_pod_qr_ridge(C_tr, mu_tr, coords, k, lam=1e-2)
                                elif wm == "POD-QR-Ridge-CV":
                                    sel_w, w_vec = fit_pod_qr_ridge_cv(C_tr, mu_tr, coords, k)
                                else:
                                    assert sel_sv_for_nnls is not None
                                    sel_w = sel_sv_for_nnls
                                    w_vec = fit_nnls_simplex_weights(C_tr, mu_tr, sel_w)
                                _sync_cuda()
                                dt = time.perf_counter() - t0
                                if is_cold:
                                    cold_t[wm].append(dt)
                                else:
                                    warm_t[wm].append(dt)
                                w_m[wm].append(w_vec)
                                ev_te = _eval_weighted(C_te, mu_te, sel_w, w_vec, gas=gas)
                                ev_tr = _eval_weighted(C_tr, mu_tr, sel_w, w_vec, gas=gas)
                                for loc_j, g_idx in enumerate(te_idx):
                                    scen_m[wm][int(g_idx)].append(float(ev_te["per_row_rel_err"][loc_j]))
                                ev_te.pop("per_row_rel_err")
                                per_m[wm].append(ev_te)
                                tr_m[wm].append(ev_tr["rel_mae_pct"])

                        sp_dict = {}
                        for m in ALL_METHODS:
                            sp_dict[m] = summarize_splits(
                                per_m[m], tr_m[m], cold_t[m], warm_t[m], scen_m[m],
                                hit_caps=cap_m.get(m), weights_list=w_m.get(m),
                            )
                        results[cond][kkey][f"LW{lw}"][sp_name] = sp_dict

                    s80 = {k_m: v for k_m, v in results[cond][kkey][f"LW{lw}"]["Stratified_80_20"].items()}
                    top3 = sorted(s80.items(), key=lambda kv: kv[1]["rel_mae_mean"])[:4]
                    print(
                        f"  {cond:7s} LW{lw} k={k:2d} [80/20]: " +
                        ", ".join(f"{m}={v['rel_mae_mean']:.2f}%" for m, v in top3),
                        flush=True,
                    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nBELUVA_DONE in {time.perf_counter()-t_total:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
