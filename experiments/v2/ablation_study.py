"""Pilot 2: Equal-budget 5-Axis Causal Ablation Study on BeLuVa CFD (all 242 scenarios)."""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial import cKDTree

from gbm.covers import (
    build_d_minus_1_cover,
    build_data_driven_mapper_cover,
    build_soft_voronoi_cover,
    measure_cover_overlap,
)
from gbm.geometry import compute_metrics, extract_domain, load_beluva_lw
from gbm.methods import (
    _centroid_start,
    _get_cover_cached,
    aggregate_2stage_from_precomputed,
    precompute_2stage_coords,
    prepare_split_tensors,
    solve_bcd,
)
from gbm.splits import make_beluva_splits


def eval_pools_bcd(
    C_tr, mu_tr, C_te, mu_te, coords, pools, gpu_pools, c_start, gas, objective, split_cache
) -> Tuple[float, float, int, np.ndarray]:
    M, tgt, M_T, M_T_gpu, tgt_gpu = prepare_split_tensors(
        C_tr, mu_tr, objective=objective, split_cache=split_cache
    )
    sel, info = solve_bcd(
        M, tgt, coords, pools,
        n_starts=3, max_sweeps=25,
        M_T=M_T, M_T_gpu=M_T_gpu, target_gpu=tgt_gpu,
        gpu_pools=gpu_pools, centroid_start_cache=c_start,
    )
    te_err = compute_metrics(C_te, mu_te, sel, gas=gas)["rel_mae_pct"]
    tr_err = compute_metrics(C_tr, mu_tr, sel, gas=gas)["rel_mae_pct"]
    return te_err, tr_err, int(info.get("hit_cap", 0)), sel


def select_sv_overlap_inner_cv(
    C_tr, mu_tr, coords, cov_sv_map, split_cache, n_inner: int = 3
) -> Tuple[int, float]:
    """Select Soft-Voronoi overlap_pct in {0, 25, 50, 75} strictly via inner training-fold CV."""
    S_tr = len(C_tr)
    nf = min(n_inner, S_tr)
    if nf < 2:
        return 0, 0.0
    M_full, tgt_full, M_T_full, M_T_gpu_full, tgt_gpu_full = prepare_split_tensors(
        C_tr, mu_tr, objective="rel", split_cache=split_cache
    )
    idx = np.arange(S_tr)
    best_ov, best_val = 0, float("inf")
    for ov in (0, 25, 50, 75):
        pools, gpu_pools, c_start = cov_sv_map[ov]
        errs = []
        for fi in range(nf):
            val_m = (idx % nf) == fi
            tr_m = ~val_m
            M_f = M_full[tr_m]
            t_f = tgt_full[tr_m]
            M_f_T = np.ascontiguousarray(M_f.T, dtype=np.float32)
            sel_f, _ = solve_bcd(
                M_f, t_f, coords, pools,
                n_starts=1, max_sweeps=15,
                M_T=M_f_T,
                gpu_pools=gpu_pools if len(coords) >= 10000 else None,
                centroid_start_cache=c_start,
            )
            preds_val = C_tr[val_m][:, sel_f].mean(axis=1, dtype=np.float64)
            rel_val = np.abs(preds_val - mu_tr[val_m]) / np.maximum(mu_tr[val_m], 1e-30) * 100.0
            errs.append(float(np.mean(rel_val)))
        sc = float(np.mean(errs))
        if sc < best_val:
            best_val = sc
            best_ov = ov
    return best_ov, best_val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-dir", default=os.environ.get("GBM_CFD_NPZ_DIR", "data/cfd_npz"))
    parser.add_argument("--manifest", default=os.environ.get("GBM_MANIFEST_PATH", "data/beluva_manifest.json"))
    parser.add_argument("--lws", default="2,3,4")
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--out", default="results/v2/pilot_ablation.json")
    args = parser.parse_args()

    lws = [int(x) for x in args.lws.split(",")]
    ks = [5, 10, 20]
    results: Dict = {}
    t_total = time.perf_counter()

    for lw in lws:
        ens = load_beluva_lw(lw, npz_dir=args.npz_dir, manifest_path=args.manifest)
        splits = make_beluva_splits(ens.regimes, ens.angles, n_random=args.n_splits, seed=42)
        print(f"\n=== Equal-Budget Ablation LW{lw} ===", flush=True)

        for dim in ["3D", "2D"]:
            for gas in ["CO2", "NH3"]:
                cond = f"{dim} {gas}"
                results.setdefault(cond, {})
                C_all, mu_all, coords = extract_domain(ens, gas=gas, dim=dim)
                tree = cKDTree(coords)
                proj = coords[:, [0, 2]] if dim == "3D" else coords
                cover_cache: Dict = {}

                for k in ks:
                    kkey = f"k={k}"
                    results[cond].setdefault(kkey, {})
                    results[cond][kkey][f"LW{lw}"] = {"cover_overlap_stats": {}}

                    cov_rect = {
                        ov: _get_cover_cached(
                            ("rect", k, dim, lw, ov),
                            lambda ov=ov: build_d_minus_1_cover(coords, k, dim, lw, overlap_pct=float(ov), variant="XZ"),
                            coords,
                            cover_cache,
                        )
                        for ov in [0, 25, 50, 75]
                    }
                    cov_sv = {
                        ov: _get_cover_cached(
                            ("sv", k, dim, lw, ov),
                            lambda ov=ov: build_soft_voronoi_cover(proj, k, overlap_pct=float(ov), seed=0),
                            coords,
                            cover_cache,
                        )
                        for ov in [0, 25, 50, 75]
                    }
                    cov_z = _get_cover_cached(
                        ("z", k, dim, lw),
                        lambda: build_d_minus_1_cover(coords, k, dim, lw, overlap_pct=50.0, variant="Z"),
                        coords,
                        cover_cache,
                    )
                    cov_xyz = (
                        _get_cover_cached(
                            ("xyz", k, dim, lw),
                            lambda: build_d_minus_1_cover(coords, k, dim, lw, overlap_pct=50.0, variant="XYZ"),
                            coords,
                            cover_cache,
                        )
                        if dim == "3D"
                        else None
                    )
                    cov_uncon = _get_cover_cached(
                        ("uncon", k, dim, lw),
                        lambda: [np.arange(len(coords), dtype=np.int32)] * k,
                        coords,
                        cover_cache,
                    )

                    n_pts = len(coords)
                    ov_stats = results[cond][kkey][f"LW{lw}"]["cover_overlap_stats"]
                    for ov in [0, 25, 50, 75]:
                        ov_stats[f"Rect-ov{ov}"] = measure_cover_overlap(cov_rect[ov][0], n_pts)
                        ov_stats[f"SV-ov{ov}"] = measure_cover_overlap(cov_sv[ov][0], n_pts)
                    ov_stats["1Axis-Z-ov50"] = measure_cover_overlap(cov_z[0], n_pts)
                    if cov_xyz is not None:
                        ov_stats["3Axis-XYZ-ov50"] = measure_cover_overlap(cov_xyz[0], n_pts)

                    sel_centroid = cov_rect[50][2]
                    st1_gbm = precompute_2stage_coords(
                        C_all, mu_all, coords, k, dim=dim, lw=lw, pools=cov_rect[50][0], method="GBM-2Stage"
                    )

                    variants = [
                        "Cover-Centroid", "Cover-Median-Train",
                        "Rect-ov0", "Rect-ov25", "Rect-ov50", "Rect-ov75",
                        "SV-ov0", "SV-ov25", "SV-ov50", "SV-ov75", "SV-InnerCV",
                        "1Axis-Z-ov50", "DataMapper-ov50",
                        "Unconstrained-BCD", "SV50-then-Uncon",
                        "Obj-AbsMAE-Rect50", "GBM-2Stage-Rect50",
                    ]
                    if cov_xyz is not None:
                        variants.append("3Axis-XYZ-ov50")

                    for sp_name, sp_list in splits.items():
                        acc_te = {v: [] for v in variants}
                        acc_tr = {v: [] for v in variants}
                        acc_cap = {v: [] for v in variants}
                        inner_ov_hist = []

                        for tr_idx, te_idx in sp_list:
                            C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
                            C_te, mu_te = C_all[te_idx], mu_all[te_idx]
                            split_cache: Dict = {}
                            M_rel, tgt_rel, M_rel_T, M_rel_gpu, tgt_rel_gpu = prepare_split_tensors(
                                C_tr, mu_tr, objective="rel", split_cache=split_cache
                            )

                            # Axis 1: Cover-only vs +BCD
                            acc_te["Cover-Centroid"].append(compute_metrics(C_te, mu_te, sel_centroid, gas=gas)["rel_mae_pct"])
                            acc_tr["Cover-Centroid"].append(compute_metrics(C_tr, mu_tr, sel_centroid, gas=gas)["rel_mae_pct"])

                            r_bar = M_rel_gpu.mean(dim=1).detach().cpu().numpy() if M_rel_gpu is not None else M_rel_T.mean(axis=1)
                            sel_med, occ_m = [], set()
                            for p in cov_rect[50][0]:
                                vals = r_bar[p]
                                med = float(np.median(vals))
                                diffs = np.abs(vals - med)
                                lim = min(k + 1, len(p))
                                ord_p = np.argsort(diffs) if lim >= len(p) else np.argpartition(diffs, lim - 1)[:lim]
                                if lim < len(p):
                                    ord_p = ord_p[np.argsort(diffs[ord_p])]
                                ch = next((int(p[oi]) for oi in ord_p if int(p[oi]) not in occ_m), int(p[0]))
                                sel_med.append(ch); occ_m.add(ch)
                            sel_med_arr = np.array(sel_med, dtype=np.int32)
                            acc_te["Cover-Median-Train"].append(compute_metrics(C_te, mu_te, sel_med_arr, gas=gas)["rel_mae_pct"])
                            acc_tr["Cover-Median-Train"].append(compute_metrics(C_tr, mu_tr, sel_med_arr, gas=gas)["rel_mae_pct"])

                            # Axis 2: Overlap sweep (Rect & SV) + InnerCV
                            sv_sels = {}
                            for ov in [0, 25, 50, 75]:
                                te_r, tr_r, hc_r, _ = eval_pools_bcd(
                                    C_tr, mu_tr, C_te, mu_te, coords, *cov_rect[ov], gas, "rel", split_cache
                                )
                                acc_te[f"Rect-ov{ov}"].append(te_r); acc_tr[f"Rect-ov{ov}"].append(tr_r); acc_cap[f"Rect-ov{ov}"].append(hc_r)

                                te_s, tr_s, hc_s, sel_s = eval_pools_bcd(
                                    C_tr, mu_tr, C_te, mu_te, coords, *cov_sv[ov], gas, "rel", split_cache
                                )
                                sv_sels[ov] = (te_s, tr_s, hc_s, sel_s)
                                acc_te[f"SV-ov{ov}"].append(te_s); acc_tr[f"SV-ov{ov}"].append(tr_s); acc_cap[f"SV-ov{ov}"].append(hc_s)

                            ov_star, _ = select_sv_overlap_inner_cv(C_tr, mu_tr, coords, cov_sv, split_cache)
                            inner_ov_hist.append(int(ov_star))
                            te_icv, tr_icv, hc_icv, _ = sv_sels[ov_star]
                            acc_te["SV-InnerCV"].append(te_icv); acc_tr["SV-InnerCV"].append(tr_icv); acc_cap["SV-InnerCV"].append(hc_icv)

                            # Axis 3: Geometry / DataMapper / Equal-Budget Unconstrained / SV50->Uncon continuation
                            te_z, tr_z, hc_z, _ = eval_pools_bcd(C_tr, mu_tr, C_te, mu_te, coords, *cov_z, gas, "rel", split_cache)
                            acc_te["1Axis-Z-ov50"].append(te_z); acc_tr["1Axis-Z-ov50"].append(tr_z); acc_cap["1Axis-Z-ov50"].append(hc_z)
                            if cov_xyz is not None:
                                te_x, tr_x, hc_x, _ = eval_pools_bcd(C_tr, mu_tr, C_te, mu_te, coords, *cov_xyz, gas, "rel", split_cache)
                                acc_te["3Axis-XYZ-ov50"].append(te_x); acc_tr["3Axis-XYZ-ov50"].append(tr_x); acc_cap["3Axis-XYZ-ov50"].append(hc_x)

                            # Unconstrained-BCD with IDENTICAL 3-start, 25-sweep budget!
                            sel_unc, info_unc = solve_bcd(
                                M_rel, tgt_rel, coords, cov_uncon[0], n_starts=3, max_sweeps=25,
                                M_T=M_rel_T, M_T_gpu=M_rel_gpu, target_gpu=tgt_rel_gpu,
                                gpu_pools=cov_uncon[1], centroid_start_cache=cov_uncon[2],
                            )
                            acc_te["Unconstrained-BCD"].append(compute_metrics(C_te, mu_te, sel_unc, gas=gas)["rel_mae_pct"])
                            acc_tr["Unconstrained-BCD"].append(compute_metrics(C_tr, mu_tr, sel_unc, gas=gas)["rel_mae_pct"])
                            acc_cap["Unconstrained-BCD"].append(int(info_unc.get("hit_cap", 0)))

                            # Unconstrained continuation from SV-ov50 solution (tests regularization vs initialization)
                            sel_sv50 = sv_sels[50][3]
                            sel_cont, info_cont = solve_bcd(
                                M_rel, tgt_rel, coords, cov_uncon[0], init_override=sel_sv50, max_sweeps=25,
                                M_T=M_rel_T, M_T_gpu=M_rel_gpu, target_gpu=tgt_rel_gpu, gpu_pools=cov_uncon[1],
                            )
                            acc_te["SV50-then-Uncon"].append(compute_metrics(C_te, mu_te, sel_cont, gas=gas)["rel_mae_pct"])
                            acc_tr["SV50-then-Uncon"].append(compute_metrics(C_tr, mu_tr, sel_cont, gas=gas)["rel_mae_pct"])
                            acc_cap["SV50-then-Uncon"].append(int(info_cont.get("hit_cap", 0)))

                            cov_map, _ = build_data_driven_mapper_cover(coords, M_rel, k, overlap_pct=50.0, seed=0)
                            sel_map, info_map = solve_bcd(
                                M_rel, tgt_rel, coords, cov_map, n_starts=3, max_sweeps=25,
                                M_T=M_rel_T, M_T_gpu=M_rel_gpu, target_gpu=tgt_rel_gpu,
                            )
                            acc_te["DataMapper-ov50"].append(compute_metrics(C_te, mu_te, sel_map, gas=gas)["rel_mae_pct"])
                            acc_tr["DataMapper-ov50"].append(compute_metrics(C_tr, mu_tr, sel_map, gas=gas)["rel_mae_pct"])
                            acc_cap["DataMapper-ov50"].append(int(info_map.get("hit_cap", 0)))

                            # Axis 4: Raw Absolute vs Normalized
                            te_abs, tr_abs, hc_abs, _ = eval_pools_bcd(
                                C_tr, mu_tr, C_te, mu_te, coords, *cov_rect[50], gas, "abs", split_cache
                            )
                            acc_te["Obj-AbsMAE-Rect50"].append(te_abs); acc_tr["Obj-AbsMAE-Rect50"].append(tr_abs); acc_cap["Obj-AbsMAE-Rect50"].append(hc_abs)

                            # Axis 5: Two-Stage
                            sel_2s = aggregate_2stage_from_precomputed(st1_gbm, tr_idx, coords, k, seed=0, tree=tree)
                            acc_te["GBM-2Stage-Rect50"].append(compute_metrics(C_te, mu_te, sel_2s, gas=gas)["rel_mae_pct"])
                            acc_tr["GBM-2Stage-Rect50"].append(compute_metrics(C_tr, mu_tr, sel_2s, gas=gas)["rel_mae_pct"])

                        sp_out = {}
                        for v in variants:
                            a_te = np.array(acc_te[v], dtype=np.float64)
                            a_tr = np.array(acc_tr[v], dtype=np.float64)
                            d_v = {
                                "rel_mae_mean": float(a_te.mean()),
                                "rel_mae_std": float(a_te.std(ddof=1)) if len(a_te) > 1 else 0.0,
                                "train_rel_mae_mean": float(a_tr.mean()),
                                "train_test_gap": float(a_te.mean() - a_tr.mean()),
                                "hit_cap_frac": float(np.mean(acc_cap[v])) if acc_cap[v] else 0.0,
                            }
                            if v == "SV-InnerCV":
                                d_v["inner_cv_overlaps"] = inner_ov_hist
                            sp_out[v] = d_v
                        results[cond][kkey][f"LW{lw}"][sp_name] = sp_out
                    s80 = results[cond][kkey][f"LW{lw}"]["Stratified_80_20"]
                    print(
                        f"  {cond:7s} LW{lw} k={k:2d} | SV50={s80['SV-ov50']['rel_mae_mean']:.2f} (tr {s80['SV-ov50']['train_rel_mae_mean']:.2f}) | "
                        f"SV-InnerCV={s80['SV-InnerCV']['rel_mae_mean']:.2f} | Uncon={s80['Unconstrained-BCD']['rel_mae_mean']:.2f} (tr {s80['Unconstrained-BCD']['train_rel_mae_mean']:.2f}) | "
                        f"SV50->Uncon={s80['SV50-then-Uncon']['rel_mae_mean']:.2f}",
                        flush=True,
                    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nABLATION_DONE in {time.perf_counter()-t_total:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
