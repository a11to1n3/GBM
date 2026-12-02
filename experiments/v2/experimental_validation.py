"""Experimental validation on two open-access multi-condition empirical datasets:
1. Yi, Janke & Amon (2026) Wind-Tunnel Pig Barn Tracer Gas (6 campaigns, 490 3D points)
2. Janke et al. (2020a) Full-Scale Dummerstorf Dairy Barn (5,606 hourly rows with outdoor background)
Note: Single-condition velocity datasets (e.g. Chen et al. 2026) lack cross-scenario variation
and are excluded from multi-scenario validation.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from gbm.geometry import compute_metrics
from gbm.methods import (
    fit_nnls_simplex_weights,
    fit_pod_qr,
    fit_pod_qr_ridge,
    fit_pod_qr_ridge_cv,
    prepare_objective,
    run_method,
    solve_bcd,
)


def _eval_weighted(C_te: np.ndarray, mu_te: np.ndarray, sel: Sequence[int], w: np.ndarray) -> Dict[str, float]:
    preds = C_te[:, sel].astype(np.float64) @ w
    abs_err = np.abs(preds - mu_te)
    rel_err = abs_err / np.maximum(np.abs(mu_te), 1e-30) * 100.0
    signed_rel = (preds - mu_te) / np.maximum(np.abs(mu_te), 1e-30) * 100.0
    return {
        "rel_mae_pct": float(np.mean(rel_err)),
        "rel_p95_pct": float(np.percentile(rel_err, 95)),
        "bias_pct": float(np.mean(signed_rel)),
        "abs_mae": float(np.mean(abs_err)),
    }


def _summarize_fold_rows(
    rows: List[Dict[str, float]],
    times: List[float],
    weights_list: List[np.ndarray] | None = None,
    fold_sizes: List[int] | None = None,
) -> Dict:
    rels = np.array([r["rel_mae_pct"] for r in rows], dtype=np.float64)
    n = len(rels)
    std = float(rels.std(ddof=1)) if n > 1 else 0.0
    out = {
        "rel_mae_mean": float(rels.mean()),
        "rel_mae_std": std,
        "rel_mae_ci95": float(1.96 * std / math.sqrt(n)) if n > 1 else 0.0,
        "rel_mae_med": float(np.median(rels)),
        "rel_p95_mean": float(np.mean([r["rel_p95_pct"] for r in rows])),
        "abs_mae_mean": float(np.mean([r["abs_mae"] for r in rows])),
        "fit_time_s": float(np.mean(times)),
        "n_folds": n,
        "per_fold_rel_mae": [float(v) for v in rels],
    }
    if fold_sizes is not None and sum(fold_sizes) > 0:
        w_sz = np.array(fold_sizes, dtype=np.float64)
        out["hour_weighted_rel_mae"] = float(np.sum(rels * w_sz) / np.sum(w_sz))
    if weights_list is not None and len(weights_list) > 0:
        out["neg_w_mean"] = float(np.mean([int((w < 0).sum()) for w in weights_list]))
        out["l1_w_mean"] = float(np.mean([float(np.abs(w).sum()) for w in weights_list]))
    return out


def eval_yi_splits(
    C: np.ndarray,
    mu: np.ndarray,
    coords: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    k: int,
    dim: str,
    lw: int,
    n_seeds: int = 5,
) -> Dict[str, Dict]:
    equal_methods = [
        "GBM-SV-MS", "GBM-MS", "GBM-Mapper-MS", "BCD-Unconstrained-MS",
        "Greedy-MS", "POD-QR", "SA-MS", "GA-MS", "PSO-MS",
        "Uniform", "Centroidal-KM", "Random",
        "GBM-2Stage", "Greedy-2Stage", "KMC-2Stage",
    ]
    stochastic_or_km = {
        "GBM-SV-MS", "GBM-Mapper-MS", "SA-MS", "GA-MS", "PSO-MS",
        "Centroidal-KM", "Random", "GBM-2Stage", "Greedy-2Stage", "KMC-2Stage",
    }
    weighted_methods = ["POD-QR-Ridge", "POD-QR-Ridge-CV", "GBM-SV-NNLS"]

    cache: Dict = {}
    out_rows: Dict[str, List[Dict[str, float]]] = {m: [] for m in equal_methods + weighted_methods}
    times: Dict[str, List[float]] = {m: [] for m in equal_methods + weighted_methods}
    w_hist: Dict[str, List[np.ndarray]] = {m: [] for m in weighted_methods}
    fold_sels: Dict[str, List[List[int]]] = {m: [] for m in equal_methods}

    for f_i, (tr_idx, te_idx) in enumerate(folds):
        C_tr, mu_tr = C[tr_idx], mu[tr_idx]
        C_te, mu_te = C[te_idx], mu[te_idx]
        split_cache: Dict = {}

        for m in equal_methods:
            t0 = time.perf_counter()
            if m == "Random":
                draws = []
                for d in range(20):
                    sel, _ = run_method(m, C_tr, mu_tr, coords, k, dim=dim, lw=lw, seed=1000 * f_i + d)
                    draws.append(compute_metrics(C_te, mu_te, sel, gas="other"))
                times[m].append(time.perf_counter() - t0)
                out_rows[m].append({key: float(np.mean([dr[key] for dr in draws])) for key in draws[0]})
            elif m in stochastic_or_km:
                seed_metrics = []
                first_sel = None
                for sd in range(n_seeds):
                    sel, _ = run_method(
                        m, C_tr, mu_tr, coords, k, dim=dim, lw=lw, seed=100 * f_i + sd,
                        cover_cache=cache if sd == 0 else None,
                        split_cache=split_cache,
                    )
                    if first_sel is None:
                        first_sel = sel
                    seed_metrics.append(compute_metrics(C_te, mu_te, sel, gas="other"))
                times[m].append((time.perf_counter() - t0) / float(n_seeds))
                fold_sels[m].append([int(x) for x in first_sel])
                out_rows[m].append({key: float(np.mean([sm[key] for sm in seed_metrics])) for key in seed_metrics[0]})
            else:
                sel, _ = run_method(
                    m, C_tr, mu_tr, coords, k, dim=dim, lw=lw, seed=f_i,
                    cover_cache=cache, split_cache=split_cache,
                )
                times[m].append(time.perf_counter() - t0)
                fold_sels[m].append([int(x) for x in sel])
                out_rows[m].append(compute_metrics(C_te, mu_te, sel, gas="other"))

        # Weighted comparators (with 5-seed averaging on GBM-SV-NNLS matching GBM-SV-MS)
        t0 = time.perf_counter()
        sel_r, w_r = fit_pod_qr_ridge(C_tr, mu_tr, coords, k, lam=1e-2)
        times["POD-QR-Ridge"].append(time.perf_counter() - t0)
        w_hist["POD-QR-Ridge"].append(w_r)
        out_rows["POD-QR-Ridge"].append(_eval_weighted(C_te, mu_te, sel_r, w_r))

        t0 = time.perf_counter()
        sel_cv, w_cv = fit_pod_qr_ridge_cv(C_tr, mu_tr, coords, k)
        times["POD-QR-Ridge-CV"].append(time.perf_counter() - t0)
        w_hist["POD-QR-Ridge-CV"].append(w_cv)
        out_rows["POD-QR-Ridge-CV"].append(_eval_weighted(C_te, mu_te, sel_cv, w_cv))

        t0 = time.perf_counter()
        nnls_rows = []
        nnls_ws = []
        for sd in range(n_seeds):
            sel_sv, _ = run_method(
                "GBM-SV-MS", C_tr, mu_tr, coords, k, dim=dim, lw=lw, seed=100 * f_i + sd,
                split_cache=split_cache,
            )
            w_nn = fit_nnls_simplex_weights(C_tr, mu_tr, sel_sv)
            nnls_ws.append(w_nn)
            nnls_rows.append(_eval_weighted(C_te, mu_te, sel_sv, w_nn))
        times["GBM-SV-NNLS"].append((time.perf_counter() - t0) / float(n_seeds))
        w_hist["GBM-SV-NNLS"].append(np.mean(nnls_ws, axis=0))
        out_rows["GBM-SV-NNLS"].append({key: float(np.mean([nr[key] for nr in nnls_rows])) for key in nnls_rows[0]})

    summary = {}
    for m in equal_methods:
        summary[m] = _summarize_fold_rows(out_rows[m], times[m])
        if m in fold_sels and fold_sels[m]:
            summary[m]["fold_selections"] = fold_sels[m]
    for m in weighted_methods:
        summary[m] = _summarize_fold_rows(out_rows[m], times[m], weights_list=w_hist[m])
    return summary


def run_yi2026(yi_dir: str) -> Dict:
    print("\n=== Dataset A: Yi, Janke & Amon (2026) Wind-Tunnel Tracer Gas (Identical Roster, 3 Domains) ===", flush=True)
    cases = [f"Case{c}" for c in range(1, 7)]

    def load_domain(planes: List[str]):
        frames_c = []
        coords_ref = None
        for c in cases:
            dfs = [pd.read_csv(f"{yi_dir}/Concentration_{c}_{p}/Concentration_{c}{p}_TimeAveraged.csv") for p in planes]
            cat = pd.concat(dfs, ignore_index=True)
            cols_3d = cat[["X [mm]", "Y [mm]", "Z [mm]"]].values.astype(np.float32) / 1000.0
            if len(planes) == 1:
                varying = [ax for ax in range(3) if np.ptp(cols_3d[:, ax]) > 1e-6]
                cur_coords = cols_3d[:, varying]
            else:
                cur_coords = cols_3d
            if coords_ref is None:
                coords_ref = cur_coords
            elif not np.allclose(coords_ref, cur_coords, atol=1e-6):
                raise ValueError(f"Coordinate mismatch in Yi {planes} case {c}")
            frames_c.append(cat["C [ppm]"].values.astype(np.float32))
        C = np.stack(frames_c, axis=0)
        mu = C.mean(axis=1, dtype=np.float64)
        return C, mu, coords_ref

    res = {}
    for dom_name, planes, dim_tag, lw_ratio in [
        ("3D_all_planes", ["Plane2", "Plane3", "Plane4"], "3D", 2),
        ("2D_Plane2", ["Plane2"], "2D", 4),
        ("2D_Plane3", ["Plane3"], "2D", 4),
    ]:
        C, mu, coords = load_domain(planes)
        res[dom_name] = {"n_points": int(len(coords))}
        loco_folds = [(np.array([j for j in range(6) if j != i]), np.array([i])) for i in range(6)]
        l2co_folds = [
            (np.array([j for j in range(6) if j not in pair]), np.array(list(pair)))
            for pair in itertools.combinations(range(6), 2)
        ]

        for k in [5, 10, 20]:
            res[dom_name][f"k={k}"] = {
                "LOCO_6fold": eval_yi_splits(C, mu, coords, loco_folds, k, dim=dim_tag, lw=lw_ratio, n_seeds=5),
                "L2CO_15fold": eval_yi_splits(C, mu, coords, l2co_folds, k, dim=dim_tag, lw=lw_ratio, n_seeds=5),
            }
            top3 = sorted(res[dom_name][f"k={k}"]["LOCO_6fold"].items(), key=lambda kv: kv[1]["rel_mae_mean"])[:4]
            print(f"  Yi2026 {dom_name} k={k} LOCO top4: " + ", ".join(f"{m}={v['rel_mae_mean']:.2f}%" for m, v in top3), flush=True)
    return res


def _direct_bcd_discrete(M_tr: np.ndarray, tgt_tr: np.ndarray, k: int, max_sweeps: int = 25) -> np.ndarray:
    """Coordinate-free multi-start discrete 1-opt BCD over 6 physical sampling lines."""
    S, N = M_tr.shape
    M_T = np.ascontiguousarray(M_tr.T, dtype=np.float32)
    scale_floor = max(float(np.mean(np.abs(tgt_tr))) * 1e-12, 1e-30)

    # Start 0: sequential greedy; Starts 1..5: deterministic cyclic starts
    starts: List[List[int]] = []
    sel_g: List[int] = []
    cur_sum = np.zeros(S, dtype=np.float64)
    for r in range(k):
        best_i, best_e = -1, float("inf")
        for c in range(N):
            if c in sel_g:
                continue
            e = float(np.abs((cur_sum + M_tr[:, c]) / float(r + 1) - tgt_tr).mean())
            if e < best_e:
                best_e, best_i = e, c
        sel_g.append(best_i)
        cur_sum += M_tr[:, best_i]
    starts.append(sel_g)
    for off in range(N):
        starts.append([(off + r) % N for r in range(k)])

    best_sel = None
    best_loss = float("inf")
    for st in starts:
        sel = list(st)
        cur_loss = float(np.abs(M_tr[:, sel].mean(axis=1) - tgt_tr).mean())
        for _ in range(max_sweeps):
            changed = False
            for r in range(k):
                old_idx = sel[r]
                occ = {sel[j] for j in range(k) if j != r}
                rem_sum = M_tr[:, [sel[j] for j in range(k) if j != r]].sum(axis=1)
                best_cand, best_cand_loss = old_idx, cur_loss
                for c in range(N):
                    if c in occ:
                        continue
                    cand_loss = float(np.abs((rem_sum + M_tr[:, c]) / float(k) - tgt_tr).mean())
                    tol = 1e-7 * max(cur_loss, scale_floor)
                    if c != old_idx and cand_loss < best_cand_loss - tol:
                        best_cand = c
                        best_cand_loss = cand_loss
                if best_cand != old_idx:
                    sel[r] = best_cand
                    cur_loss = best_cand_loss
                    changed = True
            if not changed:
                break
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_sel = np.array(sel, dtype=np.int32)
    return best_sel


def run_janke2020a(willink_csv: str) -> Dict:
    print("\n=== Dataset B: Janke et al. (2020a) Dummerstorf Dairy Barn (Coordinate-Free 6-Line + Excess + CO2-Balance) ===", flush=True)
    df = pd.read_csv(willink_csv, na_values=[-9999, -9999.0, "-9999", "NA", "NaN", ""], low_memory=False)
    lines = ["w-in", "s-in", "m-in", "n-in", "e-in", "m-in-up"]
    outs = ["w-out", "s-out", "n-out", "e-out"]

    for c in df.columns:
        if c not in ("Date", "Time"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df.loc[df[c] <= -9000, c] = np.nan

    all_cols = (
        [f"{g}_{l}" for g in ["CO2", "NH3", "CH4"] for l in lines]
        + [f"{g}_{o}" for g in ["CO2", "NH3", "CH4"] for o in outs]
        + ["Wind_dir", "Wind_speed", "TEMP"]
    )
    sub = df.loc[df[all_cols].notna().all(axis=1)].reset_index(drop=True)
    S_all = len(sub)

    # Background-subtracted excess filtered by positive analyzer-LoD excess for all 3 gases
    co2_in = sub[[f"CO2_{l}" for l in lines]].values.astype(np.float64)
    co2_out = sub[[f"CO2_{o}" for o in outs]].mean(axis=1).values.astype(np.float64)
    nh3_ex = sub[[f"NH3_{l}" for l in lines]].mean(axis=1).values.astype(np.float64) - sub[[f"NH3_{o}" for o in outs]].mean(axis=1).values.astype(np.float64)
    ch4_ex = sub[[f"CH4_{l}" for l in lines]].mean(axis=1).values.astype(np.float64) - sub[[f"CH4_{o}" for o in outs]].mean(axis=1).values.astype(np.float64)
    ex_mask = ((co2_in.mean(axis=1) - co2_out) > 20.0) & (nh3_ex > 0.10) & (ch4_ex > 0.50)
    sub_ex = sub.loc[ex_mask].reset_index(drop=True)
    S_ex = len(sub_ex)
    print(f"  Complete indoor+outdoor+met rows: {S_all}; rows with positive multi-gas excess: {S_ex}", flush=True)

    def _build_folds(frame: pd.DataFrame) -> Dict[str, Tuple[List[Tuple[np.ndarray, np.ndarray]], List[int]]]:
        n_rows = len(frame)
        idx = np.arange(n_rows)
        edges = np.linspace(0, n_rows, 6, dtype=int)
        c_folds = [
            (np.concatenate([idx[:edges[i]], idx[edges[i+1]:]]), idx[edges[i]:edges[i+1]])
            for i in range(5)
        ]
        c_sizes = [int(len(te)) for _, te in c_folds]
        wd = frame["Wind_dir"].values % 360.0
        w_folds, w_sizes = [], []
        for s_deg in [0, 90, 180, 270]:
            te = np.where((wd >= s_deg) & (wd < s_deg + 90))[0]
            tr = np.where(~((wd >= s_deg) & (wd < s_deg + 90)))[0]
            w_folds.append((tr, te))
            w_sizes.append(int(len(te)))
        return {"Chrono_5fold": (c_folds, c_sizes), "LeaveWindSector_4fold": (w_folds, w_sizes)}

    def _eval_target(
        C: np.ndarray, mu: np.ndarray, folds_dict: Dict, gas: str
    ) -> Dict:
        res_g: Dict = {
            "raw_in_mean": float(mu.mean()),
            "raw_in_p05": float(np.percentile(mu, 5)),
            "raw_in_p95": float(np.percentile(mu, 95)),
        }
        dummy_coords = np.arange(6, dtype=np.float32)[:, None] * np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

        for k in [2, 3, 4]:
            all_subsets = list(itertools.combinations(range(6), k))
            res_split = {}
            for sp_name, (folds, f_sizes) in folds_dict.items():
                m_list = [
                    "Exact-MS", "Direct-BCD-MS", "Greedy-MS", "POD-QR",
                    "All-Subsets-Mean", "POD-QR-Ridge", "POD-QR-Ridge-CV", "NNLS-Weighted",
                ]
                acc = {m: [] for m in m_list}
                w_hist: Dict[str, List[np.ndarray]] = {m: [] for m in ("POD-QR-Ridge", "POD-QR-Ridge-CV", "NNLS-Weighted")}
                sel_hist: Dict[str, List[List[str]]] = {m: [] for m in ("Exact-MS", "Direct-BCD-MS", "Greedy-MS", "POD-QR")}

                for tr, te in folds:
                    M_tr, tgt_tr = prepare_objective(C[tr], mu[tr], "rel")
                    C_te, mu_te = C[te], mu[te]

                    # 1. Exact brute force over all C(6, k)
                    best_sub = np.array(
                        min(all_subsets, key=lambda comb: float(np.abs(M_tr[:, comb].mean(axis=1) - tgt_tr).mean())),
                        dtype=np.int32,
                    )
                    acc["Exact-MS"].append(compute_metrics(C_te, mu_te, best_sub, gas="other"))
                    sel_hist["Exact-MS"].append([lines[i] for i in best_sub])

                    # 2. Coordinate-free Direct-BCD-MS
                    sel_bcd = _direct_bcd_discrete(M_tr, tgt_tr, k)
                    acc["Direct-BCD-MS"].append(compute_metrics(C_te, mu_te, sel_bcd, gas="other"))
                    sel_hist["Direct-BCD-MS"].append([lines[i] for i in sel_bcd])

                    # 3. Greedy-MS & POD-QR (exact pivoted QR on centered M_tr, rank <= 5-6)
                    sel_gr, _ = run_method("Greedy-MS", C[tr], mu[tr], dummy_coords, k, dim="3D", lw=2)
                    acc["Greedy-MS"].append(compute_metrics(C_te, mu_te, sel_gr, gas="other"))
                    sel_hist["Greedy-MS"].append([lines[i] for i in sel_gr])

                    sel_qr = fit_pod_qr(M_tr, dummy_coords, k, force_cpu=True)
                    acc["POD-QR"].append(compute_metrics(C_te, mu_te, sel_qr, gas="other"))
                    sel_hist["POD-QR"].append([lines[i] for i in sel_qr])

                    # 4. Exact expected chance baseline across all C(6, k) subsets
                    rand_metrics = [compute_metrics(C_te, mu_te, np.array(comb), gas="other") for comb in all_subsets]
                    acc["All-Subsets-Mean"].append({
                        key: float(np.mean([rm[key] for rm in rand_metrics])) for key in rand_metrics[0]
                    })

                    # 5. Weighted baselines
                    sr, wr = fit_pod_qr_ridge(C[tr], mu[tr], dummy_coords, k, lam=1e-2, force_cpu=True)
                    acc["POD-QR-Ridge"].append(_eval_weighted(C_te, mu_te, sr, wr))
                    w_hist["POD-QR-Ridge"].append(wr)

                    scv, wcv = fit_pod_qr_ridge_cv(C[tr], mu[tr], dummy_coords, k, force_cpu=True)
                    acc["POD-QR-Ridge-CV"].append(_eval_weighted(C_te, mu_te, scv, wcv))
                    w_hist["POD-QR-Ridge-CV"].append(wcv)

                    wn = fit_nnls_simplex_weights(C[tr], mu[tr], sel_bcd)
                    acc["NNLS-Weighted"].append(_eval_weighted(C_te, mu_te, sel_bcd, wn))
                    w_hist["NNLS-Weighted"].append(wn)

                out_sp = {}
                for m in m_list:
                    d_sum = _summarize_fold_rows(
                        acc[m], [0.0] * len(folds),
                        weights_list=w_hist.get(m), fold_sizes=f_sizes,
                    )
                    if m in sel_hist:
                        d_sum["selected_lines"] = sel_hist[m]
                    out_sp[m] = d_sum
                out_sp["fold_sizes"] = f_sizes
                res_split[sp_name] = out_sp
            res_g[f"k={k}"] = res_split
        return res_g

    folds_all = _build_folds(sub)
    folds_ex = _build_folds(sub_ex)
    print(f"  LeaveWindSector fold sizes (all={S_all}): {folds_all['LeaveWindSector_4fold'][1]}", flush=True)

    out: Dict = {
        "n_rows_complete": S_all,
        "n_rows_excess_gt20": S_ex,
        "wind_sector_sizes_all": folds_all["LeaveWindSector_4fold"][1],
        "wind_sector_sizes_ex": folds_ex["LeaveWindSector_4fold"][1],
        "total": {},
        "excess": {},
        "co2_balance_ratio": {},
    }

    for gas in ["CO2", "NH3", "CH4"]:
        C_tot = sub[[f"{gas}_{l}" for l in lines]].values.astype(np.float32)
        mu_tot = C_tot.mean(axis=1, dtype=np.float64)
        out["total"][gas] = _eval_target(C_tot, mu_tot, folds_all, gas)

        C_in_ex = sub_ex[[f"{gas}_{l}" for l in lines]].values.astype(np.float64)
        C_out_ex = sub_ex[[f"{gas}_{o}" for o in outs]].mean(axis=1).values.astype(np.float64)[:, None]
        C_ex = (C_in_ex - C_out_ex).astype(np.float32)
        mu_ex = C_ex.mean(axis=1, dtype=np.float64)
        out["excess"][gas] = _eval_target(C_ex, mu_ex, folds_ex, gas)

        rw_t = out["total"][gas]["k=3"]["LeaveWindSector_4fold"]
        rw_e = out["excess"][gas]["k=3"]["LeaveWindSector_4fold"]
        print(
            f"  {gas} k=3 (WindSector): Total Direct-BCD={rw_t['Direct-BCD-MS']['rel_mae_mean']:.2f}% (hr={rw_t['Direct-BCD-MS']['hour_weighted_rel_mae']:.2f}%) | "
            f"Excess Direct-BCD={rw_e['Direct-BCD-MS']['rel_mae_mean']:.2f}% vs AllSub={rw_e['All-Subsets-Mean']['rel_mae_mean']:.2f}%",
            flush=True,
        )

    # CO2-balance emission ratios: Delta NH3 / Delta CO2 and Delta CH4 / Delta CO2
    d_co2 = sub_ex[[f"CO2_{l}" for l in lines]].values.astype(np.float64) - sub_ex[[f"CO2_{o}" for o in outs]].mean(axis=1).values[:, None]
    d_nh3 = sub_ex[[f"NH3_{l}" for l in lines]].values.astype(np.float64) - sub_ex[[f"NH3_{o}" for o in outs]].mean(axis=1).values[:, None]
    d_ch4 = sub_ex[[f"CH4_{l}" for l in lines]].values.astype(np.float64) - sub_ex[[f"CH4_{o}" for o in outs]].mean(axis=1).values[:, None]
    mu_co2 = d_co2.mean(axis=1)
    mu_nh3 = d_nh3.mean(axis=1)
    mu_ch4 = d_ch4.mean(axis=1)
    true_r_nh3 = mu_nh3 / mu_co2
    true_r_ch4 = mu_ch4 / mu_co2

    for k in [2, 3, 4]:
        all_subs = list(itertools.combinations(range(6), k))
        out["co2_balance_ratio"][f"k={k}"] = {}
        for sp_name, (folds, f_sizes) in folds_ex.items():
            methods_cb = ["Exact-Joint-MS", "Direct-BCD-Joint-MS", "Greedy-Joint-MS", "All-Subsets-Mean"]
            res_cb = {m: {"NH3_CO2": [], "CH4_CO2": []} for m in methods_cb}
            sel_cb = {m: [] for m in ("Exact-Joint-MS", "Direct-BCD-Joint-MS", "Greedy-Joint-MS")}

            for tr, te in folds:
                Mc, tc = prepare_objective(d_co2[tr].astype(np.float32), mu_co2[tr], "rel")
                Mn, tn = prepare_objective(d_nh3[tr].astype(np.float32), mu_nh3[tr], "rel")
                Mm, tm = prepare_objective(d_ch4[tr].astype(np.float32), mu_ch4[tr], "rel")
                M_j = np.vstack([Mc, Mn, Mm])
                t_j = np.concatenate([tc, tn, tm])

                def _ratio_err(idx_arr: np.ndarray, te_i: np.ndarray) -> Tuple[float, float]:
                    est_co2 = d_co2[te_i][:, idx_arr].mean(axis=1)
                    est_nh3 = d_nh3[te_i][:, idx_arr].mean(axis=1)
                    est_ch4 = d_ch4[te_i][:, idx_arr].mean(axis=1)
                    denom = np.where(np.abs(est_co2) < 1.0, 1.0, est_co2)
                    e_nh3 = float(np.mean(np.abs(est_nh3 / denom - true_r_nh3[te_i]) / np.maximum(np.abs(true_r_nh3[te_i]), 1e-12)) * 100.0)
                    e_ch4 = float(np.mean(np.abs(est_ch4 / denom - true_r_ch4[te_i]) / np.maximum(np.abs(true_r_ch4[te_i]), 1e-12)) * 100.0)
                    return e_nh3, e_ch4

                best_j = np.array(
                    min(all_subs, key=lambda comb: float(np.abs(M_j[:, comb].mean(axis=1) - t_j).mean())),
                    dtype=np.int32,
                )
                sel_bcd_j = _direct_bcd_discrete(M_j, t_j, k)
                # Greedy joint
                sel_gr_j: List[int] = []
                for step in range(k):
                    cands = [c for c in range(6) if c not in sel_gr_j]
                    best_c = min(cands, key=lambda c: float(np.abs(M_j[:, sel_gr_j + [c]].mean(axis=1) - t_j).mean()))
                    sel_gr_j.append(best_c)
                sel_gr_arr = np.array(sel_gr_j, dtype=np.int32)

                for m_n, s_arr in [("Exact-Joint-MS", best_j), ("Direct-BCD-Joint-MS", sel_bcd_j), ("Greedy-Joint-MS", sel_gr_arr)]:
                    e1, e2 = _ratio_err(s_arr, te)
                    res_cb[m_n]["NH3_CO2"].append(e1)
                    res_cb[m_n]["CH4_CO2"].append(e2)
                    sel_cb[m_n].append([lines[i] for i in s_arr])

                all_e1, all_e2 = zip(*[_ratio_err(np.array(comb), te) for comb in all_subs])
                res_cb["All-Subsets-Mean"]["NH3_CO2"].append(float(np.mean(all_e1)))
                res_cb["All-Subsets-Mean"]["CH4_CO2"].append(float(np.mean(all_e2)))

            out["co2_balance_ratio"][f"k={k}"][sp_name] = {}
            w_sz = np.array(f_sizes, dtype=np.float64)
            for m_n in methods_cb:
                a1 = np.array(res_cb[m_n]["NH3_CO2"], dtype=np.float64)
                a2 = np.array(res_cb[m_n]["CH4_CO2"], dtype=np.float64)
                d_cb = {
                    "nh3_co2_rel_mean": float(a1.mean()),
                    "nh3_co2_rel_std": float(a1.std(ddof=1)),
                    "nh3_co2_hr_mean": float(np.sum(a1 * w_sz) / np.sum(w_sz)),
                    "ch4_co2_rel_mean": float(a2.mean()),
                    "ch4_co2_rel_std": float(a2.std(ddof=1)),
                    "ch4_co2_hr_mean": float(np.sum(a2 * w_sz) / np.sum(w_sz)),
                }
                if m_n in sel_cb:
                    d_cb["selected_lines"] = sel_cb[m_n]
                out["co2_balance_ratio"][f"k={k}"][sp_name][m_n] = d_cb
        cb_w = out["co2_balance_ratio"][f"k={k}"]["LeaveWindSector_4fold"]
        print(
            f"  CO2-Balance Ratio k={k} (WindSector): Joint-BCD NH3/CO2={cb_w['Direct-BCD-Joint-MS']['nh3_co2_rel_mean']:.2f}% (AllSub={cb_w['All-Subsets-Mean']['nh3_co2_rel_mean']:.2f}%), CH4/CO2={cb_w['Direct-BCD-Joint-MS']['ch4_co2_rel_mean']:.2f}%",
            flush=True,
        )
    return out


def _check_no_nan_inf(obj, path: str = "") -> List[str]:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yi-dir", default="data/external/yi2026/4.Concentration")
    parser.add_argument(
        "--dummerstorf-csv",
        "--willink-csv",
        dest="dummerstorf_csv",
        default="data/external/willink2020/Final_Longterm_Dataset_with_CH4_Dummerstorf.csv",
        help="Path to Janke et al. (2020a) Dummerstorf 6-line CSV (alias --willink-csv supported).",
    )
    parser.add_argument("--out", default="results/v2/pilot_experimental.json")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0 = time.perf_counter()
    res = {
        "yi2026_windtunnel_gas": run_yi2026(args.yi_dir),
        "janke2020a_dummerstorf": run_janke2020a(args.dummerstorf_csv),
    }
    bad = _check_no_nan_inf(res, "pilot_experimental")
    assert not bad, f"NaN/Inf detected: {bad[:10]}"
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nEXPERIMENTAL_DONE in {time.perf_counter()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
