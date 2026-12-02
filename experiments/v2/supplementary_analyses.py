"""Supplementary Stage-5/6 analyses for COMPAG v2.1.1:
1. Exact split-inclusion scenario weights reconciling per-scenario & split means.
2. Zero-CFD cross-geometry normalized coordinate transfer (LW2/3/4 pairwise),
   staggered heuristic baseline, manifold tubing routing lengths, & truss-offset sweep.
3. BeLuVa CFD velocity & roof_near stratification + speed-weighted volume-mean divergence.
4. Yi (2026) Uniform plane-selection anomaly diagnostics.
5. Dummerstorf (Janke et al. 2020a) non-degenerate disjoint-line prediction, Delta-CO2
   cutoff sensitivity, cross-gas transfer, and complete 4-comparator CO2-balance ratios.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from gbm.geometry import compute_metrics, extract_domain, load_beluva_lw  # noqa: E402
from gbm.methods import prepare_objective, run_method  # noqa: E402
from gbm.splits import make_beluva_splits  # noqa: E402


def _check_no_nan_inf(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_no_nan_inf(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_no_nan_inf(v, f"{path}[{i}]"))
    elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        bad.append(f"{path}={obj}")
    return bad


def _snap_unique(target_pts: np.ndarray, query_pts: np.ndarray) -> np.ndarray:
    tree = cKDTree(target_pts)
    used = set()
    sel: List[int] = []
    k_q = min(64, len(target_pts))
    for q in query_pts:
        _, idxs = tree.query(q, k=k_q)
        chosen = -1
        for idx in np.atleast_1d(idxs):
            ii = int(idx)
            if ii not in used:
                used.add(ii)
                chosen = ii
                break
        if chosen < 0:
            # Exhaustive distance fallback if k_q candidates all collided
            dists = np.linalg.norm(target_pts - q[None, :], axis=1)
            for ii in np.argsort(dists):
                if int(ii) not in used:
                    used.add(int(ii))
                    chosen = int(ii)
                    break
        sel.append(chosen)
    return np.asarray(sel, dtype=np.int32)


def _norm_barn_coords(coords: np.ndarray) -> np.ndarray:
    """Normalise (X, Y, Z) onto [0, 1]^3 for aspect-ratio transfer between barns."""
    lo = coords.min(axis=0).astype(np.float64)
    hi = coords.max(axis=0).astype(np.float64)
    return (coords.astype(np.float64) - lo[None, :]) / np.maximum(hi - lo, 1e-6)[None, :]


def _tubing_lengths_m(pts: np.ndarray, x_ridge: float = 0.0, manifold_y: float = 4.0, z_mid: float = 0.0) -> Tuple[float, float]:
    """Return (star_manhattan_m, mst_euclidean_m) for overhead sensor drop routing."""
    if len(pts) == 0:
        return 0.0, 0.0
    manifold = np.array([x_ridge, manifold_y, z_mid], dtype=np.float64)
    star = float(np.sum(np.abs(pts.astype(np.float64) - manifold[None, :])))
    if len(pts) == 1:
        return star, 0.0
    dist_mat = squareform(pdist(pts.astype(np.float64), metric="euclidean"))
    mst = minimum_spanning_tree(dist_mat)
    return star, float(mst.sum())


def compute_beluva_split_weights(manifest_path: str, beluva_json_path: str) -> Dict[str, Any]:
    """Derive exact per-scenario weights matching archived split-averaged BeLuVa means."""
    with open(manifest_path) as f:
        valid = json.load(f)["valid"]
    with open(beluva_json_path) as f:
        beluva = json.load(f)

    out: Dict[str, Any] = {}
    max_global_diff = 0.0
    for lw in (2, 3, 4):
        lw_rows = sorted([r for r in valid if int(r["lw"]) == lw], key=lambda r: r["key"])
        regimes = [r["regime"] for r in lw_rows]
        angles = [r["angle"] for r in lw_rows]
        splits = make_beluva_splits(regimes, angles, n_random=20, seed=42)
        S = len(lw_rows)
        out[f"LW{lw}"] = {}
        for sp_name, sp_list in splits.items():
            w = np.zeros(S, dtype=np.float64)
            F = float(len(sp_list))
            for _, te_idx in sp_list:
                w[te_idx] += 1.0 / (F * float(len(te_idx)))
            obs = np.where(w > 0.0)[0]
            max_diff = 0.0
            for cond in ("3D CO2", "2D CO2", "3D NH3", "2D NH3"):
                for kk in ("k=5", "k=10", "k=20"):
                    cell = beluva[cond][kk][f"LW{lw}"][sp_name]
                    for m, rec in cell.items():
                        if not isinstance(rec, dict) or "per_scenario_rel_mae" not in rec:
                            continue
                        per_sc = np.asarray(rec["per_scenario_rel_mae"], dtype=np.float64)
                        weighted_sc = float(np.sum(w[obs] * per_sc[obs]))
                        diff = abs(weighted_sc - float(rec["rel_mae_mean"]))
                        if diff > max_diff:
                            max_diff = diff
            max_global_diff = max(max_global_diff, max_diff)
            assert max_diff < 1e-8, f"Split weight parity failed at LW{lw} {sp_name}: diff={max_diff}"
            out[f"LW{lw}"][sp_name] = {
                "n_total": S,
                "n_observed": int(len(obs)),
                "weights": [float(x) for x in w],
                "obs_indices": [int(x) for x in obs],
                "max_parity_abs_diff": float(max_diff),
            }
    print(f"  [Weights] Verified exact split-weight parity across all 36 cells & 3 protocols: max_diff={max_global_diff:.3e}")
    return out


def compute_cross_geometry_and_tubing(ensembles: Dict[int, Any]) -> Dict[str, Any]:
    """Validate zero-CFD cross-barn normalised transfer, staggered rule, tubing lengths, & truss-offset sensitivity."""
    print("  [Cross-Geometry] Extracting domain arrays & evaluating zero-shot transfers...")
    cache_dom: Dict[Tuple[int, str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_dom(lw: int, gas: str, zone: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (lw, gas, zone)
        if key not in cache_dom:
            if zone == "overhead_truss_alley":
                C_tr, mu_tr, c_tr = _get_dom(lw, gas, "overhead_truss")
                keep = ~((np.abs(c_tr[:, 0]) <= 3.5) & (c_tr[:, 1] < 4.0))
                cache_dom[key] = (C_tr[:, keep], mu_tr, c_tr[keep])
            else:
                cache_dom[key] = extract_domain(ensembles[lw], gas=gas, dim="3D", zone=zone)
        return cache_dom[key]

    def _fit_joint_sv(lw: int, zone: str, k: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        C_c, mu_c, coords = _get_dom(lw, "CO2", zone)
        C_n, mu_n, _ = _get_dom(lw, "NH3", zone)
        M_c, _ = prepare_objective(C_c, mu_c, "rel")
        M_n, _ = prepare_objective(C_n, mu_n, "rel")
        M_stack = np.vstack([M_c, M_n])
        ones_mu = np.ones(len(M_stack), dtype=np.float64)
        sel, _ = run_method("GBM-SV-MS", M_stack, ones_mu, coords, k=k, dim="3D", lw=lw, seed=seed)
        return sel, coords

    pairwise_k10: Dict[str, Dict[str, Dict[str, float]]] = {}
    for zone in ("full", "overhead", "overhead_truss", "overhead_truss_alley"):
        pairwise_k10[zone] = {}
        # Pre-fit 5 seeds per source LW for CO2, NH3, Joint
        fits: Dict[Tuple[int, str], List[Tuple[np.ndarray, np.ndarray]]] = {}
        for lw_s in (2, 3, 4):
            for sp_tag in ("CO2", "NH3"):
                C_s, mu_s, coords_s = _get_dom(lw_s, sp_tag, zone)
                fits[(lw_s, sp_tag)] = [
                    (run_method("GBM-SV-MS", C_s, mu_s, coords_s, k=10, dim="3D", lw=lw_s, seed=sd)[0], coords_s)
                    for sd in range(5)
                ]
            fits[(lw_s, "Joint")] = [_fit_joint_sv(lw_s, zone, k=10, seed=sd) for sd in range(5)]

        for lw_t in (2, 3, 4):
            C_t_c, mu_t_c, coords_t = _get_dom(lw_t, "CO2", zone)
            C_t_n, mu_t_n, _ = _get_dom(lw_t, "NH3", zone)
            norm_t = _norm_barn_coords(coords_t)

            # Baselines on target LW (no target concentration data used by geometry!)
            sel_u, _ = run_method("Uniform", C_t_c, mu_t_c, coords_t, k=10, dim="3D", lw=lw_t, seed=0)
            km_vals_c, km_vals_n = [], []
            for sd in range(5):
                sel_km, _ = run_method("Centroidal-KM", C_t_c, mu_t_c, coords_t, k=10, dim="3D", lw=lw_t, seed=sd)
                km_vals_c.append(compute_metrics(C_t_c, mu_t_c, sel_km, gas="CO2")["rel_mae_pct"])
                km_vals_n.append(compute_metrics(C_t_n, mu_t_n, sel_km, gas="NH3")["rel_mae_pct"])

            # Deterministic staggered lateral/height rule along Z bays
            z_lo, z_hi = float(coords_t[:, 2].min()), float(coords_t[:, 2].max())
            z_grid = np.linspace(z_lo + 5.7, z_hi - 5.7, 10)
            x_alt = np.array([(-10.0 if i % 2 == 0 else 10.0) for i in range(10)], dtype=np.float32)
            y_alt = np.array([3.2 + (i % 3) * 1.0 for i in range(10)], dtype=np.float32)
            sel_stag = _snap_unique(coords_t, np.column_stack([x_alt, y_alt, z_grid]))

            # Evaluate 10-split within-domain GBM-SV-MS oracle reference
            splits_t = make_beluva_splits(ensembles[lw_t].regimes, ensembles[lw_t].angles, n_random=10, seed=42)["Stratified_80_20"]
            same_c, same_n = [], []
            for sp_i, (tr_i, te_i) in enumerate(splits_t):
                s_c, _ = run_method("GBM-SV-MS", C_t_c[tr_i], mu_t_c[tr_i], coords_t, k=10, dim="3D", lw=lw_t, seed=sp_i)
                s_n, _ = run_method("GBM-SV-MS", C_t_n[tr_i], mu_t_n[tr_i], coords_t, k=10, dim="3D", lw=lw_t, seed=sp_i)
                same_c.append(compute_metrics(C_t_c[te_i], mu_t_c[te_i], s_c, gas="CO2")["rel_mae_pct"])
                same_n.append(compute_metrics(C_t_n[te_i], mu_t_n[te_i], s_n, gas="NH3")["rel_mae_pct"])

            tgt_entry: Dict[str, Any] = {
                "Uniform_CO2": compute_metrics(C_t_c, mu_t_c, sel_u, gas="CO2")["rel_mae_pct"],
                "Uniform_NH3": compute_metrics(C_t_n, mu_t_n, sel_u, gas="NH3")["rel_mae_pct"],
                "Centroidal_KM_CO2": float(np.mean(km_vals_c)),
                "Centroidal_KM_NH3": float(np.mean(km_vals_n)),
                "Staggered_Rule_CO2": compute_metrics(C_t_c, mu_t_c, sel_stag, gas="CO2")["rel_mae_pct"],
                "Staggered_Rule_NH3": compute_metrics(C_t_n, mu_t_n, sel_stag, gas="NH3")["rel_mae_pct"],
                "SameDomain_CV_CO2": float(np.mean(same_c)),
                "SameDomain_CV_NH3": float(np.mean(same_n)),
                "from_source": {},
            }

            for lw_s in (2, 3, 4):
                if lw_s == lw_t:
                    continue
                c_errs, n_errs, jc_errs, jn_errs, j_ratio_errs = [], [], [], [], []
                for sd in range(5):
                    sel_sc, coords_sc = fits[(lw_s, "CO2")][sd]
                    idx_tc = _snap_unique(norm_t, _norm_barn_coords(coords_sc)[sel_sc])
                    c_errs.append(compute_metrics(C_t_c, mu_t_c, idx_tc, gas="CO2")["rel_mae_pct"])

                    sel_sn, coords_sn = fits[(lw_s, "NH3")][sd]
                    idx_tn = _snap_unique(norm_t, _norm_barn_coords(coords_sn)[sel_sn])
                    n_errs.append(compute_metrics(C_t_n, mu_t_n, idx_tn, gas="NH3")["rel_mae_pct"])

                    sel_sj, coords_sj = fits[(lw_s, "Joint")][sd]
                    idx_tj = _snap_unique(norm_t, _norm_barn_coords(coords_sj)[sel_sj])
                    jc_errs.append(compute_metrics(C_t_c, mu_t_c, idx_tj, gas="CO2")["rel_mae_pct"])
                    jn_errs.append(compute_metrics(C_t_n, mu_t_n, idx_tj, gas="NH3")["rel_mae_pct"])
                    r_pred = C_t_n[:, idx_tj].mean(axis=1, dtype=np.float64) / np.maximum(
                        C_t_c[:, idx_tj].mean(axis=1, dtype=np.float64), 1e-30
                    )
                    r_true = mu_t_n / np.maximum(mu_t_c, 1e-30)
                    j_ratio_errs.append(float(np.mean(np.abs(r_pred - r_true) / np.maximum(r_true, 1e-30)) * 100.0))

                tgt_entry["from_source"][f"LW{lw_s}"] = {
                    "CO2": float(np.mean(c_errs)),
                    "NH3": float(np.mean(n_errs)),
                    "Joint_CO2": float(np.mean(jc_errs)),
                    "Joint_NH3": float(np.mean(jn_errs)),
                    "Joint_ratio": float(np.mean(j_ratio_errs)),
                }
            pairwise_k10[zone][f"to_LW{lw_t}"] = tgt_entry

    # Summary averages across the 6 unseen cross-geometry pairs per zone
    summary_k10: Dict[str, Dict[str, float]] = {}
    for zone, per_t in pairwise_k10.items():
        all_c = [v["CO2"] for t in per_t.values() for v in t["from_source"].values()]
        all_n = [v["NH3"] for t in per_t.values() for v in t["from_source"].values()]
        all_jc = [v["Joint_CO2"] for t in per_t.values() for v in t["from_source"].values()]
        all_jn = [v["Joint_NH3"] for t in per_t.values() for v in t["from_source"].values()]
        all_jr = [v["Joint_ratio"] for t in per_t.values() for v in t["from_source"].values()]
        u_c = [t["Uniform_CO2"] for t in per_t.values()]
        u_n = [t["Uniform_NH3"] for t in per_t.values()]
        km_c = [t["Centroidal_KM_CO2"] for t in per_t.values()]
        km_n = [t["Centroidal_KM_NH3"] for t in per_t.values()]
        st_c = [t["Staggered_Rule_CO2"] for t in per_t.values()]
        st_n = [t["Staggered_Rule_NH3"] for t in per_t.values()]
        sm_c = [t["SameDomain_CV_CO2"] for t in per_t.values()]
        sm_n = [t["SameDomain_CV_NH3"] for t in per_t.values()]
        summary_k10[zone] = {
            "transfer_6pair_CO2": float(np.mean(all_c)),
            "transfer_6pair_NH3": float(np.mean(all_n)),
            "transfer_6pair_Joint_CO2": float(np.mean(all_jc)),
            "transfer_6pair_Joint_NH3": float(np.mean(all_jn)),
            "transfer_6pair_Joint_ratio": float(np.mean(all_jr)),
            "Staggered_Rule_CO2": float(np.mean(st_c)),
            "Staggered_Rule_NH3": float(np.mean(st_n)),
            "Centroidal_KM_CO2": float(np.mean(km_c)),
            "Centroidal_KM_NH3": float(np.mean(km_n)),
            "Uniform_CO2": float(np.mean(u_c)),
            "Uniform_NH3": float(np.mean(u_n)),
            "SameDomain_CV_CO2": float(np.mean(sm_c)),
            "SameDomain_CV_NH3": float(np.mean(sm_n)),
        }
        print(
            f"  [Cross-Geom {zone:21s} k=10] Transfer={summary_k10[zone]['transfer_6pair_CO2']:.2f}%/{summary_k10[zone]['transfer_6pair_NH3']:.2f}% "
            f"(Joint={summary_k10[zone]['transfer_6pair_Joint_CO2']:.2f}%/{summary_k10[zone]['transfer_6pair_Joint_NH3']:.2f}%) | "
            f"StagRule={summary_k10[zone]['Staggered_Rule_CO2']:.2f}%/{summary_k10[zone]['Staggered_Rule_NH3']:.2f}% | "
            f"CentKM={summary_k10[zone]['Centroidal_KM_CO2']:.2f}%/{summary_k10[zone]['Centroidal_KM_NH3']:.2f}% | "
            f"Uniform={summary_k10[zone]['Uniform_CO2']:.2f}%/{summary_k10[zone]['Uniform_NH3']:.2f}%"
        )

    # Tubing length & budget scaling on overhead_truss / overhead_truss_alley
    tubing: Dict[str, Any] = {}
    for zone in ("overhead_truss", "overhead_truss_alley"):
        tubing[zone] = {}
        for lw in (2, 3, 4):
            C_c, mu_c, coords = _get_dom(lw, "CO2", zone)
            tubing[zone][f"LW{lw}"] = {}
            for k in (5, 10, 20):
                stars, msts = [], []
                for sd in range(5):
                    sel, _ = run_method("GBM-SV-MS", C_c, mu_c, coords, k=k, dim="3D", lw=lw, seed=sd)
                    st_m, ms_m = _tubing_lengths_m(coords[sel], x_ridge=0.0, manifold_y=4.0, z_mid=0.0)
                    stars.append(st_m)
                    msts.append(ms_m)
                tubing[zone][f"LW{lw}"][f"k={k}"] = {
                    "star_manhattan_m": float(np.mean(stars)),
                    "mst_euclidean_m": float(np.mean(msts)),
                    "per_inlet_mean_m": float(np.mean(stars) / k),
                }

    # Truss-bay axial offset sensitivity on LW4 (k=10, 10 splits)
    ens4 = ensembles[4]
    truss_offset_sens: Dict[str, Dict[str, float]] = {}
    splits4 = make_beluva_splits(ens4.regimes, ens4.angles, n_random=10, seed=42)["Stratified_80_20"]
    X3, Y3, Z3 = np.meshgrid(ens4.xs, ens4.ys, ens4.zs, indexing="ij")
    roof_3d = ens4.roof_y_x[:, None, None]
    z_min4, z_max4 = float(ens4.zs.min()), float(ens4.zs.max())
    for delta in (0.0, 1.425, 2.85):
        z_bays = np.arange(z_min4 + 2.85 + delta, z_max4 - 0.5, 5.7, dtype=np.float32)
        near_tr = np.min(np.abs(ens4.zs[:, None] - z_bays[None, :]), axis=1) <= 0.55
        feas = ens4.inside_roof & (Y3 >= 3.0) & (Y3 <= roof_3d - 0.35) & near_tr[None, None, :]
        coords_d = np.column_stack([X3[feas], Y3[feas], Z3[feas]]).astype(np.float32)
        res_d: Dict[str, float] = {"n_candidates": int(len(coords_d))}
        for gas in ("CO2", "NH3"):
            field = ens4.co2 if gas == "CO2" else ens4.nh3
            mu_all = field[:, ens4.inside_roof].mean(axis=1, dtype=np.float64)
            C_d = field[:, feas].astype(np.float32)
            errs = []
            for sp_i, (tr_i, te_i) in enumerate(splits4):
                sel, _ = run_method("GBM-SV-MS", C_d[tr_i], mu_all[tr_i], coords_d, k=10, dim="3D", lw=4, seed=sp_i)
                errs.append(compute_metrics(C_d[te_i], mu_all[te_i], sel, gas=gas)["rel_mae_pct"])
            res_d[gas] = float(np.mean(errs))
        truss_offset_sens[f"offset_{delta:.3f}m"] = res_d
    print("  [Truss-Offset LW4 k=10]:", truss_offset_sens)

    return {
        "pairwise_k10": pairwise_k10,
        "summary_k10": summary_k10,
        "tubing_lengths_m": tubing,
        "truss_offset_sensitivity_lw4_k10": truss_offset_sens,
    }


def compute_beluva_velocity_and_flux(ensembles: Dict[int, Any], npz_dir: str) -> Dict[str, Any]:
    """Quantify vel_mag in functional zones & interior volume-mean vs speed-weighted divergence across 242 scenarios."""
    by_lw: Dict[str, Any] = {}
    all_vw_c2, all_vw_n3, all_vw_rat = [], [], []
    all_v_full, all_v_ov, all_v_rn, all_v_ap, all_v_ea = [], [], [], [], []
    all_rn_c2, all_rn_n3 = [], []

    for lw in (2, 3, 4):
        ens = ensembles[lw]
        m_in = ens.inside_roof
        X3 = ens.xs[:, None, None]
        Y3 = ens.ys[None, :, None]
        RY3 = ens.roof_y_x[:, None, None]
        m_ov = m_in & (Y3 >= 3.0) & (Y3 <= RY3 - 0.35)
        m_rn = m_in & (Y3 >= 3.0) & (Y3 >= RY3 - 1.50) & (Y3 <= RY3 - 0.25)
        m_ap = m_rn & (np.abs(X3) <= 6.0)
        m_ea = m_rn & (np.abs(X3) >= 12.0)

        vf, vo, vr, va, ve, rc2, rn3, dwc, dwn, dwr = ([] for _ in range(10))
        for kname in ens.keys:
            d = np.load(os.path.join(npz_dir, f"{kname}.npz"))
            vm = d["vel_mag"].astype(np.float64)
            c2 = d["co2"].astype(np.float64)
            n3 = d["nh3"].astype(np.float64)

            vf.append(float(vm[m_in].mean()))
            vo.append(float(vm[m_ov].mean()))
            vr.append(float(vm[m_rn].mean()))
            va.append(float(vm[m_ap].mean()))
            ve.append(float(vm[m_ea].mean()))

            mu_c2 = float(c2[m_in].mean())
            mu_n3 = float(n3[m_in].mean())
            rc2.append(float(c2[m_rn].mean() / max(mu_c2, 1e-30)))
            rn3.append(float(n3[m_rn].mean() / max(mu_n3, 1e-30)))

            w_in = vm[m_in]
            vw_c2 = float(np.sum(w_in * c2[m_in]) / np.maximum(np.sum(w_in), 1e-30))
            vw_n3 = float(np.sum(w_in * n3[m_in]) / np.maximum(np.sum(w_in), 1e-30))
            dwc.append(abs(mu_c2 - vw_c2) / max(vw_c2, 1e-30) * 100.0)
            dwn.append(abs(mu_n3 - vw_n3) / max(vw_n3, 1e-30) * 100.0)
            r_vol = mu_n3 / max(mu_c2, 1e-30)
            r_vw = vw_n3 / max(vw_c2, 1e-30)
            dwr.append(abs(r_vol - r_vw) / max(r_vw, 1e-30) * 100.0)

        all_v_full.extend(vf); all_v_ov.extend(vo); all_v_rn.extend(vr); all_v_ap.extend(va); all_v_ea.extend(ve)
        all_rn_c2.extend(rc2); all_rn_n3.extend(rn3)
        all_vw_c2.extend(dwc); all_vw_n3.extend(dwn); all_vw_rat.extend(dwr)
        by_lw[f"LW{lw}"] = {
            "n_scenarios": len(ens.keys),
            "vel_mag_mean_mps": {"full": float(np.mean(vf)), "overhead": float(np.mean(vo)), "roof_near": float(np.mean(vr)), "roof_near_apex": float(np.mean(va)), "roof_near_eave": float(np.mean(ve))},
            "roof_near_over_full_conc_ratio": {"CO2": float(np.mean(rc2)), "NH3": float(np.mean(rn3))},
            "vol_vs_speed_weighted_interior_rel_diff_pct": {"CO2_mean": float(np.mean(dwc)), "NH3_mean": float(np.mean(dwn)), "ratio_mean": float(np.mean(dwr))},
        }

    overall = {
        "n_scenarios": len(all_v_full),
        "note": "Archived BeLuVa NPZs store scalar speed magnitude vel_mag without signed normal velocity components; speed-weighted interior mean provides an interior advection sensitivity proxy.",
        "vel_mag_mean_mps": {"full": float(np.mean(all_v_full)), "overhead": float(np.mean(all_v_ov)), "roof_near": float(np.mean(all_v_rn)), "roof_near_apex": float(np.mean(all_v_ap)), "roof_near_eave": float(np.mean(all_v_ea))},
        "roof_near_over_full_conc_ratio": {"CO2": float(np.mean(all_rn_c2)), "NH3": float(np.mean(all_rn_n3))},
        "vol_vs_speed_weighted_interior_rel_diff_pct": {
            "CO2_mean": float(np.mean(all_vw_c2)), "CO2_p95": float(np.percentile(all_vw_c2, 95)),
            "NH3_mean": float(np.mean(all_vw_n3)), "NH3_p95": float(np.percentile(all_vw_n3, 95)),
            "ratio_mean": float(np.mean(all_vw_rat)), "ratio_p95": float(np.percentile(all_vw_rat, 95)),
        },
    }
    print(f"  [Vel/Flux 242sc] |v| ov={overall['vel_mag_mean_mps']['overhead']:.3f} vs roof_near={overall['vel_mag_mean_mps']['roof_near']:.3f} m/s; "
          f"roof_near/full CO2={overall['roof_near_over_full_conc_ratio']['CO2']:.3f}, NH3={overall['roof_near_over_full_conc_ratio']['NH3']:.3f}; "
          f"vol vs |v|-wgt ratio diff={overall['vol_vs_speed_weighted_interior_rel_diff_pct']['ratio_mean']:.2f}%")
    return {"overall": overall, "by_lw": by_lw}


def compute_yi_uniform_diagnostics(yi_dir: str) -> Dict[str, Any]:
    """Explain the 95.77% Uniform error anomaly in Yi et al. (2026) via plane geometry & density."""
    cases = [f"Case{c}" for c in range(1, 7)]
    planes = ["Plane2", "Plane3", "Plane4"]

    def _load(pl_list: List[str]):
        frames = []
        coords_ref = None
        src_plane = None
        for c in cases:
            dfs = []
            tags = []
            for p in pl_list:
                dfp = pd.read_csv(f"{yi_dir}/Concentration_{c}_{p}/Concentration_{c}{p}_TimeAveraged.csv")
                dfs.append(dfp)
                tags.extend([p] * len(dfp))
            cat = pd.concat(dfs, ignore_index=True)
            xyz = cat[["X [mm]", "Y [mm]", "Z [mm]"]].values.astype(np.float32) / 1000.0
            if len(pl_list) == 1:
                varying = [ax for ax in range(3) if np.ptp(xyz[:, ax]) > 1e-6]
                coords = xyz[:, varying]
            else:
                coords = xyz
            if coords_ref is None:
                coords_ref = coords
                src_plane = tags
            frames.append(cat["C [ppm]"].values.astype(np.float32))
        C = np.stack(frames, axis=0)
        return C, C.mean(axis=1, dtype=np.float64), coords_ref, src_plane

    C3, mu3, coords3, pl_tags3 = _load(planes)
    per_plane_c1 = {}
    for p in planes:
        m = np.array([t == p for t in pl_tags3])
        pts = coords3[m]
        per_plane_c1[p] = {
            "n_points": int(m.sum()),
            "x_range_m": [float(pts[:, 0].min()), float(pts[:, 0].max())],
            "y_range_m": [float(pts[:, 1].min()), float(pts[:, 1].max())],
            "z_range_m": [float(pts[:, 2].min()), float(pts[:, 2].max())],
            "mean_C_ppm_6case": float(C3[:, m].mean()),
        }

    uniform_diag: Dict[str, Any] = {}
    for dom, pl_list, dim_t, lw_t in [
        ("3D_all_planes", planes, "3D", 2),
        ("2D_Plane2", ["Plane2"], "2D", 4),
        ("2D_Plane3", ["Plane3"], "2D", 4),
    ]:
        C, mu, coords, tags = _load(pl_list)
        uniform_diag[dom] = {}
        for k in (5, 10, 20):
            sel_u, _ = run_method("Uniform", C[:1], mu[:1], coords, k=k, dim=dim_t, lw=lw_t, seed=0)
            m_res = compute_metrics(C, mu, sel_u, gas="other")
            counts = {p: int(sum(tags[i] == p for i in sel_u)) for p in set(tags)}
            uniform_diag[dom][f"k={k}"] = {
                "all_6case_rel_mae_pct": m_res["rel_mae_pct"],
                "plane_selection_counts": counts,
                "selected_y_abs_max_m": float(np.max(np.abs(coords[sel_u, 1]))) if coords.shape[1] == 3 else float(np.max(np.abs(coords[sel_u, 0]))),
            }
    return {"per_plane": per_plane_c1, "uniform_selection": uniform_diag}


def compute_dummerstorf_extended(csv_path: str) -> Dict[str, Any]:
    """Compute cutoff stratification, non-degenerate disjoint-line extrapolation, cross-gas, & full 4-method ratios."""
    df = pd.read_csv(csv_path, na_values=[-9999, -9999.0, "-9999", "NA", "NaN", ""], low_memory=False)
    lines = ["w-in", "s-in", "m-in", "n-in", "e-in", "m-in-up"]
    outs = ["w-out", "s-out", "n-out", "e-out"]
    for c in df.columns:
        if c not in ("Date", "Time"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df.loc[df[c] <= -9000, c] = np.nan
    all_cols = [f"{g}_{l}" for g in ["CO2", "NH3", "CH4"] for l in lines] + [f"{g}_{o}" for g in ["CO2", "NH3", "CH4"] for o in outs] + ["Wind_dir", "Wind_speed", "TEMP"]
    sub = df.loc[df[all_cols].notna().all(axis=1)].reset_index(drop=True)

    d_co2_all = sub[[f"CO2_{l}" for l in lines]].values.astype(np.float64) - sub[[f"CO2_{o}" for o in outs]].mean(axis=1).values[:, None]
    d_nh3_all = sub[[f"NH3_{l}" for l in lines]].values.astype(np.float64) - sub[[f"NH3_{o}" for o in outs]].mean(axis=1).values[:, None]
    d_ch4_all = sub[[f"CH4_{l}" for l in lines]].values.astype(np.float64) - sub[[f"CH4_{o}" for o in outs]].mean(axis=1).values[:, None]

    out: Dict[str, Any] = {"cutoffs": {}}
    co2_in_raw = sub[[f"CO2_{l}" for l in lines]].values.astype(np.float64)
    co2_out_raw = sub[[f"CO2_{o}" for o in outs]].mean(axis=1).values.astype(np.float64)
    for thr in (20.0, 50.0, 100.0, 150.0):
        mask = ((co2_in_raw.mean(axis=1) - co2_out_raw) > thr) & (d_nh3_all.mean(axis=1) > 0.10) & (d_ch4_all.mean(axis=1) > 0.50)
        sub_c = sub.loc[mask].reset_index(drop=True)
        dc, dn, dm = d_co2_all[mask], d_nh3_all[mask], d_ch4_all[mask]
        wd = sub_c["Wind_dir"].values % 360.0
        folds = [(np.where(~((wd >= s) & (wd < s + 90)))[0], np.where((wd >= s) & (wd < s + 90))[0]) for s in (0, 90, 180, 270)]

        cut_res: Dict[str, Any] = {"n_hours": int(mask.sum()), "by_k": {}, "ratios": {}}
        species_mats = {"CO2": dc, "NH3": dn, "CH4": dm}

        for k in (2, 3, 4):
            subs = list(itertools.combinations(range(6), k))
            k_entry: Dict[str, Any] = {}
            best_c_per_fold: List[Tuple[int, ...]] = []

            for gname in ("CO2", "NH3", "CH4"):
                G = species_mats[gname]
                ex_6, rand_6, disj_ex, disj_rand, disj_ex_med = [], [], [], [], []
                for f_i, (tr, te) in enumerate(folds):
                    M_tr, tgt_tr = prepare_objective(G[tr].astype(np.float32), G[tr].mean(axis=1), "rel")
                    best_sub = min(subs, key=lambda comb: float(np.abs(M_tr[:, comb].mean(axis=1) - tgt_tr).mean()))
                    if gname == "CO2":
                        best_c_per_fold.append(best_sub)

                    # (a) 6-line reference
                    mu_6_te = G[te].mean(axis=1)
                    denom6 = np.maximum(np.abs(mu_6_te), 1e-30)
                    ex_6.append(float(np.mean(np.abs(G[te][:, best_sub].mean(axis=1) - mu_6_te) / denom6) * 100.0))
                    rand_6.append(float(np.mean([np.mean(np.abs(G[te][:, c].mean(axis=1) - mu_6_te) / denom6) * 100.0 for c in subs])))

                    # (b) Strictly disjoint unobserved (6-k) lines target (plus median rel err to resist near-zero denom)
                    comp = [i for i in range(6) if i not in best_sub]
                    mu_comp = G[te][:, comp].mean(axis=1)
                    pred_sub = G[te][:, best_sub].mean(axis=1)
                    pos_c = np.abs(mu_comp) > 1e-6
                    rel_d = np.abs(pred_sub[pos_c] - mu_comp[pos_c]) / np.abs(mu_comp[pos_c]) * 100.0
                    disj_ex.append(float(np.mean(rel_d)))
                    disj_ex_med.append(float(np.median(rel_d)))
                    r_d = []
                    for c in subs:
                        cc = [i for i in range(6) if i not in c]
                        mc = G[te][:, cc].mean(axis=1)
                        pc = np.abs(mc) > 1e-6
                        r_d.append(float(np.median(np.abs(G[te][pc][:, c].mean(axis=1) - mc[pc]) / np.abs(mc[pc]) * 100.0)))
                    disj_rand.append(float(np.mean(r_d)))

                k_entry[gname] = {
                    "Exact_6line_mean": float(np.mean(ex_6)),
                    "AllSubsets_6line_mean": float(np.mean(rand_6)),
                    "Disjoint_Unobs_Exact_mean": float(np.mean(disj_ex)),
                    "Disjoint_Unobs_Exact_median": float(np.mean(disj_ex_med)),
                    "Disjoint_Unobs_AllSub_median": float(np.mean(disj_rand)),
                }

            # Cross-gas CO2 -> NH3 and CO2 -> CH4 transfer
            cg_n, cg_m = [], []
            for f_i, (tr, te) in enumerate(folds):
                c_sub = best_c_per_fold[f_i]
                mu_n_te = dn[te].mean(axis=1)
                mu_m_te = dm[te].mean(axis=1)
                cg_n.append(float(np.mean(np.abs(dn[te][:, c_sub].mean(axis=1) - mu_n_te) / np.maximum(np.abs(mu_n_te), 1e-30)) * 100.0))
                cg_m.append(float(np.mean(np.abs(dm[te][:, c_sub].mean(axis=1) - mu_m_te) / np.maximum(np.abs(mu_m_te), 1e-30)) * 100.0))
            k_entry["CrossGas_CO2_to_NH3"] = float(np.mean(cg_n))
            k_entry["CrossGas_CO2_to_CH4"] = float(np.mean(cg_m))

            # Verify full 4-method CO2-balance emission ratios
            mu_co2_all = dc.mean(axis=1)
            mu_nh3_all = dn.mean(axis=1)
            mu_ch4_all = dm.mean(axis=1)
            true_rn = mu_nh3_all / mu_co2_all
            true_rm = mu_ch4_all / mu_co2_all
            r_methods: Dict[str, Dict[str, List[float]]] = {
                m: {"NH3_CO2": [], "CH4_CO2": []}
                for m in ("Exact-Joint-MS", "Direct-BCD-Joint-MS", "Greedy-Joint-MS", "All-Subsets-Mean")
            }
            for tr, te in folds:
                Mc, tc = prepare_objective(dc[tr].astype(np.float32), mu_co2_all[tr], "rel")
                Mn, tn = prepare_objective(dn[tr].astype(np.float32), mu_nh3_all[tr], "rel")
                Mm, tm = prepare_objective(dm[tr].astype(np.float32), mu_ch4_all[tr], "rel")
                M_j = np.vstack([Mc, Mn, Mm])
                t_j = np.concatenate([tc, tn, tm])

                def _ratio_eval(comb):
                    rc = dc[te][:, comb].mean(axis=1)
                    rn = dn[te][:, comb].mean(axis=1)
                    rm = dm[te][:, comb].mean(axis=1)
                    denom = np.where(np.abs(rc) < 1.0, 1.0, rc)
                    en = float(np.mean(np.abs((rn / denom) - true_rn[te]) / np.maximum(np.abs(true_rn[te]), 1e-12)) * 100.0)
                    em = float(np.mean(np.abs((rm / denom) - true_rm[te]) / np.maximum(np.abs(true_rm[te]), 1e-12)) * 100.0)
                    return en, em

                ex_s = min(subs, key=lambda c: float(np.abs(M_j[:, c].mean(axis=1) - t_j).mean()))
                en, em = _ratio_eval(ex_s)
                r_methods["Exact-Joint-MS"]["NH3_CO2"].append(en)
                r_methods["Exact-Joint-MS"]["CH4_CO2"].append(em)

                # Greedy-Joint
                gr_sel: List[int] = []
                cur = np.zeros(len(M_j), dtype=np.float64)
                for r in range(k):
                    b_c = min([i for i in range(6) if i not in gr_sel], key=lambda i: float(np.abs((cur + M_j[:, i]) / float(r + 1) - t_j).mean()))
                    gr_sel.append(b_c)
                    cur += M_j[:, b_c]
                en, em = _ratio_eval(gr_sel)
                r_methods["Greedy-Joint-MS"]["NH3_CO2"].append(en)
                r_methods["Greedy-Joint-MS"]["CH4_CO2"].append(em)

                # Direct-BCD-Joint (1 greedy start + 6 cyclic starts)
                best_bcd, best_l = None, float("inf")
                for st in [gr_sel] + [[(off + r) % 6 for r in range(k)] for off in range(6)]:
                    sel_b = list(st)
                    cl = float(np.abs(M_j[:, sel_b].mean(axis=1) - t_j).mean())
                    for _ in range(25):
                        ch = False
                        for r in range(k):
                            old = sel_b[r]
                            occ = {sel_b[j] for j in range(k) if j != r}
                            rem = M_j[:, [sel_b[j] for j in range(k) if j != r]].sum(axis=1)
                            for c_idx in range(6):
                                if c_idx in occ or c_idx == old:
                                    continue
                                nl = float(np.abs((rem + M_j[:, c_idx]) / float(k) - t_j).mean())
                                if nl < cl - 1e-7 * max(cl, 1e-12):
                                    sel_b[r] = c_idx
                                    cl = nl
                                    ch = True
                        if not ch:
                            break
                    if cl < best_l:
                        best_l = cl
                        best_bcd = sel_b
                en, em = _ratio_eval(best_bcd)
                r_methods["Direct-BCD-Joint-MS"]["NH3_CO2"].append(en)
                r_methods["Direct-BCD-Joint-MS"]["CH4_CO2"].append(em)

                # All-Subsets-Mean
                all_e = [_ratio_eval(c) for c in subs]
                r_methods["All-Subsets-Mean"]["NH3_CO2"].append(float(np.mean([x[0] for x in all_e])))
                r_methods["All-Subsets-Mean"]["CH4_CO2"].append(float(np.mean([x[1] for x in all_e])))

            cut_res["by_k"][f"k={k}"] = k_entry
            cut_res["ratios"][f"k={k}"] = {
                m: {"nh3_co2_rel_mean": float(np.mean(v["NH3_CO2"])), "ch4_co2_rel_mean": float(np.mean(v["CH4_CO2"]))}
                for m, v in r_methods.items()
            }

        out["cutoffs"][f"dCO2_gt_{int(thr)}"] = cut_res
        r3 = cut_res["by_k"]["k=3"]
        print(
            f"  [Dummerstorf dCO2>{int(thr):3d} n={cut_res['n_hours']:4d} k=3] "
            f"6-line CO2={r3['CO2']['Exact_6line_mean']:.2f}% (All={r3['CO2']['AllSubsets_6line_mean']:.2f}%) | "
            f"Disjoint med={r3['CO2']['Disjoint_Unobs_Exact_median']:.2f}% (All={r3['CO2']['Disjoint_Unobs_AllSub_median']:.2f}%) | "
            f"CO2->NH3={r3['CrossGas_CO2_to_NH3']:.2f}% (own={r3['NH3']['Exact_6line_mean']:.2f}%) | "
            f"k=4 ratio BCD={cut_res['ratios']['k=4']['Direct-BCD-Joint-MS']['nh3_co2_rel_mean']:.2f}/{cut_res['ratios']['k=4']['Direct-BCD-Joint-MS']['ch4_co2_rel_mean']:.2f}% "
            f"vs Greedy={cut_res['ratios']['k=4']['Greedy-Joint-MS']['nh3_co2_rel_mean']:.2f}/{cut_res['ratios']['k=4']['Greedy-Joint-MS']['ch4_co2_rel_mean']:.2f}% "
            f"vs All={cut_res['ratios']['k=4']['All-Subsets-Mean']['nh3_co2_rel_mean']:.2f}/{cut_res['ratios']['k=4']['All-Subsets-Mean']['ch4_co2_rel_mean']:.2f}%"
        )
    return out


def main():
    parser = argparse.ArgumentParser(description="Run v2.1.1 supplementary verification analyses.")
    parser.add_argument("--npz-dir", default=os.environ.get("GBM_CFD_NPZ_DIR", "data/cfd_npz"))
    parser.add_argument("--manifest", default=os.environ.get("GBM_MANIFEST_PATH", "data/beluva_manifest.json"))
    parser.add_argument("--beluva-json", default="results/v2/pilot_beluva.json")
    parser.add_argument("--yi-dir", default=os.environ.get("GBM_YI_DIR", ""))
    parser.add_argument("--dummerstorf-csv", default=os.environ.get("GBM_DUMMERSTORF_CSV", ""))
    parser.add_argument("--out", default="results/v2/pilot_supplementary.json")
    args = parser.parse_args()

    out: Dict[str, Any] = {}
    out["beluva_split_scenario_weights"] = compute_beluva_split_weights(args.manifest, args.beluva_json)

    ensembles = {lw: load_beluva_lw(lw, npz_dir=args.npz_dir, manifest_path=args.manifest) for lw in (2, 3, 4)}
    out["cross_geometry_transfer"] = compute_cross_geometry_and_tubing(ensembles)
    out["beluva_velocity_and_flux_proxy"] = compute_beluva_velocity_and_flux(ensembles, args.npz_dir)

    if args.yi_dir:
        out["yi_uniform_diagnostics"] = compute_yi_uniform_diagnostics(args.yi_dir)
    if args.dummerstorf_csv:
        out["dummerstorf_extended"] = compute_dummerstorf_extended(args.dummerstorf_csv)

    bad = _check_no_nan_inf(out)
    assert not bad, f"NaN/Inf in supplementary output: {bad[:5]}"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"SAVED {args.out}")


if __name__ == "__main__":
    main()
