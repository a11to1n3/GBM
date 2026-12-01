"""Stage 3/5 Scientific Stress-Tests:
1. Full 15-method + weighted uncertainty stress (3D k=10, CO2 & NH3): noise, smooth CFD bias, unique-snapped jitter, dropout
2. Q2.1 Perturbed-Training Location Sensitivity (Hungarian displacement + held-out MAE under RANS training shift)
3. Physical mounting-zone feasibility (full, overhead Y>=3m, overhead_4m_alley, overhead_truss, roof_near, 2D plane)
4. Cross-gas transfer, Joint CO2+NH3 (including overhead/perturbed tests), and CO2-balance NH3/CO2 ratio error.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

try:
    import torch
except Exception:
    torch = None

from gbm.covers import build_d_minus_1_cover, build_soft_voronoi_cover
from gbm.geometry import CO2_MASS_TO_PPM, NH3_MASS_TO_PPB, compute_metrics, extract_domain, load_beluva_lw
from gbm.methods import (
    _get_cover_cached,
    _unique_snap,
    aggregate_2stage_from_precomputed,
    fit_nnls_simplex_weights,
    fit_pod_qr_ridge,
    fit_pod_qr_ridge_cv,
    precompute_2stage_coords,
    prepare_objective,
    run_method,
    solve_bcd,
)
from gbm.splits import make_beluva_splits


EQUAL_METHODS_STRESS = [
    "GBM-SV-MS", "GBM-MS", "GBM-Mapper-MS", "BCD-Unconstrained-MS",
    "Greedy-MS", "POD-QR", "SA-MS", "GA-MS", "PSO-MS",
    "Uniform", "Centroidal-KM", "Random",
    "GBM-2Stage", "Greedy-2Stage", "KMC-2Stage",
]
WEIGHTED_METHODS_STRESS = ["POD-QR-Ridge", "POD-QR-Ridge-CV", "GBM-SV-NNLS"]


def check_no_nan_inf(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(check_no_nan_inf(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(check_no_nan_inf(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{path}={obj}")
    return bad


def _smooth_bias_field_np(coords: np.ndarray, rng: np.random.Generator, amp: float) -> np.ndarray:
    """Zero-mean unit-std 6-mode trigonometric spatial bias multiplier clamped to [0.15, 3.0]."""
    wl = rng.uniform(6.0, 12.0, size=6)
    dirs = rng.normal(size=(6, 3))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
    k_vecs = (dirs * (2.0 * np.pi / wl)[:, None]).astype(np.float32)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=6).astype(np.float32)
    amps = rng.normal(size=6).astype(np.float32)
    raw = np.cos(coords @ k_vecs.T + phases[None, :]) @ amps
    std = np.maximum(raw.std(), 1e-6)
    g_std = (raw - raw.mean()) / std
    return np.clip(1.0 + float(amp) * g_std, 0.15, 3.0).astype(np.float32)


def _eval_weighted_rel(C_te: np.ndarray, mu_te: np.ndarray, sel: np.ndarray, w: np.ndarray) -> float:
    preds = C_te[:, sel].astype(np.float64) @ w
    return float(np.mean(np.abs(preds - mu_te) / np.maximum(mu_te, 1e-30)) * 100.0)


def run_uncertainty_stress(ensembles: Dict[int, Any]) -> Dict:
    print("\n=== Stress-Test 1: All 15+3 Methods CFD Uncertainty, Noise, Unique-Jitter & Dropout (3D k=10) ===", flush=True)
    k = 10
    sigmas = [0.05, 0.10, 0.20]
    betas = [0.10, 0.20, 0.30]
    jitters = [0.25, 0.50, 1.00]
    subs_d1 = [np.array(c, dtype=np.int32) for c in itertools.combinations(range(k), k - 1)]
    subs_d2 = [np.array(c, dtype=np.int32) for c in itertools.combinations(range(k), k - 2)]
    all_methods = EQUAL_METHODS_STRESS + WEIGHTED_METHODS_STRESS
    has_gpu = bool(torch is not None and torch.cuda.is_available())

    out: Dict = {}
    for lw, ens in ensembles.items():
        splits = make_beluva_splits(ens.regimes, ens.angles, n_random=10, seed=42)["Stratified_80_20"]
        out[f"LW{lw}"] = {}
        for gas in ["CO2", "NH3"]:
            C_all, mu_all, coords = extract_domain(ens, gas=gas, dim="3D", zone="full")
            tree = cKDTree(coords)
            cover_cache: Dict = {"_tree": tree}
            coords_gpu = torch.as_tensor(coords, dtype=torch.float32, device="cuda") if has_gpu else None

            pools_xz = build_d_minus_1_cover(coords, k, dim="3D", lw=lw, overlap_pct=50.0, variant="XZ")
            pools_sv0 = build_soft_voronoi_cover(coords[:, [0, 2]], k, overlap_pct=0.0, seed=0)
            st1 = {
                "GBM-2Stage": precompute_2stage_coords(C_all, mu_all, coords, k, dim="3D", lw=lw, pools=pools_xz, method="GBM-2Stage"),
                "Greedy-2Stage": precompute_2stage_coords(C_all, mu_all, coords, k, dim="3D", lw=lw, method="Greedy-2Stage"),
                "KMC-2Stage": precompute_2stage_coords(C_all, mu_all, coords, k, dim="3D", lw=lw, pools=pools_sv0, method="KMC-2Stage"),
            }

            acc: Dict[str, Dict[str, List[float]]] = {
                m: {
                    "clean": [],
                    **{f"mult_noise_{s}": [] for s in sigmas},
                    **{f"cfd_bias_{b}": [] for b in betas},
                    **{f"jitter_{r}": [] for r in jitters},
                    "dropout_1": [],
                    "dropout_2": [],
                    **({"dropout_1_renorm": [], "dropout_2_renorm": []} if m in WEIGHTED_METHODS_STRESS else {}),
                }
                for m in all_methods
            }

            for sp_i, (tr_idx, te_idx) in enumerate(splits):
                C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
                C_te, mu_te = C_all[te_idx], mu_all[te_idx]
                split_cache: Dict = {}
                sels: Dict[str, np.ndarray] = {}
                ws: Dict[str, np.ndarray] = {}

                for m in EQUAL_METHODS_STRESS:
                    if m in st1:
                        sels[m] = aggregate_2stage_from_precomputed(st1[m], tr_idx, coords, k, seed=0, tree=tree)
                    elif m == "Random":
                        # Evaluate single seeded random layout here cleanly; clean/noise/drop averaged across 20 draws for Random
                        sels[m], _ = run_method(m, C_tr, mu_tr, coords, k, dim="3D", lw=lw, seed=1000 * sp_i)
                    else:
                        sels[m], _ = run_method(
                            m, C_tr, mu_tr, coords, k, dim="3D", lw=lw, seed=sp_i,
                            cover_cache=cover_cache, split_cache=split_cache,
                        )
                    acc[m]["clean"].append(compute_metrics(C_te, mu_te, sels[m], gas=gas)["rel_mae_pct"])

                    sub_preds_1 = np.stack([C_te[:, sels[m][sub]].mean(axis=1, dtype=np.float64) for sub in subs_d1], axis=0)
                    acc[m]["dropout_1"].append(float(np.mean(np.abs(sub_preds_1 - mu_te[None, :]) / np.maximum(mu_te[None, :], 1e-30)) * 100.0))

                    sub_preds_2 = np.stack([C_te[:, sels[m][sub]].mean(axis=1, dtype=np.float64) for sub in subs_d2], axis=0)
                    acc[m]["dropout_2"].append(float(np.mean(np.abs(sub_preds_2 - mu_te[None, :]) / np.maximum(mu_te[None, :], 1e-30)) * 100.0))

                # Weighted comparators
                sels["POD-QR-Ridge"], ws["POD-QR-Ridge"] = fit_pod_qr_ridge(C_tr, mu_tr, coords, k, lam=1e-2)
                sels["POD-QR-Ridge-CV"], ws["POD-QR-Ridge-CV"] = fit_pod_qr_ridge_cv(C_tr, mu_tr, coords, k)
                sels["GBM-SV-NNLS"] = sels["GBM-SV-MS"]
                ws["GBM-SV-NNLS"] = fit_nnls_simplex_weights(C_tr, mu_tr, sels["GBM-SV-MS"])

                for wm in WEIGHTED_METHODS_STRESS:
                    acc[wm]["clean"].append(_eval_weighted_rel(C_te, mu_te, sels[wm], ws[wm]))
                    w_vec = ws[wm]
                    w_sum = float(np.sum(w_vec))
                    for d_tag, subs in [("1", subs_d1), ("2", subs_d2)]:
                        raw_e, ren_e = [], []
                        for sub in subs:
                            w_sub = w_vec[sub]
                            pred_raw = C_te[:, sels[wm][sub]].astype(np.float64) @ w_sub
                            raw_e.append(np.mean(np.abs(pred_raw - mu_te) / np.maximum(mu_te, 1e-30)) * 100.0)
                            ws_sub = float(np.sum(w_sub))
                            scale_r = (w_sum / ws_sub) if abs(ws_sub) > 1e-12 else (float(k) / len(sub))
                            pred_ren = pred_raw * scale_r
                            ren_e.append(np.mean(np.abs(pred_ren - mu_te) / np.maximum(mu_te, 1e-30)) * 100.0)
                        acc[wm][f"dropout_{d_tag}"].append(float(np.mean(raw_e)))
                        acc[wm][f"dropout_{d_tag}_renorm"].append(float(np.mean(ren_e)))

                # Paired multiplicative noise
                S_te = len(te_idx)
                rng_noise = np.random.default_rng(100000 * lw + 1000 * sp_i + (0 if gas == "CO2" else 500))
                z_noise = rng_noise.normal(0.0, 1.0, size=(10, S_te, k))
                for s in sigmas:
                    mult = np.clip(1.0 + s * z_noise, 0.1, 3.0)
                    for m in EQUAL_METHODS_STRESS:
                        cs = C_te[:, sels[m]][None, :, :]
                        preds = (cs * mult).mean(axis=2, dtype=np.float64)
                        acc[m][f"mult_noise_{s}"].append(float(np.mean(np.abs(preds - mu_te[None, :]) / np.maximum(mu_te[None, :], 1e-30)) * 100.0))
                    for wm in WEIGHTED_METHODS_STRESS:
                        cs = C_te[:, sels[wm]][None, :, :].astype(np.float64) * mult
                        preds = np.einsum("dsk,k->ds", cs, ws[wm])
                        acc[wm][f"mult_noise_{s}"].append(float(np.mean(np.abs(preds - mu_te[None, :]) / np.maximum(mu_te[None, :], 1e-30)) * 100.0))

                # Paired unique-snapped mounting jitter (no duplicate sensors!)
                rng_jit = np.random.default_rng(200000 * lw + 1000 * sp_i + (0 if gas == "CO2" else 500))
                z_jit = rng_jit.normal(0.0, 1.0, size=(10, k, 3)).astype(np.float32)
                for m in all_methods:
                    base_pts = coords[sels[m]]
                    for r in jitters:
                        j_errs = []
                        for di in range(10):
                            nn_unique = _unique_snap(tree, base_pts + r * z_jit[di], coords)
                            if m in WEIGHTED_METHODS_STRESS:
                                j_errs.append(_eval_weighted_rel(C_te, mu_te, nn_unique, ws[m]))
                            else:
                                j_errs.append(compute_metrics(C_te, mu_te, nn_unique, gas=gas)["rel_mae_pct"])
                        acc[m][f"jitter_{r}"].append(float(np.mean(j_errs)))

                # Paired smooth 3D CFD plume-mismodeling bias
                rng_cfd = np.random.default_rng(300000 * lw + 1000 * sp_i + (0 if gas == "CO2" else 500))
                if has_gpu and coords_gpu is not None:
                    C_te_gpu = torch.as_tensor(C_te, dtype=torch.float32, device="cuda")
                    sels_t = {m: torch.as_tensor(sels[m], dtype=torch.int64, device="cuda") for m in all_methods}
                    ws_t = {wm: torch.as_tensor(ws[wm], dtype=torch.float64, device="cuda") for wm in WEIGHTED_METHODS_STRESS}
                    cfd_errs = {m: {b: [] for b in betas} for m in all_methods}
                    for _ in range(10):
                        wl = rng_cfd.uniform(6.0, 12.0, size=6)
                        dirs = rng_cfd.normal(size=(6, 3))
                        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
                        k_vecs = (dirs * (2.0 * np.pi / wl)[:, None]).astype(np.float32)
                        phases = rng_cfd.uniform(0.0, 2.0 * np.pi, size=6).astype(np.float32)
                        amps = rng_cfd.normal(size=6).astype(np.float32)
                        g_raw = torch.cos(coords_gpu @ torch.as_tensor(k_vecs, device="cuda").T + torch.as_tensor(phases, device="cuda").unsqueeze(0)) @ torch.as_tensor(amps, device="cuda")
                        g_std = (g_raw - g_raw.mean()) / g_raw.std().clamp(min=1e-6)
                        for b in betas:
                            scale = torch.clamp(1.0 + float(b) * g_std, 0.15, 3.0)
                            C_pert = C_te_gpu * scale.unsqueeze(0)
                            mu_pert = C_pert.mean(dim=1, dtype=torch.float64)
                            denom = torch.clamp(mu_pert, min=1e-30)
                            for m in EQUAL_METHODS_STRESS:
                                pr = C_pert[:, sels_t[m]].mean(dim=1, dtype=torch.float64)
                                cfd_errs[m][b].append(float((torch.mean(torch.abs(pr - mu_pert) / denom) * 100.0).item()))
                            for wm in WEIGHTED_METHODS_STRESS:
                                pr = C_pert[:, sels_t[wm]].double() @ ws_t[wm]
                                cfd_errs[wm][b].append(float((torch.mean(torch.abs(pr - mu_pert) / denom) * 100.0).item()))
                else:
                    cfd_errs = {m: {b: [] for b in betas} for m in all_methods}
                    for _ in range(10):
                        wl = rng_cfd.uniform(6.0, 12.0, size=6)
                        dirs = rng_cfd.normal(size=(6, 3))
                        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
                        k_vecs = (dirs * (2.0 * np.pi / wl)[:, None]).astype(np.float32)
                        phases = rng_cfd.uniform(0.0, 2.0 * np.pi, size=6).astype(np.float32)
                        amps = rng_cfd.normal(size=6).astype(np.float32)
                        g_raw = np.cos(coords @ k_vecs.T + phases[None, :]) @ amps
                        g_std = (g_raw - g_raw.mean()) / max(float(g_raw.std()), 1e-6)
                        for b in betas:
                            scale = np.clip(1.0 + float(b) * g_std, 0.15, 3.0).astype(np.float32)
                            C_pert = C_te * scale[None, :]
                            mu_pert = C_pert.mean(axis=1, dtype=np.float64)
                            for m in EQUAL_METHODS_STRESS:
                                cfd_errs[m][b].append(compute_metrics(C_pert, mu_pert, sels[m], gas=gas)["rel_mae_pct"])
                            for wm in WEIGHTED_METHODS_STRESS:
                                cfd_errs[wm][b].append(_eval_weighted_rel(C_pert, mu_pert, sels[wm], ws[wm]))
                for m in all_methods:
                    for b in betas:
                        acc[m][f"cfd_bias_{b}"].append(float(np.mean(cfd_errs[m][b])))

            out[f"LW{lw}"][gas] = {
                m: {st: {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))} for st, vals in st_map.items()}
                for m, st_map in acc.items()
            }
            sv = out[f"LW{lw}"][gas]["GBM-SV-MS"]
            pr = out[f"LW{lw}"][gas]["POD-QR-Ridge"]
            print(
                f"  LW{lw} {gas}: GBM-SV-MS clean={sv['clean']['mean']:.2f}%, bias30={sv['cfd_bias_0.3']['mean']:.2f}%, jit1={sv['jitter_1.0']['mean']:.2f}%, drop2={sv['dropout_2']['mean']:.2f}% | POD-QR-Ridge clean={pr['clean']['mean']:.2f}%, renorm2={pr['dropout_2_renorm']['mean']:.2f}%",
                flush=True,
            )
    return out


def run_train_perturbation_stability(ensembles: Dict[int, Any]) -> Dict:
    """Q2.1: Perturb TRAINING CFD fields, re-optimise sensor locations, measure Hungarian displacement & clean held-out MAE."""
    print("\n=== Stress-Test 2 (Q2.1): Re-Optimised Location Stability Under Perturbed Training CFD (3D k=10) ===", flush=True)
    methods = ["GBM-SV-MS", "GBM-MS", "BCD-Unconstrained-MS", "SA-MS", "POD-QR"]
    k = 10
    out: Dict = {}

    for lw, ens in ensembles.items():
        splits = make_beluva_splits(ens.regimes, ens.angles, n_random=10, seed=42)["Stratified_80_20"]
        out[f"LW{lw}"] = {}
        for gas in ["CO2", "NH3"]:
            C_all, mu_all, coords = extract_domain(ens, gas=gas, dim="3D", zone="full")
            tree = cKDTree(coords)
            cover_cache: Dict = {"_tree": tree}

            # Realistic left/right + floor/ceiling asymmetric zone misspecification (+/- 25%)
            zone_mult = np.where(coords[:, 0] < 0.0, 1.25, 0.80).astype(np.float32) * np.where(coords[:, 1] < 2.5, 1.15, 0.90).astype(np.float32)
            acc = {m: {pt: {"disp_m": [], "clean_te_mae": [], "baseline_te_mae": []} for pt in ("bias20", "zone_asym")} for m in methods}

            for sp_i, (tr_idx, te_idx) in enumerate(splits):
                C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
                C_te, mu_te = C_all[te_idx], mu_all[te_idx]
                rng_b = np.random.default_rng(70000 * lw + 100 * sp_i + (0 if gas == "CO2" else 50))
                scale_b = _smooth_bias_field_np(coords, rng_b, 0.20)
                C_tr_b = C_tr * scale_b[None, :]
                mu_tr_b = C_tr_b.mean(axis=1, dtype=np.float64)
                C_tr_z = C_tr * zone_mult[None, :]
                mu_tr_z = C_tr_z.mean(axis=1, dtype=np.float64)

                sc_clean, sc_b, sc_z = {}, {}, {}
                for m in methods:
                    sel0, _ = run_method(m, C_tr, mu_tr, coords, k, dim="3D", lw=lw, seed=sp_i, cover_cache=cover_cache, split_cache=sc_clean)
                    mae0 = compute_metrics(C_te, mu_te, sel0, gas=gas)["rel_mae_pct"]

                    for p_tag, C_p, mu_p, sc_p in [("bias20", C_tr_b, mu_tr_b, sc_b), ("zone_asym", C_tr_z, mu_tr_z, sc_z)]:
                        sel_p, _ = run_method(m, C_p, mu_p, coords, k, dim="3D", lw=lw, seed=sp_i, cover_cache=cover_cache, split_cache=sc_p)
                        mae_p = compute_metrics(C_te, mu_te, sel_p, gas=gas)["rel_mae_pct"]
                        p0, pp = coords[sel0], coords[sel_p]
                        dmat = np.linalg.norm(p0[:, None, :] - pp[None, :, :], axis=2)
                        r_i, c_i = linear_sum_assignment(dmat)
                        disp = float(dmat[r_i, c_i].mean())
                        acc[m][p_tag]["disp_m"].append(disp)
                        acc[m][p_tag]["clean_te_mae"].append(mae_p)
                        acc[m][p_tag]["baseline_te_mae"].append(mae0)

            out[f"LW{lw}"][gas] = {
                m: {
                    pt: {
                        "mean_disp_m": float(np.mean(vals["disp_m"])),
                        "std_disp_m": float(np.std(vals["disp_m"], ddof=1)),
                        "perturbed_fit_clean_mae": float(np.mean(vals["clean_te_mae"])),
                        "unperturbed_fit_clean_mae": float(np.mean(vals["baseline_te_mae"])),
                    }
                    for pt, vals in pmap.items()
                }
                for m, pmap in acc.items()
            }
            sv_b = out[f"LW{lw}"][gas]["GBM-SV-MS"]["bias20"]
            unc_b = out[f"LW{lw}"][gas]["BCD-Unconstrained-MS"]["bias20"]
            print(
                f"  Q2.1 LW{lw} {gas} (bias20): GBM-SV disp={sv_b['mean_disp_m']:.2f}m MAE={sv_b['unperturbed_fit_clean_mae']:.2f}->{sv_b['perturbed_fit_clean_mae']:.2f}% | Uncon disp={unc_b['mean_disp_m']:.2f}m MAE={unc_b['unperturbed_fit_clean_mae']:.2f}->{unc_b['perturbed_fit_clean_mae']:.2f}%",
                flush=True,
            )
    return out


def run_mounting_zones(ensembles: Dict[int, Any]) -> Dict:
    print("\n=== Stress-Test 3: Physical Mounting-Zone Feasibility (incl. 4m Feed-Alley & Truss Bays) ===", flush=True)
    methods = [
        "GBM-SV-MS", "GBM-MS", "BCD-Unconstrained-MS",
        "SA-MS", "GBM-2Stage", "Centroidal-KM", "Uniform",
    ]
    zones = ["full", "overhead", "overhead_4m_alley", "overhead_truss", "roof_near", "plane_315"]
    ks = [5, 10, 20]
    out: Dict = {}

    for lw, ens in ensembles.items():
        splits_all = make_beluva_splits(ens.regimes, ens.angles, n_random=10, seed=42)
        out[f"LW{lw}"] = {}
        for gas in ["CO2", "NH3"]:
            out[f"LW{lw}"][gas] = {}
            for z in zones:
                dim = "2D" if z == "plane_315" else "3D"
                z_arg = "full" if z == "plane_315" else z
                C_all, mu_all, coords = extract_domain(ens, gas=gas, dim=dim, zone=z_arg)
                tree = cKDTree(coords)
                cover_cache: Dict = {"_tree": tree}
                out[f"LW{lw}"][gas][z] = {"n_feasible": int(len(coords))}

                for k in ks:
                    kkey = f"k={k}"
                    out[f"LW{lw}"][gas][z][kkey] = {}
                    pools_xz = build_d_minus_1_cover(coords, k, dim=dim, lw=lw, overlap_pct=50.0, variant="XZ")
                    st1_gbm = precompute_2stage_coords(C_all, mu_all, coords, k, dim=dim, lw=lw, pools=pools_xz, method="GBM-2Stage")

                    for sp_name, sp_list in splits_all.items():
                        acc = {m: [] for m in methods + ["POD-QR-Ridge"]}
                        y_vals: Dict[str, List[np.ndarray]] = {m: [] for m in ["GBM-SV-MS", "GBM-MS"]}
                        sample_sp0: Dict[str, List[List[float]]] = {}

                        for sp_i, (tr_idx, te_idx) in enumerate(sp_list):
                            C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
                            C_te, mu_te = C_all[te_idx], mu_all[te_idx]
                            split_cache: Dict = {}
                            for m in methods:
                                if m == "GBM-2Stage":
                                    sel = aggregate_2stage_from_precomputed(st1_gbm, tr_idx, coords, k, seed=0, tree=tree)
                                else:
                                    sel, _ = run_method(
                                        m, C_tr, mu_tr, coords, k, dim=dim, lw=lw, seed=sp_i,
                                        cover_cache=cover_cache, split_cache=split_cache,
                                    )
                                acc[m].append(compute_metrics(C_te, mu_te, sel, gas=gas)["rel_mae_pct"])
                                if dim == "3D" and m in y_vals and sp_name == "Stratified_80_20":
                                    y_vals[m].append(coords[sel, 1])
                                if (
                                    lw == 4
                                    and gas == "CO2"
                                    and k == 10
                                    and z in ("full", "overhead_4m_alley", "overhead_truss")
                                    and sp_name == "Stratified_80_20"
                                    and sp_i == 0
                                    and m in ("GBM-SV-MS", "GBM-MS", "BCD-Unconstrained-MS", "SA-MS", "Uniform")
                                ):
                                    sample_sp0[m] = np.asarray(coords[sel], dtype=float).tolist()

                            sel_pr, w_pr = fit_pod_qr_ridge(C_tr, mu_tr, coords, k, lam=1e-2)
                            acc["POD-QR-Ridge"].append(_eval_weighted_rel(C_te, mu_te, sel_pr, w_pr))

                        res_sp = {
                            m: {"rel_mae_mean": float(np.mean(v)), "rel_mae_std": float(np.std(v, ddof=1))}
                            for m, v in acc.items()
                        }
                        if sample_sp0:
                            res_sp["_sample_sp0_coords"] = sample_sp0
                        if dim == "3D" and sp_name == "Stratified_80_20":
                            res_sp["_y_height_stats"] = {}
                            for m, ylist in y_vals.items():
                                ycat = np.concatenate(ylist)
                                res_sp["_y_height_stats"][m] = {
                                    "y_mean": float(ycat.mean()),
                                    "y_median": float(np.median(ycat)),
                                    "y_q25": float(np.percentile(ycat, 25)),
                                    "y_q75": float(np.percentile(ycat, 75)),
                                    "frac_ge_3m": float((ycat >= 3.0).mean()),
                                }
                        out[f"LW{lw}"][gas][z][kkey][sp_name] = res_sp
            r10 = out[f"LW{lw}"][gas]
            print(
                f"  LW{lw} {gas} k=10 (80/20 GBM-SV-MS): full={r10['full']['k=10']['Stratified_80_20']['GBM-SV-MS']['rel_mae_mean']:.2f}%, "
                f"overh={r10['overhead']['k=10']['Stratified_80_20']['GBM-SV-MS']['rel_mae_mean']:.2f}%, "
                f"alley4m={r10['overhead_4m_alley']['k=10']['Stratified_80_20']['GBM-SV-MS']['rel_mae_mean']:.2f}%, "
                f"truss={r10['overhead_truss']['k=10']['Stratified_80_20']['GBM-SV-MS']['rel_mae_mean']:.2f}%, "
                f"roof={r10['roof_near']['k=10']['Stratified_80_20']['GBM-SV-MS']['rel_mae_mean']:.2f}%",
                flush=True,
            )
    return out


def run_cross_gas(ensembles: Dict[int, Any]) -> Dict:
    print("\n=== Stress-Test 4: Cross-Gas Transfer, Joint CO2+NH3, Overhead Joint & CO2-Balance Ratio ===", flush=True)
    methods = ["GBM-SV-MS", "GBM-MS"]
    ks = [5, 10, 20]
    out: Dict = {}

    for lw, ens in ensembles.items():
        splits = make_beluva_splits(ens.regimes, ens.angles, n_random=10, seed=42)["Stratified_80_20"]
        out[f"LW{lw}"] = {}
        for dom_tag, dim, z_arg in [("3D", "3D", "full"), ("3D_overhead", "3D", "overhead"), ("2D", "2D", "full")]:
            out[f"LW{lw}"][dom_tag] = {}
            C_co2, mu_co2, coords_c = extract_domain(ens, gas="CO2", dim=dim, zone=z_arg)
            C_nh3, mu_nh3, coords_n = extract_domain(ens, gas="NH3", dim=dim, zone=z_arg)
            assert np.allclose(coords_c, coords_n)
            coords = coords_c
            cover_cache: Dict = {}

            for k in ks:
                kkey = f"k={k}"
                out[f"LW{lw}"][dom_tag][kkey] = {}
                proj = coords[:, [0, 2]] if dim == "3D" else coords
                pools_rect, gpu_rect, cs_rect = _get_cover_cached(
                    ("rect", k, dim, lw, z_arg),
                    lambda k=k, dim=dim, lw=lw: build_d_minus_1_cover(coords, k, dim=dim, lw=lw, overlap_pct=50.0, variant="XZ"),
                    coords,
                    cover_cache,
                )
                pools_sv, gpu_sv, cs_sv = _get_cover_cached(
                    ("sv", k, dim, lw, z_arg),
                    lambda k=k: build_soft_voronoi_cover(proj, k, overlap_pct=50.0, seed=0),
                    coords,
                    cover_cache,
                )

                joint_y_stats: Dict[str, Dict[str, float]] = {}
                for m in methods:
                    pools, gpu_p, cs = (pools_sv, gpu_sv, cs_sv) if m == "GBM-SV-MS" else (pools_rect, gpu_rect, cs_rect)
                    acc: Dict[str, Dict[str, List[float]]] = {
                        tr_type: {"CO2_rel": [], "NH3_rel": [], "ratio_nh3_co2_rel": [], "CO2_phys": [], "NH3_phys": []}
                        for tr_type in ["train_CO2", "train_NH3", "train_Joint"]
                    }
                    joint_y: List[np.ndarray] = []
                    for tr_idx, te_idx in splits:
                        M_c, t_c = prepare_objective(C_co2[tr_idx], mu_co2[tr_idx], "rel")
                        M_n, t_n = prepare_objective(C_nh3[tr_idx], mu_nh3[tr_idx], "rel")
                        M_j = np.vstack([M_c, M_n])
                        t_j = np.concatenate([t_c, t_n])

                        sel_c, _ = solve_bcd(M_c, t_c, coords, pools, n_starts=3, gpu_pools=gpu_p, centroid_start_cache=cs)
                        sel_n, _ = solve_bcd(M_n, t_n, coords, pools, n_starts=3, gpu_pools=gpu_p, centroid_start_cache=cs)
                        sel_j, _ = solve_bcd(M_j, t_j, coords, pools, n_starts=3, gpu_pools=gpu_p, centroid_start_cache=cs)
                        if dim == "3D" and k == 10:
                            joint_y.append(coords[sel_j, 1])

                        true_ratio = mu_nh3[te_idx] / np.maximum(mu_co2[te_idx], 1e-30)
                        for tr_type, sel in [("train_CO2", sel_c), ("train_NH3", sel_n), ("train_Joint", sel_j)]:
                            mc = compute_metrics(C_co2[te_idx], mu_co2[te_idx], sel, gas="CO2")
                            mn = compute_metrics(C_nh3[te_idx], mu_nh3[te_idx], sel, gas="NH3")
                            pred_c = C_co2[te_idx][:, sel].mean(axis=1, dtype=np.float64)
                            pred_n = C_nh3[te_idx][:, sel].mean(axis=1, dtype=np.float64)
                            pred_ratio = pred_n / np.maximum(pred_c, 1e-30)
                            ratio_err = float(np.mean(np.abs(pred_ratio - true_ratio) / np.maximum(true_ratio, 1e-30)) * 100.0)
                            acc[tr_type]["CO2_rel"].append(mc["rel_mae_pct"])
                            acc[tr_type]["NH3_rel"].append(mn["rel_mae_pct"])
                            acc[tr_type]["ratio_nh3_co2_rel"].append(ratio_err)
                            acc[tr_type]["CO2_phys"].append(mc["phys_mae"])
                            acc[tr_type]["NH3_phys"].append(mn["phys_mae"])

                    out[f"LW{lw}"][dom_tag][kkey][m] = {
                        tr_type: {met: float(np.mean(vals)) for met, vals in m_map.items()}
                        for tr_type, m_map in acc.items()
                    }
                    if joint_y:
                        ycat = np.concatenate(joint_y)
                        joint_y_stats[m] = {
                            "y_mean": float(ycat.mean()),
                            "y_median": float(np.median(ycat)),
                            "y_q25": float(np.percentile(ycat, 25)),
                            "y_q75": float(np.percentile(ycat, 75)),
                            "frac_ge_3m": float((ycat >= 3.0).mean()),
                        }
                if joint_y_stats:
                    out[f"LW{lw}"][dom_tag][kkey]["_joint_y_height_stats"] = joint_y_stats
        r_sv = out[f"LW{lw}"]["3D"]["k=10"]["GBM-SV-MS"]
        print(
            f"  LW{lw} 3D k=10 GBM-SV-MS CO2/NH3/Ratio | CO2-only={r_sv['train_CO2']['CO2_rel']:.2f}/{r_sv['train_CO2']['NH3_rel']:.2f}/{r_sv['train_CO2']['ratio_nh3_co2_rel']:.2f}% | "
            f"Joint={r_sv['train_Joint']['CO2_rel']:.2f}/{r_sv['train_Joint']['NH3_rel']:.2f}/{r_sv['train_Joint']['ratio_nh3_co2_rel']:.2f}%",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-dir", default=os.environ.get("GBM_CFD_NPZ_DIR", "data/cfd_npz"))
    parser.add_argument("--manifest", default=os.environ.get("GBM_MANIFEST_PATH", "data/beluva_manifest.json"))
    parser.add_argument("--lws", default="2,3,4")
    parser.add_argument("--out", default="results/v2/pilot_stress_tests.json")
    args = parser.parse_args()

    lws = [int(x) for x in args.lws.split(",")]
    t0 = time.perf_counter()
    ensembles = {lw: load_beluva_lw(lw, npz_dir=args.npz_dir, manifest_path=args.manifest) for lw in lws}
    print(f"Loaded LW{lws} ensembles in {time.perf_counter()-t0:.1f}s", flush=True)

    res = {
        "uncertainty_stress": run_uncertainty_stress(ensembles),
        "train_perturbation_stability": run_train_perturbation_stability(ensembles),
        "mounting_zones": run_mounting_zones(ensembles),
        "cross_gas_beluva": run_cross_gas(ensembles),
    }

    bad = check_no_nan_inf(res, "pilot_stress_tests")
    assert not bad, f"NaN/Inf detected: {bad[:10]}"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"STRESS_TESTS_DONE in {time.perf_counter()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
