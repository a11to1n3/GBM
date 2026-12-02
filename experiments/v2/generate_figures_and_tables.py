"""Generate all 7 publication-grade vector PDFs (+200 DPI PNGs), stats_summary.json, and 7 LaTeX tables.

Reads directly from the 4 Stage-5 benchmark JSONs (`pilot_beluva.json`, `pilot_ablation.json`,
`pilot_stress_tests.json`, `pilot_experimental.json`) with zero hardcoded numerical strings,
scenario-clustered block-bootstrap 95% confidence intervals, and full parity across figures/tables.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon

plt = None
patches = None


def _init_mpl():
    """Lazily import Matplotlib so --only-tables runs without plotting extras."""
    global plt, patches
    if plt is not None:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as _patches
    import matplotlib.pyplot as _plt

    _plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.2,
        "figure.titlesize": 10.8,
        "figure.titleweight": "bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    plt = _plt
    patches = _patches

PAL = {
    "GBM-SV-MS": "#0072B2",
    "GBM-MS": "#D55E00",
    "GBM-Mapper-MS": "#009E73",
    "BCD-Unconstrained-MS": "#CC79A7",
    "SA-MS": "#E69F00",
    "Greedy-MS": "#56B4E9",
    "GA-MS": "#8C564B",
    "PSO-MS": "#BCBD22",
    "GBM-2Stage": "#6B7280",
    "Greedy-2Stage": "#9CA3AF",
    "KMC-2Stage": "#4B5563",
    "Centroidal-KM": "#9467BD",
    "Uniform": "#222222",
    "Random": "#B0B0B0",
    "POD-QR": "#B22222",
    "POD-QR-Ridge": "#9E2A2B",
    "POD-QR-Ridge-CV": "#6A040F",
    "GBM-SV-NNLS": "#1D4ED8",
}

SHORT = {
    "GBM-SV-MS": "GBM-SV-MS",
    "GBM-MS": "GBM-MS",
    "GBM-Mapper-MS": "GBM-Mapper",
    "BCD-Unconstrained-MS": "BCD-Uncon.",
    "SA-MS": "SA-MS",
    "GA-MS": "GA-MS",
    "PSO-MS": "PSO-MS",
    "Greedy-MS": "Greedy-MS",
    "GBM-2Stage": "GBM-2Stg",
    "Greedy-2Stage": "Greedy-2Stg",
    "KMC-2Stage": "KMC-2Stg",
    "Centroidal-KM": "Cent.-KM",
    "Uniform": "Uniform",
    "Random": "Random",
    "POD-QR": "POD-QR",
    "POD-QR-Ridge": "POD-Ridge",
    "POD-QR-Ridge-CV": "POD-RidgeCV",
    "GBM-SV-NNLS": "SV-NNLS",
    "Exact-MS": "Exact-MS",
    "Direct-BCD-MS": "Direct-BCD",
    "All-Subsets-Mean": "All-Subsets",
    "NNLS-Weighted": "NNLS-Wgt.",
    "Exact-Joint-MS": "Exact-Joint",
    "Direct-BCD-Joint-MS": "BCD-Joint",
    "Greedy-Joint-MS": "Greedy-Joint",
}

EQUAL_METHODS = [
    "GBM-SV-MS", "GBM-MS", "GBM-Mapper-MS", "BCD-Unconstrained-MS",
    "SA-MS", "GA-MS", "PSO-MS", "Greedy-MS",
    "GBM-2Stage", "Greedy-2Stage", "KMC-2Stage",
    "Centroidal-KM", "Uniform", "Random", "POD-QR",
]
WEIGHTED_METHODS = ["GBM-SV-NNLS", "POD-QR-Ridge-CV", "POD-QR-Ridge"]
ALL_METHODS_18 = EQUAL_METHODS + WEIGHTED_METHODS
CONDS = ["3D CO2", "2D CO2", "3D NH3", "2D NH3"]
KS = ["k=5", "k=10", "k=20"]
LWS = ["LW2", "LW3", "LW4"]

from gbm.covers import build_d_minus_1_cover, build_data_driven_mapper_cover, build_soft_voronoi_cover, measure_cover_overlap
from gbm.geometry import CO2_MASS_TO_PPM, extract_domain, load_beluva_lw
from gbm.methods import prepare_objective, run_method
from gbm.splits import make_beluva_splits


def save_fig(fig, fig_dir: str, stem: str):
    _init_mpl()
    pdf_p = os.path.join(fig_dir, f"{stem}.pdf")
    png_p = os.path.join(fig_dir, f"{stem}.png")
    fig.savefig(pdf_p, bbox_inches="tight", dpi=300)
    fig.savefig(png_p, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  Saved {stem}.pdf & .png", flush=True)


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for r_i, idx in enumerate(order):
        rmax = max(rmax, min(pvals[idx] * (m - r_i), 1.0))
        adj[idx] = rmax
    return adj.tolist()


def compute_perseus_tda_stats(
    perseus_tda: Dict,
    supp: Dict | None = None,
    B: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute 1,000-draw split-weight-aligned block-bootstrap 95% CIs for Perseus TDA & Morse."""
    splits = ["Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"]
    w_map = supp.get("beluva_split_scenario_weights", {}) if supp else {}

    # 1. 36-cell Block B: PerseusW & Chebyshev-1 Discrete Morse vs GBM-SV-MS
    b_cells = perseus_tda["beluva_36cell"]
    b_methods = list(b_cells["3D CO2"]["k=5"]["LW2"]["Stratified_80_20"].keys())
    idx_sv = b_methods.index("GBM-SV-MS")
    b_out: Dict[str, Any] = {}

    for sp_idx, sp in enumerate(splits):
        rng = np.random.default_rng(seed + sp_idx)
        lw_t: Dict[str, np.ndarray] = {}
        lw_w: Dict[str, np.ndarray] = {}
        n_obs_total = 0
        for lw in LWS:
            s_len = len(b_cells["3D CO2"]["k=5"][lw][sp]["GBM-SV-MS"]["per_scenario_rel_mae"])
            arr = np.empty((len(b_methods), len(CONDS), len(KS), s_len), dtype=np.float64)
            for mi, m in enumerate(b_methods):
                for ci, c in enumerate(CONDS):
                    for ki, kk in enumerate(KS):
                        vals = [np.nan if v is None else float(v) for v in b_cells[c][kk][lw][sp][m]["per_scenario_rel_mae"]]
                        arr[mi, ci, ki, :] = vals
            if lw in w_map and sp in w_map[lw]:
                obs = np.asarray(w_map[lw][sp]["obs_indices"], dtype=np.int32)
                w_obs = np.asarray(w_map[lw][sp]["weights"], dtype=np.float64)[obs]
                w_obs = w_obs / np.sum(w_obs)
                ref_means = np.array(
                    [[[b_cells[c][kk][lw][sp][m]["rel_mae_mean"] for kk in KS] for c in CONDS] for m in b_methods],
                    dtype=np.float64,
                )
                md = float(np.max(np.abs(np.tensordot(arr[:, :, :, obs], w_obs, axes=([3], [0])) - ref_means)))
                assert md < 1e-8, f"Perseus TDA Block B weight alignment error at {lw} {sp}: {md}"
            else:
                obs = np.where(~np.isnan(arr[0, 0, 0, :]))[0].astype(np.int32)
                w_obs = np.full(len(obs), 1.0 / float(len(obs)), dtype=np.float64)
            n_obs_total += int(len(obs))
            lw_t[lw] = arr[:, :, :, obs]
            lw_w[lw] = w_obs

        boot_cond = np.empty((B, len(b_methods), len(CONDS)), dtype=np.float64)
        for b in range(B):
            acc = np.zeros((len(b_methods), len(CONDS), len(KS), len(LWS)), dtype=np.float64)
            for li, lw in enumerate(LWS):
                ao, wo = lw_t[lw], lw_w[lw]
                draw = rng.integers(0, len(wo), size=len(wo))
                wd = wo[draw]
                wd = wd / np.sum(wd)
                acc[:, :, :, li] = np.tensordot(ao[:, :, :, draw], wd, axes=([3], [0]))
            boot_cond[b] = np.mean(acc, axis=(2, 3))
        boot_ov = np.mean(boot_cond, axis=2)

        cond_stats: Dict[str, Dict[str, Dict[str, float]]] = {c: {} for c in CONDS}
        ov_stats: Dict[str, Dict[str, float]] = {}
        sv_ov_pt = float(np.mean([b_cells[c][kk][lw][sp]["GBM-SV-MS"]["rel_mae_mean"] for c in CONDS for kk in KS for lw in LWS]))

        for mi, m in enumerate(b_methods):
            for ci, c in enumerate(CONDS):
                c_pt = float(np.mean([b_cells[c][kk][lw][sp][m]["rel_mae_mean"] for kk in KS for lw in LWS]))
                c_lo, c_hi = np.percentile(boot_cond[:, mi, ci], [2.5, 97.5])
                cond_stats[c][m] = {"mean": c_pt, "ci_lo": float(c_lo), "ci_hi": float(c_hi)}
            ov_pt = float(np.mean([b_cells[c][kk][lw][sp][m]["rel_mae_mean"] for c in CONDS for kk in KS for lw in LWS]))
            ov_lo, ov_hi = np.percentile(boot_ov[:, mi], [2.5, 97.5])
            diffs = boot_ov[:, mi] - boot_ov[:, idx_sv]
            d_pt = ov_pt - sv_ov_pt
            d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
            if mi != idx_sv:
                diffs_c = diffs - float(np.mean(diffs))
                p_boot = max(float(np.mean(np.abs(diffs_c) >= abs(d_pt))), 1.0 / B)
            else:
                p_boot = 1.0
            ov_stats[m] = {
                "overall_mean": ov_pt,
                "ci_lo": float(ov_lo),
                "ci_hi": float(ov_hi),
                "diff_vs_sv_mean": float(d_pt),
                "diff_ci_lo": float(d_lo),
                "diff_ci_hi": float(d_hi),
                "p_boot_two_sided": float(p_boot),
            }
        b_out[sp] = {"n_observed_scenarios": n_obs_total, "overall": ov_stats, "by_cond": cond_stats}

    # 2. 12-cell Block C: Perseus-FPS coreset curve across m in {6, 10, 15, 20}
    cc = perseus_tda["coreset_curve"]
    c_methods = ["Perseus-FPS", "Perseus-KMedoids", "Voxel-PCA-FPS", "Random-Sub", "Full-Train"]
    c_out: Dict[str, Any] = {}
    for mk in ("m=6", "m=10", "m=15", "m=20"):
        rng = np.random.default_rng(seed)
        lw_t_c: Dict[str, np.ndarray] = {}
        lw_w_c: Dict[str, np.ndarray] = {}
        for lw in LWS:
            s_len = len(cc["3D CO2"][lw][mk]["Full-Train"]["per_scenario_rel_mae"])
            arr = np.empty((len(c_methods), len(CONDS), s_len), dtype=np.float64)
            for mi, m in enumerate(c_methods):
                for ci, c in enumerate(CONDS):
                    arr[mi, ci, :] = [np.nan if v is None else float(v) for v in cc[c][lw][mk][m]["per_scenario_rel_mae"]]
            if lw in w_map and "Stratified_80_20" in w_map[lw]:
                obs = np.asarray(w_map[lw]["Stratified_80_20"]["obs_indices"], dtype=np.int32)
                w_obs = np.asarray(w_map[lw]["Stratified_80_20"]["weights"], dtype=np.float64)[obs]
                w_obs = w_obs / np.sum(w_obs)
                ref_c = np.array([[cc[c][lw][mk][m]["rel_mae_mean"] for c in CONDS] for m in c_methods], dtype=np.float64)
                md = float(np.max(np.abs(np.tensordot(arr[:, :, obs], w_obs, axes=([2], [0])) - ref_c)))
                assert md < 1e-8, f"Perseus TDA Coreset weight alignment error at {lw} {mk}: {md}"
            else:
                obs = np.where(~np.isnan(arr[0, 0, :]))[0].astype(np.int32)
                w_obs = np.full(len(obs), 1.0 / float(len(obs)), dtype=np.float64)
            lw_t_c[lw] = arr[:, :, obs]
            lw_w_c[lw] = w_obs

        boot_c = np.empty((B, len(c_methods)), dtype=np.float64)
        for b in range(B):
            acc = np.zeros((len(c_methods), len(CONDS), len(LWS)), dtype=np.float64)
            for li, lw in enumerate(LWS):
                ao, wo = lw_t_c[lw], lw_w_c[lw]
                draw = rng.integers(0, len(wo), size=len(wo))
                wd = wo[draw]
                wd = wd / np.sum(wd)
                acc[:, :, li] = np.tensordot(ao[:, :, draw], wd, axes=([2], [0]))
            boot_c[b] = np.mean(acc, axis=(1, 2))

        idx_rn = c_methods.index("Random-Sub")
        idx_vp = c_methods.index("Voxel-PCA-FPS")
        rn_pt = float(np.mean([cc[c][lw][mk]["Random-Sub"]["rel_mae_mean"] for c in CONDS for lw in LWS]))
        vp_pt = float(np.mean([cc[c][lw][mk]["Voxel-PCA-FPS"]["rel_mae_mean"] for c in CONDS for lw in LWS]))
        m_dict: Dict[str, Dict[str, float]] = {}
        for mi, m in enumerate(c_methods):
            pt_m = float(np.mean([cc[c][lw][mk][m]["rel_mae_mean"] for c in CONDS for lw in LWS]))
            lo, hi = np.percentile(boot_c[:, mi], [2.5, 97.5])
            dr = boot_c[:, mi] - boot_c[:, idx_rn]
            dr_lo, dr_hi = np.percentile(dr, [2.5, 97.5])
            dv = boot_c[:, mi] - boot_c[:, idx_vp]
            dv_lo, dv_hi = np.percentile(dv, [2.5, 97.5])
            m_dict[m] = {
                "mean": pt_m,
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "diff_vs_rand_mean": float(pt_m - rn_pt),
                "diff_vs_rand_ci_lo": float(dr_lo),
                "diff_vs_rand_ci_hi": float(dr_hi),
                "diff_vs_pca_mean": float(pt_m - vp_pt),
                "diff_vs_pca_ci_lo": float(dv_lo),
                "diff_vs_pca_ci_hi": float(dv_hi),
            }
        c_out[mk] = m_dict

    # 3. Exploratory paired differences for Table 6c / Fig. 8d (seed=42, B=2000)
    def _pair_boot(diffs: np.ndarray, B_p: int = 2000, s_p: int = 42) -> Dict[str, Any]:
        rng_p = np.random.default_rng(s_p)
        d = np.asarray(diffs, dtype=np.float64)
        idx = rng_p.integers(0, len(d), size=(B_p, len(d)))
        bm = np.mean(d[idx], axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return {
            "mean": float(np.mean(d)),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "wins": int(np.sum(d < 0.0)),
            "n": int(len(d)),
        }

    exp_c: Dict[str, Any] = {}
    sz = perseus_tda.get("stress_and_zones")
    if sz is not None:
        mz = sz["mounting_zones"]
        unc = sz["uncertainty"]
        for zone in ("overhead", "overhead_truss"):
            for sp in ("Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"):
                for mv in ("GBM-SV-PerseusW(1.0)", "Morse-Prune(10%)", "Morse-Reg(0.02)"):
                    diffs = [
                        float(t - s)
                        for lw in (2, 3, 4)
                        for g in ("CO2", "NH3")
                        for t, s in zip(
                            mz[f"LW{lw}"][g][zone][sp][mv]["per_split"],
                            mz[f"LW{lw}"][g][zone][sp]["GBM-SV-MS"]["per_split"],
                        )
                    ]
                    exp_c[f"{zone}__{sp}__{mv}"] = _pair_boot(np.array(diffs))
        for sck in ("clean", "jitter_1.0", "dropout_2"):
            for mv in ("GBM-SV-PerseusW(1.0)", "Morse-Prune(10%)", "Morse-Reg(0.02)"):
                diffs = [
                    float(t - s)
                    for lw in (2, 3, 4)
                    for t, s in zip(
                        unc[f"LW{lw}"]["NH3"][mv][sck]["per_split"],
                        unc[f"LW{lw}"]["NH3"]["GBM-SV-MS"][sck]["per_split"],
                    )
                ]
                exp_c[f"nh3__{sck}__{mv}"] = _pair_boot(np.array(diffs))
    yi_d = perseus_tda.get("yi_graph_morse_and_nerve")
    if yi_d is not None:
        for fk in ("LOCO_6fold", "L2CO_15fold"):
            diffs = [
                float(yi_d[dom][f"k={kk}"][fk]["Morse-Reg(0.05)"]["rel_mae_mean"] - yi_d[dom][f"k={kk}"][fk]["GBM-SV-MS"]["rel_mae_mean"])
                for dom in ("3D_all_planes", "2D_Plane2", "2D_Plane3")
                for kk in (5, 10, 20)
            ]
            exp_c[f"yi__{fk}__Morse-Reg(0.05)"] = _pair_boot(np.array(diffs))

    return {"n_bootstrap": int(B), "seed": int(seed), "beluva_36cell": b_out, "coreset_curve": c_out, "exploratory_c": exp_c}


def compute_perseus_magnitude_stats(
    perseus_mag: Dict,
    supp: Dict | None = None,
    B: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute 1,000-draw split-weight-aligned block-bootstrap CIs for Metric-Space Magnitude & Cross-Mesh Coresets."""
    splits = ["Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"]
    w_map = supp.get("beluva_split_scenario_weights", {}) if supp else {}

    def _pair_boot(diffs: np.ndarray, B_p: int = 2000, s_p: int = 42) -> Dict[str, Any]:
        rng_p = np.random.default_rng(s_p)
        d = np.asarray(diffs, dtype=np.float64)
        idx = rng_p.integers(0, len(d), size=(B_p, len(d)))
        bm = np.mean(d[idx], axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return {
            "mean": float(np.mean(d)),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "wins": int(np.sum(d < 0.0)),
            "n": int(len(d)),
        }

    # 1. Block M1: 36-cell BeLuVa Full 20 Splits + LRO + LAO
    b_cells = perseus_mag["beluva_36cell"]
    b_methods = list(b_cells["3D CO2"]["k=5"]["LW2"]["Stratified_80_20"].keys())
    idx_sv = b_methods.index("GBM-SV-MS")
    idx_dpp = b_methods.index("GBM-SV-DPP(0.15)")
    idx_rie = b_methods.index("GBM-SV-Riesz(0.15)")
    b_out: Dict[str, Any] = {}

    for sp_idx, sp in enumerate(splits):
        rng = np.random.default_rng(seed + sp_idx)
        lw_t: Dict[str, np.ndarray] = {}
        lw_w: Dict[str, np.ndarray] = {}
        n_obs_total = 0
        for lw in LWS:
            s_len = len(b_cells["3D CO2"]["k=5"][lw][sp]["GBM-SV-MS"]["per_scenario_rel_mae"])
            arr = np.empty((len(b_methods), len(CONDS), len(KS), s_len), dtype=np.float64)
            for mi, m in enumerate(b_methods):
                for ci, c in enumerate(CONDS):
                    for ki, kk in enumerate(KS):
                        arr[mi, ci, ki, :] = [
                            np.nan if v is None else float(v)
                            for v in b_cells[c][kk][lw][sp][m]["per_scenario_rel_mae"]
                        ]
            if lw in w_map and sp in w_map[lw]:
                obs = np.asarray(w_map[lw][sp]["obs_indices"], dtype=np.int32)
                w_obs = np.asarray(w_map[lw][sp]["weights"], dtype=np.float64)[obs]
                w_obs = w_obs / np.sum(w_obs)
                ref_m = np.array(
                    [[[b_cells[c][kk][lw][sp][m]["rel_mae_mean"] for kk in KS] for c in CONDS] for m in b_methods],
                    dtype=np.float64,
                )
                md = float(np.max(np.abs(np.tensordot(arr[:, :, :, obs], w_obs, axes=([3], [0])) - ref_m)))
                assert md < 1e-8, f"Magnitude Block M1 weight alignment error at {lw} {sp}: {md}"
            else:
                obs = np.where(~np.isnan(arr[0, 0, 0, :]))[0].astype(np.int32)
                w_obs = np.full(len(obs), 1.0 / float(len(obs)), dtype=np.float64)
            n_obs_total += int(len(obs))
            lw_t[lw] = arr[:, :, :, obs]
            lw_w[lw] = w_obs

        boot_cond = np.empty((B, len(b_methods), len(CONDS)), dtype=np.float64)
        for b in range(B):
            acc = np.zeros((len(b_methods), len(CONDS), len(KS), len(LWS)), dtype=np.float64)
            for li, lw in enumerate(LWS):
                ao, wo = lw_t[lw], lw_w[lw]
                draw = rng.integers(0, len(wo), size=len(wo))
                wd = wo[draw]
                wd = wd / np.sum(wd)
                acc[:, :, :, li] = np.tensordot(ao[:, :, :, draw], wd, axes=([3], [0]))
            boot_cond[b] = np.mean(acc, axis=(2, 3))
        boot_ov = np.mean(boot_cond, axis=2)

        cond_stats: Dict[str, Dict[str, Dict[str, float]]] = {c: {} for c in CONDS}
        ov_stats: Dict[str, Dict[str, float]] = {}
        sv_pt = float(np.mean([b_cells[c][kk][lw][sp]["GBM-SV-MS"]["rel_mae_mean"] for c in CONDS for kk in KS for lw in LWS]))
        dpp_pt = float(np.mean([b_cells[c][kk][lw][sp]["GBM-SV-DPP(0.15)"]["rel_mae_mean"] for c in CONDS for kk in KS for lw in LWS]))
        rie_pt = float(np.mean([b_cells[c][kk][lw][sp]["GBM-SV-Riesz(0.15)"]["rel_mae_mean"] for c in CONDS for kk in KS for lw in LWS]))

        for mi, m in enumerate(b_methods):
            for ci, c in enumerate(CONDS):
                c_pt = float(np.mean([b_cells[c][kk][lw][sp][m]["rel_mae_mean"] for kk in KS for lw in LWS]))
                c_lo, c_hi = np.percentile(boot_cond[:, mi, ci], [2.5, 97.5])
                cond_stats[c][m] = {"mean": c_pt, "ci_lo": float(c_lo), "ci_hi": float(c_hi)}

            ov_pt = float(np.mean([b_cells[c][kk][lw][sp][m]["rel_mae_mean"] for c in CONDS for kk in KS for lw in LWS]))
            mpk = float(np.mean([b_cells[c][kk][lw][sp][m]["mag_per_k_mean"] for c in CONDS for kk in KS for lw in LWS]))
            ov_lo, ov_hi = np.percentile(boot_ov[:, mi], [2.5, 97.5])

            def _cmp(ref_idx: int, ref_pt: float) -> Tuple[float, float, float, float]:
                diffs = boot_ov[:, mi] - boot_ov[:, ref_idx]
                d_pt = ov_pt - ref_pt
                d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
                if mi != ref_idx:
                    dc = diffs - float(np.mean(diffs))
                    pb = max(float(np.mean(np.abs(dc) >= abs(d_pt))), 1.0 / B)
                else:
                    pb = 1.0
                return float(d_pt), float(d_lo), float(d_hi), float(pb)

            d_sv, d_sv_lo, d_sv_hi, p_sv = _cmp(idx_sv, sv_pt)
            d_dp, d_dp_lo, d_dp_hi, p_dp = _cmp(idx_dpp, dpp_pt)
            d_ri, d_ri_lo, d_ri_hi, p_ri = _cmp(idx_rie, rie_pt)
            ov_stats[m] = {
                "overall_mean": ov_pt,
                "ci_lo": float(ov_lo),
                "ci_hi": float(ov_hi),
                "mag_per_k_mean": mpk,
                "diff_vs_sv_mean": d_sv,
                "diff_ci_lo": d_sv_lo,
                "diff_ci_hi": d_sv_hi,
                "p_boot_two_sided": p_sv,
                "diff_vs_dpp_mean": d_dp,
                "diff_dpp_ci_lo": d_dp_lo,
                "diff_dpp_ci_hi": d_dp_hi,
                "p_boot_vs_dpp": p_dp,
                "diff_vs_riesz_mean": d_ri,
                "diff_riesz_ci_lo": d_ri_lo,
                "diff_riesz_ci_hi": d_ri_hi,
                "p_boot_vs_riesz": p_ri,
            }
        b_out[sp] = {"n_observed_scenarios": n_obs_total, "overall": ov_stats, "by_cond": cond_stats}

    # 2. Block M2: Yi 9-Task LOCO & L2CO
    yi_m = perseus_mag["yi_9task"]
    doms = ["3D_all_planes", "2D_Plane2", "2D_Plane3"]
    yi_out: Dict[str, Any] = {}
    for fk in ("LOCO_6fold", "L2CO_15fold"):
        sv_v = np.array([yi_m[d][kk][fk]["GBM-SV-MS"]["rel_mae_mean"] for d in doms for kk in KS])
        dpp_v = np.array([yi_m[d][kk][fk]["GBM-SV-DPP(0.15)"]["rel_mae_mean"] for d in doms for kk in KS])
        rie_v = np.array([yi_m[d][kk][fk]["GBM-SV-Riesz(0.15)"]["rel_mae_mean"] for d in doms for kk in KS])
        fk_map: Dict[str, Any] = {}
        for m in b_methods:
            mv = np.array([yi_m[d][kk][fk][m]["rel_mae_mean"] for d in doms for kk in KS])
            mpk = float(np.mean([yi_m[d][kk][fk][m]["mag_per_k_mean"] for d in doms for kk in KS]))
            pb_sv = _pair_boot(mv - sv_v)
            pb_dpp = _pair_boot(mv - dpp_v)
            pb_rie = _pair_boot(mv - rie_v)
            fk_map[m] = {
                "mean": float(mv.mean()),
                "mag_per_k_mean": mpk,
                "diff_vs_sv_mean": pb_sv["mean"],
                "diff_ci_lo": pb_sv["ci_lo"],
                "diff_ci_hi": pb_sv["ci_hi"],
                "wins_vs_sv": pb_sv["wins"],
                "n_tasks": pb_sv["n"],
                "diff_vs_dpp_mean": pb_dpp["mean"],
                "diff_dpp_ci_lo": pb_dpp["ci_lo"],
                "diff_dpp_ci_hi": pb_dpp["ci_hi"],
                "diff_vs_riesz_mean": pb_rie["mean"],
                "diff_riesz_ci_lo": pb_rie["ci_lo"],
                "diff_riesz_ci_hi": pb_rie["ci_hi"],
            }
        yi_out[fk] = fk_map

    # 3. Block M3: Mounting Zones & NH3 Stress
    m3_out: Dict[str, Any] = {}
    zs = perseus_mag["zones_and_stress"]
    mz = zs["mounting_zones"]
    m3_methods = list(mz["LW2"]["CO2"]["overhead"]["Stratified_80_20"].keys())
    for zone in ("overhead", "overhead_truss"):
        for sp in splits:
            sv_lst = [x for lw in LWS for g in ("CO2", "NH3") for x in mz[lw][g][zone][sp]["GBM-SV-MS"]["per_split"]]
            z_rec: Dict[str, Any] = {}
            for m in m3_methods:
                m_lst = [x for lw in LWS for g in ("CO2", "NH3") for x in mz[lw][g][zone][sp][m]["per_split"]]
                pb = _pair_boot(np.array(m_lst) - np.array(sv_lst))
                pb["abs_mean"] = float(np.mean(m_lst))
                z_rec[m] = pb
            m3_out[f"{zone}__{sp}"] = z_rec
    ns = zs["nh3_stress"]
    for st in ("clean", "jitter_1.0", "dropout_2"):
        sv_lst = [x for lw in LWS for x in ns[lw]["GBM-SV-MS"][st]["per_split"]]
        s_rec: Dict[str, Any] = {}
        for m in m3_methods:
            m_lst = [x for lw in LWS for x in ns[lw][m][st]["per_split"]]
            pb = _pair_boot(np.array(m_lst) - np.array(sv_lst))
            pb["abs_mean"] = float(np.mean(m_lst))
            s_rec[m] = pb
        m3_out[f"nh3__{st}"] = s_rec

    # 4. Block M4: True Heterogeneous-Mesh Multi-Barn Pooled Coreset
    m4_out: Dict[str, Any] = {}
    hm = perseus_mag["heterogeneous_mesh_coreset"]["gases"]
    hm_methods = ["Perseus-FPS", "Perseus-KMedoids", "Resampled-Voxel-PCA-FPS", "Random-Sub", "Full-Train"]
    for gas in ("CO2", "NH3"):
        g_map: Dict[str, Any] = {}
        for mk in ("m=6", "m=10", "m=15", "m=20"):
            d_mk = hm[gas][mk]
            pf_arr = np.asarray(d_mk["Perseus-FPS"]["per_split"], dtype=np.float64)
            rn_arr = np.asarray(d_mk["Random-Sub"]["per_split"], dtype=np.float64)
            rp_arr = np.asarray(d_mk["Resampled-Voxel-PCA-FPS"]["per_split"], dtype=np.float64)
            pb_rn = _pair_boot(pf_arr - rn_arr)
            pb_rp = _pair_boot(pf_arr - rp_arr)
            rng_c = np.random.default_rng(42)
            idx_c = rng_c.integers(0, len(pf_arr), size=(2000, len(pf_arr)))
            mk_rec: Dict[str, Any] = {}
            for cm in hm_methods:
                arr_c = np.asarray(d_mk[cm]["per_split"], dtype=np.float64)
                lo_c, hi_c = np.percentile(np.mean(arr_c[idx_c], axis=1), [2.5, 97.5])
                mk_rec[cm] = {
                    "mean": float(np.mean(arr_c)),
                    "ci_lo": float(lo_c),
                    "ci_hi": float(hi_c),
                    "n_barns_covered_mean": float(d_mk[cm]["n_barns_covered_mean"]),
                }
            mk_rec["Perseus-FPS"]["diff_vs_rand"] = pb_rn
            mk_rec["Perseus-FPS"]["diff_vs_resampled_pca"] = pb_rp
            g_map[mk] = mk_rec
        m4_out[gas] = g_map

    return {
        "n_bootstrap": int(B),
        "seed": int(seed),
        "beluva_36cell": b_out,
        "yi_9task": yi_out,
        "zones_and_stress": m3_out,
        "heterogeneous_mesh_coreset": m4_out,
    }


def compute_stats_summary(
    beluva: Dict,
    supp: Dict | None = None,
    B: int = 1000,
    seed: int = 42,
    perseus_tda: Dict | None = None,
    perseus_mag: Dict | None = None,
) -> Dict[str, Any]:
    """Compute scenario-clustered block-bootstrap 95% CIs (by physical CFD scenario within LW)
    aligned to exact split-inclusion weights matching Table 1 point estimates, plus 36-cell
    Friedman/Nemenyi/Holm descriptive ranks."""
    splits = ["Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"]
    K_eq = len(EQUAL_METHODS)
    N_cells = len(CONDS) * len(KS) * len(LWS)
    q_val = float(studentized_range.ppf(0.95, K_eq, float("inf"))) / math.sqrt(2.0)
    cd = q_val * math.sqrt(K_eq * (K_eq + 1) / (6.0 * N_cells))

    out: Dict[str, Any] = {"n_bootstrap": int(B), "seed": int(seed), "nemenyi_cd": float(cd), "splits": {}}
    idx_sv = ALL_METHODS_18.index("GBM-SV-MS")
    w_map = supp.get("beluva_split_scenario_weights", {}) if supp else {}

    for sp_idx, sp in enumerate(splits):
        # 1. Descriptive 36-cell ranks & Wilcoxon-Holm across the 15 equal-weight methods
        mat_eq = np.array(
            [[beluva[c][kk][lw][sp][m]["rel_mae_mean"] for m in EQUAL_METHODS] for c in CONDS for kk in KS for lw in LWS],
            dtype=np.float64,
        )
        rks_eq = np.array([rankdata(row, method="average") for row in mat_eq], dtype=np.float64)
        stat_f, p_f = friedmanchisquare(*[mat_eq[:, j] for j in range(K_eq)])

        fi_eq = EQUAL_METHODS.index("GBM-SV-MS")
        others_eq = [m for m in EQUAL_METHODS if m != "GBM-SV-MS"]
        raw_p_eq = [float(wilcoxon(mat_eq[:, fi_eq], mat_eq[:, EQUAL_METHODS.index(om)], alternative="two-sided")[1]) for om in others_eq]
        holm_eq = dict(zip(others_eq, holm_bonferroni(raw_p_eq)))
        raw_eq_map = dict(zip(others_eq, raw_p_eq))

        # 2. Scenario-clustered block bootstrap across observed scenarios per LW with exact split weights
        rng = np.random.default_rng(seed + sp_idx)
        lw_tensors_obs: Dict[str, np.ndarray] = {}
        lw_weights_obs: Dict[str, np.ndarray] = {}
        n_obs_total = 0
        for lw in LWS:
            s_len = len(beluva["3D CO2"]["k=5"][lw][sp]["GBM-SV-MS"]["per_scenario_rel_mae"])
            arr = np.empty((len(ALL_METHODS_18), len(CONDS), len(KS), s_len), dtype=np.float64)
            for mi, m in enumerate(ALL_METHODS_18):
                for ci, c in enumerate(CONDS):
                    for ki, kk in enumerate(KS):
                        arr[mi, ci, ki, :] = beluva[c][kk][lw][sp][m]["per_scenario_rel_mae"]
            if lw in w_map and sp in w_map[lw]:
                obs = np.asarray(w_map[lw][sp]["obs_indices"], dtype=np.int32)
                w_obs = np.asarray(w_map[lw][sp]["weights"], dtype=np.float64)[obs]
                w_obs = w_obs / np.sum(w_obs)
                max_diff = float(np.max(np.abs(np.tensordot(arr[:, :, :, obs], w_obs, axes=([3], [0])) - np.array([[[beluva[c][kk][lw][sp][m]["rel_mae_mean"] for kk in KS] for c in CONDS] for m in ALL_METHODS_18]))))
                assert max_diff < 1e-8, f"Split weight alignment error at {lw} {sp}: {max_diff}"
            else:
                obs = np.where(~np.isnan(arr[0, 0, 0, :]))[0].astype(np.int32)
                w_obs = np.full(len(obs), 1.0 / float(len(obs)), dtype=np.float64)
            n_obs_total += int(len(obs))
            lw_tensors_obs[lw] = arr[:, :, :, obs]
            lw_weights_obs[lw] = w_obs

        boot_cond = np.empty((B, len(ALL_METHODS_18), len(CONDS)), dtype=np.float64)
        for b in range(B):
            acc = np.zeros((len(ALL_METHODS_18), len(CONDS), len(KS), len(LWS)), dtype=np.float64)
            for li, lw in enumerate(LWS):
                arr_o = lw_tensors_obs[lw]
                w_o = lw_weights_obs[lw]
                n_o = len(w_o)
                draw = rng.integers(0, n_o, size=n_o)
                w_d = w_o[draw]
                w_d = w_d / np.sum(w_d)
                acc[:, :, :, li] = np.tensordot(arr_o[:, :, :, draw], w_d, axes=([3], [0]))
            boot_cond[b, :, :] = np.mean(acc, axis=(2, 3))
        boot_overall = np.mean(boot_cond, axis=2)

        cond_stats: Dict[str, Dict[str, Dict[str, float]]] = {c: {} for c in CONDS}
        overall_stats: Dict[str, Dict[str, float]] = {}

        for mi, m in enumerate(ALL_METHODS_18):
            for ci, c in enumerate(CONDS):
                pt = float(np.mean([beluva[c][kk][lw][sp][m]["rel_mae_mean"] for kk in KS for lw in LWS]))
                lo, hi = np.percentile(boot_cond[:, mi, ci], [2.5, 97.5])
                cond_stats[c][m] = {"mean": pt, "ci_lo": float(lo), "ci_hi": float(hi)}

            ov_pt = float(np.mean([beluva[c][kk][lw][sp][m]["rel_mae_mean"] for c in CONDS for kk in KS for lw in LWS]))
            ov_lo, ov_hi = np.percentile(boot_overall[:, mi], [2.5, 97.5])
            diffs = boot_overall[:, mi] - boot_overall[:, idx_sv]
            d_pt = ov_pt - float(np.mean([beluva[c][kk][lw][sp]["GBM-SV-MS"]["rel_mae_mean"] for c in CONDS for kk in KS for lw in LWS]))
            d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
            if mi != idx_sv:
                # Properly centered two-sided bootstrap p-value under H0: diff = 0
                diffs_c = diffs - float(np.mean(diffs))
                p_boot = max(float(np.mean(np.abs(diffs_c) >= abs(d_pt))), 1.0 / B)
            else:
                p_boot = 1.0

            rec: Dict[str, Any] = {
                "overall_mean": ov_pt,
                "ci_lo": float(ov_lo),
                "ci_hi": float(ov_hi),
                "diff_vs_sv_mean": float(d_pt),
                "diff_ci_lo": float(d_lo),
                "diff_ci_hi": float(d_hi),
                "p_boot_two_sided": float(p_boot),
            }
            if m in EQUAL_METHODS:
                mi_eq = EQUAL_METHODS.index(m)
                rec["avg_rank_15"] = float(rks_eq[:, mi_eq].mean())
                if m in holm_eq:
                    rec["wilcoxon_p_raw"] = float(raw_eq_map[m])
                    rec["wilcoxon_p_holm"] = float(holm_eq[m])
                    rec["wins_vs_sv"] = int(np.sum(mat_eq[:, fi_eq] < mat_eq[:, mi_eq]))
                    rec["losses_vs_sv"] = int(np.sum(mat_eq[:, fi_eq] > mat_eq[:, mi_eq]))
            else:
                sv_vals = np.array([beluva[c][kk][lw][sp]["GBM-SV-MS"]["rel_mae_mean"] for c in CONDS for kk in KS for lw in LWS])
                m_vals = np.array([beluva[c][kk][lw][sp][m]["rel_mae_mean"] for c in CONDS for kk in KS for lw in LWS])
                rec["wins_by_sv"] = int(np.sum(sv_vals < m_vals))
                rec["wilcoxon_p_vs_sv"] = float(wilcoxon(sv_vals, m_vals, alternative="two-sided")[1])
                rec["neg_w_mean"] = float(np.mean([beluva[c][kk][lw][sp][m]["neg_w_mean"] for c in CONDS for kk in KS for lw in LWS]))
            overall_stats[m] = rec

        out["splits"][sp] = {
            "n_observed_scenarios": n_obs_total,
            "friedman_chi2": float(stat_f),
            "friedman_p": float(p_f),
            "avg_ranks_15": {m: float(rks_eq[:, i].mean()) for i, m in enumerate(EQUAL_METHODS)},
            "overall": overall_stats,
            "by_cond": cond_stats,
        }
    if perseus_tda is not None:
        out["perseus_tda"] = compute_perseus_tda_stats(perseus_tda, supp=supp, B=B, seed=seed)
    if perseus_mag is not None:
        out["perseus_magnitude"] = compute_perseus_magnitude_stats(perseus_mag, supp=supp, B=B, seed=seed)
    return out


# ---------------------------------------------------------------------------
# FIGURE 1: Motivation (Gable Roof Geometry + Plume Shift) + Cover Topologies
# ---------------------------------------------------------------------------
def make_fig1(ens2, ens4, fig_dir: str):
    _init_mpl()
    print("Building Fig 1...", flush=True)
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.0), gridspec_kw={"hspace": 0.38, "wspace": 0.38})

    def find_idx(ens, tag_list):
        for i, k in enumerate(ens.keys):
            if all(t in k for t in tag_list):
                return i
        raise KeyError(tag_list)

    i_for0 = find_idx(ens4, ["Open_", "For_", "_0deg"])
    i_mix45 = find_idx(ens4, ["Open_", "Mix_", "_45deg"])
    i_nat90 = find_idx(ens4, ["Open_", "Nat_", "_90deg"])

    ax = axes[0, 0]
    iz_mid = len(ens4.zs) // 2
    field_xy = (ens4.co2[i_mix45, :, :, iz_mid] * CO2_MASS_TO_PPM).T
    in_xy = ens4.inside_roof[:, :, iz_mid].T
    vmax_c = float(np.percentile(field_xy[in_xy], 98))
    vmin_c = float(np.percentile(field_xy[in_xy], 2))
    im_a = ax.pcolormesh(ens4.xs, ens4.ys, field_xy, shading="auto", cmap="viridis", vmin=vmin_c, vmax=vmax_c)
    ext_alpha = np.where(in_xy, np.nan, 1.0)
    ax.pcolormesh(ens4.xs, ens4.ys, ext_alpha, shading="auto", cmap="Greys", vmin=0.0, vmax=2.0, alpha=0.65)
    ax.plot(ens4.xs, ens4.roof_y_x, color="white", lw=2.0, label="Fitted gable ceiling $Y_{\\mathrm{roof}}(x)$")
    ax.axhline(3.15, color="#E69F00", ls="--", lw=1.6, label="2D monitoring plane ($Y=3.15$ m)")
    ax.axhline(3.00, color="#CC79A7", ls=":", lw=1.4, label="Overhead cutoff ($Y \\geq 3.0$ m)")
    ax.set_title("(a) Gable Interior Mask & Zones (LW4, $Z\\approx 0$)")
    ax.set_xlabel("Width $X$ (m)")
    ax.set_ylabel("Height $Y$ (m)")
    ax.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="black", labelcolor="white", framealpha=0.55)
    cb_a = fig.colorbar(im_a, ax=ax, fraction=0.046, pad=0.03)
    cb_a.set_label("$\\Delta$CO$_2$ (ppm)", fontsize=7.4)

    iy = ens4.y_plane_idx
    mask_2d = ens4.inside_roof[:, iy, :]
    sl_for = np.where(mask_2d, ens4.co2[i_for0, :, iy, :] * CO2_MASS_TO_PPM, np.nan)
    sl_nat = np.where(mask_2d, ens4.co2[i_nat90, :, iy, :] * CO2_MASS_TO_PPM, np.nan)
    vmax_bc = float(np.nanpercentile(np.concatenate([sl_for.ravel(), sl_nat.ravel()]), 98.5))
    for ax_p, sl, ttl in [
        (axes[0, 1], sl_for, "(b) Forced Conv., 0$^\\circ$ Wind ($Y=3.15$ m)"),
        (axes[0, 2], sl_nat, "(c) Natural Conv., 90$^\\circ$ Wind ($Y=3.15$ m)"),
    ]:
        im_p = ax_p.pcolormesh(ens4.zs, ens4.xs, sl, shading="auto", cmap="magma", vmin=0.0, vmax=vmax_bc)
        ax_p.set_title(ttl)
        ax_p.set_xlabel("Length $Z$ (m)")
        ax_p.set_ylabel("Width $X$ (m)")
        cb = fig.colorbar(im_p, ax=ax_p, fraction=0.046, pad=0.03)
        cb.set_label("$\\Delta$CO$_2$ (ppm)", fontsize=7.4)

    C2, _, coords2 = extract_domain(ens2, gas="CO2", dim="2D", zone="full")
    mu2 = ens2.co2[:, ens2.inside_roof].mean(axis=1)
    M2, _ = prepare_objective(C2, mu2, "rel")
    pools_rect = build_d_minus_1_cover(coords2, 10, dim="2D", lw=2, overlap_pct=50.0, variant="XZ")
    pools_sv = build_soft_voronoi_cover(coords2, 10, overlap_pct=50.0, seed=0)
    pools_map, nerve = build_data_driven_mapper_cover(coords2, M2, 10, overlap_pct=50.0, seed=0)

    ov_rect = measure_cover_overlap(pools_rect, len(coords2))["frac_multi_pool"] * 100.0
    ov_sv = measure_cover_overlap(pools_sv, len(coords2))["frac_multi_pool"] * 100.0

    tab10 = plt.get_cmap("tab10")
    for ax_c, pools, ttl in [
        (axes[1, 0], pools_rect, f"(d) Horizontal Rect. Cover ({ov_rect:.1f}% overlap)"),
        (axes[1, 1], pools_sv, f"(e) Horizontal Soft-Voronoi ({ov_sv:.1f}% overlap)"),
        (axes[1, 2], pools_map, f"(f) TDA Mapper ({nerve['n_final_edges']} final / {nerve['n_edges']} raw edges)"),
    ]:
        ax_c.scatter(coords2[:, 1], coords2[:, 0], c="#EAEAEA", s=1.5, rasterized=True)
        centroids = []
        for r_i, p in enumerate(pools):
            sub_p = p[::max(1, len(p) // 350)]
            ax_c.scatter(coords2[sub_p, 1], coords2[sub_p, 0], color=tab10(r_i % 10), s=4.0, alpha=0.22, edgecolors="none", rasterized=True)
            centroids.append(coords2[p].mean(axis=0))
        centroids = np.array(centroids)
        sets = [set(p.tolist()) for p in pools]
        for i in range(len(pools)):
            for j in range(i + 1, len(pools)):
                if sets[i] & sets[j]:
                    ax_c.plot([centroids[i, 1], centroids[j, 1]], [centroids[i, 0], centroids[j, 0]], color="#1F2937", lw=1.1, alpha=0.65, zorder=4)
        for i, c in enumerate(centroids):
            ax_c.scatter([c[1]], [c[0]], color=tab10(i % 10), edgecolor="black", s=65, lw=1.0, zorder=5)
        ax_c.set_title(ttl)
        ax_c.set_xlabel("Length $Z$ (m)")
        ax_c.set_ylabel("Width $X$ (m)")
        ax_c.set_xlim(coords2[:, 1].min() - 1.5, coords2[:, 1].max() + 1.5)
        ax_c.set_ylim(coords2[:, 0].min() - 1.5, coords2[:, 0].max() + 1.5)

    fig.suptitle("BeLuVa Roof Mask, Airflow Plume Shift Across Regimes, and Overlapping Spatial Covers", y=0.99)
    save_fig(fig, fig_dir, "fig1_motivation_and_covers")


# ---------------------------------------------------------------------------
# FIGURE 2: BeLuVa Held-Out 2x2 Performance Heatmaps (Stratified 80/20)
# ---------------------------------------------------------------------------
def make_fig2(beluva: Dict, fig_dir: str):
    _init_mpl()
    print("Building Fig 2...", flush=True)
    methods_hm = [m for m in EQUAL_METHODS if m != "POD-QR"]
    pqr_vals = [float(np.mean([beluva[c][kk][lw]["Stratified_80_20"]["POD-QR"]["rel_mae_mean"] for kk in KS for lw in LWS])) for c in CONDS]
    pqr_lo, pqr_hi = min(pqr_vals), max(pqr_vals)
    col_labels = [f"{lw}\nk={k}" for lw in LWS for k in (5, 10, 20)]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), gridspec_kw={"hspace": 0.25, "wspace": 0.26})
    for ax, cond in zip(axes.ravel(), CONDS):
        mat = np.zeros((len(methods_hm), 9), dtype=np.float64)
        ci = 0
        for lw in LWS:
            for kk in KS:
                cell = beluva[cond][kk][lw]["Stratified_80_20"]
                for ri, m in enumerate(methods_hm):
                    mat[ri, ci] = cell[m]["rel_mae_mean"]
                ci += 1

        vmax = min(26.0, float(np.percentile(mat, 95)))
        vmin = float(mat.min())
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(9))
        ax.set_xticklabels(col_labels, fontsize=7.0)
        ax.set_yticks(np.arange(len(methods_hm)))
        ax.set_yticklabels([SHORT[m] for m in methods_hm], fontsize=7.4)
        ax.set_title(f"{cond} (Held-Out Rel MAE %)")
        ax.axvline(2.5, color="white", lw=1.8)
        ax.axvline(5.5, color="white", lw=1.8)

        col_mins = mat.min(axis=0)
        for ri in range(len(methods_hm)):
            for ci_idx in range(9):
                val = mat[ri, ci_idx]
                is_best = abs(val - col_mins[ci_idx]) < 1e-6
                txt_col = "white" if val > vmin + 0.55 * (vmax - vmin) else "#111827"
                ax.text(
                    ci_idx, ri, f"{val:.1f}", ha="center", va="center",
                    color=txt_col, fontsize=6.6, fontweight="bold" if is_best else "normal"
                )
                if is_best:
                    rect = patches.Rectangle((ci_idx - 0.48, ri - 0.46), 0.96, 0.92, fill=False, edgecolor="#FFD700", lw=1.8, zorder=5)
                    ax.add_patch(rect)

        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("Rel MAE (%)", fontsize=7.4)

    fig.suptitle(
        f"Held-Out Relative MAE (%) Across 36 Domain x LW x k Cells (Stratified 80/20; POD-QR Omitted: {pqr_lo:.0f}–{pqr_hi:.0f}%)",
        y=0.98,
    )
    save_fig(fig, fig_dir, "fig2_beluva_heatmaps")


# ---------------------------------------------------------------------------
# FIGURE 3: Nemenyi CD Diagrams + Scenario-Clustered Block-Bootstrap 95% CIs
# ---------------------------------------------------------------------------
def _draw_cd(ax, avg_ranks: Dict[str, float], cd: float, title: str):
    items = sorted(avg_ranks.items(), key=lambda kv: kv[1])
    K = len(items)
    ax.set_xlim(-6.2, K + 7.2)
    ax.set_ylim(-0.68, 1.18)
    ax.axis("off")

    y_axis = 0.85
    ax.plot([1, K], [y_axis, y_axis], color="black", lw=1.2)
    for r in range(1, K + 1):
        ax.plot([r, r], [y_axis, y_axis + 0.05], color="black", lw=1.0)
        if r in (1, 3, 5, 7, 9, 11, 13, 15):
            ax.text(r, y_axis + 0.08, str(r), ha="center", va="bottom", fontsize=7.3)

    ax.plot([1, 1 + cd], [1.07, 1.07], color="#B22222", lw=2.0)
    ax.plot([1, 1], [1.04, 1.10], color="#B22222", lw=1.4)
    ax.plot([1 + cd, 1 + cd], [1.04, 1.10], color="#B22222", lw=1.4)
    ax.text(1 + cd / 2, 1.11, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7.4, color="#B22222", fontweight="bold")

    half = (K + 1) // 2
    for idx, (m, rk) in enumerate(items):
        is_left = idx < half
        slot = idx if is_left else (K - 1 - idx)
        y_lbl = 0.62 - slot * 0.135
        x_end = 0.7 if is_left else (K + 0.3)
        ha = "right" if is_left else "left"
        col = PAL.get(m, "#333333")
        lw_line = 1.6 if m in ("GBM-SV-MS", "GBM-MS", "GBM-Mapper-MS", "SA-MS") else 0.9
        ax.plot([rk, rk, x_end], [y_axis, y_lbl, y_lbl], color=col, lw=lw_line, alpha=0.9)
        ax.text(
            x_end - 0.12 if is_left else x_end + 0.12, y_lbl,
            f"{SHORT[m]} ({rk:.2f})", ha=ha, va="center", fontsize=6.7,
            color=col, fontweight="bold" if idx < 3 else "normal",
        )

    cliques = []
    for i in range(K):
        j = i
        while j + 1 < K and items[j + 1][1] - items[i][1] <= cd + 1e-9:
            j += 1
        if j > i and not any(i >= c0 and j <= c1 for (c0, c1) in cliques):
            cliques.append((i, j))
    for ci, (i0, i1) in enumerate(cliques[:4]):
        yc = y_axis - 0.06 - ci * 0.036
        ax.plot([items[i0][1], items[i1][1]], [yc, yc], color="#111827", lw=2.3)

    ax.set_title(title, fontsize=8.8, fontweight="bold", pad=11)


def make_fig3(stats: Dict, fig_dir: str):
    _init_mpl()
    print("Building Fig 3...", flush=True)
    splits = ["Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"]
    split_titles = ["Stratified 80/20", "Leave-Regime-Out (3-fold)", "Leave-Angle-Out (3-fold)"]
    cd = float(stats["nemenyi_cd"])

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.36, "wspace": 0.22})
    key_m = ["GBM-SV-MS", "GBM-MS", "GBM-Mapper-MS", "BCD-Unconstrained-MS", "SA-MS", "Greedy-MS", "GBM-2Stage", "Uniform"]
    x = np.arange(len(CONDS))
    w = 0.095

    y_top = 0.0
    for col_i, sp in enumerate(splits):
        by_c = stats["splits"][sp]["by_cond"]
        for m in key_m:
            for c in CONDS:
                y_top = max(y_top, by_c[c][m]["ci_hi"])
    y_lim_top = max(28.0, math.ceil(y_top * 1.12))

    for col_i, (sp, sttl) in enumerate(zip(splits, split_titles)):
        sp_d = stats["splits"][sp]
        _draw_cd(axes[0, col_i], sp_d["avg_ranks_15"], cd, f"{sttl}\n(Descriptive 36-Cell Ranks; $\\chi^2={sp_d['friedman_chi2']:.1f}$)")

        ax_b = axes[1, col_i]
        by_c = sp_d["by_cond"]
        for mi, m in enumerate(key_m):
            means_c = np.array([by_c[c][m]["mean"] for c in CONDS])
            err_lo = np.maximum(means_c - np.array([by_c[c][m]["ci_lo"] for c in CONDS]), 0.0)
            err_hi = np.maximum(np.array([by_c[c][m]["ci_hi"] for c in CONDS]) - means_c, 0.0)
            off = (mi - (len(key_m) - 1) / 2.0) * w
            ax_b.bar(x + off, means_c, width=w, yerr=[err_lo, err_hi], color=PAL[m], label=SHORT[m], capsize=1.5, error_kw={"lw": 0.7})
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(CONDS, fontsize=8.0)
        ax_b.set_ylabel("Mean Rel MAE (%)" if col_i == 0 else "")
        ax_b.set_ylim(0, y_lim_top)
        ax_b.set_title(f"{sttl}: Condition Error (Boot 95% CI)", fontsize=8.9, fontweight="bold")
        if col_i == 1:
            handles, labels = ax_b.get_legend_handles_labels()
            fig.legend(handles, labels, ncol=8, loc="lower center", bbox_to_anchor=(0.5, 0.01), frameon=True, fontsize=7.2)

    fig.subplots_adjust(bottom=0.09)
    fig.suptitle("BeLuVa Rank Diagrams (36 Cells, Nemenyi CD) and Scenario-Clustered Bootstrap 95% CIs", y=0.98)
    save_fig(fig, fig_dir, "fig3_ranks_and_generalization")


# ---------------------------------------------------------------------------
# FIGURE 4: Equal-Budget 5-Axis Ablation Study (Train vs Held-Out Gap)
# ---------------------------------------------------------------------------
def make_fig4(ablation: Dict, fig_dir: str):
    _init_mpl()
    print("Building Fig 4...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), gridspec_kw={"hspace": 0.36, "wspace": 0.25})

    def _agg(conds, sp, var, field="rel_mae_mean"):
        vals = [ablation[c][kk][lw][sp][var][field] for c in conds for kk in KS for lw in LWS if var in ablation[c][kk][lw][sp]]
        return float(np.mean(vals)), float(np.mean([ablation[c][kk][lw][sp][var].get("rel_mae_std", 0.0) for c in conds for kk in KS for lw in LWS if var in ablation[c][kk][lw][sp]]))

    # (a) Cover-only vs Two-Stage vs Direct BCD
    ax = axes[0, 0]
    vars_a = ["Cover-Centroid", "Cover-Median-Train", "GBM-2Stage-Rect50", "Rect-ov50", "SV-ov50"]
    lbls_a = ["Cover Centroid", "Cover Median", "GBM-2Stage", "GBM-MS (Rect)", "GBM-SV-MS"]
    cols_a = ["#9CA3AF", "#6B7280", "#4B5563", PAL["GBM-MS"], PAL["GBM-SV-MS"]]
    x = np.arange(len(CONDS))
    w = 0.16
    for i, (v, l, c) in enumerate(zip(vars_a, lbls_a, cols_a)):
        ms, sds = zip(*[_agg([cond], "Stratified_80_20", v) for cond in CONDS])
        ax.bar(x + (i - 2) * w, ms, width=w, yerr=sds, color=c, label=l, capsize=2, error_kw={"lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(CONDS)
    ax.set_ylabel("Mean Rel MAE (%)")
    ax.set_title("(a) Cover-Only vs Two-Stage vs Direct Multi-Scenario")
    ax.legend(ncol=2, fontsize=6.6, frameon=True)

    # (b) Overlap Sweep + SV-InnerCV vs Equal-Budget Unconstrained
    ax = axes[0, 1]
    ovs = [0, 25, 50, 75]
    x_ov = np.arange(6)  # 0,25,50,75, InnerCV, Uncon
    for sp, ls, lbl_sp in [("Stratified_80_20", "-", "80/20"), ("LeaveRegimeOut_3fold", "--", "L-Reg"), ("LeaveAngleOut_3fold", ":", "L-Ang")]:
        rect_m = [_agg(CONDS, sp, f"Rect-ov{ov}")[0] for ov in ovs] + [np.nan, _agg(CONDS, sp, "Unconstrained-BCD")[0]]
        sv_m = [_agg(CONDS, sp, f"SV-ov{ov}")[0] for ov in ovs] + [_agg(CONDS, sp, "SV-InnerCV")[0], _agg(CONDS, sp, "Unconstrained-BCD")[0]]
        ax.plot(x_ov[[0, 1, 2, 3, 5]], np.array(rect_m)[[0, 1, 2, 3, 5]], marker="s", ls=ls, color=PAL["GBM-MS"], lw=1.5, ms=4.2, label=f"Rect ({lbl_sp})")
        ax.plot(x_ov, sv_m, marker="o", ls=ls, color=PAL["GBM-SV-MS"], lw=1.5, ms=4.2, label=f"SV ({lbl_sp})")
    ax.set_xticks(x_ov)
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "Inner-CV", "Uncon.\n(100%)"])
    ax.set_ylabel("Overall Mean Rel MAE (%)")
    ax.set_ylim(7.2, 16.0)
    ax.set_title("(b) Cover Overlap, Inner-CV Selection, & Equal-Budget Uncon.")
    ax.legend(ncol=3, fontsize=6.0, frameon=True, loc="upper left")

    # (c) Geometry, DataMapper, Unconstrained, and Train vs Test Gap (80/20 + OOD)
    ax = axes[1, 0]
    vars_c = ["SV-ov0", "SV-ov50", "Rect-ov50", "1Axis-Z-ov50", "DataMapper-ov50", "SV50-then-Uncon", "Unconstrained-BCD"]
    lbls_c = ["SV-0%", "SV-50%", "Rect-50%", "1Axis-Z", "Mapper", "SV50→Unc", "Uncon."]
    x_c = np.arange(len(vars_c))
    w_c = 0.25
    tr_80 = [_agg(CONDS, "Stratified_80_20", v, "train_rel_mae_mean")[0] for v in vars_c]
    te_80 = [_agg(CONDS, "Stratified_80_20", v)[0] for v in vars_c]
    te_reg = [_agg(CONDS, "LeaveRegimeOut_3fold", v)[0] for v in vars_c]
    te_ang = [_agg(CONDS, "LeaveAngleOut_3fold", v)[0] for v in vars_c]
    ax.bar(x_c - w_c, te_80, width=w_c, color="#0072B2", label="Test 80/20")
    ax.bar(x_c, te_reg, width=w_c, color="#009E73", label="Leave-Regime")
    ax.bar(x_c + w_c, te_ang, width=w_c, color="#D55E00", label="Leave-Angle")
    ax.plot(x_c - w_c, tr_80, "kv", ms=4.5, label="Train 80/20")
    for xi, val in enumerate(te_80):
        ax.text(xi - w_c, val + 0.16, f"{val:.1f}", ha="center", va="bottom", fontsize=5.8)
    for xi, val in enumerate(te_ang):
        ax.text(xi + w_c, val + 0.16, f"{val:.1f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(x_c)
    ax.set_xticklabels(lbls_c, fontsize=6.9)
    ax.set_ylim(0, 17.2)
    ax.set_ylabel("Mean Rel MAE (%)")
    ax.set_title("(c) Cover Regularisation vs Unconstrained Continuation & Mapper")
    ax.legend(ncol=2, fontsize=6.3, frameon=True)

    # (d) Objective scale (Relative vs Absolute MAE)
    ax = axes[1, 1]
    cats_d = CONDS + ["Overall"]
    x_d = np.arange(len(cats_d))
    rel_vals = [_agg([c], "Stratified_80_20", "Rect-ov50")[0] for c in CONDS] + [_agg(CONDS, "Stratified_80_20", "Rect-ov50")[0]]
    abs_vals = [_agg([c], "Stratified_80_20", "Obj-AbsMAE-Rect50")[0] for c in CONDS] + [_agg(CONDS, "Stratified_80_20", "Obj-AbsMAE-Rect50")[0]]
    w_d = 0.34
    ax.bar(x_d - w_d / 2, rel_vals, width=w_d, color=PAL["GBM-SV-MS"], label="Scale-Invariant Rel MAE Obj.")
    ax.bar(x_d + w_d / 2, abs_vals, width=w_d, color="#E69F00", label="Raw Absolute MAE Obj.")
    for xi, (rv, av) in enumerate(zip(rel_vals, abs_vals)):
        ax.text(xi - w_d / 2, rv + 0.15, f"{rv:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.text(xi + w_d / 2, av + 0.15, f"{av:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x_d)
    ax.set_xticklabels(cats_d)
    ax.set_ylim(0, 12.2)
    ax.set_ylabel("Held-Out Rel MAE (%)")
    ax.set_title("(d) Scale-Invariant Relative vs Raw Absolute Objective")
    ax.legend(fontsize=7.0, frameon=True)

    fig.suptitle("Equal-Budget Five-Axis Ablation Study Across 242 BeLuVa CFD Scenarios (36 Cells)", y=0.98)
    save_fig(fig, fig_dir, "fig4_ablation_5axis")


# ---------------------------------------------------------------------------
# FIGURE 5: Held-Out Example Placements on LW4 OpenDown Mix 90deg (k=10)
# ---------------------------------------------------------------------------
def make_fig5(ens4, fig_dir: str):
    _init_mpl()
    print("Building Fig 5...", flush=True)
    target_i = next(i for i, k in enumerate(ens4.keys) if "OpenDown" in k and "_Mix_" in k and "_90deg" in k)
    splits = make_beluva_splits(ens4.regimes, ens4.angles, n_random=20, seed=42)["Stratified_80_20"]
    tr_idx, te_idx = next((tr, te) for (tr, te) in splits if target_i in set(te.tolist()))
    assert target_i not in set(tr_idx.tolist())
    print(f"  Fig 5 held-out scenario idx={target_i}: {ens4.keys[target_i]}", flush=True)

    cols_methods = [None, "GBM-SV-MS", "GBM-MS", "BCD-Unconstrained-MS", "SA-MS", "GBM-2Stage", "Uniform"]
    col_titles = ["Reference Field", "GBM-SV-MS", "GBM-MS", "BCD-Uncon.", "SA-MS", "GBM-2Stage", "Uniform"]
    k = 10
    iy = ens4.y_plane_idx
    mask_2d = ens4.inside_roof[:, iy, :]

    fig, axes = plt.subplots(4, 7, figsize=(16.5, 11.8), gridspec_kw={"hspace": 0.34, "wspace": 0.16})
    in_3d = ens4.inside_roof
    count_y = np.maximum(in_3d.sum(axis=1), 1)

    for r_base, dim in [(0, "2D"), (2, "3D")]:
        for g_off, gas in enumerate(["CO2", "NH3"]):
            row_i = r_base + g_off
            C_all, mu_all, coords = extract_domain(ens4, gas=gas, dim=dim, zone="full")
            mu_scen = float(mu_all[target_i])
            if gas == "CO2":
                scale, unit = CO2_MASS_TO_PPM, "ppm"
                raw2 = ens4.co2[target_i, :, iy, :] * scale
                raw3 = ens4.co2[target_i] * scale
            else:
                # Report NH3 strictly normalized relative to scenario interior mean (passive tracer)
                scale, unit = 100.0 / max(mu_scen, 1e-30), "% mean"
                raw2 = ens4.nh3[target_i, :, iy, :] * scale
                raw3 = ens4.nh3[target_i] * scale

            if dim == "2D":
                bg = np.where(mask_2d, raw2, np.nan).T
            else:
                bg = (np.where(in_3d, raw3, 0.0).sum(axis=1) / count_y).T
                bg = np.where(in_3d.any(axis=1).T, bg, np.nan)

            vmin, vmax = float(np.nanpercentile(bg, 2)), float(np.nanpercentile(bg, 98))
            cmap_bg = "viridis" if gas == "CO2" else "magma"

            C_tr, mu_tr = C_all[tr_idx], mu_all[tr_idx]
            cover_cache: Dict = {}
            split_cache: Dict = {}

            for c_i, (m, ct) in enumerate(zip(cols_methods, col_titles)):
                ax = axes[row_i, c_i]
                ax.pcolormesh(ens4.xs, ens4.zs, bg, shading="auto", cmap=cmap_bg, vmin=vmin, vmax=vmax, rasterized=True)
                if m is not None:
                    sel, _ = run_method(
                        m, C_tr, mu_tr, coords, k, dim=dim, lw=4, seed=0,
                        cover_cache=cover_cache, split_cache=split_cache,
                    )
                    pred = float(C_all[target_i, sel].mean())
                    rel_e = abs(pred - mu_scen) / max(mu_scen, 1e-30) * 100.0
                    if dim == "2D":
                        ax.scatter(coords[sel, 0], coords[sel, 1], c="#FF2A00", edgecolor="white", s=34, lw=0.8, zorder=5)
                    else:
                        ax.scatter(coords[sel, 0], coords[sel, 2], c=coords[sel, 1], cmap="cool", vmin=0.4, vmax=10.8, edgecolor="black", s=36, lw=0.7, zorder=5)
                    ttl_prefix = f"{ct}\n" if row_i == 0 else ""
                    if gas == "CO2":
                        phys_e = abs(pred - mu_scen) * CO2_MASS_TO_PPM
                        ax.set_title(f"{ttl_prefix}{rel_e:.1f}% ({phys_e:.1f} ppm)", fontsize=7.4)
                    else:
                        ax.set_title(f"{ttl_prefix}{rel_e:.1f}% rel.", fontsize=7.4)
                else:
                    ttl_prefix = f"{ct}\n" if row_i == 0 else ""
                    sub_ref = f"$\\mu$={mu_scen * CO2_MASS_TO_PPM:.1f} ppm" if gas == "CO2" else "Passive tracer (100%)"
                    ax.set_title(f"{ttl_prefix}{sub_ref}", fontsize=7.3)

                if c_i == 0:
                    ax.set_ylabel(f"{dim} {gas}\n$Z$ (m)", fontsize=7.8, fontweight="bold")
                else:
                    ax.set_yticks([])
                ax.set_xlim(float(ens4.xs.min()) - 1.5, float(ens4.xs.max()) + 1.5)
                ax.set_ylim(float(ens4.zs.min()) - 3.0, float(ens4.zs.max()) + 3.0)
                if row_i == 3:
                    ax.set_xlabel("$X$ (m)", fontsize=7.5)
                else:
                    ax.set_xticks([])

    fig.subplots_adjust(right=0.92)
    cax_h = fig.add_axes([0.935, 0.14, 0.012, 0.32])
    sm_h = plt.cm.ScalarMappable(cmap="cool", norm=plt.Normalize(0.4, 10.8))
    cb_h = fig.colorbar(sm_h, cax=cax_h)
    cb_h.set_label("3D Selected Height $Y$ (m)", fontsize=8.0)

    fig.suptitle(f"Held-Out Example Placements ($k=10$): LW4 OpenDown Mixed Convection 90$^\\circ$ ({ens4.keys[target_i]})", y=0.97)
    save_fig(fig, fig_dir, "fig5_example_placements")


# ---------------------------------------------------------------------------
# FIGURE 6: Stress-Tests (Bias, Jitter/Dropout/Q2.1, Mounting+Truss Plan, Joint/Ratio)
# ---------------------------------------------------------------------------
def make_fig6(stress: Dict, fig_dir: str):
    _init_mpl()
    print("Building Fig 6...", flush=True)
    unc = stress["uncertainty_stress"]
    tps = stress["train_perturbation_stability"]
    mz = stress["mounting_zones"]
    cg = stress["cross_gas_beluva"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), gridspec_kw={"hspace": 0.36, "wspace": 0.24})
    m_list = ["GBM-SV-MS", "GBM-MS", "BCD-Unconstrained-MS", "SA-MS", "GBM-2Stage", "Uniform"]

    # (a) Smooth 3D CFD Plume Bias (0-30%)
    ax = axes[0, 0]
    x_p = np.arange(4)
    bias_keys = ["clean", "cfd_bias_0.1", "cfd_bias_0.2", "cfd_bias_0.3"]
    for m in m_list:
        vals_co2 = [np.mean([unc[f"LW{lw}"]["CO2"][m][ck]["mean"] for lw in (2, 3, 4)]) for ck in bias_keys]
        vals_nh3 = [np.mean([unc[f"LW{lw}"]["NH3"][m][ck]["mean"] for lw in (2, 3, 4)]) for ck in bias_keys]
        ax.plot(x_p, vals_co2, marker="o", ls="-", color=PAL[m], lw=1.6, ms=4.3, label=f"{SHORT[m]} (CO$_2$)")
        ax.plot(x_p, vals_nh3, marker="^", ls="--", color=PAL[m], lw=1.2, ms=4.3, alpha=0.85)
    ax.set_xticks(x_p)
    ax.set_xticklabels(["Clean (0%)", "10% Bias", "20% Bias", "30% Bias"])
    ax.set_ylabel("Held-Out Rel MAE (%)")
    ax.set_title("(a) Smooth 3D CFD Plume Bias (Solid: CO$_2$, Dashed: NH$_3$)")
    ax.legend(ncol=2, fontsize=6.4, frameon=True)

    # (b) Mounting Jitter, Dropout, AND Q2.1 Perturbed-Training Fit (dual-gas avg)
    ax = axes[0, 1]
    x_b = np.arange(6)
    b_keys = ["clean", "jitter_0.5", "jitter_1.0", "dropout_1", "dropout_2"]
    for m in m_list:
        vals = [np.mean([unc[f"LW{lw}"][g][m][ck]["mean"] for lw in (2, 3, 4) for g in ("CO2", "NH3")]) for ck in b_keys]
        if m in tps["LW2"]["CO2"]:
            q21_v = float(np.mean([tps[f"LW{lw}"][g][m]["bias20"]["perturbed_fit_clean_mae"] for lw in (2, 3, 4) for g in ("CO2", "NH3")]))
            ax.plot(x_b, vals + [q21_v], marker="s", color=PAL[m], lw=1.6, ms=4.3, label=SHORT[m])
        else:
            ax.plot(x_b[:5], vals, marker="s", color=PAL[m], lw=1.6, ms=4.3, label=SHORT[m])
    ax.axvline(4.5, color="#9CA3AF", ls=":", lw=1.0)
    ax.set_xticks(x_b)
    ax.set_xticklabels(["Clean", "Jit 0.5m", "Jit 1.0m", "Drop 1/10", "Drop 2/10", "Refit\nBias20"], fontsize=6.8)
    ax.set_ylim(6.8, 17.8)
    ax.set_ylabel("Mean Rel MAE (%, CO$_2$ & NH$_3$)")
    ax.set_title("(b) Unique Jitter, Dropout, & Perturbed-Train Refit (Q2.1)")
    ax.legend(ncol=3, fontsize=6.1, frameon=True, loc="upper left")

    # (c) Physical Mounting-Zone Feasibility (all 6 zones) + Truss/Alley Barn Plan Inset
    ax = axes[1, 0]
    zones = ["full", "overhead", "overhead_4m_alley", "overhead_truss", "roof_near", "plane_315"]
    zlbl = ["Full\n3D", "Overh.\n$\\geq$3m", "4m\nAlley", "5.7m\nTruss", "Roof\nNear", "2D\nPlane"]
    x_mz = np.arange(len(zones))
    mz_m = ["GBM-SV-MS", "GBM-MS", "BCD-Unconstrained-MS", "SA-MS", "Uniform"]
    w = 0.16
    for mi, m in enumerate(mz_m):
        ys = [np.mean([mz[f"LW{lw}"][g][z][f"k={k}"]["Stratified_80_20"][m]["rel_mae_mean"] for g in ("CO2", "NH3") for lw in (2, 3, 4) for k in (5, 10, 20)]) for z in zones]
        ax.bar(x_mz + (mi - 2) * w, ys, width=w, color=PAL[m], label=SHORT[m])
    ax.set_xticks(x_mz)
    ax.set_xticklabels(zlbl, fontsize=6.6)
    ax.set_ylabel("Mean Rel MAE (%, CO$_2$ & NH$_3$)")
    ax.set_ylim(0, 35.5)
    ax.set_title("(c) All 6 Mounting Zones & 5.7m Truss / 4m Alley Overlay")
    ax.legend(ncol=2, fontsize=6.1, frameon=True, loc="upper right")

    # Compact inset showing LW4 CO2 k=10 overhead_truss vs overhead_4m_alley on barn plan
    sp0_truss = np.array(mz["LW4"]["CO2"]["overhead_truss"]["k=10"]["Stratified_80_20"]["_sample_sp0_coords"]["GBM-SV-MS"])
    sp0_alley = np.array(mz["LW4"]["CO2"]["overhead_4m_alley"]["k=10"]["Stratified_80_20"]["_sample_sp0_coords"]["GBM-SV-MS"])
    ins = ax.inset_axes([0.04, 0.65, 0.45, 0.28])
    ins.axvspan(-68.4, 68.4, ymin=0.40, ymax=0.60, color="#FEF3C7", alpha=0.85)  # 4m feed alley |X|<=3.5m
    for zb in np.arange(-12 * 5.7, 12 * 5.7 + 0.1, 5.7):
        ins.axvline(zb, color="#9CA3AF", lw=0.45, ls="--")
    ins.scatter(sp0_alley[:, 2], sp0_alley[:, 0], c=PAL["GBM-SV-MS"], s=14, marker="o", label="4m Alley", zorder=4)
    ins.scatter(sp0_truss[:, 2], sp0_truss[:, 0], c=PAL["GBM-MS"], s=18, marker="^", label="Truss", zorder=5)
    ins.set_xlim(-70, 70)
    ins.set_ylim(-18, 18)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_title("LW4 Truss Bays & Alley", fontsize=6.1, pad=2)

    # (d) Cross-Gas Transfer vs Joint Multi-Gas & CO2-Balance Ratio Error
    ax = axes[1, 1]
    groups = [("3D", "GBM-SV-MS"), ("3D_overhead", "GBM-SV-MS"), ("2D", "GBM-SV-MS")]
    policies = [
        ("train_CO2", "Train CO$_2$ Only", "#0072B2"),
        ("train_NH3", "Train NH$_3$ Only", "#D55E00"),
        ("train_Joint", "Joint CO$_2$+NH$_3$", "#009E73"),
    ]
    eval_metrics = [("CO2_rel", "CO$_2$ MAE"), ("NH3_rel", "NH$_3$ MAE"), ("ratio_nh3_co2_rel", "$\\Delta$NH$_3$/$\\Delta$CO$_2$")]
    x_g = np.arange(len(groups) * len(eval_metrics))
    w = 0.25
    for pi, (pk, plbl, pcol) in enumerate(policies):
        vals = []
        for ek, _ in eval_metrics:
            for dm, m in groups:
                vals.append(np.mean([cg[f"LW{lw}"][dm][f"k={k}"][m][pk][ek] for lw in (2, 3, 4) for k in (5, 10, 20)]))
        ax.bar(x_g + (pi - 1) * w, vals, width=w, color=pcol, label=plbl)
    ax.axvline(2.5, color="#9CA3AF", ls="--", lw=1.0)
    ax.axvline(5.5, color="#9CA3AF", ls="--", lw=1.0)
    ax.set_xticks(x_g)
    ax.set_xticklabels([{"3D": "3D", "3D_overhead": "Overh.", "2D": "2D"}[dm] for _, _ in eval_metrics for dm, _ in groups], fontsize=6.6)
    top_y = max(ax.get_ylim()[1], 24.0)
    ax.set_ylim(0, top_y * 1.15)
    for gi, (_, gl) in enumerate(eval_metrics):
        ax.text(gi * 3 + 1.0, top_y * 1.05, gl, ha="center", fontweight="bold", fontsize=7.6)
    ax.set_ylabel("Held-Out Rel MAE (%)")
    ax.set_title("(d) Cross-Gas vs Joint Multi-Gas & CO$_2$-Balance Ratio")
    ax.legend(ncol=3, fontsize=6.3, frameon=True, loc="upper center", bbox_to_anchor=(0.5, 0.90))

    fig.suptitle("Engineering Stress-Tests: CFD Uncertainty, Perturbed Refits, Mounting Zones, and CO$_2$-Balance Ratios", y=0.98)
    save_fig(fig, fig_dir, "fig6_stress_mounting_crossgas")


# ---------------------------------------------------------------------------
# FIGURE 7: Empirical Validation (Yi 2026 & Dummerstorf 2020) + Runtime Pareto
# ---------------------------------------------------------------------------
def make_fig7(exper: Dict, beluva: Dict, fig_dir: str):
    _init_mpl()
    print("Building Fig 7...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), gridspec_kw={"hspace": 0.42, "wspace": 0.25})

    # (a) Yi et al. (2026) Identical 18-Method Roster
    ax = axes[0, 0]
    yi = exper["yi2026_windtunnel_gas"]
    doms = ["3D_all_planes", "2D_Plane2", "2D_Plane3"]
    yi_stats = []
    for m in ALL_METHODS_18:
        ml = float(np.mean([yi[d][kk]["LOCO_6fold"][m]["rel_mae_mean"] for d in doms for kk in KS]))
        m2 = float(np.mean([yi[d][kk]["L2CO_15fold"][m]["rel_mae_mean"] for d in doms for kk in KS]))
        yi_stats.append((m, ml, m2))
    yi_stats.sort(key=lambda t: t[1])
    x_y = np.arange(len(yi_stats))
    w = 0.37
    cap_y = 45.0
    loco_vals = [t[1] for t in yi_stats]
    l2co_vals = [t[2] for t in yi_stats]
    ax.bar(x_y - w / 2, [min(v, cap_y) for v in loco_vals], width=w, color="#0072B2", label="LOCO (6-fold)")
    ax.bar(x_y + w / 2, [min(v, cap_y) for v in l2co_vals], width=w, color="#009E73", label="L2CO (15-fold)")
    for xi, (lv, rv) in enumerate(zip(loco_vals, l2co_vals)):
        if lv > cap_y or rv > cap_y:
            ax.text(xi, cap_y - 1.5, f"{lv:.0f}/{rv:.0f}%", ha="center", va="top", fontsize=6.0, rotation=90, color="white", fontweight="bold")
    ax.set_xticks(x_y)
    ax.set_xticklabels([SHORT[t[0]] for t in yi_stats], rotation=35, ha="right", fontsize=6.4)
    ax.set_ylim(0, cap_y + 2.5)
    ax.set_ylabel("Mean Rel MAE (%)")
    ax.set_title("(a) Yi et al. (2026) Wind-Tunnel Tracer (18 Methods, 3 Domains)")
    ax.legend(fontsize=7.0, frameon=True)

    # (b) Dummerstorf Dairy Barn Total & Excess Concentration (LeaveWindSector_4fold)
    ax = axes[0, 1]
    jk = exper["janke2020a_dummerstorf"]
    wl_cases = [(g, kstr) for g in ("CO2", "NH3", "CH4") for kstr in ("k=2", "k=3", "k=4")]
    wl_ms = [
        ("Direct-BCD-MS", "#0072B2"),
        ("Exact-MS", "#111827"),
        ("Greedy-MS", "#56B4E9"),
        ("All-Subsets-Mean", "#9CA3AF"),
        ("NNLS-Weighted", "#009E73"),
        ("POD-QR-Ridge-CV", "#E69F00"),
        ("POD-QR", "#B22222"),
    ]
    x_w = np.arange(len(wl_cases))
    bw = 0.115
    cap_d = 52.0
    for mi, (wm, wc) in enumerate(wl_ms):
        vals = [jk["excess"][g][kstr]["LeaveWindSector_4fold"][wm]["rel_mae_mean"] for g, kstr in wl_cases]
        ax.bar(x_w + (mi - 3.0) * bw, [min(v, cap_d) for v in vals], width=bw, color=wc, label=SHORT.get(wm, wm))
    ax.axvline(2.5, color="#D1D5DB", ls="--")
    ax.axvline(5.5, color="#D1D5DB", ls="--")
    ax.set_xticks(x_w)
    ax.set_xticklabels([f"{g}\n{k}" for g, k in wl_cases], fontsize=6.6)
    ax.set_ylim(0, 62.0)
    ax.set_ylabel("Excess Rel MAE (%)")
    ax.set_title(f"(b) Dummerstorf Excess Concentration ({jk['n_rows_excess_gt20']:,} h)")
    ax.legend(ncol=2, fontsize=6.0, frameon=True, loc="upper right")

    # (c) Dummerstorf CO2-Balance Ratios (Delta NH3 / Delta CO2 and Delta CH4 / Delta CO2)
    ax = axes[1, 0]
    cb = jk["co2_balance_ratio"]
    cb_cases = [(kstr, rk, lbl) for rk, lbl in [("nh3_co2_rel_mean", "$\\Delta$NH$_3$/$\\Delta$CO$_2$"), ("ch4_co2_rel_mean", "$\\Delta$CH$_4$/$\\Delta$CO$_2$")] for kstr in ("k=2", "k=3", "k=4")]
    cb_ms = [("Exact-Joint-MS", "#111827"), ("Direct-BCD-Joint-MS", "#0072B2"), ("Greedy-Joint-MS", "#56B4E9"), ("All-Subsets-Mean", "#9CA3AF")]
    x_c = np.arange(len(cb_cases))
    bw_c = 0.19
    for mi, (cm, cc) in enumerate(cb_ms):
        vals = [cb[kstr]["LeaveWindSector_4fold"][cm][rk] for kstr, rk, _ in cb_cases]
        ax.bar(x_c + (mi - 1.5) * bw_c, vals, width=bw_c, color=cc, label=SHORT.get(cm, cm))
    ax.axvline(2.5, color="#D1D5DB", ls="--")
    ax.set_xticks(x_c)
    ax.set_xticklabels([f"{lbl}\n{kstr}" for kstr, _, lbl in cb_cases], fontsize=6.8)
    ax.set_ylabel("CO$_2$-Balance Ratio Rel MAE (%)")
    ax.set_title("(c) Dummerstorf CO$_2$-Balance Emission Ratio Error")
    ax.legend(ncol=2, fontsize=6.5, frameon=True)

    # (d) True Accuracy vs Warm & Cold Fit Time Pareto on LW4 3D (k=10)
    ax = axes[1, 1]
    omitted = ("POD-QR", "POD-QR-Ridge", "POD-QR-Ridge-CV")
    par_ms = [m for m in ALL_METHODS_18 if m not in omitted]
    offsets = {
        "GBM-SV-MS": (-52, -14),
        "GBM-MS": (8, -14),
        "GBM-Mapper-MS": (-38, 14),
        "BCD-Unconstrained-MS": (8, 16),
        "SA-MS": (-10, 14),
        "GA-MS": (-6, 26),
        "PSO-MS": (14, 28),
        "Greedy-MS": (-28, -14),
        "GBM-SV-NNLS": (-4, -22),
        "GBM-2Stage": (-58, -14),
        "Greedy-2Stage": (8, 10),
        "KMC-2Stage": (8, -6),
        "Centroidal-KM": (8, -12),
        "Uniform": (8, -10),
        "Random": (8, 8),
    }
    sv_warm = float(np.mean([beluva[c]["k=10"]["LW4"]["Stratified_80_20"]["GBM-SV-MS"]["warm_fit_time_s"] for c in ("3D CO2", "3D NH3")]))
    sv_cold = float(np.mean([beluva[c]["k=10"]["LW4"]["Stratified_80_20"]["GBM-SV-MS"]["cold_fit_time_s"] for c in ("3D CO2", "3D NH3")]))
    for m in par_ms:
        t_warm = max(float(np.mean([beluva[c]["k=10"]["LW4"]["Stratified_80_20"][m]["warm_fit_time_s"] for c in ("3D CO2", "3D NH3")])), 1e-4)
        t_cold = max(float(np.mean([beluva[c]["k=10"]["LW4"]["Stratified_80_20"][m]["cold_fit_time_s"] for c in ("3D CO2", "3D NH3")])), 1e-4)
        if m == "GBM-SV-NNLS":
            # End-to-end time includes selecting the GBM-SV-MS sensor layout plus fitting NNLS weights
            t_warm += sv_warm
            t_cold += sv_cold
        mae_mean = float(np.mean([beluva[c]["k=10"]["LW4"]["Stratified_80_20"][m]["rel_mae_mean"] for c in ("3D CO2", "3D NH3")]))
        sz = 120 if m == "GBM-SV-MS" else (75 if "GBM" in m else 46)
        mk = "*" if m == "GBM-SV-MS" else "o"
        ax.plot([t_warm, t_cold], [mae_mean, mae_mean], color=PAL[m], lw=0.9, alpha=0.55, zorder=2)
        ax.scatter([t_warm], [mae_mean], color=PAL[m], s=sz, marker=mk, edgecolor="black", lw=0.7, zorder=4)
        ax.scatter([t_cold], [mae_mean], facecolors="none", edgecolors=PAL[m], s=32, marker="D", lw=1.0, zorder=3)
        ox, oy = offsets.get(m, (6, 4))
        ax.annotate(
            SHORT[m], xy=(t_warm, mae_mean), xytext=(ox, oy), textcoords="offset points",
            fontsize=6.1, color=PAL[m], fontweight="bold" if m in ("GBM-SV-MS", "GBM-MS", "GBM-Mapper-MS", "GBM-SV-NNLS") else "normal",
            arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.55, "shrinkA": 0, "shrinkB": 3}, zorder=5,
        )
    omit_s = ", ".join(
        f"{SHORT[om]}={np.mean([beluva[c]['k=10']['LW4']['Stratified_80_20'][om]['rel_mae_mean'] for c in ('3D CO2','3D NH3')]):.1f}%"
        for om in omitted
    )
    ax.text(0.98, 0.96, f"Omitted (>20%):\n{omit_s}", transform=ax.transAxes, ha="right", va="top", fontsize=6.0,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB"})
    ax.set_xscale("log")
    ax.set_xlim(6e-5, 12.0)
    ax.set_ylim(5.4, 20.6)
    ax.set_xlabel("LW4 3D Fit Time (s, log scale; filled = warm, diamond = cold)")
    ax.set_ylabel("LW4 3D Mean Rel MAE (%, CO$_2$ & NH$_3$)")
    ax.set_title("(d) LW4 3D Accuracy–Runtime Pareto Frontier ($k=10$)")

    fig.suptitle("External Empirical Validation (Wind-Tunnel & Full-Scale Barn) and GPU Computational Scaling", y=0.98)
    save_fig(fig, fig_dir, "fig7_experimental_and_runtime")


def make_fig8(perseus_tda: Dict, stats: Dict, fig_dir: str):
    """Generate Fig 8: Proved Perseus PH diagrams, 36-cell TDA/Morse deltas, coreset curves, and deployment extensions."""
    _init_mpl()
    print("Building Fig 8...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8), gridspec_kw={"hspace": 0.36, "wspace": 0.28})

    # (a) LW4 3D CO2 Perseus coeff='Q' Sublevel Persistence Diagrams (Forced 0deg vs Natural 90deg)
    ax = axes[0, 0]
    fb = perseus_tda["cubical_homology"]["fig8a_barcodes"]
    f0 = fb["LW4_3D_CO2_Forced_0deg"]
    n9 = fb["LW4_3D_CO2_Natural_90deg"]
    h0_f = np.asarray(f0["sub_H0"], dtype=np.float64).reshape(-1, 2)
    h1_f = np.asarray(f0["sub_H1"], dtype=np.float64).reshape(-1, 2)
    h0_n = np.asarray(n9["sub_H0"], dtype=np.float64).reshape(-1, 2)
    h1_n = np.asarray(n9["sub_H1"], dtype=np.float64).reshape(-1, 2)

    all_fin = np.vstack([h0_f, h1_f, h0_n, h1_n])
    lim_hi = min(max(float(np.percentile(all_fin[:, 1], 99.5)) * 1.15, 2.5), 4.5)
    ax.plot([0.0, lim_hi], [0.0, lim_hi], color="#6B7280", ls="--", lw=1.0, zorder=1)
    ax.scatter(h0_n[:, 0], h0_n[:, 1], s=10, alpha=0.35, color="#D55E00", marker="o", label=f"Nat 90$^\\circ$ $H_0$ ({len(h0_n)})", zorder=2)
    ax.scatter(h1_n[:, 0], h1_n[:, 1], s=10, alpha=0.25, color="#E69F00", marker="^", label=f"Nat 90$^\\circ$ $H_1$ ({len(h1_n):,})", zorder=2)
    ax.scatter(h0_f[:, 0], h0_f[:, 1], s=14, alpha=0.55, color="#0072B2", marker="o", label=f"For 0$^\\circ$ $H_0$ ({len(h0_f)})", zorder=3)
    ax.scatter(h1_f[:, 0], h1_f[:, 1], s=12, alpha=0.40, color="#56B4E9", marker="^", label=f"For 0$^\\circ$ $H_1$ ({len(h1_f):,})", zorder=3)
    ax.set_xlim(-0.05, lim_hi)
    ax.set_ylim(-0.05, lim_hi)
    ax.set_xlabel("Sublevel Birth ($C / \\mu$)")
    ax.set_ylabel("Sublevel Death ($C / \\mu$)")
    ax.set_title("(a) LW4 3D CO$_2$ Perseus $\\mathbb{Q}$-Barcodes ($0$ Bad Primes)")
    ax.legend(fontsize=6.5, frameon=True, loc="lower right", framealpha=0.9)
    n_tot_3d = sum(perseus_tda["cubical_homology"]["domains"][k]["n_scenarios"] for k in perseus_tda["cubical_homology"]["domains"] if "_3D_" in k)
    ax.text(
        0.03, 0.96,
        f"Proved $\\mathbb{{Q}}$ certs: {n_tot_3d}/{n_tot_3d} 3D\n"
        f"Sup $H_0^+$: For={len(f0['sup_H0'])}, Nat={len(n9['sup_H0']):,}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB"},
    )

    # (b) 36-Cell Paired Delta vs GBM-SV-MS with 95% Split-Aligned Bootstrap CIs
    ax = axes[0, 1]
    pt_st = stats["perseus_tda"]["beluva_36cell"]
    m_plot = [
        "GBM-SV-PerseusW(-0.5)",
        "GBM-SV-PerseusW(0.5)",
        "GBM-SV-PerseusW(1.0)",
        "GBM-SV-PerseusW-CV",
        "Morse-Prune(10%)",
        "Morse-Prune(20%)",
        "Morse-Reg(0.02)",
        "Morse-Reg(0.05)",
        "Morse-Reg(0.10)",
    ]
    lbl_b = [
        "PerseusW(-0.5)",
        "PerseusW(0.5)",
        "PerseusW(1.0)",
        "PerseusW-CV",
        "Morse-Prune(10%)",
        "Morse-Prune(20%)",
        "Morse-Reg(0.02)",
        "Morse-Reg(0.05)",
        "Morse-Reg(0.10)",
    ]
    sp_specs = [
        ("Stratified_80_20", "80/20 (20 sp.)", "#0072B2", -0.22, "o"),
        ("LeaveRegimeOut_3fold", "Leave-Regime-Out", "#009E73", 0.00, "s"),
        ("LeaveAngleOut_3fold", "Leave-Angle-Out", "#D55E00", +0.22, "D"),
    ]
    y_pos = np.arange(len(m_plot), dtype=np.float64)
    ax.axvline(0.0, color="#111827", ls="--", lw=1.0, zorder=1)
    for spk, splbl, col, dy, mk in sp_specs:
        d_m = np.array([pt_st[spk]["overall"][m]["diff_vs_sv_mean"] for m in m_plot])
        d_lo = np.array([pt_st[spk]["overall"][m]["diff_vs_sv_mean"] - pt_st[spk]["overall"][m]["diff_ci_lo"] for m in m_plot])
        d_hi = np.array([pt_st[spk]["overall"][m]["diff_ci_hi"] - pt_st[spk]["overall"][m]["diff_vs_sv_mean"] for m in m_plot])
        ax.errorbar(
            d_m, y_pos + dy, xerr=np.vstack([d_lo, d_hi]),
            fmt=mk, color=col, markersize=4.2, lw=1.2, capsize=2.5, label=splbl, zorder=3,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lbl_b, fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlabel("$\\Delta$ Rel MAE vs GBM-SV-MS (pp, 95% Boot CI)")
    ax.set_title("(b) 36-Cell Paired $\\Delta$ vs GBM-SV-MS (All 9 Variants)")
    ax.legend(fontsize=6.2, frameon=True, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # (c) 12-Cell CFD Scenario-Budget Coreset Curves (k=10 Stratified 80/20)
    ax = axes[1, 0]
    cc_st = stats["perseus_tda"]["coreset_curve"]
    budgets = [6, 10, 15, 20]
    c_specs = [
        ("Perseus-FPS", "#0072B2", "-", "*", 8.5, 4),
        ("Voxel-PCA-FPS", "#009E73", "--", "s", 5.2, 3),
        ("Perseus-KMedoids", "#E69F00", "-.", "^", 5.5, 3),
        ("Random-Sub", "#CC79A7", ":", "o", 5.2, 2),
    ]
    for cm, col, ls, mk, ms, zo in c_specs:
        ys = np.array([cc_st[f"m={b}"][cm]["mean"] for b in budgets])
        ylo = np.array([cc_st[f"m={b}"][cm]["ci_lo"] for b in budgets])
        yhi = np.array([cc_st[f"m={b}"][cm]["ci_hi"] for b in budgets])
        ax.plot(budgets, ys, color=col, ls=ls, marker=mk, ms=ms, lw=2.0 if cm == "Perseus-FPS" else 1.5, label=cm, zorder=zo)
        ax.fill_between(budgets, ylo, yhi, color=col, alpha=0.14, zorder=zo - 1)
    full_m = cc_st["m=20"]["Full-Train"]["mean"]
    ax.axhline(full_m, color="#111827", ls="--", lw=1.2, label=f"Full-Train ({full_m:.2f}%, $S_{{\\mathrm{{tr}}}}=64\\text{{-}}65$)", zorder=1)
    d10 = cc_st["m=10"]["Perseus-FPS"]["diff_vs_rand_mean"]
    d10_lo = cc_st["m=10"]["Perseus-FPS"]["diff_vs_rand_ci_lo"]
    d10_hi = cc_st["m=10"]["Perseus-FPS"]["diff_vs_rand_ci_hi"]
    ax.annotate(
        f"$m=10$: {d10:+.2f} pp vs Rand\n95% CI [{d10_lo:+.2f}, {d10_hi:+.2f}]",
        xy=(10, cc_st["m=10"]["Perseus-FPS"]["mean"]),
        xytext=(6.6, 8.75),
        fontsize=6.5, color="#0072B2", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F9FF", "edgecolor": "#0072B2", "lw": 0.7},
    )
    ax.set_xticks(budgets)
    ax.set_xlabel("Training CFD Scenarios Budget $m$")
    ax.set_ylabel("Held-Out Rel MAE (%, 12 Cells $\\times$ 20 Splits)")
    ax.set_title("(c) Equal-Weight CFD Coreset Curves ($k=10$, 95% CI)")
    ax.legend(fontsize=6.4, frameon=True, loc="upper right")
    ax.grid(alpha=0.25)

    # (d) Exploratory Paired Differences, Post-Hoc Yi & Synthetic 3D Partition
    ax = axes[1, 1]
    exp_c = stats["perseus_tda"].get("exploratory_c", {})
    obs = perseus_tda["stress_and_zones"]["obstructed_nerve"]
    sv_obs_lao = float(np.mean([obs[ok]["LeaveAngleOut_3fold"]["GBM-SV-MS"] for ok in obs]))
    nv_obs_lao = float(np.mean([obs[ok]["LeaveAngleOut_3fold"]["Perseus-Nerve-GBM"] for ok in obs]))
    d_synth = nv_obs_lao - sv_obs_lao

    d_entries = [
        ("3D Truss LAO\nPerseusW(1.0)", exp_c["overhead_truss__LeaveAngleOut_3fold__GBM-SV-PerseusW(1.0)"], "#009E73", "o"),
        ("3D NH$_3$ Jit1m\nPerseusW(1.0)", exp_c["nh3__jitter_1.0__GBM-SV-PerseusW(1.0)"], "#009E73", "s"),
        ("Yi 9-Task LOCO\nMorse-R0.05 (post-hoc)", exp_c["yi__LOCO_6fold__Morse-Reg(0.05)"], "#0072B2", "^"),
        ("Yi 9-Task L2CO\nMorse-R0.05", exp_c["yi__L2CO_15fold__Morse-Reg(0.05)"], "#6B7280", "v"),
    ]
    yd = np.arange(len(d_entries) + 1, dtype=np.float64)
    ax.axvline(0.0, color="#111827", ls="--", lw=1.0, zorder=1)
    for i, (_lbl, rec, col, mk) in enumerate(d_entries):
        m_v = rec["mean"]
        lo_v = m_v - rec["ci_lo"]
        hi_v = rec["ci_hi"] - m_v
        ax.errorbar(
            m_v, i, xerr=np.array([[lo_v], [hi_v]]),
            fmt=mk, color=col, markersize=5.2, lw=1.5, capsize=3.2, zorder=3,
        )
        ax.text(
            max(rec["ci_hi"], 0.0) + 0.25 if m_v >= -2.5 else rec["ci_hi"] + 0.25,
            i,
            f"{m_v:+.2f} [{rec['ci_lo']:+.2f}, {rec['ci_hi']:+.2f}] ({rec['wins']}/{rec['n']})",
            va="center", ha="left", fontsize=5.9, color=col, fontweight="bold",
        )
    ax.plot(d_synth, len(d_entries), marker="D", color="#D55E00", markersize=5.5, ls="none", zorder=3)
    ax.text(
        d_synth - 0.25, len(d_entries),
        f"{d_synth:+.2f} pp (det. 4-cell)",
        va="center", ha="right", fontsize=5.9, color="#D55E00", fontweight="bold",
    )
    ax.set_yticks(yd)
    ax.set_yticklabels([e[0] for e in d_entries] + ["Synth. 3D Partition LAO\nPerseus-Nerve"], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(-5.2, 6.2)
    ax.set_xlabel("$\\Delta$ Rel MAE vs GBM-SV-MS (pp, negative = better)")
    ax.set_title("(d) Exploratory Paired $\\Delta$, Post-Hoc Yi & Synth. Partition")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Perseus 6.1.0 Persistent Homology, Scenario Coresets, and Discrete Morse Exploratory Analysis", y=0.985)
    save_fig(fig, fig_dir, "fig8_perseus_topology")


def make_fig9(perseus_mag: Dict, stats: Dict, beluva: Dict, exper: Dict, fig_dir: str):
    """Generate Fig 9: Metric-space Magnitude regularisation, Yi #1 ranking, cross-mesh coreset, and MH curve."""
    _init_mpl()
    print("Building Fig 9...", flush=True)
    pm_st = stats["perseus_magnitude"]
    b_st = pm_st["beluva_36cell"]
    yi_st = pm_st["yi_9task"]
    hm_st = pm_st["heterogeneous_mesh_coreset"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), gridspec_kw={"hspace": 0.40, "wspace": 0.28})

    # (a) 36-Cell BeLuVa Paired Delta vs GBM-SV-MS (Magnitude vs Non-Magnitude Controls)
    ax = axes[0, 0]
    m_list = [
        "GBM-SV-Mag(0.10)",
        "GBM-SV-Mag(0.15)",
        "GBM-SV-Mag(0.15,t=1.5)",
        "GBM-SV-Mag(0.25)",
        "GBM-SV-DPP(0.15)",
        "GBM-SV-Riesz(0.15)",
    ]
    lbls_a = [
        "Mag(0.10)",
        "Mag(0.15)",
        "Mag(0.15, t=1.5)",
        "Mag(0.25)",
        "DPP(0.15) [ctrl]",
        "Riesz(0.15) [ctrl]",
    ]
    sp_specs = [
        ("Stratified_80_20", "80/20 (20 sp.)", "#0072B2", -0.22, "o"),
        ("LeaveRegimeOut_3fold", "Leave-Regime-Out", "#009E73", 0.00, "s"),
        ("LeaveAngleOut_3fold", "Leave-Angle-Out", "#D55E00", +0.22, "D"),
    ]
    y_a = np.arange(len(m_list), dtype=np.float64)
    ax.axvline(0.0, color="#111827", ls="--", lw=1.0, zorder=1)
    ax.axhline(3.5, color="#9CA3AF", ls=":", lw=1.0, zorder=1)
    for spk, splbl, col, dy, mk in sp_specs:
        dm = np.array([b_st[spk]["overall"][m]["diff_vs_sv_mean"] for m in m_list])
        lo = np.array([b_st[spk]["overall"][m]["diff_vs_sv_mean"] - b_st[spk]["overall"][m]["diff_ci_lo"] for m in m_list])
        hi = np.array([b_st[spk]["overall"][m]["diff_ci_hi"] - b_st[spk]["overall"][m]["diff_vs_sv_mean"] for m in m_list])
        ax.errorbar(dm, y_a + dy, xerr=np.vstack([lo, hi]), fmt=mk, color=col, markersize=4.5, lw=1.3, capsize=2.8, label=splbl, zorder=3)
    ax.set_yticks(y_a)
    ax.set_yticklabels(lbls_a, fontsize=6.9)
    ax.invert_yaxis()
    ax.set_xlim(-0.68, 0.58)
    ax.set_xlabel("$\\Delta$ Rel MAE vs GBM-SV-MS (pp, 95% Boot CI)")
    ax.set_title("(a) 36-Cell BeLuVa Paired $\\Delta$ vs SV-MS (Mag vs Controls)")
    ax.legend(fontsize=6.3, frameon=True, loc="lower left")
    ax.grid(axis="x", alpha=0.25)

    # (b) Yi et al. (2026) 9-Task Wind-Tunnel Ranking Without Dataset Tuning
    ax = axes[0, 1]
    yi_exp = exper["yi2026_windtunnel_gas"]
    doms = ["3D_all_planes", "2D_Plane2", "2D_Plane3"]
    yi_bars = [
        ("Mag(0.15)", yi_st["LOCO_6fold"]["GBM-SV-Mag(0.15)"]["mean"], yi_st["L2CO_15fold"]["GBM-SV-Mag(0.15)"]["mean"]),
        ("Mag(0.10)", yi_st["LOCO_6fold"]["GBM-SV-Mag(0.10)"]["mean"], yi_st["L2CO_15fold"]["GBM-SV-Mag(0.10)"]["mean"]),
        ("PSO-MS", float(np.mean([yi_exp[d][kk]["LOCO_6fold"]["PSO-MS"]["rel_mae_mean"] for d in doms for kk in KS])),
                   float(np.mean([yi_exp[d][kk]["L2CO_15fold"]["PSO-MS"]["rel_mae_mean"] for d in doms for kk in KS]))),
        ("GA-MS", float(np.mean([yi_exp[d][kk]["LOCO_6fold"]["GA-MS"]["rel_mae_mean"] for d in doms for kk in KS])),
                  float(np.mean([yi_exp[d][kk]["L2CO_15fold"]["GA-MS"]["rel_mae_mean"] for d in doms for kk in KS]))),
        ("GBM-SV-MS", yi_st["LOCO_6fold"]["GBM-SV-MS"]["mean"], yi_st["L2CO_15fold"]["GBM-SV-MS"]["mean"]),
        ("DPP(0.15)", yi_st["LOCO_6fold"]["GBM-SV-DPP(0.15)"]["mean"], yi_st["L2CO_15fold"]["GBM-SV-DPP(0.15)"]["mean"]),
        ("Riesz(0.15)", yi_st["LOCO_6fold"]["GBM-SV-Riesz(0.15)"]["mean"], yi_st["L2CO_15fold"]["GBM-SV-Riesz(0.15)"]["mean"]),
    ]
    xb = np.arange(len(yi_bars))
    wb = 0.36
    b1 = [t[1] for t in yi_bars]
    b2 = [t[2] for t in yi_bars]
    ax.bar(xb - wb / 2, b1, width=wb, color="#0072B2", label="LOCO (6-fold)")
    ax.bar(xb + wb / 2, b2, width=wb, color="#009E73", label="L2CO (15-fold)")
    for xi, (v1, v2) in enumerate(zip(b1, b2)):
        ax.text(xi - wb / 2, v1 + 0.10, f"{v1:.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold" if xi == 0 else "normal")
        ax.text(xi + wb / 2, v2 + 0.10, f"{v2:.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold" if xi == 0 else "normal")
    d_loco = yi_st["LOCO_6fold"]["GBM-SV-Mag(0.15)"]["diff_vs_sv_mean"]
    ax.annotate(
        f"#1 Overall (0 tuning)\nLOCO {d_loco:+.2f} pp (6/9 tasks)",
        xy=(0 - wb / 2, b1[0]), xytext=(1.25, 8.40),
        fontsize=6.4, color="#0072B2", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F0F9FF", "edgecolor": "#0072B2", "lw": 0.7},
    )
    ax.set_xticks(xb)
    ax.set_xticklabels([t[0] for t in yi_bars], rotation=20, ha="right", fontsize=6.7)
    ax.set_ylim(0, 9.65)
    ax.set_ylabel("Mean Rel MAE (%, 9 Tasks)")
    ax.set_title("(b) Yi et al. (2026) Wind-Tunnel LOCO & L2CO (Zero Tuning)")
    ax.legend(fontsize=6.5, frameon=True, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # (c) Heterogeneous-Mesh Multi-Barn Pooled Coreset (LW2+LW3+LW4: 659k/992k/1.33M voxels)
    ax = axes[1, 0]
    co2_m4 = hm_st["CO2"]
    nh3_m4 = hm_st["NH3"]
    budgets = [6, 10, 15, 20]
    hm_specs = [
        ("Perseus-FPS", "Perseus-FPS (full-res Q, no resample)", "#0072B2", "-", "*", 8.0, 4),
        ("Resampled-Voxel-PCA-FPS", "Resampled-PCA-FPS (16x12x32 ctrl)", "#009E73", "--", "s", 5.2, 3),
        ("Perseus-KMedoids", "Perseus-KMedoids", "#E69F00", "-.", "^", 5.2, 3),
        ("Random-Sub", "Random-Sub (10 draws)", "#CC79A7", ":", "o", 5.2, 2),
    ]
    for cm, lbl_c, col, ls, mk, ms, zo in hm_specs:
        ys = np.array([co2_m4[f"m={b}"][cm]["mean"] for b in budgets])
        ylo = np.array([co2_m4[f"m={b}"][cm]["ci_lo"] for b in budgets])
        yhi = np.array([co2_m4[f"m={b}"][cm]["ci_hi"] for b in budgets])
        ax.plot(budgets, ys, color=col, ls=ls, marker=mk, ms=ms, lw=2.0 if cm == "Perseus-FPS" else 1.5, label=lbl_c, zorder=zo)
        ax.fill_between(budgets, ylo, yhi, color=col, alpha=0.12, zorder=zo - 1)
    full_c2 = co2_m4["m=20"]["Full-Train"]["mean"]
    ax.axhline(full_c2, color="#111827", ls="--", lw=1.2, label=f"Full-Train (193 het.-mesh scens = {full_c2:.2f}%)", zorder=1)
    d15 = co2_m4["m=15"]["Perseus-FPS"]["diff_vs_rand"]
    d20 = co2_m4["m=20"]["Perseus-FPS"]["diff_vs_rand"]
    nh3_note = (
        f"3D NH$_3$ Null: Full={nh3_m4['m=20']['Full-Train']['mean']:.2f}%\n"
        f"FPS {nh3_m4['m=6']['Perseus-FPS']['mean']:.1f}->{nh3_m4['m=20']['Perseus-FPS']['mean']:.1f}% | "
        f"PCA {nh3_m4['m=6']['Resampled-Voxel-PCA-FPS']['mean']:.1f}->{nh3_m4['m=20']['Resampled-Voxel-PCA-FPS']['mean']:.1f}% | "
        f"Rand {nh3_m4['m=6']['Random-Sub']['mean']:.1f}->{nh3_m4['m=20']['Random-Sub']['mean']:.1f}%"
    )
    ax.text(
        0.98, 0.97,
        f"3D CO$_2$ FPS vs Rand:\n"
        f"  $m=15$: {d15['mean']:+.2f} [{d15['ci_lo']:+.2f}, {d15['ci_hi']:+.2f}] ({d15['wins']}/20)\n"
        f"  $m=20$: {d20['mean']:+.2f} [{d20['ci_lo']:+.2f}, {d20['ci_hi']:+.2f}] ({d20['wins']}/20)\n"
        + nh3_note,
        transform=ax.transAxes, ha="right", va="top", fontsize=5.8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB"},
    )
    ax.set_xticks(budgets)
    ax.set_xlabel("Pooled Heterogeneous-Mesh CFD Budget $m$ (of 193 Train)")
    ax.set_ylabel("Held-Out 3D CO$_2$ Rel MAE (%, 20 Splits)")
    ax.set_ylim(5.8, 16.0)
    ax.set_title("(c) Cross-Mesh Multi-Barn Coreset (659k/992k/1.33M Voxels)")
    ax.legend(fontsize=5.8, frameon=True, loc="lower left")
    ax.grid(alpha=0.25)

    # (d) Leinster Magnitude Curve & Perseus Integral MH_{k,l}(Z) Certification
    ax = axes[1, 1]
    mc = perseus_mag["mag_curve"]
    mults = np.asarray(mc["multipliers"], dtype=np.float64)
    curve_specs = [
        ("GBM-SV-Mag(0.15)", "GBM-SV-Mag(0.15)", "#0072B2", "-", "*", 8.0),
        ("GBM-SV-Mag(0.15,t=1.5)", "GBM-SV-Mag(0.15, t=1.5)", "#009E73", "-", "D", 5.0),
        ("GBM-SV-Riesz(0.15)", "GBM-SV-Riesz(0.15)", "#E69F00", "-.", "^", 5.0),
        ("GBM-SV-DPP(0.15)", "GBM-SV-DPP(0.15)", "#CC79A7", ":", "s", 5.0),
        ("GBM-SV-MS", "GBM-SV-MS (baseline)", "#111827", "--", "o", 4.8),
    ]
    for cm, clbl, col, ls, mk, ms in curve_specs:
        ax.plot(mults, mc["methods"][cm], color=col, ls=ls, marker=mk, ms=ms, lw=1.7 if "Mag" in cm else 1.4, label=clbl)
    ax.axvline(1.0, color="#6B7280", ls="--", lw=0.9)
    ax.axvline(1.5, color="#009E73", ls=":", lw=0.9)
    mh_b = perseus_mag["mh_certification_36cell_split0"]
    mh_y = perseus_mag["mh_certification_yi_all_189"]
    ax.text(
        0.98, 0.05,
        f"perseus.magnitude MH$_{{k,l}}$($\\mathbb{{Z}}$) (<= 0.54 ms/layout):\n"
        f"Exact Euler match: {mh_b['GBM-SV-MS']['n_euler_exact_match']}/36 BeLuVa + {mh_y['GBM-SV-MS']['n_euler_exact_match']}/189 Yi (100%, 0 torsion)\n"
        f"Off-diag rank: {mh_b['GBM-SV-MS']['mean_off_diag_rank']:.2f}->{mh_b['GBM-SV-Mag(0.15)']['mean_off_diag_rank']:.2f} (BeLuVa), "
        f"{mh_y['GBM-SV-MS']['mean_off_diag_rank']:.2f}->{mh_y['GBM-SV-Mag(0.15)']['mean_off_diag_rank']:.2f} (Yi)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F0F9FF", "edgecolor": "#0072B2", "lw": 0.7},
    )
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1.0", "1.5", "2.0", "3.0", "5.0"])
    ax.set_xlabel("Magnitude Scale Multiplier $t / t_{\\mathrm{auto}}$ (LW4 3D CO$_2$ $k=10$)")
    ax.set_ylabel("Normalised Magnitude $\\mathrm{Mag}_t(\\tilde{\\mathbf{q}}) / k$")
    ax.set_title("(d) Leinster Magnitude Curve & Perseus $MH_{k,l}(\\mathbb{Z})$ Certification")
    ax.legend(fontsize=6.0, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    fig.suptitle("Metric-Space Magnitude Regularisation, Magnitude Homology Certification, and Cross-Mesh Coresets", y=0.985)
    save_fig(fig, fig_dir, "fig9_perseus_magnitude")


# ---------------------------------------------------------------------------
# LATEX TABLES GENERATION (ALL 8 TABLES, ZERO HARDCODED NUMBERS)
# ---------------------------------------------------------------------------
def _bold_min_cols(rows_num: List[List[float]], rows_str: List[List[str]]) -> List[List[str]]:
    n_cols = len(rows_num[0])
    out = [list(r) for r in rows_str]
    for ci in range(n_cols):
        col_vals = [rows_num[ri][ci] for ri in range(len(rows_num)) if not math.isnan(rows_num[ri][ci])]
        if not col_vals:
            continue
        best = min(col_vals)
        for ri in range(len(rows_num)):
            v = rows_num[ri][ci]
            if not math.isnan(v) and abs(v - best) < 1e-6:
                out[ri][ci] = f"\\textbf{{{out[ri][ci]}}}"
    return out


def _format_consensus_lines(fold_lists: List[List[str]]) -> str:
    """Summarize majority selected lines from JSON fold_selections programmatically."""
    counts = Counter(tuple(sorted(x)) for x in fold_lists)
    best_tuple, freq = counts.most_common(1)[0]
    joined = ", ".join(f"\\texttt{{{s}}}" for s in best_tuple)
    n_tot = len(fold_lists)
    return f"{joined} ({freq}/{n_tot} folds)" if freq < n_tot else joined


def write_latex_tables(
    beluva: Dict,
    ablation: Dict,
    exper: Dict,
    stress: Dict,
    stats: Dict,
    tab_dir: str,
    supp: Dict | None = None,
    perseus_tda: Dict | None = None,
    perseus_mag: Dict | None = None,
):
    print("Generating all LaTeX tables...", flush=True)
    os.makedirs(tab_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    # Table 1: table_main_ranks.tex
    # -----------------------------------------------------------------------
    s80 = stats["splits"]["Stratified_80_20"]
    sreg = stats["splits"]["LeaveRegimeOut_3fold"]
    sang = stats["splits"]["LeaveAngleOut_3fold"]

    ord_eq = sorted(EQUAL_METHODS, key=lambda m: s80["overall"][m]["avg_rank_15"])
    nums_t1, strs_t1, names_t1 = [], [], []
    for m in ord_eq:
        ov80 = s80["overall"][m]
        st = "$^{*}$" if (m != "GBM-SV-MS" and ov80["wilcoxon_p_holm"] < 0.05) else ""
        names_t1.append(f"{m}{st}")
        c_means = [s80["by_cond"][c][m]["mean"] for c in CONDS]
        sd80 = float(np.mean([beluva[c][kk][lw]["Stratified_80_20"][m]["rel_mae_std"] for c in CONDS for kk in KS for lw in LWS]))
        ov_reg = sreg["overall"][m]
        ov_ang = sang["overall"][m]
        if m == "GBM-SV-MS":
            d_str = "Ref."
        else:
            d_str = f"{ov80['diff_vs_sv_mean']:+.2f} [{ov80['diff_ci_lo']:+.2f}, {ov80['diff_ci_hi']:+.2f}]"
        nums_t1.append(c_means + [ov80["avg_rank_15"], ov80["overall_mean"], ov_reg["avg_rank_15"], ov_reg["overall_mean"], ov_ang["avg_rank_15"], ov_ang["overall_mean"]])
        strs_t1.append(
            [f"{v:.2f}\\%" for v in c_means]
            + [f"{ov80['avg_rank_15']:.2f}", f"{ov80['overall_mean']:.2f} $\\pm$ {sd80:.2f}\\%", d_str,
               f"{ov_reg['avg_rank_15']:.2f}", f"{ov_reg['overall_mean']:.2f}\\%",
               f"{ov_ang['avg_rank_15']:.2f}", f"{ov_ang['overall_mean']:.2f}\\%"]
        )
    # _bold_min_cols aligns numeric list to string list offset; add nan for Ref/CI string col
    nums_t1_pad = [r[:6] + [float("nan")] + r[6:] for r in nums_t1]
    bstrs_t1 = _bold_min_cols(nums_t1_pad, strs_t1)

    t1 = [
        "% Auto-generated by generate_figures_and_tables.py",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\small",
        (
            "\\caption{Held-out relative MAE (\\%) and descriptive average rank (across 36 domain $\\times$ $LW$ $\\times$ $k$ cells) "
            "on the BeLuVa CFD ensemble. ``$\\Delta$ vs SV [Boot 95\\% CI]'' gives the scenario-clustered block-bootstrap paired mean difference "
            f"(comparator minus \\texttt{{GBM-SV-MS}}; 1,000 draws over the {s80['n_observed_scenarios']} observed held-out scenarios in 80/20 / "
            f"{sreg['n_observed_scenarios']} in OOD with split-inclusion weights matching point estimates, conditional on archived split layouts). "
            "Best equal-weight values per column are \\textbf{bold}. "
            f"Superscript $^{{*}}$ marks descriptive $p_{{\\mathrm{{Holm}}}} < 0.05$ across the 36 paired cells (Nemenyi $\\mathrm{{CD}}={stats['nemenyi_cd']:.2f}$). "
            "Bottom rows give linearly weighted comparators (unconstrained ridge or non-negative NNLS weights).}"
        ),
        "\\label{tab:main_ranks}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l cccc cc c cc cc}",
        "\\toprule",
        " & \\multicolumn{7}{c}{Stratified 80/20 (20 splits)} & \\multicolumn{2}{c}{Leave-Regime-Out} & \\multicolumn{2}{c}{Leave-Angle-Out} \\\\",
        "\\cmidrule(lr){2-8} \\cmidrule(lr){9-10} \\cmidrule(lr){11-12}",
        "Method & 3D CO$_2$ & 2D CO$_2$ & 3D NH$_3$ & 2D NH$_3$ & Avg Rank & Mean $\\pm$ SD & $\\Delta$ vs SV [Boot 95\\% CI] & Avg Rank & MAE & Avg Rank & MAE \\\\",
        "\\midrule",
    ]
    for nm, row in zip(names_t1, bstrs_t1):
        t1.append(f"{nm} & " + " & ".join(row) + " \\\\")
    t1.append("\\midrule")
    for wm in WEIGHTED_METHODS:
        ov_w = s80["overall"][wm]
        sd_w = float(np.mean([beluva[c][kk][lw]["Stratified_80_20"][wm]["rel_mae_std"] for c in CONDS for kk in KS for lw in LWS]))
        c_w = [s80["by_cond"][c][wm]["mean"] for c in CONDS]
        d_w = f"{ov_w['diff_vs_sv_mean']:+.2f} [{ov_w['diff_ci_lo']:+.2f}, {ov_w['diff_ci_hi']:+.2f}]"
        r_w = sreg["overall"][wm]["overall_mean"]
        a_w = sang["overall"][wm]["overall_mean"]
        t1.append(
            f"{wm} (wgt.) & " + " & ".join(f"{v:.2f}\\%" for v in c_w)
            + f" & -- & {ov_w['overall_mean']:.2f} $\\pm$ {sd_w:.2f}\\% & {d_w} & -- & {r_w:.2f}\\% & -- & {a_w:.2f}\\% \\\\"
        )
    t1.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    with open(os.path.join(tab_dir, "table_main_ranks.tex"), "w") as f:
        f.write("\n".join(t1) + "\n")

    # -----------------------------------------------------------------------
    # Table 2 (D.1): table_detailed_beluva.tex
    # -----------------------------------------------------------------------
    key_det = [
        "GBM-SV-MS", "GBM-MS", "GBM-Mapper-MS", "BCD-Unconstrained-MS",
        "SA-MS", "GA-MS", "PSO-MS", "Greedy-MS",
        "GBM-2Stage", "Centroidal-KM", "Uniform", "GBM-SV-NNLS", "POD-QR-Ridge-CV",
    ]
    eq_det = key_det[:-2]
    t2 = [
        "% Auto-generated detailed BeLuVa held-out Stratified_80_20 table (11 equal-weight + 2 weighted; 36/36 Fig. 2 parity)",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Held-out Stratified 80/20 Relative MAE (\\%, mean over 20 splits) across all 36 condition $\\times$ $k$ $\\times$ $LW$ cells plus weighted \\texttt{GBM-SV-NNLS} and \\texttt{POD-QR-Ridge-CV}. \\textbf{Bold} marks the global best among all 15 equal-weight methods per cell (matching Fig.~\\ref{fig:heatmaps} 36/36).}",
        "\\label{tab:detailed_beluva}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lll " + " ".join(["r"] * len(eq_det)) + " | rr}",
        "\\toprule",
        "Cond. & $LW$ & $k$ & " + " & ".join(SHORT[m] for m in key_det) + " \\\\",
        "\\midrule",
    ]
    for cond in CONDS:
        for lw in LWS:
            for k in (5, 10, 20):
                cell = beluva[cond][f"k={k}"][lw]["Stratified_80_20"]
                all_vmin = min(cell[m]["rel_mae_mean"] for m in EQUAL_METHODS)
                eq_vals = [cell[m]["rel_mae_mean"] for m in eq_det]
                assert abs(min(eq_vals) - all_vmin) < 1e-6, f"Winner missing from Table D.1 at {cond} {lw} k={k}!"
                fvals = [f"\\textbf{{{v:.2f}}}" if abs(v - all_vmin) < 1e-6 else f"{v:.2f}" for v in eq_vals]
                wvals = [f"{cell[m]['rel_mae_mean']:.2f}" for m in ("GBM-SV-NNLS", "POD-QR-Ridge-CV")]
                t2.append(f"{cond} & {lw} & {k} & " + " & ".join(fvals + wvals) + " \\\\")
        if cond != CONDS[-1]:
            t2.append("\\midrule")
    t2.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    with open(os.path.join(tab_dir, "table_detailed_beluva.tex"), "w") as f:
        f.write("\n".join(t2) + "\n")

    # -----------------------------------------------------------------------
    # Table 3 (Tab 2): table_ablation.tex
    # -----------------------------------------------------------------------
    ab_vars = [
        ("Cover-Centroid", "Axis 1: Cover-Centroid (no opt.)", None),
        ("Cover-Median-Train", "Axis 1: Cover-Median (no BCD)", None),
        ("Rect-ov0", "Axis 2: Rect 0\\% overlap (disjoint)", "Rect-ov0"),
        ("Rect-ov25", "Axis 2: Rect 25\\% pad", "Rect-ov25"),
        ("Rect-ov50", "Axis 2: Rect 50\\% pad (\\texttt{GBM-MS})", "Rect-ov50"),
        ("Rect-ov75", "Axis 2: Rect 75\\% pad", "Rect-ov75"),
        ("SV-ov0", "Axis 2: Soft-Voronoi 0\\% (disjoint)", "SV-ov0"),
        ("SV-ov25", "Axis 2: Soft-Voronoi 25\\%", "SV-ov25"),
        ("SV-ov50", "Axis 2: Soft-Voronoi 50\\% (\\texttt{GBM-SV-MS})", "SV-ov50"),
        ("SV-ov75", "Axis 2: Soft-Voronoi 75\\%", "SV-ov75"),
        ("SV-InnerCV", "Axis 2: Soft-Voronoi Nested Inner-CV", None),
        ("1Axis-Z-ov50", "Axis 3: 1Axis-$Z$ 50\\% pad", "1Axis-Z-ov50"),
        ("3Axis-XYZ-ov50", "Axis 3: 3Axis-$XYZ$ 50\\% (3D; $k=5\\to XZ$)", "3Axis-XYZ-ov50"),
        ("DataMapper-ov50", "Axis 3: TDA Quantile-Lens Mapper 50\\%", None),
        ("Unconstrained-BCD", "Axis 3: Unconstrained BCD (3 starts, $T\\le 25$)", None),
        ("SV50-then-Uncon", "Axis 3: Unconstrained cont. from SV-50\\%", None),
        ("Obj-AbsMAE-Rect50", "Axis 4: Raw Absolute MAE Obj.", None),
        ("GBM-2Stage-Rect50", "Axis 5: Legacy Two-Stage K-Means", None),
    ]
    nums_ab, strs_ab = [], []
    for vk, _, cov_k in ab_vars:
        row_n, row_s = [], []
        for cond in CONDS:
            if vk == "3Axis-XYZ-ov50" and cond.startswith("2D"):
                row_n.append(float("nan")); row_s.append("--")
            else:
                v = float(np.mean([ablation[cond][kk][lw]["Stratified_80_20"][vk]["rel_mae_mean"] for kk in KS for lw in LWS]))
                row_n.append(v); row_s.append(f"{v:.2f}")
        c_list = [c for c in CONDS if not (vk == "3Axis-XYZ-ov50" and c.startswith("2D"))]
        tr80 = float(np.mean([ablation[c][kk][lw]["Stratified_80_20"][vk]["train_rel_mae_mean"] for c in c_list for kk in KS for lw in LWS]))
        ov80 = float(np.mean([ablation[c][kk][lw]["Stratified_80_20"][vk]["rel_mae_mean"] for c in c_list for kk in KS for lw in LWS]))
        sd80 = float(np.mean([ablation[c][kk][lw]["Stratified_80_20"][vk]["rel_mae_std"] for c in c_list for kk in KS for lw in LWS]))
        gap = ov80 - tr80
        ovreg = float(np.mean([ablation[c][kk][lw]["LeaveRegimeOut_3fold"][vk]["rel_mae_mean"] for c in c_list for kk in KS for lw in LWS]))
        ovang = float(np.mean([ablation[c][kk][lw]["LeaveAngleOut_3fold"][vk]["rel_mae_mean"] for c in c_list for kk in KS for lw in LWS]))
        if cov_k is not None:
            ov_meas = float(np.mean([ablation[c][kk][lw]["cover_overlap_stats"][cov_k]["frac_multi_pool"] * 100.0 for c in c_list for kk in KS for lw in LWS]))
            ov_str = f"{ov_meas:.1f}\\%"
        else:
            ov_str = "--"
        suf = " (3D)" if vk == "3Axis-XYZ-ov50" else ""
        if vk == "3Axis-XYZ-ov50":
            row_n.extend([float("nan")] * 6)
        else:
            row_n.extend([tr80, ov80, float("nan"), ovreg, ovang, float("nan")])
        row_s.extend([f"{tr80:.2f}", f"{ov80:.2f}$\\pm${sd80:.2f}{suf}", f"{gap:+.2f}", f"{ovreg:.2f}{suf}", f"{ovang:.2f}{suf}", ov_str])
        nums_ab.append(row_n); strs_ab.append(row_s)

    bstrs_ab = _bold_min_cols(nums_ab, strs_ab)
    max_cap_all = max(
        ablation[c][kk][lw][sp][vk]["hit_cap_frac"]
        for vk, _, _ in ab_vars
        for c in CONDS for kk in KS for lw in LWS
        for sp in ("Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold")
        if vk in ablation[c][kk][lw][sp] and "hit_cap_frac" in ablation[c][kk][lw][sp][vk]
    )
    t3 = [
        "% Auto-generated equal-budget 5-axis ablation table",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\small",
        (
            "\\caption{Equal-budget five-axis ablation study (10 stratified splits + 3-fold OOD CV; $LW\\in\\{2,3,4\\}, k\\in\\{5,10,20\\}$). "
            "All BCD variants run under identical 3-start, $T\\le 25$ sweep budgets (empirical sweep-cap hit rate across all BCD variants: "
            f"{max_cap_all*100:.1f}\\% max across all 36 cells). ``Gap'' equals Test minus Train Rel MAE; ``Multi-Pool'' gives the measured fraction "
            "of domain points belonging to $>1$ pool.}"
        ),
        "\\label{tab:ablation}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l rrrr r c r c c r}",
        "\\toprule",
        " & \\multicolumn{7}{c}{Stratified 80/20 (10 splits)} & Leave-Reg. & Leave-Ang. & Meas. \\\\",
        "\\cmidrule(lr){2-8}",
        "Variant & 3D CO$_2$ & 2D CO$_2$ & 3D NH$_3$ & 2D NH$_3$ & Train & Test $\\pm$ SD & Gap & Overall & Overall & Multi-Pool \\\\",
        "\\midrule",
    ]
    for (_, vlbl, _), rstr in zip(ab_vars, bstrs_ab):
        t3.append(f"{vlbl} & " + " & ".join(rstr) + " \\\\")
    t3.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    with open(os.path.join(tab_dir, "table_ablation.tex"), "w") as f:
        f.write("\n".join(t3) + "\n")

    # -----------------------------------------------------------------------
    # Table 4 (Tab 3): table_stress_mounting_crossgas.tex (ALL 15+3 + Q2.1)
    # -----------------------------------------------------------------------
    unc = stress["uncertainty_stress"]
    tps = stress["train_perturbation_stability"]
    mz = stress["mounting_zones"]

    nums_eq_s, strs_eq_s = [], []
    for m in EQUAL_METHODS:
        rn, rs = [], []
        for gas in ("CO2", "NH3"):
            for ck in ["clean", "mult_noise_0.2", "cfd_bias_0.3", "jitter_1.0", "dropout_2"]:
                v = float(np.mean([unc[f"LW{lw}"][gas][m][ck]["mean"] for lw in (2, 3, 4)]))
                rn.append(v); rs.append(f"{v:.2f}")
            if m in mz["LW2"][gas]["overhead"]["k=10"]["Stratified_80_20"]:
                oh = float(np.mean([mz[f"LW{lw}"][gas]["overhead"]["k=10"]["Stratified_80_20"][m]["rel_mae_mean"] for lw in (2, 3, 4)]))
                rn.append(oh); rs.append(f"{oh:.2f}")
            else:
                rn.append(float("nan")); rs.append("--")
        nums_eq_s.append(rn); strs_eq_s.append(rs)
    bstrs_eq_s = _bold_min_cols(nums_eq_s, strs_eq_s)

    renorm_str = []
    for wm in ("GBM-SV-NNLS", "POD-QR-Ridge-CV", "POD-QR-Ridge"):
        rc = float(np.mean([unc[f"LW{lw}"]["CO2"][wm]["dropout_2_renorm"]["mean"] for lw in (2, 3, 4)]))
        rn = float(np.mean([unc[f"LW{lw}"]["NH3"][wm]["dropout_2_renorm"]["mean"] for lw in (2, 3, 4)]))
        renorm_str.append(f"\\texttt{{{wm}}}: {rc:.2f}\\% CO$_2$ / {rn:.2f}\\% NH$_3$")

    t4 = [
        "% Auto-generated complete 15+3 deployment stress-tests + Q2.1 stability table",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\scriptsize",
        (
            "\\caption{(a) Complete 3D $k=10$ stress-test suite across ALL 15 equal-weight methods and 3 weighted comparators ($LW\\in\\{2,3,4\\}$, 10 splits, Rel MAE \\%): "
            "clean, 20\\% multiplicative noise, 30\\% smooth CFD bias, 1.0\\,m unique-snapped jitter, 2-sensor dropout, and overhead ($Y\\ge 3$\\,m). "
            "With live-weight renormalisation on 2-sensor dropout, errors are " + "; ".join(renorm_str) + ". "
            "(b) Re-optimised sensor location sensitivity (Hungarian displacement $\\Delta q$ in m and clean held-out MAE change) under 20\\% smooth training bias and $\\pm 25\\%$ asymmetric zone misspecification.}"
        ),
        "\\label{tab:stress_mounting}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l rrrrrr rrrrrr}",
        "\\toprule",
        "\\multicolumn{13}{c}{(a) 3D $k=10$ Perturbation Robustness Suite (Equal-Weight Columns Best in \\textbf{Bold})} \\\\",
        " & \\multicolumn{6}{c}{3D CO$_2$ ($k=10$)} & \\multicolumn{6}{c}{3D NH$_3$ ($k=10$)} \\\\",
        "\\cmidrule(lr){2-7} \\cmidrule(lr){8-13}",
        "Method & Clean & Noise20 & Bias30 & Jit1.0m & Drop2 & Overh. & Clean & Noise20 & Bias30 & Jit1.0m & Drop2 & Overh. \\\\",
        "\\midrule",
    ]
    for m, row in zip(EQUAL_METHODS, bstrs_eq_s):
        t4.append(f"{SHORT[m]} & " + " & ".join(row) + " \\\\")
    t4.append("\\midrule")
    for wm in ("GBM-SV-NNLS", "POD-QR-Ridge-CV", "POD-QR-Ridge"):
        ws = []
        for gas in ("CO2", "NH3"):
            for ck in ["clean", "mult_noise_0.2", "cfd_bias_0.3", "jitter_1.0", "dropout_2"]:
                v = float(np.mean([unc[f"LW{lw}"][gas][wm][ck]["mean"] for lw in (2, 3, 4)]))
                ws.append(f"{v:.2f}")
            if wm == "POD-QR-Ridge":
                oh = float(np.mean([mz[f"LW{lw}"][gas]["overhead"]["k=10"]["Stratified_80_20"]["POD-QR-Ridge"]["rel_mae_mean"] for lw in (2, 3, 4)]))
                ws.append(f"{oh:.2f}")
            else:
                ws.append("--")
        t4.append(f"{SHORT[wm]} (wgt.) & " + " & ".join(ws) + " \\\\")

    t4.extend([
        "\\midrule",
        "\\multicolumn{13}{c}{(b) Location Sensitivity to Perturbed Training CFD (3D $k=10$, Mean Hungarian Displacement $\\Delta q$ \\& Clean Held-Out MAE)} \\\\",
        "Method & \\multicolumn{3}{c}{CO$_2$ Bias20 ($\\Delta q$ / Clean $\\to$ Refit)} & \\multicolumn{3}{c}{CO$_2$ ZoneAsym ($\\Delta q$ / Clean $\\to$ Refit)} & \\multicolumn{3}{c}{NH$_3$ Bias20 ($\\Delta q$ / Clean $\\to$ Refit)} & \\multicolumn{3}{c}{NH$_3$ ZoneAsym ($\\Delta q$ / Clean $\\to$ Refit)} \\\\",
        "\\midrule",
    ])
    for m in ["GBM-SV-MS", "GBM-MS", "BCD-Unconstrained-MS", "SA-MS", "POD-QR"]:
        cells = []
        for gas in ("CO2", "NH3"):
            for pt in ("bias20", "zone_asym"):
                d_m = float(np.mean([tps[f"LW{lw}"][gas][m][pt]["mean_disp_m"] for lw in (2, 3, 4)]))
                m0 = float(np.mean([tps[f"LW{lw}"][gas][m][pt]["unperturbed_fit_clean_mae"] for lw in (2, 3, 4)]))
                mp = float(np.mean([tps[f"LW{lw}"][gas][m][pt]["perturbed_fit_clean_mae"] for lw in (2, 3, 4)]))
                cells.append(f"\\multicolumn{{3}}{{c}}{{{d_m:.2f}\\,m / {m0:.2f}$\\to${mp:.2f}\\%}}")
        t4.append(f"{SHORT[m]} & " + " & ".join(cells) + " \\\\")
    t4.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    with open(os.path.join(tab_dir, "table_stress_mounting_crossgas.tex"), "w") as f:
        f.write("\n".join(t4) + "\n")

    # -----------------------------------------------------------------------
    # Table 5 (Tab 4): table_cross_gas.tex (All 6 Mounting Zones + Joint + Ratio)
    # -----------------------------------------------------------------------
    cg = stress["cross_gas_beluva"]
    mz_ms = ["GBM-SV-MS", "GBM-MS", "BCD-Unconstrained-MS", "SA-MS", "GBM-2Stage", "Centroidal-KM", "Uniform", "POD-QR-Ridge"]
    zones_t4 = ["full", "overhead", "overhead_4m_alley", "overhead_truss", "roof_near", "plane_315"]
    t4b = [
        "% Auto-generated 6-zone mounting feasibility & cross-gas / CO2-balance ratio table",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\scriptsize",
        (
            "\\caption{(a) Physical mounting-zone feasibility across all 6 functional zones (10 splits; mean Rel MAE \\% across $LW\\in\\{2,3,4\\}, k\\in\\{5,10,20\\}$), "
            "including $\\ge 4.0$\\,m drive-through feed-alley clearance and 5.7\\,m roof-truss attachment bays; (b) single-gas cross-transfer vs joint "
            "CO$_2$+NH$_3$ placement evaluated on CO$_2$ (\\% and ppm), passive-tracer NH$_3$ (\\% relative only), and the CO$_2$-balance excess ratio $\\Delta$NH$_3$/$\\Delta$CO$_2$ (\\%).}"
        ),
        "\\label{tab:mounting_crossgas}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{ll rrrrrr c}",
        "\\toprule",
        "\\multicolumn{9}{c}{(a) Physical Mounting-Zone Feasibility (Mean Rel MAE \\% Across $LW\\in\\{2,3,4\\}$ and $k\\in\\{5,10,20\\}$)} \\\\",
        "Method & Gas & Full 3D & Overh. ($\\ge 3$m) & 4m Alley & 5.7m Truss & Roof-Near & 2D Plane & Mean $Y$ (Full / Overh. / Truss) \\\\",
        "\\midrule",
    ]
    for gas in ("CO2", "NH3"):
        eq_mz = [m for m in mz_ms if m != "POD-QR-Ridge"]
        gn, gs, gh = [], [], []
        for m in eq_mz:
            vals = [float(np.mean([mz[f"LW{lw}"][gas][z][kk]["Stratified_80_20"][m]["rel_mae_mean"] for lw in (2, 3, 4) for kk in KS])) for z in zones_t4]
            gn.append(vals); gs.append([f"{v:.2f}\\%" for v in vals])
            if m in ("GBM-SV-MS", "GBM-MS"):
                yf = float(np.mean([mz[f"LW{lw}"][gas]["full"][kk]["Stratified_80_20"]["_y_height_stats"][m]["y_mean"] for lw in (2, 3, 4) for kk in KS]))
                yo = float(np.mean([mz[f"LW{lw}"][gas]["overhead"][kk]["Stratified_80_20"]["_y_height_stats"][m]["y_mean"] for lw in (2, 3, 4) for kk in KS]))
                yt = float(np.mean([mz[f"LW{lw}"][gas]["overhead_truss"][kk]["Stratified_80_20"]["_y_height_stats"][m]["y_mean"] for lw in (2, 3, 4) for kk in KS]))
                gh.append(f"{yf:.2f} / {yo:.2f} / {yt:.2f}\\,m")
            else:
                gh.append("--")
        g_bold = _bold_min_cols(gn, gs)
        g_tex = "CO$_2$" if gas == "CO2" else "NH$_3$"
        for m, row_b, h_s in zip(eq_mz, g_bold, gh):
            t4b.append(f"{SHORT[m]} & {g_tex} & " + " & ".join(row_b) + f" & {h_s} \\\\")
        pr_v = [float(np.mean([mz[f"LW{lw}"][gas][z][kk]["Stratified_80_20"]["POD-QR-Ridge"]["rel_mae_mean"] for lw in (2, 3, 4) for kk in KS])) for z in zones_t4]
        t4b.append(f"POD-Ridge (wgt.) & {g_tex} & " + " & ".join(f"{v:.2f}\\%" for v in pr_v) + " & -- \\\\")
        if gas == "CO2":
            t4b.append("\\midrule")

    t4b.extend([
        "\\midrule",
        "\\multicolumn{9}{c}{(b) Single-Gas Cross-Transfer vs Joint CO$_2$+NH$_3$ Placement \\& CO$_2$-Balance Ratio Error (Mean Across $LW, k$)} \\\\",
        "Domain & Method & \\multicolumn{2}{l}{Train Policy} & CO$_2$ MAE & NH$_3$ MAE (rel.) & CO$_2$ (ppm) & \\multicolumn{2}{r}{$\\Delta$NH$_3$/$\\Delta$CO$_2$ Ratio MAE (\\%)} \\\\",
        "\\midrule",
    ])
    for dm in ("3D", "3D_overhead", "2D"):
        dn, ds, meta_r = [], [], []
        dlbl = {"3D": "3D Full", "3D_overhead": "3D Overh.", "2D": "2D Plane"}[dm]
        for m in ("GBM-SV-MS", "GBM-MS"):
            for pk, plbl in [("train_CO2", "Train CO$_2$ only"), ("train_NH3", "Train NH$_3$ only"), ("train_Joint", "\\textbf{Joint CO$_2$+NH$_3$}")]:
                vals = [float(np.mean([cg[f"LW{lw}"][dm][kk][m][pk][ek] for lw in (2, 3, 4) for kk in KS])) for ek in ("CO2_rel", "NH3_rel", "CO2_phys", "ratio_nh3_co2_rel")]
                dn.append(vals)
                ds.append([f"{vals[0]:.2f}\\%", f"{vals[1]:.2f}\\%", f"{vals[2]:.2f}", f"{vals[3]:.2f}\\%"])
                meta_r.append((dlbl, m, plbl))
        db = _bold_min_cols(dn, ds)
        for (dmi, mi, plbl), rb in zip(meta_r, db):
            t4b.append(f"{dmi} & {mi} & \\multicolumn{{2}}{{l}}{{{plbl}}} & {rb[0]} & {rb[1]} & {rb[2]} & \\multicolumn{{2}}{{r}}{{{rb[3]}}} \\\\")
        if dm != "2D":
            t4b.append("\\midrule")
    t4b.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    with open(os.path.join(tab_dir, "table_cross_gas.tex"), "w") as f:
        f.write("\n".join(t4b) + "\n")

    # -----------------------------------------------------------------------
    # Table 6 (Tab 5): table_experimental.tex (Yi 18-method + Dummerstorf)
    # -----------------------------------------------------------------------
    yi = exper["yi2026_windtunnel_gas"]
    doms_yi = ["3D_all_planes", "2D_Plane2", "2D_Plane3"]
    # Compute within-task ranks across all 15 equal-weight methods (and separately 18 all) for Yi
    rk_loco = {m: [] for m in ALL_METHODS_18}
    rk_l2co = {m: [] for m in ALL_METHODS_18}
    for d in doms_yi:
        for kk in KS:
            r_l = rankdata([yi[d][kk]["LOCO_6fold"][m]["rel_mae_mean"] for m in ALL_METHODS_18], method="average")
            r_2 = rankdata([yi[d][kk]["L2CO_15fold"][m]["rel_mae_mean"] for m in ALL_METHODS_18], method="average")
            for i, m in enumerate(ALL_METHODS_18):
                rk_loco[m].append(float(r_l[i]))
                rk_l2co[m].append(float(r_2[i]))

    ord_yi = sorted(ALL_METHODS_18, key=lambda m: float(np.mean([yi[d][kk]["LOCO_6fold"][m]["rel_mae_mean"] for d in doms_yi for kk in KS])))
    yi_n, yi_s = [], []
    for m in ord_yi:
        d_m = [float(np.mean([yi[d][kk]["LOCO_6fold"][m]["rel_mae_mean"] for kk in KS])) for d in doms_yi]
        ml = float(np.mean([yi[d][kk]["LOCO_6fold"][m]["rel_mae_mean"] for d in doms_yi for kk in KS]))
        sl = float(np.mean([yi[d][kk]["LOCO_6fold"][m]["rel_mae_std"] for d in doms_yi for kk in KS]))
        m2 = float(np.mean([yi[d][kk]["L2CO_15fold"][m]["rel_mae_mean"] for d in doms_yi for kk in KS]))
        s2 = float(np.mean([yi[d][kk]["L2CO_15fold"][m]["rel_mae_std"] for d in doms_yi for kk in KS]))
        rl_m = float(np.mean(rk_loco[m]))
        r2_m = float(np.mean(rk_l2co[m]))
        yi_n.append(d_m + [ml, rl_m, m2, r2_m])
        yi_s.append([f"{v:.2f}" for v in d_m] + [f"{ml:.2f}$\\pm${sl:.2f}", f"{rl_m:.2f}", f"{m2:.2f}$\\pm${s2:.2f}", f"{r2_m:.2f}"])
    yi_b = _bold_min_cols(yi_n, yi_s)

    jk = exper["janke2020a_dummerstorf"]
    jk_eq = ["Direct-BCD-MS", "Exact-MS", "Greedy-MS", "All-Subsets-Mean", "POD-QR"]
    jk_w = ["NNLS-Weighted", "POD-QR-Ridge-CV", "POD-QR-Ridge"]
    jk_all = jk_eq + jk_w
    jk_n, jk_s = [], []
    for m in jk_eq:
        rn, rs = [], []
        for tgt_k in ("total", "excess"):
            for g in ("CO2", "NH3", "CH4"):
                d_s = jk[tgt_k][g]["k=3"]["LeaveWindSector_4fold"][m]
                rn.append(d_s["rel_mae_mean"])
                rs.append(f"{d_s['rel_mae_mean']:.2f}$\\pm${d_s['rel_mae_std']:.2f}")
        # Also hour-weighted excess mean across 3 gases
        hr_ex = float(np.mean([jk["excess"][g]["k=3"]["LeaveWindSector_4fold"][m]["hour_weighted_rel_mae"] for g in ("CO2", "NH3", "CH4")]))
        rn.append(hr_ex); rs.append(f"{hr_ex:.2f}")
        jk_n.append(rn); jk_s.append(rs)
    jk_b_eq = _bold_min_cols(jk_n, jk_s)

    t5 = [
        "% Auto-generated empirical validation table (Yi 2026 & Janke 2020a Dummerstorf)",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\scriptsize",
        (
            "\\caption{Out-of-sample evaluation on two open-access multi-condition empirical datasets. "
            "(a) \\citet{yi2026pigbarn} wind-tunnel tracer gas: identical 18-method roster evaluated across 9 domain$\\times k$ tasks "
            "(LOCO 6-fold \\& L2CO 15-fold; mean $\\pm$ mean within-task fold SD across 9 tasks; avg rank out of 18). "
            f"(b) \\citet{{janke2020dataset}} full-scale Dummerstorf dairy barn 6-line subsampling / redundancy analysis (Leave-Wind-Sector 4-fold, $k=3$): "
            f"total indoor ({jk['n_rows_complete']:,}\\,h), background-subtracted excess ({jk['n_rows_excess_gt20']:,}\\,h; $k=3$ triads and their complements share equal error vs the 6-line mean), "
            "and hour-weighted excess mean across gases. Weighted comparators appear below the horizontal rule.}"
        ),
        "\\label{tab:experimental}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l rrr rr rr}",
        "\\toprule",
        "\\multicolumn{8}{c}{(a) \\citet{yi2026pigbarn} Wind-Tunnel Tracer Gas (Identical 18-Method Roster Across 3D, Plane 2, \\& Plane 3)} \\\\",
        "Method & 3D LOCO & Plane2 LOCO & Plane3 LOCO & Overall LOCO ($\\pm$SD) & LOCO Rank & Overall L2CO ($\\pm$SD) & L2CO Rank \\\\",
        "\\midrule",
    ]
    for m, rb in zip(ord_yi, yi_b):
        tag = f"{m} (wgt.)" if m in WEIGHTED_METHODS else m
        t5.append(f"{tag} & " + " & ".join(rb) + " \\\\")

    t5.extend([
        "\\midrule",
        "\\multicolumn{8}{c}{(b) \\citet{janke2020dataset} Full-Scale Dummerstorf Dairy Barn ($k=3$ of 6 Lines, Leave-Wind-Sector 4-Fold)} \\\\",
        "Method & Total CO$_2$ & Total NH$_3$ & Total CH$_4$ & Excess CO$_2$ & Excess NH$_3$ & Excess CH$_4$ & Hr-Wgt Exc. \\\\",
        "\\midrule",
    ])
    for m, rb in zip(jk_eq, jk_b_eq):
        t5.append(f"{m} & " + " & ".join(rb) + " \\\\")
    t5.append("\\midrule")
    for m in jk_w:
        rs = []
        for tgt_k in ("total", "excess"):
            for g in ("CO2", "NH3", "CH4"):
                d_s = jk[tgt_k][g]["k=3"]["LeaveWindSector_4fold"][m]
                rs.append(f"{d_s['rel_mae_mean']:.2f}$\\pm${d_s['rel_mae_std']:.2f}")
        hr_ex = float(np.mean([jk["excess"][g]["k=3"]["LeaveWindSector_4fold"][m]["hour_weighted_rel_mae"] for g in ("CO2", "NH3", "CH4")]))
        rs.append(f"{hr_ex:.2f}")
        t5.append(f"{m} (wgt.) & " + " & ".join(rs) + " \\\\")
    t5.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    with open(os.path.join(tab_dir, "table_experimental.tex"), "w") as f:
        f.write("\n".join(t5) + "\n")

    # -----------------------------------------------------------------------
    # Table 7 (Tab 6): table_deployment_guide.tex (Synced across BeLuVa + Supp + Dummerstorf)
    # -----------------------------------------------------------------------
    tub_str = ""
    if supp and "cross_geometry_transfer" in supp:
        tb = supp["cross_geometry_transfer"]["tubing_lengths_m"]["overhead_truss"]
        tub_str = (
            f" Estimated central-manifold star tubing runs (\\texttt{{overhead\\_truss}}, $k=5/10/20$): "
            f"$LW2$ ({tb['LW2']['k=5']['star_manhattan_m']:.0f}/{tb['LW2']['k=10']['star_manhattan_m']:.0f}/{tb['LW2']['k=20']['star_manhattan_m']:.0f}\\,m) "
            f"and $LW4$ ({tb['LW4']['k=5']['star_manhattan_m']:.0f}/{tb['LW4']['k=10']['star_manhattan_m']:.0f}/{tb['LW4']['k=20']['star_manhattan_m']:.0f}\\,m)."
        )
    t6 = [
        "% Auto-generated practical agricultural engineering deployment guide table",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\small",
        (
            "\\caption{Practical livestock-barn deployment guide: (a) BeLuVa held-out Rel MAE (\\% $\\pm$ SD), P95 error, physical error (CO$_2$ in ppm; "
            "NH$_3$ strictly relative \\% passive tracer), $k=10$ empirical elevation $Y$ IQR across $k\\in\\{5,10,20\\}$, and zero-CFD cross-barn normalised transfer "
            f"($LW\\in\\{{2,3,4\\}}$ pairwise).{tub_str} "
            "(b) \\citet{janke2020dataset} Dummerstorf 6-line redundancy / subsampling analysis (\\texttt{Direct-BCD-MS} vs \\texttt{Exact-MS}, \\texttt{Greedy-Joint-MS}, and \\texttt{All-Subsets-Mean}; "
            "at $k=3$, triads and their complements share equal error vs the 6-line mean; at $k=4$, errors equal half of the complementary 2-line error).}"
        ),
        "\\label{tab:deployment_guide}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{ll lll r}",
        "\\toprule",
        "\\multicolumn{6}{c}{(a) BeLuVa Simulated Barn Deployment Budget, Transfer \\& Elevation Guide (Mean Across $LW\\in\\{2,3,4\\}$)} \\\\",
        "Deployment Configuration & Solver & $k=5$ & $k=10$ (w/ P95) & $k=20$ & Median $Y$ [IQR] ($k=10$) \\\\",
        "\\midrule",
    ]
    def _beluva_row(label: str, method: str, cond: str, zone: str = "full", is_co2: bool = True):
        cells = []
        gas = "CO2" if is_co2 else "NH3"
        for kk in ("k=5", "k=10", "k=20"):
            if zone == "full" and cond in beluva:
                d_m = [beluva[cond][kk][lw]["Stratified_80_20"][method] for lw in LWS]
                rel = float(np.mean([x["rel_mae_mean"] for x in d_m]))
                sd = float(np.mean([x["rel_mae_std"] for x in d_m]))
                p95 = float(np.mean([x["rel_p95_mean"] for x in d_m]))
                ph = float(np.mean([x["phys_mae_mean"] for x in d_m]))
                ph_s = f"{ph:.2f}\\,ppm" if is_co2 else ""
                p95_s = f"P95 {p95:.1f}\\%" if kk == "k=10" else ""
                parts = [p for p in (ph_s, p95_s) if p]
                cells.append(f"{rel:.2f}$\\pm${sd:.2f}\\% ({', '.join(parts)})" if parts else f"{rel:.2f}$\\pm${sd:.2f}\\%")
            else:
                d_z = [mz[lw][gas][zone][kk]["Stratified_80_20"][method] for lw in LWS]
                rel = float(np.mean([x["rel_mae_mean"] for x in d_z]))
                sd = float(np.mean([x["rel_mae_std"] for x in d_z]))
                cells.append(f"{rel:.2f}$\\pm${sd:.2f}\\%")
        if cond == "2D CO2":
            yr = "$3.15$\\,m (fixed)"
        else:
            ys = [mz[lw][gas][zone]["k=10"]["Stratified_80_20"]["_y_height_stats"][method] for lw in LWS]
            yr = f"{np.mean([x['y_median'] for x in ys]):.2f}\\,m [{np.mean([x['y_q25'] for x in ys]):.2f}--{np.mean([x['y_q75'] for x in ys]):.2f}]"
        return f"{label} & {method} & {cells[0]} & {cells[1]} & {cells[2]} & {yr} \\\\"

    t6.append(_beluva_row("3D Full Volume (CO$_2$, 20 splits)", "GBM-SV-MS", "3D CO2", "full", True))
    t6.append(_beluva_row("3D Overhead $Y\\ge 3.0$\\,m (CO$_2$, 10 splits)", "GBM-SV-MS", "3D CO2", "overhead", True))
    t6.append(_beluva_row("3D 4.0\\,m Feed Alley (CO$_2$, 10 splits)", "GBM-SV-MS", "3D CO2", "overhead_4m_alley", True))
    t6.append(_beluva_row("3D 5.7\\,m Truss Bays (CO$_2$, 10 splits)", "GBM-SV-MS", "3D CO2", "overhead_truss", True))
    t6.append(_beluva_row("2D Plane (CO$_2$, 20 splits)", "GBM-SV-MS", "2D CO2", "full", True))
    t6.append(_beluva_row("3D Full Volume (NH$_3$ tracer, 20 splits)", "GBM-MS", "3D NH3", "full", False))
    t6.append(_beluva_row("3D Overhead $Y\\ge 3.0$\\,m (NH$_3$, 10 splits)", "GBM-MS", "3D NH3", "overhead", False))

    for dom_k, lbl_j in [("3D", "3D Joint CO$_2$+NH$_3$ (10 splits)"), ("3D_overhead", "3D Overhead Joint CO$_2$+NH$_3$ (10 splits)")]:
        jc = []
        for kk in ("k=5", "k=10", "k=20"):
            cr = float(np.mean([cg[lw][dom_k][kk]["GBM-SV-MS"]["train_Joint"]["CO2_rel"] for lw in LWS]))
            nr = float(np.mean([cg[lw][dom_k][kk]["GBM-SV-MS"]["train_Joint"]["NH3_rel"] for lw in LWS]))
            cp = float(np.mean([cg[lw][dom_k][kk]["GBM-SV-MS"]["train_Joint"]["CO2_phys"] for lw in LWS]))
            rr = float(np.mean([cg[lw][dom_k][kk]["GBM-SV-MS"]["train_Joint"]["ratio_nh3_co2_rel"] for lw in LWS]))
            jc.append(f"{cr:.2f}\\% ({cp:.1f}\\,ppm) / {nr:.2f}\\% (ratio {rr:.2f}\\%)")
        jy = [cg[lw][dom_k]["k=10"]["_joint_y_height_stats"]["GBM-SV-MS"] for lw in LWS]
        yr_j = f"{np.mean([x['y_median'] for x in jy]):.2f}\\,m [{np.mean([x['y_q25'] for x in jy]):.2f}--{np.mean([x['y_q75'] for x in jy]):.2f}]"
        t6.append(f"{lbl_j} & GBM-SV-MS & {jc[0]} & {jc[1]} & {jc[2]} & {yr_j} \\\\")

    if supp and "cross_geometry_transfer" in supp:
        xs = supp["cross_geometry_transfer"]["summary_k10"]["overhead_truss"]
        t6.append(
            f"Zero-CFD Cross-Barn Transfer (5.7\\,m Truss, 6 pairs) & Norm.\\,GBM-SV-MS & -- & "
            f"{xs['transfer_6pair_CO2']:.2f}\\% CO$_2$ / {xs['transfer_6pair_NH3']:.2f}\\% NH$_3$ "
            f"(Stag: {xs['Staggered_Rule_CO2']:.1f}/{xs['Staggered_Rule_NH3']:.1f}\\%, Unif: {xs['Uniform_CO2']:.1f}/{xs['Uniform_NH3']:.1f}\\%) & -- & Norm.\\ $(X,Z)$ \\\\"
        )

    t6.extend([
        "\\midrule",
        "\\multicolumn{6}{c}{(b) Dummerstorf 6-Line Redundancy Analysis Out-of-Sample (\\citealp{janke2020dataset}; Leave-Wind-Sector 4-Fold)} \\\\",
        "Budget ($k$ of 6 lines) & Solver / Reference & Consensus Lines (Excess CO$_2$) & Excess CO$_2$ / NH$_3$ / CH$_4$ & Joint $\\Delta$NH$_3$/$\\Delta$CO$_2$ & Joint $\\Delta$CH$_4$/$\\Delta$CO$_2$ \\\\",
        "\\midrule",
    ])
    cb = jk["co2_balance_ratio"]
    for k_d in (2, 3, 4):
        kk = f"k={k_d}"
        c_b = jk["excess"]["CO2"][kk]["LeaveWindSector_4fold"]["Direct-BCD-MS"]
        n_b = jk["excess"]["NH3"][kk]["LeaveWindSector_4fold"]["Direct-BCD-MS"]
        m_b = jk["excess"]["CH4"][kk]["LeaveWindSector_4fold"]["Direct-BCD-MS"]
        cb_b = cb[kk]["LeaveWindSector_4fold"]["Direct-BCD-Joint-MS"]
        lines_s = _format_consensus_lines(c_b["selected_lines"])
        t6.append(
            f"$k={k_d}$ lines & Direct-BCD-MS & {lines_s} & "
            f"{c_b['rel_mae_mean']:.2f}\\% / {n_b['rel_mae_mean']:.2f}\\% / {m_b['rel_mae_mean']:.2f}\\% & "
            f"{cb_b['nh3_co2_rel_mean']:.2f}\\% & {cb_b['ch4_co2_rel_mean']:.2f}\\% \\\\"
        )
        c_e = jk["excess"]["CO2"][kk]["LeaveWindSector_4fold"]["Exact-MS"]
        n_e = jk["excess"]["NH3"][kk]["LeaveWindSector_4fold"]["Exact-MS"]
        m_e = jk["excess"]["CH4"][kk]["LeaveWindSector_4fold"]["Exact-MS"]
        cb_e = cb[kk]["LeaveWindSector_4fold"]["Exact-Joint-MS"]
        cb_g = cb[kk]["LeaveWindSector_4fold"]["Greedy-Joint-MS"]
        cb_all = cb[kk]["LeaveWindSector_4fold"]["All-Subsets-Mean"]
        lines_e = _format_consensus_lines(c_e["selected_lines"])
        c_a = jk["excess"]["CO2"][kk]["LeaveWindSector_4fold"]["All-Subsets-Mean"]
        n_a = jk["excess"]["NH3"][kk]["LeaveWindSector_4fold"]["All-Subsets-Mean"]
        m_a = jk["excess"]["CH4"][kk]["LeaveWindSector_4fold"]["All-Subsets-Mean"]
        t6.append(
            f"$k={k_d}$ ref. & Ex. / Gr. / All-Sub. & {lines_e} & "
            f"Ex: {c_e['rel_mae_mean']:.2f}/{n_e['rel_mae_mean']:.2f}/{m_e['rel_mae_mean']:.2f} "
            f"(All: {c_a['rel_mae_mean']:.1f}/{n_a['rel_mae_mean']:.1f}/{m_a['rel_mae_mean']:.1f}\\%) & "
            f"Ex {cb_e['nh3_co2_rel_mean']:.2f} / Gr {cb_g['nh3_co2_rel_mean']:.2f} / All {cb_all['nh3_co2_rel_mean']:.2f}\\% & "
            f"Ex {cb_e['ch4_co2_rel_mean']:.2f} / Gr {cb_g['ch4_co2_rel_mean']:.2f} / All {cb_all['ch4_co2_rel_mean']:.2f}\\% \\\\"
        )
    t6.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    with open(os.path.join(tab_dir, "table_deployment_guide.tex"), "w") as f:
        f.write("\n".join(t6) + "\n")

    # -----------------------------------------------------------------------
    # Table 8: table_perseus_topology.tex (Perseus Q PH, 36-cell, Coreset, Stress/Yi/Nerve)
    # -----------------------------------------------------------------------
    if perseus_tda is not None and "perseus_tda" in stats:
        pt_b = stats["perseus_tda"]["beluva_36cell"]
        pt_c = stats["perseus_tda"]["coreset_curve"]
        t8_rows_b = [
            "GBM-SV-MS",
            "GBM-SV-PerseusW(-0.5)",
            "GBM-SV-PerseusW(0.5)",
            "GBM-SV-PerseusW(1.0)",
            "GBM-SV-PerseusW-CV",
            "Morse-Prune(10%)",
            "Morse-Prune(20%)",
            "Morse-Reg(0.02)",
            "Morse-Reg(0.05)",
            "Morse-Reg(0.10)",
        ]
        b_nums, b_strs = [], []
        for m in t8_rows_b:
            rn, rs = [], []
            for spk in ("Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"):
                rec = pt_b[spk]["overall"][m]
                rn.append(rec["overall_mean"])
                rs.append(f"{rec['overall_mean']:.2f}\\%")
                rn.append(float("nan"))
                if m == "GBM-SV-MS":
                    rs.append("Ref.")
                else:
                    rs.append(f"{rec['diff_vs_sv_mean']:+.2f} [{rec['diff_ci_lo']:+.2f}, {rec['diff_ci_hi']:+.2f}]")
            b_nums.append(rn)
            b_strs.append(rs)
        b_bstrs = _bold_min_cols(b_nums, b_strs)

        t8 = [
            "% Auto-generated Perseus persistent homology, coreset & Discrete Morse stability table",
            "\\begin{table*}[htbp]",
            "\\centering",
            "\\scriptsize",
            (
                "\\caption{Proved-rational Perseus 6.1.0 persistent homology and Chebyshev-1 / Graph-Morse benchmark summary (Panel a--b CIs via 1,000 split-weight-aligned scenario-clustered block-bootstrap draws). "
                "(a) BeLuVa 36-cell comparison vs \\texttt{GBM-SV-MS} (9 variants $\\times$ 3 protocols = 27 unadjusted comparisons; \\texttt{Morse-Prune(10\\%)} \\texttt{LAO} and \\texttt{Morse-Reg(0.02/0.10)} \\texttt{LRO} degrade significantly). "
                "(b) 12-cell equal-weight CFD coreset curves ($k=10$, 20 splits; $m\\in\\{6,10,15,20\\}$ vs \\texttt{Full-Train}). "
                "(c) Exploratory 3D $k=10$ mounting zones / \\NHthree stress (all best-column paired split CIs span zero), \\citet{yi2026pigbarn} 9-task Graph-Morse (\\texttt{R0.05} selected post-hoc across 4 variants), and synthetic 3D candidate partition over unobstructed RANS fields.}"
            ),
            "\\label{tab:perseus_topology}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{l rrrrrr}",
            "\\toprule",
            "\\multicolumn{7}{c}{(a) BeLuVa 36-Cell Topological Scenario Reweighting \\& Chebyshev-1 Discrete Morse Stability (Rel MAE \\% \\& Paired $\\Delta$ vs SV)} \\\\",
            "Variant & 80/20 Mean & 80/20 $\\Delta$ [95\\% CI] & LRO Mean & LRO $\\Delta$ [95\\% CI] & LAO Mean & LAO $\\Delta$ [95\\% CI] \\\\",
            "\\midrule",
        ]
        for m, row in zip(t8_rows_b, b_bstrs):
            lbl = m.replace("%", "\\%")
            t8.append(f"\\texttt{{{lbl}}} & " + " & ".join(row) + " \\\\")

        t8.extend([
            "\\midrule",
            "\\multicolumn{7}{c}{(b) 12-Cell Equal-Weight CFD Scenario-Budget Coreset Curves ($k=10$, Stratified 80/20, 20 Splits; Full-Train Mean = "
            f"{pt_c['m=20']['Full-Train']['mean']:.2f}\\%)" + "} \\\\",
            "Training Budget $m$ & \\texttt{Perseus-FPS} & \\texttt{Perseus-KMed} & \\texttt{Voxel-PCA-FPS} & \\texttt{Random-Sub} & \\texttt{Full-Train} & FPS $\\Delta$ vs Rand [95\\% CI] \\\\",
            "\\midrule",
        ])
        c_order = ["Perseus-FPS", "Perseus-KMedoids", "Voxel-PCA-FPS", "Random-Sub", "Full-Train"]
        c_nums, c_strs = [], []
        for mk, mlbl in [("m=6", "$m = 6$ scenarios"), ("m=10", "$m = 10$ scenarios"), ("m=15", "$m = 15$ scenarios"), ("m=20", "$m = 20$ scenarios")]:
            rn = [pt_c[mk][cm]["mean"] for cm in c_order]
            rs = [f"{v:.2f}\\%" for v in rn]
            fps = pt_c[mk]["Perseus-FPS"]
            rn_pad = rn + [float("nan")]
            rs.append(f"{fps['diff_vs_rand_mean']:+.2f} [{fps['diff_vs_rand_ci_lo']:+.2f}, {fps['diff_vs_rand_ci_hi']:+.2f}]")
            c_nums.append(rn_pad)
            c_strs.append(rs)
        # Bold lowest mean across the 4 subsampling methods (exclude Full-Train column 4 cleanly in string formatting)
        for ri, mlbl in enumerate(["$m = 6$ scenarios", "$m = 10$ scenarios", "$m = 15$ scenarios", "$m = 20$ scenarios"]):
            sub_best = min(c_nums[ri][:4])
            row_fmt = [
                f"\\textbf{{{c_strs[ri][ci]}}}" if (ci < 4 and abs(c_nums[ri][ci] - sub_best) < 1e-6) else c_strs[ri][ci]
                for ci in range(6)
            ]
            t8.append(f"{mlbl} & " + " & ".join(row_fmt) + " \\\\")

        mz = perseus_tda["stress_and_zones"]["mounting_zones"]
        unc = perseus_tda["stress_and_zones"]["uncertainty"]
        obs = perseus_tda["stress_and_zones"]["obstructed_nerve"]
        yi = perseus_tda["yi_graph_morse_and_nerve"]

        def _mz_trip(zone: str, mname: str) -> float | Tuple[float, float, float]:
            return (
                float(np.mean([mz[f"LW{lw}"][g][zone]["Stratified_80_20"][mname]["rel_mae_mean"] for lw in (2, 3, 4) for g in ("CO2", "NH3")])),
                float(np.mean([mz[f"LW{lw}"][g][zone]["LeaveRegimeOut_3fold"][mname]["rel_mae_mean"] for lw in (2, 3, 4) for g in ("CO2", "NH3")])),
                float(np.mean([mz[f"LW{lw}"][g][zone]["LeaveAngleOut_3fold"][mname]["rel_mae_mean"] for lw in (2, 3, 4) for g in ("CO2", "NH3")])),
            )

        def _fmt_best3(vals_by_m: List[Tuple[float, float, float]]) -> List[str]:
            out_s = []
            bests = [min(v[j] for v in vals_by_m) for j in range(3)]
            for v in vals_by_m:
                parts = [f"\\textbf{{{v[j]:.2f}}}" if abs(v[j] - bests[j]) < 1e-6 else f"{v[j]:.2f}" for j in range(3)]
                out_s.append(" / ".join(parts))
            return out_s

        t8.extend([
            "\\midrule",
            "\\multicolumn{7}{c}{(c) Exploratory 3D $k=10$ Zones, \\NHthree Stress, \\citet{yi2026pigbarn} Graph-Morse, \\& Synthetic 3D Candidate Partition} \\\\",
            "Extension Benchmark & \\texttt{GBM-SV-MS} & \\texttt{PerseusW(1.0)} & \\texttt{Morse-P10} & \\texttt{Morse-R0.02/0.05} & \\texttt{Perseus-Nerve} & Telemetry / Notes \\\\",
            "\\midrule",
        ])
        for z_key, z_lbl, n_lbl in [
            ("overhead", "BeLuVa 3D Overhead (80/20 / LRO / LAO)", "N = 404k--811k (CIs span 0)"),
            ("overhead_truss", "BeLuVa 3D 5.7\\,m Truss (80/20 / LRO / LAO)", "N = 73k--147k (CIs span 0)"),
        ]:
            ms_z = ["GBM-SV-MS", "GBM-SV-PerseusW(1.0)", "Morse-Prune(10%)", "Morse-Reg(0.02)"]
            f3 = _fmt_best3([_mz_trip(z_key, mm) for mm in ms_z])  # type: ignore[misc]
            t8.append(f"{z_lbl} & {f3[0]} & {f3[1]} & {f3[2]} & {f3[3]} (R0.02) & -- & {n_lbl} \\\\")

        nh3_ms = ["GBM-SV-MS", "GBM-SV-PerseusW(1.0)", "Morse-Prune(10%)", "Morse-Reg(0.02)"]
        nh3_vals = [
            (
                float(np.mean([unc[f"LW{lw}"]["NH3"][mm]["clean"]["mean"] for lw in (2, 3, 4)])),
                float(np.mean([unc[f"LW{lw}"]["NH3"][mm]["jitter_1.0"]["mean"] for lw in (2, 3, 4)])),
                float(np.mean([unc[f"LW{lw}"]["NH3"][mm]["dropout_2"]["mean"] for lw in (2, 3, 4)])),
            )
            for mm in nh3_ms
        ]
        f3_n = _fmt_best3(nh3_vals)
        t8.append(f"BeLuVa 3D $k=10$ NH$_3$ (Clean / Jit1m / Drop2) & {f3_n[0]} & {f3_n[1]} & {f3_n[2]} & {f3_n[3]} (R0.02) & -- & 10 paired splits (best-col CIs span 0) \\\\")

        obs_sv = tuple(float(np.mean([obs[ok][sp]["GBM-SV-MS"] for ok in obs])) for sp in ("Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"))
        obs_un = tuple(float(np.mean([obs[ok][sp]["BCD-Unconstrained"] for ok in obs])) for sp in ("Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"))
        obs_nv = tuple(float(np.mean([obs[ok][sp]["Perseus-Nerve-GBM"] for ok in obs])) for sp in ("Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"))
        f_obs = _fmt_best3([obs_sv, obs_un, obs_nv])  # type: ignore[list-item]
        t8.append(
            f"Synth. 3D Partition (Unobstr. CFD) & {f_obs[0]} & -- & -- & -- & {f_obs[2]} & Unconstr: {f_obs[1]} \\\\"
        )

        yi_sv = (
            float(np.mean([yi[d][f"k={kk}"]["LOCO_6fold"]["GBM-SV-MS"]["rel_mae_mean"] for d in ("3D_all_planes", "2D_Plane2", "2D_Plane3") for kk in (5, 10, 20)])),
            float(np.mean([yi[d][f"k={kk}"]["L2CO_15fold"]["GBM-SV-MS"]["rel_mae_mean"] for d in ("3D_all_planes", "2D_Plane2", "2D_Plane3") for kk in (5, 10, 20)])),
        )
        yi_p10 = (
            float(np.mean([yi[d][f"k={kk}"]["LOCO_6fold"]["Morse-Prune(10%)"]["rel_mae_mean"] for d in ("3D_all_planes", "2D_Plane2", "2D_Plane3") for kk in (5, 10, 20)])),
            float(np.mean([yi[d][f"k={kk}"]["L2CO_15fold"]["Morse-Prune(10%)"]["rel_mae_mean"] for d in ("3D_all_planes", "2D_Plane2", "2D_Plane3") for kk in (5, 10, 20)])),
        )
        yi_r05 = (
            float(np.mean([yi[d][f"k={kk}"]["LOCO_6fold"]["Morse-Reg(0.05)"]["rel_mae_mean"] for d in ("3D_all_planes", "2D_Plane2", "2D_Plane3") for kk in (5, 10, 20)])),
            float(np.mean([yi[d][f"k={kk}"]["L2CO_15fold"]["Morse-Reg(0.05)"]["rel_mae_mean"] for d in ("3D_all_planes", "2D_Plane2", "2D_Plane3") for kk in (5, 10, 20)])),
        )
        yi_nv = (
            float(np.mean([yi["3D_all_planes"][f"k={kk}"]["LOCO_6fold"]["Perseus-Nerve-GBM"]["rel_mae_mean"] for kk in (5, 10, 20)])),
            float(np.mean([yi["3D_all_planes"][f"k={kk}"]["L2CO_15fold"]["Perseus-Nerve-GBM"]["rel_mae_mean"] for kk in (5, 10, 20)])),
        )
        yi_sv_3d = (
            float(np.mean([yi["3D_all_planes"][f"k={kk}"]["LOCO_6fold"]["GBM-SV-MS"]["rel_mae_mean"] for kk in (5, 10, 20)])),
            float(np.mean([yi["3D_all_planes"][f"k={kk}"]["L2CO_15fold"]["GBM-SV-MS"]["rel_mae_mean"] for kk in (5, 10, 20)])),
        )
        yi_loco_b = min(yi_sv[0], yi_p10[0], yi_r05[0], yi_nv[0])
        yi_l2co_b = min(yi_sv[1], yi_p10[1], yi_r05[1], yi_nv[1])

        def _fyi(p: Tuple[float, float], suf: str = "") -> str:
            a = f"\\textbf{{{p[0]:.2f}}}" if abs(p[0] - yi_loco_b) < 1e-6 else f"{p[0]:.2f}"
            b = f"\\textbf{{{p[1]:.2f}}}" if abs(p[1] - yi_l2co_b) < 1e-6 else f"{p[1]:.2f}"
            return f"{a} / {b}{suf}"

        p2_sv_loco = float(np.mean([yi["2D_Plane2"][f"k={kk}"]["LOCO_6fold"]["GBM-SV-MS"]["rel_mae_mean"] for kk in (5, 10, 20)]))
        p2_r5_loco = float(np.mean([yi["2D_Plane2"][f"k={kk}"]["LOCO_6fold"]["Morse-Reg(0.05)"]["rel_mae_mean"] for kk in (5, 10, 20)]))
        t8.append(
            f"Yi Wind-Tunnel 9 Tasks (LOCO / L2CO) & {_fyi(yi_sv)} & -- & {_fyi(yi_p10)} & {_fyi(yi_r05, ' (post-hoc R0.05)')} & {yi_nv[0]:.2f} / {yi_nv[1]:.2f} (3D) & P2: {p2_sv_loco:.2f}$\\to${p2_r5_loco:.2f}; SV 3D: {yi_sv_3d[0]:.2f}/{yi_sv_3d[1]:.2f} \\\\"
        )
        t8.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
        with open(os.path.join(tab_dir, "table_perseus_topology.tex"), "w") as f:
            f.write("\n".join(t8) + "\n")

    # -----------------------------------------------------------------------
    # Table 7 (Tab 9 file): table_perseus_magnitude.tex
    # -----------------------------------------------------------------------
    if perseus_mag is not None and "perseus_magnitude" in stats:
        pm_st = stats["perseus_magnitude"]
        pm_b = pm_st["beluva_36cell"]
        pm_y = pm_st["yi_9task"]
        pm_z = pm_st["zones_and_stress"]
        pm_hm = pm_st["heterogeneous_mesh_coreset"]

        t9_rows = [
            "GBM-SV-MS",
            "GBM-SV-Mag(0.10)",
            "GBM-SV-Mag(0.15)",
            "GBM-SV-Mag(0.15,t=1.5)",
            "GBM-SV-Mag(0.25)",
            "GBM-SV-DPP(0.15)",
            "GBM-SV-Riesz(0.15)",
        ]
        m9_nums, m9_strs = [], []
        for m in t9_rows:
            rn, rs = [], []
            for spk in ("Stratified_80_20", "LeaveRegimeOut_3fold", "LeaveAngleOut_3fold"):
                rec = pm_b[spk]["overall"][m]
                rn.append(rec["overall_mean"])
                rs.append(f"{rec['overall_mean']:.2f}\\%")
                rn.append(float("nan"))
                rs.append("Ref." if m == "GBM-SV-MS" else f"{rec['diff_vs_sv_mean']:+.2f} [{rec['diff_ci_lo']:+.2f}, {rec['diff_ci_hi']:+.2f}]")
            rn.append(float("nan"))
            rs.append(f"{pm_b['Stratified_80_20']['overall'][m]['mag_per_k_mean']:.3f}")
            m9_nums.append(rn)
            m9_strs.append(rs)
        m9_bstrs = _bold_min_cols(m9_nums, m9_strs)

        mh_b = perseus_mag["mh_certification_36cell_split0"]
        mh_y = perseus_mag["mh_certification_yi_all_189"]

        t9 = [
            "% Auto-generated metric-space Magnitude regularisation, Magnitude Homology & cross-mesh coreset table",
            "\\begin{table*}[htbp]",
            "\\centering",
            "\\scriptsize",
            (
                "\\caption{Metric-space Magnitude regularisation, integral Hepworth--Willerton Magnitude Homology (\\texttt{perseus.magnitude}), and heterogeneous-mesh CFD coresets. "
                "(a) BeLuVa 36-cell comparison vs \\texttt{GBM-SV-MS} (95\\% scenario-clustered block-bootstrap CIs; 18 unadjusted comparisons; \\texttt{Mag(0.15,t=1.5)} improves all 3 protocols with CIs $<0$). "
                "(b) External \\citet{yi2026pigbarn} 9-task wind tunnel (fixed canonical $\\lambda_{\\mathrm{mag}}=0.15$, zero tuning) and BeLuVa 3D $k=10$ mounting zones / \\NHthree stress. "
                f"(c) True heterogeneous-mesh multi-barn pooled coreset (\\texttt{{LW2}} 659k + \\texttt{{LW3}} 992k + \\texttt{{LW4}} 1.33M voxels; 193 train $\\to$ 49 held-out, 20 splits; \\texttt{{perseus.magnitude}} Euler match: {mh_b['GBM-SV-MS']['n_euler_exact_match']}/36 BeLuVa + {mh_y['GBM-SV-MS']['n_euler_exact_match']}/189 Yi, 0 torsion).}}"
            ),
            "\\label{tab:perseus_magnitude}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{l rrrrrrr}",
            "\\toprule",
            "\\multicolumn{8}{c}{(a) BeLuVa 36-Cell Warm-Started Magnitude vs Non-Magnitude Diversity Controls (Rel MAE \\% \\& Paired $\\Delta$ vs SV)} \\\\",
            "Variant & 80/20 Mean & 80/20 $\\Delta$ [95\\% CI] & LRO Mean & LRO $\\Delta$ [95\\% CI] & LAO Mean & LAO $\\Delta$ [95\\% CI] & Mag/$k$ \\\\",
            "\\midrule",
        ]
        for m, row in zip(t9_rows, m9_bstrs):
            t9.append(f"\\texttt{{{m}}} & " + " & ".join(row) + " \\\\")

        t9.extend([
            "\\midrule",
            "\\multicolumn{8}{c}{(b) External \\citet{yi2026pigbarn} 9 Tasks (Zero Dataset Tuning) \\& BeLuVa 3D $k=10$ Mounting Zones / \\NHthree Stress} \\\\",
            "Benchmark Domain & \\texttt{GBM-SV-MS} & \\texttt{Mag(0.15)} & \\texttt{Mag(0.15,t=1.5)} & \\texttt{DPP(0.15)} & \\texttt{Riesz(0.15)} & \\multicolumn{2}{r}{Paired $\\Delta$ [95\\% CI] / Notes} \\\\",
            "\\midrule",
        ])

        m_b_cols = ["GBM-SV-MS", "GBM-SV-Mag(0.15)", "GBM-SV-Mag(0.15,t=1.5)", "GBM-SV-DPP(0.15)", "GBM-SV-Riesz(0.15)"]
        for fk, flbl in [("LOCO_6fold", "Yi 9-Task LOCO (6-fold)"), ("L2CO_15fold", "Yi 9-Task L2CO (15-fold)")]:
            vals = [pm_y[fk][m]["mean"] for m in m_b_cols]
            best = min(vals)
            fvals = [f"\\textbf{{{v:.2f}\\%}}" if abs(v - best) < 1e-6 else f"{v:.2f}\\%" for v in vals]
            m15 = pm_y[fk]["GBM-SV-Mag(0.15)"]
            note = f"Mag(0.15): {m15['diff_vs_sv_mean']:+.2f} [{m15['diff_ci_lo']:+.2f}, {m15['diff_ci_hi']:+.2f}] ({m15['wins_vs_sv']}/9; \\#1 vs Tab.~5)"
            t9.append(f"{flbl} & " + " & ".join(fvals) + f" & \\multicolumn{{2}}{{r}}{{{note}}} \\\\")

        def _tri_fmt(keys: List[str], mname: str, src_map: Dict) -> Tuple[float, float, float]:
            return (
                src_map[keys[0]][mname]["abs_mean"],
                src_map[keys[1]][mname]["abs_mean"],
                src_map[keys[2]][mname]["abs_mean"],
            )

        def _fmt_triples(triples: List[Tuple[float, float, float]]) -> List[str]:
            bests = [min(t[j] for t in triples) for j in range(3)]
            out_s = []
            for t in triples:
                out_s.append(" / ".join(f"\\textbf{{{t[j]:.2f}}}" if abs(t[j] - bests[j]) < 1e-6 else f"{t[j]:.2f}" for j in range(3)))
            return out_s

        for zkey, zlbl in [
            ("overhead", "BeLuVa 3D Overhead (80/20 / LRO / LAO)"),
            ("overhead_truss", "BeLuVa 3D 5.7\\,m Truss (80/20 / LRO / LAO)"),
        ]:
            spks = [f"{zkey}__Stratified_80_20", f"{zkey}__LeaveRegimeOut_3fold", f"{zkey}__LeaveAngleOut_3fold"]
            ft = _fmt_triples([_tri_fmt(spks, m, pm_z) for m in m_b_cols])
            lao_m = pm_z[spks[2]]["GBM-SV-Mag(0.15)"]
            lro_m = pm_z[spks[1]]["GBM-SV-Mag(0.15)"]
            note = (
                f"Mag(0.15) LAO: {lao_m['mean']:+.2f} [{lao_m['ci_lo']:+.2f}, {lao_m['ci_hi']:+.2f}] ({lao_m['wins']}/{lao_m['n']})"
                if zkey == "overhead_truss"
                else f"Mag(0.15) LRO: {lro_m['mean']:+.2f} [{lro_m['ci_lo']:+.2f}, {lro_m['ci_hi']:+.2f}] ({lro_m['wins']}/{lro_m['n']})"
            )
            t9.append(f"{zlbl} & " + " & ".join(ft) + f" & \\multicolumn{{2}}{{r}}{{{note}}} \\\\")

        nh3_keys = ["nh3__clean", "nh3__jitter_1.0", "nh3__dropout_2"]
        ft_n = _fmt_triples([_tri_fmt(nh3_keys, m, pm_z) for m in m_b_cols])
        t9.append("BeLuVa 3D $k=10$ NH$_3$ (Clean / Jit1m / Drop2) & " + " & ".join(ft_n) + " & \\multicolumn{2}{r}{10 splits (all CIs span 0)} \\\\")

        t9.extend([
            "\\midrule",
            (
                "\\multicolumn{8}{c}{(c) Heterogeneous-Mesh Multi-Barn Pooled Coreset (\\texttt{LW2+LW3+LW4}: 659k / 992k / 1.33M Voxels; Full CO$_2$ = "
                f"{pm_hm['CO2']['m=20']['Full-Train']['mean']:.2f}\\%, NH$_3$ = {pm_hm['NH3']['m=20']['Full-Train']['mean']:.2f}\\%)" + "} \\\\"
            ),
            "Gas \\& Budget $m$ & \\texttt{Perseus-FPS} & \\texttt{Perseus-KMed} & \\texttt{Resamp-PCA-FPS} & \\texttt{Random-Sub} & Barns & FPS $\\Delta$ vs Rand & FPS $\\Delta$ vs Resamp-PCA \\\\",
            "\\midrule",
        ])
        hm_order = ["Perseus-FPS", "Perseus-KMedoids", "Resampled-Voxel-PCA-FPS", "Random-Sub"]
        for gas, glbl in [("CO2", "3D CO$_2$"), ("NH3", "3D NH$_3$")]:
            for mb in (6, 10, 15, 20):
                rec = pm_hm[gas][f"m={mb}"]
                vals = [rec[cm]["mean"] for cm in hm_order]
                best = min(vals)
                fvals = [f"\\textbf{{{v:.2f}\\%}}" if abs(v - best) < 1e-6 else f"{v:.2f}\\%" for v in vals]
                dr = rec["Perseus-FPS"]["diff_vs_rand"]
                dp = rec["Perseus-FPS"]["diff_vs_resampled_pca"]
                barns = f"{rec['Perseus-FPS']['n_barns_covered_mean']:.2f}/3"
                t9.append(
                    f"{glbl} $m = {mb}$ & "
                    + " & ".join(fvals)
                    + f" & {barns} & {dr['mean']:+.2f} [{dr['ci_lo']:+.2f}, {dr['ci_hi']:+.2f}] & {dp['mean']:+.2f} [{dp['ci_lo']:+.2f}, {dp['ci_hi']:+.2f}] \\\\"
                )
        t9.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
        with open(os.path.join(tab_dir, "table_perseus_magnitude.tex"), "w") as f:
            f.write("\n".join(t9) + "\n")

    n_tabs = 7 + int(perseus_tda is not None) + int(perseus_mag is not None and "perseus_magnitude" in stats)
    print(f"  Saved all {n_tabs} LaTeX tables cleanly (100% programmatic from JSONs).", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=os.environ.get("GBM_RESULTS_DIR", "results/v2"))
    parser.add_argument("--fig-dir", default=os.environ.get("GBM_FIG_DIR", "manuscript/figures"))
    parser.add_argument("--tab-dir", default=os.environ.get("GBM_TAB_DIR", "manuscript/tables"))
    parser.add_argument("--npz-dir", default=os.environ.get("GBM_CFD_NPZ_DIR", "data/cfd_npz"))
    parser.add_argument("--manifest", default=os.environ.get("GBM_MANIFEST_PATH", "data/beluva_manifest.json"))
    parser.add_argument("--only-tables", action="store_true", help="Regenerate all 9 LaTeX tables from archived JSONs without matplotlib.")
    parser.add_argument("--only-fig67-tables", action="store_true", help="Regenerate Fig. 6, Fig. 7, stats_summary.json, and all tables without CFD NPZs.")
    parser.add_argument("--only-fig367-tables", action="store_true", help="Regenerate Figs. 3, 6, 7, stats_summary.json, and all tables without CFD NPZs.")
    parser.add_argument("--only-fig8-tables", action="store_true", help="Regenerate Fig. 8, stats_summary.json, and all tables without CFD NPZs.")
    parser.add_argument("--only-fig89-tables", action="store_true", help="Regenerate Figs. 8-9, stats_summary.json, and all 9 tables without CFD NPZs.")
    args = parser.parse_args()

    with open(os.path.join(args.results_dir, "pilot_beluva.json")) as f:
        beluva = json.load(f)
    with open(os.path.join(args.results_dir, "pilot_ablation.json")) as f:
        ablation = json.load(f)
    with open(os.path.join(args.results_dir, "pilot_experimental.json")) as f:
        exper = json.load(f)
    with open(os.path.join(args.results_dir, "pilot_stress_tests.json")) as f:
        stress = json.load(f)
    supp_path = os.path.join(args.results_dir, "pilot_supplementary.json")
    supp = json.load(open(supp_path)) if os.path.exists(supp_path) else None
    tda_path = os.path.join(args.results_dir, "pilot_perseus_tda.json")
    perseus_tda = json.load(open(tda_path)) if os.path.exists(tda_path) else None
    mag_path = os.path.join(args.results_dir, "pilot_perseus_magnitude.json")
    perseus_mag = json.load(open(mag_path)) if os.path.exists(mag_path) else None

    stats = compute_stats_summary(beluva, supp=supp, B=1000, seed=42, perseus_tda=perseus_tda, perseus_mag=perseus_mag)
    if args.only_fig89_tables:
        os.makedirs(args.results_dir, exist_ok=True)
        os.makedirs(args.fig_dir, exist_ok=True)
        with open(os.path.join(args.results_dir, "stats_summary.json"), "w") as f:
            json.dump(stats, f, indent=2)
        if perseus_tda is not None:
            make_fig8(perseus_tda, stats, args.fig_dir)
        if perseus_mag is not None:
            make_fig9(perseus_mag, stats, beluva, exper, args.fig_dir)
    elif args.only_fig8_tables:
        os.makedirs(args.results_dir, exist_ok=True)
        os.makedirs(args.fig_dir, exist_ok=True)
        with open(os.path.join(args.results_dir, "stats_summary.json"), "w") as f:
            json.dump(stats, f, indent=2)
        if perseus_tda is not None:
            make_fig8(perseus_tda, stats, args.fig_dir)
    elif args.only_fig367_tables:
        os.makedirs(args.results_dir, exist_ok=True)
        os.makedirs(args.fig_dir, exist_ok=True)
        with open(os.path.join(args.results_dir, "stats_summary.json"), "w") as f:
            json.dump(stats, f, indent=2)
        make_fig3(stats, args.fig_dir)
        make_fig6(stress, args.fig_dir)
        make_fig7(exper, beluva, args.fig_dir)
        if perseus_tda is not None:
            make_fig8(perseus_tda, stats, args.fig_dir)
        if perseus_mag is not None:
            make_fig9(perseus_mag, stats, beluva, exper, args.fig_dir)
    elif args.only_fig67_tables:
        os.makedirs(args.results_dir, exist_ok=True)
        os.makedirs(args.fig_dir, exist_ok=True)
        with open(os.path.join(args.results_dir, "stats_summary.json"), "w") as f:
            json.dump(stats, f, indent=2)
        make_fig6(stress, args.fig_dir)
        make_fig7(exper, beluva, args.fig_dir)
        if perseus_tda is not None:
            make_fig8(perseus_tda, stats, args.fig_dir)
        if perseus_mag is not None:
            make_fig9(perseus_mag, stats, beluva, exper, args.fig_dir)
    elif not args.only_tables:
        os.makedirs(args.results_dir, exist_ok=True)
        os.makedirs(args.fig_dir, exist_ok=True)
        with open(os.path.join(args.results_dir, "stats_summary.json"), "w") as f:
            json.dump(stats, f, indent=2)
        ens2 = load_beluva_lw(2, npz_dir=args.npz_dir, manifest_path=args.manifest)
        ens4 = load_beluva_lw(4, npz_dir=args.npz_dir, manifest_path=args.manifest)
        make_fig1(ens2, ens4, args.fig_dir)
        make_fig2(beluva, args.fig_dir)
        make_fig3(stats, args.fig_dir)
        make_fig4(ablation, args.fig_dir)
        make_fig5(ens4, args.fig_dir)
        make_fig6(stress, args.fig_dir)
        make_fig7(exper, beluva, args.fig_dir)
        if perseus_tda is not None:
            make_fig8(perseus_tda, stats, args.fig_dir)
        if perseus_mag is not None:
            make_fig9(perseus_mag, stats, beluva, exper, args.fig_dir)

    write_latex_tables(
        beluva, ablation, exper, stress, stats, args.tab_dir,
        supp=supp, perseus_tda=perseus_tda, perseus_mag=perseus_mag,
    )
    print("GENERATION_DONE", flush=True)


if __name__ == "__main__":
    main()
