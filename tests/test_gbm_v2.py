"""Standalone CPU unit tests for GBM v2 (synthetic grids only; no BeLuVa files required)."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from gbm import (
    BarnEnsemble,
    aggregate_2stage_from_precomputed,
    build_d_minus_1_cover,
    build_data_driven_mapper_cover,
    build_soft_voronoi_cover,
    compute_metrics,
    extract_domain,
    factor_k_aspect,
    find_optimal_k_points_gbm_2D,
    find_optimal_k_points_gbm_3D,
    fit_gable_roof_mask,
    fit_nnls_simplex_weights,
    fit_pod_qr_ridge,
    fit_pod_qr_ridge_cv,
    make_beluva_splits,
    measure_cover_overlap,
    precompute_2stage_coords,
    prepare_objective,
    run_method,
    solve_bcd,
)
from gbm.methods import eval_loss_vec, fit_gbm_2stage, fit_pod_qr, fit_pso_ms


def _make_synthetic_ensemble(S: int = 12, lw: int = 2) -> BarnEnsemble:
    nx, ny, nz = 20, 12, 20 * lw
    xs = np.linspace(-10.0, 10.0, nx, dtype=np.float32)
    ys = np.linspace(0.4, 11.2, ny, dtype=np.float32)
    zs = np.linspace(-20.0, 20.0, nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # Gable roof equation y_roof = 11.0 - 0.35 * |x|; zero_vel above roof
    roof_ref = 11.0 - 0.35 * np.abs(X)
    zv = Y > roof_ref
    inside, roof_y_x = fit_gable_roof_mask(xs, ys, zv)

    rng = np.random.default_rng(123)
    co2 = np.empty((S, nx, ny, nz), dtype=np.float32)
    nh3 = np.empty((S, nx, ny, nz), dtype=np.float32)
    regimes = ["For", "Mix", "Nat"] * (S // 3)
    angles = ["0deg", "45deg", "90deg"] * (S // 3)
    openings = ["Open"] * S
    keys = [f"syn_{i}_{regimes[i]}_{angles[i]}" for i in range(S)]

    for s in range(S):
        cx = float(rng.uniform(-5.0, 5.0))
        cz = float(rng.uniform(-10.0, 10.0))
        co2[s] = (3.0e-5 + 2.0e-5 * np.exp(-((X - cx) ** 2 + (Z - cz) ** 2) / 50.0) * np.exp(-0.1 * Y)).astype(np.float32)
        nh3[s] = (2.0e-9 + 6.0e-9 * np.exp(-((X - cx) ** 2 + (Y - 1.5) ** 2 + (Z - cz) ** 2) / 18.0)).astype(np.float32)

    return BarnEnsemble(
        lw=lw,
        xs=xs,
        ys=ys,
        zs=zs,
        inside_roof=inside,
        roof_y_x=roof_y_x,
        y_plane_idx=int(np.argmin(np.abs(ys - 3.15))),
        keys=keys,
        regimes=regimes,
        openings=openings,
        angles=angles,
        co2=co2,
        nh3=nh3,
    )


def test_synthetic_gable_mask_and_mounting_zones():
    ens = _make_synthetic_ensemble(S=12, lw=2)
    C_full, mu_full, coords_full = extract_domain(ens, "CO2", "3D", zone="full")
    C_over, mu_over, coords_over = extract_domain(ens, "CO2", "3D", zone="overhead")
    C_alley, mu_alley, coords_alley = extract_domain(ens, "CO2", "3D", zone="overhead_4m_alley")
    C_truss, mu_truss, coords_truss = extract_domain(ens, "CO2", "3D", zone="overhead_truss")
    C_roof, mu_roof, coords_roof = extract_domain(ens, "CO2", "3D", zone="roof_near")
    C_anim, mu_anim, coords_anim = extract_domain(ens, "CO2", "3D", zone="animal")
    C_2d, mu_2d, coords_2d = extract_domain(ens, "CO2", "2D", zone="full")

    assert C_full.shape[1] == int(ens.inside_roof.sum())
    assert coords_2d.shape[1] == 2
    assert len(coords_over) > 100 and coords_over[:, 1].min() >= 3.0
    assert len(coords_alley) > 50 and len(coords_alley) < len(coords_over)
    in_center = np.abs(coords_alley[:, 0]) <= 3.5
    assert coords_alley[in_center, 1].min() >= 4.0
    assert len(coords_truss) > 20 and len(coords_truss) < len(coords_over)
    assert len(coords_roof) > 50 and coords_roof[:, 1].min() >= 3.0
    assert len(coords_anim) > 50 and coords_anim[:, 1].max() <= 2.5
    # Ground-truth volume mean must be identical across all zones and 2D
    for m_other in (mu_over, mu_alley, mu_truss, mu_roof, mu_anim, mu_2d):
        assert np.allclose(mu_full, m_other)


def test_true_overlapping_covers_and_mapper_nerve():
    ens = _make_synthetic_ensemble(S=12, lw=2)
    C, mu, coords = extract_domain(ens, "CO2", "3D", zone="full")
    M, _ = prepare_objective(C, mu, "rel")

    assert factor_k_aspect(10, 2.0) == (2, 5)
    p0 = build_d_minus_1_cover(coords, 10, "3D", 2, overlap_pct=0.0, variant="XZ")
    p50 = build_d_minus_1_cover(coords, 10, "3D", 2, overlap_pct=50.0, variant="XZ")
    assert len(np.unique(np.concatenate(p0))) == len(coords)
    assert sum(len(p) for p in p50) > sum(len(p) for p in p0)
    inter = sum(1 for i in range(10) for j in range(i + 1, 10) if len(np.intersect1d(p50[i], p50[j])) > 0)
    assert inter >= 8

    sv0 = build_soft_voronoi_cover(coords[:, [0, 2]], 5, overlap_pct=0.0, seed=0)
    sv50 = build_soft_voronoi_cover(coords[:, [0, 2]], 5, overlap_pct=50.0, seed=0)
    assert sum(len(p) for p in sv50) > sum(len(p) for p in sv0)

    pools_map, nerve = build_data_driven_mapper_cover(coords, M, 8, overlap_pct=50.0, seed=0)
    assert len(pools_map) == 8
    assert nerve["n_raw_nodes"] >= 1


def test_bcd_monotonic_and_exact_1opt():
    rng = np.random.default_rng(7)
    S, N, k = 20, 400, 6
    coords = rng.uniform(0, 10, size=(N, 3)).astype(np.float32)
    C = np.exp(rng.normal(0, 0.5, size=(S, N))).astype(np.float32) * 1e-6
    mu = C.mean(axis=1, dtype=np.float64)
    M, target = prepare_objective(C, mu, "rel")
    pools = build_soft_voronoi_cover(coords[:, [0, 2]], k, overlap_pct=50.0)
    sel, info = solve_bcd(M, target, coords, pools)
    assert len(np.unique(sel)) == k
    assert info["hit_cap"] == 0
    best_loss = eval_loss_vec(M, target, sel)
    assert abs(best_loss - info["train_loss"]) < 1e-6

    occ = set(sel.tolist())
    # Exact working-precision (float32) scan-form epsilon-1-opt check matching solve_bcd
    k_target = np.float32(k) * target
    loss_f32 = float(np.abs(M[:, sel].sum(axis=1) - k_target).mean()) / float(k)
    tol_f32 = info["tol_rel"] * max(loss_f32, info["scale_floor"])
    for r in range(k):
        assert int(sel[r]) in set(pools[r].tolist())
        rem_diff = M[:, [int(sel[j]) for j in range(k) if j != r]].sum(axis=1) - k_target
        for cand in pools[r]:
            ic = int(cand)
            if ic in occ and ic != int(sel[r]):
                continue
            cand_loss_f32 = float(np.abs(M[:, ic] + rem_diff).mean()) / float(k)
            # Incremental cur_sum subtraction in solve_bcd vs fresh sum differs by at most 2e-7 rel in float32
            assert cand_loss_f32 >= loss_f32 - tol_f32 - 5e-8


def test_scale_invariance_and_no_mutation():
    rng = np.random.default_rng(123)
    S, N, k = 12, 300, 5
    coords = rng.uniform(0, 10, size=(N, 2)).astype(np.float32)
    C1 = rng.uniform(1.0, 5.0, size=(S, N)).astype(np.float32) * 1e-5
    mu1 = C1.mean(axis=1, dtype=np.float64)
    C2 = (C1 * 1e-4).astype(np.float32)
    mu2 = mu1 * 1e-4
    C1_copy = C1.copy()

    for m in [
        "GBM-SV-MS", "GBM-MS", "GBM-Mapper-MS", "BCD-Unconstrained-MS",
        "Greedy-MS", "POD-QR", "SA-MS", "GA-MS", "PSO-MS",
        "GBM-2Stage", "Greedy-2Stage", "KMC-2Stage",
    ]:
        idx1, _ = run_method(m, C1, mu1, coords, k, dim="2D", lw=2, seed=42)
        idx2, _ = run_method(m, C2, mu2, coords, k, dim="2D", lw=2, seed=42)
        assert len(np.unique(idx1)) == k
        e1 = compute_metrics(C1, mu1, idx1)["rel_mae_pct"]
        e2 = compute_metrics(C2, mu2, idx2)["rel_mae_pct"]
        assert abs(e1 - e2) < 1e-2, f"{m} not scale-invariant: {e1} vs {e2}"
        if m in ("GBM-SV-MS", "GBM-MS", "BCD-Unconstrained-MS", "Greedy-MS"):
            assert np.array_equal(idx1, idx2), f"{m} layout changed across uniform scaling above floor"
    assert np.array_equal(C1, C1_copy)


def test_pod_qr_tall_matrix():
    rng = np.random.default_rng(77)
    S, N, k = 2000, 6, 3
    coords = rng.uniform(-10, 10, size=(N, 3)).astype(np.float32)
    C = np.exp(rng.normal(0, 0.3, size=(S, N))).astype(np.float32) * 1e-4
    mu = C.mean(axis=1, dtype=np.float64)
    M, _ = prepare_objective(C, mu, "rel")

    t0 = time.perf_counter()
    sel = fit_pod_qr(M, coords, k)
    assert time.perf_counter() - t0 < 0.2
    assert len(np.unique(sel)) == k

    M_c = (M - M.mean(axis=0, keepdims=True)).astype(np.float64)
    _, _, vt = np.linalg.svd(M_c, full_matrices=False)
    V_work = vt[:k].copy()
    ref = []
    for _ in range(k):
        sq = np.einsum("ij,ij->j", V_work, V_work)
        for idx in ref:
            sq[idx] = -1.0
        piv = int(np.argmax(sq))
        ref.append(piv)
        v = V_work[:, piv]
        vn = v / np.linalg.norm(v)
        V_work -= np.outer(vn, vn @ V_work)
    assert np.array_equal(sel, np.array(ref, dtype=np.int32))


def test_2stage_precompute_and_splits_equivalence():
    ens = _make_synthetic_ensemble(S=18, lw=2)
    splits = make_beluva_splits(ens.regimes, ens.angles, n_random=3, seed=42)
    assert len(splits["Stratified_80_20"]) == 3
    assert len(splits["LeaveAngleOut_3fold"]) == 3
    assert len(splits["LeaveRegimeOut_3fold"]) == 3

    C, mu, coords = extract_domain(ens, "CO2", "3D", zone="full")
    k = 6
    pools = build_d_minus_1_cover(coords, k, dim="3D", lw=2, overlap_pct=50.0, variant="XZ")
    st1 = precompute_2stage_coords(C, mu, coords, k, dim="3D", lw=2, pools=pools, method="GBM-2Stage")
    tr_idx, _ = splits["Stratified_80_20"][0]
    sel_pre = aggregate_2stage_from_precomputed(st1, tr_idx, coords, k, seed=0)
    M_tr, tgt_tr = prepare_objective(C[tr_idx], mu[tr_idx], "rel")
    sel_dir = fit_gbm_2stage(M_tr, tgt_tr, coords, pools, seed=0)
    assert np.array_equal(sel_pre, sel_dir)


def test_legacy_core_wrappers():
    x = np.linspace(-10, 10, 20)
    y = np.array([1.5, 3.15, 6.0])
    z = np.linspace(-20, 20, 20)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    C = 4e-9 + 2e-9 * np.exp(-((X ** 2 + Z ** 2) / 80.0))  # NH3 tiny scale!
    df = pd.DataFrame({
        "X": X.ravel(),
        "Y": Y.ravel(),
        "Z": Z.ravel(),
        "Carbon": C.ravel(),
    })
    inside = np.ones(len(df), dtype=bool)
    mu = float(C.mean())

    res2d = find_optimal_k_points_gbm_2D(df, inside, k=5, in_CO2_avg=mu, cross_section="Z", barn_LW_ratio=2)
    assert res2d is not None and len(res2d[3]) == 5 and res2d[0] < 0.05 * mu
    res3d = find_optimal_k_points_gbm_3D(df, inside, k=6, in_CO2_avg=mu, cross_section="XZ", barn_LW_ratio=2)
    assert res3d is not None and len(res3d[3]) == 6 and res3d[0] < 0.05 * mu


def test_pod_qr_ridge_weighted():
    rng = np.random.default_rng(2026)
    S, N, k = 30, 60, 5
    coords = rng.uniform(-10, 10, size=(N, 3)).astype(np.float32)
    basis = rng.uniform(0.5, 2.0, size=(S, 3))
    loadings = rng.uniform(0.5, 1.5, size=(3, N))
    C1 = (basis @ loadings + 0.05 * rng.normal(size=(S, N))).clip(min=1e-3).astype(np.float32) * 1e-4
    mu1 = C1.mean(axis=1, dtype=np.float64)
    C2 = (C1 * 1e-4).astype(np.float32)
    mu2 = mu1 * 1e-4

    sel1, w1 = fit_pod_qr_ridge(C1, mu1, coords, k=k, lam=1e-2)
    sel2, w2 = fit_pod_qr_ridge(C2, mu2, coords, k=k, lam=1e-2)
    sel_cv, w_cv = fit_pod_qr_ridge_cv(C1, mu1, coords, k=k)
    w_nnls = fit_nnls_simplex_weights(C1, mu1, sel1)

    assert sel1.shape == (k,) and len(np.unique(sel1)) == k
    assert w1.shape == (k,) and np.all(np.isfinite(w1))
    assert np.array_equal(sel1, sel2)
    assert np.allclose(w1, w2, rtol=1e-5, atol=1e-5)
    assert sel_cv.shape == (k,) and np.all(np.isfinite(w_cv))
    assert np.all(w_nnls >= 0.0) and np.all(np.isfinite(w_nnls))

    preds = C1[:, sel1].astype(np.float64) @ w1
    rel_mae = float(np.mean(np.abs(preds - mu1) / mu1) * 100.0)
    assert rel_mae < 5.0


def test_mapper_nerve_no_int8_overflow():
    # Ensure >200 overlapping points between fibers never wrap int8 to negative
    rng = np.random.default_rng(11)
    N = 1200
    coords = rng.uniform(0, 10, size=(N, 3)).astype(np.float32)
    S = 8
    # Monotone + dispersed signal so large overlapping intervals share >200 vertices
    R = np.outer(np.linspace(0.7, 1.3, S), np.linspace(0.5, 1.5, N)).astype(np.float32)
    pools, nerve = build_data_driven_mapper_cover(coords, R, k=10, overlap_pct=50.0, seed=0)
    assert len(pools) == 10
    assert nerve["n_edges"] >= 1
    assert nerve["n_final_edges"] <= 10 * 9 // 2


def test_bcd_hall_condition_and_matching_repair():
    import pytest

    M = np.array([[1.0, 0.5, 1.0], [1.0, 0.5, 1.0]], dtype=np.float32)
    target = np.ones(2, dtype=np.float32)
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    pools_ok = [np.array([0, 1], dtype=np.int32), np.array([0], dtype=np.int32)]
    sel, _ = solve_bcd(M, target, coords, pools_ok)
    assert np.array_equal(sel, np.array([1, 0], dtype=np.int32))

    pools_bad = [np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)]
    with pytest.raises(ValueError, match="Hall"):
        solve_bcd(M, target, coords, pools_bad)


def test_pso_strict_distinctness():
    # Cluster points near origin so naive k=1 nearest neighbor collides heavily
    rng = np.random.default_rng(99)
    N, S, k = 80, 10, 6
    coords = np.vstack([
        rng.normal(0.0, 0.001, size=(N - 5, 2)),
        rng.uniform(0.5, 1.0, size=(5, 2)),
    ]).astype(np.float32)
    M = rng.uniform(0.5, 1.5, size=(S, N)).astype(np.float32)
    target = np.ones(S, dtype=np.float32)
    sel = fit_pso_ms(M, target, coords, k=k, n_particles=20, epochs=10, seed=0)
    assert len(sel) == k and len(np.unique(sel)) == k


def test_disjoint_zero_overlap_partition():
    rng = np.random.default_rng(5)
    coords = rng.uniform(-5, 5, size=(500, 3)).astype(np.float32)
    p_rect0 = build_d_minus_1_cover(coords, 10, dim="3D", lw=2, overlap_pct=0.0, variant="XZ")
    stats_rect0 = measure_cover_overlap(p_rect0, len(coords))
    assert stats_rect0["frac_multi_pool"] == 0.0
    assert abs(stats_rect0["mean_memberships"] - 1.0) < 1e-6

    p_sv0 = build_soft_voronoi_cover(coords[:, [0, 2]], 10, overlap_pct=0.0, seed=0)
    stats_sv0 = measure_cover_overlap(p_sv0, len(coords))
    assert stats_sv0["frac_multi_pool"] == 0.0
    assert abs(stats_sv0["mean_memberships"] - 1.0) < 1e-6


def test_cli_design_multiscenario_and_csv_export(tmp_path):
    import pandas as pd
    from gbm.cli import main as cli_main

    rng = np.random.default_rng(11)
    xs = np.linspace(-17.1, 17.1, 12, dtype=np.float32)
    ys = np.linspace(0.5, 10.5, 8, dtype=np.float32)
    zs = np.linspace(-30.0, 30.0, 12, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    roof_y = 5.5 + 6.0 * (1.0 - np.abs(X) / 17.1)
    m = Y <= roof_y + 1e-3
    coords_x, coords_y, coords_z = X[m], Y[m], Z[m]

    scen_paths = []
    for s in range(3):
        c_co2 = 4e-5 + 1e-5 * np.sin(0.1 * coords_x + s) + 2e-6 * rng.random(len(coords_x))
        c_nh3 = 3e-9 + 1e-9 * np.cos(0.05 * coords_z + s)
        df = pd.DataFrame({
            "X": coords_x,
            "Y": coords_y,
            "Z": coords_z,
            "CO2": c_co2.astype(np.float32),
            "NH3": c_nh3.astype(np.float32),
        })
        p = tmp_path / f"scen_{s}.csv"
        df.to_csv(p, index=False)
        scen_paths.append(str(p))

    out_csv = tmp_path / "layout.csv"
    rc = cli_main([
        "design",
        "--scenarios", *scen_paths,
        "--conc-col", "CO2,NH3",
        "--k", "6",
        "--zone", "overhead_4m_alley",
        "--out-csv", str(out_csv),
    ])
    assert rc == 0 and out_csv.exists()
    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 6
    assert len(out_df[["X_m", "Y_m", "Z_m"]].drop_duplicates()) == 6
    in_alley = out_df["X_m"].abs() <= 3.5
    assert bool((out_df.loc[in_alley, "Y_m"] >= 4.0 - 1e-3).all())
    assert bool((out_df.loc[~in_alley, "Y_m"] >= 3.0 - 1e-3).all())
    assert bool((out_df["drop_length_m"] >= 0.0).all())


def test_cli_design_rejects_exterior_above_roof_and_preserves_interior_mean(tmp_path, capsys):
    import pandas as pd
    from gbm.cli import main as cli_main

    # Interior grid plus one clearly exterior point at Y = 12.0 m (> ridge 11.5 m)
    xs = np.array([-15.0, -5.0, 0.0, 5.0, 15.0, 0.0], dtype=np.float32)
    ys = np.array([3.5, 4.5, 5.0, 4.5, 3.5, 12.0], dtype=np.float32)
    zs = np.array([-10.0, -4.0, 0.0, 4.0, 10.0, 0.0], dtype=np.float32)
    # Replicate across Z layers to have enough interior candidates for k=4
    rx, ry, rz = [], [], []
    for dz in (-12.0, 0.0, 12.0):
        rx.append(xs); ry.append(ys); rz.append(zs + dz)
    X = np.concatenate(rx); Y = np.concatenate(ry); Z = np.concatenate(rz)
    paths = []
    for s in range(2):
        # Give exterior Y=12.0 points extreme anomalous CO2 so contamination is detectable
        co2 = np.where(Y > 11.5, 5.0e-4, 4.0e-5 + 1.0e-5 * np.sin(0.2 * X + s))
        p = tmp_path / f"s_{s}.csv"
        pd.DataFrame({"X": X, "Y": Y, "Z": Z, "CO2": co2}).to_csv(p, index=False)
        paths.append(str(p))

    out_csv = tmp_path / "clean_layout.csv"
    rc = cli_main([
        "design", "--scenarios", *paths, "--conc-col", "CO2", "--k", "4",
        "--zone", "full", "--eave-y", "5.5", "--ridge-y", "11.5", "--out-csv", str(out_csv),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "excluded 3 exterior/masked rows" in captured.err
    assert "loso_cv_rel_mae=" in captured.out
    assert "tubing_star_m=" in captured.out
    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 4
    assert float(out_df["Y_m"].max()) <= 11.5 + 1e-3


def test_cli_design_noncentered_x_gable_and_truss_alley_clearance(tmp_path):
    import pandas as pd
    from gbm.cli import main as cli_main

    # Shifted X in [0.0, 34.2], ridge at X_ridge = 17.1 m, eave = 5.5 m, ridge = 11.5 m
    xs = np.linspace(0.0, 34.2, 12, dtype=np.float32)
    ys = np.linspace(1.0, 11.2, 9, dtype=np.float32)
    zs = np.linspace(0.0, 34.2, 12, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    roof_ref = 5.5 + 6.0 * (1.0 - np.abs(X - 17.1) / 17.1)
    m = Y <= roof_ref + 1e-3
    cx, cy, cz = X[m], Y[m], Z[m]

    paths = []
    for s in range(3):
        c = 4e-5 + 1e-5 * np.cos(0.15 * (cx - 17.1) + s)
        p = tmp_path / f"shifted_{s}.csv"
        pd.DataFrame({"X": cx, "Y": cy, "Z": cz, "Carbon": c}).to_csv(p, index=False)
        paths.append(str(p))

    out_csv = tmp_path / "truss_alley.csv"
    rc = cli_main([
        "design", "--scenarios", *paths, "--conc-col", "Carbon", "--k", "6",
        "--zone", "overhead_truss_alley", "--eave-y", "5.5", "--ridge-y", "11.5",
        "--truss-offset", "4.0", "--out-csv", str(out_csv),
    ])
    assert rc == 0
    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 6
    # Check non-centered gable ceiling formula: eave points cannot exceed 5.5..11.5 bounds
    assert float(out_df["ceiling_y_m"].min()) >= 5.5 - 1e-2
    assert float(out_df["ceiling_y_m"].max()) <= 11.5 + 1e-2
    in_alley = (out_df["X_m"] - 17.1).abs() <= 3.5
    assert bool((out_df.loc[in_alley, "Y_m"] >= 4.0 - 1e-3).all())


def test_cli_design_2d_rejects_3d_zone_flag(tmp_path):
    import pytest
    import pandas as pd
    from gbm.cli import main as cli_main

    df = pd.DataFrame({
        "X": np.linspace(-10, 10, 20),
        "Y": np.full(20, 3.15),
        "Z": np.linspace(-20, 20, 20),
        "Carbon": np.linspace(1.0, 2.0, 20),
    })
    p = tmp_path / "plane.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="3D mounting zone"):
        cli_main(["design", "--scenarios", str(p), "--dim", "2D", "--zone", "overhead", "--k", "4"])


def test_cli_design_volume_weighted_mean_and_loso_cv(tmp_path, capsys):
    import pandas as pd
    from gbm.cli import main as cli_main

    xs = np.linspace(-10.0, 10.0, 8, dtype=np.float32)
    ys = np.linspace(1.0, 8.0, 6, dtype=np.float32)
    zs = np.linspace(-15.0, 15.0, 8, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    in_flag = (Y <= 9.0 - 0.25 * np.abs(X)).astype(int)
    vol = np.where(Y > 4.0, 2.0, 0.5).astype(np.float32)
    paths = []
    for s in range(3):
        c = 5e-5 + 1e-5 * np.sin(0.2 * X.ravel() + 0.1 * Z.ravel() + s)
        p = tmp_path / f"vol_{s}.csv"
        pd.DataFrame({
            "X": X.ravel(), "Y": Y.ravel(), "Z": Z.ravel(),
            "CO2": c, "in_fluid": in_flag.ravel(), "cell_vol": vol.ravel(),
        }).to_csv(p, index=False)
        paths.append(str(p))

    rc = cli_main([
        "design", "--scenarios", *paths, "--conc-col", "CO2", "--k", "5",
        "--zone", "overhead", "--interior-col", "in_fluid", "--volume-col", "cell_vol",
        "--scenario-weights", "0.5,0.3,0.2",
    ])
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "loso_cv_rel_mae=" in out_txt and "N/A" not in out_txt


def test_generate_tables_imports_no_matplotlib_when_only_tables(tmp_path):
    import subprocess

    tab_dir = tmp_path / "tabs"
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    code = (
        "import sys; sys.modules['matplotlib'] = None; "
        "import runpy; "
        f"sys.argv = ['gen', '--only-tables', '--results-dir', 'results/v2', '--tab-dir', r'{tab_dir}']; "
        "runpy.run_path('experiments/v2/generate_figures_and_tables.py', run_name='__main__')"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(repo_root, "src")
    proc = subprocess.run([sys.executable, "-c", code], cwd=repo_root, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "GENERATION_DONE" in proc.stdout
    assert (tab_dir / "table_main_ranks.tex").exists()
    assert (tab_dir / "table_perseus_topology.tex").exists()


def test_cubical_morse_chebyshev1_matches_h0_prominence():
    from gbm.topology import (
        compute_cubical_morse_extremality,
        compute_cubical_morse_prominence,
        compute_graph_morse_extremality,
    )

    # 2D grid with masked exterior NaN and two minima separated diagonally at saddle 2.0
    # vs 4-neighbor bridge at 8.0 -> verifies Chebyshev-1 diagonal T-construction merge!
    grid = np.array(
        [
            [np.nan, 10.0, 9.0, 9.0, 9.0],
            [10.0, 0.5, 8.0, 8.0, 9.0],
            [9.0, 8.0, 2.0, 8.0, 9.0],
            [9.0, 8.0, 8.0, 1.0, 9.0],
            [9.0, 9.0, 9.0, 9.0, np.nan],
        ],
        dtype=np.float64,
    )
    prom_min, bars_min = compute_cubical_morse_prominence(grid, sign=1, essential_mode="inf")
    assert np.isnan(prom_min[0, 0]) and np.isnan(prom_min[4, 4])
    assert np.isinf(prom_min[1, 1])  # global min at 0.5
    assert np.isclose(prom_min[3, 3], 2.0 - 1.0)  # younger min at 1.0 dies at diagonal saddle 2.0
    finite_bars = bars_min[np.isfinite(bars_min[:, 1])]
    assert finite_bars.shape == (1, 2)
    assert np.allclose(finite_bars[0], [1.0, 2.0])

    prom_max, _ = compute_cubical_morse_prominence(grid, sign=-1, essential_mode="span")
    assert np.all(np.isfinite(prom_max[np.isfinite(grid)]))

    # Verify hierarchical basin prominence agrees on isolated basin creator while also marking interior
    prom_basin, _ = compute_cubical_morse_prominence(grid, sign=1, essential_mode="span", aggregation="basin")
    assert np.isnan(prom_basin[0, 0]) and np.isnan(prom_basin[4, 4])
    assert np.isclose(prom_basin[3, 3], 2.0 - 1.0)
    assert np.isclose(prom_basin[1, 1], 0.0)

    tau_cub = compute_cubical_morse_extremality(
        np.stack([grid, grid * 1.5 + 0.2], axis=0)[:, np.isfinite(grid)],
        dims=grid.shape,
        grid_idx=np.flatnonzero(np.isfinite(grid)),
    )
    assert tau_cub.shape == (int(np.sum(np.isfinite(grid))),)
    assert float(tau_cub.min()) >= 0.0 and float(tau_cub.max()) <= 2.0

    xs, zs = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
    pts = np.column_stack([xs.ravel(), zs.ravel()])
    tau_graph = compute_graph_morse_extremality(pts, np.nan_to_num(grid.ravel(), nan=9.0)[None, :])
    assert tau_graph.shape == (25,)
    assert float(tau_graph.min()) >= 0.0 and float(tau_graph.max()) <= 2.0


def test_prune_pools_and_solve_bcd_morse():
    from gbm.covers import build_soft_voronoi_cover
    from gbm.methods import prepare_objective, prune_pools_by_morse, solve_bcd, solve_bcd_morse

    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 10.0, size=(60, 2)).astype(np.float32)
    C = (1.0 + 0.3 * np.sin(coords[:, 0])[None, :] + rng.normal(0.0, 0.05, size=(10, 60))).astype(np.float32)
    mu = C.mean(axis=1, dtype=np.float64)
    M, target = prepare_objective(C, mu, objective="rel")
    pools = build_soft_voronoi_cover(coords, k=4, overlap_pct=50.0, seed=0)

    sel_base, info_base = solve_bcd(M, target, coords, pools, force_cpu=True)
    tau = np.zeros(60, dtype=np.float64)
    tau[sel_base[0]] = 1.0
    tau[sel_base[1]] = 0.9

    pruned = prune_pools_by_morse(pools, tau, prune_pct=20.0, min_per_pool=1)
    assert len(pruned) == len(pools)
    assert all(len(p) >= 1 for p in pruned)
    # Regular cells with tau == 0 are never pruned
    for orig, pr in zip(pools, pruned):
        zero_orig = {int(i) for i in orig if tau[int(i)] == 0.0}
        assert zero_orig.issubset(set(int(i) for i in pr))

    sel_zero, info_zero = solve_bcd_morse(M, target, coords, pools, extremality=tau, morse_reg=0.0, force_cpu=True)
    assert np.array_equal(sel_zero, sel_base)
    assert np.isclose(info_zero["morse_penalty"], 0.0)

    sel_reg, info_reg = solve_bcd_morse(M, target, coords, pools, extremality=tau, morse_reg=0.5, force_cpu=True)
    assert sel_base[0] not in set(int(x) for x in sel_reg)
    assert np.isclose(info_reg["train_loss"], info_reg["data_loss"] + info_reg["morse_penalty"], atol=1e-12)


def test_perseus_coreset_and_weights_from_barcodes():
    from gbm.topology import (
        compute_topological_scenario_weights,
        featurize_perseus_barcodes,
        select_perseus_coreset,
    )

    # Precomputed barcodes representing 2 distinct topological clusters: 4 near-identical low-pers & 2 high-pers outliers
    bcs = [
        [np.array([[0.1, 0.2], [0.0, np.inf]]), np.array([[0.2, 0.25]])],
        [np.array([[0.1, 0.21], [0.0, np.inf]]), np.array([[0.2, 0.24]])],
        [np.array([[0.1, 0.19], [0.0, np.inf]]), np.empty((0, 2))],
        [np.array([[0.11, 0.20], [0.0, np.inf]]), np.array([[0.21, 0.25]])],
        [np.array([[0.2, 1.5], [0.4, 1.4], [0.0, np.inf]]), np.array([[0.3, 1.3], [0.5, 1.4]])],
        [np.array([[0.25, 1.6], [0.35, 1.35], [0.0, np.inf]]), np.array([[0.4, 1.4], [0.6, 1.3]])],
    ]
    feats = featurize_perseus_barcodes(bcs, maxdim=1)
    assert feats.shape == (6, 2 * (100 + 4))
    assert np.all(np.isfinite(feats))

    w0 = compute_topological_scenario_weights(feats, gamma=0.0)
    assert np.allclose(w0, 1.0)

    w1 = compute_topological_scenario_weights(bcs, gamma=1.0, maxdim=1)
    assert np.isclose(float(w1.mean()), 1.0)
    # Dense cluster (idx 0..3) gets downweighted vs sparser high-pers outlier cluster (idx 4..5)
    assert float(w1[4]) > float(w1[0])

    c_idx, c_w = select_perseus_coreset(feats, m=3, weights=w1, standardize=False)
    assert c_idx.shape == (3,) and len(set(c_idx.tolist())) == 3
    assert c_w.shape == (3,) and np.isclose(float(c_w.mean()), 1.0)
    # Coreset should span both the dense low-persistence cluster and outlier high-persistence cluster
    assert len({4, 5}.intersection(set(c_idx.tolist()))) >= 1
    assert len({0, 1, 2, 3}.intersection(set(c_idx.tolist()))) >= 1


def test_cli_design_with_morse_flags_and_version_220(tmp_path, capsys):
    import pandas as pd
    import gbm
    from gbm.cli import main as cli_main

    assert gbm.__version__ == "2.2.0"
    assert isinstance(gbm.has_perseus(), bool)

    xs = np.linspace(-8.0, 8.0, 6, dtype=np.float32)
    ys = np.linspace(1.5, 8.5, 5, dtype=np.float32)
    zs = np.linspace(-10.0, 10.0, 6, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    cx, cy, cz = X.ravel(), Y.ravel(), Z.ravel()

    paths = []
    for s in range(3):
        c = 4e-5 + 1e-5 * np.cos(0.25 * cx + 0.1 * cz + s)
        p = tmp_path / f"morse_{s}.csv"
        pd.DataFrame({"X": cx, "Y": cy, "Z": cz, "Carbon": c}).to_csv(p, index=False)
        paths.append(str(p))

    out_csv = tmp_path / "morse_layout.csv"
    rc = cli_main([
        "design", "--scenarios", *paths, "--conc-col", "Carbon", "--k", "4",
        "--zone", "overhead", "--morse-prune-pct", "15", "--morse-reg", "0.02",
        "--out-csv", str(out_csv),
    ])
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "loso_cv_rel_mae=" in out_txt and "N/A" not in out_txt
    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 4
    assert bool((out_df["Y_m"] >= 3.0 - 1e-3).all())


def test_solve_bcd_and_morse_float64_near_zero_descent():
    from gbm.methods import solve_bcd_morse

    def _loss64(M_arr, t_arr, sel_idx):
        return float(np.abs(M_arr[:, sel_idx].astype(np.float64).mean(axis=1) - t_arr.astype(np.float64)).mean())

    M_basic = (1.0 + np.array([[16, -43, -26, -22, 0, -22, 36, -28], [-11, -20, -51, 28, -43, -33, 46, 72]]) * (2.0 ** -24)).astype(np.float32)
    coords = np.zeros((8, 2), dtype=np.float32)
    t = np.ones(2, dtype=np.float32)
    pools = [np.array([0, 3, 6], dtype=np.int32), np.array([1, 4, 7], dtype=np.int32), np.array([2, 5], dtype=np.int32)]
    q_b, info_b = solve_bcd(M_basic, t, coords, pools, init_override=np.array([0, 1, 2], dtype=np.int32), force_cpu=True)
    l_64_b = _loss64(M_basic, t, q_b)
    assert np.isclose(l_64_b, info_b["train_loss"], atol=1e-15)
    assert info_b["hit_cap"] == 0
    assert l_64_b < _loss64(M_basic, t, np.array([6, 4, 5], dtype=np.int32))

    # Morse near-zero case: exact float64 preserves [3,4,5] < [0,4,5]
    u_m = np.array([[4, -9, 10, -2, -1, 3], [5, -6, 12, -3, -2, 5]], dtype=np.float64)
    M_m = (1.0 + u_m * (2.0 ** -24)).astype(np.float32)
    tau = np.array([1e-5, 2e-5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    pools_m = [np.array([0, 3], dtype=np.int32), np.array([1, 4], dtype=np.int32), np.array([2, 5], dtype=np.int32)]
    q_m, info_m = solve_bcd_morse(
        M_m,
        t,
        np.zeros((6, 2), dtype=np.float32),
        pools_m,
        extremality=tau,
        morse_reg=0.02,
        init_override=[np.array([0, 1, 2], dtype=np.int32), np.array([3, 4, 5], dtype=np.int32)],
        force_cpu=True,
    )
    l_64_win = _loss64(M_m, t, q_m) + 0.02 * float(tau[q_m].mean())
    assert np.isclose(l_64_win, info_m["train_loss"], atol=1e-15)
    assert l_64_win <= _loss64(M_m, t, np.array([0, 4, 5], dtype=np.int32)) + 0.02 * float(tau[[0, 4, 5]].mean())


def test_cubical_v_construction_h0_prominence_corner_cases():
    from gbm.topology import compute_cubical_morse_prominence

    # Extreme negative sentinel (-1e16) must not erase finite bar [1.1, 1.2] via float64 rescaling
    arr1 = np.array([[1.1, 1.2, -1e16]], dtype=np.float64)
    p1, b1 = compute_cubical_morse_prominence(arr1, sign=1, aggregation="basin")
    assert np.isfinite(p1).all()
    assert abs(float(p1[0, 0]) - 0.1) < 1e-12
    fin1 = b1[np.isfinite(b1[:, 1])]
    assert fin1.shape == (1, 2) and np.allclose(fin1[0], [1.1, 1.2], atol=1e-12)

    # Tied saddle reflection invariance at sign=+1
    arr2 = np.array([[0.0, 2.0, 1.0, 2.0, -1.0]], dtype=np.float64)
    p2_a, b2_a = compute_cubical_morse_prominence(arr2, sign=1, aggregation="basin")
    p2_b, b2_b = compute_cubical_morse_prominence(arr2[:, ::-1], sign=1, aggregation="basin")
    assert np.allclose(p2_a, p2_b[:, ::-1], atol=1e-12)
    assert abs(float(p2_a[0, 0]) - 2.0) < 1e-12
    fin2_a = b2_a[np.isfinite(b2_a[:, 1])]
    fin2_b = b2_b[np.isfinite(b2_b[:, 1])]
    assert fin2_a.shape == fin2_b.shape and np.allclose(fin2_a, fin2_b, atol=1e-12)

    # Disconnected valid mask emits both essential bars [0.0, inf] and [2.0, inf]
    arr3 = np.array([[0.0, np.nan, 2.0]], dtype=np.float64)
    p3, b3 = compute_cubical_morse_prominence(arr3, sign=1, aggregation="basin")
    assert np.isnan(p3[0, 1]) and np.isfinite(p3[0, 0]) and np.isfinite(p3[0, 2])
    ess3 = b3[~np.isfinite(b3[:, 1])]
    assert ess3.shape == (2, 2) and np.allclose(np.sort(ess3[:, 0]), [0.0, 2.0], atol=1e-12)

    # 3D NaN-masked volume
    rng = np.random.default_rng(7)
    arr3d = rng.normal(loc=5.0, scale=2.0, size=(4, 5, 6))
    arr3d[0, 0, :] = np.nan
    p3d, b3d = compute_cubical_morse_prominence(arr3d, sign=-1, aggregation="basin")
    assert p3d.shape == arr3d.shape
    assert np.all(np.isnan(p3d[0, 0, :]))
    assert np.all(np.isfinite(p3d[~np.isnan(arr3d)]))
    assert np.sum(~np.isfinite(b3d[:, 1])) >= 1


def test_cli_design_zero_heldout_mask_leakage_and_options(tmp_path, monkeypatch, capsys):
    from gbm import cli

    xs = np.arange(6, dtype=np.float64)
    zs = np.arange(6, dtype=np.float64)
    coords = np.array([(x, z) for x in xs for z in zs])
    rng = np.random.default_rng(42)
    fields = np.exp(rng.normal(0.0, 0.6, (12, len(coords)))) + 0.1
    files = []
    for i, c in enumerate(fields):
        p = tmp_path / f"sc_{i:02d}.csv"
        pd.DataFrame({
            "X": coords[:, 0],
            "Z": coords[:, 1],
            "Carbon": c,
            "Interior": np.ones(len(coords), dtype=int),
        }).to_csv(p, index=False)
        files.append(p)

    alt = tmp_path / "heldout_flipped.csv"

    def _run_trace(sc_paths, out_path):
        fold_fits = []
        orig_fit = cli._fit_design_layout

        def _wrapped_fit(*args, **kwargs):
            sel, info = orig_fit(*args, **kwargs)
            fold_fits.append((len(args[3]), args[3][sel].copy()))
            return sel, info

        monkeypatch.setattr(cli, "_fit_design_layout", _wrapped_fit)
        rc = cli.main([
            "design", "--dim", "2D", "--scenarios", *[str(x) for x in sc_paths],
            "--conc-col", "Carbon", "--interior-col", "Interior", "--k", "4",
            "--morse-prune-pct", "15", "--morse-reg", "0.02", "--out-csv", str(out_path),
        ])
        assert rc == 0
        return fold_fits

    for n_sc in (4, 12):
        clean_fits = _run_trace(files[:n_sc], tmp_path / f"clean_{n_sc}.csv")
        pd.DataFrame({
            "X": coords[:, 0],
            "Z": coords[:, 1],
            "Carbon": fields[0],
            "Interior": np.array([0] + [1] * (len(coords) - 1), dtype=int),
        }).to_csv(alt, index=False)
        flipped_fits = _run_trace([alt, *files[1:n_sc]], tmp_path / f"flip_{n_sc}.csv")
        # Full fit (index 0) sees the masked row (35 points), while fold 0 (index 1, holding out scenario 0) stays untouched (36 points)
        assert flipped_fits[0][0] == 35
        assert clean_fits[1][0] == 36 and flipped_fits[1][0] == 36
        assert np.array_equal(clean_fits[1][1], flipped_fits[1][1])

    # --no-cv prints N/A (CV disabled) when n_sc >= 2
    capsys.readouterr()
    rc_ncv = cli.main([
        "design", "--dim", "2D", "--scenarios", *[str(x) for x in files[:3]],
        "--conc-col", "Carbon", "--k", "4", "--no-cv", "--out-csv", str(tmp_path / "nocv.csv"),
    ])
    assert rc_ncv == 0
    assert "N/A (CV disabled)" in capsys.readouterr().out

    # Absent perseus-tda with --perseus-weights exits cleanly with code 2, no traceback, no output file
    monkeypatch.setitem(sys.modules, "perseus", None)
    no_out = tmp_path / "absent_perseus.csv"
    capsys.readouterr()
    rc_abs = cli.main([
        "design", "--dim", "2D", "--scenarios", *[str(x) for x in files[:3]],
        "--conc-col", "Carbon", "--k", "4", "--perseus-weights", "1.0", "--out-csv", str(no_out),
    ])
    captured = capsys.readouterr()
    assert rc_abs == 2
    assert "Traceback" not in captured.err and "Traceback" not in captured.out
    assert not no_out.exists()


def test_metric_magnitude_and_schur_complement_parity():
    from scipy.spatial.distance import pdist, squareform
    from gbm.methods import _mag_pool_precompute
    from gbm.topology import auto_magnitude_scale, compute_metric_magnitude, normalize_unit_coords

    assert compute_metric_magnitude(np.empty((0, 3))) == 0.0
    m1 = compute_metric_magnitude(np.array([[0.2, 0.3, 0.4]]))
    assert np.isclose(m1, 1.0 / (1.0 + 1e-9), atol=1e-12)

    rng = np.random.default_rng(123)
    raw = rng.uniform(-5.0, 15.0, size=(40, 3))
    cn = normalize_unit_coords(raw)
    assert np.all(cn >= 0.0) and np.all(cn <= 1.0)
    k = 7
    t_scale = auto_magnitude_scale(cn, k=k, t_mult=1.0)
    assert t_scale > 0.0

    occ = [0, 2, 5, 9, 13, 18]
    cands = [1, 7, 14, 22, 31, 39]
    eps = 1e-9
    for kind in ("mag", "dpp", "riesz"):
        st = _mag_pool_precompute(cn[occ], t_scale=t_scale, diag_eps=eps, diversity_kind=kind)
        others = cn[occ]
        diff_x = cn[cands, None, :] - others[None, :, :]
        dists = np.sqrt(np.sum(diff_x * diff_x, axis=2))
        if kind in ("mag", "dpp"):
            v_mat = np.exp(-t_scale * dists)
            quad = np.sum((v_mat @ st["z_inv"]) * v_mat, axis=1)
            s_x = np.maximum((1.0 + eps) - quad, 0.5 * eps)
            if kind == "mag":
                num = 1.0 - (v_mat @ st["z1"])
                schur_vals = 1.0 - (st["mag_a"] + (num * num) / s_x) / float(k)
            else:
                schur_vals = -(st["ld_a"] + np.log(s_x)) / float(k)
        else:
            schur_vals = (st["riesz_a"] + np.sum(1.0 / np.maximum(dists, 1e-3), axis=1)) * (
                2.0 / float(k * (k - 1))
            ) * 0.1

        for ci_pos, ci in enumerate(cands):
            full_idx = occ + [ci]
            pts = cn[full_idx]
            if kind == "mag":
                exact = 1.0 - compute_metric_magnitude(pts, t_scale=t_scale, diag_eps=eps) / float(k)
            elif kind == "dpp":
                z_f = np.exp(-t_scale * squareform(pdist(pts))) + eps * np.eye(k)
                _, ld_f = np.linalg.slogdet(z_f)
                exact = -float(ld_f) / float(k)
            else:
                exact = float(np.mean(1.0 / np.maximum(pdist(pts), 1e-3))) * 0.1
            assert abs(float(schur_vals[ci_pos]) - exact) < 1e-12


def test_solve_bcd_magnitude_exact_descent_and_controls():
    from gbm.covers import build_soft_voronoi_cover
    from gbm.methods import prepare_objective, solve_bcd, solve_bcd_magnitude

    rng = np.random.default_rng(77)
    xs = np.linspace(0.0, 20.0, 12, dtype=np.float32)
    zs = np.linspace(0.0, 10.0, 8, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    coords = np.column_stack([X.ravel(), Z.ravel()])
    N = len(coords)
    C = (1.5 + 0.4 * np.sin(0.3 * coords[:, 0])[None, :] + 0.1 * rng.normal(size=(12, N))).astype(np.float32)
    mu = C.mean(axis=1, dtype=np.float64)
    M, target = prepare_objective(C, mu, objective="rel")
    pools = build_soft_voronoi_cover(coords, k=5, overlap_pct=50.0, seed=0)

    sel_sv, info_sv = solve_bcd(M, target, coords, pools, force_cpu=True)
    sel_z, info_z = solve_bcd_magnitude(M, target, coords, pools, lam_mag=0.0, force_cpu=True)
    assert np.array_equal(sel_sv, sel_z)

    for kind in ("mag", "dpp", "riesz"):
        _, info_w0 = solve_bcd_magnitude(
            M,
            target,
            coords,
            pools,
            lam_mag=0.15,
            diversity_kind=kind,
            warm_start_sel=sel_sv,
            max_sweeps=0,
            force_cpu=True,
        )
        sel_m, info_m = solve_bcd_magnitude(
            M,
            target,
            coords,
            pools,
            lam_mag=0.15,
            diversity_kind=kind,
            warm_start_sel=sel_sv,
            force_cpu=True,
        )
        assert len(sel_m) == 5 and len(set(sel_m.tolist())) == 5
        assert info_m["hit_cap"] == 0
        assert info_m["train_loss"] <= info_w0["train_loss"] + 1e-12
        assert info_m["data_loss"] >= info_sv["train_loss"] - 1e-12
        assert abs(info_m["train_loss"] - (info_m["data_loss"] + 0.15 * info_m["mag_penalty"])) < 1e-12
        if kind == "mag":
            # Re-evaluating on near-zero float32 objective preserves float64 monotonic descent
            u_m = np.array([[4, -9, 10, -2, -1, 3], [5, -6, 12, -3, -2, 5]], dtype=np.float64)
            M_nz = (1.0 + u_m * (2.0 ** -24)).astype(np.float32)
            t_nz = np.ones(2, dtype=np.float32)
            c_nz = np.column_stack([np.linspace(0.0, 1.0, 6), np.linspace(0.0, 0.2, 6)]).astype(np.float32)
            p_nz = [np.array([0, 3], dtype=np.int32), np.array([1, 4], dtype=np.int32), np.array([2, 5], dtype=np.int32)]
            _, info_nz0 = solve_bcd_magnitude(
                M_nz, t_nz, c_nz, p_nz, lam_mag=0.15, warm_start_sel=np.array([0, 1, 2]), max_sweeps=0, force_cpu=True
            )
            q_nz, info_nz = solve_bcd_magnitude(
                M_nz, t_nz, c_nz, p_nz, lam_mag=0.15, warm_start_sel=np.array([0, 1, 2]), force_cpu=True
            )
            assert len(set(q_nz.tolist())) == 3 and info_nz["hit_cap"] == 0
            assert info_nz["train_loss"] <= info_nz0["train_loss"] + 1e-15


def test_magnitude_homology_guard_or_exact_decategorification(monkeypatch):
    from gbm.topology import compute_magnitude_homology, has_perseus_magnitude

    pts = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5], [2.2, 0.4]],
        dtype=np.float64,
    )
    if has_perseus_magnitude():
        res = compute_magnitude_homology(pts, threshold=0.45, lmax=3, normalize=True)
        assert res["n_vertices"] == 6
        assert res["mh_00"] == 6
        assert res["mh_11"] == 2 * res["n_edges"]
        assert res["euler_exact_match"] is True

    monkeypatch.setitem(sys.modules, "perseus", None)
    assert has_perseus_magnitude() is False
    try:
        compute_magnitude_homology(pts)
        raise AssertionError("Expected ImportError when perseus is unavailable")
    except ImportError:
        pass


def test_cli_design_magnitude_reg_and_zero_leakage(tmp_path, monkeypatch, capsys):
    from gbm import cli

    xs = np.linspace(-8.0, 8.0, 6, dtype=np.float32)
    ys = np.linspace(1.5, 8.5, 5, dtype=np.float32)
    zs = np.linspace(-10.0, 10.0, 6, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    cx, cy, cz = X.ravel(), Y.ravel(), Z.ravel()

    rng = np.random.default_rng(19)
    fields = [4e-5 + 1e-5 * np.cos(0.25 * cx + 0.1 * cz + s) + 1e-6 * rng.normal(size=len(cx)) for s in range(4)]
    files = []
    for s, c in enumerate(fields):
        p = tmp_path / f"mag_{s}.csv"
        pd.DataFrame({
            "X": cx,
            "Y": cy,
            "Z": cz,
            "Carbon": c,
            "Interior": np.ones(len(cx), dtype=int),
        }).to_csv(p, index=False)
        files.append(p)

    # Works even without perseus-tda installed
    monkeypatch.setitem(sys.modules, "perseus", None)
    fold_fits_clean = []
    orig_fit = cli._fit_design_layout

    def _trace(*args, **kwargs):
        sel, info = orig_fit(*args, **kwargs)
        fold_fits_clean.append((len(args[3]), args[3][sel].copy()))
        return sel, info

    monkeypatch.setattr(cli, "_fit_design_layout", _trace)
    out_csv = tmp_path / "mag_layout.csv"
    rc = cli.main([
        "design", "--scenarios", *[str(x) for x in files], "--conc-col", "Carbon",
        "--interior-col", "Interior", "--k", "4", "--zone", "overhead",
        "--magnitude-reg", "0.15", "--out-csv", str(out_csv),
    ])
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "magnitude=" in out_txt and "mag_per_k=" in out_txt and "loso_cv_rel_mae=" in out_txt
    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 4 and bool((out_df["Y_m"] >= 3.0 - 1e-3).all())

    # Flip one overhead-feasible interior bit in scenario 0 -> fold 0 (which holds out scenario 0) must stay bit-identical
    alt = tmp_path / "mag_0_flipped.csv"
    intr = np.ones(len(cx), dtype=int)
    oh_cand = int(np.flatnonzero((cy >= 4.0) & (cy <= 7.0) & (np.abs(cx) <= 3.0))[0])
    intr[oh_cand] = 0
    pd.DataFrame({"X": cx, "Y": cy, "Z": cz, "Carbon": fields[0], "Interior": intr}).to_csv(alt, index=False)
    fold_fits_flip = []

    def _trace2(*args, **kwargs):
        sel, info = orig_fit(*args, **kwargs)
        fold_fits_flip.append((len(args[3]), args[3][sel].copy()))
        return sel, info

    monkeypatch.setattr(cli, "_fit_design_layout", _trace2)
    rc2 = cli.main([
        "design", "--scenarios", str(alt), *[str(x) for x in files[1:]], "--conc-col", "Carbon",
        "--interior-col", "Interior", "--k", "4", "--zone", "overhead",
        "--magnitude-reg", "0.15", "--out-csv", str(tmp_path / "mag_layout2.csv"),
    ])
    assert rc2 == 0
    assert fold_fits_flip[0][0] < fold_fits_clean[0][0]
    assert fold_fits_clean[1][0] == fold_fits_flip[1][0]
    assert np.array_equal(fold_fits_clean[1][1], fold_fits_flip[1][1])
