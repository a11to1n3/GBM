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
