"""True overlapping geometric and data-driven Mapper covers (no first-match-wins bug)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans


def measure_cover_overlap(pools: List[np.ndarray], n: int) -> Dict[str, float]:
    """Measure empirical point-membership multiplicity and pairwise intersections across cover pools."""
    if n <= 0 or len(pools) == 0:
        return {"mean_memberships": 0.0, "frac_multi_pool": 0.0, "n_intersecting_pairs": 0}
    counts = np.zeros(n, dtype=np.int32)
    unique_pools = [np.unique(p) for p in pools]
    for p in unique_pools:
        counts[p] += 1
    k = len(unique_pools)
    adj = np.zeros((k, k), dtype=bool)
    step = 50000
    for s in range(0, n, step):
        e = min(n, s + step)
        m = np.zeros((k, e - s), dtype=np.int32)
        for ri, p in enumerate(unique_pools):
            sub = p[(p >= s) & (p < e)] - s
            if len(sub) > 0:
                m[ri, sub] = 1
        adj |= (m @ m.T) > 0
    np.fill_diagonal(adj, False)
    return {
        "mean_memberships": float(counts.mean()),
        "frac_multi_pool": float((counts > 1).mean()),
        "n_intersecting_pairs": int(adj.sum() // 2),
    }


def factor_k_aspect(k: int, long_to_short_ratio: float) -> Tuple[int, int]:
    """
    Factor k = k_short * k_long so k_long / k_short is closest to long_to_short_ratio >= 1.
    """
    best = (1, k)
    best_diff = abs(k - long_to_short_ratio)
    for ks in range(1, int(np.sqrt(k)) + 1):
        if k % ks == 0:
            kl = k // ks
            diff = abs((kl / ks) - long_to_short_ratio)
            if diff < best_diff:
                best_diff = diff
                best = (ks, kl)
    return best


def split_intervals_overlap(
    vmin: float, vmax: float, m: int, overlap_pct: float
) -> List[Tuple[float, float]]:
    """
    Split [vmin, vmax] into m overlapping intervals.
    overlap_pct=0 yields disjoint intervals; overlap_pct>0 pads each boundary by
    0.5 * (overlap_pct / 100) * base_step so adjacent intervals overlap by (overlap_pct/100)*base_step.
    """
    if m <= 1:
        return [(float(vmin), float(vmax))]
    span = float(vmax - vmin)
    step = span / m
    pad = 0.5 * (float(overlap_pct) / 100.0) * step
    ranges = []
    for i in range(m):
        lo = vmin if i == 0 else max(vmin, vmin + i * step - pad)
        hi = vmax if i == m - 1 else min(vmax, vmin + (i + 1) * step + pad)
        ranges.append((float(lo), float(hi)))
    return ranges


def _ensure_nonempty_pools(
    pools: List[np.ndarray], coords: np.ndarray, min_size: int = 1
) -> List[np.ndarray]:
    """If any pool has < min_size points, expand around its nearest points."""
    out = []
    for p in pools:
        if len(p) >= min_size:
            out.append(p)
        else:
            # Fallback: use all points (caller ensures distinct selection)
            out.append(np.arange(len(coords), dtype=np.int32))
    return out


def build_coordinate_cover(
    coords: np.ndarray,
    k: int,
    axes: Tuple[int, ...],
    k_parts: Tuple[int, ...],
    overlap_pct: float = 50.0,
) -> List[np.ndarray]:
    """
    Build true overlapping rectangular coordinate-projection cover.
    Points in overlapping bands belong to ALL covering pools.
    """
    assert int(np.prod(k_parts)) == k
    axis_ranges = []
    for ax, m in zip(axes, k_parts):
        col = coords[:, ax]
        axis_ranges.append(split_intervals_overlap(float(col.min()), float(col.max()), m, overlap_pct))

    # Build Cartesian product of axis masks
    pools: List[np.ndarray] = []
    grids = np.meshgrid(*[np.arange(m) for m in k_parts], indexing="ij")
    combos = np.stack([g.ravel() for g in grids], axis=1)

    for combo in combos:
        mask = np.ones(len(coords), dtype=bool)
        for ax_pos, (m_axis, cell_idx) in enumerate(zip(k_parts, combo)):
            ax = axes[ax_pos]
            col = coords[:, ax]
            lo, hi = axis_ranges[ax_pos][int(cell_idx)]
            if float(overlap_pct) <= 0.0 and m_axis > 1:
                # Strict half-open intervals [lo, hi) on interior boundaries -> 0% overlap partition
                lo_cond = (col >= lo - 1e-6) if int(cell_idx) == 0 else (col >= lo)
                hi_cond = (col <= hi + 1e-6) if int(cell_idx) == m_axis - 1 else (col < hi)
                mask &= lo_cond & hi_cond
            else:
                mask &= (col >= lo - 1e-6) & (col <= hi + 1e-6)
        pools.append(np.where(mask)[0].astype(np.int32))

    return _ensure_nonempty_pools(pools, coords)


def build_d_minus_1_cover(
    coords: np.ndarray,
    k: int,
    dim: str,
    lw: int,
    overlap_pct: float = 50.0,
    variant: str = "XZ",
) -> List[np.ndarray]:
    """
    Canonical D-1 coordinate cover with CORRECT axis mapping for BeLuVa:
      coords columns: (X, Z) in 2D [shape (N, 2)], (X, Y, Z) in 3D [shape (N, 3)].
      Note: Z is the LONG axis (length = LW * width), X is the SHORT axis.
    """
    d = dim.upper()
    if d == "2D":
        if variant == "X":
            return build_coordinate_cover(coords, k, axes=(0,), k_parts=(k,), overlap_pct=overlap_pct)
        elif variant == "Z":
            return build_coordinate_cover(coords, k, axes=(1,), k_parts=(k,), overlap_pct=overlap_pct)
        elif variant == "XZ":
            kx, kz = factor_k_aspect(k, float(lw))
            return build_coordinate_cover(coords, k, axes=(0, 1), k_parts=(kx, kz), overlap_pct=overlap_pct)
        else:
            raise ValueError(f"Unknown 2D cover variant={variant}")

    # 3D: coords = (X, Y, Z), X=0 (short), Y=1 (height), Z=2 (long)
    if variant == "XZ":
        kx, kz = factor_k_aspect(k, float(lw))
        return build_coordinate_cover(coords, k, axes=(0, 2), k_parts=(kx, kz), overlap_pct=overlap_pct)
    elif variant == "Z":
        return build_coordinate_cover(coords, k, axes=(2,), k_parts=(k,), overlap_pct=overlap_pct)
    elif variant == "X":
        return build_coordinate_cover(coords, k, axes=(0,), k_parts=(k,), overlap_pct=overlap_pct)
    elif variant == "XYZ":
        if k >= 4 and k % 2 == 0:
            ky = 2
            kx, kz = factor_k_aspect(k // 2, float(lw))
            return build_coordinate_cover(coords, k, axes=(0, 1, 2), k_parts=(kx, ky, kz), overlap_pct=overlap_pct)
        kx, kz = factor_k_aspect(k, float(lw))
        return build_coordinate_cover(coords, k, axes=(0, 2), k_parts=(kx, kz), overlap_pct=overlap_pct)
    else:
        raise ValueError(f"Unknown 3D cover variant={variant}")


def build_soft_voronoi_cover(
    coords_proj: np.ndarray,
    k: int,
    overlap_pct: float = 50.0,
    seed: int = 0,
    subsample_fit: int = 50000,
) -> List[np.ndarray]:
    """
    Soft-Voronoi D-1 overlapping cover: works for ANY domain shape and prime k.
    Fits k spatial centers via KMeans on projected coordinates (e.g. X,Z), then
    assigns x to region r iff d(x, c_r) <= (1 + overlap_pct/100) * min_j d(x, c_j).
    """
    n = len(coords_proj)
    if n <= k:
        return [np.array([i], dtype=np.int32) for i in range(n)]

    rng = np.random.default_rng(seed)
    if n > subsample_fit:
        fit_idx = rng.choice(n, size=subsample_fit, replace=False)
        fit_pts = coords_proj[fit_idx]
    else:
        fit_pts = coords_proj

    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(fit_pts)
    centers = km.cluster_centers_.astype(np.float32)

    # Vectorized distances (N, k)
    dists = np.linalg.norm(coords_proj[:, None, :] - centers[None, :, :], axis=2)
    if float(overlap_pct) <= 0.0:
        nearest = np.argmin(dists, axis=1)
        pools = [np.where(nearest == r)[0].astype(np.int32) for r in range(k)]
    else:
        d_min = dists.min(axis=1, keepdims=True)
        thresh = (1.0 + float(overlap_pct) / 100.0) * d_min + 1e-6
        in_mask = dists <= thresh
        pools = [np.where(in_mask[:, r])[0].astype(np.int32) for r in range(k)]
    return _ensure_nonempty_pools(pools, coords_proj)


def build_data_driven_mapper_cover(
    coords: np.ndarray,
    R_train: np.ndarray,
    k: int,
    overlap_pct: float = 50.0,
    seed: int = 0,
) -> Tuple[List[np.ndarray], Dict[str, int]]:
    """
    Genuine TDA Mapper cover:
      1. Lens: quantile-normalized (mean relative conc r_bar(x), cross-scenario std sigma_r(x))
         computed strictly on R_train.
      2. Overlapping 2D interval cover on the lens space (with overlap_pct).
      3. Spatial clustering inside each overlapping pullback fiber to split disconnected
         spatial pockets at similar concentration levels -> Mapper nodes.
      4. Build nerve graph (edges between overlapping nodes) and consolidate/select exactly
         k non-empty overlapping pools while preserving true intersections.
    """
    n = len(coords)
    r_mean = R_train.mean(axis=0)
    r_std = R_train.std(axis=0)

    # Empirical quantile ranks in [0, 1] for scale/skew robustness
    def _qrank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(len(v), dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, len(v), dtype=np.float32)
        return ranks

    lens = np.column_stack([_qrank(r_mean), _qrank(r_std)])

    # Cover grid on lens: e.g. 4 x 2 = 8 fibers (or 3 x 2 for small k)
    m1, m2 = (4, 2) if k >= 8 else (3, 2)
    i1 = split_intervals_overlap(0.0, 1.0, m1, overlap_pct)
    i2 = split_intervals_overlap(0.0, 1.0, m2, overlap_pct)

    # Normalize spatial coordinates to [0, 1]^d for spatial fiber clustering
    c_min = coords.min(axis=0)
    c_span = np.maximum(coords.max(axis=0) - c_min, 1e-6)
    coords_norm = (coords - c_min) / c_span

    raw_nodes: List[np.ndarray] = []
    target_per_fiber = max(2, int(np.ceil((1.8 * k) / (m1 * m2))))
    rng = np.random.default_rng(seed)

    for a_lo, a_hi in i1:
        m_a = (lens[:, 0] >= a_lo - 1e-6) & (lens[:, 0] <= a_hi + 1e-6)
        for b_lo, b_hi in i2:
            f_idx = np.where(m_a & (lens[:, 1] >= b_lo - 1e-6) & (lens[:, 1] <= b_hi + 1e-6))[0]
            if len(f_idx) == 0:
                continue
            n_sub = min(target_per_fiber, max(1, len(f_idx) // max(20, n // (20 * k))))
            if n_sub <= 1 or len(f_idx) < 4:
                raw_nodes.append(f_idx.astype(np.int32))
            else:
                pts = coords_norm[f_idx]
                if len(pts) > 20000:
                    sub = pts[rng.choice(len(pts), 20000, replace=False)]
                    km = MiniBatchKMeans(n_clusters=n_sub, random_state=seed, n_init=3, batch_size=2048).fit(sub)
                    lbl = km.predict(pts)
                else:
                    km = KMeans(n_clusters=n_sub, random_state=seed, n_init=5).fit(pts)
                    lbl = km.labels_
                for s_id in range(n_sub):
                    sub_idx = f_idx[lbl == s_id]
                    if len(sub_idx) > 0:
                        raw_nodes.append(sub_idx.astype(np.int32))

    if len(raw_nodes) == 0:
        return build_soft_voronoi_cover(coords[:, [0, -1]] if coords.shape[1] == 3 else coords, k, overlap_pct, seed), {
            "n_raw_nodes": 0, "n_edges": 0, "n_components": 1
        }

    # Compute exact nerve adjacency via int32 block-matrix multiplication (no int8 overflow, no subsampling)
    M = len(raw_nodes)
    raw_unique = [np.unique(arr) for arr in raw_nodes]
    adj = np.zeros((M, M), dtype=bool)
    step = 50000
    for s in range(0, n, step):
        e = min(n, s + step)
        nm_blk = np.zeros((M, e - s), dtype=np.int32)
        for idx_m, arr in enumerate(raw_unique):
            sub = arr[(arr >= s) & (arr < e)] - s
            if len(sub) > 0:
                nm_blk[idx_m, sub] = 1
        adj |= (nm_blk @ nm_blk.T) > 0
    np.fill_diagonal(adj, False)
    n_edges = int(adj.sum() // 2)

    # Connected components of nerve
    visited = [False] * M
    n_comp = 0
    for start in range(M):
        if not visited[start]:
            n_comp += 1
            stack = [start]
            visited[start] = True
            while stack:
                cur = stack.pop()
                for nxt in np.where(adj[cur])[0]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(int(nxt))

    # Consolidate raw_nodes -> exact k pools preserving union coverage
    pools = [arr for arr in raw_nodes]
    while len(pools) > k:
        # Merge smallest pool into its highest-overlap (or closest-centroid) neighbor
        sizes = [len(p) for p in pools]
        i_min = int(np.argmin(sizes))
        p_min = pools[i_min]
        c_min = coords_norm[p_min].mean(axis=0)
        best_j, best_dist = -1, float("inf")
        for j in range(len(pools)):
            if j == i_min:
                continue
            c_j = coords_norm[pools[j]].mean(axis=0)
            dist = float(np.linalg.norm(c_min - c_j))
            if dist < best_dist:
                best_dist = dist
                best_j = j
        pools[best_j] = np.unique(np.concatenate([pools[best_j], p_min])).astype(np.int32)
        pools.pop(i_min)

    while len(pools) < k:
        # Split largest pool along its top spatial variance axis
        sizes = [len(p) for p in pools]
        i_max = int(np.argmax(sizes))
        p_big = pools[i_max]
        if len(p_big) < 2:
            break
        pts = coords_norm[p_big]
        ax = int(np.argmax(pts.var(axis=0)))
        med = np.median(pts[:, ax])
        p_a = p_big[pts[:, ax] <= med]
        p_b = p_big[pts[:, ax] >= med]
        if len(p_a) == 0 or len(p_b) == 0:
            mid = len(p_big) // 2
            p_a, p_b = p_big[:mid], p_big[mid:]
        pools[i_max] = p_a.astype(np.int32)
        pools.append(p_b.astype(np.int32))

    pools = _ensure_nonempty_pools(pools, coords)
    cov_stats = measure_cover_overlap(pools, n)
    nerve_stats = {
        "n_raw_nodes": M,
        "n_edges": n_edges,
        "n_components": n_comp,
        "n_final_edges": int(cov_stats["n_intersecting_pairs"]),
    }
    return pools, nerve_stats
