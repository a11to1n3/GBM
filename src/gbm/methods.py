"""Scale-invariant direct multi-scenario and legacy two-stage sensor placement methods."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import nnls
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans

try:
    import torch
    _HAS_CUDA = bool(torch.cuda.is_available())
except Exception:
    torch = None  # type: ignore
    _HAS_CUDA = False

from .covers import (
    build_coordinate_cover,
    build_d_minus_1_cover,
    build_data_driven_mapper_cover,
    build_soft_voronoi_cover,
    factor_k_aspect,
    measure_cover_overlap,
)
from .topology import auto_magnitude_scale, compute_metric_magnitude, normalize_unit_coords

# Minimum N_feas threshold to dispatch heavy kernels onto CUDA
_GPU_MIN_N = 10000


def prepare_objective(
    C_train: np.ndarray, mu_train: np.ndarray, objective: str = "rel"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (M_train, target_vec) in float32 such that minimizing
      mean_s |(1/k) * sum_{j} M_train[s, q_j] - target_vec[s]|
    matches either relative MAE ("rel") or absolute MAE ("abs").
    """
    if objective == "rel":
        mu = np.maximum(mu_train.astype(np.float64), 1e-30)[:, None]
        M = (C_train.astype(np.float64) / mu).astype(np.float32)
        target = np.ones(len(mu_train), dtype=np.float32)
    elif objective == "abs":
        M = C_train.astype(np.float32, copy=False)
        target = mu_train.astype(np.float32)
    else:
        raise ValueError(f"Unknown objective={objective}")
    return M, target


def _as_MT(M: np.ndarray) -> np.ndarray:
    """Return contiguous (N, S) float32 transpose for cache/GPU-friendly row indexing."""
    return np.ascontiguousarray(M.T, dtype=np.float32)


def eval_loss_vec(M: np.ndarray, target: np.ndarray, sel: Sequence[int]) -> float:
    pred = M[:, sel].mean(axis=1)
    return float(np.abs(pred - target).mean())


def _best_in_pool_cpu(
    M_T: np.ndarray,
    rem_diff: np.ndarray,
    pool: np.ndarray,
    occupied: set,
    chunk_size: int = 65536,
) -> Tuple[int, float]:
    """CPU contiguous chunked scan over `pool` minimizing mean(|M_T[idx] + rem_diff|)."""
    best_idx = -1
    best_val = float("inf")
    n_p = len(pool)
    for start in range(0, n_p, chunk_size):
        sub = pool[start : start + chunk_size]
        scores = np.abs(M_T[sub] + rem_diff[None, :]).mean(axis=1)
        if occupied:
            occ_local = [i for i, g in enumerate(sub) if int(g) in occupied]
            if occ_local:
                scores[occ_local] = np.inf
        loc_min = int(np.argmin(scores))
        val = float(scores[loc_min])
        if val < best_val:
            best_val = val
            best_idx = int(sub[loc_min])
    return best_idx, best_val


def _best_in_pool_gpu(
    M_T_gpu: "torch.Tensor",
    rem_diff_gpu: "torch.Tensor",
    pool_t: "torch.Tensor",
    occ_t: Optional["torch.Tensor"],
    chunk_size: int = 524288,
) -> Tuple[int, float]:
    """CUDA chunked scan over `pool_t` minimizing mean(|M_T_gpu[idx] + rem_diff_gpu|)."""
    best_idx = -1
    best_val = float("inf")
    n_p = int(pool_t.numel())
    for start in range(0, n_p, chunk_size):
        sub_t = pool_t[start : start + chunk_size]
        diff = M_T_gpu[sub_t] + rem_diff_gpu.unsqueeze(0)
        diff.abs_()
        scores = diff.mean(dim=1)
        if occ_t is not None and occ_t.numel() > 0:
            scores[torch.isin(sub_t, occ_t)] = float("inf")
        loc_min = int(torch.argmin(scores).item())
        val = float(scores[loc_min].item())
        if val < best_val:
            best_val = val
            best_idx = int(sub_t[loc_min].item())
    return best_idx, best_val


def _topk_distinct_in_pool(vals: np.ndarray, pool: np.ndarray, occ: set, k: int) -> int:
    """Find unoccupied pool element minimizing `vals` without sorting the entire pool."""
    m = len(pool)
    limit = min(k + 1, m)
    if limit >= m:
        order = np.argsort(vals)
    else:
        part = np.argpartition(vals, limit - 1)[:limit]
        order = part[np.argsort(vals[part])]
    for oi in order:
        cand = int(pool[int(oi)])
        if cand not in occ:
            return cand
    for oi in np.argsort(vals):
        cand = int(pool[int(oi)])
        if cand not in occ:
            return cand
    return int(pool[0])


def _centroid_start(coords: np.ndarray, pools: List[np.ndarray]) -> np.ndarray:
    """Start 1: Closest unoccupied point in each pool to the pool's spatial centroid."""
    k = len(pools)
    sel_c = []
    occ_c = set()
    for r in range(k):
        p = pools[r]
        ctr = coords[p].mean(axis=0)
        dists = np.linalg.norm(coords[p] - ctr, axis=1)
        chosen = _topk_distinct_in_pool(dists, p, occ_c, k)
        sel_c.append(chosen)
        occ_c.add(chosen)
    return np.array(sel_c, dtype=np.int32)


def _repair_distinct_start(
    pools: List[np.ndarray], cand: Optional[Sequence[int]], n_pts: int
) -> np.ndarray:
    """Ensure a feasible distinct k-tuple in U_1 x ... x U_k, checking Hall's condition."""
    k = len(pools)
    if k < 1 or k > n_pts:
        raise ValueError(f"Infeasible sensor budget k={k} for N={n_pts} candidates.")
    for r, p in enumerate(pools):
        if len(p) == 0:
            raise ValueError(f"Cover pool {r} is empty; cannot form feasible layout.")

    # Fast validation path
    if cand is not None and len(cand) == k:
        c_list = [int(x) for x in cand]
        if (
            len(set(c_list)) == k
            and all(0 <= c < n_pts for c in c_list)
            and all(bool(np.any(pools[r] == c_list[r])) for r in range(k))
        ):
            return np.asarray(c_list, dtype=np.int32)

    # Greedy repair retaining valid non-conflicting slots
    repaired = [-1] * k
    used = set()
    if cand is not None and len(cand) == k:
        for r in range(k):
            c = int(cand[r])
            if 0 <= c < n_pts and c not in used and bool(np.any(pools[r] == c)):
                repaired[r] = c
                used.add(c)

    greedy_ok = True
    for r in range(k):
        if repaired[r] >= 0:
            continue
        found = -1
        for elem in pools[r]:
            ie = int(elem)
            if 0 <= ie < n_pts and ie not in used:
                found = ie
                break
        if found >= 0:
            repaired[r] = found
            used.add(found)
        else:
            greedy_ok = False
            break
    if greedy_ok:
        return np.asarray(repaired, dtype=np.int32)

    # Exact bipartite matching over (k, N) incidence graph (checks Hall's condition)
    rows = np.concatenate([np.full(len(p), r, dtype=np.int32) for r, p in enumerate(pools)])
    cols = np.concatenate([np.asarray(p, dtype=np.int32) for p in pools])
    data = np.ones(len(rows), dtype=np.int8)
    bi = csr_matrix((data, (rows, cols)), shape=(k, n_pts))
    match = maximum_bipartite_matching(bi, perm_type="column")
    if len(match) != k or int((match < 0).sum()) > 0 or len(set(match.tolist())) != k:
        raise ValueError(
            "Cover pools violate Hall's condition: no distinct k-tuple exists in U_1 x ... x U_k."
        )
    return match.astype(np.int32)


def _init_cover_starts(
    M_T: np.ndarray,
    target: np.ndarray,
    coords: np.ndarray,
    pools: List[np.ndarray],
    n_starts: int = 3,
    M_T_gpu: Optional["torch.Tensor"] = None,
    target_gpu: Optional["torch.Tensor"] = None,
    gpu_pools: Optional[List["torch.Tensor"]] = None,
    centroid_start_cache: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Generate deterministic multi-start configurations respecting pool constraints."""
    k = len(pools)
    n_pts = M_T.shape[0]
    starts: List[np.ndarray] = []

    # Start 0: Sequential cover-constrained greedy
    sel_g: List[int] = []
    occ_g = set()
    if M_T_gpu is not None and target_gpu is not None and gpu_pools is not None:
        cur_sum_gpu = torch.zeros(M_T_gpu.shape[1], dtype=torch.float32, device="cuda")
        for r in range(k):
            rem_diff_gpu = cur_sum_gpu - float(r + 1) * target_gpu
            occ_t = torch.tensor(sel_g, dtype=torch.int64, device="cuda") if sel_g else None
            idx, _ = _best_in_pool_gpu(M_T_gpu, rem_diff_gpu, gpu_pools[r], occ_t)
            if idx < 0:
                idx = -1
                sel_g.append(idx)
                break
            sel_g.append(idx)
            cur_sum_gpu = cur_sum_gpu + M_T_gpu[idx]
    else:
        cur_sum = np.zeros(M_T.shape[1], dtype=np.float32)
        for r in range(k):
            rem_diff = cur_sum - float(r + 1) * target
            idx, _ = _best_in_pool_cpu(M_T, rem_diff, pools[r], occ_g)
            if idx < 0:
                sel_g.append(-1)
                break
            sel_g.append(idx)
            occ_g.add(idx)
            cur_sum = cur_sum + M_T[idx]
    starts.append(_repair_distinct_start(pools, sel_g if len(sel_g) == k else None, n_pts))
    if n_starts <= 1:
        return starts

    # Start 1: Closest point in each pool to pool spatial centroid
    if centroid_start_cache is not None:
        s1 = _repair_distinct_start(pools, centroid_start_cache, n_pts)
    else:
        s1 = _repair_distinct_start(pools, _centroid_start(coords, pools), n_pts)
    starts.append(s1)
    if n_starts <= 2:
        return starts

    # Start 2: Closest point in each pool to regional median of scenario-mean profile
    if M_T_gpu is not None:
        r_bar = M_T_gpu.mean(dim=1).detach().cpu().numpy()
    else:
        r_bar = M_T.mean(axis=1)
    sel_m = []
    occ_m = set()
    for r in range(k):
        p = pools[r]
        vals = r_bar[p]
        med = float(np.median(vals))
        chosen = _topk_distinct_in_pool(np.abs(vals - med), p, occ_m, k)
        sel_m.append(chosen)
        occ_m.add(chosen)
    starts.append(_repair_distinct_start(pools, sel_m, n_pts))
    return starts


def solve_bcd(
    M: np.ndarray,
    target: np.ndarray,
    coords: np.ndarray,
    pools: List[np.ndarray],
    max_sweeps: int = 25,
    n_starts: int = 3,
    init_override: Optional[np.ndarray] = None,
    force_cpu: bool = False,
    M_T: Optional[np.ndarray] = None,
    M_T_gpu: Optional["torch.Tensor"] = None,
    target_gpu: Optional["torch.Tensor"] = None,
    gpu_pools: Optional[List["torch.Tensor"]] = None,
    centroid_start_cache: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Exact discrete Block Coordinate Descent (BCD) over finite product U_1 x ... x U_k.
    Guaranteed monotonic descent in finite steps to a 1-opt equilibrium.
    Uses RTX 3090 CUDA automatically when N >= 10000 and force_cpu=False.
    """
    k = len(pools)
    S, N = M.shape
    if k < 1 or k > N:
        raise ValueError(f"Infeasible sensor budget k={k} for N={N} points.")
    use_gpu = (not force_cpu) and _HAS_CUDA and (N >= _GPU_MIN_N)

    if M_T is None:
        M_T = _as_MT(M)

    if use_gpu:
        if M_T_gpu is None:
            M_T_gpu = torch.from_numpy(M_T).to("cuda")
        if target_gpu is None:
            target_gpu = torch.as_tensor(target, dtype=torch.float32, device="cuda")
        if gpu_pools is None:
            gpu_pools = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools]
    else:
        M_T_gpu = None
        target_gpu = None
        gpu_pools = None

    if init_override is not None:
        starts = [_repair_distinct_start(pools, init_override, N)]
    else:
        starts = _init_cover_starts(
            M_T,
            target,
            coords,
            pools,
            n_starts=n_starts,
            M_T_gpu=M_T_gpu,
            target_gpu=target_gpu,
            gpu_pools=gpu_pools,
            centroid_start_cache=centroid_start_cache,
        )

    best_sel = None
    best_loss_64 = float("inf")
    best_sweeps = 0
    best_hit_cap = False
    tgt64 = np.asarray(target, dtype=np.float64)
    scale_floor = max(float(np.mean(np.abs(tgt64))) * 1e-12, 1e-30)

    def _loss64(sel_idx: np.ndarray) -> float:
        return float(np.abs(M[:, sel_idx].astype(np.float64).mean(axis=1) - tgt64).mean())

    if use_gpu and M_T_gpu is not None and target_gpu is not None and gpu_pools is not None:
        for st in starts:
            sel = st.copy()
            sel_t = torch.as_tensor(sel, dtype=torch.int64, device="cuda")
            cur_sum_gpu = M_T_gpu[sel_t].sum(dim=0)
            cur_loss_64 = _loss64(sel)
            sweeps = 0
            hit_cap = False
            for sw in range(max_sweeps):
                sweeps = sw + 1
                changed = False
                for r in range(k):
                    old_idx = int(sel[r])
                    rem_sum_gpu = cur_sum_gpu - M_T_gpu[old_idx]
                    rem_diff_gpu = rem_sum_gpu - float(k) * target_gpu
                    old_scan_loss = float(torch.abs(M_T_gpu[old_idx] + rem_diff_gpu).mean().item()) / float(k)
                    occ_list = [int(sel[j]) for j in range(k) if j != r]
                    occ_t = torch.tensor(occ_list, dtype=torch.int64, device="cuda") if occ_list else None
                    cand_idx, cand_sum_err = _best_in_pool_gpu(M_T_gpu, rem_diff_gpu, gpu_pools[r], occ_t)
                    cand_loss = cand_sum_err / float(k)
                    if cand_idx >= 0 and cand_idx != old_idx:
                        cand_sel = sel.copy()
                        cand_sel[r] = cand_idx
                        cand_loss_64 = _loss64(cand_sel)
                        tol_scan = 1e-7 * max(old_scan_loss, scale_floor)
                        tol_64 = 1e-7 * max(cur_loss_64, scale_floor)
                        if cand_loss_64 < cur_loss_64 and (
                            cand_loss < old_scan_loss - tol_scan or cand_loss_64 < cur_loss_64 - tol_64
                        ):
                            sel[r] = cand_idx
                            cur_loss_64 = cand_loss_64
                            sel_t = torch.as_tensor(sel, dtype=torch.int64, device="cuda")
                            cur_sum_gpu = M_T_gpu[sel_t].sum(dim=0)
                            changed = True
                if not changed:
                    break
            else:
                hit_cap = True
            if cur_loss_64 < best_loss_64:
                best_loss_64 = cur_loss_64
                best_sel = sel
                best_sweeps = sweeps
                best_hit_cap = hit_cap
    else:
        for st in starts:
            sel = st.copy()
            cur_sum = M_T[sel].sum(axis=0)
            cur_loss_64 = _loss64(sel)
            sweeps = 0
            hit_cap = False
            for sw in range(max_sweeps):
                sweeps = sw + 1
                changed = False
                for r in range(k):
                    old_idx = int(sel[r])
                    rem_sum = cur_sum - M_T[old_idx]
                    rem_diff = rem_sum - float(k) * target
                    old_scan_loss = float(np.abs(M_T[old_idx] + rem_diff).mean()) / float(k)
                    occ = {int(sel[j]) for j in range(k) if j != r}
                    cand_idx, cand_sum_err = _best_in_pool_cpu(M_T, rem_diff, pools[r], occ)
                    cand_loss = cand_sum_err / float(k)
                    if cand_idx >= 0 and cand_idx != old_idx:
                        cand_sel = sel.copy()
                        cand_sel[r] = cand_idx
                        cand_loss_64 = _loss64(cand_sel)
                        tol_scan = 1e-7 * max(old_scan_loss, scale_floor)
                        tol_64 = 1e-7 * max(cur_loss_64, scale_floor)
                        if cand_loss_64 < cur_loss_64 and (
                            cand_loss < old_scan_loss - tol_scan or cand_loss_64 < cur_loss_64 - tol_64
                        ):
                            sel[r] = cand_idx
                            cur_loss_64 = cand_loss_64
                            cur_sum = M_T[sel].sum(axis=0)
                            changed = True
                if not changed:
                    break
            else:
                hit_cap = True
            if cur_loss_64 < best_loss_64:
                best_loss_64 = cur_loss_64
                best_sel = sel
                best_sweeps = sweeps
                best_hit_cap = hit_cap

    return best_sel, {
        "train_loss": best_loss_64,
        "n_sweeps": best_sweeps,
        "hit_cap": int(best_hit_cap),
        "tol_rel": 1e-7,
        "scale_floor": scale_floor,
    }


def prune_pools_by_morse(
    pools: Sequence[np.ndarray],
    extremality: np.ndarray,
    prune_pct: float = 10.0,
    min_per_pool: Optional[int] = None,
) -> List[np.ndarray]:
    """Prune top ``prune_pct``% highest-extremality candidates per pool while preserving feasibility.

    Computes the ``(100 - prune_pct)`` percentile within each pool (when ``max(tau[pool]) > 0``),
    retains at least ``min_per_pool`` candidates (default ``max(1, len(pools))``), preserves
    non-extreme (``tau <= 0``) cells, and verifies Hall's distinct-representative condition.
    """
    tau = np.asarray(extremality, dtype=np.float64).ravel()
    pct = float(prune_pct)
    if pct <= 0.0:
        return [np.asarray(p, dtype=np.int32).copy() for p in pools]
    if pct >= 100.0:
        raise ValueError(f"prune_pct must be < 100, got {prune_pct}")

    n_pts = tau.size
    k = len(pools)
    req_floor = max(1, k) if min_per_pool is None else max(1, int(min_per_pool))
    cur_pct = pct
    while True:
        if cur_pct <= 0.0:
            return [np.asarray(p, dtype=np.int32).copy() for p in pools]
        pruned: List[np.ndarray] = []
        for p in pools:
            arr = np.asarray(p, dtype=np.int32)
            if arr.size == 0:
                raise ValueError("Cover pool is empty; cannot prune.")
            t_p = tau[arr]
            if float(np.max(t_p)) <= 0.0:
                pruned.append(arr.copy())
                continue
            thr = float(np.percentile(t_p, 100.0 - cur_pct))
            keep = arr[(t_p <= thr) | (t_p <= 0.0)]
            if keep.size >= min(req_floor, arr.size):
                pruned.append(keep.astype(np.int32, copy=False))
            else:
                pruned.append(arr.copy())
        try:
            _repair_distinct_start(pruned, None, n_pts)
            return pruned
        except ValueError:
            cur_pct = 0.5 * cur_pct if cur_pct > 1.0 else 0.0


def _best_in_pool_morse_cpu(
    M_T: np.ndarray,
    rem_diff: np.ndarray,
    pool: np.ndarray,
    occ: set[int],
    pen: np.ndarray,
    k: int,
) -> Tuple[int, float]:
    """Find unoccupied pool member minimizing L1 residual plus Morse penalty on CPU."""
    sub = np.array([c for c in pool.tolist() if c not in occ], dtype=np.int32)
    if sub.size == 0:
        return -1, float("inf")
    diff = M_T[sub] + rem_diff[None, :]
    scores = np.abs(diff).mean(axis=1) / float(k) + pen[sub]
    bi = int(np.argmin(scores))
    return int(sub[bi]), float(scores[bi])


def _best_in_pool_morse_gpu(
    M_T_gpu: "torch.Tensor",
    rem_diff_gpu: "torch.Tensor",
    pool_gpu: "torch.Tensor",
    occ_t: Optional["torch.Tensor"],
    pen_gpu: "torch.Tensor",
    k: int,
) -> Tuple[int, float]:
    """Find unoccupied pool member minimizing L1 residual plus Morse penalty on GPU."""
    if occ_t is not None and occ_t.numel() > 0:
        keep = ~torch.isin(pool_gpu, occ_t)
        sub_t = pool_gpu[keep]
    else:
        sub_t = pool_gpu
    n_sub = int(sub_t.numel())
    if n_sub == 0:
        return -1, float("inf")
    n_scen = int(M_T_gpu.shape[1])
    chunk = max(1, 2_000_000 // max(n_scen, 1))
    if n_sub <= chunk:
        diff = M_T_gpu[sub_t] + rem_diff_gpu.unsqueeze(0)
        scores = torch.abs(diff).mean(dim=1) / float(k) + pen_gpu[sub_t]
        min_val, min_pos = torch.min(scores, dim=0)
        return int(sub_t[int(min_pos.item())].item()), float(min_val.item())
    best_idx = -1
    best_val = float("inf")
    for s0 in range(0, n_sub, chunk):
        sl = sub_t[s0 : s0 + chunk]
        diff = M_T_gpu[sl] + rem_diff_gpu.unsqueeze(0)
        scores = torch.abs(diff).mean(dim=1) / float(k) + pen_gpu[sl]
        mv, mp = torch.min(scores, dim=0)
        v = float(mv.item())
        if v < best_val:
            best_val = v
            best_idx = int(sl[int(mp.item())].item())
    return best_idx, best_val


def solve_bcd_morse(
    M: np.ndarray,
    target: np.ndarray,
    coords: np.ndarray,
    pools: List[np.ndarray],
    extremality: Optional[np.ndarray] = None,
    morse_reg: float = 0.0,
    max_sweeps: int = 25,
    n_starts: int = 3,
    init_override: Optional[List[np.ndarray]] = None,
    force_cpu: bool = False,
    M_T: Optional[np.ndarray] = None,
    M_T_gpu: Optional["torch.Tensor"] = None,
    target_gpu: Optional["torch.Tensor"] = None,
    gpu_pools: Optional[List["torch.Tensor"]] = None,
    centroid_start_cache: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run Discrete Morse-regularized Block Coordinate Descent over cover pools."""
    lam = float(morse_reg)
    if extremality is None or lam <= 0.0:
        sel, info = solve_bcd(
            M,
            target,
            coords,
            pools,
            max_sweeps=max_sweeps,
            n_starts=n_starts,
            init_override=init_override,
            force_cpu=force_cpu,
            M_T=M_T,
            M_T_gpu=M_T_gpu,
            target_gpu=target_gpu,
            gpu_pools=gpu_pools,
            centroid_start_cache=centroid_start_cache,
        )
        out_info = dict(info)
        out_info["data_loss"] = float(info["train_loss"])
        out_info["morse_penalty"] = 0.0
        out_info["morse_reg"] = 0.0
        return sel, out_info

    S, N = M.shape
    k = len(pools)
    tau = np.asarray(extremality, dtype=np.float64).ravel()
    if tau.size != N:
        raise ValueError(f"extremality length {tau.size} does not match M.shape[1]={N}")

    pen64 = (lam / float(k)) * tau
    pen32 = pen64.astype(np.float32)
    tgt64 = np.asarray(target, dtype=np.float64)
    scale_floor = max(float(np.mean(np.abs(tgt64))) * 1e-12, 1e-30)
    use_gpu = (not force_cpu) and _HAS_CUDA and (N >= _GPU_MIN_N)

    if M_T is None:
        M_T = _as_MT(M)

    def _morse_loss64(sel_idx: np.ndarray) -> Tuple[float, float, float]:
        d_loss = float(np.abs(M[:, sel_idx].astype(np.float64).mean(axis=1) - tgt64).mean())
        p_loss = float(pen64[sel_idx].sum())
        return d_loss + p_loss, d_loss, p_loss

    cand_winners: List[Tuple[np.ndarray, int, bool, float, float, float]] = []
    if use_gpu:
        if M_T_gpu is None:
            M_T_gpu = torch.as_tensor(M_T, dtype=torch.float32, device="cuda")
        if target_gpu is None:
            target_gpu = torch.as_tensor(target, dtype=torch.float32, device="cuda")
        if gpu_pools is None:
            gpu_pools = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools]
        pen_gpu = torch.as_tensor(pen32, dtype=torch.float32, device="cuda")
        if init_override is not None:
            starts = [_repair_distinct_start(pools, st, N) for st in init_override]
        else:
            starts = _init_cover_starts(
                M_T,
                target,
                coords,
                pools,
                n_starts=n_starts,
                M_T_gpu=M_T_gpu,
                target_gpu=target_gpu,
                gpu_pools=gpu_pools,
                centroid_start_cache=centroid_start_cache,
            )

        for st in starts:
            sel = st.copy()
            sel_t = torch.as_tensor(sel, dtype=torch.int64, device="cuda")
            cur_sum_gpu = M_T_gpu[sel_t].sum(dim=0)
            cur_loss_64, cur_d_64, cur_p_64 = _morse_loss64(sel)
            sweeps = 0
            hit_cap = False
            for sw in range(max_sweeps):
                sweeps = sw + 1
                changed = False
                for r in range(k):
                    old_idx = int(sel[r])
                    rem_sum_gpu = cur_sum_gpu - M_T_gpu[old_idx]
                    rem_diff_gpu = rem_sum_gpu - float(k) * target_gpu
                    rem_pen = float(pen64[sel].sum() - pen64[old_idx])
                    old_scan_loss = (
                        float(torch.abs(M_T_gpu[old_idx] + rem_diff_gpu).mean().item()) / float(k)
                        + float(pen_gpu[old_idx].item())
                        + rem_pen
                    )
                    occ_list = [int(sel[j]) for j in range(k) if j != r]
                    occ_t = torch.tensor(occ_list, dtype=torch.int64, device="cuda") if occ_list else None
                    cand_idx, cand_score = _best_in_pool_morse_gpu(
                        M_T_gpu, rem_diff_gpu, gpu_pools[r], occ_t, pen_gpu, k
                    )
                    cand_loss = cand_score + rem_pen
                    if cand_idx >= 0 and cand_idx != old_idx:
                        cand_sel = sel.copy()
                        cand_sel[r] = cand_idx
                        cand_tot_64, cand_d_64, cand_p_64 = _morse_loss64(cand_sel)
                        tol_scan = 1e-7 * max(old_scan_loss, scale_floor)
                        tol_64 = 1e-7 * max(cur_loss_64, scale_floor)
                        if cand_tot_64 < cur_loss_64 and (
                            cand_loss < old_scan_loss - tol_scan or cand_tot_64 < cur_loss_64 - tol_64
                        ):
                            sel[r] = cand_idx
                            cur_loss_64, cur_d_64, cur_p_64 = cand_tot_64, cand_d_64, cand_p_64
                            sel_t = torch.as_tensor(sel, dtype=torch.int64, device="cuda")
                            cur_sum_gpu = M_T_gpu[sel_t].sum(dim=0)
                            changed = True
                if not changed:
                    break
            else:
                hit_cap = True
            cand_winners.append((sel, sweeps, hit_cap, cur_loss_64, cur_d_64, cur_p_64))
    else:
        if init_override is not None:
            starts = [_repair_distinct_start(pools, st, N) for st in init_override]
        else:
            starts = _init_cover_starts(
                M_T,
                target,
                coords,
                pools,
                n_starts=n_starts,
                centroid_start_cache=centroid_start_cache,
            )
        for st in starts:
            sel = st.copy()
            cur_sum = M_T[sel].sum(axis=0)
            cur_loss_64, cur_d_64, cur_p_64 = _morse_loss64(sel)
            sweeps = 0
            hit_cap = False
            for sw in range(max_sweeps):
                sweeps = sw + 1
                changed = False
                for r in range(k):
                    old_idx = int(sel[r])
                    rem_sum = cur_sum - M_T[old_idx]
                    rem_diff = rem_sum - float(k) * target
                    rem_pen = float(pen64[sel].sum() - pen64[old_idx])
                    old_scan_loss = (
                        float(np.abs(M_T[old_idx] + rem_diff).mean()) / float(k)
                        + float(pen32[old_idx])
                        + rem_pen
                    )
                    occ = {int(sel[j]) for j in range(k) if j != r}
                    cand_idx, cand_score = _best_in_pool_morse_cpu(
                        M_T, rem_diff, pools[r], occ, pen32, k
                    )
                    cand_loss = cand_score + rem_pen
                    if cand_idx >= 0 and cand_idx != old_idx:
                        cand_sel = sel.copy()
                        cand_sel[r] = cand_idx
                        cand_tot_64, cand_d_64, cand_p_64 = _morse_loss64(cand_sel)
                        tol_scan = 1e-7 * max(old_scan_loss, scale_floor)
                        tol_64 = 1e-7 * max(cur_loss_64, scale_floor)
                        if cand_tot_64 < cur_loss_64 and (
                            cand_loss < old_scan_loss - tol_scan or cand_tot_64 < cur_loss_64 - tol_64
                        ):
                            sel[r] = cand_idx
                            cur_loss_64, cur_d_64, cur_p_64 = cand_tot_64, cand_d_64, cand_p_64
                            cur_sum = M_T[sel].sum(axis=0)
                            changed = True
                if not changed:
                    break
            else:
                hit_cap = True
            cand_winners.append((sel, sweeps, hit_cap, cur_loss_64, cur_d_64, cur_p_64))

    best_sel = cand_winners[0][0]
    best_sweeps = cand_winners[0][1]
    best_hit_cap = cand_winners[0][2]
    best_loss = cand_winners[0][3]
    best_data_loss = cand_winners[0][4]
    best_pen_loss = cand_winners[0][5]

    for sel, sw, hc, tot, d_loss, p_loss in cand_winners[1:]:
        if tot < best_loss:
            best_loss = tot
            best_data_loss = d_loss
            best_pen_loss = p_loss
            best_sel = sel
            best_sweeps = sw
            best_hit_cap = hc

    return best_sel, {
        "train_loss": best_loss,
        "data_loss": best_data_loss,
        "morse_penalty": best_pen_loss,
        "morse_reg": lam,
        "n_sweeps": best_sweeps,
        "hit_cap": int(best_hit_cap),
        "tol_rel": 1e-7,
        "scale_floor": scale_floor,
    }


def _mag_pool_precompute(
    others: np.ndarray,
    t_scale: float,
    diag_eps: float,
    diversity_kind: str,
) -> Dict[str, Any]:
    """Precompute rank-1 Schur-complement state on the fixed (k-1) complement set."""
    k_minus_1 = others.shape[0]
    if diversity_kind in ("mag", "dpp"):
        dists_a = squareform(pdist(others))
        z_a = np.exp(-float(t_scale) * dists_a)
        z_a[np.diag_indices(k_minus_1)] += float(diag_eps)
        z_inv = np.linalg.inv(z_a)
        z1 = z_inv @ np.ones(k_minus_1, dtype=np.float64)
        _, ld_a = np.linalg.slogdet(z_a)
        return {
            "z_inv": np.ascontiguousarray(z_inv, dtype=np.float64),
            "z1": np.ascontiguousarray(z1, dtype=np.float64),
            "mag_a": float(np.sum(z1)),
            "ld_a": float(ld_a),
        }
    riesz_a = float(np.sum(1.0 / np.maximum(pdist(others), 1e-3))) if k_minus_1 >= 2 else 0.0
    return {"riesz_a": riesz_a}


def _best_in_pool_mag_cpu(
    M_T: np.ndarray,
    rem_diff: np.ndarray,
    norm_coords: np.ndarray,
    pool: np.ndarray,
    occ_list: List[int],
    old_idx: int,
    t_scale: float,
    lam: float,
    diag_eps: float,
    diversity_kind: str,
    k: int,
) -> Tuple[int, float, float]:
    """Full-pool Schur-complement scan + incumbent old_scan_loss evaluation on CPU."""
    others = norm_coords[occ_list]
    st = _mag_pool_precompute(others, t_scale, diag_eps, diversity_kind)
    occ_set = set(occ_list)
    scale_denom = float(max(k, 1))
    riesz_norm = (2.0 / float(max(k * (k - 1), 1))) * 0.1
    one_plus_eps = 1.0 + float(diag_eps)
    eps_floor = 0.5 * float(diag_eps)
    chunk = max(1, min(65536, 2_000_000 // max(int(M_T.shape[1]), 1)))

    def _eval_batch(cand_arr: np.ndarray) -> np.ndarray:
        d_err = np.abs(M_T[cand_arr] + rem_diff[None, :]).mean(axis=1).astype(np.float64) / scale_denom
        diff_x = norm_coords[cand_arr, None, :] - others[None, :, :]
        dists = np.sqrt(np.sum(diff_x * diff_x, axis=2))
        if diversity_kind in ("mag", "dpp"):
            v_mat = np.exp(-float(t_scale) * dists)
            quad = np.sum((v_mat @ st["z_inv"]) * v_mat, axis=1)
            s_x = np.maximum(one_plus_eps - quad, eps_floor)
            if diversity_kind == "mag":
                num = 1.0 - (v_mat @ st["z1"])
                pen = 1.0 - (st["mag_a"] + (num * num) / s_x) / scale_denom
            else:
                pen = -(st["ld_a"] + np.log(s_x)) / scale_denom
        else:
            pen = (st["riesz_a"] + np.sum(1.0 / np.maximum(dists, 1e-3), axis=1)) * riesz_norm
        return d_err + float(lam) * pen

    old_scan_loss = float(_eval_batch(np.array([old_idx], dtype=np.int32))[0])
    best_idx = -1
    best_val = float("inf")
    n_p = len(pool)
    for start in range(0, n_p, chunk):
        sub = pool[start : start + chunk]
        scores = _eval_batch(sub)
        if occ_set:
            occ_local = [i for i, g in enumerate(sub) if int(g) in occ_set]
            if occ_local:
                scores[occ_local] = np.inf
        loc = int(np.argmin(scores))
        val = float(scores[loc])
        if val < best_val:
            best_val = val
            best_idx = int(sub[loc])
    return best_idx, best_val, old_scan_loss


def _best_in_pool_mag_gpu(
    M_T_gpu: "torch.Tensor",
    rem_diff_gpu: "torch.Tensor",
    norm_coords_gpu: "torch.Tensor",
    pool_gpu: "torch.Tensor",
    occ_list: List[int],
    old_idx: int,
    t_scale: float,
    lam: float,
    diag_eps: float,
    diversity_kind: str,
    k: int,
) -> Tuple[int, float, float]:
    """Full-pool Schur-complement scan + incumbent old_scan_loss evaluation on CUDA."""
    occ_t = torch.tensor(occ_list, dtype=torch.int64, device=M_T_gpu.device)
    others_t = norm_coords_gpu[occ_t]
    others_np = others_t.detach().cpu().numpy()
    st = _mag_pool_precompute(others_np, t_scale, diag_eps, diversity_kind)

    z_inv_t = torch.as_tensor(st["z_inv"], dtype=torch.float64, device=M_T_gpu.device) if "z_inv" in st else None
    z1_t = torch.as_tensor(st["z1"], dtype=torch.float64, device=M_T_gpu.device) if "z1" in st else None
    scale_denom = float(max(k, 1))
    riesz_norm = (2.0 / float(max(k * (k - 1), 1))) * 0.1
    one_plus_eps = 1.0 + float(diag_eps)
    eps_floor = 0.5 * float(diag_eps)
    chunk = max(1, min(65536, 2_000_000 // max(int(M_T_gpu.shape[1]), 1)))

    def _eval_batch_gpu(sub_t: "torch.Tensor") -> "torch.Tensor":
        d_err = torch.abs(M_T_gpu[sub_t] + rem_diff_gpu.unsqueeze(0)).mean(dim=1).to(torch.float64) / scale_denom
        diff_x = norm_coords_gpu[sub_t].unsqueeze(1) - others_t.unsqueeze(0)
        dists = torch.sqrt(torch.sum(diff_x * diff_x, dim=2))
        if diversity_kind in ("mag", "dpp"):
            v_mat = torch.exp(-float(t_scale) * dists)
            assert z_inv_t is not None and z1_t is not None
            quad = torch.sum((v_mat @ z_inv_t) * v_mat, dim=1)
            s_x = torch.clamp(one_plus_eps - quad, min=eps_floor)
            if diversity_kind == "mag":
                num = 1.0 - (v_mat @ z1_t)
                pen = 1.0 - (float(st["mag_a"]) + (num * num) / s_x) / scale_denom
            else:
                pen = -(float(st["ld_a"]) + torch.log(s_x)) / scale_denom
        else:
            pen = (
                float(st["riesz_a"]) + torch.sum(1.0 / torch.clamp(dists, min=1e-3), dim=1)
            ) * riesz_norm
        return d_err + float(lam) * pen

    old_t = torch.tensor([int(old_idx)], dtype=torch.int64, device=M_T_gpu.device)
    old_scan_loss = float(_eval_batch_gpu(old_t)[0].item())

    sub_all = pool_gpu[~torch.isin(pool_gpu, occ_t)] if occ_t.numel() > 0 else pool_gpu
    n_sub = int(sub_all.numel())
    if n_sub == 0:
        return -1, float("inf"), old_scan_loss

    best_idx = -1
    best_val = float("inf")
    for s0 in range(0, n_sub, chunk):
        sl = sub_all[s0 : s0 + chunk]
        scores = _eval_batch_gpu(sl)
        mv, mp = torch.min(scores, dim=0)
        v = float(mv.item())
        if v < best_val:
            best_val = v
            best_idx = int(sl[int(mp.item())].item())
    return best_idx, best_val, old_scan_loss


def solve_bcd_magnitude(
    M: np.ndarray,
    target: np.ndarray,
    coords: np.ndarray,
    pools: List[np.ndarray],
    lam_mag: float = 0.15,
    t_mult: float = 1.0,
    warm_start_sel: Optional[np.ndarray] = None,
    diversity_kind: str = "mag",
    diag_eps: float = 1e-9,
    n_starts: int = 3,
    max_sweeps: int = 15,
    force_cpu: bool = False,
    M_T: Optional[np.ndarray] = None,
    M_T_gpu: Optional["torch.Tensor"] = None,
    target_gpu: Optional["torch.Tensor"] = None,
    gpu_pools: Optional[List["torch.Tensor"]] = None,
    norm_coords: Optional[np.ndarray] = None,
    norm_coords_gpu: Optional["torch.Tensor"] = None,
    centroid_start_cache: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run warm-started Schur-complement Magnitude-regularised BCD over cover pools.

    Minimises
      ``L_rel(q; S_tr) + lam_mag * (1 - Mag_t(tilde{q}) / k)``
    where ``tilde{q}`` are axis-normalised coordinates on ``[0, 1]^d`` and ``Mag_t``
    is Leinster's metric-space Magnitude (Meckes 2013; categorified by Hepworth &
    Willerton 2017). Non-Magnitude control penalties ``diversity_kind='dpp'`` and
    ``'riesz'`` share the exact same rank-1 / pairwise update engine for fair ablations.
    """
    lam = float(lam_mag)
    if lam < 0.0:
        raise ValueError(f"lam_mag must be >= 0, got {lam_mag}")
    if float(t_mult) <= 0.0:
        raise ValueError(f"t_mult must be > 0, got {t_mult}")
    if diversity_kind not in ("mag", "dpp", "riesz"):
        raise ValueError(f"diversity_kind must be 'mag', 'dpp', or 'riesz', got {diversity_kind!r}")
    eps = float(diag_eps)
    if eps <= 0.0:
        raise ValueError(f"diag_eps must be > 0, got {diag_eps}")

    S, N = M.shape
    k = len(pools)
    cn = normalize_unit_coords(coords) if norm_coords is None else np.asarray(norm_coords, dtype=np.float64)
    if cn.shape[0] != N:
        raise ValueError(f"coords row count {cn.shape[0]} does not match M.shape[1]={N}")

    t_scale = auto_magnitude_scale(cn, k=k, t_mult=float(t_mult))

    if M_T is None:
        M_T = _as_MT(M)

    if warm_start_sel is None:
        sel, base_info = solve_bcd(
            M,
            target,
            coords,
            pools,
            max_sweeps=25,
            n_starts=n_starts,
            force_cpu=force_cpu,
            M_T=M_T,
            M_T_gpu=M_T_gpu,
            target_gpu=target_gpu,
            gpu_pools=gpu_pools,
            centroid_start_cache=centroid_start_cache,
        )
    else:
        sel = _repair_distinct_start(pools, warm_start_sel, N)
        base_info = {}

    tgt64 = np.asarray(target, dtype=np.float64)
    scale_floor = max(float(np.mean(np.abs(tgt64))) * 1e-12, 1e-30)

    def _eval_obj64(sel_idx: np.ndarray) -> Tuple[float, float, float, float]:
        d_loss = float(np.abs(M[:, sel_idx].astype(np.float64).mean(axis=1) - tgt64).mean())
        pts = cn[sel_idx]
        mag_val = compute_metric_magnitude(pts, t_scale=t_scale, diag_eps=eps)
        if k <= 1:
            pen = 0.0
        elif diversity_kind == "mag":
            pen = 1.0 - mag_val / float(k)
        elif diversity_kind == "dpp":
            d_m = squareform(pdist(pts))
            z_m = np.exp(-t_scale * d_m)
            z_m[np.diag_indices(k)] += eps
            _, ld_m = np.linalg.slogdet(z_m)
            pen = -float(ld_m) / float(k)
        else:
            pen = float(np.mean(1.0 / np.maximum(pdist(pts), 1e-3))) * 0.1
        return d_loss + lam * pen, d_loss, pen, mag_val

    cur_loss_64, cur_d_64, cur_p_64, cur_mag = _eval_obj64(sel)
    if lam == 0.0 or k <= 1 or max_sweeps <= 0:
        return sel, {
            "train_loss": cur_loss_64,
            "data_loss": cur_d_64,
            "mag_penalty": cur_p_64,
            "magnitude": cur_mag,
            "mag_per_k": cur_mag / float(max(k, 1)),
            "t_scale": t_scale,
            "lam_mag": lam,
            "diversity_kind": diversity_kind,
            "n_sweeps": int(base_info.get("n_sweeps", 0)),
            "hit_cap": int(base_info.get("hit_cap", 0)),
            "tol_rel": 1e-7,
            "scale_floor": scale_floor,
        }

    use_gpu = (not force_cpu) and _HAS_CUDA and (N >= _GPU_MIN_N)
    sweeps = 0
    hit_cap = False

    if use_gpu:
        if M_T_gpu is None:
            M_T_gpu = torch.as_tensor(M_T, dtype=torch.float32, device="cuda")
        if target_gpu is None:
            target_gpu = torch.as_tensor(target, dtype=torch.float32, device="cuda")
        if gpu_pools is None:
            gpu_pools = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools]
        if norm_coords_gpu is None:
            norm_coords_gpu = torch.as_tensor(cn, dtype=torch.float64, device="cuda")

        sel_t = torch.as_tensor(sel, dtype=torch.int64, device="cuda")
        cur_sum_gpu = M_T_gpu[sel_t].sum(dim=0)
        for sw in range(max_sweeps):
            sweeps = sw + 1
            changed = False
            for r in range(k):
                old_idx = int(sel[r])
                rem_sum_gpu = cur_sum_gpu - M_T_gpu[old_idx]
                rem_diff_gpu = rem_sum_gpu - float(k) * target_gpu
                occ_list = [int(sel[j]) for j in range(k) if j != r]
                cand_idx, cand_scan_loss, old_scan_loss = _best_in_pool_mag_gpu(
                    M_T_gpu,
                    rem_diff_gpu,
                    norm_coords_gpu,
                    gpu_pools[r],
                    occ_list,
                    old_idx,
                    t_scale=t_scale,
                    lam=lam,
                    diag_eps=eps,
                    diversity_kind=diversity_kind,
                    k=k,
                )
                if cand_idx >= 0 and cand_idx != old_idx:
                    cand_sel = sel.copy()
                    cand_sel[r] = cand_idx
                    cand_tot_64, cand_d_64, cand_p_64, cand_mag = _eval_obj64(cand_sel)
                    tol_scan = 1e-7 * max(abs(old_scan_loss), scale_floor)
                    tol_64 = 1e-7 * max(abs(cur_loss_64), scale_floor)
                    if cand_tot_64 < cur_loss_64 and (
                        cand_scan_loss < old_scan_loss - tol_scan or cand_tot_64 < cur_loss_64 - tol_64
                    ):
                        sel[r] = cand_idx
                        cur_loss_64, cur_d_64, cur_p_64, cur_mag = cand_tot_64, cand_d_64, cand_p_64, cand_mag
                        sel_t = torch.as_tensor(sel, dtype=torch.int64, device="cuda")
                        cur_sum_gpu = M_T_gpu[sel_t].sum(dim=0)
                        changed = True
            if not changed:
                break
        else:
            hit_cap = True
    else:
        cur_sum = M_T[sel].sum(axis=0)
        for sw in range(max_sweeps):
            sweeps = sw + 1
            changed = False
            for r in range(k):
                old_idx = int(sel[r])
                rem_sum = cur_sum - M_T[old_idx]
                rem_diff = rem_sum - float(k) * target
                occ_list = [int(sel[j]) for j in range(k) if j != r]
                cand_idx, cand_scan_loss, old_scan_loss = _best_in_pool_mag_cpu(
                    M_T,
                    rem_diff,
                    cn,
                    pools[r],
                    occ_list,
                    old_idx,
                    t_scale=t_scale,
                    lam=lam,
                    diag_eps=eps,
                    diversity_kind=diversity_kind,
                    k=k,
                )
                if cand_idx >= 0 and cand_idx != old_idx:
                    cand_sel = sel.copy()
                    cand_sel[r] = cand_idx
                    cand_tot_64, cand_d_64, cand_p_64, cand_mag = _eval_obj64(cand_sel)
                    tol_scan = 1e-7 * max(abs(old_scan_loss), scale_floor)
                    tol_64 = 1e-7 * max(abs(cur_loss_64), scale_floor)
                    if cand_tot_64 < cur_loss_64 and (
                        cand_scan_loss < old_scan_loss - tol_scan or cand_tot_64 < cur_loss_64 - tol_64
                    ):
                        sel[r] = cand_idx
                        cur_loss_64, cur_d_64, cur_p_64, cur_mag = cand_tot_64, cand_d_64, cand_p_64, cand_mag
                        cur_sum = M_T[sel].sum(axis=0)
                        changed = True
            if not changed:
                break
        else:
            hit_cap = True

    return sel, {
        "train_loss": cur_loss_64,
        "data_loss": cur_d_64,
        "mag_penalty": cur_p_64,
        "magnitude": cur_mag,
        "mag_per_k": cur_mag / float(k),
        "t_scale": t_scale,
        "lam_mag": lam,
        "diversity_kind": diversity_kind,
        "n_sweeps": sweeps,
        "hit_cap": int(hit_cap),
        "tol_rel": 1e-7,
        "scale_floor": scale_floor,
    }


def fit_greedy_ms(
    M: np.ndarray,
    target: np.ndarray,
    k: int,
    force_cpu: bool = False,
    M_T: Optional[np.ndarray] = None,
    M_T_gpu: Optional["torch.Tensor"] = None,
    target_gpu: Optional["torch.Tensor"] = None,
) -> np.ndarray:
    S, N = M.shape
    use_gpu = (not force_cpu) and _HAS_CUDA and (N >= _GPU_MIN_N)
    if M_T is None and M_T_gpu is None:
        M_T = _as_MT(M)

    if use_gpu:
        if M_T_gpu is None:
            M_T_gpu = torch.from_numpy(M_T).to("cuda")
        if target_gpu is None:
            target_gpu = torch.as_tensor(target, dtype=torch.float32, device="cuda")
        all_t = torch.arange(N, dtype=torch.int64, device="cuda")
        sel: List[int] = []
        cur_sum = torch.zeros(S, dtype=torch.float32, device="cuda")
        for step in range(k):
            rem_diff = cur_sum - float(step + 1) * target_gpu
            occ_t = torch.tensor(sel, dtype=torch.int64, device="cuda") if sel else None
            idx, _ = _best_in_pool_gpu(M_T_gpu, rem_diff, all_t, occ_t)
            sel.append(idx)
            cur_sum = cur_sum + M_T_gpu[idx]
        return np.array(sel, dtype=np.int32)

    all_idx = np.arange(N, dtype=np.int32)
    sel_cpu: List[int] = []
    occ = set()
    cur_sum_cpu = np.zeros(S, dtype=np.float32)
    for step in range(k):
        rem_diff_cpu = cur_sum_cpu - float(step + 1) * target
        idx, _ = _best_in_pool_cpu(M_T, rem_diff_cpu, all_idx, occ)
        sel_cpu.append(idx)
        occ.add(idx)
        cur_sum_cpu = cur_sum_cpu + M_T[idx]
    return np.array(sel_cpu, dtype=np.int32)


def fit_pod_qr(
    M: np.ndarray, coords: np.ndarray, k: int, force_cpu: bool = False
) -> np.ndarray:
    """
    POD/SVD + greedy column-pivoted QR sensor placement (Manohar et al., 2018).
    Handles S > N via N x N covariance eigendecomposition, S <= N on CUDA for large N,
    and fills remaining slots via farthest-point spatial sampling when k > rank.
    """
    S, N = M.shape
    selected: List[int] = []
    occ = set()

    if S > N:
        M_c = (M - M.mean(axis=0, keepdims=True)).astype(np.float64)
        G = M_c.T @ M_c  # (N, N)
        eigvals, eigvecs = np.linalg.eigh(G)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        pos_mask = eigvals > 1e-12 * max(eigvals[0], 1e-30)
        r = min(k, int(pos_mask.sum()))
        if r > 0:
            V_work = eigvecs[:, :r].T.copy()  # (r, N)
            for _ in range(r):
                sq_norms = np.einsum("ij,ij->j", V_work, V_work)
                for idx in selected:
                    sq_norms[idx] = -1.0
                piv = int(np.argmax(sq_norms))
                if sq_norms[piv] <= 1e-14:
                    break
                selected.append(piv)
                occ.add(piv)
                v = V_work[:, piv]
                norm_v = np.linalg.norm(v)
                if norm_v > 1e-14:
                    v_unit = v / norm_v
                    proj = v_unit @ V_work
                    V_work -= np.outer(v_unit, proj)
    elif (not force_cpu) and _HAS_CUDA and (N >= _GPU_MIN_N):
        M_t = torch.as_tensor(M, dtype=torch.float64, device="cuda")
        M_c = M_t - M_t.mean(dim=0, keepdim=True)
        G = M_c @ M_c.T  # (S, S)
        eigvals, eigvecs = torch.linalg.eigh(G)
        eigvals = eigvals.flip(0)
        eigvecs = eigvecs.flip(1)
        pos_mask = eigvals > 1e-12 * torch.clamp(eigvals[0], min=1e-30)
        r = min(k, int(pos_mask.sum().item()))
        if r > 0:
            U_r = eigvecs[:, :r]
            inv_sig = 1.0 / torch.sqrt(eigvals[:r])
            V_work = (U_r * inv_sig.unsqueeze(0)).T @ M_c  # (r, N)
            for _ in range(r):
                sq_norms = (V_work * V_work).sum(dim=0)
                if selected:
                    sq_norms[selected] = -1.0
                piv = int(torch.argmax(sq_norms).item())
                if float(sq_norms[piv].item()) <= 1e-14:
                    break
                selected.append(piv)
                occ.add(piv)
                v = V_work[:, piv]
                norm_v = float(torch.linalg.norm(v).item())
                if norm_v > 1e-14:
                    v_unit = v / norm_v
                    proj = v_unit @ V_work
                    V_work -= torch.outer(v_unit, proj)
    else:
        M_c = (M - M.mean(axis=0, keepdims=True)).astype(np.float64)
        G = M_c @ M_c.T  # (S, S)
        eigvals, eigvecs = np.linalg.eigh(G)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        pos_mask = eigvals > 1e-12 * max(eigvals[0], 1e-30)
        r = min(k, int(pos_mask.sum()))
        if r > 0:
            U_r = eigvecs[:, :r]
            inv_sig = 1.0 / np.sqrt(eigvals[:r])
            V_work = (U_r * inv_sig[None, :]).T @ M_c  # (r, N)
            V_work = V_work.copy()
            for _ in range(r):
                sq_norms = np.einsum("ij,ij->j", V_work, V_work)
                for idx in selected:
                    sq_norms[idx] = -1.0
                piv = int(np.argmax(sq_norms))
                if sq_norms[piv] <= 1e-14:
                    break
                selected.append(piv)
                occ.add(piv)
                v = V_work[:, piv]
                norm_v = np.linalg.norm(v)
                if norm_v > 1e-14:
                    v_unit = v / norm_v
                    proj = v_unit @ V_work
                    V_work -= np.outer(v_unit, proj)

    # Farthest-point fallback if k > rank
    if len(selected) < k:
        if not selected:
            ctr = coords.mean(axis=0)
            p0 = int(np.argmin(np.linalg.norm(coords - ctr, axis=1)))
            selected.append(p0)
            occ.add(p0)
        min_d = np.min(
            [np.linalg.norm(coords - coords[i], axis=1) for i in selected], axis=0
        )
        while len(selected) < k:
            for idx in selected:
                min_d[idx] = -1.0
            nxt = int(np.argmax(min_d))
            selected.append(nxt)
            occ.add(nxt)
            d_new = np.linalg.norm(coords - coords[nxt], axis=1)
            min_d = np.minimum(min_d, d_new)

    return np.array(selected[:k], dtype=np.int32)


def fit_pod_qr_ridge(
    C_train: np.ndarray,
    mu_train: np.ndarray,
    coords: np.ndarray,
    k: int,
    lam: float = 1e-2,
    force_cpu: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select k sensors via Manohar et al. (2018) POD-QR and fit ridge linear weights w for spatial mean."""
    M_tr, _ = prepare_objective(C_train, mu_train, "rel")
    sel = fit_pod_qr(M_tr, coords, k, force_cpu=force_cpu)
    X_tr = M_tr[:, sel].astype(np.float64)
    A = X_tr.T @ X_tr + float(lam) * np.eye(len(sel), dtype=np.float64)
    w = np.linalg.solve(A, X_tr.T @ np.ones(len(M_tr), dtype=np.float64))
    return sel, w


def fit_pod_qr_ridge_cv(
    C_train: np.ndarray,
    mu_train: np.ndarray,
    coords: np.ndarray,
    k: int,
    lams: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
    n_folds: int = 5,
    force_cpu: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select POD-QR sensors and tune mean-scaled ridge penalty strictly on training folds."""
    M_tr, _ = prepare_objective(C_train, mu_train, "rel")
    sel = fit_pod_qr(M_tr, coords, k, force_cpu=force_cpu)
    X_tr = M_tr[:, sel].astype(np.float64)
    S_tr, kk = X_tr.shape

    def _solve_mean_ridge(X: np.ndarray, lam_val: float) -> np.ndarray:
        s_n = max(len(X), 1)
        A = (X.T @ X) / float(s_n) + float(lam_val) * np.eye(kk, dtype=np.float64)
        b = (X.T @ np.ones(len(X), dtype=np.float64)) / float(s_n)
        return np.linalg.solve(A, b)

    best_lam = float(lams[min(2, len(lams) - 1)])
    nf = min(int(n_folds), S_tr)
    if nf >= 2:
        idx = np.arange(S_tr)
        best_cv = float("inf")
        for lam_cand in lams:
            fold_errs = []
            for fi in range(nf):
                val_mask = (idx % nf) == fi
                tr_mask = ~val_mask
                if tr_mask.sum() == 0 or val_mask.sum() == 0:
                    continue
                w_f = _solve_mean_ridge(X_tr[tr_mask], float(lam_cand))
                pred_val = X_tr[val_mask] @ w_f
                fold_errs.append(float(np.abs(pred_val - 1.0).mean()))
            if fold_errs:
                cv_err = float(np.mean(fold_errs))
                if cv_err < best_cv:
                    best_cv = cv_err
                    best_lam = float(lam_cand)

    w_final = _solve_mean_ridge(X_tr, best_lam)
    return sel, w_final


def fit_nnls_simplex_weights(
    C_train: np.ndarray,
    mu_train: np.ndarray,
    sel: Sequence[int],
) -> np.ndarray:
    """Fit non-negative linear combination weights (w >= 0, empirically sum ~ 1) for fixed sensors on normalised M_tr."""
    M_tr, _ = prepare_objective(C_train, mu_train, "rel")
    X_tr = M_tr[:, sel].astype(np.float64)
    y_tr = np.ones(len(M_tr), dtype=np.float64)
    w, _ = nnls(X_tr, y_tr)
    if float(np.sum(np.abs(w))) < 1e-12:
        return np.full(len(sel), 1.0 / max(len(sel), 1), dtype=np.float64)
    return w


def _unique_snap(tree: cKDTree, targets: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Snap target coordinates uniquely to distinct feasible indices."""
    k = len(targets)
    n = len(coords)
    q_k = min(k * 2 + 10, n)
    _, nn_mat = tree.query(targets, k=q_k)
    if nn_mat.ndim == 1:
        nn_mat = nn_mat[:, None]
    sel = []
    occ = set()
    for r in range(k):
        chosen = -1
        for cand in nn_mat[r]:
            ic = int(cand)
            if ic not in occ:
                chosen = ic
                break
        if chosen == -1:
            dists = np.linalg.norm(coords - targets[r], axis=1)
            chosen = _topk_distinct_in_pool(dists, np.arange(n, dtype=np.int32), occ, k)
        sel.append(chosen)
        occ.add(chosen)
    return np.array(sel, dtype=np.int32)


def fit_uniform(
    coords: np.ndarray,
    k: int,
    dim: str,
    lw: int,
    tree: Optional[cKDTree] = None,
) -> np.ndarray:
    """Deterministic spatially uniform grid inside domain, snapped uniquely to nearest grid points."""
    N = len(coords)
    if k >= N:
        return np.arange(N, dtype=np.int32)
    if tree is None:
        tree = cKDTree(coords)
    d = dim.upper()
    c_min, c_max = coords.min(axis=0), coords.max(axis=0)

    if d == "2D" or coords.shape[1] == 2:
        kx, kz = factor_k_aspect(k, float(lw))
        gx = np.linspace(c_min[0], c_max[0], kx + 2)[1:-1]
        gz = np.linspace(c_min[1], c_max[1], kz + 2)[1:-1]
        GX, GZ = np.meshgrid(gx, gz, indexing="ij")
        targets = np.column_stack([GX.ravel(), GZ.ravel()])
    else:
        if k >= 8:
            ky = 2
            kx, kz = factor_k_aspect(k // 2, float(lw))
            if kx * ky * kz != k:
                kx, kz = factor_k_aspect(k, float(lw))
                ky = 1
        else:
            kx, kz = factor_k_aspect(k, float(lw))
            ky = 1
        gx = np.linspace(c_min[0], c_max[0], kx + 2)[1:-1]
        gy = np.linspace(c_min[1], c_max[1], ky + 2)[1:-1]
        gz = np.linspace(c_min[2], c_max[2], kz + 2)[1:-1]
        GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
        targets = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()])[:k]

    return _unique_snap(tree, targets, coords)


def fit_centroidal_km(
    coords: np.ndarray,
    k: int,
    seed: int = 0,
    tree: Optional[cKDTree] = None,
) -> np.ndarray:
    """Pure geometric KMeans centroids snapped uniquely to feasible interior points."""
    N = len(coords)
    if k >= N:
        return np.arange(N, dtype=np.int32)
    rng = np.random.default_rng(seed)
    fit_pts = coords[rng.choice(N, size=50000, replace=False)] if N > 50000 else coords
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(fit_pts)
    if tree is None:
        tree = cKDTree(coords)
    return _unique_snap(tree, km.cluster_centers_, coords)


def fit_random(N: int, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(N, size=k, replace=False).astype(np.int32)


def fit_sa_ms(
    M: np.ndarray,
    target: np.ndarray,
    k: int,
    n_iter: int = 2000,
    seed: int = 0,
    M_T: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Scale-invariant Simulated Annealing over relative/normalized multi-scenario loss."""
    if M_T is None:
        M_T = _as_MT(M)
    N = M_T.shape[0]
    rng = np.random.default_rng(seed)
    cur = rng.choice(N, size=k, replace=False).astype(np.int32)
    cur_set = set(cur.tolist())
    cur_sum = M_T[cur].sum(axis=0)
    cur_loss = float(np.abs(cur_sum / float(k) - target).mean())
    best = cur.copy()
    best_loss = cur_loss

    T0, T1 = 0.1, 1e-4
    cool = (T1 / T0) ** (1.0 / max(n_iter, 1))
    T = T0
    for _ in range(n_iter):
        slot = int(rng.integers(k))
        old_idx = int(cur[slot])
        cand = int(rng.integers(N))
        while cand in cur_set:
            cand = int(rng.integers(N))
        new_sum = cur_sum - M_T[old_idx] + M_T[cand]
        new_loss = float(np.abs(new_sum / float(k) - target).mean())
        delta = new_loss - cur_loss
        if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-12)):
            cur[slot] = cand
            cur_set.remove(old_idx)
            cur_set.add(cand)
            cur_sum = new_sum
            cur_loss = new_loss
            if new_loss < best_loss:
                best_loss = new_loss
                best = cur.copy()
        T *= cool
    return best


def fit_ga_ms(
    M: np.ndarray,
    target: np.ndarray,
    k: int,
    pop_size: int = 40,
    gens: int = 50,
    seed: int = 0,
    M_T: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Scale-invariant Genetic Algorithm with vectorized evaluation and uniqueness repair."""
    if M_T is None:
        M_T = _as_MT(M)
    N = M_T.shape[0]
    rng = np.random.default_rng(seed)
    pop = np.array([rng.choice(N, size=k, replace=False) for _ in range(pop_size)], dtype=np.int32)

    def _losses(p: np.ndarray) -> np.ndarray:
        return np.abs(M_T[p].mean(axis=1) - target[None, :]).mean(axis=1)

    def _repair(ind: np.ndarray) -> np.ndarray:
        seen = set()
        for j in range(k):
            v = int(ind[j])
            while v in seen:
                v = int(rng.integers(N))
            ind[j] = v
            seen.add(v)
        return ind

    losses = _losses(pop)
    best_i = int(np.argmin(losses))
    best = pop[best_i].copy()
    best_loss = float(losses[best_i])

    for _ in range(gens):
        new_pop = [best.copy()]
        while len(new_pop) < pop_size:
            t1 = rng.choice(pop_size, size=min(3, pop_size), replace=False)
            t2 = rng.choice(pop_size, size=min(3, pop_size), replace=False)
            p1 = pop[t1[int(np.argmin(losses[t1]))]]
            p2 = pop[t2[int(np.argmin(losses[t2]))]]
            if rng.random() < 0.8:
                mask = rng.random(k) < 0.5
                child = np.where(mask, p1, p2)
            else:
                child = p1.copy()
            for j in range(k):
                if rng.random() < 0.15:
                    child[j] = int(rng.integers(N))
            new_pop.append(_repair(child))
        pop = np.array(new_pop, dtype=np.int32)
        losses = _losses(pop)
        gi = int(np.argmin(losses))
        if float(losses[gi]) < best_loss:
            best_loss = float(losses[gi])
            best = pop[gi].copy()
    return best


def fit_pso_ms(
    M: np.ndarray,
    target: np.ndarray,
    coords: np.ndarray,
    k: int,
    n_particles: int = 40,
    epochs: int = 50,
    seed: int = 0,
    M_T: Optional[np.ndarray] = None,
    norm_tree_cache: Optional[Tuple[np.ndarray, cKDTree]] = None,
) -> np.ndarray:
    """Scale-invariant Particle Swarm Optimization in normalized coordinate space + KDTree snap."""
    if M_T is None:
        M_T = _as_MT(M)
    N, d = coords.shape
    if norm_tree_cache is not None:
        coords_norm, tree = norm_tree_cache
    else:
        c_min, c_max = coords.min(axis=0), coords.max(axis=0)
        span = np.maximum(c_max - c_min, 1e-6)
        coords_norm = (coords - c_min) / span
        tree = cKDTree(coords_norm)

    rng = np.random.default_rng(seed)
    pos = rng.random((n_particles, k, d), dtype=np.float32)
    vel = np.zeros_like(pos)
    pbest_pos = pos.copy()
    pbest_loss = np.full(n_particles, np.inf, dtype=np.float64)
    gbest_loss = float("inf")
    gbest_pos = pos[0].copy()
    gbest_idx = np.arange(k, dtype=np.int32)

    w, c1, c2 = 0.7, 1.5, 1.5
    for _ in range(epochs):
        _, nn = tree.query(pos.reshape(-1, d), k=1)
        idx_mat = nn.reshape(n_particles, k).astype(np.int32)
        for pi in range(n_particles):
            if len(set(idx_mat[pi].tolist())) < k:
                idx_mat[pi] = _unique_snap(tree, pos[pi], coords_norm)
        losses = np.abs(M_T[idx_mat].mean(axis=1) - target[None, :]).mean(axis=1)
        improved = losses < pbest_loss
        if np.any(improved):
            pbest_loss[improved] = losses[improved]
            pbest_pos[improved] = pos[improved]
        gi = int(np.argmin(losses))
        if float(losses[gi]) < gbest_loss:
            gbest_loss = float(losses[gi])
            gbest_pos = pos[gi].copy()
            gbest_idx = idx_mat[gi].copy()
        r1 = rng.random((n_particles, k, d), dtype=np.float32)
        r2 = rng.random((n_particles, k, d), dtype=np.float32)
        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos[None, :, :] - pos)
        pos = np.clip(pos + vel, 0.0, 1.0)

    return gbest_idx


def _kmeans_aggregate_positions(
    pooled_coords: np.ndarray,
    all_coords: np.ndarray,
    k: int,
    seed: int = 0,
    tree: Optional[cKDTree] = None,
) -> np.ndarray:
    """Cluster pooled scenario-specific sensor coordinates into k centroids and snap uniquely."""
    km = KMeans(n_clusters=k, random_state=seed, n_init=5).fit(pooled_coords)
    if tree is None:
        tree = cKDTree(all_coords)
    return _unique_snap(tree, km.cluster_centers_, all_coords)


def _solve_2stage_single_gbm(
    ms: np.ndarray, ts: float, coords: np.ndarray, pools: List[np.ndarray]
) -> np.ndarray:
    """Solve one scenario independently using sorted 1D search per cover pool."""
    k = len(pools)
    sel = np.empty(k, dtype=np.int32)
    pool_sorted = []
    for r in range(k):
        p = pools[r]
        vals = ms[p]
        ord_p = np.argsort(vals)
        vs = vals[ord_p]
        ps = p[ord_p]
        pool_sorted.append((vs, ps))
        sel[r] = int(ps[len(ps) // 2])
    cur_sum = float(ms[sel].sum())
    for _ in range(3):
        changed = False
        for r in range(k):
            vs, ps = pool_sorted[r]
            rem = cur_sum - float(ms[sel[r]])
            want = k * ts - rem
            pos = int(np.searchsorted(vs, want))
            occ_r = {int(sel[j]) for j in range(k) if j != r}
            cands = []
            p_hi = pos
            while p_hi < len(vs) and len(cands) < 2:
                if int(ps[p_hi]) not in occ_r:
                    cands.append(int(ps[p_hi]))
                p_hi += 1
            p_lo = pos - 1
            while p_lo >= 0 and len(cands) < 4:
                if int(ps[p_lo]) not in occ_r:
                    cands.append(int(ps[p_lo]))
                p_lo -= 1
            best_c = int(sel[r])
            best_e = abs(cur_sum / k - ts)
            for c in cands:
                e = abs((rem + float(ms[c])) / k - ts)
                if e < best_e - 1e-12:
                    best_e = e
                    best_c = c
            if best_c != int(sel[r]):
                cur_sum = rem + float(ms[best_c])
                sel[r] = best_c
                changed = True
        if not changed:
            break
    return coords[sel]


def _solve_2stage_single_greedy(
    ms: np.ndarray, ts: float, coords: np.ndarray, k: int
) -> np.ndarray:
    """Solve one scenario independently using binary search sequential Greedy."""
    N = len(ms)
    ord_all = np.argsort(ms)
    vs = ms[ord_all]
    occ = set()
    sel = []
    cur_sum = 0.0
    for step in range(k):
        want = (step + 1) * ts - cur_sum
        pos = int(np.searchsorted(vs, want))
        lo, hi = pos - 1, pos
        chosen = -1
        while lo >= 0 or hi < N:
            d_lo = abs(float(vs[lo]) - want) if lo >= 0 else float("inf")
            d_hi = abs(float(vs[hi]) - want) if hi < N else float("inf")
            if d_lo <= d_hi:
                cand = int(ord_all[lo])
                lo -= 1
            else:
                cand = int(ord_all[hi])
                hi += 1
            if cand not in occ:
                chosen = cand
                break
        sel.append(chosen)
        occ.add(chosen)
        cur_sum += float(ms[chosen])
    return coords[sel]


def precompute_2stage_coords(
    C_all: np.ndarray,
    mu_all: np.ndarray,
    coords: np.ndarray,
    k: int,
    dim: str = "3D",
    lw: int = 2,
    pools: Optional[List[np.ndarray]] = None,
    method: str = "GBM-2Stage",
    objective: str = "rel",
    seed: int = 0,
) -> np.ndarray:
    """
    Leakage-free per-scenario Stage 1 solver returning (S_all, k, d) coordinates.
    Row s depends ONLY on (C_all[s], mu_all[s]) and the fixed spatial domain geometry.
    """
    M_all, tgt_all = prepare_objective(C_all, mu_all, objective=objective)
    S = M_all.shape[0]
    d = coords.shape[1]
    out = np.empty((S, k, d), dtype=np.float32)

    if method == "GBM-2Stage":
        if pools is None:
            pools = build_d_minus_1_cover(coords, k, dim=dim, lw=lw, overlap_pct=50.0, variant="XZ")
        for s in range(S):
            out[s] = _solve_2stage_single_gbm(M_all[s], float(tgt_all[s]), coords, pools)
    elif method == "Greedy-2Stage":
        for s in range(S):
            out[s] = _solve_2stage_single_greedy(M_all[s], float(tgt_all[s]), coords, k)
    elif method == "KMC-2Stage":
        if pools is None:
            pools = build_soft_voronoi_cover(coords, k, overlap_pct=0.0, seed=seed)
        for s in range(S):
            out[s] = _solve_2stage_single_gbm(M_all[s], float(tgt_all[s]), coords, pools)
    else:
        raise ValueError(f"Unsupported 2Stage precompute method={method}")
    return out


def aggregate_2stage_from_precomputed(
    stage1_coords: np.ndarray,
    train_idx: np.ndarray,
    all_coords: np.ndarray,
    k: int,
    seed: int = 0,
    tree: Optional[cKDTree] = None,
) -> np.ndarray:
    """Aggregate precomputed Stage 1 per-scenario coordinates strictly on `train_idx`."""
    pooled_arr = stage1_coords[train_idx].reshape(-1, all_coords.shape[1])
    return _kmeans_aggregate_positions(pooled_arr, all_coords, k, seed=seed, tree=tree)


def fit_gbm_2stage(
    M: np.ndarray,
    target: np.ndarray,
    coords: np.ndarray,
    pools: List[np.ndarray],
    seed: int = 0,
    tree: Optional[cKDTree] = None,
) -> np.ndarray:
    """Two-stage GBM (per-scenario cover-constrained discrete optimization + K-means aggregation)."""
    S = M.shape[0]
    pooled = [_solve_2stage_single_gbm(M[s], float(target[s]), coords, pools) for s in range(S)]
    return _kmeans_aggregate_positions(np.vstack(pooled), coords, len(pools), seed=seed, tree=tree)


def fit_greedy_2stage(
    M: np.ndarray,
    target: np.ndarray,
    coords: np.ndarray,
    k: int,
    seed: int = 0,
    tree: Optional[cKDTree] = None,
) -> np.ndarray:
    """Two-stage Greedy (per-scenario Greedy via O(log N) binary search + K-means aggregation)."""
    S = M.shape[0]
    pooled = [_solve_2stage_single_greedy(M[s], float(target[s]), coords, k) for s in range(S)]
    return _kmeans_aggregate_positions(np.vstack(pooled), coords, k, seed=seed, tree=tree)


def fit_kmc_2stage(
    M: np.ndarray,
    target: np.ndarray,
    coords: np.ndarray,
    k: int,
    seed: int = 0,
    tree: Optional[cKDTree] = None,
) -> np.ndarray:
    """Two-stage KMeans-Voronoi + per-scenario refinement + K-means aggregation."""
    voronoi_pools = build_soft_voronoi_cover(coords, k, overlap_pct=0.0, seed=seed)
    return fit_gbm_2stage(M, target, coords, voronoi_pools, seed=seed, tree=tree)


def _get_tree(coords: np.ndarray, cover_cache: Optional[Dict]) -> cKDTree:
    if cover_cache is not None and "_tree" in cover_cache:
        return cover_cache["_tree"]
    tree = cKDTree(coords)
    if cover_cache is not None:
        cover_cache["_tree"] = tree
    return tree


def _get_norm_tree(coords: np.ndarray, cover_cache: Optional[Dict]) -> Tuple[np.ndarray, cKDTree]:
    if cover_cache is not None and "_norm_tree" in cover_cache:
        return cover_cache["_norm_tree"]
    c_min, c_max = coords.min(axis=0), coords.max(axis=0)
    span = np.maximum(c_max - c_min, 1e-6)
    coords_norm = (coords - c_min) / span
    nt = (coords_norm, cKDTree(coords_norm))
    if cover_cache is not None:
        cover_cache["_norm_tree"] = nt
    return nt


def _get_cover_cached(
    ckey: Tuple,
    builder,
    coords: np.ndarray,
    cover_cache: Optional[Dict],
) -> Tuple[List[np.ndarray], Optional[List["torch.Tensor"]], np.ndarray]:
    """Build or retrieve (pools, gpu_pools, centroid_start_cache) from cover_cache."""
    N = len(coords)
    use_gpu = _HAS_CUDA and (N >= _GPU_MIN_N)
    if cover_cache is not None and ckey in cover_cache:
        return cover_cache[ckey]
    pools = builder()
    gpu_pools = [torch.as_tensor(p, dtype=torch.int64, device="cuda") for p in pools] if use_gpu else None
    c_start = _centroid_start(coords, pools)
    entry = (pools, gpu_pools, c_start)
    if cover_cache is not None:
        cover_cache[ckey] = entry
    return entry


def prepare_split_tensors(
    C_train: np.ndarray,
    mu_train: np.ndarray,
    objective: str = "rel",
    split_cache: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional["torch.Tensor"], Optional["torch.Tensor"]]:
    """Compute or reuse (M, target, M_T, M_T_gpu, target_gpu) for one training split."""
    skey = ("split", objective)
    if split_cache is not None and skey in split_cache:
        return split_cache[skey]
    M, target = prepare_objective(C_train, mu_train, objective=objective)
    M_T = _as_MT(M)
    N = M_T.shape[0]
    use_gpu = _HAS_CUDA and (N >= _GPU_MIN_N)
    M_T_gpu = torch.from_numpy(M_T).to("cuda") if use_gpu else None
    target_gpu = torch.as_tensor(target, dtype=torch.float32, device="cuda") if use_gpu else None
    entry = (M, target, M_T, M_T_gpu, target_gpu)
    if split_cache is not None:
        split_cache[skey] = entry
    return entry


def run_method(
    method_name: str,
    C_train: np.ndarray,
    mu_train: np.ndarray,
    coords: np.ndarray,
    k: int,
    dim: str = "3D",
    lw: int = 2,
    seed: int = 0,
    objective: str = "rel",
    cover_cache: Optional[Dict] = None,
    split_cache: Optional[Dict] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Unified dispatcher for all v2 and baseline methods."""
    info: Dict[str, float] = {}

    if method_name == "Random":
        return fit_random(len(coords), k, seed=seed), info

    if method_name == "Uniform":
        ckey = ("uniform", k, dim, lw)
        if cover_cache is not None and ckey in cover_cache:
            return cover_cache[ckey], info
        tree = _get_tree(coords, cover_cache)
        sel = fit_uniform(coords, k, dim=dim, lw=lw, tree=tree)
        if cover_cache is not None:
            cover_cache[ckey] = sel
        return sel, info

    if method_name == "Centroidal-KM":
        ckey = ("ckm", k, dim, lw)
        if cover_cache is not None and ckey in cover_cache:
            return cover_cache[ckey], info
        tree = _get_tree(coords, cover_cache)
        sel = fit_centroidal_km(coords, k, seed=0, tree=tree)
        if cover_cache is not None:
            cover_cache[ckey] = sel
        return sel, info

    M, target, M_T, M_T_gpu, target_gpu = prepare_split_tensors(
        C_train, mu_train, objective=objective, split_cache=split_cache
    )

    if method_name == "GBM-MS":
        pools, gpu_pools, c_start = _get_cover_cached(
            ("coord_bundle", k, dim, lw, 50.0, "XZ"),
            lambda: build_d_minus_1_cover(coords, k, dim=dim, lw=lw, overlap_pct=50.0, variant="XZ"),
            coords,
            cover_cache,
        )
        sel, info = solve_bcd(
            M,
            target,
            coords,
            pools,
            n_starts=3,
            M_T=M_T,
            M_T_gpu=M_T_gpu,
            target_gpu=target_gpu,
            gpu_pools=gpu_pools,
            centroid_start_cache=c_start,
        )
        return sel, info

    if method_name == "GBM-SV-MS":
        proj = coords[:, [0, 2]] if (dim.upper() == "3D" and coords.shape[1] == 3) else coords
        pools, gpu_pools, c_start = _get_cover_cached(
            ("sv_bundle", k, dim, lw, 50.0),
            lambda: build_soft_voronoi_cover(proj, k, overlap_pct=50.0, seed=0),
            coords,
            cover_cache,
        )
        sel, info = solve_bcd(
            M,
            target,
            coords,
            pools,
            n_starts=3,
            M_T=M_T,
            M_T_gpu=M_T_gpu,
            target_gpu=target_gpu,
            gpu_pools=gpu_pools,
            centroid_start_cache=c_start,
        )
        return sel, info

    if method_name == "GBM-Mapper-MS":
        pools, nerve = build_data_driven_mapper_cover(coords, M, k, overlap_pct=50.0, seed=0)
        sel, info = solve_bcd(
            M,
            target,
            coords,
            pools,
            n_starts=3,
            M_T=M_T,
            M_T_gpu=M_T_gpu,
            target_gpu=target_gpu,
        )
        info.update({f"nerve_{nk}": nv for nk, nv in nerve.items()})
        return sel, info

    if method_name == "BCD-Unconstrained-MS":
        N = len(coords)
        all_pools, gpu_pools, c_start = _get_cover_cached(
            ("all_pool_bundle", k, N),
            lambda: [np.arange(N, dtype=np.int32)] * k,
            coords,
            cover_cache,
        )
        sel, info = solve_bcd(
            M,
            target,
            coords,
            all_pools,
            max_sweeps=25,
            n_starts=3,
            M_T=M_T,
            M_T_gpu=M_T_gpu,
            target_gpu=target_gpu,
            gpu_pools=gpu_pools,
            centroid_start_cache=c_start,
        )
        return sel, info

    if method_name == "Greedy-MS":
        return fit_greedy_ms(M, target, k, M_T=M_T, M_T_gpu=M_T_gpu, target_gpu=target_gpu), info

    if method_name == "POD-QR":
        return fit_pod_qr(M, coords, k), info

    if method_name == "SA-MS":
        return fit_sa_ms(M, target, k, n_iter=2000, seed=seed, M_T=M_T), info

    if method_name == "GA-MS":
        return fit_ga_ms(M, target, k, pop_size=40, gens=50, seed=seed, M_T=M_T), info

    if method_name == "PSO-MS":
        nt = _get_norm_tree(coords, cover_cache)
        return fit_pso_ms(M, target, coords, k, n_particles=40, epochs=50, seed=seed, M_T=M_T, norm_tree_cache=nt), info

    if method_name == "GBM-2Stage":
        pools, _, _ = _get_cover_cached(
            ("coord_bundle", k, dim, lw, 50.0, "XZ"),
            lambda: build_d_minus_1_cover(coords, k, dim=dim, lw=lw, overlap_pct=50.0, variant="XZ"),
            coords,
            cover_cache,
        )
        tree = _get_tree(coords, cover_cache)
        return fit_gbm_2stage(M, target, coords, pools, seed=0, tree=tree), info

    if method_name == "Greedy-2Stage":
        tree = _get_tree(coords, cover_cache)
        return fit_greedy_2stage(M, target, coords, k, seed=0, tree=tree), info

    if method_name == "KMC-2Stage":
        tree = _get_tree(coords, cover_cache)
        return fit_kmc_2stage(M, target, coords, k, seed=0, tree=tree), info

    raise ValueError(f"Unknown method_name={method_name}")
