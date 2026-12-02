"""Real persistent homology & Discrete Morse stability via Vidit Nanda's Perseus.

Provides optional wrappers around ``perseus-tda`` (Vidit Nanda, Perseus 6.1.0)
for proved-rational (``coeff='Q'``) cubical persistence barcodes, persistence
image featurization, zero-leakage topological scenario weighting, Perseus-FPS
CFD coreset construction, and Vietoris--Rips/Flag nerve persistence, together
with exact Chebyshev-1 T-construction 0D Discrete Morse prominence (pure NumPy
with optional C++ shared-library acceleration via ``GBM_MORSE_SO``) and sparse
graph Discrete Morse extremality for irregular sensor layouts.

All base ``gbm`` functionality and CPU unit tests work without ``perseus-tda``
installed; functions that invoke ``perseus.cubical`` or ``perseus.flag``
require ``perseus-tda`` at runtime and raise a clear ``ImportError`` if absent.
"""

from __future__ import annotations

import ctypes
from itertools import product
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra, shortest_path
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import pdist, squareform

from .covers import measure_cover_overlap, split_intervals_overlap


_MORSE_LIB_CACHE: Dict[str, Optional[ctypes.CDLL]] = {}


def has_perseus() -> bool:
    """Return True if Vidit Nanda's ``perseus`` Python package is importable."""
    try:
        import perseus  # type: ignore[import-not-found]
    except ImportError:
        return False
    return hasattr(perseus, "cubical") and hasattr(perseus, "flag")


def has_perseus_magnitude() -> bool:
    """Return True if ``perseus.magnitude`` (Hepworth--Willerton homology) is available."""
    try:
        import perseus  # type: ignore[import-not-found]
    except ImportError:
        return False
    return hasattr(perseus, "magnitude")


def _require_perseus() -> Any:
    """Import ``perseus`` or raise an actionable ImportError."""
    try:
        import perseus  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "perseus-tda is required for Perseus persistent homology functions. "
            "Install it via `pip install 'gbm[tda]'` or build Vidit Nanda's Perseus "
            "from https://github.com/viditnanda/perseus."
        ) from exc
    return perseus


def _clean_barcodes(raw_barcode: Sequence[Any]) -> List[np.ndarray]:
    """Normalize Perseus barcode arrays to a list of ``(m, 2)`` float64 arrays."""
    out: List[np.ndarray] = []
    for arr in raw_barcode:
        a = np.asarray(arr, dtype=np.float64)
        if a.size == 0:
            out.append(np.empty((0, 2), dtype=np.float64))
        else:
            out.append(a.reshape(-1, 2))
    return out


def compute_cubical_persistence(
    field: np.ndarray,
    coeff: str = "Q",
    maxdim: int = -1,
    engine: str = "auto",
    superlevel: bool = False,
) -> Dict[str, Any]:
    """Compute proved cubical persistent homology via ``perseus.cubical``.

    Non-finite entries (NaN / Inf) represent absent cubical top-cells outside the
    interior barn domain.
    """
    perseus = _require_perseus()
    arr = np.asarray(field, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array for cubical persistence, got {arr.ndim}D")

    finite = np.isfinite(arr)
    if not np.any(finite):
        raise ValueError("Cubical field contains no finite cells")

    work = np.where(finite, -arr if superlevel else arr, np.nan)
    res = perseus.cubical(work, coeff=coeff, maxdim=int(maxdim), engine=engine)
    bad = list(perseus.bad_primes(res)) if hasattr(perseus, "bad_primes") else []
    cert = dict(res.get("certificate", {})) if isinstance(res.get("certificate"), dict) else {}
    return {
        "barcode": _clean_barcodes(res["barcode"]),
        "coefficients": str(res.get("coefficients", coeff)),
        "certificate": cert,
        "bad_primes": bad,
        "proof": bool(cert.get("proof", False)),
        "superlevel": bool(superlevel),
    }


def compute_flag_nerve_homology(
    edges: Sequence[Tuple[int, int, float]],
    vertex_births: Optional[Sequence[float]] = None,
    maxdim: int = 1,
    coeff: str = "Q",
) -> Dict[str, Any]:
    """Compute filtered Flag complex persistent homology via ``perseus.flag``."""
    perseus = _require_perseus()
    edge_list = [(int(u), int(v), float(w)) for u, v, w in edges]
    vb = [float(x) for x in vertex_births] if vertex_births is not None else []
    res = perseus.flag(edge_list, vertex_births=vb, maxdim=int(maxdim), coeff=coeff)
    bad = list(perseus.bad_primes(res)) if hasattr(perseus, "bad_primes") else []
    cert = dict(res.get("certificate", {})) if isinstance(res.get("certificate"), dict) else {}
    return {
        "barcode": _clean_barcodes(res["barcode"]),
        "coefficients": str(res.get("coefficients", coeff)),
        "certificate": cert,
        "bad_primes": bad,
        "proof": bool(cert.get("proof", False)),
        "n_vertices": len(vb),
        "n_edges": len(edge_list),
    }


def build_cover_nerve_filtration(
    pools: Sequence[np.ndarray],
    node_births: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[int, int, float]], np.ndarray]:
    """Construct a filtered overlap-nerve graph ``(edges, vertex_births)`` for ``pools``.

    Edge ``(u, v)`` enters at Jaccard/overlap dissimilarity
    ``1.0 - |P_u ∩ P_v| / min(|P_u|, |P_v|)`` when pools overlap.
    """
    k = len(pools)
    sets = [set(np.asarray(p, dtype=np.int64).tolist()) for p in pools]
    if node_births is None:
        vb = np.zeros(k, dtype=np.float64)
    else:
        vb = np.asarray(node_births, dtype=np.float64).reshape(k)

    edges: List[Tuple[int, int, float]] = []
    for i in range(k):
        if not sets[i]:
            continue
        for j in range(i + 1, k):
            if not sets[j]:
                continue
            inter = len(sets[i].intersection(sets[j]))
            if inter > 0:
                denom = float(min(len(sets[i]), len(sets[j])))
                w = max(float(vb[i]), float(vb[j]), 1.0 - inter / denom)
                edges.append((i, j, float(w)))
    return edges, vb


def _extract_barcode_list(
    entry: Union[Dict[str, Any], Sequence[np.ndarray]],
) -> List[np.ndarray]:
    if isinstance(entry, dict):
        return _clean_barcodes(entry["barcode"])
    return _clean_barcodes(entry)


def fit_barcode_bounds(
    barcodes: Sequence[Union[Dict[str, Any], Sequence[np.ndarray]]],
    dims: Tuple[int, ...] = (0, 1, 2),
) -> Tuple[Dict[int, Tuple[float, float]], Dict[int, float]]:
    """Fit shared ``(birth_min, birth_max)`` and ``max_pers`` on training barcodes."""
    birth_bounds: Dict[int, Tuple[float, float]] = {}
    pers_bounds: Dict[int, float] = {}
    parsed = [_extract_barcode_list(b) for b in barcodes]

    for d in dims:
        b_vals: List[np.ndarray] = []
        p_vals: List[np.ndarray] = []
        for bc in parsed:
            if d < len(bc) and bc[d].size > 0:
                arr = bc[d]
                fin = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1]) & (arr[:, 1] >= arr[:, 0])
                if np.any(fin):
                    b_vals.append(arr[fin, 0])
                    p_vals.append(arr[fin, 1] - arr[fin, 0])
        if b_vals:
            b_cat = np.concatenate(b_vals)
            p_cat = np.concatenate(p_vals)
            b_lo = float(np.min(b_cat))
            b_hi = float(np.max(b_cat))
            if b_hi <= b_lo:
                b_hi = b_lo + 1.0
            p_hi = float(np.max(p_cat))
            if p_hi <= 1e-12:
                p_hi = 1.0
            birth_bounds[d] = (b_lo, b_hi)
            pers_bounds[d] = p_hi
        else:
            birth_bounds[d] = (0.0, 1.0)
            pers_bounds[d] = 1.0
    return birth_bounds, pers_bounds


def _finite_bars(bar_arr: np.ndarray, min_pers: float = 1e-8) -> np.ndarray:
    """Extract finite persistence intervals above ``min_pers``."""
    a = np.asarray(bar_arr, dtype=np.float64)
    if a.ndim != 2 or a.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    a = a.reshape(-1, 2)
    fin = np.isfinite(a[:, 0]) & np.isfinite(a[:, 1]) & ((a[:, 1] - a[:, 0]) > float(min_pers))
    return a[fin]


def _persistence_image_from_bars(
    bars: np.ndarray,
    b_range: Tuple[float, float],
    p_max: float = 1.8,
    grid_n: int = 10,
    sigma: float = 0.22,
) -> np.ndarray:
    """Rasterize finite bars onto an L2-normalized dimensionless persistence image."""
    if len(bars) == 0:
        return np.zeros(grid_n * grid_n, dtype=np.float64)
    b = np.clip(bars[:, 0], float(b_range[0]), float(b_range[1]))
    p = np.clip(bars[:, 1] - bars[:, 0], 0.0, float(p_max))
    w = p / max(float(p_max), 1e-6)
    gx = np.linspace(float(b_range[0]), float(b_range[1]), grid_n)
    gy = np.linspace(0.05 * float(p_max), float(p_max), grid_n)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    inv2s2 = 1.0 / (2.0 * max(float(sigma), 1e-6) ** 2)
    db2 = (GX.ravel()[None, :] - b[:, None]) ** 2
    dp2 = (GY.ravel()[None, :] - p[:, None]) ** 2
    img = (w[:, None] * np.exp(-(db2 + dp2) * inv2s2)).sum(axis=0)
    norm = float(np.linalg.norm(img))
    if norm > 1e-12:
        img /= norm
    return img


def _barcode_summary_stats(bars: np.ndarray) -> Tuple[int, float, float, float]:
    """Return ``(count, total_persistence, max_persistence, entropy)`` for finite bars."""
    if len(bars) == 0:
        return 0, 0.0, 0.0, 0.0
    p = np.maximum(bars[:, 1] - bars[:, 0], 0.0)
    tot = float(p.sum())
    mx = float(p.max())
    if tot > 1e-12:
        probs = p / tot
        ent = float(-np.sum(probs * np.log(probs + 1e-15)))
    else:
        ent = 0.0
    return int(len(p)), tot, mx, ent


def _is_single_barcode_input(obj: Any) -> bool:
    return isinstance(obj, dict) or (
        isinstance(obj, (list, tuple))
        and (len(obj) == 0 or (isinstance(obj[0], np.ndarray) and obj[0].ndim == 2))
    )


def _featurize_barcode_pair(
    bc_sub: List[np.ndarray],
    bc_sup: Optional[List[np.ndarray]],
    maxdim: int,
    b_range_sub: Tuple[float, float],
    b_range_sup: Tuple[float, float],
    p_max: float,
    grid_n: int,
    sigma: float,
    min_pers: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    pis: List[np.ndarray] = []
    stats: Dict[str, float] = {}
    streams: List[Tuple[str, List[np.ndarray], Tuple[float, float]]] = [
        ("sub", bc_sub, b_range_sub),
    ]
    if bc_sup is not None:
        streams.append(("sup", bc_sup, b_range_sup))

    for tag, bc, br in streams:
        for d in range(int(maxdim) + 1):
            bars = _finite_bars(bc[d], min_pers=min_pers) if d < len(bc) else np.empty((0, 2), dtype=np.float64)
            cnt, tot, mx, ent = _barcode_summary_stats(bars)
            stats[f"{tag}_H{d}_cnt"] = int(cnt)
            stats[f"{tag}_H{d}_tot"] = tot
            stats[f"{tag}_H{d}_max"] = mx
            stats[f"{tag}_H{d}_ent"] = ent
            if d <= 1:
                pis.append(
                    _persistence_image_from_bars(
                        bars, b_range=br, p_max=p_max, grid_n=grid_n, sigma=sigma
                    )
                )
                pis.append(
                    np.array(
                        [math.log1p(cnt), tot / 100.0, mx, ent / 5.0],
                        dtype=np.float64,
                    )
                )

    vec = np.concatenate(pis).astype(np.float64) if pis else np.empty(0, dtype=np.float64)
    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-12:
        vec /= nrm
    return vec, stats


def featurize_perseus_barcodes(
    barcodes_sub: Union[
        Dict[str, Any],
        Sequence[np.ndarray],
        Sequence[Union[Dict[str, Any], Sequence[np.ndarray]]],
    ],
    barcodes_sup: Optional[
        Union[
            Dict[str, Any],
            Sequence[np.ndarray],
            Sequence[Union[Dict[str, Any], Sequence[np.ndarray]]],
        ]
    ] = None,
    maxdim: int = 1,
    b_range_sub: Tuple[float, float] = (0.0, 3.0),
    b_range_sup: Tuple[float, float] = (-4.0, 0.0),
    p_max: float = 1.8,
    grid_n: int = 10,
    sigma: float = 0.22,
    min_pers: float = 1e-8,
) -> np.ndarray:
    """Convert sublevel (and optional superlevel) Perseus barcodes into unit-L2 vectors."""
    is_single = _is_single_barcode_input(barcodes_sub)
    if is_single:
        sub_seq: List[Union[Dict[str, Any], Sequence[np.ndarray]]] = [barcodes_sub]  # type: ignore[list-item]
        sup_seq: Optional[List[Optional[Union[Dict[str, Any], Sequence[np.ndarray]]]]] = (
            [barcodes_sup] if barcodes_sup is not None else None  # type: ignore[list-item]
        )
    else:
        sub_seq = list(barcodes_sub)  # type: ignore[arg-type]
        if barcodes_sup is not None:
            sup_seq = list(barcodes_sup)  # type: ignore[arg-type]
            if len(sup_seq) != len(sub_seq):
                raise ValueError(
                    f"barcodes_sup length {len(sup_seq)} does not match barcodes_sub length {len(sub_seq)}"
                )
        else:
            sup_seq = None

    if not sub_seq:
        raise ValueError("Cannot featurize an empty sequence of barcodes")

    vecs = []
    for i, item in enumerate(sub_seq):
        bc_sub = _extract_barcode_list(item)
        bc_sup = (
            _extract_barcode_list(sup_seq[i])  # type: ignore[arg-type]
            if (sup_seq is not None and sup_seq[i] is not None)
            else None
        )
        vec, _ = _featurize_barcode_pair(
            bc_sub,
            bc_sup,
            maxdim=maxdim,
            b_range_sub=b_range_sub,
            b_range_sup=b_range_sup,
            p_max=p_max,
            grid_n=grid_n,
            sigma=sigma,
            min_pers=min_pers,
        )
        vecs.append(vec)
    feats = np.vstack(vecs)
    return feats[0] if is_single else feats


def _mean_normalize_field(field: np.ndarray) -> np.ndarray:
    """Scale finite voxels by mean concentration ``M_s = C_s / mu_s`` with NaN exterior."""
    arr = np.asarray(field, dtype=np.float64)
    fin = np.isfinite(arr)
    if not np.any(fin):
        raise ValueError("Field contains no finite values")
    mu = max(float(np.mean(arr[fin])), 1e-30)
    return np.where(fin, arr / mu, np.nan)


def featurize_cubical_field(
    field: np.ndarray,
    maxdim: int = 2,
    coeff: str = "Q",
    mean_normalize: bool = True,
) -> Dict[str, Any]:
    """Compute proved sublevel & superlevel Perseus cubical persistence features on a grid."""
    work = _mean_normalize_field(field) if mean_normalize else np.where(np.isfinite(field), np.asarray(field, dtype=np.float64), np.nan)
    t0 = time.perf_counter()
    res_sub = compute_cubical_persistence(work, coeff=coeff, maxdim=maxdim, superlevel=False)
    res_sup = compute_cubical_persistence(work, coeff=coeff, maxdim=maxdim, superlevel=True)
    dt = time.perf_counter() - t0
    vec, stats = _featurize_barcode_pair(
        res_sub["barcode"],
        res_sup["barcode"],
        maxdim=maxdim,
        b_range_sub=(0.0, 3.0),
        b_range_sup=(-4.0, 0.0),
        p_max=1.8,
        grid_n=10,
        sigma=0.22,
        min_pers=1e-8,
    )
    return {
        "vec": vec,
        "stats": stats,
        "elapsed_s": float(dt),
        "n_bad_primes": int(len(res_sub["bad_primes"]) + len(res_sup["bad_primes"])),
        "proof": bool(res_sub["proof"] and res_sup["proof"]),
        "barcode_sub": res_sub["barcode"],
        "barcode_sup": res_sup["barcode"],
    }


def compute_topological_scenario_weights(
    inputs: Union[
        np.ndarray,
        Sequence[Union[np.ndarray, Dict[str, Any], Sequence[np.ndarray], Tuple[Any, Any]]],
    ],
    gamma: float = 1.0,
    coeff: str = "Q",
    maxdim: int = 1,
    normalize: bool = True,
) -> np.ndarray:
    """Compute leak-free training scenario weights via inverse Gaussian KDE in Perseus PI space.

    Accepts ``(S, D)`` precomputed PI vectors, a sequence of barcode dicts/lists (or
    ``(sub, sup)`` pairs), or 2D/3D spatial fields (mean-normalized before calling
    ``perseus.cubical``). Returns uniform weights when ``gamma == 0.0``.
    """
    arr_chk = np.asarray(inputs, dtype=object) if not isinstance(inputs, np.ndarray) else inputs
    n_scen = len(inputs)
    if n_scen == 0:
        raise ValueError("Cannot compute topological weights for 0 scenarios")
    if float(gamma) == 0.0 or n_scen == 1:
        return np.ones(n_scen, dtype=np.float64)

    if isinstance(inputs, np.ndarray) and inputs.ndim == 2 and np.issubdtype(inputs.dtype, np.number):
        V = np.asarray(inputs, dtype=np.float64)
    else:
        rows: List[np.ndarray] = []
        for item in inputs:
            if isinstance(item, tuple) and len(item) == 2 and _is_single_barcode_input(item[0]):
                rows.append(featurize_perseus_barcodes(item[0], item[1], maxdim=maxdim))
            elif _is_single_barcode_input(item):
                rows.append(featurize_perseus_barcodes(item, None, maxdim=maxdim))
            else:
                rows.append(featurize_cubical_field(np.asarray(item, dtype=np.float64), maxdim=maxdim, coeff=coeff)["vec"])
        V = np.vstack(rows)

    diff = V[:, None, :] - V[None, :, :]
    D = np.linalg.norm(diff, axis=2)
    tri_u = D[np.triu_indices(n_scen, k=1)]
    sig = max(float(np.median(tri_u)) if tri_u.size > 0 else 1.0, 1e-6)
    rho = np.exp(-0.5 * (D / sig) ** 2).sum(axis=1)
    weights = np.power(np.maximum(rho, 1e-12), -float(gamma))
    if normalize:
        weights = weights * (float(n_scen) / max(float(np.sum(weights)), 1e-12))
    return weights.astype(np.float64)


def select_perseus_coreset(
    vectors: np.ndarray,
    m: int,
    weights: Optional[np.ndarray] = None,
    standardize: bool = False,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select a deterministic medoid-anchored Perseus-FPS coreset of ``m`` scenarios.

    Returns ``(selected_idx, coreset_weights)`` where each coreset representative
    aggregates the scenario weights in its Voronoi cell, normalized to mean 1.0.
    """
    del seed  # Medoid-anchored farthest-point traversal is deterministic.
    X = np.asarray(vectors, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got {X.ndim}D")
    n = X.shape[0]
    if n == 0:
        raise ValueError("Cannot select coreset from 0 scenarios")
    m_eff = int(m)
    if m_eff < 1:
        raise ValueError(f"Coreset budget m must be >= 1, got {m}")

    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(n)
        w = np.maximum(w, 0.0)
        if float(np.sum(w)) <= 0.0:
            w = np.ones(n, dtype=np.float64)

    if m_eff >= n:
        cw = w / float(np.mean(w))
        return np.arange(n, dtype=np.int64), cw.astype(np.float64)

    if standardize:
        mu = np.mean(X, axis=0)
        sd = np.std(X, axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        Z = (X - mu) / sd
    else:
        Z = X

    D = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
    medoid = int(np.argmin(D.sum(axis=1)))
    chosen: List[int] = [medoid]
    min_d = D[medoid].copy()
    min_d[medoid] = -1.0

    for _ in range(1, m_eff):
        nxt = int(np.argmax(min_d))
        chosen.append(nxt)
        min_d = np.minimum(min_d, D[nxt])
        for idx in chosen:
            min_d[idx] = -1.0

    selected_idx = np.asarray(chosen, dtype=np.int64)
    assign = np.argmin(D[:, selected_idx], axis=1)
    cw = np.zeros(m_eff, dtype=np.float64)
    for i in range(n):
        cw[int(assign[i])] += float(w[i])
    cw = np.maximum(cw, 1e-12)
    cw = cw / float(np.mean(cw))
    return selected_idx, cw.astype(np.float64)


def _load_morse_so(lib_path: Optional[Union[str, Path]] = None) -> Optional[ctypes.CDLL]:
    """Load optional compiled C++ Chebyshev-1 H0 library if path or ``GBM_MORSE_SO`` exists."""
    cand = str(lib_path) if lib_path is not None else os.environ.get("GBM_MORSE_SO", "").strip()
    if not cand:
        return None
    if cand in _MORSE_LIB_CACHE:
        return _MORSE_LIB_CACHE[cand]
    path = Path(cand)
    if not path.is_file():
        _MORSE_LIB_CACHE[cand] = None
        return None
    lib = ctypes.CDLL(str(path))
    lib.compute_cubical_h0_prominence.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]
    lib.compute_cubical_h0_prominence.restype = ctypes.c_int
    _MORSE_LIB_CACHE[cand] = lib
    return lib


def _dsu_h0_prominence(
    vals_1d: np.ndarray,
    finite_mask_1d: np.ndarray,
    neighbor_fn: Any,
    sign: int = 1,
    essential_mode: str = "inf",
    aggregation: str = "creator",
) -> Tuple[np.ndarray, np.ndarray]:
    """Run simultaneous level-set Elder-rule 0D persistence prominence over adjacency.

    Processes all vertices sharing the same filtration level ``h`` simultaneously so
    multi-way saddles and equal-height plateaus yield reflection-invariant basin
    prominences and identical finite bars.

    ``aggregation="creator"`` assigns each finite death prominence ``h - birth[r]``
    to the critical creator vertex ``comp_creator[r]``. ``aggregation="basin"``
    accumulates depth ``h - g[x]`` across every vertex inside dying island ``r``,
    matching hierarchical Discrete Morse basin prominence.
    """
    n = vals_1d.size
    order = np.flatnonzero(finite_mask_1d)
    if order.size == 0:
        raise ValueError("Field contains no finite vertices/cells")
    if aggregation not in ("creator", "basin"):
        raise ValueError(f"aggregation must be 'creator' or 'basin', got {aggregation!r}")

    g = np.empty(n, dtype=np.float64)
    g[:] = np.nan
    g[order] = float(sign) * vals_1d[order]

    # Sort ascending by filtration height, tie-break deterministically by flat index
    sort_idx = np.argsort(g[order], kind="mergesort")
    sorted_nodes = order[sort_idx].tolist()

    g_list = g.tolist()
    parent = [-1] * n
    comp_size = [0] * n
    comp_creator = [-1] * n
    comp_birth = [0.0] * n
    track_members = aggregation == "basin"
    comp_members: Optional[List[List[int]]] = ([[i] for i in range(n)] if track_members else None)
    prom = np.zeros(n, dtype=np.float64)
    bars: List[Tuple[float, float]] = []

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _kill_and_union_cluster(cluster_roots: List[int], h: float) -> None:
        if len(cluster_roots) <= 1:
            return
        r0 = min(cluster_roots, key=lambda r: (comp_birth[r], comp_creator[r]))
        surv_birth = comp_birth[r0]
        surv_creator = comp_creator[r0]
        cur_root = r0
        for r in cluster_roots:
            if r == r0:
                continue
            death = h - comp_birth[r]
            if death > 0.0:
                bars.append((comp_birth[r], h))
                if track_members and comp_members is not None:
                    for mx in comp_members[r]:
                        p_mx = h - g_list[mx]
                        if p_mx > 0.0:
                            prom[mx] += p_mx
                else:
                    prom[comp_creator[r]] = death
            if comp_size[cur_root] < comp_size[r]:
                if track_members and comp_members is not None:
                    comp_members[r].extend(comp_members[cur_root])
                    comp_members[cur_root] = []
                parent[cur_root] = r
                comp_size[r] += comp_size[cur_root]
                cur_root = r
            else:
                if track_members and comp_members is not None:
                    comp_members[cur_root].extend(comp_members[r])
                    comp_members[r] = []
                parent[r] = cur_root
                comp_size[cur_root] += comp_size[r]
            comp_birth[cur_root] = surv_birth
            comp_creator[cur_root] = surv_creator

    m_nodes = len(sorted_nodes)
    pos = 0
    while pos < m_nodes:
        h = g_list[sorted_nodes[pos]]
        end = pos + 1
        while end < m_nodes and g_list[sorted_nodes[end]] == h:
            end += 1

        if end - pos == 1:
            u = sorted_nodes[pos]
            parent[u] = u
            comp_size[u] = 1
            comp_creator[u] = u
            comp_birth[u] = h

            roots: List[int] = [u]
            seen_roots: set[int] = {u}
            for v in neighbor_fn(u):
                if parent[v] != -1:
                    rv = find(v)
                    if rv not in seen_roots:
                        seen_roots.add(rv)
                        roots.append(rv)
            _kill_and_union_cluster(roots, h)
        else:
            batch = sorted_nodes[pos:end]
            for u in batch:
                parent[u] = u
                comp_size[u] = 1
                comp_creator[u] = u
                comp_birth[u] = h

            aux_p: Dict[int, int] = {u: u for u in batch}

            def aux_find(x: int) -> int:
                while aux_p[x] != x:
                    aux_p[x] = aux_p[aux_p[x]]
                    x = aux_p[x]
                return x

            for u in batch:
                for v in neighbor_fn(u):
                    if parent[v] != -1:
                        rv = find(v)
                        if rv not in aux_p:
                            aux_p[rv] = rv
                        au = aux_find(u)
                        av = aux_find(rv)
                        if au != av:
                            aux_p[av] = au

            clusters: Dict[int, List[int]] = {}
            for node in aux_p:
                cid = aux_find(node)
                clusters.setdefault(cid, []).append(node)
            for cluster_roots in clusters.values():
                _kill_and_union_cluster(cluster_roots, h)

        pos = end

    span = float(g_list[sorted_nodes[-1]] - g_list[sorted_nodes[0]])
    ess_val = np.inf if essential_mode == "inf" else span
    for u in sorted_nodes:
        if parent[u] == u:
            c = comp_creator[u]
            bars.append((comp_birth[u], np.inf))
            if aggregation == "creator":
                prom[c] = ess_val

    prom[~finite_mask_1d] = np.nan
    bars_arr = (
        np.array(sorted(bars), dtype=np.float64)
        if bars
        else np.empty((0, 2), dtype=np.float64)
    )
    return prom, bars_arr


def _cubical_neighbors_fn(shape: Tuple[int, ...]) -> Any:
    """Build Chebyshev-1 neighbor generator for arbitrary ``shape``."""
    ndim = len(shape)
    strides = [1] * ndim
    for ax in range(ndim - 2, -1, -1):
        strides[ax] = strides[ax + 1] * shape[ax + 1]

    deltas = [d for d in product((-1, 0, 1), repeat=ndim) if any(x != 0 for x in d)]
    if ndim == 1:
        n0 = shape[0]

        def nbr1(u: int) -> List[int]:
            out: List[int] = []
            if u > 0:
                out.append(u - 1)
            if u + 1 < n0:
                out.append(u + 1)
            return out

        return nbr1

    if ndim == 2:
        rows, cols = shape

        def nbr2(u: int) -> List[int]:
            r, c = divmod(u, cols)
            out: List[int] = []
            for dr, dc in deltas:
                nr = r + dr
                nc = c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    out.append(nr * cols + nc)
            return out

        return nbr2

    if ndim == 3:
        d0, d1, d2 = shape
        s0 = d1 * d2

        def nbr3(u: int) -> List[int]:
            i = u // s0
            rem = u - i * s0
            j = rem // d2
            k = rem - j * d2
            out: List[int] = []
            for di, dj, dk in deltas:
                ni, nj, nk = i + di, j + dj, k + dk
                if 0 <= ni < d0 and 0 <= nj < d1 and 0 <= nk < d2:
                    out.append(ni * s0 + nj * d2 + nk)
            return out

        return nbr3

    def nbr_gen(u: int) -> List[int]:
        coords = []
        rem = u
        for ax in range(ndim):
            coords.append(rem // strides[ax])
            rem %= strides[ax]
        out: List[int] = []
        for d in deltas:
            ok = True
            v = 0
            for ax in range(ndim):
                nc = coords[ax] + d[ax]
                if nc < 0 or nc >= shape[ax]:
                    ok = False
                    break
                v += nc * strides[ax]
            if ok:
                out.append(v)
        return out

    return nbr_gen


def compute_cubical_morse_prominence(
    field: np.ndarray,
    sign: int = 1,
    lib_path: Optional[Union[str, Path]] = None,
    essential_mode: str = "inf",
    aggregation: str = "creator",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Chebyshev-1 V-construction 0D Discrete Morse prominence & bars.

    Parameters
    ----------
    field:
        1D, 2D, or 3D scalar field of top-cell values (NaN/Inf mark exterior cells).
    sign:
        ``+1`` tracks sublevel minima prominence; ``-1`` tracks superlevel maxima prominence.
    lib_path:
        Optional path to compiled C++ ``libmorse_h0.so`` (used when ``aggregation='basin'``
        and ``field.ndim in (1, 2, 3)``; falls back to pure NumPy Chebyshev-1 DSU otherwise).
    essential_mode:
        ``"inf"`` assigns ``np.inf`` prominence to surviving global component extrema
        (when ``aggregation='creator'``) and appends essential intervals to ``bars``;
        ``"span"`` caps creator essential prominence at ``max(g) - min(g)``.
    aggregation:
        ``"creator"`` assigns finite persistence to each critical creator cell;
        ``"basin"`` accumulates saddle prominence ``h - g[x]`` across every cell in
        dying islands (hierarchical Discrete Morse basin prominence).
    """
    if sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, got {sign}")
    if essential_mode not in ("inf", "span"):
        raise ValueError(f"essential_mode must be 'inf' or 'span', got {essential_mode!r}")
    if aggregation not in ("creator", "basin"):
        raise ValueError(f"aggregation must be 'creator' or 'basin', got {aggregation!r}")

    arr = np.ascontiguousarray(field, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"Expected >=1D array, got {arr.ndim}D")

    flat = arr.ravel()
    fin_mask = np.isfinite(flat)
    if not np.any(fin_mask):
        raise ValueError("Field contains no finite values")

    lib = _load_morse_so(lib_path=lib_path)
    if lib is not None and arr.ndim in (1, 2, 3) and aggregation == "basin":
        arr_raw = np.ascontiguousarray(np.where(fin_mask, flat, np.nan), dtype=np.float64)
        dims_arr = np.array(arr.shape, dtype=np.int32)
        out_prom = np.zeros(flat.size, dtype=np.float64)
        max_bars = 2 * int(np.sum(fin_mask)) + 8
        out_b = np.empty(max_bars, dtype=np.float64)
        out_d = np.empty(max_bars, dtype=np.float64)
        nb = int(
            lib.compute_cubical_h0_prominence(
                arr_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(arr.ndim),
                dims_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.c_int(sign),
                out_prom.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(max_bars),
            )
        )
        if nb >= 0:
            bar_rows = [[float(out_b[i]), float(out_d[i])] for i in range(nb)] if nb > 0 else []
            bars = np.array(sorted(bar_rows), dtype=np.float64) if bar_rows else np.empty((0, 2), dtype=np.float64)
            out_prom[~fin_mask] = np.nan
            return out_prom.reshape(arr.shape), bars

    prom_1d, bars = _dsu_h0_prominence(
        flat,
        fin_mask,
        _cubical_neighbors_fn(arr.shape),
        sign=sign,
        essential_mode=essential_mode,
        aggregation=aggregation,
    )
    return prom_1d.reshape(arr.shape), bars


def _normalize_extremality(raw: np.ndarray, mode: str = "p99_clip") -> np.ndarray:
    """Normalize nonnegative cell extremality scores."""
    out = np.zeros_like(raw, dtype=np.float64)
    fin = np.isfinite(raw)
    if not np.any(fin):
        return out
    if mode == "p99_clip":
        scale = max(float(np.percentile(raw[fin], 99)), 1e-8)
        out[fin] = np.clip(np.maximum(raw[fin], 0.0) / scale, 0.0, 2.0)
        return out
    pos = fin & (raw > 0.0)
    if not np.any(pos):
        return out
    if mode == "positive_rank":
        vals = raw[pos]
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty_like(vals)
        n_pos = vals.size
        # Average rank for exact ties so tied extrema share identical score
        i = 0
        while i < n_pos:
            j = i + 1
            while j < n_pos and vals[order[j]] == vals[order[i]]:
                j += 1
            avg_rank = 0.5 * ((i + 1) + j) / float(n_pos)
            ranks[order[i:j]] = avg_rank
            i = j
        out[pos] = ranks
        return out
    if mode == "minmax":
        mx = float(np.max(raw[pos]))
        out[pos] = np.clip(raw[pos] / max(mx, 1e-12), 0.0, 1.0)
        return out
    raise ValueError(f"Unknown extremality normalization mode: {mode!r}")


def compute_cubical_morse_extremality(
    fields: Union[np.ndarray, Sequence[np.ndarray]],
    dims: Optional[Tuple[int, ...]] = None,
    grid_idx: Optional[np.ndarray] = None,
    normalize: str = "p99_clip",
    mean_normalize: bool = True,
    lib_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Compute spatial hierarchical Discrete Morse extremality ``tau[q]`` on 2D/3D grids.

    Uses only training scenarios: mean-normalizes each scenario (when ``mean_normalize=True``),
    computes Chebyshev-1 hierarchical H0 basin prominence of local maxima (``sign=-1``) and
    local minima (``sign=+1``), averages across scenarios, and normalizes with ``normalize``.
    """
    arr_in = np.asarray(fields, dtype=np.float64)
    n_scen = arr_in.shape[0]
    if n_scen == 0:
        raise ValueError("Need at least 1 training scenario for Morse extremality")

    if grid_idx is not None:
        if dims is None:
            raise ValueError("dims must be specified when grid_idx is provided")
        g_idx = np.asarray(grid_idx, dtype=np.int64).ravel()
        n_pts = g_idx.size
        total_grid = int(np.prod(dims))
    else:
        if arr_in.ndim == 2:
            if dims is None or int(np.prod(dims)) != arr_in.shape[1]:
                raise ValueError("For 2D fields without grid_idx, dims must multiply to fields.shape[1]")
            n_pts = arr_in.shape[1]
            g_idx = np.arange(n_pts, dtype=np.int64)
            total_grid = n_pts
        else:
            dims = arr_in.shape[1:]
            n_pts = int(np.prod(dims))
            g_idx = np.arange(n_pts, dtype=np.int64)
            total_grid = n_pts

    accum = np.zeros(n_pts, dtype=np.float64)
    buf = np.empty(total_grid, dtype=np.float64)

    for s in range(n_scen):
        buf[:] = np.nan
        vec = arr_in[s].ravel()
        fin = np.isfinite(vec)
        if not np.any(fin):
            continue
        vals_fin = vec[fin]
        if mean_normalize:
            mu_s = max(float(np.mean(vals_fin)), 1e-30)
            vec_use = vec / mu_s
        else:
            vec_use = vec
        buf[g_idx] = vec_use
        grid = buf.reshape(dims)
        p_max, _ = compute_cubical_morse_prominence(
            grid, sign=-1, lib_path=lib_path, essential_mode="span", aggregation="basin"
        )
        p_min, _ = compute_cubical_morse_prominence(
            grid, sign=1, lib_path=lib_path, essential_mode="span", aggregation="basin"
        )
        comb = np.nan_to_num(p_max.ravel()[g_idx], nan=0.0) + np.nan_to_num(
            p_min.ravel()[g_idx], nan=0.0
        )
        accum += comb

    raw = accum / float(n_scen)
    return _normalize_extremality(raw, mode=normalize)


def _build_connected_knn_adj(coords: np.ndarray, k_nn: int = 6) -> List[List[int]]:
    """Build symmetric k-NN adjacency list augmented with MST edges if disconnected."""
    n = coords.shape[0]
    if n == 0:
        return []
    k_eff = min(max(int(k_nn), 1), max(n - 1, 1))
    diff = coords[:, None, :] - coords[None, :, :]
    d2 = np.sum(diff * diff, axis=2)

    adj_sets: List[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        row = d2[i].copy()
        row[i] = np.inf
        nbrs = np.argsort(row, kind="mergesort")[:k_eff]
        for j in nbrs.tolist():
            if np.isfinite(row[j]):
                adj_sets[i].add(j)
                adj_sets[j].add(i)

    # Ensure single connected component via Prim-like bridge edges across components
    visited = [False] * n
    comps: List[List[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj_sets[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        comps.append(comp)

    if len(comps) > 1:
        base = list(comps[0])
        for comp in comps[1:]:
            sub_d2 = d2[np.ix_(base, comp)]
            bi, ci = np.unravel_index(int(np.argmin(sub_d2)), sub_d2.shape)
            u, v = base[int(bi)], comp[int(ci)]
            adj_sets[u].add(v)
            adj_sets[v].add(u)
            base.extend(comp)

    return [sorted(s) for s in adj_sets]


def compute_graph_morse_extremality(
    coords: np.ndarray,
    C_train: np.ndarray,
    k_nn: int = 6,
    normalize: str = "p99_clip",
    mean_normalize: bool = True,
) -> np.ndarray:
    """Compute hierarchical 0D Graph-Morse extremality ``tau[q]`` for sparse sensor layouts."""
    pts = np.asarray(coords, dtype=np.float64)
    vals = np.asarray(C_train, dtype=np.float64)
    if vals.ndim != 2 or pts.ndim != 2 or pts.shape[0] != vals.shape[1]:
        raise ValueError(
            f"Incompatible shapes coords={pts.shape} and C_train={vals.shape}"
        )

    n_scen, n_pts = vals.shape
    if n_scen == 0 or n_pts == 0:
        raise ValueError("Need non-empty coords and C_train")

    adj = _build_connected_knn_adj(pts, k_nn=k_nn)

    def nbr_fn(u: int) -> List[int]:
        return adj[u]

    accum = np.zeros(n_pts, dtype=np.float64)
    for s in range(n_scen):
        row = vals[s]
        fin = np.isfinite(row)
        if not np.any(fin):
            continue
        if mean_normalize:
            mu_s = max(float(np.mean(row[fin])), 1e-30)
            row_use = row / mu_s
        else:
            row_use = row
        p_max, _ = _dsu_h0_prominence(
            row_use, fin, nbr_fn, sign=-1, essential_mode="span", aggregation="basin"
        )
        p_min, _ = _dsu_h0_prominence(
            row_use, fin, nbr_fn, sign=1, essential_mode="span", aggregation="basin"
        )
        comb = np.nan_to_num(p_max, nan=0.0) + np.nan_to_num(p_min, nan=0.0)
        accum += comb

    raw = accum / float(n_scen)
    return _normalize_extremality(raw, mode=normalize)


def build_intrinsic_geodesic_mapper_cover(
    adj: csr_matrix,
    k: int,
    overlap_pct: float = 50.0,
    seed: int = 0,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Build a graph-connected Intrinsic Geodesic Mapper cover and summarize its nerve."""
    n = adj.shape[0]
    n_cc_dom, _ = connected_components(adj, directed=False)

    if n >= 12 and n_cc_dom == 1:
        deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.float64)
        inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
        P_sym = diags(inv_sqrt) @ adj.astype(np.float64) @ diags(inv_sqrt)
        try:
            vals, vecs = eigsh(P_sym, k=3, which="LA", tol=1e-4, maxiter=2000)
            ord_e = np.argsort(vals)[::-1]
            lens_raw = vecs[:, ord_e[1:3]]
        except Exception:
            rng = np.random.default_rng(seed)
            lm0 = int(rng.integers(n))
            d0 = np.where(np.isfinite(d := dijkstra(adj, directed=False, indices=lm0, unweighted=False)), d, 0.0)
            lm1 = int(np.argmax(d0))
            d1 = np.where(np.isfinite(d_ := dijkstra(adj, directed=False, indices=lm1, unweighted=False)), d_, 0.0)
            lens_raw = np.column_stack([d0, d1])
    else:
        d0 = dijkstra(adj, directed=False, indices=0, unweighted=False)
        d0_f = np.where(np.isfinite(d0), d0, 0.0)
        l1 = int(np.argmax(d0_f))
        d1 = dijkstra(adj, directed=False, indices=l1, unweighted=False)
        d1_f = np.where(np.isfinite(d1), d1, 0.0)
        lens_raw = np.column_stack([d0_f, d1_f])

    def _qrank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=np.float64)
        r[order] = np.linspace(0.0, 1.0, len(v))
        return r

    lens = np.column_stack([_qrank(lens_raw[:, 0]), _qrank(lens_raw[:, 1])])
    if k <= 5:
        m1, m2 = (2, 3)
    elif k <= 10:
        m1, m2 = (3, 4)
    else:
        m1, m2 = (4, 5)
    i1 = split_intervals_overlap(0.0, 1.0, m1, overlap_pct)
    i2 = split_intervals_overlap(0.0, 1.0, m2, overlap_pct)

    raw_nodes: List[np.ndarray] = []
    for a_lo, a_hi in i1:
        ma = (lens[:, 0] >= a_lo - 1e-6) & (lens[:, 0] <= a_hi + 1e-6)
        for b_lo, b_hi in i2:
            f_idx = np.where(ma & (lens[:, 1] >= b_lo - 1e-6) & (lens[:, 1] <= b_hi + 1e-6))[0]
            if len(f_idx) == 0:
                continue
            sub_adj = adj[f_idx][:, f_idx]
            n_sub_cc, sub_lbl = connected_components(sub_adj, directed=False)
            for c_id in range(n_sub_cc):
                comp_idx = f_idx[sub_lbl == c_id]
                if len(comp_idx) > 0:
                    raw_nodes.append(comp_idx.astype(np.int32))

    pools = [np.unique(p) for p in raw_nodes]
    while len(pools) < k:
        sizes = [len(p) for p in pools]
        i_max = int(np.argmax(sizes))
        big = pools.pop(i_max)
        if len(big) <= 1:
            pools.append(big)
            break
        sub_l = lens[big]
        ax = 0 if np.var(sub_l[:, 0]) >= np.var(sub_l[:, 1]) else 1
        med = float(np.median(sub_l[:, ax]))
        pad = 0.08 * max(float(sub_l[:, ax].max() - sub_l[:, ax].min()), 1e-6)
        p_a = big[sub_l[:, ax] <= med + pad]
        p_b = big[sub_l[:, ax] >= med - pad]
        if len(p_a) == 0 or len(p_b) == 0:
            half = len(big) // 2
            p_a, p_b = big[:half], big[half:]
        pools.append(np.unique(p_a))
        pools.append(np.unique(p_b))

    while len(pools) > k:
        sizes = [len(p) for p in pools]
        i_min = int(np.argmin(sizes))
        p_min = pools[i_min]
        set_min = set(p_min.tolist())
        best_j = -1
        best_score = (-1, float("inf"))
        c_min = lens[p_min].mean(axis=0)
        for j, pj in enumerate(pools):
            if j == i_min:
                continue
            ov = len(set_min.intersection(pj.tolist()))
            has_edge = ov > 0 or bool(adj[p_min][:, pj].nnz > 0)
            c_j = lens[pj].mean(axis=0)
            ld = float(np.linalg.norm(c_min - c_j))
            key = (2 if ov > 0 else (1 if has_edge else 0), -ld - 1e-6 * len(pj))
            if key[0] > best_score[0] or (key[0] == best_score[0] and key[1] > best_score[1]):
                best_score = key
                best_j = j
        merged = np.unique(np.concatenate([pools[best_j], p_min]))
        hi, lo = max(i_min, best_j), min(i_min, best_j)
        pools.pop(hi)
        pools.pop(lo)
        pools.append(merged.astype(np.int32))

    m_pools = len(pools)
    sets = [set(p.tolist()) for p in pools]
    flag_edges: List[Tuple[int, int, float]] = []
    disconnected_pools = 0
    for r in range(m_pools):
        n_cc_r, _ = connected_components(adj[pools[r]][:, pools[r]], directed=False)
        if n_cc_r > 1:
            disconnected_pools += 1
        for s in range(r + 1, m_pools):
            inter = len(sets[r].intersection(sets[s]))
            if inter > 0:
                union = len(sets[r].union(sets[s]))
                jac = inter / max(union, 1)
                flag_edges.append((r, s, float(1.0 - jac)))

    nerve_b0 = m_pools
    nerve_b1 = 0
    nerve_proof = False
    nerve_bad_primes = 0
    if flag_edges:
        if has_perseus():
            res_n = compute_flag_nerve_homology(flag_edges, vertex_births=[0.0] * m_pools, maxdim=2, coeff="Q")
            nerve_b0 = int(sum(1 for iv in res_n["barcode"][0] if not np.isfinite(iv[1])))
            if len(res_n["barcode"]) > 1:
                nerve_b1 = int(sum(1 for iv in res_n["barcode"][1] if not np.isfinite(iv[1])))
            nerve_proof = bool(res_n["proof"])
            nerve_bad_primes = len(res_n["bad_primes"])
        else:
            rr = [e[0] for e in flag_edges] + [e[1] for e in flag_edges]
            cc = [e[1] for e in flag_edges] + [e[0] for e in flag_edges]
            g_nerve = csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(m_pools, m_pools))
            nerve_b0, _ = connected_components(g_nerve, directed=False)

    ov_stats = measure_cover_overlap(pools, n)
    info: Dict[str, Any] = {
        "n_pools": m_pools,
        "n_nerve_edges": len(flag_edges),
        "nerve_betti0": int(nerve_b0),
        "nerve_betti1": int(nerve_b1),
        "nerve_proof": bool(nerve_proof),
        "nerve_bad_primes": int(nerve_bad_primes),
        "disconnected_pools": int(disconnected_pools),
        "frac_multi_pool": float(ov_stats["frac_multi_pool"]),
    }
    return pools, info


def normalize_unit_coords(coords: np.ndarray) -> np.ndarray:
    """Axis-normalise finite ``(N, d)`` spatial coordinates onto ``[0, 1]^d`` in ``float64``."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D coordinate array, got shape {arr.shape}")
    lo = np.min(arr, axis=0)
    span = np.maximum(np.max(arr, axis=0) - lo, 1e-6)
    return (arr - lo[None, :]) / span[None, :]


def auto_magnitude_scale(
    norm_coords: np.ndarray,
    k: int,
    t_mult: float = 1.0,
    max_sample: int = 600,
) -> float:
    """Compute characteristic Euclidean Magnitude scale ``t`` on ``[0, 1]^d`` coordinates.

    Uses ``t = t_mult * 2 / max(med_d / k^(1/d), 1e-3)`` where ``med_d`` is the median
    pairwise distance across a deterministic subsample of up to ``max_sample`` points.
    """
    if float(t_mult) <= 0.0:
        raise ValueError(f"t_mult must be > 0, got {t_mult}")
    pts = np.asarray(norm_coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] == 0:
        raise ValueError(f"Expected 2D norm_coords array, got shape {pts.shape}")
    n = pts.shape[0]
    if n < 2:
        med_d = 1.0
    else:
        n_sub = min(n, max(2, int(max_sample)))
        sub_idx = np.linspace(0, n - 1, n_sub, dtype=np.int64)
        med_d = float(np.median(pdist(pts[sub_idx])))
    d_eff = max(int(k), 1) ** (1.0 / float(pts.shape[1]))
    return float(t_mult) * 2.0 / max(med_d / d_eff, 1e-3)


def compute_metric_magnitude(
    points: np.ndarray,
    t_scale: Optional[float] = None,
    diag_eps: float = 1e-9,
    return_weights: bool = False,
) -> Union[float, Tuple[float, np.ndarray]]:
    """Compute Leinster metric-space Magnitude ``Mag_t(Q) = 1^T (Z(t) + eps I)^{-1} 1``.

    By Meckes (2013), ``Z(t)_{ij} = exp(-t ||q_i - q_j||_2)`` is strictly positive definite
    on finite subsets of Euclidean space for all ``t > 0``. Adding ``diag_eps > 0`` bounds
    condition numbers uniformly on nearly coincident discrete grids.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"Expected 2D point array, got shape {pts.shape}")
    k = pts.shape[0]
    eps = float(diag_eps)
    if eps <= 0.0:
        raise ValueError(f"diag_eps must be > 0, got {diag_eps}")
    if k == 0:
        empty = np.empty(0, dtype=np.float64)
        return (0.0, empty) if return_weights else 0.0
    if k == 1:
        val = 1.0 / (1.0 + eps)
        w1 = np.array([val], dtype=np.float64)
        return (float(val), w1) if return_weights else float(val)

    dists = squareform(pdist(pts))
    if t_scale is None:
        med_d = float(np.median(dists[np.triu_indices(k, 1)]))
        t_eff = 2.0 / max(med_d, 1e-3)
    else:
        t_eff = float(t_scale)
        if t_eff <= 0.0:
            raise ValueError(f"t_scale must be > 0, got {t_scale}")

    z_mat = np.exp(-t_eff * dists)
    z_mat[np.diag_indices(k)] += eps
    weights = np.linalg.solve(z_mat, np.ones(k, dtype=np.float64))
    mag = float(np.sum(weights))
    return (mag, weights) if return_weights else mag


def compute_magnitude_homology(
    points: np.ndarray,
    threshold: Optional[float] = None,
    lmax: int = 3,
    normalize: bool = True,
) -> Dict[str, Any]:
    """Compute integral graph Magnitude Homology ``MH_{k,l}(G_tau; Z)`` via ``perseus.magnitude``.

    Constructs the unweighted proximity graph ``G_tau`` connecting pairs ``(i, j)`` whose
    (optionally unit-normalised) Euclidean distance satisfies ``||q_i - q_j||_2 <= tau``,
    invokes Vidit Nanda's ``perseus.magnitude`` (Hepworth--Willerton homology over ``Z``),
    and verifies the exact integer Hepworth--Willerton graded Euler-characteristic identity
    ``sum_k (-1)^k rank(MH_{k,l}) == [q^l] 1^T Z_G(q)^{-1} 1`` through length ``lmax``.
    """
    perseus = _require_perseus()
    if not hasattr(perseus, "magnitude"):
        raise ImportError(
            "perseus.magnitude is unavailable in the installed perseus-tda package; "
            "Perseus >= 6.1.0 is required for integral Magnitude Homology."
        )

    pts_raw = np.asarray(points, dtype=np.float64)
    if pts_raw.ndim != 2:
        raise ValueError(f"Expected 2D point array, got shape {pts_raw.shape}")
    k = pts_raw.shape[0]
    l_hi = max(0, int(lmax))
    if k == 0:
        return {
            "n_vertices": 0,
            "n_edges": 0,
            "threshold": 0.0,
            "lmax": l_hi,
            "mh_00": 0,
            "mh_11": 0,
            "diagonal_rank": 0,
            "off_diagonal_rank": 0,
            "n_torsion_groups": 0,
            "euler_coeffs": [0] * (l_hi + 1),
            "exact_series_coeffs": [0] * (l_hi + 1),
            "euler_exact_match": True,
            "seconds": 0.0,
            "free_ranks": {},
        }

    pts = normalize_unit_coords(pts_raw) if (normalize and k >= 2) else pts_raw
    if k == 1:
        tau = 1.0 if threshold is None else float(threshold)
        edges: List[Tuple[int, int]] = []
    else:
        dists = squareform(pdist(pts))
        if threshold is None:
            tau = float(np.median(dists[np.triu_indices(k, 1)]))
        else:
            tau = float(threshold)
        iu, ju = np.triu_indices(k, 1)
        keep = dists[iu, ju] <= tau + 1e-12
        edges = [(int(iu[idx]), int(ju[idx])) for idx in np.flatnonzero(keep)]

    res = perseus.magnitude(edges, n=k, directed=False, lmax=l_hi)
    tbl = res.get("table", {})

    free_ranks: Dict[str, int] = {}
    diagonal_rank = 0
    off_diagonal_rank = 0
    n_torsion_groups = 0
    for (kk, ll), info in tbl.items():
        fr = int(info.get("free", 0))
        if fr > 0:
            free_ranks[f"{kk},{ll}"] = fr
            if int(kk) == int(ll):
                diagonal_rank += fr
            else:
                off_diagonal_rank += fr
        tors = info.get("torsion", {})
        if isinstance(tors, dict):
            n_torsion_groups += len(tors)

    euler_coeffs = [
        int(sum(((-1) ** int(kk)) * int(info.get("free", 0)) for (kk, ll), info in tbl.items() if int(ll) == ll_idx))
        for ll_idx in range(l_hi + 1)
    ]

    # Exact integer power-series inversion of Z_G(q) = I + sum_{m>=1} A_m q^m
    if edges:
        rows = [e[0] for e in edges] + [e[1] for e in edges]
        cols = [e[1] for e in edges] + [e[0] for e in edges]
        adj = csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(k, k))
        sp_dist = shortest_path(adj, directed=False, unweighted=True)
    else:
        sp_dist = np.full((k, k), np.inf, dtype=np.float64)
        np.fill_diagonal(sp_dist, 0.0)

    a_mats = {m: (sp_dist == float(m)).astype(np.int64) for m in range(1, l_hi + 1)}
    s_series = [np.eye(k, dtype=np.int64)]
    for ll_idx in range(1, l_hi + 1):
        s_l = np.zeros((k, k), dtype=np.int64)
        for m in range(1, ll_idx + 1):
            s_l -= a_mats[m] @ s_series[ll_idx - m]
        s_series.append(s_l)
    exact_series_coeffs = [int(s_series[ll_idx].sum()) for ll_idx in range(l_hi + 1)]

    mh_00 = int(tbl.get((0, 0), {}).get("free", 0))
    mh_11 = int(tbl.get((1, 1), {}).get("free", 0))
    return {
        "n_vertices": int(k),
        "n_edges": int(len(edges)),
        "threshold": float(tau),
        "lmax": int(l_hi),
        "mh_00": mh_00,
        "mh_11": mh_11,
        "diagonal_rank": int(diagonal_rank),
        "off_diagonal_rank": int(off_diagonal_rank),
        "n_torsion_groups": int(n_torsion_groups),
        "euler_coeffs": euler_coeffs,
        "exact_series_coeffs": exact_series_coeffs,
        "euler_exact_match": bool(euler_coeffs == exact_series_coeffs),
        "seconds": float(res.get("seconds", 0.0)),
        "free_ranks": free_ranks,
    }
