"""Deterministic stratified and OOD split generators for BeLuVa CFD scenarios."""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


def make_beluva_splits(
    regimes: List[str], angles: List[str], n_random: int = 20, seed: int = 42
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray]]]:
    S = len(regimes)
    rng = np.random.default_rng(seed)

    # 1. Stratified 80/20 splits by (regime, angle)
    strata: Dict[Tuple[str, str], List[int]] = {}
    for i, (r, a) in enumerate(zip(regimes, angles)):
        strata.setdefault((r, a), []).append(i)

    strat_splits = []
    for _ in range(n_random):
        tr, te = [], []
        for key in sorted(strata.keys()):
            idxs = np.array(strata[key], dtype=np.int32)
            perm = rng.permutation(idxs)
            n_te = max(1, int(round(0.2 * len(perm))))
            te.extend(perm[:n_te].tolist())
            tr.extend(perm[n_te:].tolist())
        strat_splits.append((np.array(sorted(tr), dtype=np.int32), np.array(sorted(te), dtype=np.int32)))

    # 2. Leave-One-Wind-Angle-Out (3 folds)
    angle_folds = []
    for ang in ["0deg", "45deg", "90deg"]:
        te = np.array([i for i, a in enumerate(angles) if a == ang], dtype=np.int32)
        tr = np.array([i for i, a in enumerate(angles) if a != ang], dtype=np.int32)
        angle_folds.append((tr, te))

    # 3. Leave-One-Regime-Out (3 folds)
    regime_folds = []
    for reg in ["For", "Mix", "Nat"]:
        te = np.array([i for i, r in enumerate(regimes) if r == reg], dtype=np.int32)
        tr = np.array([i for i, r in enumerate(regimes) if r != reg], dtype=np.int32)
        regime_folds.append((tr, te))

    return {
        "Stratified_80_20": strat_splits,
        "LeaveAngleOut_3fold": angle_folds,
        "LeaveRegimeOut_3fold": regime_folds,
    }
