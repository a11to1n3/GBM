"""
Legacy data loading helpers (DEPRECATED in GBM v2.0).

.. deprecated:: 2.0.0
    This module retains the Round-1/Round-2 rectangular ``W = 100 * lw_ratio``
    heuristic that did not isolate the pitched gable-roof interior airspace.
    Use :mod:`gbm.geometry` (:func:`~gbm.geometry.load_beluva_lw`,
    :func:`~gbm.geometry.extract_domain`, :func:`~gbm.geometry.fit_gable_roof_mask`)
    for all v2.0 workflows.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from typing import Tuple

warnings.warn(
    "gbm.data is deprecated in GBM v2.0 (retains legacy rectangular masking); "
    "use gbm.geometry (load_beluva_lw, extract_domain, fit_gable_roof_mask) instead.",
    DeprecationWarning,
    stacklevel=2,
)


def load_barn_scenario(
    csv_path: str,
    gas: str = "CO2",
    lw_from_filename: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray, float, int]:
    """
    Load a combined scenario CSV using the legacy rectangular heuristic (deprecated).

    Prefer :func:`gbm.geometry.load_beluva_lw` and :func:`gbm.geometry.extract_domain`.
    """
    warnings.warn(
        "gbm.data.load_barn_scenario is deprecated in GBM v2.0; "
        "use gbm.geometry.load_beluva_lw and gbm.geometry.extract_domain instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    df = pd.read_csv(csv_path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df.columns = [c.strip() for c in df.columns]

    # Column renaming (historic convention)
    rename_map = {
        "X [ m ]": "X",
        "Y [ m ]": "Y",
        "Z [ m ]": "Z",
    }
    if gas.upper() == "CO2":
        rename_map["Carbon Dioxide.Mass Fraction"] = "Carbon"
    else:
        rename_map["Ammonia Vapor.Mass Fraction"] = "Carbon"

    df = df.rename(columns=rename_map)
    df = df.sort_values(["Y", "Z", "X"], kind="mergesort").reset_index(drop=True)

    # LW ratio
    lw_ratio = 2
    if lw_from_filename:
        for token in csv_path.split("_"):
            if token.startswith("LW"):
                try:
                    lw_ratio = int(token[2:])
                except ValueError:
                    pass
                break

    n_total = len(df)
    W = 100 * lw_ratio
    H = 100
    n_y = n_total // (W * H)
    if n_total % (W * H) != 0:
        # fall back to unique Y count
        n_y = df["Y"].nunique()

    carbon_image = df["Carbon"].values.reshape((n_y, W, H))

    # --- Historic barn_inside heuristic (centralised here) --------------
    barn_inside = np.zeros((n_y, W, H), dtype=bool)
    barn_inside[: min(20, n_y), :, :] = True
    for j in range(min(20, n_y), n_y):
        x_sums = np.array([carbon_image[j, :, i].sum() for i in range(H)])
        for idx in range(1, 60):
            if (x_sums[-idx] - x_sums[-idx - 1]) < -200:
                barn_inside[j, :, (0 + idx) : (H - idx)] = True
                break

    inside_mask = barn_inside.flatten()
    global_mean = float(df.loc[inside_mask, "Carbon"].mean())

    return df, inside_mask, global_mean, lw_ratio
