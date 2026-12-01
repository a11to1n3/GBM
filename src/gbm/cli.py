"""GBM single-scenario command-line interface (v2.0).

Note: The `gbm run` subcommand fits one layout on a single input CSV concentration
field (`X`, `Y`, `Z`, `Carbon`) for quick smoke tests. Multi-scenario training across
scenario ensembles, interior/mounting masks, and weighted baselines is provided by the
Python package API (`gbm.methods.run_method`, `gbm.geometry.extract_domain`) and
benchmark scripts under `experiments/v2/`.
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

import numpy as np
import pandas as pd

from .geometry import compute_metrics
from .methods import run_method

KNOWN_METHODS = [
    "GBM-SV-MS",
    "GBM-MS",
    "GBM-Mapper-MS",
    "BCD-Unconstrained-MS",
    "Greedy-MS",
    "POD-QR",
    "SA-MS",
    "GA-MS",
    "PSO-MS",
    "Uniform",
    "Centroidal-KM",
    "Random",
    "GBM-2Stage",
    "Greedy-2Stage",
    "KMC-2Stage",
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gbm",
        description="Single-scenario discrete sensor placement CLI (use gbm.methods Python API for multi-scenario ensembles)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Fit on one CSV with X,Y,Z,Carbon columns (single-field smoke CLI)")
    p_run.add_argument("csv")
    p_run.add_argument("--method", "-m", default="GBM-SV-MS", choices=KNOWN_METHODS)
    p_run.add_argument("--dim", "-d", choices=["2D", "3D"], default="3D")
    p_run.add_argument("--gas", choices=["CO2", "NH3", "other"], default="CO2")
    p_run.add_argument("--lw", type=int, default=2)
    p_run.add_argument("--k", type=int, default=10)
    p_run.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)

    if args.cmd == "run":
        df = pd.read_csv(args.csv)
        coord_cols = ["X", "Z"] if args.dim == "2D" else ["X", "Y", "Z"]
        coords = df[coord_cols].to_numpy(dtype=np.float32)
        c_mat = df["Carbon"].to_numpy(dtype=np.float32)[None, :]
        mu_vec = np.array([float(c_mat.mean())], dtype=np.float64)
        sel, info = run_method(
            args.method,
            c_mat,
            mu_vec,
            coords,
            k=args.k,
            dim=args.dim,
            lw=args.lw,
            seed=args.seed,
        )
        metrics = compute_metrics(c_mat, mu_vec, sel, gas=args.gas)
        print(f"method={args.method} k={args.k} dim={args.dim} rel_mae={metrics['rel_mae_pct']:.3f}% info={info}")
        print(f"selected_indices={sel.tolist()}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
