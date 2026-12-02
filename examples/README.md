# GBM Examples (v2.1.1)

Runnable scripts and legacy notebooks demonstrating **GBM (Spatially Stratified Multi-Scenario Discrete Optimisation)** on synthetic barn fields. No external CFD archives or GPUs are required.

## Recommended v2.1.1 Practitioner Entry Points

- **`barn_sensor_placement_workflow.py`** — End-to-end agricultural commissioning demo across 12 wind/ventilation scenarios on a 3D gable-roof barn (`5.7 m` roof trusses + `4.0 m` feed-alley clearance, true interior masking, joint `CO2+NH3` optimisation, held-out CV, 2-sensor dropout resilience, drop-tube lengths, and manifold tubing estimate).
- **`gbm design` CLI** — Run directly on multi-scenario CSV exports:
  ```bash
  gbm design --scenarios s1.csv s2.csv s3.csv \
    --conc-col CO2,NH3 --k 10 --zone overhead_truss_alley \
    --out-csv layout.csv
  ```
- **`quickstart.py`** — Minimal single-field Python check calling the legacy v0.1 2D compatibility wrapper.

## Installation & Execution

```bash
pip install -e .
python examples/barn_sensor_placement_workflow.py
python examples/quickstart.py
```

## Legacy v0.1 Compatibility Notebooks (8 total)

The notebooks below exercise the legacy single-field `find_optimal_k_points_gbm_2D` / `3D` compatibility wrappers kept in `src/gbm/core/` alongside an optional `torch` + `jupyter` install; for full v2.1.1 paper benchmarks, see [`docs/reproducibility.md`](../docs/reproducibility.md).

| Notebook | Purpose |
|----------|---------|
| `01_quickstart_synthetic.ipynb` | Basic 2D compatibility wrapper on a synthetic field |
| `02_gbm_vs_baselines.ipynb` | Legacy 2D wrapper vs baseline comparators |
| `03_3d_gbm_quickstart.ipynb` | 3D legacy wrapper (`D-1` rectangular cover) on a synthetic volume |
| `04_3d_baselines_comparison.ipynb` | Legacy 3D wrapper vs baselines |
| `05_3d_full_baseline_sweep.ipynb` | Side-by-side legacy 3D wrapper sweep |
| `06_3d_runtime_benchmark.ipynb` | Legacy single-field wall-clock timing |
| `07_kmedoids_3d_demo.ipynb` | Legacy `kmedoids_3D` demo |
| `08_3d_sensitivity.ipynb` | Legacy hyperparameter sweep |
