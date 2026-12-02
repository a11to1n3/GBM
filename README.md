# GBM (`v2.2.0`): Spatially Stratified Multi-Scenario Discrete Optimisation & Persistent / Magnitude Homology for Barn Gas Sensor Placement

Reproducible reference implementation for the manuscript:  
**"Spatially Stratified Multi-Scenario Discrete Optimisation and Persistent Homology for Robust Gas Sensor Placement in Naturally Ventilated Livestock Buildings"** (*Computers and Electronics in Agriculture*).

## Architecture Overview (`v2.2.0`)

`gbm` v2.2.0 implements **spatially stratified multi-scenario discrete Block Coordinate Descent (`BCD`)** paired with **proved-rational Perseus 6.1.0 persistent & integral magnitude homology, metric-space Magnitude regularisation (`solve_bcd_magnitude`), and Chebyshev-1 / Graph Discrete Morse stability** (`src/gbm/topology.py`, `src/gbm/methods.py`) for fixed equal-weight $k$-sensor placement (or calibrated non-negative passive/active arrays):

- **Spatial & Data-Driven Covers (`src/gbm/covers.py`):**
  - `build_d_minus_1_cover` (`GBM-MS`): overlapping horizontal-plan $(X, Z)$ aspect-aware rectangular strips/pillars (leaving height $Y$ unconstrained in 3D, with true `0%`-overlap tie-breaking on populated grids and positive padding support).
  - `build_soft_voronoi_cover` (`GBM-SV-MS`): strict Voronoi (`0%`) or soft-margin Voronoi covers aligned to irregular gable-roof barn interiors for arbitrary sensor budgets $k$.
  - `build_data_driven_mapper_cover` (`GBM-Mapper-MS`) & `build_intrinsic_geodesic_mapper_cover` (`Perseus-Nerve-GBM`): comparative quantile-lens TDA Mapper and geodesic Perseus Flag nerve covers, transparently benchmarked against horizontal-plan geometry.
- **Perseus Persistent & Magnitude Homology, Metric-Space Magnitude & Discrete Morse (`src/gbm/topology.py`, `src/gbm/methods.py`):**
  - **Metric-Space Magnitude Regularisation (`GBM-SV-Mag`) & Integral `perseus.magnitude` Certification:** `solve_bcd_magnitude` adds Leinster's Euclidean metric-space Magnitude penalty $\lambda_{\mathrm{mag}}(1 - \mathrm{Mag}_t(\tilde{\mathbf{q}})/k)$ via warm-started exact rank-1 Schur-complement updates (Theorem 4; `--magnitude-reg` in `gbm design`, contrasting first-order $O(\varepsilon)$ sensitivity against quadratic $O(\varepsilon^2)$ log-determinant `DPP`). Across BeLuVa 36 cells, `GBM-SV-Mag(0.15, t=1.5)` improves 80/20 (`8.26%` vs `8.33%`), LRO (`10.31%` vs `10.46%`), and LAO (`11.87%` vs `11.97%`) simultaneously (all 95% CIs $<0$); without dataset tuning, `GBM-SV-Mag(0.15)` ranks `#1` on external Yi wind-tunnel 9 tasks (`5.74%` vs `6.74%` LOCO; `6.48%` vs `6.67%` L2CO). `compute_magnitude_homology` wraps `perseus.magnitude` over $\mathbb{Z}$ with 100% (`225/225`) exact integer Hepworth–Willerton Euler-characteristic verification (`0` torsion groups, `<= 0.54 ms`/layout).
  - **Proved-$\mathbb{Q}$ Cubical Persistence & Equal-Weight `Perseus-FPS` CFD Coresets:** wraps Vidit Nanda's Perseus 6.1.0 (`perseus-tda`, optional `[tda]` extra) to compute certified rational sublevel/superlevel barcodes (`0` torsion bad primes across all 484 3D + 484 2D BeLuVa scenarios), inverse-KDE topological scenario weights (`compute_topological_scenario_weights`), and medoid-anchored `Perseus-FPS` scenario coresets (`select_perseus_coreset`), reducing equal-weight held-out MAE by `-0.63` to `-1.26 pp` on fixed meshes ($m\in\{6,10,15,20\}$) via farthest-point diversity and enabling cross-mesh 3D CO$_2$ selection across 659k/992k/1.33M-voxel barns without resampling (`-1.08` to `-1.34 pp` vs random at $m=15,20$, while coarse resampled `Resampled-PCA-FPS` retains lower error at $m=6,20$).
  - **Exact V-Construction Chebyshev-1 & Graph-Morse Extremality:** `compute_cubical_morse_prominence` (simultaneous level-set V-construction top-cell filtration matching `perseus.cubical(..., coeff='Q', maxdim=0)` on both finite and essential $H_0$ bars, with optional C++17 `morse_h0_accel.cpp` acceleration), `compute_cubical_morse_extremality`, `compute_graph_morse_extremality`, `prune_pools_by_morse`, and `solve_bcd_morse` (wired into `gbm design` via `--morse-prune-pct`, `--morse-reg`, and `--perseus-weights`, exiting cleanly with code `2` if `perseus-tda` is missing).
- **Multi-Start Discrete Block Coordinate Descent (`solve_bcd`, `solve_bcd_magnitude`, `solve_bcd_morse`):** enforces strict monotonic descent in exact `float64` (recomputing running column sums without drift) with Hall-condition bipartite matching repair and exact `float64` multi-start winner selection under a scale-invariant relative MAE objective (`[gpu]` optional CUDA acceleration on $N \ge 10{,}000$). Also provides equal-budget baselines (`BCD-Unconstrained-MS`, `SA-MS`, `GA-MS`, strictly distinct per-epoch `PSO-MS`, `Greedy-MS`, `POD-QR`, `POD-QR-Ridge`, nested-CV `POD-QR-Ridge-CV`, non-negative NNLS `GBM-SV-NNLS`, geometric/two-stage baselines).
- **Gable-Roof Interior & Physical Mounting Zones (`src/gbm/geometry.py`, `src/gbm/cli.py`):** excludes exterior air above the gable roof (`65.94%–66.28%` interior voxels in BeLuVa across $LW\in\{2,3,4\}$), enforces zero held-out `--interior-col` mask leakage across `gbm design` CV folds, and supports physical engineering constraints (`full`, `overhead` $Y\ge 3.0\text{ m}$, `overhead_4m_alley` with $\ge 4.0\text{ m}$ drive-through feed-alley clearance, `overhead_truss` snapped to $5.7\text{ m}$ structural bays, `overhead_truss_alley` combining both, `roof_near` high band, `animal`, and `2D` $Y=3.15\text{ m}$).

## Quickstart, Barn Design CLI & Archived Tables

Run standalone unit tests on CPU (29 synthetic checks, no external CFD downloads or `perseus-tda` required):

```bash
PYTHONPATH=src pytest -v tests/test_gbm_v2.py
```

Run the multi-scenario practitioner barn commissioning tutorial (joint `CO2+NH3`, `5.7 m` roof trusses, `4.0 m` feed-alley clearance, held-out CV, drop lengths, tubing run) or design directly from your own scenario CSVs with automatic gable-roof interior masking, Magnitude regularisation, & Leave-One-Scenario-Out CV:

```bash
PYTHONPATH=src python examples/barn_sensor_placement_workflow.py
PYTHONPATH=src python examples/quickstart.py
PYTHONPATH=src python -m gbm.cli design \
  --scenarios scen_0deg.csv scen_45deg.csv scen_90deg.csv \
  --conc-col CO2,NH3 --k 10 --zone overhead_truss_alley \
  --magnitude-reg 0.15 --out-csv install_layout.csv
```

Regenerate all 9 LaTeX tables directly from the archived JSON outputs in `results/v2/` (runs in pure CPU mode without `matplotlib` or raw CFD):

```bash
PYTHONPATH=src python experiments/v2/generate_figures_and_tables.py \
  --only-tables --results-dir results/v2 --tab-dir manuscript/tables
```

See [docs/reproducibility.md](docs/reproducibility.md) for dataset DOIs and complete commands to re-run the CFD and experimental benchmarks from raw data.
