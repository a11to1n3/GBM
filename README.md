# GBM (`v2.0.0`): Spatially Stratified Multi-Scenario Discrete Optimisation for Barn Gas Sensor Placement

Reproducible reference implementation for the manuscript:  
**"Spatially Stratified Multi-Scenario Discrete Optimisation for Robust Gas Sensor Placement in Naturally Ventilated Livestock Buildings"** (*Computers and Electronics in Agriculture*).

## Architecture Overview (`v2.0.0`)

`gbm` v2.0 implements **spatially stratified multi-scenario discrete Block Coordinate Descent (`BCD`)** for fixed equal-weight $k$-sensor placement (e.g., pneumatic multi-inlet manifolds mixing equal airflows into a single analyser):

- **Spatial & Data-Driven Covers (`src/gbm/covers.py`):**
  - `build_d_minus_1_cover` (`GBM-MS`): overlapping horizontal-plan $(X, Z)$ aspect-aware rectangular strips/pillars (leaving height $Y$ unconstrained in 3D, with true `0%`-overlap tie-breaking and positive padding support).
  - `build_soft_voronoi_cover` (`GBM-SV-MS`): strict Voronoi (`0%`) or soft-margin Voronoi covers aligned to irregular gable-roof barn interiors for arbitrary sensor budgets $k$.
  - `build_data_driven_mapper_cover` (`GBM-Mapper-MS`): comparative quantile-lens TDA Mapper nerve cover with exact `int32` intersection counting (`n_edges` raw vs `n_final_edges` consolidated).
- **Multi-Start Discrete Block Coordinate Descent (`solve_bcd` in `src/gbm/methods.py`):** guarantees monotonic descent in finite steps on $\mathcal{A}_k(\mathcal{U})$ using Hall-condition bipartite matching repair and exact `float64` verified 1-opt equilibrium under a scale-invariant relative MAE objective across all training scenarios directly (`[gpu]` optional CUDA acceleration on $N \ge 10{,}000$). Also provides equal-budget baselines (`BCD-Unconstrained-MS`, `SA-MS`, `GA-MS`, strictly distinct per-epoch `PSO-MS`, `Greedy-MS`, `POD-QR`, `POD-QR-Ridge`, nested-CV `POD-QR-Ridge-CV`, `GBM-SV-NNLS`, geometric/two-stage baselines).
- **Gable-Roof Interior & Physical Mounting Zones (`src/gbm/geometry.py`):** isolates the interior airspace beneath the pitched gable roof (`~66.4%` of the bounding grid) and supports physical engineering constraints (`full`, `overhead` $Y\ge 3.0\text{ m}$, `overhead_4m_alley` with $\ge 4.0\text{ m}$ drive-through feed-alley clearance, `overhead_truss` snapped to $5.7\text{ m}$ structural bays, `roof_near` purlin band, `animal`, and `2D` $Y=3.15\text{ m}$).

## Quickstart, Tests & Archived Tables

Run standalone unit tests on CPU (12 synthetic checks, no external CFD downloads required):

```bash
PYTHONPATH=src pytest -v tests/test_gbm_v2.py
```

Run the synthetic quickstart smoke test (or single-field CSV smoke CLI `python -m gbm.cli run ...`):

```bash
PYTHONPATH=src python examples/quickstart.py
PYTHONPATH=src python -m gbm.cli --help
```

Regenerate all 7 LaTeX tables directly from the archived JSON outputs in `results/v2/` (no raw CFD required):

```bash
PYTHONPATH=src python experiments/v2/generate_figures_and_tables.py \
  --only-tables --results-dir results/v2 --tab-dir manuscript/tables
```

See [docs/reproducibility.md](docs/reproducibility.md) for dataset DOIs and complete commands to re-run the CFD and experimental benchmarks from raw data.
