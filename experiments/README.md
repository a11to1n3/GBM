# GBM Experiments

## Canonical v2.2.0 Reproducibility Suite (`experiments/v2/`)

All results, statistics, figures, and tables in the `gbm` v2.2.0 manuscript are produced directly by the benchmark runners and one deterministic figure/table generator in [`experiments/v2/`](v2/):

| Script | Role | Output JSON / Artifacts |
|--------|------|--------------------------|
| `v2/beluva_benchmark.py` | Full 36-cell BeLuVa benchmark across all 15 equal-weight + 3 weighted comparators & 3 split protocols | `results/v2/pilot_beluva.json` |
| `v2/ablation_study.py` | Equal-budget five-axis ablation (cover vs BCD, overlap 0–75% + nested inner-CV, geometry vs Mapper, train/test gap, relative vs absolute, 2-stage) | `results/v2/pilot_ablation.json` |
| `v2/stress_tests.py` | 3D perturbation suite (20% noise, 30% CFD bias, 1 m unique-snapped jitter, dropout), Q2.1 perturbed-training stability, 6 mounting zones (incl. 4 m feed alley & 5.7 m truss bays), and joint CO2+NH3 ratios | `results/v2/pilot_stress_tests.json` |
| `v2/experimental_validation.py` | Two multi-condition empirical datasets: Yi et al. (2026) wind-tunnel tracer gas (full 18-method roster) & Janke et al. (2020) Dummerstorf dairy barn (total, excess, & CO2-balance ratio) | `results/v2/pilot_experimental.json` |
| `v2/perseus_topology_benchmark.py` | Proved-rational Perseus 6.1.0 (`coeff='Q'`) homology, inverse-KDE weights, equal-weight `Perseus-FPS` coreset curves, V-construction Chebyshev-1 / Graph-Morse stability, & synthetic candidate-partition Flag nerve | `results/v2/pilot_perseus_tda.json` |
| `v2/perseus_magnitude_benchmark.py` | Warm-started Schur-complement Magnitude (`GBM-SV-Mag`) vs `DPP`/`Riesz` across BeLuVa 36 cells & Yi 9 tasks, `perseus.magnitude` $MH_{k,l}(\mathbb{Z})$ certification, 3D zones/stress, & heterogeneous-mesh `Perseus-FPS` coreset (`LW2+LW3+LW4`) | `results/v2/pilot_perseus_magnitude.json` |
| `v2/supplementary_analyses.py` | Cross-barn zero-CFD normalised transfer, routing lengths, CFD speed-weighting flux sensitivity, & Dummerstorf disjoint/cutoff checks | `results/v2/pilot_supplementary.json` |
| `v2/generate_figures_and_tables.py` | Scenario-clustered block-bootstrap stats (`stats_summary.json`) + all 9 vector PDF figures and 9 LaTeX tables (`--only-tables` runs without `matplotlib` or raw CFD) | `stats_summary.json`, `fig1..fig9.pdf`, `table_*.tex` |

### Quick Reproduction

```bash
pip install -e ".[gpu,tda,plotting,dev]"
export GBM_CFD_NPZ_DIR=/path/to/cfd_npz
export GBM_MANIFEST_PATH=/path/to/beluva_manifest.json

PYTHONPATH=src python experiments/v2/beluva_benchmark.py --out results/v2/pilot_beluva.json
PYTHONPATH=src python experiments/v2/ablation_study.py --out results/v2/pilot_ablation.json
PYTHONPATH=src python experiments/v2/stress_tests.py --out results/v2/pilot_stress_tests.json
PYTHONPATH=src python experiments/v2/experimental_validation.py --yi-dir ... --dummerstorf-csv ... --out results/v2/pilot_experimental.json
PYTHONPATH=src python experiments/v2/perseus_magnitude_benchmark.py --yi-dir ... --out results/v2/pilot_perseus_magnitude.json
PYTHONPATH=src python experiments/v2/generate_figures_and_tables.py --results-dir results/v2 --fig-dir manuscript/figures --tab-dir manuscript/tables
```

---

## Legacy Pre-v2.0 Archives (Historical Only)

The subdirectories below (`2d_co2/`, `3d/`, `nh3/`, `deployable_layouts/`, `statistical_analysis/`, `hpo_sensitivity/`, `robustness/`, `runtime_benchmark/`, `ablation/`, `deprecated/`) belong to the superseded v0.1 exploratory codebase and are retained strictly for repository provenance. Use `experiments/v2/` for all current benchmarks and manuscript figures/tables.
