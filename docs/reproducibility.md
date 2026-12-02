# Reproducibility Guide (`gbm` v2.2.0)

## 1. Datasets

All external benchmark datasets are publicly archived under their permanent DOIs:

1. **BeLuVa CFD Ensemble (242 valid scenarios; $LW\in\{2,3,4\}$, $\mathrm{CO}_2$ & $\mathrm{NH}_3$)**  
   Zenodo: `https://doi.org/10.5281/zenodo.5879595` (Doumbia et al., 2022).  
   Note: `Yplane_LW4_Open_For_32-0_3-2_90deg_Y0-39.csv` is empty (0 bytes) upstream and excluded cleanly (`242` complete scenarios remain: `81` LW2, `81` LW3, `80` LW4; spanning Forced `80`, Mixed `81`, and Natural `81` convection).

2. **Yi, Janke & Amon (2026) — Wind-Tunnel Pig Barn Tracer Gas (6 Campaigns × 3 Planes, 490 3D Points)**  
   Mendeley Data: `https://doi.org/10.17632/ft7tvdr7z8.1` (`Pig_barn_data.zip`).

3. **Janke et al. (2020) — Dummerstorf Full-Scale Dairy Barn Long-Term Campaign (5,606 Complete Hours)**  
   ATB / PUBLISSO: `https://doi.org/10.4126/FRL01-006421675` (`Final_Longterm_Dataset_with_CH4_Dummerstorf.csv`, 6 indoor lines, 4 outdoor lines, wind direction/speed/temperature).

All compact aggregated benchmark outputs (`results/v2/pilot_*.json`, `results/v2/stats_summary.json`) are archived in this repository so every table (`manuscript/tables/*.tex`) can be verified without re-downloading the multi-gigabyte raw CFD exports.

## 2. Exact Verification & Reproduction Commands

```bash
# 0. Install core + optional GPU/TDA/plotting extras
pip install -e ".[gpu,tda,plotting,dev]"

# Optional C++17 Chebyshev-1 Discrete Morse accelerator for full 3D BeLuVa grids:
g++ -O3 -std=c++17 -shared -fPIC experiments/v2/morse_h0_accel.cpp -o /tmp/libmorse_h0.so
export GBM_MORSE_SO=/tmp/libmorse_h0.so

# 1. CPU Unit Tests (29 synthetic checks, no raw CFD or perseus-tda required)
PYTHONPATH=src pytest -v tests/test_gbm_v2.py

# 2. Synthetic Quickstart & Barn Commissioning Workflow
PYTHONPATH=src python examples/quickstart.py
PYTHONPATH=src python examples/barn_sensor_placement_workflow.py

# 3. Held-Out BeLuVa Benchmark (15 equal-weight + 3 weighted comparators across 36 cells)
PYTHONPATH=src python experiments/v2/beluva_benchmark.py \
  --npz-dir data/cfd_npz --manifest data/beluva_manifest.json \
  --lws 2,3,4 --n-splits 20 --out results/v2/pilot_beluva.json

# 4. Equal-Budget Five-Axis Ablation Study (18 variants, inner-CV overlap, train/test gap)
PYTHONPATH=src python experiments/v2/ablation_study.py \
  --npz-dir data/cfd_npz --manifest data/beluva_manifest.json \
  --lws 2,3,4 --n-splits 10 --out results/v2/pilot_ablation.json

# 5. Engineering Stress-Tests (CFD uncertainty, Q2.1 perturbed refits, 6 mounting zones, joint CO2+NH3)
PYTHONPATH=src python experiments/v2/stress_tests.py \
  --npz-dir data/cfd_npz --manifest data/beluva_manifest.json \
  --lws 2,3,4 --out results/v2/pilot_stress_tests.json

# 6. Empirical Wind-Tunnel & Full-Scale Dairy Barn Validation
PYTHONPATH=src python experiments/v2/experimental_validation.py \
  --yi-dir path/to/4.Concentration \
  --dummerstorf-csv path/to/Final_Longterm_Dataset_with_CH4_Dummerstorf.csv \
  --out results/v2/pilot_experimental.json

# 7. Supplementary Cross-Geometry Zero-CFD Transfer, CFD Velocity & Extended Empirical Checks
PYTHONPATH=src python experiments/v2/supplementary_analyses.py \
  --npz-dir data/cfd_npz --manifest data/beluva_manifest.json \
  --beluva-json results/v2/pilot_beluva.json \
  --yi-dir path/to/4.Concentration \
  --dummerstorf-csv path/to/Final_Longterm_Dataset_with_CH4_Dummerstorf.csv \
  --out results/v2/pilot_supplementary.json

# 8. Perseus 6.1.0 Persistent Homology, Coreset & Discrete Morse Benchmark (Blocks A-E)
PYTHONPATH=src python experiments/v2/perseus_topology_benchmark.py \
  --npz-dir data/cfd_npz --manifest data/beluva_manifest.json \
  --yi-dir path/to/4.Concentration \
  --beluva-ref results/v2/pilot_beluva.json \
  --out results/v2/pilot_perseus_tda.json

# 9. Metric-Space Magnitude, Perseus Magnitude Homology & Heterogeneous-Mesh Coreset Benchmark (Blocks M1-M4)
PYTHONPATH=src python experiments/v2/perseus_magnitude_benchmark.py \
  --npz-dir data/cfd_npz --manifest data/beluva_manifest.json \
  --yi-dir path/to/4.Concentration \
  --beluva-ref results/v2/pilot_beluva.json \
  --out results/v2/pilot_perseus_magnitude.json

# 10. Regenerate Publication Tables Only (no raw CFD or matplotlib required; uses archived results/v2/*.json)
PYTHONPATH=src python experiments/v2/generate_figures_and_tables.py \
  --only-tables --results-dir results/v2 --tab-dir manuscript/tables

# 11. Regenerate Figs. 8-9, stats_summary.json & All 9 LaTeX Tables without raw CFD
PYTHONPATH=src python experiments/v2/generate_figures_and_tables.py \
  --only-fig89-tables --results-dir results/v2 --fig-dir manuscript/figures --tab-dir manuscript/tables

# 12. Regenerate All 9 Figures + 9 LaTeX Tables + stats_summary.json (requires BeLuVa NPZs for Figs. 1 & 5)
PYTHONPATH=src python experiments/v2/generate_figures_and_tables.py \
  --results-dir results/v2 --fig-dir manuscript/figures --tab-dir manuscript/tables \
  --npz-dir data/cfd_npz --manifest data/beluva_manifest.json
```
