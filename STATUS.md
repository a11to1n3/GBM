# Repository Status (`v2.0.0`)

- **Version:** `2.0.0` (Clean multi-scenario discrete BCD implementation, archived `results/v2/*.json`, and reproducible manuscript package)
- **Core modules:** `src/gbm/{geometry.py,covers.py,methods.py,splits.py,cli.py}` (plus legacy archival wrappers under `src/gbm/core/` and `src/gbm/baselines/`).
- **Unit tests (`tests/test_gbm_v2.py`):** 12 standalone CPU unit tests covering gable-roof & `overhead_4m_alley` / `overhead_truss` extraction, `0%`-overlap tie-breaking, exact `int32` Mapper nerve adjacency, Hall-condition bipartite matching repair, per-epoch distinct `PSO-MS`, `float64`-verified BCD 1-opt equilibrium & `hit_cap`, scale invariance, nested-CV ridge & simplex NNLS baselines, tall-matrix POD-QR, and legacy wrapper compatibility.
- **Reproducible pipelines (`experiments/v2/`):** `beluva_benchmark.py`, `ablation_study.py`, `stress_tests.py`, `experimental_validation.py`, and `generate_figures_and_tables.py` (`--only-tables` regenerates all 7 tables without raw CFD downloads).
- **Manuscript artifacts (`manuscript/`):** Standalone archival source (`main.tex`, `ref.bib`, `response_letter.tex`), vector figures (`figures/fig1..fig7.pdf`), LaTeX tables (`tables/table_*.tex`), and compiled PDFs.
