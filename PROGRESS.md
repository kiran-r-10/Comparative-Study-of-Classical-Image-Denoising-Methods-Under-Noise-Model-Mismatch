# Progress Tracker

Checklist mirrors `WORK_SPLIT.md`. Update the status and the "Last updated" line whenever something changes.
Legend: `[x]` done and verified, `[~]` partial / needs follow-up, `[ ]` not started.

**Last updated:** 2026-12-01 · **Tests:** 232 passed (`python -m pytest -q`, with `data/set12` present)

## Summary

| Area | Phase 1 | Phase 2 |
|---|---|---|
| Part A (Kiran): data, noise, GAT, harness | Done | Done: full 7-method benchmark (56,784 runs) on Kaggle, sharding + merge |
| Part B (Roshan): denoisers, metrics, analysis | Done | Done: wavelet/NLM/BM3D, frozen policy, method noise, tables, plots, ranking, decision guide |
| Shared: integration test, report, README | Done | Done: `report/report.md`, README, integration test for all 7 methods + PG/VST |

## Part A: Data, Noise & Experiment Engine

### Phase 1

- [x] Repo skeleton, `requirements.txt`, seeds, config format: `utils/seed.py` (`make_rng`), `utils/config.py`, `configs/default.yaml`, `pytest.ini`, `.gitignore`
- [x] `load_dataset`: `utils/data_loader.py` (grayscale, [0,1], optional `max_images`), plus `load_sample_images` fallback. Tests in `tests/test_data_loader.py`
- [x] AWGN generator: `noise/awgn.py`
- [x] Poisson-Gaussian generator with documented clipping policy (no clipping by default, `clip=True` optional): `noise/poisson_gaussian.py`, `alpha_from_peak`
- [x] Forward GAT: `noise/gat.py::gat_forward`
- [x] Algebraic inverse and closed-form inverse: `gat_inverse_algebraic`, `gat_inverse_closed_form`
- [x] Statistical tests (`tests/test_noise_stats.py`, `tests/test_gat.py`, helpers in `noise/diagnostics.py`)
- [x] Phase 1 notebook: `notebooks/01_phase1_noise_and_gat.ipynb`, re-run on real Set12
- [x] Real datasets in `data/`: set12 (12), kodak24 (24, 500x500 FFDNet crop), bsd68 (68)

### Phase 2

- [x] Exact unbiased inverse GAT: `noise/gat.py::gat_inverse_exact_unbiased`
- [x] Experiment harness `run_experiments.py` + `experiments/` (arms M0/X0/MM-A/B/C/VST, paired noise, config-driven, resumable CSV). Now also `--shard K/N` and `python -m experiments.merge`
- [x] Sigma rules A/B/C: `noise/sigma.py`, tests in `tests/test_sigma.py`
- [x] Noise grid confirmed: AWGN σ ∈ {15,25,50}/255; PG peak ∈ {1,2,5,10,30} × σ_r ∈ {0,5,10}/255
- [x] Mismatch protocol: `report/mismatch_protocol.md`
- [x] Parameter names for wavelet / NLM / BM3D: resolved. `experiments/params.py::params_for` now delegates to Part B's `denoisers.policy.policy_params`; the policy covers sigma up to 150/255 (sigma_eq reaches ~170/255 at peak 1)
- [x] Extra repeats: 3 repeats on Set12 (`results/phase2_repeats.csv`, 19,656 rows, Kaggle). PSNR std 0.01-0.12 dB; per-method penalty / VST gain stable within 0.006 dB (T11)
- [x] Noise-level estimation runs: `results/phase2_results_estimates.csv` (1,560 rows)
- [x] Full benchmark, all 7 methods, Set12 + Kodak24 + BSD68: `results/phase2_results.csv` (56,784 rows = 104 images × 546, no duplicates, no NaN/inf). Run on 4 parallel Kaggle CPU kernels (`kaggle/`), ~4.2 h each; a single 12-hour kernel was not enough
- [x] VST inverse ablation on Set12 (`results/phase2_vst_ablation.csv`, Kaggle): exact = closed-form within 0.02 dB; algebraic -2.8 dB at peak 1 (T10, F7)
- [x] Presentation notebook: `notebooks/03_phase2_experiments.ipynb`

## Part B: Denoisers, Evaluation & Analysis

### Phase 1

- [x] Mean, Gaussian, median and Wiener filters: `denoisers/spatial.py`, entry point `denoisers/api.py::denoise`
- [x] Metrics: PSNR, SSIM, runtime, method noise: `metrics/`
- [x] End-to-end run on Set12 with sanity-check table: `python -m analysis.sanity_check`

### Phase 2

- [x] Wavelet soft-thresholding: `denoisers/transform.py::wavelet_denoise` (BayesShrink, db4)
- [x] Non-Local Means: `denoisers/transform.py::nlm_denoise` (5x5 patches, radius 6, fast mode)
- [x] BM3D: `denoisers/transform.py::bm3d_denoise` (`bm3d.bm3d`, all stages). Matched AWGN reproduces published Set12/BSD68 numbers within 0.08 dB
- [x] Two pipelines per method: direct and VST-mediated (`experiments/runner.py::vst_pipeline`, uses Part A's GAT)
- [x] Parameter policy: `denoisers/policy.py`, tuned on matched AWGN only with `python -m analysis.tune_policy` (Set12, σ 5-150/255), then frozen. Table in `report/report.md` §5
- [x] Method-noise statistics: `metrics/method_noise.py::method_noise_stats` (energy ratio, noise correlation, edge correlation, signal leak), tested
- [x] Method-noise study on Set12 (`results/method_noise_stats.csv`, `method_noise_summary.md`, `figures/method_noise_01.png`, Kaggle): report §7.5
- [x] Tables and plots: `python -m analysis.phase2_report` → `results/phase2/tables` (T1-T9), `results/phase2/figures` (F1-F6), notebook `notebooks/04_phase2_analysis.ipynb`
- [x] Robustness ranking and decision guide: T8, F6, `results/phase2/decision_guide.md`, `report/report.md` §8

## Shared

- [x] Integration test: `tests/test_integration.py`, all 7 methods, AWGN + Poisson-Gaussian, direct + VST, method-noise statistics
- [x] Report: `report/report.md` (A: §1-4, B: §5-8, joint: conclusion, limitations, cross-review). §7.5-7.6 filled with the extras results
- [x] README updated (results, Kaggle workflow, analysis commands, all 7 methods)
- [x] Reproducibility: fresh clone + `pip install -r requirements.txt` + datasets → tests pass; `kaggle/` reruns the benchmark; `analysis.phase2_report` regenerates every table and figure from the committed CSVs

## Key results (details in `report/report.md`)

| method | mismatch penalty, mean (dB) | worst setting | VST gain | best pipeline on PG data |
|---|---|---|---|---|
| Gaussian | -0.02 | -0.01 | -0.08 | direct |
| mean | -0.02 | -0.01 | -0.00 | direct |
| wavelet | +0.02 | +0.10 | -0.07 | direct |
| NLM | +1.11 | +1.56 | +0.98 | VST |
| BM3D | +1.35 | +2.30 | +1.17 | VST |
| Wiener | +1.75 | +2.32 | +2.14 | VST |
| median | +3.83 | +11.29 | +0.16 | avoid below peak ~10 |

## Notes

- Benchmark CSVs are now committed (`results/phase2_results*.csv`); only shards and quick/demo runs are git-ignored.
- Runtime column of the main CSV is single-thread Kaggle CPU time (BM3D 18-31 s per call); compare methods only with each other.
