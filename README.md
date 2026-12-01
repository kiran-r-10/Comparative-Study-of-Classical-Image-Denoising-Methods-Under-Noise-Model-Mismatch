# Robustness of Classical Image Denoising Under Noise-Model Mismatch

AWGN vs Poisson-Gaussian noise, evaluated on classical denoisers (mean/Gaussian, median, Wiener, wavelet, NLM, BM3D), with and without the Generalized Anscombe Transform (GAT).

**Team:** Kiran R (2023113002), Roshan K (2023102061). See `WORK_SPLIT.md` for who owns what and `PROGRESS.md` for the current status.

> **Taking over this project?** Read [`HANDOFF.md`](HANDOFF.md) first (status, to-do, gotchas).

## Setup

```bash
git clone <repo-url> && cd <repo-folder>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the datasets in `data/` as described in `data/README.md` (Set12, Kodak24, BSD68, one folder each).

## Run the Phase 1 checks

```bash
python -m pytest                          # all tests (noise, GAT, loader, denoisers, metrics, integration)
python -m analysis.sanity_check           # Part B sanity table on all of Set12, AWGN sigma = 15/25/50
python -m analysis.sanity_check --max-images 4   # quick run
jupyter notebook notebooks/01_phase1_noise_and_gat.ipynb          # Part A: noise + GAT
jupyter notebook notebooks/02_phase1_denoisers_and_metrics.ipynb  # Part B: denoisers + metrics
```

The sanity script writes `results/phase1_sanity_per_image.csv`, `results/phase1_sanity_summary.csv` and `results/phase1_sanity_table.md`. The integration test (`tests/test_integration.py`) is skipped automatically if Set12 is not in `data/`.

## Results in one paragraph

Full report: [`report/report.md`](report/report.md). On 104 images (Set12, Kodak24, BSD68), 7 methods and 56,784 paired runs: the mismatch penalty `PSNR(X0) - PSNR(MM-A)` (same noise variance, Gaussian vs Poisson-Gaussian) is **0 dB for mean, Gaussian and wavelet**, **1.1 / 1.35 / 1.75 dB for NLM / BM3D / Wiener** and up to **11 dB for the median filter** at peak 1. The GAT recovers almost all of it for Wiener (+2.1 dB), BM3D (+1.2 dB) and NLM (+1.0 dB), but cannot fix the median. **BM3D + VST is the best method in every regime.** Our matched-AWGN BM3D reproduces the published Set12/BSD68 numbers within 0.08 dB. Tables, figures and the decision guide: `results/phase2/` and `notebooks/04_phase2_analysis.ipynb`.

![robustness ranking](results/phase2/figures/F6_robustness_ranking.png)

## Running experiments

The harness (`run_experiments.py`, package `experiments/`) implements the arms of `report/mismatch_protocol.md`: `M0`, `X0`, `MM-A`, `MM-B`, `MM-C`, `VST`. Noise is drawn once per (image, noise setting, repeat) and shared by all methods and by MM-A/B/C/VST, so comparisons are paired. How `sigma_assumed` becomes denoiser parameters is the frozen policy `denoisers/policy.py::policy_params` (called through `experiments/params.py::params_for`).

Quick check (Set12, 3 images, small grid, about a minute):

```bash
python run_experiments.py --preset quick --out results/phase2_quick.csv --overwrite
python run_experiments.py --preset quick --dry-run          # only count the runs
```

Full benchmark: 56,784 runs, about 53 CPU-hours single-threaded (BM3D is 92 % of it). **Run it on Kaggle**, see [`kaggle/README.md`](kaggle/README.md): `kaggle/make_kernels.py` splits it into 4 parallel kernels of about 4 hours each. Locally it is resumable and can be sharded:

```bash
python run_experiments.py --datasets set12 kodak24 bsd68 --out results/phase2_results.csv --resume
python run_experiments.py --datasets set12 kodak24 bsd68 --shard 0/4 --out results/shards/main_0.csv   # one of 4 shards
python -m experiments.merge results/phase2_results.csv results/shards/main_*.csv                         # join shards
python run_experiments.py --datasets set12 --arms VST --vst-inverse exact --out results/shards/vst_exact.csv   # inverse ablation
python run_experiments.py --datasets set12 --repeats 3 --out results/phase2_repeats.csv                       # variance check
```

Options: `--methods`, `--arms`, `--max-images`, `--repeats`, `--vst-inverse {closed_form,algebraic,exact}` (anything but `closed_form` renames the arm `VST-<inverse>`), `--seed`, `--config`, `--shard K/N`, `--resume`, `--overwrite`. An existing output CSV is never replaced silently. The CSV is appended and flushed after every noise setting.

Outputs: `<out>` has one row per (dataset, image, method, arm, noise setting, repeat) with columns `dataset, image, method, arm, noise_type, sigma_true, peak, sigma_read, sigma_assumed, repeat, seed, psnr, ssim, time_s, noisy_psnr` (`NaN` where a field does not apply); `<out>_estimates.csv` has the per-image sigma estimates (`sigma_eq`, `sigma_blind`, `sigma_read_only`) of each PG setting. The final benchmark CSVs are committed in `results/` so the analysis can be rerun without recomputing.

## Analysis (Part B, Phase 2)

```bash
python -m analysis.tune_policy          # parameter policy: grid search on matched AWGN (Set12) -> results/policy_tuning*.{csv,md}
python -m analysis.method_noise_study   # method-noise energy/structure statistics + figure (Set12)
python -m analysis.phase2_report        # tables T1-T11, figures F1-F7, ranking, decision guide -> results/phase2/
jupyter notebook notebooks/04_phase2_analysis.ipynb
```

## Repo layout

| Folder / file | Owner | Content |
|---|---|---|
| `noise/` | A | AWGN, Poisson-Gaussian, GAT and inverses, diagnostics |
| `utils/` | A | data loader, seeding, config loading |
| `configs/` | A | experiment configuration (YAML) |
| `data/` | A | datasets (not committed, see `data/README.md`) |
| `denoisers/` | B | `api.py` (`denoise` entry point, defaults), `spatial.py` (mean, Gaussian, median, Wiener), `transform.py` (wavelet, NLM, BM3D), `policy.py` (frozen sigma -> parameters policy) |
| `metrics/` | B | `quality.py` (PSNR, SSIM), `method_noise.py` (residual + energy/structure statistics), `timing.py` |
| `analysis/` | B | `sanity_check.py` (Phase 1), `tune_policy.py`, `method_noise_study.py`, `phase2_report.py` (tables, plots, ranking, decision guide) |
| `tests/` | A + B | statistical tests (A), denoiser, policy, metric, sanity-script and integration tests (B) |
| `kaggle/` | both | scripts to run the heavy benchmark on Kaggle CPU kernels |
| `notebooks/` | both | notebooks that call the modules and show results |
| `results/` | both | benchmark CSVs, `phase2/` tables and figures, method-noise outputs |
| `report/` | both | `report.md` (final report), `mismatch_protocol.md` |
| `experiments/` | A | arms, `sigma_assumed` -> parameters adapter (`params.py`), runner, shard merge (Phase 2) |
| `run_experiments.py` | A | experiment harness CLI (Phase 2) |

## Conventions (the shared interface contract)

* Images are `float64` NumPy arrays with shape `(H, W)` and values in $[0, 1]$.
* Noise levels are in the same $[0, 1]$ units: "$\sigma = 25$" is passed as `25 / 255`.
* Poisson-Gaussian model: $z = \alpha\,\mathrm{Poisson}(x/\alpha) + \mathcal N(0, \sigma^2)$, and the peak is $1/\alpha$ (`alpha_from_peak(peak)`).
* Randomness: always pass a `numpy.random.Generator`. Use `utils.make_rng(seed, *keys)` so each image / noise setting / repeat has its own reproducible stream.
* **Noise clipping policy:** noise is not clipped by default (`clip=False`) so that $\mathbb E[z] = x$ and the GAT theory hold. `clip=True` clips to $[0, 1]$.

```python
# Part A provides (import from noise / utils)
load_dataset(name, data_root=None, max_images=None) -> list[(filename, ndarray)]
add_awgn(x, sigma, rng, clip=False) -> z
add_poisson_gaussian(x, alpha, sigma, rng, clip=False) -> z
gat_forward(z, alpha, sigma, g=0.0) -> f
gat_inverse_algebraic(f, alpha, sigma, g=0.0) -> x_hat
gat_inverse_closed_form(f, alpha, sigma, g=0.0) -> x_hat
gat_inverse_exact_unbiased(f, alpha, sigma, g=0.0) -> x_hat   # numerical exact unbiased inverse
sigma_equal_variance(x, alpha, sigma_read) -> float            # protocol rule A (uses clean x)
sigma_blind(z) -> float                                        # rule B (estimate_sigma)
sigma_read_only(sigma_read, floor=1/255) -> float              # rule C

# Part B provides (import from denoisers / metrics)
denoise(method, z, params=None) -> x_hat   # mean, gaussian, median, wiener, wavelet, nlm, bm3d
policy_params(method, sigma, domain="image", data_range=1.0) -> dict   # frozen parameter policy
psnr(x, x_hat), ssim(x, x_hat)             # data_range = 1.0
method_noise(z, x_hat)                     # residual z - x_hat
method_noise_stats(x, z, x_hat) -> dict    # energy_ratio, noise_corr, edge_corr, signal_leak, ...
timed(fn, *args, **kwargs) -> (result, seconds)
```

## Denoisers (Part B)

```python
from noise import add_awgn
from denoisers import denoise
from metrics import psnr, ssim, timed
from utils.seed import make_rng

z = add_awgn(x, 25 / 255, make_rng(2026, "img.png", 25))
x_hat, seconds = timed(denoise, "wiener", z, {"size": 3, "noise_sigma": 25 / 255})
print(psnr(x, x_hat), ssim(x, x_hat))
```

Default parameters (a caller overrides only what it needs; unknown keys raise `ValueError`, so a typo never silently runs with defaults):

| Method | Parameters (defaults) | Notes |
|---|---|---|
| `mean` | `size=3`, `mode="reflect"` | box filter, `scipy.ndimage.uniform_filter` |
| `gaussian` | `filter_sigma=1.0`, `mode="reflect"` | kernel std in **pixels**, not the noise level |
| `median` | `size=3`, `mode="reflect"` | `scipy.ndimage.median_filter` |
| `wiener` | `size=3`, `noise_sigma=None` | `scipy.signal.wiener`; `noise_sigma` is the noise std the filter *believes* (in $[0,1]$ units), `None` lets scipy estimate it |
| `wavelet` | `noise_sigma=None`, `wavelet="db4"`, `threshold_method="BayesShrink"`, `levels=None` | `skimage.restoration.denoise_wavelet`, soft thresholding |
| `nlm` | `h=None` (= 0.8 `noise_sigma`), `noise_sigma=None`, `patch_size=5`, `patch_distance=6`, `fast_mode=True` | `skimage.restoration.denoise_nl_means` |
| `bm3d` | `noise_sigma=None`, `profile="np"` | `bm3d.bm3d`, `noise_sigma` -> `sigma_psd` |

`noise_sigma=None` means "estimate it blindly from z". In the experiments every parameter comes from the frozen policy `denoisers/policy.py` (tuned once on matched AWGN, Set12, levels 5-150/255; see the table in `report/report.md`, section 5).

Window sizes must be odd positive integers. Policies that apply to every method:

* **Borders:** all filters use reflect padding. `scipy.signal.wiener` zero-pads internally, so `wiener_filter` reflect-pads and crops itself to avoid darkened borders.
* **Output clipping:** `denoise` clips the result to $[0, 1]$ by default (`clip=True`). The Phase 2 VST pipeline must pass `clip=False` for the inner call (data are in the GAT domain) and clip only after the inverse GAT.
* **Metrics:** PSNR and SSIM use `skimage.metrics` with `data_range=1.0` and skimage's default SSIM window. Runtime uses `time.perf_counter`.

## Preliminary results (Phase 1 sanity check)

Set12 (12 images), matched AWGN, mean over images. Parameters are the **fixed, untuned defaults** above, and Wiener is given the true $\sigma$, so this table is a sanity check and **not** a final method ranking. Mismatch and Poisson-Gaussian results come in Phase 2.

| $\sigma$ (8-bit) | noisy | mean | gaussian | median | wiener |
|---|---|---|---|---|---|
| 15 | 24.61 | 27.52 | 27.67 | 27.80 | **29.52** |
| 25 | 20.17 | 26.03 | **26.51** | 25.45 | 26.16 |
| 50 | 14.15 | 22.41 | **23.37** | 21.07 | 21.36 |

PSNR in dB. The noisy-input PSNR matches the theoretical $-20\log_{10}(\sigma/255)$ at every level.

## Status

**All phases done** (see `PROGRESS.md`): noise models, GAT and its three inverses, harness, seven denoisers, frozen parameter policy, method-noise statistics, full benchmark on Set12 + Kodak24 + BSD68 (56,784 runs), Set12 repeat and inverse-GAT studies, tables, figures, robustness ranking, decision guide and the final report (`report/report.md`).
