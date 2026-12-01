# Robustness of Classical Image Denoising Under Noise-Model Mismatch

**AWGN vs Poisson-Gaussian noise, with and without the Generalized Anscombe Transform**

Kiran R (2023113002), Roshan K (2023102061)

Section authorship follows `WORK_SPLIT.md`: Part A (Kiran) wrote sections 1-4, Part B (Roshan) wrote sections 5-8, sections 9-11 are joint. Every number in this report is produced by the code in this repository; table and figure files are referenced as `T*` / `F*` under `results/phase2/`.

---

## Abstract

Classical denoisers are designed and tuned for additive white Gaussian noise (AWGN), but real sensors produce signal-dependent Poisson-Gaussian (PG) noise. We measure how much seven classical methods (mean, Gaussian, median, Wiener, wavelet soft-thresholding, Non-Local Means, BM3D) lose when they are applied to PG data, and how much of that loss the Generalized Anscombe Transform (GAT) recovers. The benchmark covers 104 images (Set12, Kodak24, BSD68), 3 AWGN levels and 15 PG settings (peak 1 to 30, read noise 0 to 10/255), six experimental arms and 56,784 denoiser runs. To separate "the noise is stronger" from "the noise has the wrong shape", every PG case is paired with an AWGN control of exactly the same average variance. Main findings: (i) linear filters (mean, Gaussian) and wavelet BayesShrink show no measurable model-mismatch penalty (|penalty| <= 0.1 dB); (ii) the adaptive and non-local methods lose 1.1 to 1.8 dB on average (NLM 1.11, BM3D 1.35, Wiener 1.75 dB), up to 2.3 dB; (iii) the median filter collapses at low photon counts (penalty 11 dB at peak 1) because the median of a skewed Poisson distribution is biased; (iv) the GAT recovers almost all of the loss for Wiener, NLM and BM3D (remaining gap to the Gaussian control 0.1 to 0.2 dB, Wiener even above it), but cannot fix the median, since the median commutes with any monotone transform; (v) with a blind noise estimate instead of the oracle level, the direct pipeline loses a further 1 to 1.4 dB for wavelet, NLM, Wiener and BM3D. BM3D after the GAT is the best method in every regime (21.8 dB at peak 1-2, 25.1 dB at peak 5-10, 28.1 dB at peak 30).

---

## 1. Introduction *(Part A)*

Image denoising methods are almost always derived, tuned and benchmarked under the AWGN model `z = x + n`, `n ~ N(0, sigma^2)`. Photon-limited imaging (low light, microscopy, astronomy, medical imaging, small smartphone sensors) does not follow this model. The number of photons hitting a pixel is Poisson distributed, so the noise variance grows with the signal, and the read-out electronics add a Gaussian component on top. The resulting Poisson-Gaussian noise is signal dependent and, at low counts, skewed.

The question this project answers is: **how badly does an AWGN-designed classical denoiser fail on Poisson-Gaussian data, and which methods can be trusted?** Two practical remedies are compared:

1. **Direct use** with a single "best" noise level (the model mismatch is ignored).
2. **Variance stabilisation (VST)**: apply the GAT so that the noise becomes approximately unit-variance Gaussian, denoise with the AWGN method, and invert the transform (Makitalo and Foi, 2013).

The contribution is a controlled, paired study: every mismatched case has an AWGN twin with the same total noise variance, so the loss we report is caused by the *shape* of the noise and not by its strength.

## 2. Methodology *(Part A)*

**Data.** Set12 (12 grayscale 256x256 images; development and sanity checks), Kodak24 (24 images, converted to grayscale, 500x500 FFDNet crop; main benchmark) and BSD68 (68 grayscale images, 481x321; confirmation). Only clean images are used; all noise is synthesised, so the ground truth is exact. Images are float64 in [0, 1] (`utils/data_loader.py`).

**Noise grid** (`configs/default.yaml`). AWGN sigma in {15, 25, 50}/255. PG: peak in {1, 2, 5, 10, 30} (photon count at the brightest pixel, alpha = 1/peak) x read noise sigma_r in {0, 5, 10}/255, i.e. 15 settings from extremely photon-starved (peak 1, noisy input PSNR 3.7 dB) to nearly Gaussian (peak 30, 18.3 dB).

**Reproducibility.** Every noisy image is drawn from its own generator `make_rng(seed, image, setting, repeat)` (seed 2026). Noise is drawn **once** per (image, setting, repeat) and shared by all methods and all PG arms, so all comparisons are paired. Noise is never clipped (clipping would bias E[z] and break the GAT theory); denoiser outputs are clipped to [0, 1] once, before the metrics.

**Experimental arms** (`report/mismatch_protocol.md`, `experiments/arms.py`):

| Arm | Data | Sigma the method is told | Role |
|---|---|---|---|
| M0 | AWGN(s) | s | matched baseline |
| X0 | AWGN(sigma_eq) | sigma_eq | equal-variance Gaussian control |
| MM-A | PG | sigma_eq (oracle, rule A) | **headline mismatch case** |
| MM-B | PG | blind estimate (rule B) | practical case |
| MM-C | PG | read noise only (rule C) | naive lower bound |
| VST | PG | 1 in the GAT domain | model-aware pipeline |

with `sigma_eq = sqrt(alpha * mean(x) + sigma_r^2)`, the single global level that matches the average PG noise variance of the image. It uses the clean image (oracle) only to set the level; the denoiser never sees x. Headline quantities, all paired per image and setting:

* **mismatch penalty** = PSNR(X0) - PSNR(MM-A): loss due to the noise shape alone;
* **VST gain** = PSNR(VST) - PSNR(MM-A);
* **robustness rank**: methods ordered by mean and by worst-case penalty over the 15 PG settings.

**Scale.** 7 methods x 104 images x (3 + 15 x 5) cases = 56,784 runs, plus a 3-repeat run on Set12 and an inverse-GAT ablation on Set12. Runs were executed on Kaggle CPU kernels (`kaggle/`), sharded over images, and merged (`experiments/merge.py`); the merged file was checked for completeness (56,784 rows, 1,560 sigma estimates, no duplicates, no NaN/inf).

## 3. Noise models *(Part A)*

**AWGN:** `z = x + N(0, sigma^2)`, E[z] = x, Var(z) = sigma^2 everywhere.

**Poisson-Gaussian** (`noise/poisson_gaussian.py`):

    z = alpha * Poisson(x / alpha) + N(0, sigma_r^2),   alpha = 1 / peak
    E[z | x] = x,   Var(z | x) = alpha * x + sigma_r^2

The variance is affine in the signal: dark pixels are much less noisy than bright ones, and at low counts the distribution is discrete and right-skewed (at peak 1 a pixel of value x receives on average x <= 1 photons; for x < ln 2 the *median* photon count is 0). Statistical tests (`tests/test_noise_stats.py`) confirm mean and variance on flat patches for every setting.

**What the AWGN methods are told.** Rule A (oracle sigma_eq), rule B (`skimage.restoration.estimate_sigma`, the MAD of the finest diagonal wavelet band of z) and rule C (sigma_r, floored at 1/255). T9 shows that the blind estimate is 5-18 % *below* sigma_eq (ratio 0.82 at peak 1, 0.95 at peak 30): the MAD is a median-based estimator and, on heteroscedastic noise, it tracks the typical rather than the root-mean-square noise level. Rule C ignores shot noise and is off by a factor 3 to 170.

## 4. The Generalized Anscombe Transform *(Part A)*

The GAT (`noise/gat.py`) stabilises the variance:

    f(z) = (2 / alpha) * sqrt(alpha * z + (3/8) alpha^2 + sigma_r^2)

so that Var(f(z) | x) is approximately 1 for every x. Three inverses are implemented:

* **algebraic**: solve f(z) = f_hat. Simple but biased at low counts, because E[f(z)] != f(E[z]) for a non-linear f;
* **closed-form approximation of the exact unbiased inverse** (Makitalo and Foi 2013), used by the VST arm;
* **exact unbiased inverse**: numerical inversion of the tabulated E[f(z) | lambda] (cached interpolation table).

Tests (`tests/test_gat.py`) verify unit variance on flat patches (except at the lowest counts, where no transform can fully stabilise Poisson data), the round trip and the bias curves of the three inverses. **VST pipeline:** `f = GAT(z)`, `f_hat = denoise(f, sigma = 1, clip = False)`, `x_hat = clip(inverse(f_hat), 0, 1)`. The denoiser is told sigma = 1 because the stabilised noise has unit variance; window sizes use the *relative* level 1 / (f(1) - f(0)) (computed from alpha and sigma_r only), so the same parameter policy works in both domains.

---

## 5. Denoisers and parameter policy *(Part B)*

All methods share one entry point `denoise(method, z, params)` (`denoisers/api.py`), reflect-padded borders, float64 output, and one clipping step.

| Method | Implementation | Parameters driven by sigma |
|---|---|---|
| mean | `scipy.ndimage.uniform_filter` | window size |
| Gaussian | `scipy.ndimage.gaussian_filter` | kernel std (pixels) |
| median | `scipy.ndimage.median_filter` | window size |
| Wiener | `scipy.signal.wiener` (reflect-padded) | window size, noise variance sigma^2 |
| wavelet | `skimage.restoration.denoise_wavelet`, soft, BayesShrink, db4 | noise std sigma |
| NLM | `skimage.restoration.denoise_nl_means`, 5x5 patches, search radius 6, fast mode | h = k(sigma) sigma, distance correction 2 sigma^2 |
| BM3D | `bm3d.bm3d` (Makinen, Azzari, Foi), all stages | sigma_psd = sigma |

**Parameter policy** (`denoisers/policy.py`). As fixed by the protocol, the mapping sigma -> parameters is tuned **only on matched AWGN** (Set12, `python -m analysis.tune_policy`) at 9 levels from 5 to 150/255 and then **frozen** for every arm, so no arm is tuned on its own noisy data. The grid extends to 150/255 because sigma_eq reaches about 170/255 at peak 1. The tuned table (`results/policy_tuning_best.md`):

| s255 | 5 | 10 | 15 | 25 | 35 | 50 | 75 | 100 | 150 |
|---|---|---|---|---|---|---|---|---|---|
| mean window | 3 | 3 | 3 | 3 | 3 | 5 | 7 | 7 | 11 |
| median window | 3 | 3 | 3 | 3 | 5 | 5 | 7 | 9 | 11 |
| Gaussian kernel std | 0.5 | 0.5 | 0.75 | 1.0 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 |
| Wiener window | 3 | 3 | 5 | 5 | 5 | 7 | 9 | 9 | 9 |
| NLM h / sigma | 0.8 | 0.8 | 0.8 | 0.6 | 0.6 | 0.6 | 0.6 | 0.8 | 1.2 |

Window sizes take the value of the nearest tuned level; kernel width and h/sigma are interpolated. For the wavelet, BayesShrink + db4 was best at every level up to 50/255 and is fixed (the sym8 default collapses at high sigma on 256x256 images). BM3D uses its own design rule sigma_psd = sigma.

## 6. Metrics *(Part B)*

* **PSNR** and **SSIM** (`skimage.metrics`, data range 1, default 7x7 SSIM window) against the clean image.
* **Runtime** per call (`time.perf_counter`), measured on one Kaggle CPU thread.
* **Method noise** r = z - x_hat (Buades, Coll, Morel) and its statistics (`metrics/method_noise.py`): energy ratio mean(r^2)/mean(n^2) (1 = removed exactly as much energy as the noise has), correlation with the true noise, *edge correlation* between the local energy of r and the clean-image gradient magnitude (structure removed with the noise) and *signal leak* = share of the method-noise energy that is estimation error.

## 7. Results *(Part B)*

### 7.1 Matched AWGN baseline (T1, F1)

| PSNR (dB) | mean | Gauss | median | Wiener | wavelet | NLM | BM3D | BM3D published |
|---|---|---|---|---|---|---|---|---|
| Set12, 15 | 27.52 | 28.72 | 27.80 | 29.59 | 29.42 | 31.20 | **32.39** | 32.37 |
| Set12, 25 | 26.02 | 26.49 | 25.45 | 26.75 | 26.83 | 28.66 | **30.02** | 29.97 |
| Set12, 50 | 23.28 | 23.94 | 22.69 | 23.32 | 23.58 | 24.97 | **26.76** | 26.72 |
| BSD68, 15 | 27.02 | 28.26 | 26.90 | 29.33 | 28.99 | 30.07 | **31.15** | 31.07 |
| BSD68, 25 | 25.59 | 26.12 | 24.90 | 26.53 | 26.29 | 27.72 | **28.62** | 28.57 |
| BSD68, 50 | 23.11 | 23.77 | 22.46 | 23.39 | 22.85 | 24.58 | **25.69** | 25.62 |

Our BM3D is within 0.02-0.08 dB of the published values (Zhang et al., TIP 2017) at all six points, which validates the noise generation, the metrics and the harness end to end. The ordering BM3D > NLM > Wiener/wavelet > Gaussian > mean/median is the expected one.

### 7.2 Mismatch penalty (T3, F2, F3, F6)

Mean PSNR(X0) - PSNR(MM-A) in dB, i.e. the loss caused only by the signal-dependent shape of the noise:

| method | peak 1 | peak 2 | peak 5 | peak 10 | peak 30 | mean | worst setting |
|---|---|---|---|---|---|---|---|
| mean | -0.03 | -0.01 | -0.02 | -0.02 | -0.03 | -0.02 | -0.01 |
| Gaussian | -0.04 | -0.02 | -0.02 | -0.02 | -0.03 | -0.02 | -0.01 |
| wavelet | -0.01 | -0.01 | +0.01 | +0.04 | +0.09 | +0.02 | +0.10 |
| NLM | +0.59 | +0.93 | +1.53 | +1.40 | +1.11 | +1.11 | +1.56 |
| BM3D | +2.29 | +1.65 | +1.14 | +0.92 | +0.72 | +1.35 | +2.30 |
| Wiener | +2.31 | +2.26 | +1.85 | +1.43 | +0.88 | +1.75 | +2.32 |
| median | +10.95 | +5.87 | +1.71 | +0.53 | +0.10 | +3.83 | +11.29 |

* **Linear filters are immune.** For a linear filter the expected MSE is bias^2 plus a weighted sum of the pixel variances, so it depends on the noise only through its average variance, which X0 and MM-A share by construction. The measured penalty is -0.02 dB, with the sign split roughly 40/60 over images, i.e. zero within noise. This is a useful built-in check of the experimental design.
* **Wavelet BayesShrink is almost immune** (<= 0.1 dB). Its sub-band thresholds sigma^2/sigma_x depend on the global level only, and soft thresholding of large coefficients is close to linear.
* **Adaptive and non-local methods pay 1-2 dB.** Wiener, NLM and BM3D adapt to local statistics using one global sigma: in bright regions the true variance exceeds sigma_eq^2 (under-smoothing, residual noise), in dark regions it is smaller (over-smoothing, lost detail). Wiener and BM3D suffer most at low peaks, where the variance range across the image is widest; NLM peaks at moderate counts. 99-100 % of the individual image/setting pairs show a positive penalty for these three methods.
* **The median filter breaks down at low counts.** At peak 1 the median of the photon counts of a pixel with x < ln 2 is 0: the median estimates the *median* of a skewed distribution, not its mean, and the output is strongly biased towards black (MM-A 8.3 dB vs X0 19.3 dB). The effect vanishes as the Poisson distribution becomes symmetric (0.10 dB at peak 30).

SSIM (T6) gives the same ordering: the penalty is zero or slightly negative for mean, Gaussian and wavelet and positive for median (0.068), BM3D (0.057), NLM (0.033) and Wiener (0.026).

### 7.3 Effect of the GAT (T4, F4)

| method | VST gain, mean (dB) | peak 1 | peak 30 | remaining gap X0 - VST |
|---|---|---|---|---|
| Wiener | **+2.14** | +3.56 | +0.82 | -0.40 |
| BM3D | **+1.17** | +1.91 | +0.70 | +0.18 |
| NLM | **+0.98** | +0.55 | +1.09 | +0.13 |
| median | +0.16 | +0.11 | -0.17 | +3.68 |
| mean | -0.00 | -0.03 | -0.03 | -0.02 |
| wavelet | -0.07 | -0.05 | +0.05 | +0.09 |
| Gaussian | -0.08 | -0.03 | -0.06 | +0.05 |

* For **Wiener, NLM and BM3D the GAT recovers essentially the whole penalty**: the remaining gap to the Gaussian control is 0.13-0.18 dB for NLM and BM3D, and Wiener after the VST is even 0.4 dB *better* than on the Gaussian control (the stabilised data are closer to the stationary noise its local estimator assumes, and the inverse GAT adds a mild signal-dependent shrinkage).
* For the methods that had no penalty (mean, Gaussian, wavelet) the GAT is neutral to slightly harmful (-0.1 dB): the non-linear forward/inverse pair adds a small bias for nothing.
* **The GAT cannot repair the median.** The median commutes with any monotone transform, median(f(z)) = f(median(z)), so stabilising the variance does not remove the skewness bias (gap to X0 still 3.7 dB on average). Order-statistic filters need a mean-based (or mid-quantile-corrected) estimator for photon-limited data, not a VST.

### 7.4 Practical noise levels (T5, T9)

| method | penalty vs X0, oracle sigma (MM-A) | blind sigma (MM-B) | read noise only (MM-C) |
|---|---|---|---|
| mean | -0.02 | 0.10 | 2.92 |
| Gaussian | -0.02 | 0.03 | 7.43 |
| median | 3.83 | 3.87 | 5.23 |
| Wiener | 1.75 | 3.13 | 9.69 |
| wavelet | 0.02 | 1.44 | 8.91 |
| NLM | 1.11 | 2.19 | 11.17 |
| BM3D | 1.35 | 2.69 | 12.37 |

The blind estimate under-estimates the level (T9), which costs a further 1.0-1.4 dB for the sigma-driven methods (wavelet, NLM, Wiener, BM3D) and almost nothing for mean, Gaussian and median (<= 0.12 dB), whose window or kernel changes little with a 10-20 % lower sigma. Ignoring shot noise (MM-C) is catastrophic (3-12 dB); at peak 1 the output stays below 14 dB for every method. In practice, a method used directly on PG data is therefore 2-3 dB below what the same total variance would allow, while the VST pipeline needs only alpha and sigma_r (sensor calibration), not the image-dependent sigma_eq.

### 7.5 Method noise (`results/method_noise_summary.md`, figure `results/figures/method_noise_01.png`)

Method-noise statistics (section 6) for Set12, three settings (AWGN 25/255; PG peak 2 and peak 10 with read noise 5/255), arms M0, X0, MM-A and VST. Mean over the 12 images; the X0 / MM-A / VST columns are at PG peak 2.

| Method | energy ratio X0 / MM-A / VST | mean of r (bias) X0 / MM-A / VST | signal leak X0 / MM-A / VST |
|---|---|---|---|
| mean | 1.01 / 1.01 / 1.02 | 0.000 / 0.000 / 0.004 | 0.039 / 0.039 / 0.039 |
| Gaussian | 0.99 / 0.99 / 1.00 | 0.000 / 0.000 / 0.004 | 0.034 / 0.034 / 0.034 |
| median | 1.02 / **1.13** / 1.11 | 0.000 / **0.103** / 0.032 | 0.043 / **0.125** / 0.112 |
| Wiener | 0.87 / **0.75** / 1.01 | 0.000 / 0.005 / 0.003 | 0.053 / **0.097** / 0.039 |
| wavelet | 0.97 / 0.97 / 0.98 | 0.000 / 0.001 / 0.002 | 0.059 / 0.060 / 0.061 |
| NLM | 0.94 / **0.91** / 1.01 | 0.000 / 0.013 / 0.005 | 0.039 / 0.047 / 0.041 |
| BM3D | 0.95 / **0.89** / 0.98 | 0.001 / 0.018 / 0.007 | 0.026 / 0.036 / 0.026 |

The statistics explain the PSNR results mechanism by mechanism:

* **Linear filters** (mean, Gaussian) and **BayesShrink** remove the same energy and leak the same signal under X0 and MM-A. Their method noise is the same whether the noise is Gaussian or Poisson-Gaussian, which is why their penalty is zero.
* **Wiener, NLM and BM3D under mismatch remove too little noise.** Their energy ratio falls from 0.87-0.95 (X0) to 0.75-0.91 (MM-A). One global sigma_eq is too small for the bright, noisy regions, where the shot noise is larger, and the noise left there is what costs PSNR. The GAT restores the energy ratio to 0.98-1.01, and Wiener's signal leak drops from 0.097 to 0.039. This is the +1 to +2 dB VST gain of section 7.3.
* **The median is biased.** Its residual has a mean of +0.103 (about 26 grey levels) at peak 2. The sample median of skewed Poisson noise lies below the mean, so the filter systematically darkens the image, and its signal leak is three times the X0 value. The GAT reduces the bias to 0.032 but does not remove it, because the median of the transformed noise is still not its mean. This is why the median's VST gain is only +0.16 dB.
* **Pictures** (`results/figures/method_noise_01.png`, camera image, peak 2): under X0 the residuals look like uniform noise with faint edges. Under MM-A and VST the residual of every method shows the camera-man silhouette. That pattern is the signal-dependent *noise* itself (the dark coat has fewer photons, hence less noise), not removed signal. For the same reason the edge-correlation statistic is not comparable between X0 and PG settings, and we do not rank methods on it there. Only the median residual has a visibly shifted grey level, which is its bias.
* At AWGN 25/255 (M0) the ordering matches the PSNR ranking: BM3D has the lowest signal leak (0.12) and the highest noise correlation (0.95), and the linear filters leak 0.25-0.26 with strong edge correlation (0.45-0.52, removed edges).

### 7.6 Inverse GAT ablation and repeat variance (T10, T11, F7)

**Inverse GAT (T10, F7).** Set12, all PG settings and all 7 methods, VST pipeline with three inverses (mean PSNR, dB):

| peak | closed-form (used) | algebraic | exact unbiased |
|---|---|---|---|
| 1 | 17.49 | 14.65 | 17.48 |
| 2 | 19.75 | 17.28 | 19.75 |
| 5 | 21.98 | 20.63 | 22.00 |
| 10 | 23.48 | 22.88 | 23.49 |
| 30 | 25.81 | 25.67 | 25.81 |

The naive algebraic inverse is biased at low counts and loses 2.8 dB at peak 1 (0.14 dB at peak 30). The closed-form approximation of the exact unbiased inverse is within 0.02 dB of the exact inverse at every peak. This confirms the choice of the closed-form inverse for the main benchmark and agrees with Makitalo and Foi.

**Repeat variance (T11).** Set12 was rerun with 3 independent noise draws (19,656 rows). The PSNR of a single image and arm varies by 0.01-0.12 dB across draws (std). The per-method mean penalty and VST gain vary by at most 0.006 dB across repeats, and repeat 0 matches the 3-repeat mean within 0.006 dB. For example, BM3D penalty 0.898 ± 0.004 dB, Wiener VST gain 1.938 ± 0.006 dB, median penalty 3.740 ± 0.004 dB. These are two to three orders of magnitude below the effects being compared, so a single repeat is sufficient for the main benchmark.

### 7.7 Runtime (T7, F5)

Mean seconds per call on one Kaggle CPU thread (Kodak24, 500x500, direct): mean 0.011, Gaussian 0.025, wavelet 0.061, Wiener 0.10, median 0.62, NLM 1.6, BM3D 30.7. The VST adds only the two element-wise transforms (+0.02-0.3 s). BM3D accounted for 49 of the 53 CPU-hours of the benchmark. (On a multi-core laptop, BM3D's internal threading brings it to about 2.6 s per Kodak image.)

## 8. Decision guide *(Part B)*

Generated from the benchmark (`results/phase2/decision_guide.md`), PSNR averaged over all images and read-noise levels:

| Regime | Best | Ranking with the VST pipeline |
|---|---|---|
| photon-starved (peak 1-2) | **BM3D + VST, 21.75 dB** | BM3D 21.75 > Gaussian 21.00 > NLM 20.74 > mean 20.61 > Wiener 20.31 > wavelet 17.68 > median 11.53 |
| moderate (peak 5-10) | **BM3D + VST, 25.05 dB** | BM3D 25.05 > NLM 23.61 > Gaussian 23.14 > Wiener 22.64 > mean 22.53 > wavelet 22.03 > median 21.20 |
| near-Gaussian (peak 30) | **BM3D + VST, 28.05 dB** | BM3D 28.05 > NLM 27.00 > Gaussian 25.49 = wavelet 25.49 > Wiener 25.47 > mean 24.83 > median 23.90 |

**When to trust each method on Poisson-Gaussian data**

* **BM3D**: best in every regime, but loses 1.4 dB on average (2.3 dB at peak 1) if applied directly. *Always use it behind the GAT* (+1.2 dB, within 0.2 dB of its Gaussian-noise performance). The only drawback is runtime.
* **NLM**: second best above peak 5; penalty 1.1 dB; *use with the GAT* (+1.0 dB).
* **Wiener**: most sensitive of the adaptive filters to the noise shape and to a wrong sigma (3.1 dB with a blind estimate). *Never use it directly on PG data*; with the GAT it gains 2.1 dB (22.3 dB overall, still 0.6 dB below the plain Gaussian filter).
* **Gaussian and mean filters**: completely robust to the noise shape (penalty 0), need no VST and are very cheap. At peak 1-2 the Gaussian filter is second only to BM3D + VST. They remain the weakest at moderate and high counts because they blur edges.
* **Wavelet (BayesShrink)**: robust to the noise shape (penalty <= 0.1 dB), no VST needed, but sensitive to the blind sigma estimate (-1.4 dB) and weak at very low counts.
* **Median**: *do not use on photon-limited data* below peak about 10. Its bias at low counts is not fixed by the GAT; it is acceptable only near the Gaussian regime (peak 30, penalty 0.1 dB).
* **Noise level**: never set sigma from the sensor read noise alone (MM-C loses 3-12 dB). If the sensor's alpha and sigma_r are known, prefer the VST; if only a blind estimate is available, expect an extra 1-1.5 dB loss with the direct pipeline.

---

## 9. Conclusion *(joint)*

Noise-model mismatch is not a uniform effect. It depends on *how* a method uses its noise-level parameter. Methods that only average linearly (mean, Gaussian) or threshold with a global rule (BayesShrink) are, to measurement precision, unaffected by the shape of Poisson-Gaussian noise once they know its average level. Methods that compare local statistics or patch distances with a global sigma (Wiener, NLM, BM3D) lose 1-2 dB, and the median filter, an order statistic, fails badly at low counts. The Generalized Anscombe Transform recovers almost all of the loss of the adaptive methods, but it is not a universal fix: it is useless for linear filters and cannot repair estimators that are biased by skewness. The single best practice is BM3D after a GAT computed from the calibrated sensor parameters.

## 10. Limitations and future work *(joint)*

* **Oracle level.** The headline arm uses sigma_eq computed from the clean image, which isolates the noise shape but is not available in practice; MM-B quantifies the realistic case.
* **Grayscale only.** Colour and cross-channel correlations (CBSD68) are left out to isolate the noise model.
* **Synthetic noise.** Real sensors add fixed-pattern noise, clipping and demosaicing; datasets with real noise (SIDD, DND) were deliberately excluded to keep the controlled design.
* **VST on AWGN data** (applying the GAT when the noise is in fact Gaussian) is out of scope (protocol decision 4).
* **Parameter policy.** Tuned once on matched AWGN Set12 and frozen; a policy tuned for PG data could narrow the gaps, but would no longer measure the mismatch of an AWGN-tuned method.
* **One repeat** per setting in the main benchmark, justified by the Set12 repeat study (section 7.6).
* **Runtime** numbers are single-threaded Kaggle CPU times and are only comparable among themselves.

## 11. Cross-review *(joint)*

* **Part B reviewed Part A.** The harness pairs the noise correctly (one draw per image, setting and repeat, shared by MM-A/B/C and VST; X0 has its own reproducible stream). The GAT range passed to the policy uses only alpha and sigma_r, never the noisy data. The merged benchmark is complete (56,784 = 104 x 546 rows, 1,560 estimate rows, no duplicates or NaN). The design check holds: linear filters show zero mismatch penalty, as theory requires. The BM3D matched-AWGN numbers reproduce the literature within 0.08 dB.
* **Part A reviewed Part B.** All seven methods go through one entry point with validated parameter names (unknown keys raise). The policy is tuned only on matched AWGN and frozen before any PG run. The VST call uses `clip=False` in the GAT domain and clips once after the inverse. The method-noise statistics are covered by unit tests (perfect denoiser: energy ratio 1, noise correlation 1, signal leak 0; over-smoothing: edge correlation > 0.3). The decision guide is generated from the CSV, not written by hand.
* **Reproducibility.** `python -m pytest` passes (the integration test covers all 7 methods, AWGN and PG, direct and VST). `kaggle/` reruns the full benchmark, and `python -m analysis.phase2_report` regenerates every table and figure from the CSVs.

## References

1. M. Makitalo and A. Foi, "Optimal inversion of the generalized Anscombe transformation for Poisson-Gaussian noise," IEEE TIP 22(1), 2013.
2. K. Dabov, A. Foi, V. Katkovnik, K. Egiazarian, "Image denoising by sparse 3-D transform-domain collaborative filtering," IEEE TIP 16(8), 2007.
3. A. Buades, B. Coll, J.-M. Morel, "A non-local algorithm for image denoising," CVPR 2005.
4. S. G. Chang, B. Yu, M. Vetterli, "Adaptive wavelet thresholding for image denoising and compression," IEEE TIP 9(9), 2000.
5. D. L. Donoho and I. M. Johnstone, "Ideal spatial adaptation by wavelet shrinkage," Biometrika 81(3), 1994.
6. K. Zhang, W. Zuo, Y. Chen, D. Meng, L. Zhang, "Beyond a Gaussian denoiser: residual learning of deep CNN for image denoising," IEEE TIP 26(7), 2017.
7. Y. Makinen, L. Azzari, A. Foi, "Collaborative filtering of correlated noise: exact transform-domain variance for improved shrinkage and patch matching," IEEE TIP 29, 2020 (bm3d package).
