// Final project report (Typst). Build: typst compile report.typ   (or use the Tinymist extension in VS Code).
// Figures are read from report/figures/. The bibliography is report/refs.yml.

#set document(title: "Robustness of Classical Image Denoising Under Noise-Model Mismatch", author: ("Kiran R", "Roshan K"))
#set page(paper: "a4", margin: 2.5cm, numbering: "1")
#set text(font: "New Computer Modern", size: 11pt, lang: "en")
#set par(justify: true, leading: 0.65em, spacing: 1em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set block(above: 1.6em, below: 0.9em)
#show heading.where(level: 2): set block(above: 1.3em, below: 0.7em)
#set math.equation(numbering: "(1)", supplement: [Eq.])
#show figure: set block(breakable: false, above: 1.2em, below: 1.2em)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: set text(size: 9.5pt)
#show link: set text(fill: rgb("#1a4f8b"))
#show raw.where(block: false): set text(size: 0.92em)
#set table(stroke: none, inset: (x: 5pt, y: 3.5pt))
#set list(indent: 0.8em, spacing: 0.7em)

// Section number only (no word "Section"), for "Section 3".
#let sn(l) = ref(l, supplement: none)
// Table rules in booktabs style.
#let hl = table.hline(stroke: 0.9pt)
#let mid = table.hline(stroke: 0.45pt)

// ------------------------------------------------------------------ title
#align(center)[
  #text(size: 19pt, weight: "bold")[Robustness of Classical Image Denoising \ Under Noise-Model Mismatch]
  #v(0.4em)
  #text(size: 13pt)[AWGN versus Poisson-Gaussian noise, with and without the Generalized Anscombe Transform]
  #v(1em)
  #text(size: 12pt)[Kiran R (2023113002) #h(1.5em) Roshan K (2023102061)]
  #v(0.3em)
  Digital Image Processing course project \ December 2026
]

#v(1.2em)
#block(inset: (x: 1.2cm))[
  #align(center)[*Abstract*]
  #set par(justify: true)
  Classical denoisers are designed and tuned for additive white Gaussian noise (AWGN), but real sensors produce Poisson-Gaussian (PG) noise, whose variance depends on the signal. We measure how much seven classical methods (mean, Gaussian, median, Wiener, wavelet soft-thresholding, Non-Local Means and BM3D) lose when they are applied to PG data, and how much of that loss the Generalized Anscombe Transform (GAT) recovers. The benchmark uses 104 images (Set12, Kodak24, BSD68), 3 AWGN levels, 15 PG settings (peak 1 to 30, read noise 0 to 10/255), six experimental arms and 56,784 denoiser runs. To separate the cases where the noise is stronger from the cases where the noise has the wrong shape, every PG case is paired with an AWGN control of exactly the same average variance. The mean and Gaussian filters and wavelet BayesShrink show no measurable penalty (≤ 0.1 dB). Wiener, NLM and BM3D lose 1.1 to 1.8 dB on average (up to 2.3 dB). The median filter collapses at low photon counts (11 dB at peak 1). The GAT recovers almost all of the loss for Wiener, NLM and BM3D, but cannot repair the median. A blind noise-level estimate costs a further 1 to 1.4 dB when the method is used directly. BM3D after the GAT is the best method in every regime we tested.
]

#v(1em)
#outline(depth: 2)
#pagebreak()

// ------------------------------------------------------------------ 1
= Introduction <sec:intro>

Most denoising methods are derived, tuned and benchmarked under one noise model, additive white Gaussian noise (AWGN):
$ z = x + n, quad n ~ cal(N)(0, sigma^2), $ <eq:awgn>
where $x$ is the clean image, $z$ the noisy observation and $sigma$ the noise standard deviation. In this model the noise has the same strength at every pixel and is independent of the image content.

Photon-limited imaging does not follow this model. Low-light photography, fluorescence microscopy, astronomy, medical imaging and small smartphone sensors all count photons. The number of photons that reach a pixel is Poisson distributed, so bright pixels are noisier than dark ones, and when only a few photons are counted the noise is also skewed. The read-out electronics then add a Gaussian component. This is called Poisson-Gaussian (PG) noise, and we describe it precisely in Section #sn(<sec:noise>).

A denoiser that was designed for AWGN is therefore often used on data with a different noise shape. This project asks three questions:

#block(inset: (left: 1.5em))[
  #set enum(indent: 0.5em)
  + _How much does an AWGN-designed classical denoiser lose on Poisson-Gaussian data?_
  + _Which methods can still be trusted on such data?_
  + _Does stabilising the variance first help?_
]

Two ways of using an AWGN denoiser on PG data are compared. In the _direct_ pipeline the denoiser is applied to the noisy image with a single noise level. In the _VST_ pipeline a variance-stabilising transform, the Generalized Anscombe Transform (GAT) of Mäkitalo and Foi @makitalo2013, first turns the noise into approximately unit-variance Gaussian noise. The AWGN denoiser is applied in that domain and the result is transformed back.

The main design choice of the study is a _paired control_. A PG image is noisier than an AWGN image of the same nominal level, so a drop in PSNR could simply mean "more noise". For every PG case we therefore also build an AWGN case with exactly the same overall average noise variance. Any additional loss on the PG case is caused by the shape of the noise and not by its strength.

*Contributions.*
- A controlled benchmark of seven classical denoisers on 104 images, with 56,784 paired runs and a documented protocol for what "tuned for AWGN, tested on PG" means (Sections #sn(<sec:setup>) to #sn(<sec:protocol>)).
- A measurement of the mismatch penalty and of the gain from the GAT for each method (Sections #sn(<sec:penalty>) and #sn(<sec:vst>)), and of the extra cost of estimating the noise level blindly (Section #sn(<sec:practical>)).
- A method-noise analysis that explains each result mechanism by mechanism (Section #sn(<sec:methodnoise>)), an ablation of the inverse GAT and a repeat-variance study (Section #sn(<sec:ablation>)).
- A decision guide that says which method and pipeline to use in which regime (Section #sn(<sec:guide>)).

// ------------------------------------------------------------------ 2
= Noise models and the Generalized Anscombe Transform <sec:noise>

== Poisson-Gaussian noise

A sensor with gain $alpha$ turns a pixel whose clean intensity is $x in [0, 1]$ into
$ z = alpha dot "Poisson"(x / alpha) + cal(N)(0, sigma_r^2), quad alpha = 1 / "peak". $ <eq:pg>
The _peak_ is the expected photon count at the brightest pixel ($x = 1$). A small peak means few photons and strong shot noise. The read-noise standard deviation $sigma_r$ is the Gaussian part added by the electronics. The mean and variance of the observation are
$ bb(E)[z | x] = x, quad "Var"(z | x) = alpha x + sigma_r^2. $ <eq:pgvar>
The noise is unbiased, but its variance is an affine function of the signal: dark pixels are much cleaner than bright ones. AWGN is the special case where the variance is a constant.

@fig:noiseexamples shows what this looks like. At low peaks the PG noise is clearly stronger in the bright background than in the dark coat, while AWGN is uniform over the picture. @fig:variance (left) plots the noise standard deviation against intensity from simulated flat patches: it follows $sqrt(alpha x + sigma_r^2)$ closely, whereas AWGN is a horizontal line.

#figure(
  image("figures/noise_examples.png", width: 100%),
  caption: [One Set12 image under AWGN and under Poisson-Gaussian noise with read noise $sigma_r = 5\/255$ and decreasing peak. Images are clipped to $[0, 1]$ for display and for the PSNR shown here, so these values can differ slightly from the unclipped input PSNR in @tab:inputpsnr.],
) <fig:noiseexamples>

== Why the shape of the noise matters beyond its strength

When only a few photons are counted, the Poisson distribution is discrete and skewed to the right. @fig:medianbias shows the photon count of a dark pixel that expects 0.4 photons: most of the time the count is exactly 0, so the _median_ is 0 although the _mean_ is 0.4. For a pixel that expects 3 photons the two are close. This matters later, because a median filter estimates the median of the local noisy values and not their mean.

#figure(
  image("figures/median_bias.png", width: 75%),
  caption: [Distribution of the photon count for a pixel that expects 0.4 photons (left) and 3 photons (right). With few photons the median (dashed) is far below the mean (solid red).],
) <fig:medianbias>

== The Generalized Anscombe Transform

A variance-stabilising transform is a function $f$ such that $f(z)$ has roughly the same noise standard deviation whatever the value of $x$. For PG noise the GAT is
$ f(z) = 2 / alpha sqrt(alpha z + 3/8 alpha^2 + sigma_r^2), $ <eq:gat>
and $"Var"(f(z) | x) approx 1$ for every $x$. @fig:variance (right) confirms this on simulated data. The stabilisation is accurate for peaks of 10 and above and degrades for dark pixels at very low peaks, where no transform can fully stabilise Poisson data.

#figure(
  image("figures/variance_vs_intensity.png", width: 95%),
  caption: [Left: noise standard deviation of the PG observation against clean intensity (lines: theory, markers: simulation on flat $300 times 300$ patches, $sigma_r = 5\/255$). The dashed line is AWGN with $sigma = 25\/255$. Right: standard deviation of $f(z)$ after the GAT.],
) <fig:variance>

After the GAT the data look like AWGN with $sigma = 1$, so any AWGN denoiser can be applied. The result $hat(f)$ must then be mapped back to the intensity domain. Because $f$ is non-linear, $bb(E)[f(z)] != f(bb(E)[z])$ and simply inverting @eq:gat gives a biased estimate. We implemented three inverses:
- the _algebraic_ inverse, which solves $f(z) = hat(f)$ directly and is biased at low counts;
- the _closed-form approximation_ of the exact unbiased inverse of Mäkitalo and Foi @makitalo2013, used in the main benchmark;
- the _exact unbiased_ inverse, obtained numerically by inverting the tabulated function $bb(E)[f(z) | lambda]$ (used as a reference in Section #sn(<sec:ablation>)).

The complete *VST pipeline* is: compute $f = "GAT"(z)$ from the known $alpha$ and $sigma_r$; denoise $f$ with the AWGN method told that $sigma = 1$ (and without clipping, because $f$ is not in $[0, 1]$); apply the inverse; clip to $[0, 1]$ once at the end. Unit tests check the variance stabilisation, the round trip and the bias curves of the three inverses.

// ------------------------------------------------------------------ 3
= Data and noise settings <sec:setup>

*Datasets.* We use three standard test sets of clean images. Only clean images are used; all noise is synthesised by our own code, so the ground truth is exact. Datasets that already contain real noise (SIDD, DND) were deliberately excluded because they would break the controlled design. Images are converted to grayscale and stored as `float64` in $[0, 1]$.

#figure(
  table(
    columns: 4, align: left,
    hl,
    [Dataset], [Images], [Size], [Role],
    mid,
    [Set12], [12], [$256 times 256$], [development, parameter tuning, sanity checks, ablations],
    [Kodak24], [24], [$500 times 500$ (FFDNet crop, gray)], [main benchmark],
    [BSD68], [68], [$481 times 321$], [confirmation on a larger and more varied set],
    hl,
  ),
  caption: [Datasets. The three sets together give 104 images. Download links are listed in Section #sn(<sec:avail>).],
) <tab:data>

*Noise grid.* The AWGN levels are $sigma in {15, 25, 50} \/ 255$. The PG grid combines five peaks, ${1, 2, 5, 10, 30}$, with three read-noise levels, $sigma_r in {0, 5, 10} \/ 255$, giving 15 settings. They run from extremely photon-starved (peak 1) to nearly Gaussian (peak 30). @tab:inputpsnr gives the PSNR of the noisy input and the average equal-variance level $sigma_"eq"$ that Section #sn(<sec:protocol>) defines. At peak 1 the input PSNR is only 3.7 dB, which is a very hard case.

#figure(
  table(
    columns: 3, align: (right, center, center),
    hl,
    [Peak], [Noisy input PSNR (dB)], [Mean $sigma_"eq"$ (8-bit units)],
    mid,
    [1], [3.7], [168],
    [2], [6.7], [119],
    [5], [10.6], [75],
    [10], [13.6], [54],
    [30], [18.3], [31],
    hl,
  ),
  caption: [Noisy-input PSNR for PG noise at $sigma_r = 5\/255$ (the three read-noise levels differ by at most 0.4 dB), and the average equal-variance noise level over all images and read-noise levels.],
) <tab:inputpsnr>

*Reproducibility.* Every noisy image is drawn from its own random generator, seeded by the base seed (2026), the image name, the noise setting and the repeat index. The noise is drawn _once_ per image and setting and shared by all methods and all PG arms, so all comparisons are paired. Noise is never clipped, because clipping would bias $bb(E)[z]$ and break the GAT theory. Denoiser outputs are clipped to $[0, 1]$ once before the metrics are computed. Statistical tests confirm the mean and variance of the generated noise on flat patches for every setting.

// ------------------------------------------------------------------ 4
= Denoisers and parameter policy <sec:denoisers>

== The seven methods

All methods go through one entry point, `denoise(method, z, params)`, with reflect-padded borders and float64 output. Unknown parameter names raise an error, so a typo cannot silently fall back to defaults. @tab:methods lists the methods, the implementation used and the parameter through which each one uses the noise level $sigma$.

#figure(
  text(size: 9.5pt, table(
    columns: (auto, 1fr, auto), align: left,
    hl,
    [Method], [Idea and implementation], [Parameters driven by $sigma$],
    mid,
    [Mean], [Box average over a window (`scipy.ndimage.uniform_filter`)], [window size],
    [Gaussian], [Weighted average with a Gaussian kernel (`gaussian_filter`)], [kernel std (pixels)],
    [Median], [Median of the window (`median_filter`)], [window size],
    [Wiener], [Local adaptive shrinkage towards the local mean using the local variance and a noise variance (`scipy.signal.wiener`)], [window size, noise variance $sigma^2$],
    [Wavelet], [Soft thresholding of wavelet coefficients @donoho1994, BayesShrink rule @chang2000, db4 (`skimage.restoration.denoise_wavelet`)], [noise std $sigma$],
    [NLM], [Average of pixels whose surrounding patches look similar @buades2005; $5 times 5$ patches, search radius 6, fast mode (`denoise_nl_means`)], [filtering strength $h = k(sigma) dot sigma$],
    [BM3D], [Groups similar patches, filters them jointly in a 3D transform domain, two stages @dabov2007 (`bm3d` @makinen2020)], [`sigma_psd` $= sigma$],
    hl,
  )),
  caption: [The denoisers. The mean, Gaussian and median filters have no noise parameter of their own, but we let their window or kernel grow with $sigma$ so that they can also react to a wrong noise level, like the other methods.],
) <tab:methods>

== Mapping the noise level to parameters

Every method needs a number $sigma_"assumed"$ that tells it how noisy the input is. The mapping from this number to concrete parameters (window sizes, kernel width, $h$) is the _parameter policy_. It is tuned once, *only on matched AWGN* (Set12, nine levels from 5 to 150/255, `analysis/tune_policy.py`), and then *frozen* for every experiment. No arm is ever tuned on its own noisy data. The grid goes up to 150/255 because the equal-variance level reaches about 170/255 at peak 1 (@tab:inputpsnr). @tab:policy shows the tuned values. Window sizes take the value of the nearest tuned level; kernel width and $h \/ sigma$ are interpolated. BayesShrink with db4 was the best wavelet choice at every level up to 50/255 and is fixed. BM3D uses its own rule, `sigma_psd` $= sigma$.

#figure(
  text(size: 9.5pt, table(
    columns: 10, align: (left,) + (center,) * 9,
    hl,
    [$sigma$ (8-bit)], [5], [10], [15], [25], [35], [50], [75], [100], [150],
    mid,
    [Mean window], [3], [3], [3], [3], [3], [5], [7], [7], [11],
    [Median window], [3], [3], [3], [3], [5], [5], [7], [9], [11],
    [Gaussian kernel std], [0.5], [0.5], [0.75], [1.0], [1.0], [1.5], [2.0], [2.5], [3.0],
    [Wiener window], [3], [3], [5], [5], [5], [7], [9], [9], [9],
    [NLM $h \/ sigma$], [0.8], [0.8], [0.8], [0.6], [0.6], [0.6], [0.6], [0.8], [1.2],
    hl,
  )),
  caption: [Frozen parameter policy, tuned on matched AWGN with Set12.],
) <tab:policy>

The policy depends only on the noise level _relative to the data range_. This lets the same policy work on ordinary images (range 1) and on GAT-domain data (range $f(1) - f(0)$, computed from $alpha$ and $sigma_r$ only), which is how the VST pipeline in Section #sn(<sec:protocol>) reuses it.

// ------------------------------------------------------------------ 5
= Mismatch protocol and metrics <sec:protocol>

== What the denoiser is told

On AWGN data the denoiser is given the true $sigma$. On PG data there is no single true $sigma$, because the standard deviation changes from pixel to pixel as $sqrt(alpha x + sigma_r^2)$. We therefore define three ways of choosing $sigma_"assumed"$:

/ Rule A, equal variance (oracle): $sigma_"eq" = sqrt(alpha dot "mean"(x) + sigma_r^2)$, the single global level that matches the _average_ PG noise variance of the image. It uses the clean image only to set this number; the denoiser never sees $x$. This is the best a single-level AWGN assumption can do, so any remaining loss is due to the shape of the noise and not to a wrong level. It is the headline setting.
/ Rule B, blind estimate: The estimate from `skimage.restoration.estimate_sigma`, which uses the median absolute deviation (MAD) of the finest diagonal wavelet band of the noisy image. This is what a practitioner without sensor knowledge would do.
/ Rule C, read noise only: $sigma_"assumed" = sigma_r$ (floored at $1\/255$). This is a naive lower bound for a user who knows only the Gaussian part of the sensor specification and ignores the shot noise.

== Experimental arms

For each image, noise setting and repeat we evaluate six arms (@tab:arms). The arms X0 and MM-A share the same average noise variance, differing only in the noise shape.

#figure(
  table(
    columns: 4, align: left,
    hl,
    [Arm], [Data], [Level the method is told], [Role],
    mid,
    [M0], [AWGN($sigma$)], [$sigma$], [matched baseline],
    [X0], [AWGN($sigma_"eq"$)], [$sigma_"eq"$], [equal-variance Gaussian control],
    [MM-A], [PG], [$sigma_"eq"$ (rule A)], [headline mismatch case],
    [MM-B], [PG], [blind estimate (rule B)], [practical case],
    [MM-C], [PG], [read noise only (rule C)], [naive lower bound],
    [VST], [PG], [1, in the GAT domain], [model-aware pipeline],
    hl,
  ),
  caption: [Experimental arms. X0 uses a fresh AWGN level for every image, so it is not on the 15/25/50 grid.],
) <tab:arms>

== Headline quantities and metrics

All quantities are computed per image and setting, then averaged, so they are paired.
$ "mismatch penalty" &= "PSNR"("X0") - "PSNR"("MM-A"), \
  "VST gain" &= "PSNR"("VST") - "PSNR"("MM-A"). $ <eq:penalty>
A positive penalty means the method suffers from the signal-dependent noise even though it was told the correct average level. A positive gain means the GAT helps. Methods are also ranked by their mean and worst-case penalty over the 15 PG settings (their _robustness_).

The image metrics are PSNR and SSIM (`skimage.metrics`, data range 1, default $7 times 7$ SSIM window) against the clean image, and runtime per call (`time.perf_counter`, one CPU thread). To explain the results we also use the _method noise_ $r = z - hat(x)$ of Buades et al. @buades2005, the part of the input that the denoiser removed. A good denoiser removes something that looks like noise and nothing else. Four statistics summarise it (`metrics/method_noise.py`):
- the _energy ratio_ $"mean"(r^2) \/ "mean"(n^2)$, which is 1 if the method removed exactly as much energy as the noise had, and below 1 if it left noise behind;
- the _bias_, the mean of $r$, which should be 0;
- the _signal leak_, the share of the method-noise energy that is estimation error, that is, clean signal removed along with the noise;
- the correlation of $r$ with the true noise, and the _edge correlation_ between the local energy of $r$ and the gradient of the clean image (structure removed with the noise).

== Scale of the benchmark

The full benchmark is 7 methods × 104 images × $(3 + 15 times 5) = 56,784$ runs. Of the 546 cases per image, 3 are M0, 15 are X0 and $15 times 4$ are MM-A, MM-B, MM-C and VST. We also ran three independent noise draws on Set12 (19,656 rows) and an inverse-GAT ablation on Set12. The runs cost about 53 CPU-hours, 92% of it BM3D, and were executed on Kaggle CPU kernels sharded over images and merged afterwards. The merged file was checked for completeness (56,784 rows, 1,560 noise-level estimate rows, no duplicates, no NaN or infinite values).

// ------------------------------------------------------------------ 6
= Validation on matched AWGN <sec:validation>

Before looking at any mismatch result we check that the noise generator, parameter policy, metrics and harness agree with the literature. @tab:awgn and @fig:awgn give the matched baseline M0. For BM3D we also list the values published by Zhang et al. @zhang2017.

#figure(
  text(size: 9pt, table(
    columns: 10, align: (left, left) + (right,) * 8,
    hl,
    [Set], [$sigma$], [Mean], [Gauss.], [Median], [Wiener], [Wavelet], [NLM], [BM3D], [BM3D published],
    mid,
    [Set12], [15], [27.52], [28.72], [27.80], [29.59], [29.42], [31.20], [*32.39*], [32.37],
    [Set12], [25], [26.02], [26.49], [25.45], [26.75], [26.83], [28.66], [*30.02*], [29.97],
    [Set12], [50], [23.28], [23.94], [22.69], [23.32], [23.58], [24.97], [*26.76*], [26.72],
    [BSD68], [15], [27.02], [28.26], [26.90], [29.33], [28.99], [30.07], [*31.15*], [31.07],
    [BSD68], [25], [25.59], [26.12], [24.90], [26.53], [26.29], [27.72], [*28.62*], [28.57],
    [BSD68], [50], [23.11], [23.77], [22.46], [23.39], [22.85], [24.58], [*25.69*], [25.62],
    hl,
  )),
  caption: [Matched AWGN (arm M0), mean PSNR in dB. Our BM3D is within 0.02 to 0.08 dB of the published value at all six points.],
) <tab:awgn>

#figure(
  image("figures/F1_matched_awgn.png", width: 100%),
  caption: [Matched AWGN baseline on the three datasets. The black tick on the BM3D bar marks the published value where one exists.],
) <fig:awgn>

The ordering BM3D > NLM > Wiener/wavelet > Gaussian > mean/median is the expected one, and the agreement of BM3D with published numbers validates the pipeline end to end. From here on, every difference we report is a difference between arms measured with this same, validated setup.

// ------------------------------------------------------------------ 7
= Results: the mismatch penalty <sec:penalty>

@fig:qual shows the effect on a single image before we turn to averages. The input is PG noise at peak 5 with $sigma_r = 5\/255$ (equal-variance level $sigma_"eq" approx 78\/255$). Compare the middle row (PG data, method told $sigma_"eq"$) with the top row (Gaussian data with the same variance). For the median, Wiener and NLM the middle row is clearly worse, with leftover noise in the bright background and, for the median, dark blotches; the Gaussian filter looks the same in both rows. The bottom row uses the GAT and recovers most of the difference for Wiener, NLM and BM3D.

#figure(
  image("figures/qualitative.png", width: 100%),
  caption: [One image (Set12 `01.png`), PG noise at peak 5 and $sigma_r = 5\/255$. Top: equal-variance AWGN control (X0). Middle: PG noise, method told $sigma_"eq"$ (MM-A). Bottom: PG noise with the GAT (VST). The number above each panel is the PSNR of this single image. It illustrates the effect and is not a benchmark value; the averages are in the tables below.],
) <fig:qual>

== Average penalty per method

@tab:penalty gives the mean and the worst-setting penalty of @eq:penalty per method, over all 104 images and the 15 PG settings (5 peaks × 3 read-noise levels). @fig:penaltyheat shows the penalty per peak as a heat map and @fig:psnrpeak shows the PSNR of every arm against the peak.

#figure(
  text(size: 9.5pt, table(
    columns: 4, align: (left, right, right, left),
    hl,
    [Method], [Mean penalty], [Worst setting penalty], [Where the worst occurs],
    mid,
    [Mean], [−0.02], [−0.01], [peak 2, $sigma_r = 0$],
    [Gaussian], [−0.02], [−0.01], [peak 2, $sigma_r = 0$],
    [Wavelet], [+0.02], [+0.10], [peak 30, $sigma_r = 0$],
    [NLM], [+1.11], [+1.56], [peak 5, $sigma_r = 0$],
    [BM3D], [+1.35], [+2.30], [peak 1, $sigma_r = 5\/255$],
    [Wiener], [+1.75], [+2.32], [peak 1, $sigma_r = 10\/255$],
    [Median], [+3.83], [+11.29], [peak 1, $sigma_r = 0$],
    hl,
  )),
  caption: [Mismatch penalty $"PSNR"("X0") - "PSNR"("MM-A")$ in dB. _Worst setting_ is the largest penalty of any single (peak, $sigma_r$) setting],
) <tab:penalty>

#figure(
  image("figures/F3_penalty_heatmap.png", width: 78%),
  caption: [Mismatch penalty (dB) for each method and peak, averaged over images and read-noise levels.],
) <fig:penaltyheat>

#figure(
  image("figures/F2_psnr_vs_peak_by_arm.png", width: 100%),
  caption: [PSNR against peak for every arm, one panel per method (mean over images and read-noise levels). The gap between the blue X0 line and the orange MM-A line is the mismatch penalty; the pink VST line shows what the GAT recovers; the yellow MM-C line shows the cost of using only the read noise.],
) <fig:psnrpeak>

@fig:robust ranks the methods by robustness. Four findings stand out.

#figure(
  image("figures/F6_robustness_ranking.png", width: 72%),
  caption: [Robustness to noise-model mismatch: mean and worst-case penalty over the 15 PG settings (lower is better).],
) <fig:robust>

*Linear filters are immune.* For a linear filter the expected squared error is a bias term plus a weighted sum of the pixel noise variances. It therefore depends on the noise only through its _average_ variance, which X0 and MM-A share by construction. The measured penalty of −0.02 dB, with the sign split roughly 40/60 over images, is zero within noise. This is a useful built-in check of the experimental design: if the control were flawed, the linear filters would show a penalty.

*Wavelet BayesShrink is almost immune* (at most 0.1 dB). Its sub-band thresholds depend only on the global noise level, and soft thresholding of large coefficients is close to linear.

*Adaptive and non-local methods lose 1 to 2 dB.* Wiener, NLM and BM3D adapt to local statistics but use one global $sigma$. In bright regions the true variance exceeds $sigma_"eq"^2$, so noise is left behind. In dark regions it is smaller, so detail is over-smoothed. Wiener and BM3D suffer most at low peaks, where the variance range across the image is widest, and NLM is hit hardest at moderate counts. For these three methods 99 to 100% of the individual image-setting pairs show a positive penalty.

*The median filter breaks down at low counts.* As @fig:medianbias showed, when a pixel expects fewer than $ln 2 approx 0.69$ photons the median photon count is 0. The filter then estimates the median of a skewed distribution and not its mean, and its output is biased towards black. At peak 1 the median reaches only 8.3 dB on PG data against 19.3 dB on the Gaussian control. The effect fades as the Poisson distribution becomes symmetric (penalty 0.10 dB at peak 30).

*SSIM.* The structural similarity index gives the same ordering. The mean SSIM penalty is −0.015, −0.014 and −0.013 for mean, Gaussian and wavelet (no loss), and +0.068 for the median, +0.057 for BM3D, +0.033 for NLM and +0.026 for Wiener.

// ------------------------------------------------------------------ 8
= Results: what the GAT recovers <sec:vst>

@tab:vst reports the VST gain of @eq:penalty and the gap that remains between the VST pipeline and the Gaussian control, $"PSNR"("X0") - "PSNR"("VST")$. @fig:vstheat shows the gain per peak.

#figure(
  text(size: 9.5pt, table(
    columns: 3, align: (left,) + (right,) * 2,
    hl,
    [Method], [VST gain (mean)], [Remaining gap to X0],
    mid,
    [Wiener], [+2.14], [−0.40],
    [BM3D], [+1.17], [+0.18],
    [NLM], [+0.98], [+0.13],
    [Median], [+0.16], [+3.68],
    [Mean], [−0.00], [−0.02],
    [Wavelet], [−0.07], [+0.09],
    [Gaussian], [−0.08], [+0.05],
    hl,
  )),
  caption: [Effect of the GAT, in dB, averaged over all images and PG settings. _VST gain_ is $"PSNR"("VST") - "PSNR"("MM-A")$. _Remaining gap to X0_ is $"PSNR"("X0") - "PSNR"("VST")$. The gain per peak is in @fig:vstheat.],
) <tab:vst>

#figure(
  image("figures/F4_vst_gain_heatmap.png", width: 78%),
  caption: [VST gain $"PSNR"("VST") - "PSNR"("MM-A")$ (dB) per method and peak. Blue is a gain and red a loss.],
) <fig:vstheat>

- *For Wiener, NLM and BM3D the GAT recovers essentially the whole penalty.* The remaining gap to the Gaussian control is 0.13 and 0.18 dB for NLM and BM3D respectively. Wiener after the GAT is even 0.4 dB _better_ than on the Gaussian control. We attribute this to the stabilised data being closer to the stationary noise that its local estimator assumes, and to the inverse GAT adding a mild signal-dependent shrinkage; we did not test this explanation separately.
- *For methods that had no penalty the GAT is neutral to slightly harmful* (up to −0.1 dB). The non-linear forward and inverse pair adds a small bias without fixing anything.
- *The GAT cannot repair the median.* The median commutes with any monotone transform, $"median"(f(z)) = f("median"(z))$, so stabilising the variance leaves the skewness bias in place (the gap to X0 is still 3.7 dB on average). Order-statistic filters need a mean-based or quantile-corrected estimator for photon-limited data, not a VST.

// ------------------------------------------------------------------ 9
= Results: practical noise levels <sec:practical>

The headline arm gives the method the oracle level $sigma_"eq"$. In practice the level must be estimated. @tab:practical compares the three rules of Section #sn(<sec:protocol>), each as a penalty against X0.

#figure(
  text(size: 9.5pt, table(
    columns: 4, align: (left,) + (right,) * 3,
    hl,
    [Method], [Oracle $sigma_"eq"$ (MM-A)], [Blind estimate (MM-B)], [Read noise only (MM-C)],
    mid,
    [Mean], [−0.02], [0.10], [2.92],
    [Gaussian], [−0.02], [0.03], [7.43],
    [Median], [3.83], [3.87], [5.23],
    [Wiener], [1.75], [3.13], [9.69],
    [Wavelet], [0.02], [1.44], [8.91],
    [NLM], [1.11], [2.19], [11.17],
    [BM3D], [1.35], [2.69], [12.37],
    hl,
  )),
  caption: [Penalty $"PSNR"("X0") - "PSNR"("arm")$ in dB for the three ways of choosing the noise level on PG data.],
) <tab:practical>

*The blind estimate is too low.* @tab:sigmaratio shows that the blind estimate is below $sigma_"eq"$. The MAD is a median-based estimator, so on heteroscedastic noise it tracks the typical noise level rather than the root-mean-square level, and the shot noise in bright regions is underweighted. The effect is strongest at low peaks. The read-noise-only rule is way off.

#figure(
  text(size: 9.5pt, table(
    columns: 7, align: (right,) + (center,) * 6,
    hl,
    [], table.cell(colspan: 3)[Blind estimate relative to $sigma_"eq"$], table.cell(colspan: 3)[Read noise only relative to $sigma_"eq"$],
    table.hline(start: 1, end: 4, stroke: 0.4pt), table.hline(start: 4, end: 7, stroke: 0.4pt),
    [Peak], [$sigma_r = 0$], [$5\/255$], [$10\/255$], [$sigma_r = 0$], [$5\/255$], [$10\/255$],
    mid,
    [1], [0.86], [0.82], [0.82], [0.006], [0.030], [0.060],
    [2], [0.89], [0.87], [0.87], [0.009], [0.043], [0.085],
    [5], [0.90], [0.90], [0.90], [0.013], [0.067], [0.133],
    [10], [0.91], [0.91], [0.92], [0.019], [0.095], [0.187],
    [30], [0.93], [0.94], [0.95], [0.033], [0.163], [0.313],
    hl,
  )),
  caption: [Ratio of the assumed level to the oracle equal-variance level. For $sigma_r = 0$ the read-noise rule uses the floor of $1\/255$.],
) <tab:sigmaratio>

*Consequences.* The underestimate costs a further 1.0 to 1.4 dB for the methods whose behaviour is driven strongly by $sigma$ (wavelet, NLM, Wiener, BM3D), and almost nothing (at most 0.12 dB) for the mean, Gaussian and median filters, whose window or kernel changes little for a 10 to 20% lower $sigma$. Ignoring the shot noise altogether (MM-C) is catastrophic, 3 to 12 dB, and at peak 1 the output stays below 14 dB for every method. A method used directly on PG data is therefore typically 2 to 3 dB below what the same total variance would allow. The VST pipeline avoids this problem, because it needs only the sensor parameters $alpha$ and $sigma_r$ (known from calibration) and not the image-dependent $sigma_"eq"$.

// ------------------------------------------------------------------ 10
= Why the methods behave this way: method-noise analysis <sec:methodnoise>

The PSNR results say _what_ happens. The method-noise statistics of Section #sn(<sec:protocol>) say _why_. @tab:mn uses Set12 at PG peak 2 ($sigma_r = 5\/255$) for the arms X0, MM-A and VST, averaged over the 12 images.

#figure(
  text(size: 9pt, table(
    columns: 10, align: (left,) + (center,) * 9,
    hl,
    [], table.cell(colspan: 3)[Energy ratio], table.cell(colspan: 3)[Bias (mean of $r$)], table.cell(colspan: 3)[Signal leak],
    table.hline(start: 1, end: 4, stroke: 0.4pt), table.hline(start: 4, end: 7, stroke: 0.4pt), table.hline(start: 7, end: 10, stroke: 0.4pt),
    [Method], [X0], [MM-A], [VST], [X0], [MM-A], [VST], [X0], [MM-A], [VST],
    mid,
    [Mean], [1.01], [1.01], [1.02], [0.000], [0.000], [0.004], [0.039], [0.039], [0.039],
    [Gaussian], [0.99], [0.99], [1.00], [0.000], [0.000], [0.004], [0.034], [0.034], [0.034],
    [Median], [1.02], [*1.13*], [1.11], [0.000], [*0.103*], [0.032], [0.043], [*0.125*], [0.112],
    [Wiener], [0.87], [*0.75*], [1.01], [0.000], [0.005], [0.003], [0.053], [*0.097*], [0.039],
    [Wavelet], [0.97], [0.97], [0.98], [0.000], [0.001], [0.002], [0.059], [0.060], [0.061],
    [NLM], [0.94], [*0.91*], [1.01], [0.000], [0.013], [0.005], [0.039], [0.047], [0.041],
    [BM3D], [0.95], [*0.89*], [0.98], [0.001], [0.018], [0.007], [0.026], [0.036], [0.026],
    hl,
  )),
  caption: [Method-noise statistics at PG peak 2, $sigma_r = 5\/255$ (Set12, 12 images). Bold marks the cases where mismatch visibly changes the statistic.],
) <tab:mn>

#figure(
  image("figures/method_noise_01.png", width: 100%),
  caption: [Method noise $z - hat(x)$ for one Set12 image at PG peak 2, $sigma_r = 5\/255$. Rows: equal-variance AWGN (X0), PG with the oracle level (MM-A), PG with the GAT (VST). Columns: the seven methods.],
) <fig:methodnoise>

- *Linear filters and BayesShrink* remove the same energy and leak the same signal under X0 and MM-A. Their method noise is the same whether the noise is Gaussian or Poisson-Gaussian, which is why their penalty is zero.
- *Wiener, NLM and BM3D under mismatch remove too little noise.* The energy ratio falls from 0.87–0.95 (X0) to 0.75–0.91 (MM-A). One global $sigma_"eq"$ is too small for the bright, noisy regions, where the shot noise is larger, and the noise left there costs PSNR. The GAT restores the energy ratio to 0.98–1.01, and the signal leak of Wiener drops from 0.097 to 0.039. This is the 1 to 2 dB gain of Section #sn(<sec:vst>).
- *The median is biased.* Its residual has a mean of +0.103 (about 26 grey levels) at peak 2. The sample median of skewed Poisson noise lies below the mean, so the filter systematically darkens the image, and its signal leak is three times the X0 value. The GAT reduces the bias to 0.032 but does not remove it, because the median of the transformed noise is still not its mean. This is why the median gains only 0.16 dB from the GAT.
- *The pictures* (@fig:methodnoise) agree. Under X0 the residuals look like uniform noise with faint edges. Under MM-A and VST the residual of every method shows the camera-man silhouette. That pattern is the signal-dependent _noise_ itself (the dark coat received fewer photons and so has less noise), not removed signal. For the same reason the edge-correlation statistic is not comparable between X0 and PG settings, and we do not rank methods on it there. Only the median residual has a visibly shifted grey level, which is its bias.

At AWGN 25/255 (arm M0) the statistics match the PSNR ranking. BM3D has the lowest signal leak (0.12) and the highest correlation with the true noise (0.95), while the linear filters leak 0.25 to 0.26 and show strong edge correlation (0.45 to 0.52), meaning they remove edges together with the noise.

// ------------------------------------------------------------------ 11
= Ablations, repeat variance and runtime <sec:ablation>

== Choice of inverse GAT

On Set12, all PG settings and all seven methods, we ran the VST pipeline with the three inverses of Section #sn(<sec:noise>).

#figure(
  table(
    columns: 4, align: (right,) + (center,) * 3,
    hl,
    [Peak], [Closed-form (used)], [Algebraic], [Exact unbiased],
    mid,
    [1], [17.49], [14.65], [17.48],
    [2], [19.75], [17.28], [19.75],
    [5], [21.98], [20.63], [22.00],
    [10], [23.48], [22.88], [23.49],
    [30], [25.81], [25.67], [25.81],
    hl,
  ),
  caption: [Mean PSNR (dB) of the VST pipeline with three inverse GATs (Set12, all methods).],
) <tab:inverse>

#figure(
  image("figures/F7_vst_inverse_ablation.png", width: 60%),
  caption: [Inverse-GAT ablation (Set12).],
) <fig:inverse>

The algebraic inverse is biased at low counts and loses 2.8 dB at peak 1 (0.14 dB at peak 30). The closed-form approximation is within 0.02 dB of the exact unbiased inverse at every peak, which confirms the choice made for the main benchmark and agrees with Mäkitalo and Foi @makitalo2013.

== Is one noise draw enough?

We reran Set12 with three independent noise draws. The PSNR of a single image and arm varies by 0.01 to 0.12 dB across draws (standard deviation). The per-method mean penalty and VST gain vary by at most 0.006 dB, and repeat 0 matches the three-repeat mean within 0.006 dB. For example, the BM3D penalty is $0.898 plus.minus 0.004$ dB, the Wiener VST gain $1.938 plus.minus 0.006$ dB and the median penalty $3.740 plus.minus 0.004$ dB. These variations are two to three orders of magnitude below the effects being compared, so one repeat is sufficient for the main benchmark.

== Runtime

Mean time per call on one Kaggle CPU thread, Kodak24 ($500 times 500$), direct pipeline (@tab:runtime and @fig:runtime).

#figure(
  text(size: 9.5pt, table(
    columns: 8, align: (left,) + (right,) * 7,
    hl,
    [Method], [Mean], [Gaussian], [Wavelet], [Wiener], [Median], [NLM], [BM3D],
    mid,
    [Seconds], [0.011], [0.025], [0.061], [0.10], [0.62], [1.6], [30.7],
    hl,
  )),
  caption: [Runtime per image on Kodak24.],
) <tab:runtime>

#figure(
  image("figures/F5_runtime.png", width: 60%),
  caption: [Runtime per call by method.],
) <fig:runtime>

The VST adds only the two element-wise transforms (0.02 to 0.3 s). BM3D accounted for 49 of the 53 CPU-hours of the benchmark. On a multi-core laptop its internal threading brings it to about 2.6 s per Kodak image. Runtimes are single-threaded and only comparable among themselves.

// ------------------------------------------------------------------ 12
= Decision guide <sec:guide>

@tab:guide gives the best pipeline in three noise regimes, generated from the benchmark (PSNR averaged over all images and read-noise levels). BM3D with the GAT is first in each.

#figure(
  text(size: 9.5pt, table(
    columns: (auto, 1fr), align: left,
    hl,
    [Regime], [Ranking with the VST pipeline (PSNR in dB)],
    mid,
    [Photon-starved (peak 1–2)], [BM3D 21.75 > Gaussian 21.00 > NLM 20.74 > mean 20.61 > Wiener 20.31 > wavelet 17.68 > median 11.53],
    [Moderate (peak 5–10)], [BM3D 25.05 > NLM 23.61 > Gaussian 23.14 > Wiener 22.64 > mean 22.53 > wavelet 22.03 > median 21.20],
    [Near-Gaussian (peak 30)], [BM3D 28.05 > NLM 27.00 > Gaussian 25.49 = wavelet 25.49 > Wiener 25.47 > mean 24.83 > median 23.90],
    hl,
  )),
  caption: [Method ranking per regime with the best pipeline for each method.],
) <tab:guide>

When to trust each method on Poisson-Gaussian data:
- *BM3D* is best in every regime, but loses 1.4 dB on average (2.3 dB at peak 1) if applied directly. Always use it behind the GAT (gain 1.2 dB, within 0.2 dB of its Gaussian-noise performance). Its only drawback is runtime.
- *NLM* is second best above peak 5 and has a penalty of 1.1 dB. Use it with the GAT (gain 1.0 dB).
- *Wiener* is the most sensitive of the adaptive filters to the noise shape and to a wrong $sigma$ (3.1 dB penalty with a blind estimate). Never use it directly on PG data. With the GAT it gains 2.1 dB (22.3 dB overall), which is still about 0.5 dB below the plain Gaussian filter.
- *Gaussian and mean filters* are completely robust to the noise shape (penalty 0), need no VST and are very cheap. At peak 1–2 the Gaussian filter is second only to BM3D with the GAT. They are the weakest at moderate and high counts because they blur edges.
- *Wavelet (BayesShrink)* is robust to the noise shape (penalty ≤ 0.1 dB) and needs no VST, but is sensitive to the blind $sigma$ estimate (−1.4 dB) and weak at very low counts.
- *Median*: do not use it on photon-limited data below a peak of about 10. Its low-count bias is not fixed by the GAT. It is acceptable only near the Gaussian regime (peak 30, penalty 0.1 dB).
- *Noise level*: never set $sigma$ from the read noise alone (3 to 12 dB loss). If the sensor's $alpha$ and $sigma_r$ are known, prefer the VST. If only a blind estimate is available, expect an extra 1 to 1.5 dB loss with the direct pipeline.

// ------------------------------------------------------------------ 13
= Limitations and future work <sec:limits>

- *Oracle level.* The headline arm uses $sigma_"eq"$ computed from the clean image. This isolates the noise shape but is not available in practice. MM-B quantifies the realistic case.
- *Grayscale only.* Colour images and cross-channel correlations (for example CBSD68) were left out to isolate the noise model.
- *Synthetic noise.* Real sensors add fixed-pattern noise, clipping and demosaicing. Datasets with real noise (SIDD, DND) were excluded to keep the controlled design, so our conclusions are about the PG model and not about a specific camera.
- *Parameter policy.* The policy is tuned once on matched AWGN (Set12) and frozen. A policy tuned for PG data could narrow the gaps, but then the study would no longer measure the mismatch of an AWGN-tuned method.
- *Classical methods only.* Learned denoisers (for example DnCNN, FFDNet) are not evaluated.

// ------------------------------------------------------------------ 14
= Conclusion <sec:conclusion>

Noise-model mismatch is not a uniform effect. It depends on how a method uses its noise-level parameter. Methods that only average linearly (mean, Gaussian) or threshold with a global rule (BayesShrink) are, to measurement precision, unaffected by the shape of Poisson-Gaussian noise once they know its average level. Methods that compare local statistics or patch distances with a single global $sigma$ (Wiener, NLM, BM3D) lose 1 to 2 dB, and the median filter, an order statistic, fails badly at low counts. The Generalized Anscombe Transform recovers almost all of the loss of the adaptive methods. It is not a universal fix: it does nothing for linear filters and cannot repair estimators that are biased by skewness. The best single practice we found is BM3D after a GAT computed from calibrated sensor parameters.

// ------------------------------------------------------------------ 15
= Contributions of the team <sec:contrib>

The work was split into two halves with a fixed interface between them (function signatures for noise generation, the GAT, the denoisers and the metrics), so that both authors could work in parallel.

#figure(
  text(size: 9.5pt, table(
    columns: (auto, 1fr, 1fr), align: left + top,
    hl,
    [], [Kiran R (Part A: data, noise, experiment engine)], [Roshan K (Part B: denoisers, evaluation, analysis)],
    mid,
    [Code],
    [Dataset loader, seeding and configuration; AWGN and Poisson-Gaussian generators; forward GAT and the three inverses; noise-level rules A, B, C; mismatch protocol; experiment harness, sharding and merge scripts; statistical tests of the noise and GAT],
    [Mean, Gaussian, median, Wiener, wavelet, NLM and BM3D wrappers behind one entry point; parameter policy and its tuning; PSNR, SSIM, runtime and method-noise metrics; sanity-check script; table, figure, ranking and decision-guide generation],
    [Experiments],
    [Definition of the noise grid; full benchmark runs; Set12 repeat and inverse-GAT studies],
    [Matched-AWGN validation; method-noise study; Kaggle execution of the benchmark],
    [Shared], table.cell(colspan: 2)[Agreement of the interface contract, integration test, report and README],
    hl,
  )),
  caption: [Individual contributions],
) <tab:split>

// ------------------------------------------------------------------ 17
= Code and data availability <sec:avail>

*Code.* All code, configuration, result CSVs, tables, figures and tests are in the project repository:

#align(center)[#link("https://github.com/kiran-r-10/Comparative-Study-of-Classical-Image-Denoising-Methods-Under-Noise-Model-Mismatch")]

It contains the noise and GAT code (`noise/`), the denoisers and policy (`denoisers/`), the metrics (`metrics/`), the harness (`run_experiments.py`, `experiments/`), the Kaggle scripts (`kaggle/`), the analysis (`analysis/`), notebooks, and the benchmark outputs (`results/`). The README explains how to reproduce the results. The full benchmark takes about 53 CPU-hours and was run on Kaggle; the tables and figures can be regenerated from the committed CSVs in about a minute.

*Data.* The datasets are not stored in the repository. We obtained the clean images from the following sources (see also `data/README.md`):
- *Set12* and *BSD68*: the `testsets/Set12` and `testsets/BSD68` folders of the DnCNN repository, #link("https://github.com/cszn/DnCNN").
- *Kodak24*: the `testsets/Kodak24` folder of the FFDNet repository, #link("https://github.com/cszn/FFDNet"). The original Kodak images (`kodim01.png` to `kodim24.png`) are available from #link("http://r0k.us/graphics/kodak").

#bibliography("refs.yml", style: "ieee", title: "References")
