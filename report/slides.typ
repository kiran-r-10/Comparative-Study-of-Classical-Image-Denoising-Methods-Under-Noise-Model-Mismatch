// Final project presentation (Typst, no external packages).
// Build: typst compile slides.typ   (or preview with the Tinymist extension in VS Code).
// Figures are read from report/figures/. All numbers are taken from report.typ.

#set document(title: "Robustness of Classical Image Denoising Under Noise-Model Mismatch", author: ("Kiran R", "Roshan K"))
#set text(font: "New Computer Modern", size: 18pt, lang: "en")
#set par(justify: false, leading: 0.6em, spacing: 0.9em)
#set list(indent: 0.4em, spacing: 0.7em)
#set enum(indent: 0.4em, spacing: 0.7em)
#set table(stroke: none, inset: (x: 6pt, y: 4pt))
#set figure(gap: 0.5em)
#show figure.caption: set text(size: 12pt)

#let navy = rgb("#1a3d6d")
#let accent = rgb("#c0392b")
#let hl = table.hline(stroke: 0.9pt)
#let mid = table.hline(stroke: 0.45pt)
#let small(body) = text(size: 14pt, body)
#let key(body) = text(fill: accent, weight: "bold", body)

// One slide = one page with a title bar and a page-number footer.
#let slide(title, body) = page(
  paper: "presentation-16-9",
  margin: (x: 1.4cm, top: 2.5cm, bottom: 1.4cm),
  header: block(width: 100%, fill: navy, inset: (x: 1.4cm, y: 0.5cm))[
    #text(fill: white, size: 24pt, weight: "bold", title)
  ],
  header-ascent: 0%,
  footer: align(right, text(size: 11pt, fill: gray)[
    Denoising under noise-model mismatch #h(1em) #context counter(page).display()
  ]),
  body,
)

// ------------------------------------------------------------ title
#page(paper: "presentation-16-9", margin: 1.6cm, fill: navy)[
  #set text(fill: white)
  #align(center + horizon)[
    #text(size: 34pt, weight: "bold")[Robustness of Classical Image Denoising \ Under Noise-Model Mismatch]
    #v(0.6em)
    #text(size: 20pt)[AWGN versus Poisson-Gaussian noise, with and without the Generalized Anscombe Transform]
    #v(1.4em)
    #text(size: 20pt)[Kiran R (2023113002) #h(1.5em) Roshan K (2023102061)]
    #v(0.3em)
    #text(size: 16pt)[Digital Image Processing, final project presentation]
  ]
]

// ------------------------------------------------------------ contributions
#slide[Individual contributions][
  #set text(size: 16pt)
  #table(
    columns: (auto, 1fr, 1fr), align: left + top,
    hl,
    [], [*Kiran R* \ Part A: data, noise, experiment engine], [*Roshan K* \ Part B: denoisers, evaluation, analysis],
    mid,
    [Code],
    [Dataset loader and seeding; AWGN and Poisson-Gaussian generators; forward GAT and three inverses; noise-level rules A, B, C; mismatch protocol; experiment harness, sharding and merge; statistical tests of the noise and GAT],
    [Mean, Gaussian, median, Wiener, wavelet, NLM and BM3D behind one entry point; parameter policy and tuning; PSNR, SSIM, runtime and method-noise metrics; table, figure and decision-guide generation],
    [Experiments],
    [Noise grid; full benchmark; Set12 repeat and inverse-GAT studies],
    [Matched-AWGN validation; method-noise study; Kaggle execution of the benchmark],
    [Shared], table.cell(colspan: 2)[Interface contract, integration test, report, README and this presentation],
    hl,
  )
]

// ------------------------------------------------------------ problem
#slide[Problem statement][
  Classical denoisers are designed and tuned for *additive white Gaussian noise (AWGN)*:
  $ z = x + n, quad n ~ cal(N)(0, sigma^2) $
  Real sensors give *Poisson-Gaussian (PG)* noise, whose variance depends on the signal.

  #v(0.4em)
  We ask three questions:
  + How much does an AWGN-designed classical denoiser *lose* on PG data?
  + Which methods can *still be trusted*?
  + Does *stabilising the variance first* (GAT) help?

  #v(0.4em)
  *Key design choice, the paired control:* for every PG case we build an AWGN case with exactly the *same average variance*. Extra loss is then due to the *shape* of the noise, not its strength.
]

// ------------------------------------------------------------ motivation
#slide[Motivation][
  - Low-light photography, fluorescence microscopy, astronomy, medical imaging and small smartphone sensors all *count photons*.
  - Photon counts are Poisson: *bright pixels are noisier than dark ones*, and at few photons the noise is also *skewed*.
  - Yet most denoisers are benchmarked and tuned on AWGN only, and are then used as-is on photon-limited data.
  - Practitioners lack guidance: _which method, which pipeline, which noise level to give it?_

  #v(0.5em)
  #align(center)[
    #block(fill: luma(240), inset: 12pt, radius: 4pt)[
      Goal: a *controlled, quantitative* answer, and a *decision guide* for each noise regime.
    ]
  ]
]

// ------------------------------------------------------------ background 1
#slide[Background 1: Poisson-Gaussian noise][
  #grid(
    columns: (1fr, 1.15fr), gutter: 1em,
    [
      $ z = alpha dot "Poisson"(x / alpha) + cal(N)(0, sigma_r^2) $
      $ "Var"(z | x) = alpha x + sigma_r^2 $
      - $alpha = 1 / "peak"$: peak is the expected photon count at the brightest pixel
      - $sigma_r$: read noise of the electronics
      - Unbiased, but variance is *affine in the signal*
      - AWGN is the special case of constant variance

      #v(0.3em)
      *Beyond strength:* at 0.4 expected photons the *median* count is 0 while the *mean* is 0.4. Matters for the median filter.
    ],
    [
      #figure(image("figures/variance_vs_intensity.png", width: 100%))
      #figure(image("figures/median_bias.png", width: 80%))
    ],
  )
]

#slide[Background 2: noise examples][
  #figure(
    image("figures/noise_examples.png", width: 100%),
    caption: [One Set12 image under AWGN and PG noise ($sigma_r = 5\/255$) with decreasing peak. PG noise is stronger in the bright background than in the dark coat.],
  )
]

// ------------------------------------------------------------ background 3
#slide[Background 3: Generalized Anscombe Transform (GAT)][
  A variance-stabilising transform for PG noise (Mäkitalo and Foi, 2013):
  $ f(z) = 2 / alpha sqrt(alpha z + 3/8 alpha^2 + sigma_r^2), quad "Var"(f(z) | x) approx 1 $

  *Two pipelines compared*
  #table(
    columns: (auto, 1fr), align: left,
    hl,
    [Direct], [Denoise the noisy image with a single noise level $sigma_"assumed"$],
    [VST], [GAT $->$ denoise with $sigma = 1$ $->$ inverse GAT (closed-form unbiased approximation) $->$ clip],
    hl,
  )
  #v(0.2em)
  The VST pipeline needs only the *sensor parameters* $alpha, sigma_r$ (from calibration), not an image-dependent noise level.
]

// ------------------------------------------------------------ setup
#slide[Experimental setup][
  #grid(
    columns: (1.05fr, 1fr), gutter: 1em,
    [
      *Data:* 104 clean grayscale images, all noise synthesised by us (exact ground truth)
      #set text(size: 14pt)
      #table(
        columns: 3, align: left,
        hl, [Dataset], [Images], [Role], mid,
        [Set12], [12], [tuning, ablations],
        [Kodak24], [24], [main benchmark],
        [BSD68], [68], [confirmation],
        hl,
      )
      #set text(size: 16pt)
      *Noise:* 3 AWGN levels ($sigma in {15, 25, 50}\/255$); 15 PG settings (peak $in {1, 2, 5, 10, 30}$, $sigma_r in {0, 5, 10}\/255$)

      *Methods:* mean, Gaussian, median, Wiener, wavelet (BayesShrink), NLM, BM3D

      *Policy:* noise-level $->$ parameters tuned *only on matched AWGN* (Set12), then frozen

      *Scale:* 56,784 runs, about 53 CPU-hours (Kaggle)
    ],
    [
      #set text(size: 14pt)
      *Six arms per case*
      #table(
        columns: 3, align: left,
        hl, [Arm], [Data], [Told level], mid,
        [M0], [AWGN($sigma$)], [$sigma$],
        [X0], [AWGN($sigma_"eq"$)], [$sigma_"eq"$],
        [MM-A], [PG], [$sigma_"eq"$ (oracle)],
        [MM-B], [PG], [blind MAD estimate],
        [MM-C], [PG], [read noise only],
        [VST], [PG], [1, in GAT domain],
        hl,
      )
      #v(0.3em)
      $ "penalty" = "PSNR"("X0") - "PSNR"("MM-A") $
      $ "VST gain" = "PSNR"("VST") - "PSNR"("MM-A") $
      X0 and MM-A have equal average variance, they differ only in noise *shape*.
    ],
  )
]

// ------------------------------------------------------------ comparison with original
#slide[Validation against published results][
  #grid(
    columns: (1.1fr, 1fr), gutter: 1em,
    [
      #figure(image("figures/F1_matched_awgn.png", width: 100%))
    ],
    [
      #set text(size: 15pt)
      Matched AWGN (M0), BM3D mean PSNR in dB:
      #table(
        columns: 4, align: (left, left, right, right),
        hl, [Set], [$sigma$], [Ours], [Published], mid,
        [Set12], [15], [32.39], [32.37],
        [Set12], [25], [30.02], [29.97],
        [Set12], [50], [26.76], [26.72],
        [BSD68], [25], [28.62], [28.57],
        hl,
      )
      - Within *0.02 to 0.08 dB* at all six points
      - Ordering BM3D > NLM > Wiener/wavelet > Gaussian > mean/median as expected
      - Validates generator, policy, metrics and harness end to end
    ],
  )
]

// ------------------------------------------------------------ results
#slide[Result 1: what mismatch looks like][
  #figure(
    image("figures/qualitative.png", width: 100%),
    caption: [PG noise, peak 5, $sigma_r = 5\/255$. Top: equal-variance AWGN (X0). Middle: PG with the oracle level (MM-A). Bottom: PG with GAT (VST). Median, Wiener and NLM are visibly worse in the middle row.],
  )
]

#slide[Result 2: the mismatch penalty][
  #grid(
    columns: (1fr, 1fr), gutter: 1em,
    [
      #set text(size: 15pt)
      #table(
        columns: 3, align: (left, right, right),
        hl, [Method], [Mean (dB)], [Worst (dB)], mid,
        [Mean], [−0.02], [−0.01],
        [Gaussian], [−0.02], [−0.01],
        [Wavelet], [+0.02], [+0.10],
        [NLM], [+1.11], [+1.56],
        [BM3D], [+1.35], [+2.30],
        [Wiener], [+1.75], [+2.32],
        [Median], [+3.83], [+11.29],
        hl,
      )
      #v(0.3em)
      #small[Penalty = PSNR(X0) − PSNR(MM-A), over 104 images and 15 PG settings. Worst = largest single setting.]
    ],
    [
      #figure(image("figures/F3_penalty_heatmap.png", width: 100%))
    ],
  )
]

#slide[Result 2 (cont.): who suffers, and why][
  #set text(size: 17pt)
  - *Linear filters: immune.* Expected error depends only on the _average_ variance, which X0 and MM-A share. Zero penalty doubles as a *check of our design*.
  - *Wavelet BayesShrink: almost immune* ($<= 0.1$ dB). Global sub-band thresholds.
  - *Wiener, NLM, BM3D: lose 1 to 2 dB.* One global $sigma$ is too small in bright regions (noise left behind) and too large in dark ones (over-smoothing). 99 to 100% of image-setting pairs show a positive penalty.
  - *Median: breaks down at low counts.* Below $ln 2 approx 0.69$ expected photons the median count is 0, so the output is biased towards black. At peak 1: *8.3 dB* on PG vs *19.3 dB* on the Gaussian control.
]

#slide[Result 3: PSNR against peak, all arms][
  #figure(
    image("figures/F2_psnr_vs_peak_by_arm.png", width: 100%),
    caption: [Gap between X0 (blue) and MM-A (orange) is the penalty; VST (pink) shows what the GAT recovers; MM-C (yellow) is the cost of using only the read noise.],
  )
]

#slide[Result 4: what the GAT recovers][
  #grid(
    columns: (1fr, 1fr), gutter: 1em,
    [
      #set text(size: 15pt)
      #table(
        columns: 3, align: (left, right, right),
        hl, [Method], [VST gain], [Gap to X0], mid,
        [Wiener], [+2.14], [−0.40],
        [BM3D], [+1.17], [+0.18],
        [NLM], [+0.98], [+0.13],
        [Median], [+0.16], [+3.68],
        [Mean], [−0.00], [−0.02],
        [Wavelet], [−0.07], [+0.09],
        [Gaussian], [−0.08], [+0.05],
        hl,
      )
      #v(0.3em)
      #small[In dB, averaged over all images and PG settings.]
    ],
    [
      #set text(size: 16pt)
      - Wiener, NLM, BM3D: GAT recovers *essentially the whole penalty* (BM3D within 0.18 dB of the Gaussian control).
      - No penalty $->$ GAT is neutral to slightly harmful (up to −0.1 dB).
      - *Median cannot be repaired*: $"median"(f(z)) = f("median"(z))$, so the skewness bias stays (gap 3.7 dB).
    ],
  )
]

#slide[Result 5: why? Method-noise analysis][
  #set text(size: 16pt)
  Method noise $r = z - hat(x)$: what the denoiser removed. Set12, PG peak 2.
  #grid(
    columns: (1.15fr, 1fr), gutter: 0.8em,
    [
      #set text(size: 13pt)
      #table(
        columns: 7, align: (left,) + (center,) * 6,
        hl,
        [], table.cell(colspan: 3)[Energy ratio], table.cell(colspan: 3)[Bias],
        table.hline(start: 1, end: 4, stroke: 0.4pt), table.hline(start: 4, end: 7, stroke: 0.4pt),
        [Method], [X0], [MM-A], [VST], [X0], [MM-A], [VST],
        mid,
        [Median], [1.02], [*1.13*], [1.11], [0.000], [*0.103*], [0.032],
        [Wiener], [0.87], [*0.75*], [1.01], [0.000], [0.005], [0.003],
        [NLM], [0.94], [*0.91*], [1.01], [0.000], [0.013], [0.005],
        [BM3D], [0.95], [*0.89*], [0.98], [0.001], [0.018], [0.007],
        hl,
      )
    ],
    [
      - Wiener/NLM/BM3D under mismatch *remove too little noise* (ratio 0.75 to 0.91); GAT restores it to about 1.
      - Median has a *bias of +0.103* (about 26 grey levels): it darkens the image. GAT reduces it, not removes it.
    ],
  )
  #figure(image("figures/method_noise_01.png", width: 80%))
]

#slide[Result 6: practical noise levels][
  #grid(
    columns: (1.1fr, 1fr), gutter: 1em,
    [
      #set text(size: 14pt)
      #table(
        columns: 4, align: (left,) + (right,) * 3,
        hl, [Method], [Oracle], [Blind], [Read only], mid,
        [Mean], [−0.02], [0.10], [2.92],
        [Gaussian], [−0.02], [0.03], [7.43],
        [Median], [3.83], [3.87], [5.23],
        [Wiener], [1.75], [3.13], [9.69],
        [Wavelet], [0.02], [1.44], [8.91],
        [NLM], [1.11], [2.19], [11.17],
        [BM3D], [1.35], [2.69], [12.37],
        hl,
      )
      #small[Penalty vs X0 in dB for the three ways of choosing $sigma$.]
    ],
    [
      #set text(size: 16pt)
      - *Blind MAD estimate is 5 to 18% too low* (median-based, under-weights bright shot noise): extra *1.0 to 1.4 dB* for wavelet, NLM, Wiener, BM3D.
      - *Read noise only is catastrophic*: 3 to 12 dB, below 14 dB at peak 1 for every method.
      - VST needs only calibrated $alpha, sigma_r$, so it avoids both problems.
    ],
  )
]

#slide[Ablations and cost][
  #grid(
    columns: (1fr, 1fr), gutter: 1em,
    [
      #figure(image("figures/F7_vst_inverse_ablation.png", width: 100%),
        caption: [Inverse-GAT ablation (Set12).])
      #set text(size: 15pt)
      - Algebraic inverse loses *2.8 dB* at peak 1; closed-form is within *0.02 dB* of the exact unbiased inverse.
    ],
    [
      #figure(image("figures/F5_runtime.png", width: 100%),
        caption: [Runtime per Kodak24 image, one CPU thread.])
      #set text(size: 15pt)
      - 3 noise draws on Set12: penalties vary by $<= 0.006$ dB, so one draw suffices.
      - BM3D: 30.7 s per image, 49 of the 53 CPU-hours.
    ],
  )
]

#slide[Decision guide][
  #set text(size: 15pt)
  #table(
    columns: (auto, 1fr), align: left,
    hl, [Regime], [Ranking with the best pipeline (PSNR, dB)], mid,
    [Peak 1 to 2], [BM3D 21.75 > Gaussian 21.00 > NLM 20.74 > mean 20.61 > Wiener 20.31 > wavelet 17.68 > median 11.53],
    [Peak 5 to 10], [BM3D 25.05 > NLM 23.61 > Gaussian 23.14 > Wiener 22.64 > mean 22.53 > wavelet 22.03 > median 21.20],
    [Peak 30], [BM3D 28.05 > NLM 27.00 > Gaussian 25.49 = wavelet 25.49 > Wiener 25.47 > mean 24.83 > median 23.90],
    hl,
  )
  #v(0.3em)
  - *BM3D + GAT* is best everywhere (only drawback: runtime). *NLM*: use with GAT. *Wiener*: never directly on PG data.
  - *Gaussian, mean, wavelet*: robust, no VST needed, cheap. *Median*: avoid below peak about 10.
  - *Never* set $sigma$ from the read noise alone.
]

// ------------------------------------------------------------ conclusion
#slide[Conclusions and limitations][
  #grid(
    columns: (1.2fr, 1fr), gutter: 1em,
    [
      *Conclusions*
      - Mismatch is *not uniform*: it depends on how a method uses its noise-level parameter.
      - Linear filters and BayesShrink: unaffected. Wiener/NLM/BM3D: lose 1 to 2 dB. Median: fails at low counts.
      - The GAT recovers almost all of the adaptive methods' loss, but *cannot fix skewness-biased estimators* (median).
      - Best practice: *BM3D after a GAT* from calibrated sensor parameters.
    ],
    [
      *Limitations*
      - Oracle $sigma_"eq"$ in the headline arm (MM-B shows the realistic case)
      - Grayscale, synthetic noise only
      - Policy tuned on AWGN by design
      - Learned denoisers (DnCNN, FFDNet) not evaluated
    ],
  )
  #v(0.6em)
  #align(center)[#small[Code, data and results: github.com/kiran-r-10/Comparative-Study-of-Classical-Image-Denoising-Methods-Under-Noise-Model-Mismatch]]
]

#slide[Thank you][
  #align(center + horizon)[
    #text(size: 32pt, weight: "bold")[Questions?]
    #v(0.8em)
    Kiran R #h(1.5em) Roshan K
  ]
]
