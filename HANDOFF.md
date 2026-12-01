# Handoff: status and to-do (2026-12-01)

Read this first if you are taking over the project, or if you are Claude helping the person who is.
It says what is done, where everything is, what is left, and the things that will trip you up.

**Project:** Robustness of classical image denoising methods under noise-model mismatch (AWGN vs Poisson-Gaussian).
**Team:** Kiran R (Part A), Roshan K (Part B). See `WORK_SPLIT.md`.
**Repo:** https://github.com/kiran-r-10/Comparative-Study-of-Classical-Image-Denoising-Methods-Under-Noise-Model-Mismatch (work on `main`).

---

## 1. Status: complete

All parts of the plan in `WORK_SPLIT.md` are done, verified, and pushed to `main`.
`PROGRESS.md` is the detailed checklist; every item is `[x]`.

| Area | State |
|---|---|
| Part A: data loading, noise models, GAT (3 inverses), mismatch protocol, experiment harness | done |
| Part B: 7 denoisers (mean, Gaussian, median, Wiener, wavelet, NLM, BM3D), frozen parameter policy, metrics, method-noise statistics | done |
| Full benchmark: 56,784 runs (104 images x 546), Set12 + Kodak24 + BSD68, run on Kaggle | done, `results/phase2_results.csv` |
| Extras: 3 repeats on Set12, inverse-GAT ablation, method-noise study | done, `results/phase2_repeats.csv`, `results/phase2_vst_ablation.csv`, `results/method_noise_*` |
| Analysis: tables T1-T11, figures F1-F7, ranking, decision guide | done, `results/phase2/` |
| Final report | done, `report/report.md` (sections 1-11) |
| Notebooks 01-04 | executed with outputs saved |
| Tests | 232 pass (`python -m pytest`) |

**Verification already done:** row counts complete, no duplicates, and no NaN except the expected empty `peak`/`sigma_read` cells on AWGN rows. BM3D on matched AWGN reproduces published numbers within 0.08 dB. Linear filters show zero mismatch penalty, as theory predicts. Repeats show results are stable to about 0.006 dB.

## 2. Headline results (for slides, viva or abstract)

* **Mismatch penalty** = PSNR(X0) - PSNR(MM-A), mean dB:
  gaussian -0.02, mean -0.02, wavelet +0.02, NLM +1.11, BM3D +1.35, Wiener +1.75, median +3.83 (median worst +11.29 at peak 1).
* **GAT/VST gain** = PSNR(VST) - PSNR(MM-A), mean dB:
  Wiener +2.14, BM3D +1.17, NLM +0.98, median +0.16, linear/wavelet about 0.
* **Best in every regime:** BM3D + VST (21.75 / 25.05 / 28.05 dB at peak 1-2 / 5-10 / 30).
* **Practical cost of noise estimates:**
  * A blind sigma estimate is 0.82-0.95 x the true level, which costs another 1.0-1.4 dB for sigma-driven methods.
  * Using the read noise only (MM-C) loses 3-12 dB.
* **Why (method-noise study, report section 7.5):**
  * Wiener, NLM and BM3D remove too little noise under mismatch, and the GAT fixes it.
  * The median is biased (it darkens the image about 26 grey levels at peak 2), and the GAT only partly fixes it.
* **Inverse GAT:** closed-form equals exact unbiased within 0.02 dB; the algebraic inverse loses 2.8 dB at peak 1.

The full story is in `report/report.md`; the practical advice is in section 8 and `results/phase2/decision_guide.md`.

## 3. Where things are

```
report/report.md            final report (Markdown)
report/mismatch_protocol.md definition of the arms M0, X0, MM-A, MM-B, MM-C, VST
results/phase2/             all tables (tables/*.md, *.csv) and figures (figures/F1..F7)
results/*.csv               raw benchmark results (do not edit by hand)
notebooks/                  01-02 Phase 1 demos, 03 experiments demo, 04 analysis walkthrough
analysis/phase2_report.py   regenerates every table, figure and the decision guide from the CSVs
kaggle/                     scripts to rerun the heavy benchmark on Kaggle (see kaggle/README.md)
PROGRESS.md                 detailed checklist
```

## 4. Getting set up (about 10 min)

```bash
git clone https://github.com/kiran-r-10/Comparative-Study-of-Classical-Image-Denoising-Methods-Under-Noise-Model-Mismatch
cd Comparative-Study-of-Classical-Image-Denoising-Methods-Under-Noise-Model-Mismatch
python -m venv .venv && .venv/Scripts/activate      # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                                   # should print 232 passed
python -m analysis.phase2_report                      # regenerates results/phase2/ in about 1 min
```

The datasets are **not in git**. Download them into `data/set12`, `data/kodak24` and `data/bsd68` as described in `data/README.md`.
You only need them to rerun experiments. The report, tables and figures work from the committed CSVs.

## 5. Gotchas (read before running anything)

* **Do not rerun the benchmark on a laptop.** It is about 53 CPU-hours, 92 % of it BM3D. Use Kaggle with 4 parallel CPU kernels (`kaggle/README.md`). A GPU does not help; all methods are CPU-only.
* **The Kaggle kernels and dataset are under Roshan's account** (`roshanned/...`). A new person must:
  * pass their own Kaggle username to `kaggle/make_bundle.py` and `kaggle/make_kernels.py`;
  * upload the bundle again as their own private dataset.
* **On Windows**, run the `kaggle` CLI from PowerShell with native paths (Git Bash paths break the upload).
* **Kaggle limits:** 12 h per kernel, 5 concurrent CPU sessions.
* **Notebooks:** if `nbconvert --execute` fails with `No module named skimage`, Jupyter is using the system Python. Register the venv as a kernel:
  ```bash
  python -m ipykernel install --user --name denoise-venv
  jupyter nbconvert --execute --inplace --ExecutePreprocessor.kernel_name=denoise-venv notebooks/0X_*.ipynb
  ```
* **BM3D** output is not bit-for-bit reproducible across machines (differences around 1e-6); the tests allow for that.
* **Parameter policy** (`denoisers/policy.py`):
  * It is tuned on matched AWGN only, then frozen (`analysis/tune_policy.py`).
  * Do not retune it on Poisson-Gaussian data; that would invalidate the mismatch measurement.

## 6. To-do (optional, nothing is blocking)

These were not part of the original plan. Do them only if the course needs them.

- [ ] **Submission format.** Convert `report/report.md` to PDF/Word if the course requires it; add the team header and roll numbers on the title page. Check the figures render. They are referenced by relative paths `../results/...`.
- [ ] **Slides / presentation**, if a presentation is required.
  * Suggested figures: F2 (PSNR vs peak by arm), F3 (penalty heatmap), F4 (VST gain), `results/figures/method_noise_01.png`, F6 (ranking).
  * Suggested story: setup, then penalty, then why (method noise), then the GAT fix, then the decision guide.
- [ ] **Final proofread by both team members**, especially the Part A sections 1-4 (Kiran) and Part B sections 5-8 (Roshan). Every number in the report was checked against the CSVs. If you change a number, regenerate the tables with `python -m analysis.phase2_report`; do not hand-edit them.
- [ ] **Housekeeping:** the branch `phase2-complete` is already merged into `main` and can be deleted (`git push origin --delete phase2-complete`).
- [ ] **Future work** (listed in report section 10, not expected): colour images (CBSD68), real-noise datasets (SIDD/DND), a PG-tuned parameter policy, more repeats on Kodak24/BSD68.

## 7. Notes for Claude (if you are the assistant picking this up)

* The project is finished. Do not restart or rerun experiments unless the user explicitly asks; all results are committed.
* Heavy compute goes to Kaggle, never the user's laptop.
* Source of truth for numbers:
  * the CSVs in `results/` and the generated tables in `results/phase2/tables/`;
  * the report quotes them. Verify against them before changing any claim.
* Commit to `main` only after `git fetch` and checking `git log HEAD..origin/main` for others' commits; resolve conflicts rather than force-pushing.
* Run `python -m pytest -q` before every commit.
