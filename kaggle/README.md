# Running the heavy jobs on Kaggle

The full benchmark (7 methods x 6 arms x 104 images = 56,784 denoiser calls) needs about
53 CPU-hours single-threaded; BM3D alone is 49 of them (18-31 s per call on one Kaggle
thread). These scripts run it on free Kaggle **CPU** kernels instead of a laptop.
A GPU does not help: BM3D, NLM (skimage) and the wavelet code are CPU-only.

A single kernel is NOT enough: Kaggle stops a kernel after 12 hours. Split the work
into 4 parallel kernels (about 4.2 hours each) plus one "extras" kernel. Kaggle allows
5 batch CPU sessions at a time.

```bash
# 1. stage code + datasets (data/ must be filled, see data/README.md), upload as a PRIVATE dataset
python kaggle/make_bundle.py /tmp/bundle <kaggle-username>
kaggle datasets create -p /tmp/bundle                      # first time
kaggle datasets version -p /tmp/bundle -m "update"         # after code changes

# 2. make and push the kernels (main0..main3 + extras)
python kaggle/make_kernels.py /tmp/kernels 4 <kaggle-username>
for d in /tmp/kernels/*/; do kaggle kernels push -p "$d"; done
kaggle kernels status <user>/denoising-mismatch-main0      # ... main3, extras

# 3. when they are COMPLETE: download and merge
for k in main0 main1 main2 main3 extras; do kaggle kernels output <user>/denoising-mismatch-$k -p out/$k; done
python -m experiments.merge results/phase2_results.csv      out/main*/outputs/shards/main_*.csv
python -m experiments.merge results/phase2_repeats.csv      out/extras/outputs/shards/rep_*.csv
python -m experiments.merge results/phase2_vst_ablation.csv out/extras/outputs/shards/vst_*.csv
cp out/extras/outputs/method_noise* results/ && cp out/extras/outputs/figures/* results/figures/

# 4. tables, plots, ranking, decision guide (fast, local)
python -m analysis.phase2_report
```

On Windows, run the `kaggle` commands from PowerShell with native paths (the CLI mangles
`C:/...` paths given from Git Bash).

`run_benchmark.py` is the kernel script. Its `PART` line selects the work ("all",
"main:K/N" or "extras"); `make_kernels.py` writes one copy per kernel. Inside a kernel, jobs
run as parallel single-threaded processes (one per CPU), and every shard CSV is written
incrementally to `/kaggle/working/outputs/shards/`, so a timeout keeps all finished settings.
`outputs/status.json` lists every job's exit code and duration; `outputs/logs/` has one log per
job. The kernels need internet (they `pip install bm3d`).
