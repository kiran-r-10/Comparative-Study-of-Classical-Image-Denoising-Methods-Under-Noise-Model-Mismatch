"""Run every heavy job of the project on a Kaggle CPU kernel.

Kaggle kernel entry point (pushed with ``kaggle kernels push -p kaggle``, see
kaggle/README.md).  The project code and the three datasets come from a private
Kaggle dataset (the bundle made by ``kaggle/make_bundle.py``).

A GPU does not help: BM3D, NLM (skimage) and the wavelet code are CPU-only, so
the jobs are run as parallel single-threaded processes, one per CPU core.

Jobs (all write CSVs under results/):
    main benchmark  all datasets, 7 methods, 6 arms, 1 repeat   (sharded)
    repeats         Set12, 3 repeats, all arms                  (sharded)
    vst ablation    Set12, VST arm with the algebraic and exact inverses
    method noise    Set12, method-noise statistics + figure

Everything ends up in /kaggle/working/outputs/ (download with
``kaggle kernels output <user>/<kernel> -p <dir>``).
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Which part of the work this kernel runs (kaggle/make_kernels.py rewrites this line):
#   "all"        everything below in one kernel
#   "main:K/N"   main benchmark, images with index % N == K (one of N parallel kernels)
#   "extras"     Set12 repeats + VST inverse ablation + method-noise study
PART = "all"

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd() / "kaggle_work"
REPO = WORK / "repo"
OUT = WORK / "outputs"


def find_repo():
    """Locate run_experiments.py in /kaggle/input (extracting an archive if needed)."""
    roots = [Path("/kaggle/input")] if Path("/kaggle/input").exists() else [Path.cwd()]
    for root in roots:
        hits = sorted(root.rglob("run_experiments.py"))
        if hits:
            return hits[0].parent
        for arc in list(root.rglob("*.tar.gz")) + list(root.rglob("*.zip")):
            dest = WORK / "extracted"
            dest.mkdir(parents=True, exist_ok=True)
            if arc.suffix == ".zip":
                zipfile.ZipFile(arc).extractall(dest)
            else:
                with tarfile.open(arc) as t:
                    t.extractall(dest)
            hits = sorted(dest.rglob("run_experiments.py"))
            if hits:
                return hits[0].parent
    raise FileNotFoundError("run_experiments.py not found in the attached dataset")


def sh(cmd, log):
    with open(log, "w") as fh:
        return subprocess.call(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT,
                               env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                    "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"})


def main():
    t0 = time.time()
    src = find_repo()
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(src, REPO)
    print("repo:", src, "->", REPO, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bm3d", "PyWavelets",
                           "tabulate", "PyYAML", "tqdm"])

    ncpu = os.cpu_count() or 4
    py = [sys.executable]
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    shards = OUT / "shards"          # written incrementally: survives a timeout
    shards.mkdir(parents=True, exist_ok=True)
    jobs = []
    if PART == "all" or PART.startswith("main"):
        k0, n0 = (0, 1) if PART == "all" else (int(v) for v in PART.split(":")[1].split("/"))
        sub = 2 * ncpu               # more sub-shards than cores: better load balance
        for j in range(sub):
            idx, tot = k0 + n0 * j, n0 * sub     # union over j == images with i % n0 == k0
            jobs.append((f"main_{idx}", py + ["run_experiments.py", "--datasets", "set12", "kodak24",
                                              "bsd68", "--shard", f"{idx}/{tot}",
                                              "--out", str(shards / f"main_{idx}.csv"), "--overwrite"]))
    if PART in ("all", "extras"):
        for k in range(ncpu):
            jobs.append((f"rep_{k}", py + ["run_experiments.py", "--datasets", "set12", "--repeats", "3",
                                           "--shard", f"{k}/{ncpu}", "--out", str(shards / f"rep_{k}.csv"),
                                           "--overwrite"]))
        for inv in ("algebraic", "exact"):
            jobs.append((f"vst_{inv}", py + ["run_experiments.py", "--datasets", "set12", "--arms", "VST",
                                             "--vst-inverse", inv, "--out", str(shards / f"vst_{inv}.csv"),
                                             "--overwrite"]))
        jobs.append(("method_noise", py + ["-m", "analysis.method_noise_study"]))

    print(f"{len(jobs)} jobs on {ncpu} CPUs", flush=True)
    status = {}

    def run(job):
        name, cmd = job
        t = time.time()
        rc = sh(cmd, logs / f"{name}.log")
        status[name] = {"rc": rc, "minutes": round((time.time() - t) / 60, 1)}
        print(f"[{time.strftime('%H:%M:%S')}] {name}: rc={rc} {status[name]['minutes']} min", flush=True)

    with ThreadPoolExecutor(max_workers=ncpu) as pool:
        list(pool.map(run, jobs))

    merge = py + ["-m", "experiments.merge"]
    for name, pat in (("phase2_results", "main_*.csv"), ("phase2_repeats", "rep_*.csv"),
                      ("phase2_vst_ablation", "vst_*.csv")):
        parts = sorted(p for p in shards.glob(pat) if not p.name.endswith("_estimates.csv"))
        parts += sorted(shards.glob(pat.replace(".csv", "_estimates.csv")))
        if parts:
            sh(merge + [str(OUT / f"{name}.csv")] + [str(p) for p in parts], logs / f"merge_{name}.log")

    res = REPO / "results"
    for p in res.glob("method_noise*"):
        shutil.copy2(p, OUT / p.name)
    if (res / "figures").exists():
        shutil.copytree(res / "figures", OUT / "figures", dirs_exist_ok=True)
    status["total_minutes"] = round((time.time() - t0) / 60, 1)
    status["cpus"] = ncpu
    status["part"] = PART
    (OUT / "status.json").write_text(json.dumps(status, indent=2))
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.rmtree(WORK / "extracted", ignore_errors=True)
    print(json.dumps(status, indent=2), flush=True)
    failed = [k for k, v in status.items() if isinstance(v, dict) and v["rc"] != 0]
    if failed:
        print("FAILED jobs:", failed, "(see outputs/logs)", flush=True)


if __name__ == "__main__":
    main()
