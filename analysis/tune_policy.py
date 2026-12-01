"""Parameter-policy tuning on MATCHED AWGN only (protocol section 7, decision 2).

For every method and every candidate parameter value, denoise Set12 under
matched AWGN at several noise levels and record the mean PSNR.  The policy in
``denoisers/policy.py`` is read off this table once and then FROZEN for every
arm (M0, X0, MM-A/B/C, VST).  No Poisson-Gaussian data is ever used here, so no
arm is tuned on its own noisy data.

The sigma grid goes beyond the 15/25/50 of the benchmark because the policy is
also evaluated at sigma_eq (up to ~170/255 at peak 1) and, through the relative
level sigma / data_range, in the GAT domain.

    python -m analysis.tune_policy                  # Set12, all levels
    python -m analysis.tune_policy --max-images 4   # quick

Writes results/policy_tuning.csv (all candidates) and
results/policy_tuning_best.md (best candidate per method and sigma).
"""

import argparse
from pathlib import Path

import pandas as pd

from denoisers import denoise
from metrics import psnr
from noise import add_awgn
from utils import PROJECT_ROOT, load_dataset, make_rng

SIGMAS_255 = (5, 10, 15, 25, 35, 50, 75, 100, 150)


def candidates(sigma):
    """(method, label, params) to try at noise std ``sigma`` ([0, 1] units)."""
    for size in (3, 5, 7, 9, 11):
        yield "mean", f"size={size}", {"size": size}
        yield "median", f"size={size}", {"size": size}
    for fs in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0):
        yield "gaussian", f"filter_sigma={fs}", {"filter_sigma": fs}
    for size in (3, 5, 7, 9):
        yield "wiener", f"size={size}", {"size": size, "noise_sigma": sigma}
    for tm in ("BayesShrink", "VisuShrink"):
        for wv in ("db1", "db4", "sym8"):
            yield "wavelet", f"{tm},{wv}", {"noise_sigma": sigma, "threshold_method": tm,
                                            "wavelet": wv}
    for k in (0.4, 0.6, 0.8, 1.0, 1.2):
        yield "nlm", f"h={k}*sigma", {"h": k * sigma, "noise_sigma": sigma}


def run(max_images=None, out_dir=None, seed=2026):
    out_dir = Path(out_dir or PROJECT_ROOT / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    images = load_dataset("set12", max_images=max_images)
    rows = []
    for s255 in SIGMAS_255:
        sigma = s255 / 255.0
        for name, x in images:
            z = add_awgn(x, sigma, make_rng(seed, name, "tune", s255))
            for method, label, params in candidates(sigma):
                rows.append({"sigma_255": s255, "image": name, "method": method,
                             "candidate": label, "psnr": psnr(x, denoise(method, z, params))})
        print(f"sigma={s255} done")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "policy_tuning.csv", index=False)

    mean = df.groupby(["method", "sigma_255", "candidate"], as_index=False)["psnr"].mean()
    best = mean.loc[mean.groupby(["method", "sigma_255"])["psnr"].idxmax()]
    table = best.pivot(index="sigma_255", columns="method", values="candidate")
    gain = best.pivot(index="sigma_255", columns="method", values="psnr").round(2)
    md = ["# Parameter-policy tuning (Set12, matched AWGN, mean PSNR)", "",
          "Best candidate per method and noise level:", "", table.to_markdown(), "",
          "Its mean PSNR (dB):", "", gain.to_markdown(), ""]
    (out_dir / "policy_tuning_best.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return df


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    a = p.parse_args(argv)
    run(a.max_images, a.out_dir)


if __name__ == "__main__":
    main()
