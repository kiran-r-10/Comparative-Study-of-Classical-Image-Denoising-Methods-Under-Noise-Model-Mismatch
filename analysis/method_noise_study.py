"""Method-noise study (Part B, Phase 2): energy and structure of z - x_hat.

For every Set12 image, every method and a few representative settings, compute
``metrics.method_noise_stats`` for the arms that matter for the research
question:

    M0     AWGN(25/255), matched                    (reference behaviour)
    X0     AWGN(sigma_eq) of the PG setting         (same variance, Gaussian)
    MM-A   PG data, told sigma_eq                   (model mismatch)
    VST    PG data through GAT -> denoise -> inverse GAT

PG settings: peak in {2, 10}, read noise 5/255 (photon-starved vs moderate).
Noise and parameters come from the same building blocks as the harness
(``experiments.arms.build_cases``, ``experiments.params.params_for``,
``experiments.runner.vst_pipeline``), so the numbers are paired with the
benchmark.  Also saves a figure of the method-noise images of one image.

    python -m analysis.method_noise_study                 # all of Set12
    python -m analysis.method_noise_study --max-images 2  # quick

Outputs (results/): method_noise_stats.csv, method_noise_summary.md,
figures/method_noise_<image>.png
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from denoisers import METHODS, denoise
from experiments.arms import Setting, build_cases
from experiments.params import params_for
from experiments.runner import vst_pipeline
from metrics import method_noise, method_noise_stats, psnr
from utils import PROJECT_ROOT, load_dataset

SEED = 2026
SETTINGS = [
    Setting("awgn", "awgn_s25", sigma=25 / 255),
    Setting("pg", "pg_p2_r5", peak=2.0, sigma_read=5 / 255),
    Setting("pg", "pg_p10_r5", peak=10.0, sigma_read=5 / 255),
]
ARMS = ["M0", "X0", "MM-A", "VST"]


def _denoise_case(method, case):
    if case.pipeline == "vst":
        return vst_pipeline(method, case.z, case.alpha, case.sigma_read, case.vst_inverse)
    return denoise(method, case.z, params_for(method, case.sigma_assumed, "image"))


def run(max_images=None, out_dir=None, methods=METHODS, figure_image=0):
    out_dir = Path(out_dir or PROJECT_ROOT / "results")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    images = load_dataset("set12", max_images=max_images)
    rows, panels = [], {}
    for idx, (name, x) in enumerate(images):
        for setting in SETTINGS:
            cases, _ = build_cases(x, name, setting, ARMS, SEED, 0)
            for case in cases:
                for method in methods:
                    x_hat = _denoise_case(method, case)
                    s = method_noise_stats(x, case.z, x_hat)
                    rows.append({"image": name, "setting": setting.setting_id, "arm": case.arm,
                                 "method": method, "psnr": psnr(x, x_hat), **s})
                    if idx == figure_image and setting.setting_id == "pg_p2_r5":
                        panels[(case.arm, method)] = method_noise(case.z, x_hat)
        print(f"{name} done")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "method_noise_stats.csv", index=False)

    cols = ["energy_ratio", "noise_corr", "edge_corr", "signal_leak", "mn_mean"]
    summ = df.groupby(["setting", "arm", "method"])[cols].mean().round(3)
    (out_dir / "method_noise_summary.md").write_text(
        "# Method-noise statistics (Set12, mean over images)\n\n"
        "See metrics/method_noise.py for definitions.\n\n" + summ.to_markdown() + "\n",
        encoding="utf-8")
    if panels:
        _figure(panels, images[figure_image][0], fig_dir, methods)
    return df


def _figure(panels, image_name, fig_dir, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [a for a in ("X0", "MM-A", "VST") if (a, methods[0]) in panels]
    fig, axes = plt.subplots(len(arms), len(methods), figsize=(2.1 * len(methods), 2.3 * len(arms)),
                             squeeze=False)
    lim = 0.25
    for i, arm in enumerate(arms):
        for j, m in enumerate(methods):
            ax = axes[i, j]
            ax.imshow(np.clip(panels[(arm, m)], -lim, lim), cmap="gray", vmin=-lim, vmax=lim)
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(m, fontsize=10)
            if j == 0:
                ax.set_ylabel(arm, fontsize=10)
    fig.suptitle(f"Method noise z - x_hat, {image_name}, PG peak 2, read noise 5/255 "
                 f"(X0: AWGN of equal variance)", fontsize=10)
    fig.tight_layout()
    stem = Path(image_name).stem
    path = fig_dir / f"method_noise_{stem}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    _to_gray(path)


def _to_gray(path):
    """The figure is grayscale: store it as 8-bit L (several times smaller than RGBA)."""
    try:
        from PIL import Image
    except ImportError:
        return
    Image.open(path).convert("L").save(path, optimize=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    a = p.parse_args(argv)
    run(a.max_images, a.out_dir)


if __name__ == "__main__":
    main()
