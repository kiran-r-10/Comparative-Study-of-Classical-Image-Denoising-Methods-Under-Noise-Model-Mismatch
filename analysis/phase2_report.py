"""Phase 2 analysis (Part B): tables, plots, robustness ranking, decision guide.

Reads the harness CSVs and writes everything the report needs:

    python -m analysis.phase2_report
    python -m analysis.phase2_report --results results/phase2_results.csv --out results/phase2

Inputs (results/):
    phase2_results.csv            main benchmark (required)
    phase2_results_estimates.csv  sigma rules A/B/C per image and PG setting
    phase2_vst_ablation.csv       Set12, VST with algebraic / exact inverse (optional)
    phase2_repeats.csv            Set12, 3 repeats (optional)

Outputs (``--out``, default results/phase2/):
    tables/*.md and *.csv         T1..T10, see ``TABLES`` below
    figures/*.png                 F1..F7
    decision_guide.md             data-driven decision guide
    summary.json                  headline numbers (used by the README / report)

Definitions (report/mismatch_protocol.md, section 3), all PAIRED per image,
method, PG setting and repeat:
    mismatch penalty   = PSNR(X0)  - PSNR(MM-A)
    VST gain           = PSNR(VST) - PSNR(MM-A)
    practical penalty  = PSNR(X0)  - PSNR(MM-B)    (blind sigma)
    naive penalty      = PSNR(X0)  - PSNR(MM-C)    (read noise only)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils import PROJECT_ROOT

METHODS = ["mean", "gaussian", "median", "wiener", "wavelet", "nlm", "bm3d"]
PG_ARMS = ["X0", "MM-A", "MM-B", "MM-C", "VST"]
DATASETS = ["set12", "kodak24", "bsd68"]

# Published matched-AWGN PSNR of BM3D (Zhang et al., DnCNN, IEEE TIP 2017, Tables II/III)
BM3D_LITERATURE = {("set12", 15): 32.37, ("set12", 25): 29.97, ("set12", 50): 26.72,
                   ("bsd68", 15): 31.07, ("bsd68", 25): 28.57, ("bsd68", 50): 25.62}

# Reference categorical palette (dataviz skill, light mode), fixed order
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_COLOR = dict(zip(METHODS, PALETTE))
ARM_COLOR = dict(zip(PG_ARMS, PALETTE))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def load_results(path):
    df = pd.read_csv(path)
    df["sigma_255"] = (df["sigma_true"] * 255).round(1)
    df["sr255"] = (df["sigma_read"] * 255).round().astype("Int64")
    df["peak"] = df["peak"].astype(float)
    df["method"] = pd.Categorical(df["method"], [m for m in METHODS if m in set(df["method"])],
                                  ordered=True)
    return df


def paired(df, metric="psnr"):
    """One row per (dataset, image, method, peak, sr255, repeat) with one column per PG arm."""
    pg = df[df["arm"].isin(PG_ARMS)]
    t = pg.pivot_table(index=["dataset", "image", "method", "peak", "sr255", "repeat"],
                       columns="arm", values=metric, observed=True).reset_index()
    t["penalty"] = t["X0"] - t["MM-A"]
    t["vst_gain"] = t["VST"] - t["MM-A"]
    t["penalty_B"] = t["X0"] - t["MM-B"]
    t["penalty_C"] = t["X0"] - t["MM-C"]
    t["vst_vs_x0"] = t["X0"] - t["VST"]
    return t


# ----------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------
def _save(table, out, name, title, note="", floatfmt=".2f"):
    table.to_csv(out / f"{name}.csv")
    md = [f"# {title}", ""]
    if note:
        md += [note, ""]
    md += [table.to_markdown(floatfmt=floatfmt), ""]
    (out / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    return table


def t1_matched(df, out):
    m0 = df[df["arm"] == "M0"]
    t = m0.pivot_table(index=["dataset", "sigma_255"], columns="method", values="psnr",
                       observed=True)
    t = t.reindex([d for d in DATASETS if d in t.index.get_level_values(0)], level=0)
    ref = pd.Series({k: v for k, v in BM3D_LITERATURE.items()}, name="bm3d_published")
    t = t.join(ref.rename_axis(["dataset", "sigma_255"]).to_frame().reset_index()
               .assign(sigma_255=lambda d: d["sigma_255"].astype(float))
               .set_index(["dataset", "sigma_255"]), how="left")
    s = m0.pivot_table(index=["dataset", "sigma_255"], columns="method", values="ssim", observed=True)
    _save(s, out, "T1b_matched_awgn_ssim", "T1b. Matched AWGN (M0): mean SSIM", floatfmt=".3f")
    return _save(t, out, "T1_matched_awgn_psnr", "T1. Matched AWGN (M0): mean PSNR (dB)",
                 "bm3d_published: BM3D in Zhang et al. (DnCNN, TIP 2017). Our BM3D should be within "
                 "~0.1-0.3 dB (different noise draws / implementation version).")


def t2_arms(df, out):
    pg = df[df["arm"].isin(PG_ARMS)]
    t = pg.pivot_table(index=["method", "peak"], columns="arm", values="psnr", observed=True)[PG_ARMS]
    noisy = pg[pg["arm"] == "MM-A"].groupby(["method", "peak"], observed=True)["noisy_psnr"].mean()
    t.insert(0, "noisy", noisy)
    return _save(t, out, "T2_psnr_by_arm_and_peak",
                 "T2. Mean PSNR (dB) per arm and peak (all datasets, read noise 0/5/10 averaged)")


def _by_peak(p, col):
    t = p.pivot_table(index="method", columns="peak", values=col, observed=True)
    t.columns = [f"peak {c:g}" for c in t.columns]
    return t


def _worst(p, col):
    """Worst (largest) mean value over the PG settings (peak, sr)."""
    return p.groupby(["method", "peak", "sr255"], observed=True)[col].mean().groupby(
        "method", observed=True).max()


def t3_penalty(p, out):
    t = _by_peak(p, "penalty")
    t["mean"] = p.groupby("method", observed=True)["penalty"].mean()
    t["worst setting"] = _worst(p, "penalty")
    t["% images > 0"] = p.groupby("method", observed=True)["penalty"].apply(lambda s: 100 * (s > 0).mean())
    return _save(t, out, "T3_mismatch_penalty",
                 "T3. Mismatch penalty PSNR(X0) - PSNR(MM-A) in dB (positive = hurt by signal-dependent noise)",
                 "Paired per image and setting. 'worst setting' = largest mean penalty over the 15 "
                 "(peak, read noise) settings.")


def t4_vst(p, out):
    t = _by_peak(p, "vst_gain")
    t["mean"] = p.groupby("method", observed=True)["vst_gain"].mean()
    t["X0 - VST"] = p.groupby("method", observed=True)["vst_vs_x0"].mean()
    return _save(t, out, "T4_vst_gain", "T4. VST gain PSNR(VST) - PSNR(MM-A) in dB",
                 "'X0 - VST': remaining gap to the equal-variance Gaussian case after the VST.")


def t5_practical(p, out):
    t = pd.DataFrame({
        "MM-A (oracle)": p.groupby("method", observed=True)["penalty"].mean(),
        "MM-B (blind)": p.groupby("method", observed=True)["penalty_B"].mean(),
        "MM-C (read only)": p.groupby("method", observed=True)["penalty_C"].mean(),
    })
    tb = _by_peak(p, "penalty_B").add_prefix("MM-B ")
    return _save(t.join(tb), out, "T5_practical_penalties",
                 "T5. Penalty vs X0 (dB) for the three sigma rules; MM-B per peak")


def t6_ssim(ps, out):
    t = _by_peak(ps, "penalty")
    t["mean"] = ps.groupby("method", observed=True)["penalty"].mean()
    t["VST gain (mean)"] = ps.groupby("method", observed=True)["vst_gain"].mean()
    return _save(t, out, "T6_ssim_penalty", "T6. SSIM mismatch penalty SSIM(X0) - SSIM(MM-A) and VST gain",
                 floatfmt=".4f")


def t7_runtime(df, out):
    d = df.assign(pipeline=np.where(df["arm"].str.startswith("VST"), "VST", "direct"))
    t = d.pivot_table(index="method", columns=["dataset", "pipeline"], values="time_s", observed=True)
    t = t.reindex(columns=[c for d_ in DATASETS for c in t.columns if c[0] == d_])
    t.columns = [f"{a} {b}" for a, b in t.columns]
    return _save(t, out, "T7_runtime", "T7. Mean runtime per call (s)", floatfmt=".4f")


def t8_ranking(p, df, out):
    pg = df[df["arm"].isin(PG_ARMS)]
    mean_psnr = pg.pivot_table(index="method", columns="arm", values="psnr", observed=True)
    t = pd.DataFrame({
        "mean penalty": p.groupby("method", observed=True)["penalty"].mean(),
        "worst penalty": _worst(p, "penalty"),
        "PSNR MM-A": mean_psnr["MM-A"],
        "PSNR MM-B": mean_psnr["MM-B"],
        "PSNR VST": mean_psnr["VST"],
        "VST gain": p.groupby("method", observed=True)["vst_gain"].mean(),
    })
    t["rank (mean)"] = t["mean penalty"].rank().astype(int)
    t["rank (worst)"] = t["worst penalty"].rank().astype(int)
    t["rank PSNR MM-A"] = t["PSNR MM-A"].rank(ascending=False).astype(int)
    t["best pipeline"] = np.where(t["PSNR VST"] > t["PSNR MM-A"], "VST", "direct")
    t = t.sort_values(["rank (mean)", "rank (worst)"])
    return _save(t, out, "T8_robustness_ranking",
                 "T8. Robustness ranking (1 = least hurt by the noise-model mismatch)",
                 "Ranks by mean and worst-case mismatch penalty (T3). A small penalty means robust to "
                 "the noise SHAPE; 'PSNR MM-A' says how good the method is in absolute terms.")


def t9_estimates(est, out):
    e = est.assign(sr255=(est["sigma_read"] * 255).round().astype(int),
                   ratio_blind=est["sigma_blind"] / est["sigma_eq"],
                   ratio_read=est["sigma_read_only"] / est["sigma_eq"])
    t = e.pivot_table(index="peak", columns="sr255", values=["ratio_blind", "ratio_read"])
    t.columns = [f"{a} sr={b}" for a, b in t.columns]
    return _save(t, out, "T9_sigma_estimates",
                 "T9. Assumed sigma relative to sigma_eq: blind estimate (B) and read-noise only (C)",
                 "1 = same as the oracle equal-variance level (A). B < 1: estimate_sigma (MAD of the "
                 "finest wavelet band) under-estimates the average PG noise level.", floatfmt=".3f")


def t10_ablation(df_main, abl, out):
    main = df_main[(df_main["dataset"] == "set12") & (df_main["arm"] == "VST")]
    both = pd.concat([main, abl], ignore_index=True)
    t = both.pivot_table(index=["method"], columns=["peak", "arm"], values="psnr", observed=True)
    t.columns = [f"p{a:g} {b}" for a, b in t.columns]
    agg = both.pivot_table(index="peak", columns="arm", values="psnr", observed=True)
    _save(agg, out, "T10_vst_inverse_ablation",
          "T10. Set12: VST with closed-form (VST), algebraic and exact unbiased inverse, mean PSNR (dB)")
    return t


def t11_repeats(rep, out):
    g = rep.groupby(["image", "method", "arm", "sigma_true", "peak", "sigma_read"], dropna=False,
                    observed=True)["psnr"].std()
    t = g.groupby(["method", "arm"], observed=True).mean().unstack()
    return _save(t, out, "T11_repeat_std", "T11. Set12, 3 repeats: mean std of PSNR over repeats (dB)",
                 "Small values (vs the differences in T3/T4) justify 1 repeat for the main benchmark.",
                 floatfmt=".3f")


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
def _style(ax, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.titlecolor": TEXT,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def _diverging():
    """Blue (positive = better) <- neutral gray -> red (negative = worse)."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("div", ["#ec4647", "#e8e8e8", "#257de0"])


def _log_peak_axis(ax, peaks):
    from matplotlib.ticker import NullFormatter
    ax.set_xscale("log")
    ax.set_xticks(list(peaks), [f"{v:g}" for v in peaks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def f1_matched(t1, fig_dir):
    plt = _plt()
    ds = [d for d in DATASETS if d in t1.index.get_level_values(0)]
    meths = [m for m in METHODS if m in t1.columns]
    fig, axes = plt.subplots(1, len(ds), figsize=(4.2 * len(ds) + 1.5, 3.8), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], ds):
        sub = t1.loc[d]
        sig = list(sub.index)
        w = 0.8 / len(meths)
        for i, m in enumerate(meths):
            xs = np.arange(len(sig)) + (i - (len(meths) - 1) / 2) * w
            ax.bar(xs, sub[m], width=w * 0.9, color=METHOD_COLOR[m], label=m)
        if "bm3d_published" in sub and sub["bm3d_published"].notna().any():
            ax.scatter(np.arange(len(sig)) + (len(meths) - 1) / 2 * w, sub["bm3d_published"],
                       marker="_", s=120, color=TEXT, zorder=5, label="BM3D published")
        ax.set_xticks(range(len(sig)), [f"σ={s:g}" for s in sig])
        ax.set_ylim(15, None)
        ax.set_title(d, fontsize=10)
        _style(ax, ylabel="PSNR (dB)" if d == ds[0] else None)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Matched AWGN (M0): PSNR per method", fontsize=11)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(fig_dir / "F1_matched_awgn.png", dpi=150)
    plt.close(fig)


def f2_arms(df, fig_dir):
    plt = _plt()
    pg = df[df["arm"].isin(PG_ARMS)]
    meths = [m for m in METHODS if m in set(pg["method"])]
    g = pg.groupby(["method", "arm", "peak"], observed=True)["psnr"].mean()
    n = len(meths)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.8 * rows), sharex=True, sharey=True,
                             squeeze=False)
    for k, m in enumerate(meths):
        ax = axes[k // cols][k % cols]
        for arm in PG_ARMS:
            s = g.loc[(m, arm)]
            ax.plot(s.index, s.values, marker="o", ms=3.5, lw=2, color=ARM_COLOR[arm], label=arm)
        _log_peak_axis(ax, sorted(pg["peak"].unique()))
        ax.set_title(m, fontsize=10)
        _style(ax, xlabel="peak" if k // cols == rows - 1 else None,
               ylabel="PSNR (dB)" if k % cols == 0 else None)
    for k in range(n, rows * cols):
        axes[k // cols][k % cols].axis("off")
        above = axes[k // cols - 1][k % cols] if k // cols > 0 else None
        if above is not None:          # panel above an empty slot keeps its x labels
            above.tick_params(labelbottom=True)
            above.set_xlabel("peak", color=TEXT2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    spare = axes[-1][-1] if n < rows * cols else None
    if spare is not None:
        spare.legend(handles, labels, loc="center", frameon=False, fontsize=9, title="arm")
    else:
        fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("PSNR vs peak (Poisson-Gaussian), mean over images and read-noise levels", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "F2_psnr_vs_peak_by_arm.png", dpi=150)
    plt.close(fig)


def _heatmap(t, title, fname, fig_dir, label, diverging=False):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(1.1 * t.shape[1] + 2.4, 0.45 * t.shape[0] + 1.4))
    v = np.nanmax(np.abs(t.values))
    if diverging:
        im = ax.imshow(t.values, cmap=_diverging(), vmin=-v, vmax=v, aspect="auto")
    else:
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("seq", ["#f1f6fd", "#257de0", "#0d3f7a"])
        im = ax.imshow(t.values, cmap=cmap, vmin=min(0, np.nanmin(t.values)), vmax=v, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            val = t.values[i, j]
            dark = abs(val) > 0.6 * v
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if dark else TEXT)
    ax.set_xticks(range(t.shape[1]), list(t.columns))
    ax.set_yticks(range(t.shape[0]), list(t.index))
    ax.tick_params(length=0, colors=TEXT2)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label(label, color=TEXT2)
    cb.outline.set_visible(False)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / fname, dpi=150)
    plt.close(fig)


def f5_runtime(t7, fig_dir):
    plt = _plt()
    cols = [c for c in t7.columns if c.endswith("direct")]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    w = 0.8 / max(1, len(cols))
    for i, c in enumerate(cols):
        xs = np.arange(len(t7)) + (i - (len(cols) - 1) / 2) * w
        ax.bar(xs, t7[c], width=w * 0.9, color=PALETTE[i], label=c.replace(" direct", ""))
    ax.set_yscale("log")
    ax.set_xticks(range(len(t7)), list(t7.index))
    _style(ax, ylabel="seconds per image (log)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Runtime per call (direct pipeline)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "F5_runtime.png", dpi=150)
    plt.close(fig)


def f6_ranking(t8, fig_dir):
    plt = _plt()
    t = t8.sort_values("mean penalty", ascending=False)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    y = np.arange(len(t))
    ax.hlines(y, t["mean penalty"], t["worst penalty"], color=GRID, lw=3)
    ax.scatter(t["mean penalty"], y, color=PALETTE[0], s=40, zorder=3, label="mean over settings")
    ax.scatter(t["worst penalty"], y, color=PALETTE[1], s=40, zorder=3, label="worst setting")
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(y, list(t.index))
    _style(ax, xlabel="mismatch penalty PSNR(X0) - PSNR(MM-A) (dB)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Robustness to noise-model mismatch (lower = more robust)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "F6_robustness_ranking.png", dpi=150)
    plt.close(fig)


def f7_ablation(agg, fig_dir):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    names = {"VST": "closed-form", "VST-algebraic": "algebraic", "VST-exact": "exact unbiased"}
    # closed-form and exact are almost identical: draw exact dashed with hollow markers on top
    styles = {"VST": dict(ls="-", marker="o", mfc=None),
              "VST-algebraic": dict(ls="-", marker="o", mfc=None),
              "VST-exact": dict(ls="--", marker="s", mfc="none")}
    for i, c in enumerate([c for c in ("VST", "VST-algebraic", "VST-exact") if c in agg.columns]):
        st = styles[c]
        ax.plot(agg.index, agg[c], ls=st["ls"], marker=st["marker"], ms=5, lw=2, color=PALETTE[i],
                mfc=st["mfc"] or PALETTE[i], label=names[c], zorder=3 + i)
    _log_peak_axis(ax, list(agg.index))
    _style(ax, xlabel="peak", ylabel="PSNR (dB)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Set12: inverse GAT ablation (mean over the 7 methods)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "F7_vst_inverse_ablation.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# decision guide
# ----------------------------------------------------------------------------
REGIMES = {"photon-starved (peak 1-2)": [1, 2], "moderate (peak 5-10)": [5, 10],
           "near-Gaussian (peak 30)": [30]}


def decision_guide(df, p, t8, out):
    pg = df[df["arm"].isin(PG_ARMS)]
    lines = ["# Decision guide (generated from the benchmark)", "",
             "All numbers: mean PSNR in dB over every image of Set12, Kodak24 and BSD68 and the three "
             "read-noise levels. 'direct' = method told the oracle equal-variance sigma (MM-A); "
             "'blind' = told estimate_sigma (MM-B); 'VST' = GAT -> method -> closed-form inverse.", ""]
    peaks_present = set(pg["peak"].unique())
    for regime, peaks in REGIMES.items():
        peaks = [q for q in peaks if q in peaks_present]
        if not peaks:
            continue
        sub = pg[pg["peak"].isin(peaks)]
        tab = sub.pivot_table(index="method", columns="arm", values="psnr", observed=True)
        best_overall = tab[["MM-A", "MM-B", "VST"]].stack().idxmax()
        lines += [f"## {regime}", ""]
        lines += [f"* Best combination: **{best_overall[0]} + "
                  f"{ {'MM-A': 'direct (oracle sigma)', 'MM-B': 'direct (blind sigma)', 'VST': 'VST'}[best_overall[1]] }** "
                  f"({tab.loc[best_overall]:.2f} dB)."]
        helps = [m for m in tab.index if tab.loc[m, "VST"] - tab.loc[m, "MM-A"] > 0.3]
        hurts = [m for m in tab.index if tab.loc[m, "VST"] - tab.loc[m, "MM-A"] < -0.3]
        neutral = [m for m in tab.index if m not in helps + hurts]
        if helps:
            lines.append("* VST helps (> +0.3 dB): " + ", ".join(
                f"{m} ({tab.loc[m, 'VST'] - tab.loc[m, 'MM-A']:+.2f})" for m in helps) + ".")
        if hurts:
            lines.append("* VST hurts (< -0.3 dB): " + ", ".join(
                f"{m} ({tab.loc[m, 'VST'] - tab.loc[m, 'MM-A']:+.2f})" for m in hurts) + ".")
        if neutral:
            lines.append("* VST about neutral (within 0.3 dB): " + ", ".join(neutral) + ".")
        blind = (tab["MM-B"] - tab["MM-A"])
        lines.append(f"* Blind sigma vs oracle sigma (direct): mean {blind.mean():+.2f} dB "
                     f"(range {blind.min():+.2f} to {blind.max():+.2f}).")
        order = tab["VST"].sort_values(ascending=False)
        lines.append("* Ranking with VST: " + " > ".join(f"{m} ({v:.2f})" for m, v in order.items()) + ".")
        lines.append("")

    most = t8["mean penalty"].idxmax()
    least = t8["mean penalty"].idxmin()
    lines += ["## Robustness (mismatch penalty, T3/T8)", "",
              f"* Least hurt by the noise shape: **{least}** (mean penalty "
              f"{t8.loc[least, 'mean penalty']:+.2f} dB); most hurt: **{most}** "
              f"({t8.loc[most, 'mean penalty']:+.2f} dB, worst setting {t8.loc[most, 'worst penalty']:+.2f} dB).",
              "* Ordering by mean penalty: " + " < ".join(
                  f"{m} ({v:+.2f})" for m, v in t8["mean penalty"].sort_values().items()) + ".",
              "",
              "## When to trust / not trust each method", ""]
    for m in t8.index:
        r = t8.loc[m]
        trust = "VST" if r["best pipeline"] == "VST" else "direct"
        lines.append(f"* **{m}**: penalty {r['mean penalty']:+.2f} dB mean / {r['worst penalty']:+.2f} dB "
                     f"worst; VST gain {r['VST gain']:+.2f} dB; use the {trust} pipeline on "
                     "Poisson-Gaussian data.")
    lines.append("")
    (out / "decision_guide.md").write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
def run(results=None, out=None):
    res_dir = PROJECT_ROOT / "results"
    results = Path(results or res_dir / "phase2_results.csv")
    out = Path(out or res_dir / "phase2")
    tab_dir, fig_dir = out / "tables", out / "figures"
    for d in (tab_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    df = load_results(results)
    p = paired(df, "psnr")
    ps = paired(df, "ssim")

    t1 = t1_matched(df, tab_dir)
    t2_arms(df, tab_dir)
    t3 = t3_penalty(p, tab_dir)
    t4 = t4_vst(p, tab_dir)
    t5_practical(p, tab_dir)
    t6_ssim(ps, tab_dir)
    t7 = t7_runtime(df, tab_dir)
    t8 = t8_ranking(p, df, tab_dir)

    est_path = results.with_name(results.stem + "_estimates.csv")
    if est_path.exists():
        t9_estimates(pd.read_csv(est_path), tab_dir)
    abl_path = results.with_name("phase2_vst_ablation.csv")
    agg = None
    if abl_path.exists():
        t10_ablation(df, load_results(abl_path), tab_dir)
        agg = pd.read_csv(tab_dir / "T10_vst_inverse_ablation.csv", index_col=0)
    rep_path = results.with_name("phase2_repeats.csv")
    if rep_path.exists():
        t11_repeats(load_results(rep_path), tab_dir)

    f1_matched(t1, fig_dir)
    f2_arms(df, fig_dir)
    _heatmap(t3[[c for c in t3.columns if c.startswith("peak")]],
             "Mismatch penalty PSNR(X0) - PSNR(MM-A) (dB)", "F3_penalty_heatmap.png", fig_dir, "dB")
    _heatmap(t4[[c for c in t4.columns if c.startswith("peak")]],
             "VST gain PSNR(VST) - PSNR(MM-A) (dB)", "F4_vst_gain_heatmap.png", fig_dir, "dB",
             diverging=True)
    f5_runtime(t7, fig_dir)
    f6_ranking(t8, fig_dir)
    if agg is not None:
        f7_ablation(agg, fig_dir)

    guide = decision_guide(df, p, t8, out)
    summary = {
        "rows": int(len(df)),
        "images": int(df.groupby("dataset")["image"].nunique().sum()),
        "methods": [str(m) for m in df["method"].cat.categories],
        "mean_penalty_db": t8["mean penalty"].round(3).to_dict(),
        "worst_penalty_db": t8["worst penalty"].round(3).to_dict(),
        "vst_gain_db": t8["VST gain"].round(3).to_dict(),
        "robustness_order": list(t8.index),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(guide)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    run(a.results, a.out)


if __name__ == "__main__":
    main()
