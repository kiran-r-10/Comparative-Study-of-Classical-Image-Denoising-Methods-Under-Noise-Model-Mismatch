"""Parameter policy (Part B, Phase 2): noise level -> denoiser parameters.

    params = policy_params(method, sigma, domain="image", data_range=1.0)
    x_hat  = denoise(method, z, params)

This is the single function that turns the noise std a method is *told*
(``sigma_assumed``, protocol section 2) into concrete parameters.  The harness
(``experiments/params.py``) calls it for every arm, so all arms share one
policy and no arm tunes on its own noisy data (protocol section 5).

How it was set (protocol section 7, decision 2)
-----------------------------------------------
``python -m analysis.tune_policy`` grid-searches every method on Set12 under
MATCHED AWGN only, at sigma in {5, 10, 15, 25, 35, 50, 75, 100, 150}/255
(``results/policy_tuning_best.md``).  The best value per level was copied into
the tables below and is now FROZEN.  The grid goes up to 150/255 because the
policy is also queried at sigma_eq (up to ~170/255 at peak 1) and in the GAT
domain.

Two kinds of quantity
---------------------
* Absolute noise levels (Wiener ``noise_sigma``, wavelet ``noise_sigma``, NLM
  ``noise_sigma`` and ``h``, BM3D ``noise_sigma``) are ``sigma`` itself, in the
  units of the data (protocol section 4: works unchanged in the GAT domain).
* Window / kernel sizes and the NLM ``h / sigma`` ratio depend on the RELATIVE
  level ``s255 = 255 * sigma / data_range``.  In the GAT domain the harness
  passes ``data_range = f(1) - f(0)``; without it ``sigma = 1`` would always
  select the widest window.

Lookup rule: discrete parameters (window sizes) take the value of the nearest
tuned level (breakpoints at the midpoints of the grid); continuous ones
(Gaussian ``filter_sigma``, NLM ``h / sigma``) are linearly interpolated in
``s255`` and held constant outside the tuned range.

Frozen table (best on matched AWGN, Set12)::

    s255             5    10   15    25   35   50   75   100  150
    mean   size      3    3    3     3    3    5    7    7    11
    median size      3    3    3     3    5    5    7    9    11
    gaussian fs      0.5  0.5  0.75  1.0  1.0  1.5  2.0  2.5  3.0
    wiener size      3    3    5     5    5    7    9    9    9
    nlm  h/sigma     0.8  0.8  0.8   0.6  0.6  0.6  0.6  0.8  1.2
    wavelet          BayesShrink + db4 (best for every s255 <= 50; fixed)
    bm3d             noise_sigma = sigma (the method's own design rule)
"""

import numpy as np

DOMAINS = ("image", "gat")

TUNED_S255 = np.array([5, 10, 15, 25, 35, 50, 75, 100, 150], dtype=float)
_TABLE = {
    "mean_size":       [3, 3, 3, 3, 3, 5, 7, 7, 11],
    "median_size":     [3, 3, 3, 3, 5, 5, 7, 9, 11],
    "gaussian_fs":     [0.5, 0.5, 0.75, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0],
    "wiener_size":     [3, 3, 5, 5, 5, 7, 9, 9, 9],
    "nlm_h_ratio":     [0.8, 0.8, 0.8, 0.6, 0.6, 0.6, 0.6, 0.8, 1.2],
}
WAVELET = {"wavelet": "db4", "threshold_method": "BayesShrink"}
NLM_PATCH = {"patch_size": 5, "patch_distance": 6, "fast_mode": True}


def _nearest(key, s255):
    """Value at the nearest tuned level (ties go to the smaller level)."""
    i = int(np.argmin(np.abs(TUNED_S255 - s255)))
    return int(_TABLE[key][i])


def _interp(key, s255):
    return float(np.interp(s255, TUNED_S255, _TABLE[key]))


def relative_level(sigma, data_range=1.0):
    """Noise level relative to the data range, in 8-bit units."""
    return 255.0 * float(sigma) / float(data_range)


def policy_params(method, sigma, domain="image", data_range=1.0):
    """Parameter dict for ``denoise(method, z, params)`` given the assumed noise std.

    Parameters
    ----------
    method : one of mean, gaussian, median, wiener, wavelet, nlm, bm3d
    sigma : assumed noise std, in the units of the data the method receives
    domain : "image" ([0, 1] data) or "gat" (stabilised data, sigma ~ 1)
    data_range : nominal range of the data (1.0 for images, f(1) - f(0) in GAT)
    """
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}, got '{domain}'")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma < 0 or data_range <= 0:
        raise ValueError("sigma must be finite and >= 0, data_range > 0")
    s255 = relative_level(sigma, data_range)

    if method == "mean":
        return {"size": _nearest("mean_size", s255)}
    if method == "median":
        return {"size": _nearest("median_size", s255)}
    if method == "gaussian":
        return {"filter_sigma": _interp("gaussian_fs", s255)}
    if method == "wiener":
        return {"size": _nearest("wiener_size", s255), "noise_sigma": sigma}
    if method == "wavelet":
        return {"noise_sigma": sigma, **WAVELET}
    if method == "nlm":
        return {"h": _interp("nlm_h_ratio", s255) * sigma, "noise_sigma": sigma, **NLM_PATCH}
    if method == "bm3d":
        return {"noise_sigma": sigma}
    raise ValueError(f"Unknown method '{method}'")
