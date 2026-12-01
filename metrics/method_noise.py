"""Method noise (Part B).

Method noise = what the denoiser removed: ``r = z - x_hat`` (Buades, Coll,
Morel 2005).  For a good denoiser matched to the noise it looks like pure noise
with no image structure in it; visible edges / texture in it mean the method
removed signal.

Since ``z = x + n``, the method noise splits as ``r = n + (x - x_hat)``: the
true noise plus the estimation error.  ``method_noise_stats`` turns this into a
few numbers (Phase 2):

    mn_mean        mean of r                      (bias: ~0 for an unbiased method)
    mn_std         std of r
    energy_ratio   mean(r^2) / mean(n^2)          (1 = removed as much energy as
                                                   the noise has; < 1 under-smoothing,
                                                   > 1 removes signal as well)
    noise_corr     corr(r, n)                     (1 = removed exactly the noise)
    edge_corr      corr(local energy of r, |grad x|)
                                                  (structure: > 0 means the removed
                                                   energy concentrates on edges,
                                                   i.e. signal leaked into r)
    signal_leak    mean((x - x_hat)^2) / mean(r^2)
                                                  (share of method-noise energy that
                                                   is estimation error, not noise)

All except ``mn_mean`` / ``mn_std`` need the clean image, so they are
evaluation-only statistics (like PSNR).
"""

import numpy as np
from scipy import ndimage


def method_noise(z, x_hat):
    """Return the residual ``z - x_hat`` (same shape, float64, not clipped)."""
    z = np.asarray(z, dtype=np.float64)
    x_hat = np.asarray(x_hat, dtype=np.float64)
    if z.shape != x_hat.shape:
        raise ValueError(f"shape mismatch: {z.shape} vs {x_hat.shape}")
    return z - x_hat


def _corr(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else 0.0


def gradient_magnitude(x):
    """Sobel gradient magnitude (reflect borders)."""
    x = np.asarray(x, dtype=np.float64)
    return np.hypot(ndimage.sobel(x, 0, mode="reflect"), ndimage.sobel(x, 1, mode="reflect"))


def method_noise_stats(x, z, x_hat, energy_window=2.0):
    """Energy and structure statistics of the method noise (see module docstring).

    Parameters
    ----------
    x : clean image, z : noisy image, x_hat : denoised image (all 2D, same shape)
    energy_window : std (pixels) of the Gaussian window for the local energy of r
    """
    x = np.asarray(x, dtype=np.float64)
    r = method_noise(z, x_hat)
    if x.shape != r.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {r.shape}")
    n = np.asarray(z, dtype=np.float64) - x
    err = x - np.asarray(x_hat, dtype=np.float64)
    r_energy = float(np.mean(r**2))
    n_energy = float(np.mean(n**2))
    local_energy = ndimage.gaussian_filter(r**2, energy_window, mode="reflect")
    return {
        "mn_mean": float(r.mean()),
        "mn_std": float(r.std()),
        "energy_ratio": r_energy / n_energy if n_energy > 0 else float("nan"),
        "noise_corr": _corr(r, n),
        "edge_corr": _corr(local_energy, gradient_magnitude(x)),
        "signal_leak": float(np.mean(err**2)) / r_energy if r_energy > 0 else float("nan"),
    }
