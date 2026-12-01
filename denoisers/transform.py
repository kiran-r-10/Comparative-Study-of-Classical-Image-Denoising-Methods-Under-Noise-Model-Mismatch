"""Transform-domain and non-local denoisers (Part B, Phase 2).

Wavelet soft-thresholding, Non-Local Means and BM3D.  Same conventions as
``spatial.py``: 2D float input, float64 output of the same shape, no clipping
here (``denoisers.denoise`` clips once, unless ``clip=False``).

Scale convention (protocol section 4): every noise-dependent quantity is
derived from ``noise_sigma``, never from fixed pixel values, so the same call
works in the [0, 1] image domain and in the GAT domain (noise std ~1, data
range ~2*sqrt(peak)).  None of the three wrappers clips or rescales its input:
skimage does not clip float inputs and BM3D works on any real range.
"""

import numpy as np
from skimage.restoration import denoise_nl_means, denoise_wavelet

from .spatial import _check_image

WAVELET_METHODS = ("BayesShrink", "VisuShrink")


def _check_sigma(noise_sigma, z=None):
    """Validate ``noise_sigma``.  ``None`` stays ``None``, unless ``z`` is given:
    then the noise std is estimated blindly from ``z`` (``estimate_sigma``)."""
    if noise_sigma is None:
        if z is None:
            return None
        from skimage.restoration import estimate_sigma
        return float(estimate_sigma(z))
    noise_sigma = float(noise_sigma)
    if not np.isfinite(noise_sigma) or noise_sigma < 0:
        raise ValueError(f"noise_sigma must be a finite non-negative number, got {noise_sigma!r}")
    return noise_sigma


def wavelet_denoise(z, noise_sigma=None, wavelet="db4", threshold_method="BayesShrink",
                    levels=None):
    """Wavelet soft-thresholding (``skimage.restoration.denoise_wavelet``).

    Parameters
    ----------
    noise_sigma : noise std in the units of ``z``; ``None`` lets skimage estimate
        it from the finest diagonal sub-band (MAD rule).
    wavelet : PyWavelets wavelet name.
    threshold_method : "BayesShrink" (sub-band adaptive threshold sigma^2/sigma_x)
        or "VisuShrink" (universal threshold sigma*sqrt(2 log N)).
    levels : number of decomposition levels (``None`` = skimage default, 3
        levels below the maximum).
    """
    z = _check_image(z)
    noise_sigma = _check_sigma(noise_sigma)
    if threshold_method not in WAVELET_METHODS:
        raise ValueError(f"threshold_method must be one of {WAVELET_METHODS}")
    if noise_sigma == 0.0:
        return z.copy()
    return denoise_wavelet(
        z, sigma=noise_sigma, wavelet=wavelet, mode="soft", wavelet_levels=levels,
        method=threshold_method, rescale_sigma=True,
    ).astype(np.float64)


def nlm_denoise(z, h=None, noise_sigma=None, patch_size=5, patch_distance=6, fast_mode=True):
    """Non-Local Means (``skimage.restoration.denoise_nl_means``).

    Parameters
    ----------
    h : filtering strength (same units as ``z``).  ``None`` -> ``0.8 * noise_sigma``.
    noise_sigma : noise std (``None`` -> blind estimate); skimage subtracts ``2 sigma^2`` from the patch
        distances, which is the standard (Buades et al.) bias correction.
    patch_size, patch_distance : patch side and search radius in pixels.
    fast_mode : skimage's fast (uniform-weight patch) implementation.
    """
    z = _check_image(z)
    noise_sigma = _check_sigma(noise_sigma, z)
    if h is None:
        h = 0.8 * noise_sigma
    if h < 0:
        raise ValueError("h must be non-negative")
    if h == 0.0:
        return z.copy()
    out = denoise_nl_means(
        z, h=float(h), sigma=noise_sigma, patch_size=int(patch_size),
        patch_distance=int(patch_distance), fast_mode=bool(fast_mode), preserve_range=True,
    )
    return np.asarray(out, dtype=np.float64)


def bm3d_denoise(z, noise_sigma=None, profile="np"):
    """BM3D (``bm3d.bm3d``, Makinen/Azzari/Foi reference implementation).

    Parameters
    ----------
    noise_sigma : noise std passed as ``sigma_psd`` (white noise); ``None`` ->
        blind estimate (``estimate_sigma``).
    profile : BM3D profile ("np" = normal profile, "refilter", "vn", "high", ...).
    """
    import bm3d  # imported lazily: the package is slow to import

    z = _check_image(z)
    noise_sigma = _check_sigma(noise_sigma, z)
    if noise_sigma == 0.0:
        return z.copy()
    out = bm3d.bm3d(z, sigma_psd=noise_sigma, profile=profile,
                    stage_arg=bm3d.BM3DStages.ALL_STAGES)
    return np.asarray(out, dtype=np.float64).reshape(z.shape)
