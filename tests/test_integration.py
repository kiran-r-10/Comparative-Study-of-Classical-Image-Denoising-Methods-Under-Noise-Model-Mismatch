"""Phase 1 integration test (shared Part A + Part B).

One real Set12 image, every implemented method, one noise setting (AWGN,
sigma = 25/255).  Uses Part A's loader and noise generator and Part B's
denoisers and metrics together.  Skipped (not failed) if Set12 is not in data/.

Phase 2: all seven methods, plus a Poisson-Gaussian case through both the
direct (MM-A) and the VST pipeline with the frozen parameter policy.
"""

import numpy as np
import pytest

from denoisers import METHODS, denoise
from experiments import params_for
from experiments.runner import vst_pipeline
from metrics import method_noise, method_noise_stats, psnr, ssim, timed
from noise import add_awgn, add_poisson_gaussian, alpha_from_peak, sigma_equal_variance
from utils.data_loader import load_dataset
from utils.seed import make_rng

METHODS_UNDER_TEST = METHODS
SIGMA = 25 / 255


@pytest.fixture(scope="module")
def image():
    try:
        name, x = load_dataset("set12", max_images=1)[0]
    except FileNotFoundError:
        pytest.skip("Set12 not found in data/set12 (see data/README.md)")
    return name, x


@pytest.mark.parametrize("method", METHODS_UNDER_TEST)
def test_end_to_end_one_image_one_noise_setting(image, method):
    name, x = image
    z = add_awgn(x, SIGMA, make_rng(2026, name, 25, "integration"))
    params = {"noise_sigma": SIGMA} if method == "wiener" else {}

    x_hat, dt = timed(denoise, method, z, params)

    assert x_hat.shape == x.shape and x_hat.dtype == np.float64
    assert np.all(np.isfinite(x_hat))
    assert dt > 0
    assert method_noise(z, x_hat).shape == x.shape

    p_noisy, p_den = psnr(x, z), psnr(x, x_hat)
    assert p_den > p_noisy, f"{method}: {p_den:.2f} dB not better than noisy {p_noisy:.2f} dB"
    assert 0.0 < ssim(x, x_hat) <= 1.0


@pytest.mark.parametrize("method", METHODS_UNDER_TEST)
def test_poisson_gaussian_direct_and_vst(image, method):
    name, x = image
    alpha, sr = alpha_from_peak(10), 5 / 255
    z = add_poisson_gaussian(x, alpha, sr, make_rng(2026, name, "pg", "integration"))
    s_eq = sigma_equal_variance(x, alpha, sr)

    direct = denoise(method, z, params_for(method, s_eq, "image"))
    vst = vst_pipeline(method, z, alpha, sr)
    for x_hat in (direct, vst):
        assert x_hat.shape == x.shape and np.all(np.isfinite(x_hat))
        assert 0.0 <= x_hat.min() and x_hat.max() <= 1.0
        assert psnr(x, x_hat) > psnr(x, z)
    stats = method_noise_stats(x, z, vst)
    assert 0 < stats["noise_corr"] <= 1
