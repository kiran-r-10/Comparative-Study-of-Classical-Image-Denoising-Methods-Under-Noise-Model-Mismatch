"""Adapter: ``sigma_assumed`` -> concrete denoiser parameters.

THE ONLY PLACE where the harness knows how a noise level becomes parameters.
It delegates to Part B's frozen parameter policy,
``denoisers.policy.policy_params`` (see that module for the tuned table and how
it was obtained on matched AWGN only).

Arguments
---------
method          one of mean, gaussian, median, wiener, wavelet, nlm, bm3d
sigma_assumed   the noise std the method is told, in the units of the data it
                receives ([0, 1] units in the "image" domain, GAT units, where
                the true std is ~1, in the "gat" domain)
domain          "image" or "gat"
data_range      nominal dynamic range of the data (default 1.0 = image domain).
                Window / kernel sizes and the NLM h ratio use the *relative*
                level sigma_assumed / data_range. In the GAT domain the runner
                passes f(1) - f(0), computed from alpha and sigma_read only
                (never from the noisy data).
"""

from denoisers.policy import DOMAINS, policy_params

__all__ = ["DOMAINS", "params_for"]


def params_for(method, sigma_assumed, domain="image", data_range=1.0):
    """Parameter dict for ``denoisers.denoise(method, z, params)``."""
    return policy_params(method, sigma_assumed, domain, data_range)
