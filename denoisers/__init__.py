"""Classical denoisers (Part B). Entry point: ``denoise(method, z, params)``."""

from .api import (
    DEFAULT_PARAMS,
    METHODS,
    PHASE1_METHODS,
    PHASE2_METHODS,
    denoise,
    get_default_params,
)
from .policy import policy_params
from .spatial import gaussian_filter, mean_filter, median_filter, wiener_filter
from .transform import bm3d_denoise, nlm_denoise, wavelet_denoise

__all__ = [
    "denoise",
    "get_default_params",
    "DEFAULT_PARAMS",
    "METHODS",
    "PHASE1_METHODS",
    "PHASE2_METHODS",
    "mean_filter",
    "gaussian_filter",
    "median_filter",
    "wiener_filter",
    "wavelet_denoise",
    "nlm_denoise",
    "bm3d_denoise",
    "policy_params",
]
