"""Parameter policy (denoisers/policy.py), sharding and shard merging (Phase 2)."""

import numpy as np
import pandas as pd
import pytest

from denoisers import METHODS, denoise, policy_params
from denoisers.policy import TUNED_S255, _TABLE
from experiments.merge import merge
from experiments.runner import CSV_COLUMNS, parse_shard


@pytest.mark.parametrize("method", METHODS)
def test_policy_is_accepted_by_denoise_in_both_domains(method):
    z = np.random.default_rng(0).random((24, 24))
    for sigma, domain, rng in ((25 / 255, "image", 1.0), (1.0, "gat", 4.0)):
        out = denoise(method, z, {**policy_params(method, sigma, domain, rng), "clip": False})
        assert out.shape == z.shape and np.all(np.isfinite(out))


def test_policy_reproduces_the_tuned_table_at_the_tuned_levels():
    for i, s in enumerate(TUNED_S255):
        sigma = s / 255
        assert policy_params("mean", sigma)["size"] == _TABLE["mean_size"][i]
        assert policy_params("median", sigma)["size"] == _TABLE["median_size"][i]
        assert policy_params("wiener", sigma)["size"] == _TABLE["wiener_size"][i]
        assert policy_params("gaussian", sigma)["filter_sigma"] == pytest.approx(_TABLE["gaussian_fs"][i])
        assert policy_params("nlm", sigma)["h"] == pytest.approx(_TABLE["nlm_h_ratio"][i] * sigma)


def test_window_sizes_are_odd_and_monotone_in_sigma():
    sig = np.linspace(0, 1, 200)
    for m in ("mean", "median", "wiener"):
        sizes = [policy_params(m, s)["size"] for s in sig]
        assert all(v % 2 == 1 for v in sizes) and sizes == sorted(sizes)
    fs = [policy_params("gaussian", s)["filter_sigma"] for s in sig]
    assert fs == sorted(fs)


def test_policy_uses_relative_level_for_windows_and_absolute_sigma_for_levels():
    # sigma 1 in a GAT domain of range 10 is the same relative level as 25.5/255 in [0, 1]
    a = policy_params("median", 1.0, "gat", data_range=10.0)
    b = policy_params("median", 0.1, "image")
    assert a == b
    assert policy_params("bm3d", 1.0, "gat", 10.0)["noise_sigma"] == 1.0
    assert policy_params("wavelet", 0.1)["noise_sigma"] == 0.1


def test_policy_rejects_bad_input():
    with pytest.raises(ValueError):
        policy_params("mean", -0.1)
    with pytest.raises(ValueError):
        policy_params("mean", 0.1, "fourier")
    with pytest.raises(ValueError):
        policy_params("unknown", 0.1)


def test_parse_shard():
    assert parse_shard(None) is None
    assert parse_shard("2/5") == (2, 5)
    for bad in ("5/5", "x", "1/0", "-1/3"):
        with pytest.raises(ValueError):
            parse_shard(bad)


def test_merge_joins_shards_and_drops_duplicates(tmp_path):
    def row(img, method):
        r = dict.fromkeys(CSV_COLUMNS, 0.0)
        r.update(dataset="set12", image=img, method=method, arm="M0", noise_type="awgn",
                 sigma_true=0.1, peak=float("nan"), sigma_read=float("nan"), repeat=0, seed=1)
        return r

    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame([row("1", "mean"), row("2", "mean")]).to_csv(a, index=False)
    pd.DataFrame([row("2", "mean"), row("3", "bm3d")]).to_csv(b, index=False)
    n, m = merge(tmp_path / "all.csv", [a, b])
    assert (n, m) == (3, 0)
    assert list(pd.read_csv(tmp_path / "all.csv").columns) == CSV_COLUMNS
