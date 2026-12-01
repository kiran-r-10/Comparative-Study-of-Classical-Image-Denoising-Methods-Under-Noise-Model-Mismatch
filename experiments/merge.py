"""Join shard CSVs of the harness into one results CSV (and its estimates CSV).

    python -m experiments.merge results/phase2_results.csv results/shards/*.csv

Shard files ending in ``_estimates.csv`` are joined into
``<out>_estimates.csv``; all others into ``<out>``.  Duplicate rows (same
identifying key) are dropped, keeping the first occurrence, so merging is
idempotent and the result is identical to a single-process run up to row order.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from .runner import CSV_COLUMNS, ESTIMATE_COLUMNS, estimate_key, estimates_path, row_key


def _join(paths, columns, key_fn):
    frames = [pd.read_csv(p) for p in paths if Path(p).stat().st_size > 0]
    if not frames:
        return pd.DataFrame(columns=columns)
    df = pd.concat(frames, ignore_index=True)[columns]
    keys = [key_fn(r) for r in df.to_dict("records")]
    return df[~pd.Series(keys).duplicated().to_numpy()].reset_index(drop=True)


def merge(out, shard_paths):
    shard_paths = [Path(p) for p in shard_paths]
    est = [p for p in shard_paths if p.name.endswith("_estimates.csv")]
    res = [p for p in shard_paths if not p.name.endswith("_estimates.csv")]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = _join(res, CSV_COLUMNS, row_key)
    rows.to_csv(out, index=False)
    ests = _join(est, ESTIMATE_COLUMNS, estimate_key)
    ests.to_csv(estimates_path(out), index=False)
    return len(rows), len(ests)


def main(argv=None):
    p = argparse.ArgumentParser(description="Merge harness shard CSVs.")
    p.add_argument("out")
    p.add_argument("shards", nargs="+")
    a = p.parse_args(argv)
    n, m = merge(a.out, a.shards)
    print(f"wrote {n} rows to {a.out} and {m} rows to {estimates_path(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
