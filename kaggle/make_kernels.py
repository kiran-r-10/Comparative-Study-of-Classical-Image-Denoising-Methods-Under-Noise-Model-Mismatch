"""Split the Kaggle run into several kernels that run in parallel.

    python kaggle/make_kernels.py <staging_dir> [n_main=4] [user=roshanned]
    for d in <staging_dir>/*/; do kaggle kernels push -p "$d"; done

Makes n_main kernels "main:K/n_main" (each a 1/n_main slice of the images of the
main benchmark) plus one "extras" kernel (repeats, VST ablation, method noise).
Each kernel writes its shard CSVs to /kaggle/working/outputs/shards as it goes,
so a timeout keeps everything finished so far. Download all outputs and join
them with  python -m experiments.merge  (see kaggle/README.md).
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(staging, n_main=4, user="roshanned"):
    staging = Path(staging)
    code = (HERE / "run_benchmark.py").read_text(encoding="utf-8")
    meta = json.loads((HERE / "kernel-metadata.json").read_text(encoding="utf-8"))
    parts = [(f"main{k}", f"main:{k}/{n_main}") for k in range(n_main)] + [("extras", "extras")]
    for tag, part in parts:
        d = staging / tag
        d.mkdir(parents=True, exist_ok=True)
        (d / "run_benchmark.py").write_text(
            re.sub(r'^PART = ".*"$', f'PART = "{part}"', code, count=1, flags=re.M), encoding="utf-8")
        m = dict(meta, id=f"{user}/denoising-mismatch-{tag}", title=f"Denoising mismatch {tag}",
                 dataset_sources=[f"{user}/denoising-mismatch-bundle"])
        (d / "kernel-metadata.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(d, part)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]) if len(a) > 1 else 4, a[2] if len(a) > 2 else "roshanned")
