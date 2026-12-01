"""Stage the code + datasets for the private Kaggle dataset used by run_benchmark.py.

    python kaggle/make_bundle.py <staging_dir>
    kaggle datasets create -p <staging_dir>            # first time
    kaggle datasets version -p <staging_dir> -m "msg"  # later updates

Copies the files git knows about (tracked + untracked, not ignored) plus the
images in data/, as one ``repo.tar.gz`` archive (keeps the folder layout
intact on Kaggle).  The dataset is private unless you pass --public to Kaggle.
"""

import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLUG = "denoising-mismatch-bundle"


def main(staging, user):
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    files = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT,
                                    text=True).splitlines()
    files = [f for f in files if not f.startswith("results/phase2_") and (ROOT / f).is_file()]
    files += [str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "data").rglob("*")
              if p.is_file() and p.name != "README.md"]
    with tarfile.open(staging / "repo.tar.gz", "w:gz") as tar:
        for f in sorted(set(files)):
            tar.add(ROOT / f, arcname=f"repo/{f}")
    meta = {"title": "Denoising mismatch bundle", "id": f"{user}/{SLUG}",
            "licenses": [{"name": "other"}]}
    (staging / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(set(files))} files -> {staging / 'repo.tar.gz'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "roshanned")
