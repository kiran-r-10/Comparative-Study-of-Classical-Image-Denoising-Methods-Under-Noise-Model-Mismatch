# CLAUDE.md

Start by reading `HANDOFF.md`: it has the current status, where everything is, what is left, and the gotchas.

Quick rules:
- The project is complete; do not rerun the benchmark unless asked. Heavy compute runs on Kaggle (`kaggle/README.md`), never locally.
- Numbers come from `results/*.csv` and `results/phase2/tables/`; regenerate with `python -m analysis.phase2_report`, never hand-edit tables.
- Run `python -m pytest -q` (232 tests) before committing; `git fetch` and check `origin/main` before pushing to `main`.
