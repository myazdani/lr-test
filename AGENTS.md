# Agent Notes: MNIST LR Fairness

Purpose
- This repo contains a single experiment script: `scripts/mnist_lr_fairness.py`.
- It compares Adam vs SGD under two protocols: same LR (Protocol A) and equal tuning budget (Protocol B).

How To Run
- Preferred environment: `ml` conda env.
- Default run:
  - `python -u scripts/mnist_lr_fairness.py`
- Full sweep with 10 epochs:
  - `python -u scripts/mnist_lr_fairness.py --epochs 10`
- Tight/quick run (for smoke test):
  - `python -u scripts/mnist_lr_fairness.py --epochs 1 --adam-lrs 1e-3 --sgd-lrs 1e-1 --same-lr 1e-3`

Outputs
- Results JSON: `results/results.json`
- Report artifacts:
  - `reports/report.md`
  - `reports/results_table.csv`
  - `reports/results_table.md`
  - `reports/fig_accuracy_vs_lr.png`
  - `reports/fig_time_vs_lr.png`

Known Pitfalls (macOS + OpenMP)
- Some environments can fail with:
  - `OMP: Error #179: Function Can't open SHM2 failed`
- If this happens, try these env vars before running:
  - `export KMP_SHM=0`
  - `export OMP_NUM_THREADS=1`
  - `export MKL_NUM_THREADS=1`
  - `export OPENBLAS_NUM_THREADS=1`
  - `export VECLIB_MAXIMUM_THREADS=1`
  - `export NUMEXPR_NUM_THREADS=1`
- If the error persists, reinstall a different CPU PyTorch build or use an Apple Silicon machine with MPS enabled.

Design Notes
- Evaluation runs on CPU for stability across backends.
- `num_workers=0` is used for DataLoader to avoid macOS issues.
