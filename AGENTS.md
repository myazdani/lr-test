# Agent Notes: Experiment Repo

Purpose
- This repo contains multiple fairness experiments on image classification datasets.
- Each experiment writes dataset-scoped outputs so runs do not overwrite each other.

Experiments
- `scripts/mnist_lr_fairness.py`
- Compares Adam vs SGD with:
- Protocol A: same LR.
- Protocol B: equal LR tuning budget.
- Supports `--dataset mnist|fashion_mnist`.
- `scripts/mnist_arch_hparam_fairness.py`
- Compares Standard MLP vs Residual MLP with:
- Stage 1: symmetric LR tuning.
- Stage 2: asymmetric non-LR tuning (Standard only).
- Stage 3: equal non-LR tuning budget (Residual too).
- Supports `--dataset mnist|fashion_mnist`.
- `scripts/mnist_nonlr_brittleness.py`
- Compares SGD vs Adam while holding LR fixed and sweeping only non-LR hyperparameters.
- Protocol A: same LR + default non-LR.
- Protocol B: same LR + equal-budget non-LR sweep.
- Protocol C: optional asymmetric non-LR sweep.

Environment
- Preferred env: `ml` conda environment.
- Activate before running:
- `conda activate ml`

Run Commands
- LR fairness, default:
- `python -u scripts/mnist_lr_fairness.py --dataset mnist`
- LR fairness, Fashion-MNIST:
- `python -u scripts/mnist_lr_fairness.py --dataset fashion_mnist`
- Arch+hparam fairness, default:
- `python -u scripts/mnist_arch_hparam_fairness.py --dataset mnist --stage all`
- Arch+hparam fairness, Fashion-MNIST:
- `python -u scripts/mnist_arch_hparam_fairness.py --dataset fashion_mnist --stage all`
- Non-LR brittleness (default A,B):
- `python -u scripts/mnist_nonlr_brittleness.py --protocols A,B --epochs 3 --trials 30 --lr 1e-3`
- Non-LR brittleness with asymmetric Protocol C:
- `python -u scripts/mnist_nonlr_brittleness.py --protocols A,B,C --epochs 3 --trials 30 --lr 1e-3`

Outputs (dataset-scoped)
- LR fairness:
- Results: `results/mnist_lr_fairness/<dataset>/results.json`
- Reports: `reports/mnist_lr_fairness/<dataset>/`
- Arch+hparam fairness:
- Results: `results/mnist_arch_hparam_fairness/<dataset>/results.json`
- Reports: `reports/mnist_arch_hparam_fairness/<dataset>/`
- Non-LR brittleness:
- Results: `results/mnist_nonlr_brittleness/<run_name>/results.json`
- Reports: `reports/mnist_nonlr_brittleness/<run_name>/`
- Repo indexes:
- `results/README.md`
- `reports/README.md`

Known Pitfalls (macOS + OpenMP)
- Some environments fail with:
- `OMP: Error #179: Function Can't open SHM2 failed`
- If this occurs, try:
- `export KMP_SHM=0`
- `export OMP_NUM_THREADS=1`
- `export MKL_NUM_THREADS=1`
- `export OPENBLAS_NUM_THREADS=1`
- `export VECLIB_MAXIMUM_THREADS=1`
- `export NUMEXPR_NUM_THREADS=1`
- If it still fails, reinstall a different CPU PyTorch build or run on Apple Silicon with MPS.

Design Notes
- Evaluation is forced to CPU for stability across backends.
- `num_workers=0` is used for DataLoader compatibility on macOS.
