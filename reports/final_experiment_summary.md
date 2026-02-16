# Final Experiment Summary

This report summarizes all completed experiment runs currently present in the repo.

## Scope
- Experiment A: `mnist_lr_fairness` (Adam vs SGD)
- Experiment B: `mnist_arch_hparam_fairness` (Standard vs Residual MLP)
- Datasets: `mnist`, `fashion_mnist`

## Run Inventory
| Experiment | Dataset | Epochs | Source of truth | Status |
| --- | --- | --- | --- | --- |
| `mnist_lr_fairness` | `mnist` | 10 | `reports/mnist_lr_fairness/mnist/report.md` | Complete (report present, JSON missing) |
| `mnist_lr_fairness` | `fashion_mnist` | 10 | `results/mnist_lr_fairness/fashion_mnist/results.json` | Complete |
| `mnist_arch_hparam_fairness` | `mnist` | 10 | `results/mnist_arch_hparam_fairness/mnist/results.json` | Complete |
| `mnist_arch_hparam_fairness` | `fashion_mnist` | 10 | `results/mnist_arch_hparam_fairness/fashion_mnist/results.json` | Complete |

## Key Results

### A) LR Fairness (Adam vs SGD)
- MNIST (from `reports/mnist_lr_fairness/mnist/report.md`):
- Protocol A (same LR=0.001): SGD `0.9456`, Adam `0.9799`
- Protocol B best Adam: LR `0.001`, acc `0.9799`
- Protocol B best SGD: LR `0.03`, acc `0.9804`
- Fashion-MNIST (from `results/mnist_lr_fairness/fashion_mnist/results.json`):
- Protocol A (same LR=0.001): SGD `0.8467`, Adam `0.8812`
- Protocol B best Adam: LR `0.003`, acc `0.8843`
- Protocol B best SGD: LR `0.03`, acc `0.8834`

Interpretation:
- On both datasets, Adam leads under same-LR comparison.
- With equal LR tuning budget, the gap narrows and can become very small.
- Winner under best-of-sweep is dataset-dependent in these runs (SGD by a hair on MNIST, Adam by a hair on Fashion-MNIST).

### B) Architecture + Hyperparameter Fairness (Standard vs Residual)
- MNIST (from `results/mnist_arch_hparam_fairness/mnist/results.json`):
- Stage 1 best: Standard `0.9837` (LR `0.0003`), Residual `0.9833` (LR `0.0003`)
- Stage 2 (asymmetric non-LR): best Standard `0.9837`, Residual single-run `0.9833`
- Stage 3 (equal-budget non-LR): best Residual `0.9843`
- Fashion-MNIST (from `results/mnist_arch_hparam_fairness/fashion_mnist/results.json`):
- Stage 1 best: Standard `0.8906` (LR `0.0003`), Residual `0.8954` (LR `0.0003`)
- Stage 2 (asymmetric non-LR): best Standard `0.8942`, Residual single-run `0.8954`
- Stage 3 (equal-budget non-LR): best Residual `0.8980`

Interpretation:
- Dataset shift changes absolute accuracy substantially (MNIST higher than Fashion-MNIST).
- The fairness pattern persists: when both architectures get equal non-LR budget (Stage 3), Residual is strongest in both datasets.

## Cross-Dataset Conclusion
- The central claims persist after switching from MNIST to Fashion-MNIST:
- Same-LR comparisons can be misleading in optimizer comparisons.
- Asymmetric non-LR tuning can bias architecture comparisons.
- Equal-budget tuning produces a fairer and more stable comparison.

## Artifacts
- LR fairness reports:
- `reports/mnist_lr_fairness/mnist/report.md`
- `reports/mnist_lr_fairness/fashion_mnist/report.md`
- Architecture fairness reports:
- `reports/mnist_arch_hparam_fairness/mnist/arch_report.md`
- `reports/mnist_arch_hparam_fairness/fashion_mnist/arch_report.md`

## Note
- `results/mnist_lr_fairness/mnist/results.json` is currently missing, so MNIST LR metrics above were pulled from the generated report file.
