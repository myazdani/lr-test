# Master Experiment Report

This report summarizes all experiments run in this repository, with background for each experiment and consolidated results.

## Run Inventory

| Experiment | Dataset/Run | Epochs | Source |
| --- | --- | --- | --- |
| LR Fairness (Adam vs SGD) | MNIST | 10 | `results/mnist_lr_fairness/results_mnist.json` |
| LR Fairness (Adam vs SGD) | Fashion-MNIST | 10 | `results/mnist_lr_fairness/fashion_mnist/results.json` |
| Architecture + Hyperparameter Fairness | MNIST | 10 | `results/mnist_arch_hparam_fairness/mnist/results.json` |
| Architecture + Hyperparameter Fairness | Fashion-MNIST | 10 | `results/mnist_arch_hparam_fairness/fashion_mnist/results.json` |
| Non-LR Brittleness (SGD vs Adam, A/B/C) | full_run | 3 | `results/mnist_nonlr_brittleness/full_run/results.json` |

## Experiment 1 Background: LR Fairness (Adam vs SGD)

Question:
- Is a same-LR optimizer comparison fair?

Design:
- Protocol A: same LR for SGD and Adam.
- Protocol B: equal LR tuning budget (small LR sweep for both).

Interpretation goal:
- Show that a single same-LR comparison can be misleading, and equal tuning budgets provide a fairer view.

### Results

MNIST (`results/mnist_lr_fairness/results_mnist.json`):
- Protocol A (same LR=0.001): SGD `0.9456`, Adam `0.9799`
- Protocol B best SGD: LR `0.03`, acc `0.9804`
- Protocol B best Adam: LR `0.001`, acc `0.9799`

Fashion-MNIST (`results/mnist_lr_fairness/fashion_mnist/results.json`):
- Protocol A (same LR=0.001): SGD `0.8467`, Adam `0.8812`
- Protocol B best SGD: LR `0.03`, acc `0.8834`
- Protocol B best Adam: LR `0.003`, acc `0.8843`

Takeaway:
- Same-LR favors Adam in both datasets.
- Equal-budget LR tuning narrows the gap sharply, and winner at best-of-sweep is sensitive to dataset/run details.

## Experiment 2 Background: Architecture + Hyperparameter Fairness

Question:
- How much does non-LR tuning policy affect architecture comparisons?

Design:
- Stage 1: symmetric LR tuning for Standard vs Residual MLP.
- Stage 2: asymmetric non-LR tuning (Standard only).
- Stage 3: equal-budget non-LR tuning for Residual to restore fairness.

Interpretation goal:
- Show that asymmetric tuning policy can bias conclusions.

### Results

MNIST (`results/mnist_arch_hparam_fairness/mnist/results.json`):
- Stage 1 best: Standard `0.9837`, Residual `0.9833`
- Stage 2: best Standard `0.9837`, Residual single-run `0.9833`
- Stage 3: best Residual `0.9843`

Fashion-MNIST (`results/mnist_arch_hparam_fairness/fashion_mnist/results.json`):
- Stage 1 best: Standard `0.8906`, Residual `0.8954`
- Stage 2: best Standard `0.8942`, Residual single-run `0.8954`
- Stage 3: best Residual `0.8980`

Takeaway:
- Absolute accuracy drops from MNIST to Fashion-MNIST, but the fairness pattern persists.
- Equal-budget non-LR tuning remains necessary for a defensible architecture comparison.

## Experiment 3 Background: Non-LR Hyperparameter Brittleness (Fixed LR)

Question:
- If LR is fixed and identical, can non-LR hyperparameters alone still change conclusions?

Design:
- Protocol A: same LR + default non-LR.
- Protocol B: same LR + equal-budget non-LR sweep for both optimizers.
- Protocol C: same LR + asymmetric non-LR sweep (illustrative, intentionally unfair).

Critical constraint:
- LR is fixed across all trials (`lr_fixed=0.001`), never swept.

### Results

From `results/mnist_nonlr_brittleness/full_run/results.json` (epochs=3, trials=30/optimizer):
- Protocol A:
- SGD `0.9192`, Adam `0.9674`, delta(adam-sgd)=`+0.0482`
- Protocol B (equal budget):
- Best SGD `0.9621`, Best Adam `0.9755`, delta(adam-sgd)=`+0.0134`
- Protocol C (asymmetric):
- Pass 1 (Adam tuned, SGD default): SGD default `0.9192` vs best Adam tuned `0.9753`
- Pass 2 (SGD tuned, Adam default): Adam default `0.9674` vs best SGD tuned `0.9633`

Takeaway:
- With LR fixed, non-LR tuning alone changes outcomes substantially.
- Equal-budget non-LR tuning reduces naive baseline gaps.
- Asymmetric tuning policy can exaggerate differences and should not be used for fair claims.

## Consolidated Conclusions

1. Same-LR baselines are not enough for fair optimizer comparison.
2. Non-LR tuning budget is a major source of brittleness.
3. Equal-budget tuning materially improves validity of comparisons.
4. Dataset shifts (MNIST to Fashion-MNIST) change absolute accuracy, but fairness principles remain consistent.

## Existing Per-Experiment Reports

- LR fairness:
- `reports/mnist_lr_fairness/mnist/report.md`
- `reports/mnist_lr_fairness/fashion_mnist/report.md`
- Architecture fairness:
- `reports/mnist_arch_hparam_fairness/mnist/arch_report.md`
- `reports/mnist_arch_hparam_fairness/fashion_mnist/arch_report.md`
- Non-LR brittleness tables:
- `reports/mnist_nonlr_brittleness/full_run/results_table.md`
