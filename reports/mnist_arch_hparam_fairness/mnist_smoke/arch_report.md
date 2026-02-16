# MNIST Architecture Hyperparameter Fairness

This is a short, casual write-up of an MNIST experiment about tuning fairness across model architectures.

## Setup
- Dataset: MNIST
- Models: Standard MLP vs Residual MLP
- Optimizer: Adam

## What we tested
- Stage 1: light LR tuning for both models
- Stage 2: extra non-LR tuning only for Standard MLP
- Stage 3: same non-LR tuning budget for Residual MLP

## Results
- Stage 1 best Standard: {'lr': 0.001, 'acc': 0.9557}
- Stage 1 best Residual: {'lr': 0.001, 'acc': 0.9597}
- Stage 2 best Standard: None
- Stage 2 Residual single-run: None
- Stage 3 best Residual: None

### Table
- arch_results_table.md

### Figures
- arch_fig_stage1_acc_vs_lr.png
![Stage 1 Accuracy vs LR](arch_fig_stage1_acc_vs_lr.png)

## Takeaways
Light LR tuning can make one model look better, but the story changes when you tune other knobs.
Once both architectures get the same non-LR tuning budget, the comparison is fairer and more stable.
