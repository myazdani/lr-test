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
- Stage 1 best Standard: {'lr': 0.0003, 'acc': 0.9837}
- Stage 1 best Residual: {'lr': 0.0003, 'acc': 0.9833}
- Stage 2 best Standard: {'stage': '2', 'arch': 'standard', 'lr': 0.0003, 'batch_size': 128, 'weight_decay': 0.0, 'dropout': 0.0, 'acc': 0.9837, 'time_s': 485.1406178474426, 'status': 'ok'}
- Stage 2 Residual single-run: {'stage': '2', 'arch': 'residual', 'lr': 0.0003, 'batch_size': 128, 'weight_decay': 0.0, 'dropout': 0.0, 'acc': 0.9833, 'time_s': 693.4700281620026, 'status': 'ok'}
- Stage 3 best Residual: {'stage': '3', 'arch': 'residual', 'lr': 0.0003, 'batch_size': 128, 'weight_decay': 0.0001, 'dropout': 0.0, 'acc': 0.9843, 'time_s': 699.0242509841919, 'status': 'ok'}

### Table
- arch_results_table.md

### Figures
- arch_fig_stage1_acc_vs_lr.png
![Stage 1 Accuracy vs LR](arch_fig_stage1_acc_vs_lr.png)
- arch_fig_stage2_standard_acc.png
![Stage 2 Standard Sweep](arch_fig_stage2_standard_acc.png)
- arch_fig_stage3_residual_acc.png
![Stage 3 Residual Sweep](arch_fig_stage3_residual_acc.png)

## Takeaways
Light LR tuning can make one model look better, but the story changes when you tune other knobs.
Once both architectures get the same non-LR tuning budget, the comparison is fairer and more stable.
