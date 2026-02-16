# Fashion-MNIST Architecture Hyperparameter Fairness

This is a short, casual write-up of a Fashion-MNIST experiment about tuning fairness across model architectures.

## Setup
- Dataset: Fashion-MNIST
- Models: Standard MLP vs Residual MLP
- Optimizer: Adam

## What we tested
- Stage 1: light LR tuning for both models
- Stage 2: extra non-LR tuning only for Standard MLP
- Stage 3: same non-LR tuning budget for Residual MLP

## Results
- Stage 1 best Standard: {'lr': 0.0003, 'acc': 0.8906}
- Stage 1 best Residual: {'lr': 0.0003, 'acc': 0.8954}
- Stage 2 best Standard: {'stage': '2', 'arch': 'standard', 'lr': 0.0003, 'batch_size': 128, 'weight_decay': 0.0, 'dropout': 0.1, 'acc': 0.8942, 'time_s': 548.9359521865845, 'status': 'ok'}
- Stage 2 Residual single-run: {'stage': '2', 'arch': 'residual', 'lr': 0.0003, 'batch_size': 128, 'weight_decay': 0.0, 'dropout': 0.0, 'acc': 0.8954, 'time_s': 749.3734288215637, 'status': 'ok'}
- Stage 3 best Residual: {'stage': '3', 'arch': 'residual', 'lr': 0.0003, 'batch_size': 64, 'weight_decay': 0.0001, 'dropout': 0.1, 'acc': 0.898, 'time_s': 1159.1751029491425, 'status': 'ok'}

### Table
- arch_results_table.md

### Figures
- arch_fig_stage1_acc_vs_lr.png
![Stage 1 Accuracy vs LR](arch_fig_stage1_acc_vs_lr.png)
- arch_fig_stage2_standard_acc.png
![Stage 2 Standard Sweep](arch_fig_stage2_standard_acc.png)
- arch_fig_stage3_residual_acc.png
![Stage 3 Residual Sweep](arch_fig_stage3_residual_acc.png)

## MNIST vs Fashion-MNIST
- MNIST Stage 1 best Standard acc=0.8906, Residual acc=0.8954
- Fashion-MNIST Stage 1 best Standard acc=0.8906, Residual acc=0.8954
- MNIST Stage 2 best Standard acc=0.8942, Residual single acc=0.8954
- Fashion-MNIST Stage 2 best Standard acc=0.8942, Residual single acc=0.8954
- MNIST Stage 3 best Residual acc=0.898
- Fashion-MNIST Stage 3 best Residual acc=0.898
The overall ordering is similar; swapping MNIST for Fashion-MNIST did not flip the headline result in this run.

## Takeaways
Light LR tuning can make one model look better, but the story changes when you tune other knobs.
Once both architectures get the same non-LR tuning budget, the comparison is fairer and more stable.
