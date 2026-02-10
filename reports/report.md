# MNIST LR Fairness: Adam vs SGD

This is a quick, casual write-up of a small MNIST experiment about learning rates and fairness.

## Setup
- Dataset: MNIST
- Model: 784 -> 128 -> 10 MLP
- Loss: CrossEntropy

## What I tested
- Protocol A: same learning rate for Adam and SGD
- Protocol B: small LR sweep for each optimizer (equal tuning budget)

## Results
- Protocol A (same LR=0.001): SGD acc=0.9456, Adam acc=0.9799
- Protocol B best Adam: lr=0.001, acc=0.9799
- Protocol B best SGD: lr=0.03, acc=0.9804

### Table
- results_table.md

### Figures
- fig_accuracy_vs_lr.png
![Accuracy vs LR](fig_accuracy_vs_lr.png)
- fig_time_vs_lr.png
![Time vs LR](fig_time_vs_lr.png)

## Takeaways
Same-LR comparisons can flatter one optimizer. The equal-budget sweep is usually the more honest read.
Depending on the sweep, the winner can even flip.
