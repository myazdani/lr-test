# Fashion-MNIST LR Fairness: Adam vs SGD

This is a quick, casual write-up of a small Fashion-MNIST experiment about learning rates and fairness.

## Setup
- Dataset: Fashion-MNIST
- Model: 784 -> 128 -> 10 MLP
- Loss: CrossEntropy

## What I tested
- Protocol A: same learning rate for Adam and SGD
- Protocol B: small LR sweep for each optimizer (equal tuning budget)

## Results
- Protocol A (same LR=0.001): SGD acc=0.8467, Adam acc=0.8812
- Protocol B best Adam: lr=0.003, acc=0.8843
- Protocol B best SGD: lr=0.03, acc=0.8834

### Table
- results_table.md

### Figures
- fig_accuracy_vs_lr.png
![Accuracy vs LR](fig_accuracy_vs_lr.png)
- fig_time_vs_lr.png
![Time vs LR](fig_time_vs_lr.png)

## MNIST vs Fashion-MNIST
- MNIST Protocol A: SGD acc=0.8467, Adam acc=0.8812
- Fashion-MNIST Protocol A: SGD acc=0.8467, Adam acc=0.8812
- MNIST Protocol B bests: Adam acc=0.8843 (lr=0.003), SGD acc=0.8834 (lr=0.03)
- Fashion-MNIST Protocol B bests: Adam acc=0.8843 (lr=0.003), SGD acc=0.8834 (lr=0.03)
- Same-LR winner flip: no
- Best-of-sweep winner flip: no
Overall, the ordering is similar; changing the dataset did not meaningfully change the conclusion in this run.

## Takeaways
Same-LR comparisons can flatter one optimizer. The equal-budget sweep is usually the more honest read.
Depending on the sweep, the winner can even flip.
