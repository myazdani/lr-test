# Subtask 03: Stage 1 (Light LR Tuning)

Purpose
- Implement symmetric LR tuning for both architectures.

Scope
- For Standard and Residual MLP:
  - Sweep LR grid (default 5 values) with identical trial counts.
  - Keep non-LR hparams fixed to defaults:
    - batch_size=128, weight_decay=0.0, dropout=0.0 (or chosen default)
- For each trial:
  - Reset seed before model init.
  - Train, time run, record acc, status.
- Select best LR per architecture by accuracy.

Output
- Print Stage 1 header.
- Print table rows per trial: arch, lr, acc, time_s, status.
- Print best LR + accuracy per architecture.

Acceptance
- Both architectures run the same LR grid.
- Best LRs recorded in results structure.

Verification
- Run Stage 1 only: `conda run -n ML python scripts/mnist_arch_hparam_fairness.py --stage 1 --epochs 1`.
- Confirm output shows a Stage 1 header and per-trial rows for both Standard and Residual.
- Confirm best LR per architecture is printed and stored in JSON under `stage1.best`.

Completion
- Stage 1 completes with populated trial list and best-of-sweep summary.
