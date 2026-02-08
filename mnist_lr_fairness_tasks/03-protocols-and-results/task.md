# Subtask 03: Protocols And Results

Purpose
- Implement Protocol A (same LR) and Protocol B (equal tuning budget) and capture per-run results.

Scope
- Protocol A:
  - Run SGD(lr=same_lr, momentum=0.9) and Adam(lr=same_lr) on fresh models.
  - Print section header and accuracies.
- Protocol B:
  - Sweep Adam LRs: [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
  - Sweep SGD LRs:  [1e-2, 3e-2, 1e-1, 3e-1, 1.0]
  - For each LR, reset seed, train fresh model, time run.
  - Detect divergence (NaN/inf loss) and mark run as failed.
  - Track best LR/accuracy per optimizer.
- Results data structure (for JSON):
  - `protocol_A: { same_lr, sgd_acc, adam_acc }`
  - `protocol_B: { adam: [...], sgd: [...], best: {adam: {lr, acc}, sgd: {lr, acc}} }`

Acceptance
- Console output clearly separates Protocol A and B.
- Failed runs are recorded with `status="failed"` and `acc=None`.
- Best-of-sweep summary is printed.

Completion
- Task completed successfully when both protocols run, sweep results are recorded for every LR, and a best-of-sweep summary is produced.
