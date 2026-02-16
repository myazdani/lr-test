# Subtask 04: Protocol B (Same LR + Equal-Budget Non-LR Sweep)

Purpose
- Implement the main experiment showing non-LR hyperparameter brittleness under a fixed LR.

Scope
- Keep LR constant for every trial.
- For each optimizer, run same trial budget (`--trials`) and same search effort.
- Search space:
  - Shared: batch_size, weight_decay, dropout.
  - SGD-only: momentum, nesterov.
  - Adam-only: beta1, beta2, eps, amsgrad (if enabled).
- Search modes:
  - `random`: sample N configs.
  - `grid`: only when discrete space is tractable.
- Record per-trial:
  - optimizer, trial_id, full config, acc, time_s, status, update_steps(optional recommended).
- Compute and print best config/acc per optimizer + delta.
- Save under `protocol_B`:
  - `sgd_trials`, `adam_trials`, `best`.

Acceptance
- Trial counts are equal for SGD and Adam.
- LR remains unchanged across all Protocol B trials.
- Best-of-protocol summary prints and is saved.

Verification
- Run small random sweep:
  - `conda run -n ml python -u scripts/mnist_nonlr_brittleness.py --protocols B --epochs 1 --trials 4 --search random`
- Confirm console:
  - `=== Protocol B ===`
  - exactly 4 SGD + 4 Adam trial rows
  - printed best configs for each optimizer
- Validate JSON:
  - `len(protocol_B.sgd_trials) == trials`
  - `len(protocol_B.adam_trials) == trials`
  - every trial has same `lr` value as CLI

Completion
- Task is complete when Protocol B executes equal-budget sweeps and preserves fixed LR invariant.
