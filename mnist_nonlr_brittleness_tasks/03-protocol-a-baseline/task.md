# Subtask 03: Protocol A (Same LR + Default Non-LR)

Purpose
- Establish the naive baseline where LR is identical and non-LR hyperparameters are defaults.

Scope
- Run exactly two baseline trials at fixed LR:
  - SGD defaults: batch 128, dropout 0.0, wd 0.0, momentum 0.9, nesterov False.
  - Adam defaults: batch 128, dropout 0.0, wd 0.0, betas (0.9,0.999), eps 1e-8, amsgrad False.
- Capture per-trial accuracy/time/status.
- Print Protocol A section with compact table and summary delta (`adam_acc - sgd_acc`).
- Persist under `protocol_A` in JSON.

Acceptance
- Protocol A runs with LR fixed and identical for both optimizers.
- Baseline summary prints both configs and metrics.
- JSON contains complete baseline records.

Verification
- Run:
  - `conda run -n ml python -u scripts/mnist_nonlr_brittleness.py --protocols A --epochs 1`
- Confirm console includes:
  - `=== Protocol A ===`
  - one SGD row, one Adam row
  - summary with both accuracies and delta
- Confirm JSON fields:
  - `protocol_A.sgd`
  - `protocol_A.adam`
  - each includes `lr`, `acc`, `time_s`, `status`

Completion
- Task is complete when Protocol A baseline outputs are reproducible and serialized.
