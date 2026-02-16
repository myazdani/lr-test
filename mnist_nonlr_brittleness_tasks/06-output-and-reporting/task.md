# Subtask 06: Output Artifacts, Reporting, and Validation

Purpose
- Produce clear machine-readable and human-readable outputs for all protocols.

Scope
- JSON output (`--out`) with schema:
  - `metadata`: timestamp, device, seed, epochs, lr_fixed, torch_version, torchvision_version
  - `protocol_A`
  - `protocol_B`
  - `protocol_C` (if run)
- Optional artifacts:
  - `results_table.md`
  - `fig_accuracy_vs_trial.png`
  - `fig_accuracy_distributions.png`
- Console logging:
  - protocol headers
  - per-trial table rows
  - best summaries and deltas
- Add top-of-file docstring in script:
  - what experiment demonstrates
  - how to run
  - reminder that LR is fixed and never swept

Acceptance
- End-to-end run writes JSON successfully.
- Output is readable and separated by protocol.
- Optional figures/tables are produced when enabled.

Verification
- End-to-end smoke:
  - `conda run -n ml python -u scripts/mnist_nonlr_brittleness.py --protocols A,B --epochs 1 --trials 3 --plot true --out results/mnist_nonlr_brittleness/mnist/results.json`
- Confirm files exist:
  - `results/mnist_nonlr_brittleness/mnist/results.json`
  - optional `results_table.md`/figures if enabled
- Validate JSON invariants:
  - all trial `lr` values equal metadata `lr_fixed`
  - protocol sections present according to `--protocols`

Completion
- Task is complete when end-to-end smoke run produces valid artifacts and fixed-LR invariant holds in saved data.
