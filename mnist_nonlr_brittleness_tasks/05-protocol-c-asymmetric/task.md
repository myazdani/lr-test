# Subtask 05: Protocol C (Asymmetric Non-LR Tuning, Optional)

Purpose
- Demonstrate how tuning policy alone can change perceived winner when LR is fixed.

Scope
- Implement optional Protocol C when requested in `--protocols`.
- Asymmetric policy example:
  - Pass 1: Adam tuned (`N` trials), SGD default single run.
  - Pass 2: SGD tuned (`N` trials), Adam default single run.
- Label all outputs clearly as asymmetric/unfair by design.
- Serialize under `protocol_C` with explicit asymmetry metadata.

Acceptance
- Protocol C only runs when requested.
- Output clearly distinguishes from fair Protocol B.
- JSON stores trial counts and asymmetry settings.

Verification
- Run:
  - `conda run -n ml python -u scripts/mnist_nonlr_brittleness.py --protocols C --epochs 1 --trials 4`
- Confirm console includes:
  - `=== Protocol C (Asymmetric) ===`
  - clear statement that budgets are unequal
- Confirm JSON includes:
  - `protocol_C.mode` / asymmetry flags
  - tuned side trial list + default side run for each pass

Completion
- Task is complete when Protocol C runs as optional and is clearly labeled non-fair.
