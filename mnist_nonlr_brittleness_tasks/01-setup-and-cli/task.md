# Subtask 01: Setup And CLI

Purpose
- Create the experiment entry point and enforce the central constraint: LR is fixed and never swept.

Scope
- Add `scripts/mnist_nonlr_brittleness.py`.
- Add imports: argparse, json, time, random, datetime, os, math, typing, torch, torchvision.
- Implement CLI flags:
  - `--epochs` (default 3)
  - `--lr` (default 1e-3)
  - `--seed` (default 0)
  - `--device` (`auto|cpu|mps`, default `auto`)
  - `--protocols` (comma list of `A,B,C`, default `A,B`)
  - `--trials` (default 30)
  - `--search` (`random|grid`, default `random`)
  - `--out` (default `results/mnist_nonlr_brittleness/mnist/results.json` or equivalent dataset-scoped default)
  - `--batch-sizes`, `--dropouts`, `--wd-min`, `--wd-max`
  - `--sgd-momentums`, `--adam-beta1`, `--adam-beta2`, `--adam-eps`
  - `--enable-amsgrad`, `--plot`
- Parse list flags into numeric arrays.
- Add protocol parser that validates only `A/B/C`.
- Add reproducibility seed setup (`random.seed`, `torch.manual_seed`) and deterministic trial-level reseeding.
- Device selection: MPS if available else CPU, with explicit override support.

Acceptance
- `--help` shows all required flags.
- Invalid protocol values fail fast with clear error.
- Parsed hyperparameter lists are printed/validated at startup.
- LR is logged as fixed and not part of any sweep config.

Verification
- Run:
  - `conda run -n ml python scripts/mnist_nonlr_brittleness.py --help`
- Run parse-only smoke:
  - `conda run -n ml python -u scripts/mnist_nonlr_brittleness.py --protocols A --trials 1 --epochs 1 --batch-sizes 64,128 --dropouts 0,0.1 --sgd-momentums 0,0.9 --adam-beta1 0.8,0.9 --adam-beta2 0.99,0.999 --adam-eps 1e-8,1e-7`
- Confirm startup output includes:
  - fixed LR value
  - parsed lists
  - resolved device
  - selected protocols

Completion
- Task is complete when CLI + argument validation run without errors and LR is clearly fixed in logs.
