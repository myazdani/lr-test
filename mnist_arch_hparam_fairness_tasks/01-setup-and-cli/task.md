# Subtask 01: Setup And CLI

Purpose
- Define the single script entry point `mnist_arch_hparam_fairness.py` and its CLI surface.
- Ensure reproducibility controls and default hyperparameters are exposed.

Scope
- Add top-level imports: torch, torchvision, argparse, json, time, random, datetime, typing, os.
- Place the script in `scripts/mnist_arch_hparam_fairness.py`.
- Implement argparse with flags:
  - `--epochs`, `--seed`, `--device`, `--optimizer`, `--stage`, `--lr-grid`, `--batch-sizes`, `--weight-decays`, `--dropouts`, `--nonlr-search`, `--nonlr-trials`, `--out`, `--width`
- Parse comma-separated lists into floats/ints as appropriate.
- Set deterministic seeds (`random.seed`, `torch.manual_seed`).
- Device selection: `auto` (mps if available else cpu), or force `cpu`/`mps`.

Acceptance
- `python scripts/mnist_arch_hparam_fairness.py --help` lists all flags.
- Defaults match spec.
- List parsing is correct.

Verification
- Run: `conda run -n ML python scripts/mnist_arch_hparam_fairness.py --help` and confirm all flags appear.
- Run: `conda run -n ML python scripts/mnist_arch_hparam_fairness.py --stage 1` and confirm it prints parsed LR grid and device.
- Spot-check parsed lists by passing custom lists (e.g., `--lr-grid 1e-4,1e-3 --batch-sizes 32,64`) and verify printed values.

Completion
- Task completed when CLI runs with defaults and prints parsed grids without errors.

Notes
- Keep `num_workers=0` for DataLoader compatibility on macOS.
