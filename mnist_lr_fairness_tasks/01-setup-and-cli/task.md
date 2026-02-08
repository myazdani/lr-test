# Subtask 01: Setup And CLI

Purpose
- Define the single script entry point `mnist_lr_fairness.py` and its CLI surface.
- Ensure reproducibility controls and default hyperparameters are exposed.

Scope
- Add top-level imports (torch, torchvision, argparse, json, time, random, datetime).
- Place the script in `scripts/mnist_lr_fairness.py`.
- Implement `argparse` with flags:
  - `--epochs`, `--batch-size`, `--seed`, `--same-lr`, `--adam-lrs`, `--sgd-lrs`, `--out`
  - Optional: `--trials-per-lr`
- Parse comma-separated LR lists into floats.
- Set deterministic seeds (`random.seed`, `torch.manual_seed`).
- Device selection logic: `mps` if available else `cpu`.

Acceptance
- Running `python scripts/mnist_lr_fairness.py --help` shows required flags.
- Defaults match the spec.
- LRs parse correctly from CLI strings.

Completion
- Task completed successfully when the CLI runs end-to-end with defaults and emits parsed LR lists without errors.

Notes
- Keep `num_workers=0` for DataLoader compatibility on macOS.
