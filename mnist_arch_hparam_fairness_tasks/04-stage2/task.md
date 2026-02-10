# Subtask 04: Stage 2 (Asymmetric Non-LR Tuning)

Purpose
- Demonstrate that tuning non-LR hyperparameters for only one architecture can flip conclusions.

Scope
- Fix LR to Stage-1 best for each architecture.
- Standard MLP:
  - Sweep non-LR grid:
    - batch_size: {64,128,256}
    - weight_decay: {0.0,1e-4,1e-3}
    - dropout: {0.0,0.1,0.2}
  - Search method:
    - grid (default full 27 trials) or random sample count (`--nonlr-search`, `--nonlr-trials`).
- Residual MLP:
  - Run a single evaluation at its Stage-1 best LR with default non-LR hparams (no sweep).
- Record trials and best config for Standard; single run for Residual.

Output
- Print Stage 2 header.
- Print Standard sweep table rows.
- Print best Standard config.
- Print Residual single-run result.
- Print comparison (best Standard vs Residual default).

Acceptance
- Standard non-LR sweep is executed; Residual is not.
- Best Standard config recorded.

Verification
- Run Stage 2 only: `conda run -n ML python scripts/mnist_arch_hparam_fairness.py --stage 2 --epochs 1 --nonlr-search random --nonlr-trials 4`.
- Confirm Standard prints multiple trials and a best config.
- Confirm Residual prints a single run only.
- Verify JSON has `stage2.standard_sweep`, `stage2.best_standard`, and `stage2.residual_single`.

Completion
- Stage 2 completes with full Standard sweep, best config, and comparison summary.
