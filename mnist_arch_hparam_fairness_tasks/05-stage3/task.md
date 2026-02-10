# Subtask 05: Stage 3 (Equal-Budget Non-LR Tuning)

Purpose
- Restore fairness by giving Residual MLP the same non-LR tuning budget as Standard.

Scope
- Fix LR to Stage-1 best (same policy as Stage 2).
- Residual MLP:
  - Run the same non-LR sweep as Standard:
    - batch_size: {64,128,256}
    - weight_decay: {0.0,1e-4,1e-3}
    - dropout: {0.0,0.1,0.2}
  - Use the same search method and number of trials as Stage 2.
- Record residual sweep trials and best config.

Output
- Print Stage 3 header.
- Print Residual sweep table rows.
- Print best Residual config.
- Print final comparison: best Standard vs best Residual under equal budget.

Acceptance
- Residual sweep matches Standard’s Stage-2 budget.
- Best Residual config recorded.

Verification
- Run Stage 3 only: `conda run -n ML python scripts/mnist_arch_hparam_fairness.py --stage 3 --epochs 1 --nonlr-search random --nonlr-trials 4`.
- Confirm Residual prints multiple trials and a best config.
- Verify JSON has `stage3.residual_sweep` and `stage3.best_residual`.
- Confirm final comparison is printed.

Completion
- Stage 3 completes with full residual sweep and final fairness comparison.
