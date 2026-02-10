# Subtask 06: Output, Reporting, Docstring

Purpose
- Produce structured outputs and a minimal README-style docstring.

Scope
- Docstring at top of script:
  - Explain what the experiment demonstrates.
  - Provide run instructions (conda activate ML + python command).
- Console output:
  - Clearly labeled Stage 1/2/3 sections.
  - Table-like rows per stage; best config summaries.
- JSON output to `--out` (default `results_arch_hparam_fairness.json`).
  - Metadata: timestamp, device, seed, epochs, torch_version, torchvision_version.
  - stage1, stage2, stage3 as described in task spec.
  - Trial record fields: {stage, arch, lr, batch_size, weight_decay, dropout, acc, time_s, status, notes?}
- Optional CSV export with per-trial rows.

Acceptance
- JSON file is written and contains full trial data plus best configs.
- Console output is segmented and readable.

Verification
- Run full pipeline: `conda run -n ML python scripts/mnist_arch_hparam_fairness.py --stage all --epochs 1`.
- Confirm JSON exists at `results_arch_hparam_fairness.json` and contains `metadata`, `stage1`, `stage2`, `stage3`.
- If CSV export is enabled, confirm CSV exists and has per-trial rows.
- Confirm console output has clear Stage 1/2/3 headings and best-config summaries.

Completion
- Task completed when a full run writes JSON and shows Stage summaries in console.
