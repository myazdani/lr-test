# Subtask 04: Output And Docs

Purpose
- Provide top-of-file docstring README section and emit structured outputs.

Scope
- Docstring at top of script:
  - Explains the fairness point (same LR can mislead; equal-budget tuning reduces artifact).
  - Setup instructions: venv creation, pip install torch torchvision.
  - Run command examples.
  - Expected qualitative outcome.
- Console output:
  - Table-like per-run lines for Protocol B (optimizer, lr, accuracy, time).
  - Summary of best LR/accuracy per optimizer.
- JSON output:
  - `metadata`: seed, device, epochs, batch_size, timestamp, pytorch_version, torchvision_version.
  - Save to `--out` path (default `results/results.json`).
- Optional:
  - CSV export with per-run rows.

Acceptance
- `results.json` contains full run data with metadata.
- Output is readable and segmented by protocol.

Completion
- Task completed successfully when the script writes JSON with metadata plus run records and the top-of-file docstring explains setup and expected outcome.
