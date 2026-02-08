# Subtask 05: Reporting Artifacts

Purpose
- Add reporting output that writes figures, tables, and a Markdown report into `reports/`.
- The report should read like a casual blog post summarizing the experiment and results.

Scope
- Create a `reports/` output path for all report artifacts.
- Generate artifacts from results:
  - `reports/results_table.csv` with per-run rows (optimizer, lr, acc, time_s, status).
  - `reports/results_table.md` rendered from the CSV for easy reading.
  - `reports/fig_accuracy_vs_lr.png` (or similar) with LR on log scale, accuracy on y.
  - `reports/fig_time_vs_lr.png` (optional) with LR on log scale, time on y.
- Write `reports/report.md`:
  - Casual blog post tone (short sections, plain language, light narrative).
  - Include a brief setup summary, what was tested, and key takeaways.
  - Embed or link to the table and figures by filename.
  - Call out the comparison between Protocol A and B and any “winner flip.”
- Implementation notes:
  - Prefer `matplotlib` for figures; if adding a dependency is undesirable, make figures optional and log a message.
  - Keep paths configurable via a `--reports-dir` flag (default `reports`).

Acceptance
- All artifacts are written under `reports/`.
- `report.md` references the artifacts and summarizes the outcomes in a casual blog style.

Completion
- Task completed successfully when a run produces the report plus figures/tables in `reports/` without errors.
