# NAS-Bench-301 results

Objective order for every run: validation error (minimize), then FLOPs in MFLOPs (minimize).
Validation error is derived from the official surrogate's predicted validation accuracy.

## `nsga2_budget_100`

- Seeds complete: 30/30; partial: 0; missing: 0.
- Configured unique-architecture limit: 100; completed runs exceeding it: 0.
- Completed-run unique count range: 100–100.
- Status: **complete and within the configured unique budget**.

## `nsga2_budget_5000`

- Seeds complete: 1/30; partial: 1; missing: 28.
- Configured unique-architecture limit: 5000; completed runs exceeding it: 0.
- Completed-run unique count range: 5000–5000.
- Status: **incomplete or budget-noncompliant**; do not present this configuration as a completed benchmark experiment.

## `nsga2_main`

- Seeds complete: 30/30; partial: 0; missing: 0.
- Configured unique-architecture limit: 1000; completed runs exceeding it: 0.
- Completed-run unique count range: 1000–1000.
- Status: **complete and within the configured unique budget**.

## Artifacts

Per-seed and configuration summaries are in `processed/`.
Figures are in `figures/`. Partial figures are labeled and include complete logs only.
No hypervolume is reported because this benchmark run has no agreed exact reference front.
A final report requires all agreed seeds and configurations to finish within their configured budgets.
