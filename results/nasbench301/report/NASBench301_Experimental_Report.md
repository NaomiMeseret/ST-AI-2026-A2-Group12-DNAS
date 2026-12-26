# NAS-Bench-301 results

Objective order for every run: validation error (minimize), then FLOPs in MFLOPs (minimize).
Validation error is derived from the official surrogate's predicted validation accuracy.
Hypervolume is the exact 2-D dominated area normalized by fixed reference (validation error=0.1, FLOPs=250.0 MFLOPs).
Use the same reference for every method, seed, and budget; an exact Pareto front is not required.

## `nsga2_budget_100`

- Seeds complete: 30/30; partial: 0; missing: 0.
- Configured unique-architecture limit: 100; completed runs exceeding it: 0.
- Completed-run unique count range: 100–100.
- Normalized hypervolume: mean=0.227013, sample SD=0.008778 across 30 complete seeds.
- Status: **complete and within the configured unique budget**.

## `nsga2_budget_5000`

- Seeds complete: 0/30; partial: 0; missing: 30.
- Configured unique-architecture limit: 5000; completed runs exceeding it: 0.
- Status: **incomplete or budget-noncompliant**; do not present this configuration as a completed benchmark experiment.

## `nsga2_main`

- Seeds complete: 30/30; partial: 0; missing: 0.
- Configured unique-architecture limit: 1000; completed runs exceeding it: 0.
- Completed-run unique count range: 1000–1000.
- Normalized hypervolume: mean=0.288212, sample SD=0.005518 across 30 complete seeds.
- Status: **complete and within the configured unique budget**.

## Matched-seed budget comparison

For the 30 shared NSGA-II seeds, the 1,000-evaluation budget's normalized HV gain over the 100-evaluation budget averaged 0.061200 (sample SD 0.009848).
This compares budgets for NSGA-II; it is not a comparison between different algorithms.

## Artifacts

Per-seed and configuration summaries are in `processed/`.
Figures are in `figures/`. Partial figures are labeled and include complete logs only.
An algorithm comparison requires complete results for all compared methods under the same budgets and this same fixed reference point.
A final report requires all agreed seeds and configurations to finish within their configured budgets.
