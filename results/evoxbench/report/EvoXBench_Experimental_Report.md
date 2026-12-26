# EvoXBench C-10/MOP3 experimental results

Project objectives: validation error (minimize), then FLOPs (minimize).
This is a two-objective variant derived from the official three-objective task.
The plotted Pareto sets are best-known among saved evaluations; no exact front is claimed.
Normalized hypervolume uses the fixed reference point (validation error=0.25, FLOPs=300.0 MFLOPs) and is divided by the reference rectangle area.
The same reference point is used for every seed and budget; it is not a fraction of an exact Pareto front.

## `nsga2_budget_100`

- Seeds: 30/30 complete, 0 partial, 0 missing, 0 over budget.
- Unique-architecture budget: 100; configured population: 40.
- FLOPs unit recorded in logs: `MFLOPs`.
- Normalized hypervolume: mean=0.553538, sample SD=0.006641 across 30 complete seeds.
- Status: **all configured seeds completed within budget**.

## `nsga2_budget_5000`

- Seeds: 0/30 complete, 0 partial, 30 missing, 0 over budget.
- Unique-architecture budget: 5000; configured population: 40.
- FLOPs unit recorded in logs: `MFLOPs`.
- Status: **incomplete or budget-noncompliant**.

## `nsga2_main`

- Seeds: 30/30 complete, 0 partial, 0 missing, 0 over budget.
- Unique-architecture budget: 1000; configured population: 40.
- FLOPs unit recorded in logs: `MFLOPs`.
- Normalized hypervolume: mean=0.577610, sample SD=0.001973 across 30 complete seeds.
- Status: **all configured seeds completed within budget**.

## Artifacts

Processed tables are in `processed/`; SVG figures are in `figures/`.
`figures/evoxbench_hypervolume_boxplot.svg` shows per-seed hypervolume distributions by budget.
A final report requires all agreed seeds and configurations to finish within budget.
