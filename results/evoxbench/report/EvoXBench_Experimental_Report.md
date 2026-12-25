# EvoXBench C-10/MOP3 experimental results

Project objectives: validation error (minimize), then FLOPs (minimize).
This is a two-objective variant derived from the official three-objective task.
The plotted Pareto sets are best-known among saved evaluations; no exact front or hypervolume is claimed.

## `nsga2_budget_100`

- Seeds: 30/30 complete, 0 partial, 0 missing, 0 over budget.
- Unique-architecture budget: 100; configured population: 40.
- FLOPs unit recorded in logs: `MFLOPs`.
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
- Status: **all configured seeds completed within budget**.

## Artifacts

Processed tables are in `processed/`; SVG figures are in `figures/`.
A final report requires all agreed seeds and configurations to finish within budget.
