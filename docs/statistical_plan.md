# Statistical Analysis Plan (C1)

- **Owner:** Feven
- **Reviewer:** Mahi
- **Freeze rule:** Must be committed and reviewed before any `B3` benchmark log is opened.

## 1. Data & Pairing
- **Sample size:** 30 runs per cell, seeds `0–29`, paired by seed.
- **Scope:** CIFAR-10 for all mandatory rows (`U1`, `U2`, and `K1` if latency/proxy is enabled). Optional `O1` (`cifar100`, `ImageNet16-120`) is analyzed only if executed.
- **Completeness check:** Missing seeds halt analysis; pairs are never silently dropped or imputed.

## 2. Metrics
- **Primary:** Final HV fraction (for `K1`: feasible HV fraction; runs with no feasible member receive `0.0` and are counted).
- **Secondary:** IGD (lower is better) and post-search test accuracy of the reported architecture.
- **Family coverage:** Secondary metrics use mirror families of `S1–S4`. In `K1`, secondary metrics are descriptive only.

## 3. Hypothesis Test & Effect Sizes
- **Test:** Two-sided paired Wilcoxon signed-rank (`scipy.stats.wilcoxon`, `zero_method="wilcox"`).
- **Tie/approximation policy:** `[PROPOSED]` `method="approx"`, `correction=False`, avoiding SciPy's automatic asymptotic/exact switching.
- **Zero-difference handling:** Report the effective number of non-zero pairs. If all paired differences are zero, set `p = 1.0` and flag the pair as `identical`.
- **Effect sizes:**
  - Median paired difference (`reference - comparator`).
  - Matched-pairs rank-biserial correlation: `(W+ - W-) / (W+ + W-)`.
- **Multiple comparisons:** Holm-Bonferroni step-down correction within each family, per metric. Claim statistical significance only when adjusted `p < 0.05`; report both raw and Holm-adjusted `p`-values.

## 4. Declared Families (Reference Listed First)

| Family | Scope / Budget | Comparisons | Count |
| :--- | :--- | :--- | :---: |
| `S1` | `U1`, `B = 500` | `Full` vs. each of the 8 other configurations | 8 |
| `S2` | `U1`, `B = 1000` | `Full` vs. each of the 8 other configurations | 8 |
| `S3` | `U2`, `B = 1000` | `Full` vs. each of the 7 ablations | 7 |
| `S4` | `U1`/`U2` controls, `B = 1000` | `MOACO` vs. `MOPSO`; `MOACO` vs. `RandInject`; `MOPSO` vs. `RandInject` | 3 |
| `S5–S8` | `K1`, each `(B, Lmax)` cell | `Full+CDP` vs. 3 CDP variants and 9 filtered unconstrained configs | 12 each (48 total) |
| `S9–S12` | `O1` (optional), each `(dataset, B)` | `Full` vs. `HashOff`, `Full+MOACO`, `Full+MOPSO` | 3 each |

- **Exclusions & contingencies:** `DARTS-V1` and Phase 2 results belong to no family. If `X1` is activated, DARTS enters `S1` and `S2` before any results are inspected. If `K1` does not run, `S5–S8` are dropped (26 primary comparisons remain in `S1–S4`).

## 5. Reporting & Open Items Before Freeze
- Report negative, null, and non-significant outcomes as measured without post-hoc filtering.
- **Open before freezing:** Infeasible `K1` IGD handling — proposed rule: exclude runs with no feasible member from IGD summaries and report their count separately.

## Phase 3 Schema & Isolation Notes (G0 Alignment)
- **Authoritative log layout:** Runs live under `results/raw/<variant>/seed_<NN>.jsonl` (`<variant>` in `main`, `mutation_off`; `<NN>` in `00-29`). Records omit an explicit `type` key in `src/search.py` and are classified by key presence (`initial_population_hash` -> header, `generation`+`population` -> generation, `achieved_unique`/`stopped_by` -> final).
- **Front & pairing:** `front_F` appears on `generation` records rather than `final`; `scripts/analyze_c1.py` reads the last `generation` `front_F` when `final.front_F` is absent and enforces matching `initial_population_hash` across paired `main` and `mutation_off` seeds.
- **Feasibility & missing-IGD guard:** Runs with no points strictly dominating `(1.1, 1.1)` report hypervolume `0.0` and `NaN` for `best_f1`/`min_f2` rather than fabricating IGD; Phase 3 feasibility/violation fields (`population_violations`, `n_infeasible`) are tracked separately.
- **Synthetic isolation:** Earlier `results/processed/c1_dry_run/` artifacts (60 synthetic logs and Cairo PDFs) are strictly for pipeline smoke testing and are excluded from final `B3` or paper claims.

## Phase 3 family processing

The shared statistics module supports S1 (8 comparisons at 500), S2 (8 at
1,000), S3 (7 ablations at 1,000), and S4 (3 component-control comparisons
at 1,000). Holm correction is applied separately to each family and metric.
S5–S8 require K1 rows with `scope=K1`, `latency_level` (1 or 2), and
`feasible_hv_frac`. These families cover the two budgets and two limits.
S9–S12 require O1 rows with `scope=O1` and are optional.

Use `python -m src.analysis.stats --phase3 --scores <scores.csv> --metric hv
--out <output-directory>` on Phase 3 scores. Use `--metric igd` for the
secondary metric. Add `--include-constrained` or `--include-optional` only
when the corresponding data exist. K1 secondary metrics are descriptive.
Rows use `dataset,method,seed,checkpoint,hv_frac,igd,reached`. Include
`scope` for U1/U2 and conditional data. Method names follow the protocol,
including `Full`, `Full+MOACO`, `Full+MOPSO` and `RandInject`.
S4 uses the component-control results from U1/U2, or explicitly supplied
`scope=S4` rows. S3 uses the U1 Full reference.

Only reached, finite observations are paired by seed. Tables report missing
seed IDs, nonzero differences, the median paired difference and signed
rank-biserial correlation. Incomplete comparisons have outcome NR and no
adjusted significance claim. Unavailable hypotheses occupy a conservative
unit-p slot during correction. Legacy files without `reached` are marked
unverified and excluded in Phase 3. Phase 2 loading retains its legacy
compatibility behavior with a warning.

The saved Phase 2 MOEA/D comparisons at 1,000 evaluations are documented in
the corresponding `results/tables/compare_*` files. They do not establish
Phase 3 findings. The previously quoted p-values 0.0498 and 0.247 have no
verified source row in the inspected tables.

## Preserved Phase 2 evidence audit

Existing Phase 2 results are retained. The saved comparison tables contain
30 matched seeds per method at 1,000 evaluations. Their MOEA/D rows report
the following reference-versus-MOEA/D results:

| Dataset | Metric | Raw p | Holm-adjusted p | Source |
| :--- | :--- | ---: | ---: | :--- |
| CIFAR-10 | HV | 0.00001598 | 0.00004793 | `results/tables/compare_hv_1000_baselines.csv` |
| CIFAR-100 | HV | 0.00171859 | 0.00343718 | `results/tables/compare_hv_1000_baselines.csv` |
| ImageNet16-120 | HV | 0.14028304 | 0.14028304 | `results/tables/compare_hv_1000_baselines.csv` |
| CIFAR-10 | IGD | 0.00060841 | 0.00243364 | `results/tables/compare_igd_1000_baselines.csv` |
| CIFAR-100 | IGD | 0.10943206 | 0.18389925 | `results/tables/compare_igd_1000_baselines.csv` |
| ImageNet16-120 | IGD | 0.09194963 | 0.18389925 | `results/tables/compare_igd_1000_baselines.csv` |

These rows do not support a claim that NSGA-II significantly outperformed
MOEA/D on every dataset and metric. The quoted values 0.0498 and 0.247 were
not found in the saved comparison tables or their identifiable source rows.
Their dataset, metric, budget, and correction family are NR, so both remain
unverified and must not be substituted for the table values above.

The 43.90% redundant-encoding result is supported for NAS-Bench-201 only by
the exhaustive census in `docs/equivalence.md` and its 15,625-row input
`data/exhaustive_lookup.csv`. No cross-benchmark generalization is made.
The exhaustive NAS-Bench-201 exact-front files remain the search-quality
reference. Exact fronts for other benchmarks require complete objective
records and are not inferred from best-known fronts.

The 0.012% irreducible-error bound is not reproducible from the inspected
census or comparison artifacts and remains unverified. ACO/PSO negative
experimental findings were not independently traceable to a set of raw run
records in this audit, so their numerical values are NR. Preserve any
original report with its raw source, but do not present unsupported values as
verified. No Phase 3 experiment result is established by these Phase 2 files.

Baseline tuning is separate from the S1–S12 main statistical families. REA
and MOEA/D CIFAR-10 tuning uses seeds 100–104 and the same 1,000 canonical-
class budget for each candidate. Configuration summaries use median normalized
HV and IGD. Selection uses highest median HV; configurations within 0.001
absolute HV fraction are practically tied, then lowest median IGD decides,
followed by simpler REA tournament size or MOEA/D neighborhood size and
crossover probability. The 0.001 threshold is not a significance threshold.
Only candidates complete on all five seeds are eligible; incomplete candidates
are still reported, with available-seed medians marked incomplete. The rule
must be fixed before tuning outcomes are inspected. Five seeds do not establish
statistical superiority. Tuning outcomes are not a hypothesis test and must
not be pooled with Phase 2 or main seeds 0–29. The selected configuration is
recorded only after every tuning seed for that candidate completes.
