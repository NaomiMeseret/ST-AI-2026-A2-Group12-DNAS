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