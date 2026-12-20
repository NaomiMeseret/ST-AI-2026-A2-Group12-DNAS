# Experimental Protocol (Phase 2 revision)

This file fixes the experiment rules **before any run**. It is not changed after results are seen. Any change after the code-freeze tag `phase2-rev-code` must be agreed by the whole team and recorded in the change log at the end of this file.

## 1. Goal

Test whether NSGA-II is significantly better than four baselines on all three NAS-Bench-201 datasets. Wins, ties and losses are all acceptable and are reported as found. Superiority is claimed only when the Holm-corrected p-value is below 0.05 and the observed direction supports the claim.

## 2. Benchmark and objectives

| Item | Rule |
|---|---|
| Benchmark file | `NAS-Bench-201-v1_1-096897.pth` (not stored in the repository) |
| Datasets | `cifar10-valid`, `cifar100`, `ImageNet16-120` |
| Fidelity | 12-epoch records (`hp="12"`), validation accuracy at the last epoch, averaged over all recorded trials |
| Objective 1 | f1 = validation error = 1 − validation accuracy / 100 (minimised) |
| Objective 2 | f2 = FLOPs in millions, as reported by the benchmark for the dataset (minimised) |
| Test accuracy | Never used to search or select. Only `analysis/test_accuracy.py` reads it, after the runs, from the 200-epoch records. For CIFAR-10 it is read from the `cifar10` entry, because `cifar10-valid` has no test split |

## 3. Encoding, feasibility and repair

| Item | Rule |
|---|---|
| Encoding | Six operation codes, one per edge in the order 0→1, 0→2, 1→2, 0→3, 1→3, 2→3. Codes: 0 none, 1 skip_connect, 2 nor_conv_1x1, 3 nor_conv_3x3, 4 avg_pool_3x3 |
| Valid encoding | Exactly six integers, each in {0, …, 4}. All 15,625 valid encodings have benchmark records |
| Feasible encoding | Valid, and there is a path of non-zero edges from node 0 to node 3. This is our rule, not NAS-Bench-201's |
| Repair | Change one zero edge to a non-zero operation so that a path from node 0 to node 3 exists. Only zero edges that create a path are candidates; the edge and the new operation are drawn from a separate random stream. A failed repair is rejected and never evaluated |
| Repair counting | `n_repaired` counts every proposal changed by repair, even if it later turns out to be a duplicate. `n_repair_failed` counts failed repairs |
| Initial population | Population-based methods use the same **unrepaired** 40 initial architectures per seed. Repair-on and repair-off NSGA-II therefore start identically. Only offspring go through repair. Random Search and ZC-Rank have no initial population; their sampled proposals go through the shared processing function |

## 4. Order of checks for every method

Every proposal from every method goes through the same shared processing function, in this order:

1. Validate the encoding. Invalid → reject, count in `n_invalid`.
2. Check connectivity. A valid disconnected proposal increments `n_infeasible` before any repair attempt.
3. If repair is enabled, attempt the defined repair. A changed proposal increments `n_repaired`, including when the repaired candidate is later a duplicate.
4. Recheck validity and connectivity. Reject a proposal that remains invalid or disconnected. An unsuccessful enabled repair increments `n_repair_failed`. With repair disabled, a disconnected proposal is rejected without repair and without incrementing `n_repair_failed`.
5. If caching is enabled, reject an architecture already evaluated or already accepted for evaluation; count it in `n_duplicates`. With caching disabled, repeated architectures proceed to evaluation.
6. Evaluate and record accepted proposals in the evaluation history.

All methods use `src.proposal.process_proposal` for proposals after initialization. The initial 40 architectures of population-based methods are deliberately evaluated unchanged and are not sent through this proposal-processing sequence.

## 5. Budget and stopping

| Item | Rule |
|---|---|
| Budget | 1,000 unique evaluations per run |
| Second checkpoint | Results are also reported at 500 budget units: 500 unique evaluations with cache on, or 500 benchmark calls with cache off. Use the corresponding first 500 evaluation-history entries |
| Cache-off | 1,000 benchmark calls; both calls and unique counts are reported. Cache-off also stops rejecting duplicates, both earlier ones and those in the same generation |
| Safeguard | Every method stops after 10,000 proposals. Runs that stop early are reported with their counts and compared at the last common count |
| Counters logged | `n_calls` is the number of actual benchmark evaluation calls. `n_unique` is the number of distinct architecture encodings successfully evaluated. `n_proposals` counts candidate encodings submitted or initialized for the run (including the initial 40 for population-based methods; ZC-Rank's 5,000 scored candidates are reported separately as `n_scored`, and only queried candidates count as proposals). The cumulative count is written as `total_proposals` in final records. `n_invalid` counts invalid proposals rejected. `n_infeasible` counts valid disconnected proposals encountered by the shared processor before repair, with repair on or off; it does not include the deliberately unprocessed initial population. `n_repaired` counts proposals successfully changed by repair, including those later rejected as duplicates. `n_repair_failed` counts unsuccessful enabled repair attempts. `n_duplicates` counts cache-based rejections and is zero when caching is off. |

## 6. Methods and settings

| Method | Settings |
|---|---|
| NSGA-II-Repair (main) | μ = λ = 40, up to 24 generations, crossover p_c = 0.9, mutation p_m = 1/6 per position, repair on, cache on |
| NSGA-II-NoRepair | As main, repair off |
| NSGA-II-MutationOff | As main, mutation disabled |
| NSGA-II-CrossoverOff | As main, p_c = 0 (parents pass unchanged to mutation) |
| NSGA-II-CacheOff | As main, cache off (see Section 5) |
| NSGA-II-Diversity | As main, with genotype-aware environmental selection (CIFAR-10 only) |
| Random Search (RS) | Uniform sampling of encodings, through the shared processing function |
| Regularized Evolution (REA) | Population 40, tournament size 10, mutation only (our operator), fitness = 0.5 × scaled f1 + 0.5 × scaled f2, with lower fitness preferred. The plan specifies equal weights but not the scaling bounds or method. Our implementation uses online min–max bounds from objective values seen so far in that run, including the initial population and every accepted child. A constant objective range maps to 0 to avoid division by zero. This is the chosen implementation detail, not a requirement attributed to the plan. Ties in fitness go to the member sampled first. The fixed weighting is stated in the paper as a limitation |
| MOEA/D | 40 evenly spaced weight vectors, Tchebycheff decomposition, neighbourhood size 5, our crossover, mutation and repair, online ideal point and online objective scaling. Never reads the exact front |
| ZC-Rank | Scores 5,000 distinct architectures with one zero-cost proxy from NAS-Bench-Suite-Zero, then queries them best first. NASWOT is used when complete finite scores are available for the dataset; otherwise SynFlow is used when complete finite scores are available. One proxy is used for the whole run; scores are not mixed. If neither proxy has complete finite coverage, the run stops with an error. Proxy cost is outside the query budget. Scored and queried counts are logged separately, and the proxy actually used is recorded in the run config. ZC-Rank is a proxy-guided baseline; this protocol does not label it state-of-the-art or claim instructor approval of its classification |

Run set: 9 methods × 3 datasets + NSGA-II-Diversity on CIFAR-10 = **28 configurations, 30 seeds each, 840 runs**.

## 7. Seeds and tuning

| Item | Rule |
|---|---|
| Seeds | 0–29, the same for every method and dataset |
| Tuning | Baseline settings may be tuned on seeds 100–104 only. NSGA-II settings are not tuned |

## 8. Scored output and metrics

| Item | Rule |
|---|---|
| Scored output | The non-dominated set of **all** architectures a run evaluated (not the final population), so every method is scored the same way |
| Scaling | For each dataset separately, both objectives are min–max scaled using the minimum and maximum over all 15,625 valid encodings. Save `f1_min`, `f1_max`, `f2_min`, and `f2_max` in that dataset's exact-front artifact |
| Hypervolume | Reference point (1.1, 1.1) in scaled space, reported as a fraction of the exact front's hypervolume |
| IGD | Mean distance from each exact-front point to the nearest point of the run's set, in scaled space |
| Exact-front domain | Compute each dataset's exact front over all 15,625 valid encodings, including encodings that are infeasible under the connectivity rule in Section 3. Record feasibility for each front architecture and report the number of infeasible architectures on the front |
| Exact-front artifacts | Compute once per dataset with `analysis/exact_front.py` and save as `results/processed/exact/cifar10.json`, `results/processed/exact/cifar100.json`, and `results/processed/exact/ImageNet16-120.json` before any analysis. Each file records the dataset identifier, 15,625 evaluated encodings, the four normalization bounds, every exact-front architecture's index and six-operation encoding, `f1`, `f2`, feasibility, the infeasible-front count, the four FLOPs caps, and the exact-front reference candidate selected under each cap. Retain all architectures sharing a non-dominated objective vector. The CIFAR-10 exact front is expected to contain 27 architectures as a verification check; do not hardcode or force this count. Investigate and report any discrepancy |
| FLOPs tiers | Use four FLOPs caps per dataset, fixed from the exact front and saved before any run is analysed. **Project decision:** form the sorted set of distinct `f2` values on that dataset's exact front, `D`. For `k = 1, 2, 3, 4`, set `cap_k = D[ceil(k * len(D) / 4) - 1]` (one-based nearest-rank quartiles: 25th, 50th, 75th, and 100th percentiles). The Phase 2 plan requires four fixed caps but does not specify this calculation method; nearest-rank quartiles are the project's chosen operational rule. If fewer than four distinct front FLOPs values exist, stop and resolve the cap construction rather than inventing values. We use FLOPs, not latency |
| Tier candidate selection | For each run and cap, select from that run's non-dominated set of all evaluated architectures the candidate under the cap with the lowest validation error; break ties by lower FLOPs, then lower architecture index. The exact-front artifact's cap-selected candidate is a reference only; it does not replace this per-run selection. Never use test accuracy to select or break ties. Report test accuracy only after selection. Seeds with no candidate in a tier are counted and reported |

## 9. Statistics

| Item | Rule |
|---|---|
| Summary | Mean ± std, with median (IQR), over 30 seeds |
| Test | Two-sided paired Wilcoxon signed-rank test by seed, zero differences dropped |
| Win/Tie/Loss | "+" NSGA-II better with Holm-corrected p < 0.05; "=" not significant; "−" NSGA-II worse with Holm-corrected p < 0.05 |
| Primary hypothesis | HV at 1,000 queries: 3 datasets × 4 baselines = 12 tests, one Holm correction over all 12 |
| Secondary tests | One Holm group per result table. Raw and corrected p-values are both reported. For the CacheOff ablation, compare paired seeds with the main method at 1,000 benchmark calls; label this as equal calls, not equal unique architectures, and report its paired Wilcoxon result |
| Bootstrap | 10,000 resamples, percentile intervals |

## 10. Logs and freezing

| Item | Rule |
|---|---|
| Logs | Each run writes `seed_XX.jsonl`: a header record, one record per generation, and a final record whose `history` field lists every evaluated architecture with f1 and f2 in evaluation order. The runner also writes `seed_XX.evals.jsonl` beside it, with one record per benchmark evaluation in call order containing `index`, `encoding`, `f1`, and `f2` (for cache-off runs, the sidecar has `n_calls` records). If a completed run log contains a complete history matching `n_calls`, the runner can recreate a missing sidecar; otherwise it reports that recovery is unavailable. Logs are never edited |
| Log location | `results/raw/<dataset>/<method>/` |
| Old logs | The earlier CIFAR-10 logs move to `results/raw_phase2_v1/`. They are historical and are not used in the new comparisons |
| Code freeze | Tag `phase2-rev-code`. No change to `src/`, `experiments/` or `configs/` after the tag |
| Release | A separate release tag holds the code, results and paper. It is published on Zenodo under DOI 10.5281/zenodo.24890872 |

## Change log

| Date | Change | Agreed by |
|---|---|---|
| 2026-12-19 | Protocol created | |
| 2026-12-19 | Log layout and counters aligned with the merged code (history in the final record; `n_infeasible` added), before any run | |
| 2026-12-19 | T5 exact-front domain, normalization bounds, artifact contents, deterministic tier tie-breaking, and nearest-rank quartile FLOPs-cap rule recorded. The cap calculation is a project decision; the plan requires four fixed caps but does not specify the calculation method | Project decision |
| 2026-12-20 | Finalized initial-population, repair-off feasibility, statistical-claim, and ZC-Rank reporting rules; clarified counter scope and recorded REA's implemented online scaling. No team or instructor approval is asserted | |
