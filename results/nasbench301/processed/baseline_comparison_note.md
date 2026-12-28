# NAS-Bench-301 RS/REA comparison note

- Benchmark: NAS-Bench-301 CIFAR-10, official xgb_v1.0 surrogate.
- Runtime checked with XGBoost 1.7.6; the local ConfigSpace is 1.2.0.
- FLOPs and encoding use the existing NAS-Bench-301 evaluator/spec; eight layers, 32 initial channels, 32x32 input, 1 MAC = 1 FLOP, reported in MFLOPs.
- Budget: 1,000 distinct exact encodings per seed, seeds 0-29, wrapper mode `encoding`; cache on, repair off.
- RS samples 1,000 distinct encodings with the existing NB301 initial-population sampler.
- REA: population 40, tournament 10, mutation probability 1/8, 0.5/0.5 online-scaled objective fitness, oldest-member removal.
- Mutation uses the existing NB301 node-block operator. The implementation is not random-reset of one gene; no new operator was written.
- HV is computed from each run's own evaluated archive, using reference (0.10, 250 MFLOPs) and dividing by the reference-rectangle area. Points outside the reference rectangle contribute zero and are excluded from the HV calculation. No exact-front fraction or pooled reference is used.
- Existing NSGA-II run files were read only. Their per-seed runtime was not recorded, so `runtime_seconds` is blank for NSGA-II.
- NSGA-II sanity gate: mean HV@1000=0.2882122559, sample SD=0.0055182756; passed the required rounded check 0.2882 +/- 0.0055.
- Statistical tests are two-sided paired Wilcoxon tests on seed-matched HV@1000, zero differences dropped, Holm corrected across the two baseline comparisons.
