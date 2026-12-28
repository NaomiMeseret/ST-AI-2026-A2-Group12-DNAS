# NAS-Bench-301 comparison including MOEA/D

Benchmark: NAS-Bench-301 CIFAR-10 with official xgb_v1.0 surrogate (XGBoost 1.7.6). All methods use the existing adapter and evaluator, exact-encoding cache wrapper, and FLOPs counter (eight layers, 32 initial channels, 32x32 input, 1 MAC = 1 FLOP).

MOEA/D uses 40 evenly spaced weight vectors, neighborhood size 5, online-scaled Tchebycheff scalarization, crossover probability 0.9, and the existing NB301 node-block mutation operator with pm=1/8. Repair is off. Budget is 1,000 unique encodings per run, seeds 0-29, with a 10,000 raw-proposal safeguard. No settings were tuned.

HV uses each run's own evaluated archive and reference (0.10, 250 MFLOPs), normalized by the reference rectangle. Out-of-reference points contribute zero. No exact-front fraction or pooled best-known front is used. The extended Wilcoxon tests are paired by seed and Holm-corrected across three baseline comparisons.

Run command: `.venv-nb301\Scripts\python.exe experiments\nasbench301\run_moead.py --resume`.
