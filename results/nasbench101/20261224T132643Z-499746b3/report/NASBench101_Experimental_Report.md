# NAS-Bench-101 experimental report

Recorded runs: 30. Successful runs: 30.
Dataset: CIFAR-10, 108 epochs. Objectives: mean validation error and calculated network FLOPs.
Validation repeats and architecture details are preserved in the processed CSV files.
FLOPs count two operations per MAC, plus pooling comparisons and global averaging. Batch normalization, activation, additions and concatenation are excluded.
## Results

See tables/per_seed_results.csv and tables/aggregate_performance.csv for seed results and variability.
Pareto solutions and evaluation histories are in processed/. Figures are in figures/.
The complete benchmark reference-front and hypervolume analysis is recorded below.
No significance test is performed for a single method. Failed runs remain in the summary.
The experiment configuration and environment are in experiment_metadata.json.

## Exhaustive reference front and hypervolume

The original NAS-Bench-101 API yielded 423,624 unique official architecture records. Every record had three epoch-108 validation repeats. The stored official hash was recomputed from each official `ModelSpec`, and the project canonical hash was calculated for the same graph. There were 423,624 unique official hashes, 423,624 unique project hashes, a one-to-one identity mapping for all records, and zero mismatches. This verifies the official unique architecture records, not every possible raw graph encoding.

The exact reference front uses validation error `1 - mean(epoch-108 validation accuracy)` and `network_flops` under the configuration's stated convention. It contains 49 distinct objective vectors represented by 50 architectures. The objective data and audit are in `results/nasbench101/exhaustive/20261224T135342Z-71ace395/`.

Both objectives were min–max scaled over all 423,624 official architecture records. Bounds were `f1_min=0.04944576819737756`, `f1_max=0.9052483985821406`, `f2_min=88270848`, and `f2_max=14804772864`. The scaled reference point was `(1.1, 1.1)`, following `docs/protocol.md` Section 6 and `analysis/metrics.py::REF`; the full benchmark maps within `[0,1]` on both objectives, so the reference point is strictly worse than all benchmark points. Each run's hypervolume fraction is its nondominated evaluated set's hypervolume divided by the exact front's hypervolume with the same bounds and reference point.

Across 30 matched seeds, mean hypervolume fraction was 0.9954437638230677 (sample standard deviation 0.0010308050060816485); median was 0.9954971595812253, IQR 0.0014448635139688, and range 0.9935168319800048–0.9974788965077477. These are descriptive results for one method and are not a comparison or significance test.

| Seed | HV fraction | Seed | HV fraction | Seed | HV fraction |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.9950193088076096 | 10 | 0.9955946845124946 | 20 | 0.9949243485781497 |
| 1 | 0.9957454836078935 | 11 | 0.9947927757070234 | 21 | 0.9973636355330446 |
| 2 | 0.9942905815669493 | 12 | 0.9956301484042112 | 22 | 0.9960526020336529 |
| 3 | 0.9954520079604284 | 13 | 0.9955423112020222 | 23 | 0.9964388957681739 |
| 4 | 0.9964056680258209 | 14 | 0.9938184925447862 | 24 | 0.9949749947569330 |
| 5 | 0.9955978352698308 | 15 | 0.9966189053676531 | 25 | 0.9972378336034239 |
| 6 | 0.9943705799490129 | 16 | 0.9944774604882921 | 26 | 0.9947085037408813 |
| 7 | 0.9943277120239190 | 17 | 0.9974788965077477 | 27 | 0.9963159880448308 |
| 8 | 0.9961715891206900 | 18 | 0.9947324571793296 | 28 | 0.9945036901507517 |
| 9 | 0.9961226550957785 | 19 | 0.9950860371606896 | 29 | 0.9935168319800048 |

The machine-readable values and aggregate are also saved as `results/nasbench101/exhaustive/20261224T135342Z-71ace395/hypervolume_by_seed.csv` and `hypervolume_summary.csv`. Exact-front and hypervolume figures are `exact_pareto_front.svg` and `hypervolume_fraction.svg` in that directory.

