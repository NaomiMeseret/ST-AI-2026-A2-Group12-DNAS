# NAS-Bench-101 Integration

## Purpose and organization

NAS-Bench-101 complements the project's NAS-Bench-201 cell search with a graph search space. Its variable directed acyclic graphs make connectivity, structural validity, graph equivalence, and repair explicit parts of the search process. This integration is not a state-of-the-art comparison and does not claim algorithmic superiority.

NAS-Bench-101-specific files live under `src/benchmarks/nasbench101/`, `configs/nasbench101/`, `data/nasbench101/`, `experiments/nasbench101/`, `tests/benchmarks/nasbench101/`, and `results/nasbench101/`. The exhaustive analysis is `analysis/nasbench101_exhaustive.py`. Shared search, archive, and selection components remain in their existing project locations.

## Benchmark and implementation

The benchmark is the official Google NAS-Bench-101 CIFAR-10 dataset at 108 epochs: `data/nasbench101/nasbench_only108.tfrecord` (522,767,376 bytes; SHA-256 `4c39c3936e36a85269881d659e44e61a245babcb72cb374eacacf75d0e5f4fd1`). The evaluator retrieves every available epoch-108 `final_validation_accuracy` repeat and takes their arithmetic mean. Search minimizes:

- `f1 = 1 - mean_validation_accuracy`
- `f2 = calculated_network_flops`

Test accuracy is not requested or used during search.

An architecture is a topologically ordered graph with a binary, strictly upper-triangular adjacency matrix and operation labels. It has 2–7 vertices, input and output endpoints, one of the three NAS-Bench-101 interior operations, at most 9 edges after pruning, and a path from input to output. `prune` removes vertices outside all input-to-output paths. The project canonicalizes the pruned graph by selecting the lexicographically minimal operation-and-adjacency representation over intermediate-vertex permutations; a SHA-256 key is used for project-level identity and caching. The official API separately validates and hashes `ModelSpec` values for benchmark lookup. The project key and official API hash are different representations.

The evaluator caches successful evaluations by project canonical hash. Equivalent pruned graphs share a cache entry and do not consume another unique-evaluation slot. The search's unique-evaluation budget is enforced through the shared archive wrapper.

Initialization creates distinct valid graph classes. Crossover combines graph edges and interior operations; mutation toggles edges and changes operations. Repair removes edges until the edge limit is met, attempts to restore input-to-output connectivity when needed, then validates and prunes the result. Uninterpretable graphs can fail repair and are rejected. These rules do not alter the official benchmark search space.

`network_flops` is a project calculation, not an official NAS-Bench-101 metric. It assumes a 32×32 input, 128-channel stem, 3 stacks, 3 modules per stack, and 10 classes. Convolution and dense MACs count as 2 FLOPs each; max-pool comparisons and global averaging are counted. Batch normalization, activations, additions, concatenation, and channel truncation are excluded.

## Environment and compatibility

The project was run on Apple Silicon (`arm64`) with Python 3.12.3. The shared `.venv` contains the main project dependencies; TensorFlow and the original `nasbench` package are isolated in `.venv-nasbench101` (TensorFlow 2.21.0, `nasbench==1.0`, protobuf 7.37.1). The API source revision is `b94247037ee470418a3e56dcb83814e9be83f3a8`.

The original Google API uses TensorFlow 1-era names. `src/benchmarks/nasbench101/api_worker.py` applies process-local aliases through `tensorflow.compat.v1` before importing the official API. This does not change the global TensorFlow installation or patch the parent process. The API loads the TFRecord into memory; observed initialization was about 31 seconds, while peak memory is NR. The experiment metadata records the worker environment separately. `pip check` passed in both environments. The TFRecord and generated results are ignored by Git.

## Experimental configuration and results

The completed experiment used CIFAR-10, 108 epochs, seeds 0–29, population and offspring sizes of 40, and a limit of 1,000 unique evaluations per seed (30,000 total). Repair and caching were enabled. The proposal safeguard was 10,000; crossover probability was 0.9 and mutation probability was 1/6. All 30 runs completed at the unique-evaluation limit with 1,000 unique evaluations and 1,000 benchmark calls each. The evaluated-set nondominated-front sizes ranged from 20 to 29 (median 27); best validation error ranged from `0.0494457682` to `0.0558226705`, and best calculated FLOPs from `88270848` to `114026496`. These are descriptive single-method results. No test accuracy was used.

### Constraint-handling counters

The logs record 78,198 offspring proposal events; initial-population construction is not included in `total_proposals`. The table distinguishes recorded counters from derived values.

| Measure | Count | Basis |
|---|---:|---|
| Offspring proposals | 78,198 | Recorded `total_proposals` |
| Already valid before repair | 67,536 | Derived as proposals minus `n_infeasible`; no dedicated valid counter |
| Failed `Space.valid` before repair | 10,662 | Recorded `n_infeasible`; this does not identify a specific failure such as disconnection |
| Successful repair outcomes | 10,662 | Recorded `n_repaired`, including proposals later rejected as duplicates |
| Invalid proposals / failed repairs | 0 / 0 | Recorded `n_invalid` / `n_repair_failed` |
| Duplicate proposal events | 48,198 | Recorded `n_duplicates`, matching repeated-proposal/cache-hit counters |
| Other rejections / budget refusals | 0 / 0 | Recorded archive-wrapper counters |
| Unique evaluations / benchmark API calls | 30,000 / 30,000 | Recorded counters, 1,000 each per seed |
| Distinct repaired or rejected architecture classes | NR / NR | Logs contain event counts, not class counts |

The derived valid counts follow the proposal-processing path and the zero invalid/repair-failure counters. The counter `n_infeasible` is broader for this graph `Space` than “disconnected”: it increments whenever `Space.valid` returns false. Run outcomes demonstrate behavior on these proposals, not correctness for every possible graph.

### Exact front and hypervolume

The exhaustive audit streamed 423,624 official architecture records. It found 423,624 unique official hashes, 423,624 unique project hashes, 423,624 one-to-one identity matches, and zero mismatches or project-hash collisions. Each record had three epoch-108 validation repeats. The exact front contains 49 distinct objective vectors represented by 50 architecture records; both architectures sharing the tied vector were retained.

The audit covers the official unique architecture records, not every possible raw graph encoding or alternative topological labeling. The project calculated FLOPs convention applies to the front as well as the search.

The objective bounds over all 423,624 records were `f1_min=0.04944576819737756`, `f1_max=0.9052483985821406`, `f2_min=88270848`, and `f2_max=14804772864`. Hypervolume used those same min–max bounds for all seeds and the project reference point `(1.1, 1.1)`. Across the 30 runs, the hypervolume fraction had mean `0.9954437638230677`, sample standard deviation `0.0010308050060816485`, median `0.9954971595812253`, IQR `0.0014448635139688`, and range `0.9935168319800048–0.9974788965077477`. These are descriptive single-method results; no baseline comparison or significance claim is made.

The complete run is under `results/nasbench101/20261224T132643Z-499746b3/`. The authoritative exhaustive artifacts, including the objective dataset, identity audit, exact front, per-seed hypervolume values, summary, and figures, are under `results/nasbench101/exhaustive/20261224T135342Z-71ace395/`. The earlier exhaustive output directory was retained; the later directory is authoritative because its mean calculation matches the evaluator.

## Tests and reproduction

The full project suite ran **204 tests: 202 passed, 2 skipped, 0 failed**. The default skips are the opt-in real NAS-Bench-101 and NAS-Bench-201 integrations. The NAS-Bench-101 real-data integration was separately enabled and passed (1 test), loading the supplied TFRecord and checking real architecture records, validation repeats, both objectives, canonicalization, and caching. The NAS-Bench-201 integration remains unverified by this task and was not loaded. Both environment `pip check` commands and `git diff --check` passed.

Run the completed experiment configuration (this starts all 30 seeds):

```bash
NASBENCH101_PYTHON=.venv-nasbench101/bin/python \
  .venv/bin/python -m experiments.nasbench101.run \
  --dataset data/nasbench101/nasbench_only108.tfrecord
```

Reproduce the exhaustive audit and reanalysis of the existing run:

```bash
NASBENCH101_PYTHON=.venv-nasbench101/bin/python \
  .venv/bin/python -m analysis.nasbench101_exhaustive \
  --benchmark data/nasbench101/nasbench_only108.tfrecord \
  --run-dir results/nasbench101/20261224T132643Z-499746b3
```

Run tests and the separate real-data integration check:

```bash
./.venv/bin/python -m unittest discover -s tests -v

RUN_NASBENCH101_INTEGRATION=1 \
NASBENCH101_PYTHON=.venv-nasbench101/bin/python \
  .venv/bin/python -m unittest tests.benchmarks.nasbench101.test_real_api -v
```

## Limitations

- There is no baseline comparison; results do not establish superiority or state-of-the-art performance.
- Exhaustive identity verification is over official unique architecture records, not every possible raw graph encoding or equivalent labeling.
- FLOPs are project-calculated estimates under the stated convention, not official benchmark values or hardware measurements.
- The saved counters do not identify distinct repaired/rejected classes or the specific structural reason for each `n_infeasible` event.
- Peak memory usage and independent record-level parity against a second benchmark source are NR.
- The NAS-Bench-201 real-data integration was not run as part of this verification.
