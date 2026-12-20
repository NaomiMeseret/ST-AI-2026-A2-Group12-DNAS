# Reproducing the results

This guide repeats the Phase 2 study: NSGA-II and four baselines on three
NAS-Bench-201 datasets. The rules are in `docs/protocol.md`; this file only
gives the commands. Run every command from the repository root.

## 1. Requirements

- Python 3.13 and Git.
- About 6 GB of free disk space (the benchmark file is about 5 GB).
- The packages in `requirements.txt`. The benchmark package is
  `nas-bench-201==2.1` (see `docs/benchmark_check.md`); it imports PyTorch,
  so `torch==2.5.1` is listed too. The search itself does not train networks.

## 2. Install

    git clone https://github.com/NaomiMeseret/ST-AI-2026-A2-Group12-DNAS.git
    cd ST-AI-2026-A2-Group12-DNAS
    python -m venv .venv
    source .venv/Scripts/activate    # Windows Git Bash; Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

## 3. Data files that are not in the repository

**NAS-Bench-201 benchmark file** (v1.1, `NAS-Bench-201-v1_1-096897.pth`, about
5 GB). Download it from the official NAS-Bench-201 release,
<https://github.com/D-X-Y/NAS-Bench-201>, and save it as

    data/NAS-Bench-201-v1_1-096897.pth

The scripts expect this path. Use `--benchmark PATH` to use another location.

**Zero-cost scores (only for ZC-Rank).** The file `zc_nasbench201.json` comes
from NAS-Bench-Suite-Zero (Krishnakumar et al., NeurIPS 2022 Datasets and
Benchmarks Track) and is stored in the `zerocost` branch of NASLib,
<https://github.com/automl/naslib/tree/zerocost>. Save it as

    data/zc_scores/zc_nasbench201.json

The proxy is NASWOT (`nwot`). The mapping from the file's encoding to ours is
explained in `docs/zc_mapping.md`. Neither data file is committed.

`data/exhaustive_lookup.csv` (validation error and FLOPs of all 15,625
CIFAR-10 architectures) is in the repository. It belongs to the Phase 1
analysis.

## 4. Run the tests

    python -m pytest -q

Tests that need the benchmark file are skipped when it is missing. The other
tests use a fake evaluator, so they check the rules (budget, processing order,
repair, cache switch, seeds) without any benchmark data. `tests/test_baseline_fairness.py`
and `tests/test_configs.py` check that all methods follow the same rules and
that the 28 configurations match `docs/protocol.md`.

## 5. Run one experiment

Every method has a JSON file in `configs/revision/<dataset>/`. One seed of one
method:

    python -m experiments.run_method --config configs/revision/cifar10/nsga2_repair.json --seeds 0 --out results/pilot

This writes `results/pilot/cifar10/nsga2_repair/seed_00.jsonl` and
`seed_00.evals.jsonl`. The method names are `nsga2_repair`, `nsga2_no_repair`,
`nsga2_mutation_off`, `nsga2_crossover_off`, `nsga2_cache_off`,
`random_search`, `rea`, `moead` and `zc_rank` for each of `cifar10`,
`cifar100` and `ImageNet16-120`, plus `nsga2_diversity` for `cifar10`.

Existing logs are skipped unless you pass `--overwrite`. A crashed run never
gets its final file name. Runs for the paper must use a clean, tagged commit;
the log header records the commit hash.

To regenerate the 28 configuration files:

    python -m experiments.make_configs

## 6. Run all 840 experiments

Use the frozen code: a clean checkout of the tag `phase2-rev-code`, with
`git status --short` printing nothing. Without `--out`, each config writes to
its own `output_dir`, `results/raw/<dataset>/<method>/`.

    git checkout phase2-rev-code
    mkdir -p results/processed/run_logs
    python -m experiments.run_method --config configs/revision/*/*.json 2>&1 | tee results/processed/run_logs/full_run.log
    python -m analysis.run_check

One process loads the benchmark file once and runs all 28 configs, 30 seeds
each (seeds 0 to 29). A finished seed is skipped on a re-run, so an interrupted
run is resumed with the same command; do not use `--overwrite`. A single run
takes a few seconds, so the whole set takes well under an hour.

In PowerShell, which does not expand the pattern, list the configs instead:

    Get-ChildItem configs\revision -Recurse -Filter *.json | ForEach-Object { python -m experiments.run_method --config $_.FullName }

`analysis.run_check` writes `results/processed/run_check.txt`: seed files
present, achieved unique evaluations (benchmark calls for the cache-off runs),
safeguard hits, commit hashes and any problems.

## 7. Exact Pareto fronts

    python -m analysis.exact_front --benchmark data/NAS-Bench-201-v1_1-096897.pth

This evaluates all 15,625 encodings of each dataset once and writes
`results/processed/exact/cifar10.json`, `cifar100.json` and
`ImageNet16-120.json`, with the normalization bounds, the exact front, the
number of infeasible architectures on it and the four FLOPs caps. The CIFAR-10
front is expected to hold 27 architectures.

## 8. Hypervolume, IGD, statistics, tiers and figures

The result scripts are `analysis/metrics.py` (hypervolume and IGD),
`analysis/stats.py` (Wilcoxon tests with Holm correction, Win/Tie/Loss
tables), `analysis/tiers.py` and `analysis/make_figures.py`, and
`analysis/test_accuracy.py` (the only code that reads test accuracy, after the
runs). Their commands are listed here once they are merged into `staging`.

## 9. Phase 1 analysis (historical)

The earlier CIFAR-10 runs (main, mutation-off, V0 and V1, no repair) are kept in
`results/raw/` and `results/p2_comparison/`. They are not used in the new
comparisons. Their summaries are rebuilt from the exhaustive lookup with:

    python src/analysis/analyze_results.py \
      --raw-dir results/raw \
      --out-dir results/processed \
      --precomputed-csv data/exhaustive_lookup.csv \
      --variants main mutation_off \
      --bootstrap-samples 10000

Keep the files under `results/raw/`, `results/p2_comparison/` and
`data/exhaustive_lookup.csv` read-only.

## 10. Versions used for the paper

Code-freeze tag: `phase2-rev-code`. Release tag: see the GitHub release.
Tested commit and run commit: recorded in `results/processed/run_check.txt`
after the full run. Python and package versions: output of `pip freeze` on the
machine that produced the runs.
