# EvoXBench C-10/MOP3 setup and verification

## Status

Mahi ran the real EvoXBench v1.0.5 package and database verifier. The saved
`results/evoxbench/benchmark_verification.json` reports all contract checks as
passing. This checkout still has no package or database/data archives, so the
smoke test cannot be independently repeated here. The 100- and 1,000-architecture
NSGA-II runs each have 30 complete seeds; 5,000-budget results are absent.

## Verified task definition

The EvoXBench paper defines C-10/MOP3 as a CIFAR-10 problem on NATS, with five
decision variables and three objectives in this order: prediction error
`f^e`, parameter count `f_1^c`, and FLOPs `f_2^c`. The paper defines `f^e` as
error on the validation split, so the project's first objective is validation
error. The project uses the two-objective variant
`(validation_error, FLOPs)` and excludes parameter count from the optimization
vector. Describe it in the paper as a two-objective variant derived from the
official three-objective C-10/MOP3 task.

The reported C-10/MOP3 space is NATS size: five categorical indices in `0..7`
(the channel choices are `{8, 16, 24, 32, 40, 48, 56, 64}`), for 32,768
configurations. The official factory is `c10mop(3)` and takes these indices,
not decoded widths. The package returns raw objectives when
`normalized_objectives=False`: error in percent, parameters in millions, and
FLOPs in millions. The project minimizes `(validation_error, FLOPs)`, converts
error to a fraction, excludes parameters, and uses a FLOPs divisor of 1.0.
`true_eval=True` uses test accuracy and is not allowed for search. With
`true_eval=False`, the package randomly selects a validation repeat; the
adapter seeds Python and NumPy per architecture/repeat and can average a
configured number of seeded samples. The default is one sample so one unique
architecture still means one backend evaluation.

These runtime details are supported by Mahi's installed-package verification
record. Keep NATS size distinct from NATS topology and do not describe C-10/MOP3
as the NAS-Bench-201 space.

## Mahi: environment and data setup

Use a separate Python 3.10 environment for each benchmark when that benchmark
has its own requirements file. Do not install different benchmark requirement
files into the same virtual environment. In this repo, use:

| Work | Environment | Requirements |
|---|---|---|
| Shared project / NB201 | `.venv` | `requirements.txt` |
| NAS-Bench-301 | `.venv-nb301` | `requirements-nasbench301.txt` |
| EvoXBench | `.venv-evoxbench` | `requirements-evoxbench.txt` |

For Mahi's EvoXBench setup, create and activate `.venv-evoxbench` from the
repository root in PowerShell, then install only its benchmark requirements:

```powershell
py -3.10 -m venv .venv-evoxbench
.\.venv-evoxbench\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-evoxbench.txt
```

`requirements-evoxbench.txt` is intentionally separate from the project's
`requirements.txt`: it pins EvoXBench 1.0.5 and includes `pymoo`, which its
problem classes may import even though the official package metadata leaves
that dependency optional. Pip installs EvoXBench's declared dependencies as
transitive requirements. This environment is for EvoXBench verification and
runs; do not install NAS-Bench-301 or Torch packages into it.

The current official README is the source for the download URLs. The links
below were checked against it; in particular, use its current `data.zip` links
and Baidu extraction code rather than the older 1.0.2 PyPI page:

- `database.zip`: [Google Drive](https://drive.google.com/file/d/11bQ1paHEWHDnnTPtxs2OyVY_Re-38DiO/view?usp=sharing) or [Baidu Netdisk](https://pan.baidu.com/s/1PwWloA543-81O-GFkA7GKg), code `mhgs`.
- `data.zip`: [Google Drive](https://drive.google.com/file/d/1r0iSCq1gLFs5xnmp1MDiqcqxNcY5q6Hp/view?usp=sharing) or [Baidu Netdisk](https://pan.baidu.com/s/17dUpiIosSCZoSgKXwSBlVg), code `9z45`.

Download both archives into `data/evoxbench/`. Extract them so the two
directories sit side by side, matching this structure:

```text
data/evoxbench/
+-- database/
|   +-- db.sqlite3
|   +-- ...
+-- data/
|   +-- darts/
|   +-- mnv3/
|   +-- ...
+-- database.zip
+-- data.zip
```

In PowerShell, if the archives are in Downloads:

```powershell
New-Item -ItemType Directory -Force data\evoxbench | Out-Null
Expand-Archive "$env:USERPROFILE\Downloads\database.zip" data\evoxbench -Force
Expand-Archive "$env:USERPROFILE\Downloads\data.zip" data\evoxbench -Force
Test-Path data\evoxbench\database\db.sqlite3
Get-ChildItem data\evoxbench\data
```

The first command should print `True`; the second should show benchmark resource
folders. If extraction created an extra nested folder, move its contents so
`database/` and `data/` are direct children of `data/evoxbench/` before
configuring EvoXBench. Keep both archives and extracted resources local; only
`data/evoxbench/README.md` belongs in Git.

Configure the official package before constructing C-10/MOP3:

```powershell
python -c "from pathlib import Path; from evoxbench.database.init import config; root=Path('data/evoxbench').resolve(); config(str(root/'database'), str(root/'data'))"
```

Confirm the pinned package and configured files:

```powershell
python -c "import importlib.metadata as m; print(m.version('evoxbench'))"
```

It must print `1.0.5`. The config call follows the official README's two-path
API: database directory first, data directory second.

Do not commit the archives, database, extracted data, or raw run logs. The
current root `.gitignore` contains entries for the local EvoXBench environment,
database, data, archives, and raw run logs.

## Verification commands

After package and data setup, run the runtime verifier against the installed
v1.0.5 package and local database:

```powershell
python experiments\evoxbench\verify_benchmark.py
```

It should write `results/evoxbench/benchmark_verification.json`. It records the
installed version, configured paths, task, input encoding, output shape and
units, objective order, raw objectives, validation split, and repeat behavior.
The default factory is `evoxbench.test_suites.c10mop(3)` and the adapter uses
the reported raw units with a FLOPs divisor of 1.0. Do not run full experiments
until this check passes against the local package and data.

Mahi owns production database loading and all full experiments. Once the
runtime verifier passes, launch the agreed configuration through the
benchmark-local runner:

```powershell
python experiments\evoxbench\run_experiment.py --config configs\evoxbench\nsga2_budget_100.json
python experiments\evoxbench\run_experiment.py --config configs\evoxbench\nsga2_main.json
python experiments\evoxbench\run_experiment.py --config configs\evoxbench\nsga2_budget_5000.json
```

Run one config with `--seed 0` as a smoke check first. Remove `--seed` to run
all 30 configured seeds for that config. Each seed writes a new JSONL file under the configured
`results/evoxbench/raw/` directory, and existing files are not overwritten.
The 100, 1,000 and 5,000 configurations use the exact unique-architecture
budget and shared two-objective selection helpers. The common `src/search.py`
path remains NB201-specific; the benchmark-local runner is the supported
EvoXBench experiment entry point.

After runs finish (or to inspect partial runs), generate tables, SVG figures,
and the experimental report with:

```powershell
python experiments\evoxbench\analyze_results.py
```

Outputs go to `results/evoxbench/processed/`, `results/evoxbench/figures/`,
and `results/evoxbench/report/EvoXBench_Experimental_Report.md`. The analyzer
marks missing and partial seeds, checks the unique-budget cap, and labels the
observed FLOPs unit from run metadata. Its Pareto sets are best-known among
saved evaluations; it does not claim an exact front. It reports per-seed
normalized hypervolume using the fixed reference point `(0.25 validation-error
fraction, 300 MFLOPs)`, dividing dominated area by the reference rectangle area.
This point exceeds every objective value in the completed 100- and 1,000-budget
logs (maximum observed error 0.23112 and FLOPs 274.399882 MFLOPs). Keep it fixed
for every budget and method in the comparison. If a future candidate lies
outside it, review the comparison protocol instead of silently dropping that
candidate or changing the reference.

## Shared study protocol

- Objectives, minimized in order: validation error, FLOPs.
- Population size: 40; seeds: 0-29; unique-architecture budgets: 100, 1,000,
  and 5,000.
- Exact tuple identity is the budget identity unless the official package
  demonstrates and tests an equivalence relation. No equivalence is assumed.
- `genotype_aware_selection` stays false. It expects the six-gene NB201
  representation. The benchmark-local runner supplies EvoXBench evaluation
  and variation and reuses shared two-objective selection. The common
  `src/search.py` path remains NB201-specific.
- Do not compute or claim an exact Pareto front unless the installed official
  data can enumerate the whole verified space. Otherwise call it best-known.

## Verification checklist

| Item | State |
|---|---|
| C-10/MOP3 has five NATS variables and three objectives | Verified from the published EvoXBench task table |
| `f^e` is validation error | Verified from the published formal objective definition |
| C-10/MOP3 is NATS size space, with five indices in `0..7` | PASS in Mahi's v1.0.5 runtime verification record |
| Prediction error, parameter and FLOPs output units/order | PASS: percent, millions, and millions; raw objective order recorded |
| `true_eval=False` and normalized-objective settings | PASS: validation split and raw outputs |
| Official FLOPs scale and project divisor | PASS: millions and divisor 1.0 |
| Official package/data load and deterministic checks | PASS in `results/evoxbench/benchmark_verification.json` |
| EvoXBench NSGA-II budget 100 and 1,000 | PASS: 30/30 seeds complete for each budget |
| EvoXBench NSGA-II budget 5,000 | NOT RUN: all 30 seed files are missing |
| Full project suite before implementation | 1043 passed, 6 failed, 7 skipped, 98 subtests; failures were NAS101 wrapper/reporting issues, one fairness import check, and revision-config census |
| Full project suite after EvoXBench integration | 1073 passed, 6 failed, 7 skipped, 98 subtests in 421.86s; the same six baseline failures remain (four NAS101 integration, fairness import check, config census) |
| NB301 tests before and after | Prior run: 74 passed, 1 skipped both times. The NB301 test directory is absent in this checkout, so a fresh rerun was unavailable |
| EvoXBench local fake-backed suite | 37 passed for the evaluator; real package verification is recorded from Mahi's environment |
| Deliberate contract break checks | Crossover swap, reversed objective order, parameter leakage, and cache-accounting breaks were all detected by the tests |
