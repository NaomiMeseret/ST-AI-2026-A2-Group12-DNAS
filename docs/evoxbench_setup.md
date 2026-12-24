# EvoXBench C-10/MOP3 setup and verification

## Status

EvoXBench v1.0.5 and its official database/data archives are not installed in
this workspace. A local install attempt was blocked by the network policy. The
source package and data-dependent parts below are marked **[verify]** for Mahi.
Do not run a full experiment until `verify_benchmark.py` passes.

## Verified task definition

The EvoXBench paper defines C-10/MOP3 as a CIFAR-10 problem on NATS, with five
decision variables and three objectives in this order: prediction error
`f^e`, parameter count `f_1^c`, and FLOPs `f_2^c`. The paper defines `f^e` as
error on the validation split, so the project's first objective is validation
error. The project uses the two-objective variant
`(validation_error, FLOPs)` and excludes parameter count from the optimization
vector. Describe it in the paper as a two-objective variant derived from the
official three-objective C-10/MOP3 task.

The NATS search-space paper identifies the 32,768-architecture NATS size space
as five channel choices from `{8, 16, 24, 32, 40, 48, 56, 64}`. This matches
the dimension and cardinality reported for C-10/MOP3. The internal encoding in
this adapter is five categorical indices from 0 through 7, decoded to those
channel widths. **[verify]** Confirm that the EvoXBench v1.0.5 C-10/MOP3
package boundary accepts this decoded representation and the stated cardinality.
NATS size is distinct from NATS topology. The NATS topology space matches the
NAS-Bench-201 architecture space; C-10/MOP3's reported cardinality instead
matches NATS size, so this task should not be described as the NB201 space.
Confirm the package's actual C-10/MOP3 space class before finalizing that claim.

**[verify]** The official output units, objective normalization, evaluator
signature, `true_eval` behavior, repeat-selection behavior, and deterministic
behavior must be recorded from the installed package and local database before
the benchmark is considered fully integrated. Preserve the three returned
objective values in metadata even though only columns 0 and 2 are optimized.
The project adapter accepts `--flops-divisor` to convert official FLOPs into
the scale returned by NB201's `get_compute_costs(dataset)["flops"]`. The
default divisor is provisional; determine it from package output before
running any experiments. Raw values remain in evaluator metadata.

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

After package and data setup, first confirm the installed package version,
factory path, accepted input shape and values, output columns/units, and the
meaning of `true_eval` from the installed v1.0.5 source. The adapter's default
factory is provisional. Then run:

```powershell
python experiments\evoxbench\verify_benchmark.py
```

It should write `results/evoxbench/benchmark_verification.json`. The check must
record EvoXBench version, configured data paths, task identity, observed input
encoding, output shape and units, objective order, all three raw objectives,
prediction-error split/source, `true_eval` behavior, and determinism. It should
also compare 20 distinct architectures against direct official package results.
The default lazy factory path is **[verify]**. If the installed package exposes
the task elsewhere, pass the verified import path:

```powershell
python experiments\evoxbench\verify_benchmark.py --factory package.module:Factory
```

If official FLOPs are reported in a different scale from NB201, pass the
verified conversion, for example `--flops-divisor 1000000` only if the
installed package confirms raw FLOPs and the project scale is millions. Do
not treat the output as final until the factory path, units, and database-backed
behavior have been checked against EvoXBench 1.0.5. The verifier exits with a
nonzero status while any required unit remains `[verify]`.

Mahi owns production database loading and all full experiments. After the
package factory and FLOPs unit have been verified, update the corresponding
`[verify]` constants in `src/benchmarks/evoxbench/config.py`, then launch the
agreed configuration through the benchmark-local runner:

```powershell
python experiments\evoxbench\run_experiment.py --config configs\evoxbench\nsga2_budget_100.json --factory package.module:Factory --flops-divisor VERIFIED_DIVISOR
python experiments\evoxbench\run_experiment.py --config configs\evoxbench\nsga2_main.json --factory package.module:Factory --flops-divisor VERIFIED_DIVISOR
python experiments\evoxbench\run_experiment.py --config configs\evoxbench\nsga2_budget_5000.json --factory package.module:Factory --flops-divisor VERIFIED_DIVISOR
```

Replace the factory and divisor with the values established from the installed
package. Run one config with `--seed 0` as a smoke check first. Remove `--seed`
to run all 30 configured seeds for that config. Each seed writes a new JSONL file under the configured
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
saved evaluations; it does not claim an exact front or hypervolume.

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
| C-10/MOP3 is NATS size space, exact package encoding and cardinality | [verify] against EvoXBench v1.0.5 |
| Prediction error, parameter and FLOPs output units/order at runtime | [verify] against package and data |
| `true_eval`, noise/repeats, single/batch call accounting | [verify] against package and data |
| Official FLOPs scale matches project NB201 `get_compute_costs()['flops']` | [verify] using direct values; divisor is configurable |
| Official package/data load, objective and deterministic checks | Pending Mahi setup and verifier run |
| Full project suite before implementation | 1043 passed, 6 failed, 7 skipped, 98 subtests; failures were NAS101 wrapper/reporting issues, one fairness import check, and revision-config census |
| Full project suite after EvoXBench integration | 1073 passed, 6 failed, 7 skipped, 98 subtests in 421.86s; the same six baseline failures remain (four NAS101 integration, fairness import check, config census) |
| NB301 tests before and after | Prior run: 74 passed, 1 skipped both times. The NB301 test directory is absent in this checkout, so a fresh rerun was unavailable |
| EvoXBench local fake-backed suite | 30 passed, including runner and analysis checks; no official package/data available for integration smoke test |
| Deliberate contract break checks | Crossover swap, reversed objective order, parameter leakage, and cache-accounting breaks were all detected by the tests |
