# NAS-Bench-301 implementation and experiment status

This document describes the benchmark-specific implementation in `src/benchmarks/nasbench301/` and the current state of its experiment outputs. The model bundle and preflight have been verified locally; the experiment suite and final reporting are still incomplete.

## Common objectives

The evaluator uses the same ordered objectives as the other project benchmarks:

1. **Validation error**, minimized. NB301 validation accuracy is surrogate-predicted, not a newly trained measurement; error is `1 - predicted_validation_accuracy / 100` when the official model output is confirmed to use percent units.
2. **FLOPs in millions (MFLOPs)**, minimized.

`NB301Evaluator.evaluate(x)` returns exactly `(validation_error, flops_millions)`. NAS-Bench-201's evaluator directly returns the benchmark API's `get_compute_costs(...)["flops"]` value; project docs and run logs identify that value in MFLOPs. NB301 therefore divides its own raw MAC count by 1,000,000 so objective scales agree.

## Hypervolume comparison

The result analyzer computes exact 2-D hypervolume without needing the exact Pareto front. It uses the fixed reference point `(0.10 validation-error fraction, 250 MFLOPs)` and divides the dominated area by the reference rectangle area to report a normalized fraction. This point is above the objective values in the currently available NB301 runs. Keep it identical across methods, seeds, and budgets. If a candidate is outside the point, the analyzer raises an error so the reference is not silently changed or the candidate silently discarded. The present result set includes NSGA-II at budgets 100 and 1,000; it does not yet provide an algorithm-versus-algorithm comparison. Add the other methods' complete runs under the same budgets before making that comparison.

## FLOPs convention

**One multiply-accumulate (MAC) counts as one FLOP.** Input is a CIFAR-10 image at 32x32. The counted model has 8 DARTS cells, 32 initial channels, a stem multiplier of 3, reductions at layers `layers // 3` and `2 * layers // 3`, and a final classifier. Conv2d and Linear operations are counted. BatchNorm, ReLU, pooling, additions, concatenation, global average-pooling arithmetic, and the auxiliary head are excluded.

The official NAS-Bench-301 API's fixed hyperparameters include 8 layers and 32 initial channels ([official `api.py`](https://github.com/automl/nasbench301/blob/master/nasbench301/api.py)). The DARTS CIFAR network uses 32x32 inputs ([official `model.py`](https://github.com/quark0/darts/blob/master/cnn/model.py)). This project's counter is its own documented metric because NB301 does not supply FLOPs as a standard objective.

## Representation and identity

An encoding is 32 integers: two cells x four nodes x `(input_a, op_a, input_b, op_b)`, with `input_a < input_b`. The seven DARTS operations exclude `none`. The exact search-space size is `(180 x 7^8)^2 = 1,076,746,950,455,072,400`.

The two inputs per node are stored in sorted order with their operation labels attached. This is a normal form for the encoding. Architecture identity in this project is exact 32-gene tuple equality; node-permutation equivalence is not assumed.

## Accuracy metadata and test split

The official NAS-Bench-301 repository provides training logs that include validation and test learning curves. Its documented [`example.py`](https://github.com/automl/nasbench301/blob/master/nasbench301/example.py) loads the `xgb_v1.0` performance surrogate and predicts from a genotype using `with_noise`; its [`api.py`](https://github.com/automl/nasbench301/blob/master/nasbench301/api.py) wrapper describes `with_noise=False` as the ensemble mean. This project's XGBoost-only adapter follows the official genotype conversion, fixed hyperparameters, ConfigSpace schema, model member loading, and ensemble mean without importing unused GNN predictor packages. The public example does not demonstrate a separate test-accuracy prediction method. Therefore `info(x)` returns `None` for `predicted_test_accuracy` unless a surrogate adapter explicitly implements `predict_test`. Such a prediction is requested only through `info(x)`, not `evaluate(x)` or the search objective. Test accuracy remains offline-only.

The official example uses the v1.0 model bundle path `nb_models_1.0/xgb_v1.0`. `OfficialSurrogate` uses that directory layout. The local `results/nasbench301/surrogate_verification.json` records a successful load and seven passing checks, including percentage scale, deterministic output, and input-order invariance. The model outputs accuracy in percent; the evaluator computes fractional validation error.

## Metadata

`NB301Evaluator.info(x)` returns the evaluated encoding, decoded genotype string, predicted validation accuracy, optional test accuracy, FLOPs in MFLOPs, `FlopsConfig`, and surrogate name/version/path. `NB301Evaluator.run_metadata` returns benchmark, dataset, objective order/directions, FLOPs convention/configuration, and surrogate identity. A runner must save this dictionary alongside its output; wiring it into `src/search.py` or shared run logging is not part of this benchmark-only change.

## Verification checklist

| Item | Status | Evidence / next action |
|---|---|---|
| Encoding, decoding, validity, operators, evaluator accounting, experiment runner, XGB mapping | PASS | 76 NB301-specific tests passed, including a fake-surrogate run through the dedicated NSGA-II runner and official genotype mapping checks. |
| Common objective order and MFLOPs conversion | PASS | Evaluator and unit tests assert validation error first and raw-MAC-to-MFLOP conversion. |
| PyTorch FLOPs cross-check | PASS | `test_flops_torch.py` ran with PyTorch 2.5.1+cpu; 10 seeded networks agreed within 1e-6 MAC caused only by floating-point conversion. |
| Independent reference genotypes and counting tool | PASS | DARTS_V1 and DARTS_V2 from official DARTS `cnn/genotypes.py`, counted with THOP 0.1.1.post2209072238 using zero handlers for excluded BatchNorm/ReLU/pooling. Each agrees exactly with the analytic counter: absolute delta 0.0 MFLOPs; relative delta 0.0%. |
| Official genotype mapping and ensemble behavior | SOURCE-CHECKED + PREFLIGHTED | `OfficialSurrogate` mirrors the public converter, fixed settings, ConfigSpace overrides, XGBoost member load, and deterministic mean; avoids importing unused GNN modules. See official [`representations.py`](https://github.com/automl/nasbench301/blob/master/nasbench301/representations.py) and [`api.py`](https://github.com/automl/nasbench301/blob/master/nasbench301/api.py). |
| Official XGBoost bundle load and smoke prediction | PASS | All 10 official members loaded with xgboost 1.7.6; one sample predicted 93.724 validation accuracy. |
| Official model output scale | PASS | `results/nasbench301/surrogate_verification.json` confirms finite percentage-scale predictions on 200 samples. |
| Official test-accuracy prediction | NOT VERIFIED / API NOT SHOWN | Official example shows a validation performance surrogate; training logs include test metrics, but no separate test predictor method is shown. `info(x)` returns `None` unless an adapter explicitly provides an offline `predict_test` method. |
| NB201 search guard checks | PASS | Both targeted `tests/test_baseline_fairness.py` checks passed after adding NB301 metadata. |
| Full project suite | RUN WITH UNRELATED FAILURE | See the audit report: the existing revision config census fails because `configs/revision/cifar10/nsga2_latency.json` is an extra config. |
| NB301 NSGA-II runner and config execution | READY | Use `experiments/nasbench301/run_experiment.py`; it uses shared rank, tournament, and environmental selection while retaining NB301 tuple identity and logs full 32-gene encodings. |
| Main experiment logs | PARTIAL | Seeds 0-23 have final records; seed 24 is incomplete; seeds 25-29 are missing. |
| Budget-100 logs | NEEDS RERUN | All 30 logs exist, but the former runner exceeded `max_unique=100` and achieved 114-120 architectures. The runner now stops exactly at the configured unique limit. Rerun in a fresh output directory. |
| Budget-5000 logs | NOT RUN | All 30 configured seeds are missing. Run only if this checkpoint is part of the agreed study. |
| Post-processing and figures | AVAILABLE | Run `python experiments/nasbench301/analyze_results.py` to generate per-seed summaries, aggregate metrics, figures, and a report. Current outputs are labeled partial and must not be reported as final. |
| Shared `src/search.py` integration | NOT NEEDED FOR NB301 RUNNER | NB301 has a dedicated runner because `src/search.py` and run-log indexing assume NB201 encodings. NB201 code remains unchanged. |

## Test commands

The tests are under `src/tests/benchmarks/nasbench301/`; the project pytest discovery path does not include them. The isolated environment supplies THOP, while the project environment supplies pytest and CPU PyTorch:

```powershell
$env:PYTHONPATH = (Resolve-Path '.venv-nb301\Lib\site-packages').Path
.\.venv\Scripts\python.exe -m pytest -q src\tests\benchmarks\nasbench301
```

## Separate environment setup for the model owner

Use an isolated Python environment for the official `nasbench301` package and model bundle. From the project root, install the pinned dependencies with:

```powershell
python -m venv .venv-nb301
.\.venv-nb301\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-nasbench301.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The repository's official install instructions are in the [NAS-Bench-301 repository](https://github.com/automl/nasbench301); v1.0 model files are linked from its README. Place the bundle so `data/nasbench301/nb_models_1.0/xgb_v1.0/` exists. Do not add model files to git. The local bundle and output scale have already passed preflight; rerun verification if the bundle or environment changes:

```powershell
.\.venv-nb301\Scripts\python.exe experiments\nasbench301\verify_surrogate.py
```

The verification script writes `results/nasbench301/surrogate_verification.json`; pass `--out` to keep separate verification records. Then Mahi can launch the search config, for example:

```powershell
python experiments\nasbench301\run_experiment.py --config configs\nasbench301\nsga2_main.json --model-dir data/nasbench301/nb_models_1.0/xgb_v1.0
```

The CLI loads the official bundle once and resets evaluator accounting for each configured seed. It writes one JSONL log per seed under the config's `output_dir`, with run metadata in the header and evaluation history/encoding/objectives in the final record. Run the two budget configs separately if both checkpoints are required:

```powershell
python experiments\nasbench301\run_experiment.py --config configs\nasbench301\nsga2_budget_100.json --model-dir data/nasbench301/nb_models_1.0/xgb_v1.0
python experiments\nasbench301\run_experiment.py --config configs\nasbench301\nsga2_budget_5000.json --model-dir data/nasbench301/nb_models_1.0/xgb_v1.0
```

Each invocation creates new `seed_XX.jsonl` files and refuses to overwrite them. Since output files already exist, pass a fresh `--output-dir` for reruns. For example, to finish the main run's missing seeds without touching current logs:

```powershell
python experiments\nasbench301\run_experiment.py --config configs\nasbench301\nsga2_main.json --model-dir data\nasbench301\nb_models_1.0\xgb_v1.0 --seed 24 --seed 25 --seed 26 --seed 27 --seed 28 --seed 29 --output-dir results\nasbench301\raw\nsga2_main_completion
```

The corrected budget-100 config also needs a fresh 30-seed run:

```powershell
python experiments\nasbench301\run_experiment.py --config configs\nasbench301\nsga2_budget_100.json --model-dir data\nasbench301\nb_models_1.0\xgb_v1.0 --output-dir results\nasbench301\raw\nsga2_budget_100_fixed
```

After all agreed configs and seeds finish, regenerate the analysis artifacts:

```powershell
python experiments\nasbench301\analyze_results.py --extra-output-dir nsga2_main=results\nasbench301\raw\nsga2_main_completion
```

When the corrected budget-100 run finishes in `results/nasbench301/raw/nsga2_budget_100_fixed`, include both fresh directories:

```powershell
python experiments\nasbench301\analyze_results.py --extra-output-dir nsga2_main=results\nasbench301\raw\nsga2_main_completion --extra-output-dir nsga2_budget_100=results\nasbench301\raw\nsga2_budget_100_fixed
```
