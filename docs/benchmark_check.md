# NAS-Bench-201 Benchmark Verification

## 1. Overview

This document records the verification of the NAS-Bench-201 benchmark and its zero-cost proxy data for the neural architecture search experiments.

The verification covers benchmark availability, architecture lookup, validation accuracy, FLOPs, trial averaging, zero-cost proxy coverage, and the separation of validation and test accuracy.

## 2. Benchmark Setup

| Item | Configuration |
|---|---|
| Benchmark | NAS-Bench-201 |
| Benchmark file | `data/NAS-Bench-201-v1_1-096897.pth` |
| File size | Approximately 5003.2 MB |
| API package | `nas-bench-201` |
| API version | 2.1 |
| Training budget | `hp="12"` |
| Validation metric | `x-valid` |
| CIFAR-10 dataset key | `cifar10-valid` |
| CIFAR-100 dataset key | `cifar100` |
| ImageNet16-120 dataset key | `ImageNet16-120` |

The benchmark file was successfully loaded using the NAS-Bench-201 API.

## 3. Architecture Representation and Lookup

NAS-Bench-201 represents each architecture using six operation codes.

| Code | Operation |
|---:|---|
| 0 | None |
| 1 | Skip connection |
| 2 | 1x1 convolution |
| 3 | 3x3 convolution |
| 4 | Average pooling |

Each of the six positions can take one of five operation codes, giving:

```python
5 ** 6 = 15,625
```

A sample architecture was used to verify benchmark lookup across the three datasets.

**Architecture encoding:**

```python
(3, 2, 1, 3, 4, 3)
```

| Identifier | Index |
|---|---:|
| Project architecture index | 10848 |
| NAS-Bench-201 API index | 14958 |

**Benchmark architecture string:**

```text
|nor_conv_3x3~0|+|nor_conv_1x1~0|skip_connect~1|+|nor_conv_3x3~0|avg_pool_3x3~1|nor_conv_3x3~2|
```

The project index and benchmark API index use different indexing systems. The API successfully resolved the architecture and returned its benchmark results.

## 4. Validation Accuracy and Trial Averaging

The benchmark API was queried using `hp="12"` and the `x-valid` metric. Individual trial results were compared with the API average obtained using `is_random=False`.

| Dataset | Benchmark key | HP | Trial seeds | Individual validation accuracy | API average | Calculated mean | Difference |
|---|---|---:|---|---|---:|---:|---:|
| CIFAR-10 | `cifar10-valid` | 12 | 111, 777 | 71.0600, 72.1960 | 71.6280 | 71.6280 | 0.0000 |
| CIFAR-100 | `cifar100` | 12 | 111 | 43.4800 | 43.4800 | 43.4800 | 0.0000 |
| ImageNet16-120 | `ImageNet16-120` | 12 | 111 | 22.0667 | 22.0667 | 22.0667 | 0.0000 |

The API average matched the calculated mean for all three datasets.

CIFAR-10 had two available trials for the tested architecture. CIFAR-100 and ImageNet16-120 each had one available trial.

This verifies trial averaging for the tested architecture. The number of available trials may vary across architectures.

## 5. FLOPs Retrieval

FLOPs were successfully retrieved for the tested architecture across all three datasets.

| Dataset | FLOPs (Millions) |
|---|---:|
| CIFAR-10 | 117.8835 |
| CIFAR-100 | 117.8894 |
| ImageNet16-120 | 29.4785 |

## 6. Zero-Cost Proxy Verification

### 6.1 Proxy Data File

The zero-cost proxy data file is available at:

`data/zc_scores/zc_nasbench201.json`

File size: approximately 44.3 MB.

The file contains the following datasets:

- `cifar10`
- `cifar100`
- `ImageNet16-120`
- `ninapro`
- `svhn`
- `scifar100`

The first three datasets are required for this project.

### 6.2 Available Proxy Measures

The proxy file contains the following fields:

- `epe_nas`
- `fisher`
- `flops`
- `grad_norm`
- `grasp`
- `jacov`
- `l2_norm`
- `nwot`
- `params`
- `plain`
- `snip`
- `synflow`
- `zen`
- `val_accuracy`

### 6.3 Architecture Coverage

The proxy data contains 15,625 architecture entries for each required dataset.

| Dataset | Architectures | Required proxies present | NASWOT finite | SynFlow finite |
|---|---:|---|---|---|
| CIFAR-10 | 15,625 | Yes | Yes | Yes |
| CIFAR-100 | 15,625 | Yes | Yes | Yes |
| ImageNet16-120 | 15,625 | Yes | Yes | Yes |

The architecture keys use six-number tuples corresponding to the NAS-Bench-201 architecture representation. A one-to-one mapping across all 15,625 architectures was verified.

### 6.4 Proxy Loader Verification

The proxy loader successfully returned NASWOT and SynFlow scores for all three required datasets.

| Dataset | Proxy | Scores loaded | All scores finite |
|---|---|---:|---|
| CIFAR-10 | NASWOT | 15,625 | Yes |
| CIFAR-10 | SynFlow | 15,625 | Yes |
| CIFAR-100 | NASWOT | 15,625 | Yes |
| CIFAR-100 | SynFlow | 15,625 | Yes |
| ImageNet16-120 | NASWOT | 15,625 | Yes |
| ImageNet16-120 | SynFlow | 15,625 | Yes |

### 6.5 Dataset Naming and Proxy Fallback

The proxy file uses the dataset name `cifar10`, while the benchmark validation dataset is named `cifar10-valid`. This mapping must be handled explicitly in the experiment configuration.

The current loader uses complete finite NASWOT scores when available. If NASWOT is missing or incomplete, it uses SynFlow only when SynFlow has complete finite coverage for the dataset; it never mixes proxy fields. The selected proxy is recorded in the run configuration. This describes loader behavior; it does not establish that the proxy JSON file is present in every checkout.

## 7. Search Objectives and Test Accuracy

The search process uses validation accuracy and FLOPs as its two minimization objectives.

```python
f1 = 1 - validation_accuracy
f2 = FLOPs
```

Validation accuracy is used during architecture search. Test accuracy must not be used to guide architecture selection, calculate search fitness, or update the Pareto front during optimization.

Test accuracy is intended to be retrieved separately after the search process. A separate direct test-accuracy lookup has not yet been verified.

## 8. Verification Summary

| Requirement | Result |
|---|---|
| Benchmark file loading | Verified |
| Benchmark API availability | Verified |
| CIFAR-10 lookup | Verified for one architecture |
| CIFAR-100 lookup | Verified for one architecture |
| ImageNet16-120 lookup | Verified for one architecture |
| `hp="12"` | Verified |
| Validation accuracy retrieval | Verified |
| Trial averaging | Verified for tested architecture |
| FLOPs retrieval | Verified for tested architecture |
| Proxy file availability | Verified |
| Proxy dataset coverage | Verified |
| Proxy architecture coverage | Verified |
| NASWOT availability | Verified |
| SynFlow availability | Verified |
| Separate test-accuracy retrieval | Not verified |

## 9. Conclusion

The NAS-Bench-201 benchmark successfully returned validation accuracy and FLOPs for the tested architecture across CIFAR-10, CIFAR-100, and ImageNet16-120 using `hp="12"`. The API averages matched the calculated means of the available trials.

The zero-cost proxy data contains 15,625 architecture entries for each required dataset. NASWOT and SynFlow scores were successfully loaded, and all retrieved scores were finite.

The benchmark and proxy checks support their use in the three-dataset architecture search experiments.

Separate post-search test-accuracy retrieval remains to be verified. Test accuracy remains separate from the validation-based optimization process.
