# NAS-Bench-201 Latency Verification

## 1. Overview

This document records the verification of latency data in the NAS-Bench-201 v1.1 benchmark for the Phase 3 constrained neural architecture search experiments.

The verification covers API availability, dataset coverage, latency units, stored trial counts, observed latency ranges, measurement provenance, and the selected Lmax constraint policy.

The purpose is to establish a reproducible latency source and fixed constraint thresholds before evaluating constrained search results.

## 2. Benchmark Setup

| Item | Configuration |
|---|---|
| Benchmark | NAS-Bench-201 v1.1 |
| Benchmark file | `data/NAS-Bench-201-v1_1-096897.pth` |
| API package | `nas-bench-201` |
| Training budget | `hp="12"` |
| Latency API | `get_latency(index, dataset, hp="12")` |
| Latency unit | Seconds |
| Documented default batch size | 256 |
| Total architectures | 15,625 |

The benchmark file was successfully loaded using the NAS-Bench-201 API. The API exposes `get_latency()` and `get_cost_info()`.

The `get_latency()` implementation retrieves the `latency` field from the stored compute-cost information. It does not calculate latency or average multiple trials itself.

The `get_cost_info()` method retrieves the architecture metadata for the specified index and training budget, then obtains the dataset-specific compute-cost information.

The project uses the `cifar10-valid` dataset key for CIFAR-10 latency queries.

## 3. Dataset Coverage

All 15,625 architectures were checked for each of the three project datasets.

| Dataset | Valid values | Missing values | Invalid values | API errors |
|---|---:|---:|---:|---:|
| CIFAR-10 (`cifar10-valid`) | 15,625 | 0 | 0 | 0 |
| CIFAR-100 (`cifar100`) | 15,625 | 0 | 0 | 0 |
| ImageNet16-120 | 15,625 | 0 | 0 | 0 |

A valid latency value was defined as a finite, positive numerical value.

All three datasets achieved complete coverage. No missing values, invalid values, or API errors were encountered.

## 4. Latency Statistics

The following descriptive statistics were calculated using all 15,625 architectures per dataset.

| Dataset | Minimum (seconds) | Mean (seconds) | Maximum (seconds) |
|---|---:|---:|---:|
| CIFAR-10 (`cifar10-valid`) | 0.0071449813 | 0.0159343935 | 0.0255790949 |
| CIFAR-100 (`cifar100`) | 0.0072027003 | 0.0150739074 | 0.0261409680 |
| ImageNet16-120 | 0.0058419704 | 0.0144646136 | 0.0282237768 |

The statistics confirm that all three datasets contain positive latency values and that their observed latency distributions differ.

The latency thresholds are therefore calculated independently for each dataset.

## 5. Stored Trial Verification

The stored latency trial counts were inspected for every architecture and dataset.

| Dataset | Architectures | Stored trials per architecture |
|---|---:|---:|
| CIFAR-10 (`cifar10-valid`) | 15,625 | 1 |
| CIFAR-100 (`cifar100`) | 15,625 | 1 |
| ImageNet16-120 | 15,625 | 1 |

Exactly one stored latency trial was found for each architecture in each dataset.

Consequently, the reported latency values are not averages across multiple stored latency trials.

The trial inspection also found seed 111 for architecture index 0 across all three datasets. This observation is specific to that inspected architecture and should not be generalized to all architectures.

## 6. API Spot Checks

Additional API checks were performed using architecture indices 0, 100, and 15624.

| Dataset | Index 0 (seconds) | Index 100 (seconds) | Index 15624 (seconds) |
|---|---:|---:|---:|
| CIFAR-10 (`cifar10-valid`) | 0.0139359759 | 0.0172396302 | 0.0195462202 |
| CIFAR-100 (`cifar100`) | 0.0131829182 | 0.0177085488 | 0.0193297554 |
| ImageNet16-120 | 0.0129765431 | 0.0163245757 | 0.0208792528 |

All spot checks returned finite, positive latency values in seconds.

These checks provide additional evidence that the API returns accessible dataset-specific latency information across the architecture index range.

## 7. Measurement Provenance and Latency-Source Decision

The NAS-Bench-201 API documentation identifies latency in seconds and documents a default batch size of 256.

The original NAS-Bench-201 paper describes latency measurements using an NVIDIA GeForce GTX 1080 Ti.

However, the exact measurement provenance of every latency value in the locally used NAS-Bench-201 v1.1 artifact has not been independently established. Therefore, this document does not claim that every stored value was definitively measured on that GPU.

The project team selected benchmark-reported NAS-Bench-201 v1.1 latency as the Phase 3 latency source.

The project does not require independent local hardware measurements for this experiment.

The implications of this decision are:

- Latency values are taken from the benchmark rather than measured on the local machine.
- The values represent benchmark-reported latency under the benchmark's measurement setup.
- They should not be interpreted as hardware-independent deployment guarantees.
- Local machine execution speed is not substituted for benchmark latency.
- The benchmark-reported values are used consistently for the constrained-search experiments.

**Latency-source decision: APPROVED by the project team.**

## 8. Lmax and Constraint-Level Decision

### 8.1 Lmax Selection Rule

The project adopts a percentile-based rule to determine the maximum allowed latency (`Lmax`).

Lmax is defined separately for each dataset, using all 15,625 benchmark latency values for that dataset.

Two constraint levels are defined:

| Constraint level | Percentile | Lmax definition |
|---|---:|---|
| Strict | 50th percentile | Median latency |
| Relaxed | 75th percentile | 75th-percentile latency |

An architecture is considered feasible when:

`latency <= Lmax`

An architecture whose latency exceeds the selected threshold is considered infeasible under that constraint level.

### 8.2 Rationale

The percentile-based rule provides a systematic way to define two constraint levels using the complete benchmark search space.

The strict constraint uses the median latency and provides a more restrictive threshold.

The relaxed constraint uses the 75th-percentile latency and allows a larger portion of the benchmark search space to satisfy the latency constraint.

Thresholds are calculated separately for each dataset because their latency distributions differ. This avoids assuming that one shared absolute latency threshold represents the same strictness across all datasets.

The thresholds are determined from the benchmark data before examining constrained search results. They must not be adjusted based on the performance or feasibility of architectures produced by the search experiments.

### 8.3 Numerical Threshold Calculation

The numerical thresholds were calculated using NumPy's linear percentile interpolation method (`method="linear"`).

The calculation uses all 15,625 architecture latency values for each dataset.

The calculation is equivalent to:

```python
lmax_strict = np.percentile(latencies, 50, method="linear")
lmax_relaxed = np.percentile(latencies, 75, method="linear")
```

The resulting thresholds are:

| Dataset | Strict Lmax (seconds) | Relaxed Lmax (seconds) |
|---|---:|---:|
| CIFAR-10 (`cifar10-valid`) | 0.0157963320 | 0.0178637567 |
| CIFAR-100 (`cifar100`) | 0.0150004449 | 0.0170443058 |
| ImageNet16-120 | 0.0143016100 | 0.0164684534 |

The strict threshold is the 50th percentile, while the relaxed threshold is the 75th percentile.

The thresholds must remain fixed throughout the corresponding experiments. They must not be recalculated or adjusted based on constrained-search results.

The use of `latency <= Lmax` means architectures with latency equal to the threshold are considered feasible.

Because of percentile interpolation and possible tied latency values, the actual feasible proportion may differ slightly from exactly 50% or 75%.

**Lmax rule decision: APPROVED by the project team.**

## 9. G0 Decision Record

### 9.1 Data Verification

**Status: PASS**

Evidence:

- Benchmark API initialization succeeded.
- All 15,625 architectures were accessible.
- All three project datasets had 15,625 valid latency values.
- No missing values, invalid values, or API errors were found.
- Each architecture had exactly one stored trial per dataset.
- Latency values were returned in seconds.
- API spot checks returned valid values for all three datasets.

### 9.2 Latency-Source Decision

**Status: APPROVED**

The project team selected NAS-Bench-201 v1.1 benchmark-reported latency as the Phase 3 latency source. Independent local hardware measurements are not required.

### 9.3 Lmax and Constraint-Level Decision

**Status: APPROVED**

The project adopted and calculated dataset-specific percentile thresholds:

- Strict constraint: 50th-percentile latency.
- Relaxed constraint: 75th-percentile latency.

All six numerical thresholds have been calculated and recorded in Section 8.3.

The thresholds are fixed before constrained search results are examined.

### 9.4 Constrained-Experiment Authorization

**Status: PENDING**

The latency data verification, latency-source decision, and numerical Lmax policy have passed.

However, constrained-experiment authorization remains pending until:

- The constrained implementation is completed.
- The required implementation tests and checks pass.
- The remaining project approvals are obtained.

K1 must remain on hold until these requirements are satisfied.

If benchmark-reported latency is subsequently rejected, or the constraint implementation cannot be validated, follow the Phase 3 fallback:

- Test the constraint-dominance principle using mock architectures and mock latency.
- Run the unconstrained experiments fully.
- Do not run the constrained K1 experiment.

### 9.5 Final G0 Outcome

Latency data availability is verified. The benchmark latency source and percentile-based Lmax policy have been selected and approved by the project team. All numerical thresholds have been calculated and recorded.

The constrained experiments are not yet authorized. Implementation validation and the remaining project approvals must be completed before K1 can proceed.

The verification was performed on Windows using Python 3.12.10, PyTorch 2.5.1+cpu, and the locally installed NAS-Bench-201 API. The machine did not have CUDA available. The latency values were retrieved from the benchmark file and were not measured on this machine.
