# Per-architecture latency export (HW-NAS-Bench, edge GPU, CIFAR-10)

`hw_latency_edgegpu_cifar10.csv` lists the edge-GPU latency of all 15,625 NAS-Bench-201 cells,
as used in the latency-constrained experiments.

| Column | Meaning |
|---|---|
| `index` | Project architecture index (0–15,624), as used in the run logs |
| `encoding` | Six edge-operation codes (0–4) in project order |
| `arch_str` | NAS-Bench-201 architecture string |
| `edgegpu_latency_ms` | HW-NAS-Bench v1.0 edge-GPU latency on CIFAR-10, in milliseconds |

- Source: HW-NAS-Bench v1.0 (`HW-NAS-Bench-v1_0.pickle`, MIT License, Li et al., 2021),
  SHA-256 `57f92c2d7b88814fa337d00f4597c8ca30d507c5a855c18d6fac57e5ad872700`
  (the same hash recorded as `latency_sha256` in `configs/constraint_comparison/*.json`).
- Rows are aligned by architecture string through `src/benchmark/hw_latency.py`, not by row position.
- The strict limit L_max is the 50th percentile of these values: 5.312052 ms.
- Values are benchmark-reported, not measured on our hardware.
