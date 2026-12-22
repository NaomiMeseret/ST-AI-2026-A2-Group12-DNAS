# Latency API Smoke Test Record

## Purpose

Verify that the Phase 3 latency lookup retrieves a real architecture latency from the NAS-Bench-201 benchmark API.

## Environment

- Python: 3.12.10
- PyTorch: 2.5.1+cpu
- Device: CPU
- Dataset: CIFAR-10 (`cifar10-valid`)
- Benchmark: `NAS-Bench-201-v1_1-096897.pth`
- Benchmark location: `../Desktop/NAS-Bench-201-v1_1-096897.pth`
- Benchmark SHA-256: `2317a7dc911654322f4f932730a821cf38ecc5b5f1adde0aff26ff6b3f736666`

## Test command

```bash
python -c "from nas_201_api import NASBench201API; from experiments.run_nsga2 import make_latency_fn; api=NASBench201API('../Desktop/NAS-Bench-201-v1_1-096897.pth', verbose=False); fn=make_latency_fn(api,'cifar10'); print('Real CIFAR-10 latency:',fn((0,0,0,0,0,0)))"
```

## Result

```text
Real CIFAR-10 latency: 0.010904212792714437
```

## Outcome

**PASS** — The real benchmark loaded successfully, the architecture lookup completed, and the API returned a finite, non-negative latency value.

The benchmark file is stored outside the repository and is not included in this record or committed to Git.