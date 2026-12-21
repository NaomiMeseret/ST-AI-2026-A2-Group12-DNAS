# Latency-Constrained NSGA-II Experiment Manifest

## 1. Experiment identification

- **Experiment:** NSGA-II with latency constraint (CDP)
- **Method:** `nsga2_latency_cdp`
- **Dataset:** CIFAR-10 (`cifar10-valid`)
- **Variant:** Main
- **Seeds:** 0–29 (30 seeds)
- **Configuration:** `configs/revision/cifar10/nsga2_latency.json`

## 2. Benchmark

- **Benchmark:** NAS-Bench-201
- **File:** `NAS-Bench-201-v1_1-096897.pth`
- **Local path:** `../Desktop/NAS-Bench-201-v1_1-096897.pth`
- **SHA-256:** `2317a7dc911654322f4f932730a821cf38ecc5b5f1adde0aff26ff6b3f736666`

The benchmark file is stored outside the repository.

## 3. Experiment settings

- **Latency constraint enabled:** Yes
- **Latency cap:** `0.0157963320`
- **Population size (mu):** 40
- **Offspring size (lambda):** 40
- **Maximum generations:** 24
- **Maximum unique architectures:** 1000
- **Maximum proposals:** 10000
- **Crossover probability:** 0.9
- **Mutation probability:** 1/6
- **Mutation enabled:** Yes
- **Repair enabled:** Yes
- **Cache enabled:** Yes

## 4. Execution command

```bash
python -m experiments.run_nsga2 --config configs/revision/cifar10/nsga2_latency.json --benchmark "../Desktop/NAS-Bench-201-v1_1-096897.pth"
```

## 5. Software and execution environment

- **Python:** 3.12.10
- **PyTorch:** 2.5.1+cpu
- **Execution device:** CPU
- **Operating system:** Windows 11 Pro, 64-bit
- **CPU:** Intel Core Ultra 9 185H
- **RAM:** 31.45 GB

## 6. Code version and working-tree status

- **Branch:** `mahi/phase3-prep`
- **Commit:** `2f43803181a33542a05128beccc0eb393612a7fa`
- **Tested commit reported by runner:** `4365f40585d050aba97e61eb61e2f9c7cae6fa8a`
- **Working tree:** Not clean during execution; the runner reported uncommitted changes.

The run should therefore be treated as recorded experimental evidence, not as a claim that it was executed from a clean, tagged commit.

## 7. Output location and verification

- **Output directory:** `results/raw/cifar10/nsga2_latency_cdp/`
- **Main seed logs:** 30
- **Evaluation sidecars:** 30
- **Missing seed output pairs:** 0
- **JSONL validation:** All 60 files parsed successfully, with no invalid JSON lines.

Seed 00 produced its output files before the runner encountered a summary-printing error. On the subsequent execution, the runner detected the existing seed 00 files and skipped that seed while completing seeds 01–29.

## 8. Latency API smoke test

The real NAS-Bench-201 API lookup was tested successfully for CIFAR-10.

- **Architecture encoding:** `(0, 0, 0, 0, 0, 0)`
- **Returned latency:** `0.010904212792714437` seconds
- **Outcome:** PASS

See `docs/latency_smoke_test.md` for the smoke-test record.

## 9. Experiment outcome

The 30 seed output pairs are present and their JSONL contents are valid.

This manifest records the experiment configuration, benchmark identity, execution details, and output verification. It does not claim that the experiment has been independently reproduced.
