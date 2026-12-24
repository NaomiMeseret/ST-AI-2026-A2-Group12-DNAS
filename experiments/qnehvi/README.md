# qNEHVI experiment runner

Use `./.venv/bin/python -m experiments.qnehvi.run --help` for the verified CLI. Configurations live under `configs/qnehvi/`; mock runs require `run_mock` and write under a distinct `mock/` folder. Real runs create timestamped benchmark-specific folders with per-seed checkpoints and result JSON.

The initial observation export command is `python -m experiments.qnehvi.prepare_initial`. It copies matching seed-aligned observations from completed NAS-Bench-101 or NAS-Bench-201 NSGA-II logs without benchmark reevaluation. The shared adapter contract is under `src/algorithms/qnehvi/adapters/`.

See [docs/qnehvi.md](../../docs/qnehvi.md) for objective transforms, resource limitations, benchmark status, and copyable commands. EvoXBench is mock-contract only until the official adapter, data, objective mapping, and reference bounds are verified.
