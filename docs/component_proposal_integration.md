# Phase 3 Component Proposal Integration

## Shared boundary

`src/proposal_components.py` defines `ProposalComponent` and
`ComponentProposal`. A component prepares its generation state, emits one
proposal per requested component slot, and carries per-proposal metadata. The
component adapters do not validate or evaluate candidates. In
`src/search.py`, every proposal is passed to the existing
`src.proposal.process_proposal` boundary, which applies architecture
validation, connectivity repair, duplicate handling, evaluation, and the
existing archive and budget rules.

For offspring size `lambda`, each enabled component receives
`floor(0.3 * lambda)` proposal slots. NSGA-II crossover and mutation receive
the remaining slots. The slot allocation is fixed before candidate handling;
an invalid, infeasible, or duplicate component proposal does not change the
allocation. Full uses only NSGA-II proposals. MOACO, MOPSO, and RandInject are
mutually exclusive component configurations.

## Component adapters

- **MOACO:** `MOACOProposalComponent` wraps the existing functions in
  `src/operators/moaco.py`. It updates the existing pheromone matrix from the
  current first front once per generation and uses `construct_ant` for the
  assigned slots. Existing MOACO configuration requires
  `moaco_gamma = 0.3`.
- **MOPSO:** `MOPSOProposalComponent` wraps the approved categorical-logit
  operators in `src/operators/mopso.py`. It chooses a source particle, selects
  a leader from the CDP rank-1 set, and creates a moved proposal with a new
  deterministic ID and copied velocity/personal-best state. Successful shared
  evaluation updates personal best under the existing CDP dominance rule.
  Source particles are drawn uniformly with replacement from the current
  particle rows using the supplied variation generator.
- **RandInject:** `RandInjectProposalComponent` generates six independent
  operation codes from `0..4` using the supplied RNG. It has no pheromone or
  particle state.

All component randomness uses the supplied `numpy.random.Generator` from the
existing variation stream. CDP violations remain separate from connectivity
repair. When CDP is disabled, the search supplies zero violation values;
MOPSO still uses the same CDP utilities for leader and personal-best
comparisons.

## MOPSO row-state alignment

The initial evaluated population is wrapped as particles with zero velocity
and its current position as personal best. A moved proposal gets a new ID and
a separately copied `Particle` record. Its parent remains unchanged. Once the
shared proposal pipeline accepts the repaired/evaluated encoding, the moved
record is updated with that accepted position and objective/violation data.
Rejected and duplicate proposals are not added to the candidate state rows.
Ordinary NSGA-II proposals accepted in a MOPSO run receive a fresh particle
record with zero velocity and their own result as personal best.

Environmental selection returns original row indices. `src/search.py` applies
those same indices to architectures, objectives, violations, and particle
records. `MOPSOProposalComponent.set_survivors` rejects missing state and
duplicate surviving IDs. Thus a parent and its moved child may both survive
without sharing an ID or mutable velocity array.

## Configuration

The four independent settings are:

| Configuration | `moaco_enabled` | `mopso_enabled` | `randinject_enabled` | Component share |
|---|---:|---:|---:|---:|
| Full | false | false | false | 0% |
| Full+MOACO | true | false | false | 30% |
| Full+MOPSO | false | true | false | 30% |
| RandInject | false | false | true | 30% |

The existing MOACO dataset configs already set `moaco_gamma` to `0.3`.
Matching RandInject configs are in `configs/randinject/`. MOPSO requires
explicit configuration values. The approved experiment values are inertia
`0.7`, cognitive `1.5`, social `1.5`, and velocity limit `4.0` for all three
datasets. Velocity logits are clipped to `[-4.0, 4.0]`.

## Experiment runners

Both `experiments.run_nsga2` and `experiments.run_method` forward the
component settings through `nsga2_run_config`. Component runs verify the
search header before accepting records, and existing component logs are checked
before being skipped. Unknown component fields and mislabeled configurations
are rejected. All supplied configurations are checked before `run_method` loads
the benchmark.

The matched Full configurations are in `configs/components/`. MOACO is in
`configs/moaco/`, MOPSO configurations are in `configs/mopso/`, and RandInject
is in `configs/randinject/`. The runners reject missing MOPSO values before
loading the benchmark.

The configurations use seeds 0–29, 40 parents and 40 offspring, a budget of
1,000 unique encodings, a 10,000-proposal safeguard, connectivity
repair and exact-encoding caching. The component configurations disable
canonical hashing and the class wrapper, matching the main encoding-budget
configuration. Initialization and standard mutation are shared. Each component
receives the first 12 proposal slots per generation. Rejected proposals are
replaced by additional NSGA-II proposals until the offspring population is full
or a stopping limit is reached. Historical class-budget configurations retain
their previous allocation behavior.
Search minimizes validation error and FLOPs at NAS-Bench-201 `hp="12"`.
Use the same dataset-specific exact front and normalization for all methods,
with the reference point in `analysis/metrics.py`.

Run from the repository root after reviewing the configuration files.
The mandatory statistical scope is CIFAR-10. The other two datasets are
available for the optional extension.

```bash
./.venv/bin/python -m experiments.run_method --config configs/components/*/nsga2_full.json --benchmark data/NAS-Bench-201-v1_1-096897.pth
./.venv/bin/python -m experiments.run_method --config configs/moaco/*/nsga2_moaco.json --benchmark data/NAS-Bench-201-v1_1-096897.pth
./.venv/bin/python -m experiments.run_method --config configs/randinject/*/nsga2_randinject.json --benchmark data/NAS-Bench-201-v1_1-096897.pth
```

Run MOPSO with the approved configurations.

```bash
./.venv/bin/python -m experiments.run_method --config configs/mopso/*/nsga2_mopso.json --benchmark data/NAS-Bench-201-v1_1-096897.pth
```

Each configuration writes `seed_NN.jsonl` and `seed_NN.evals.jsonl` beneath
its `output_dir`. MOACO and MOPSO use
`results/raw_encoding_components/<dataset>/nsga2_moaco/` and
`results/raw_encoding_components/<dataset>/nsga2_mopso/` respectively. Inspect the header's
`component` field and the generation's proposal counts to confirm activation.
Component runners refuse `--overwrite` and preserve partial or orphaned files.
Use a fresh output location if a previous run used different settings.
For the planned statistical families, map Full, MOACO, MOPSO and RandInject
to the names and scopes in `docs/statistical_plan.md` when processing scores.

## Verification and limits

`tests/test_component_integration.py` uses the mock `CountingEvaluator` to
exercise allocation, component selection, RNG reproducibility, budgets,
duplicate prevention through the class archive, and MOPSO state alignment.
`tests/test_moaco.py`, `tests/test_mopso.py`, and `tests/test_search_phase3.py`
cover the existing operator and search behavior. These tests do not verify
real benchmark lookup. No real benchmark or latency-constrained experiment was
run. A real latency provider, target device and units, and an agreed latency
cap have not been established.
