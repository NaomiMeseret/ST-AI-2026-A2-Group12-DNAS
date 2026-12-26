# MOPSO Component Implementation Note

## 1. Overview

This note describes a standalone discrete MOPSO operator for the six-edge
NAS-Bench-201 encoding. It proposes new categorical architectures using a
particle's personal best and a leader sampled from the current CDP rank-1 set.
The component is independent of the real benchmark and does not evaluate
architectures.

**Design provenance:** this is the approved minimal categorical-logit
implementation design. It is not an equation recovered from the original
project-formulation Section 2.5, which was not present in the inspected
repository. The coefficients and velocity limit are required inputs and have
no defaults. This note does not assign experiment values to them.

The component does not yet run inside the main search loop. The loop remains
responsible for shared proposal processing, repair, duplicate handling,
evaluation, budget accounting, and passing selected row indices back to aligned
particle state. Joint integration with MOACO is Step 13 and is not claimed here.

## 2. Particle representation

An architecture position is the existing six-code tuple, in the project's
edge order. Codes are `0` none, `1` skip connection, `2` 1x1 convolution,
`3` 3x3 convolution, and `4` average pooling.

Each `Particle` stores:

- `particle_id`: stable identity for aligning state through candidate selection.
- `position`: current six-code architecture.
- `velocity`: a finite float matrix of shape `(6, 5)`; row `e` contains the
  five operation logits for edge `e`.
- `personal_best_position`, `personal_best_objectives`, and
  `personal_best_violation`: the incumbent evaluated personal best.

Example: a position `(0, 1, 2, 3, 4, 0)` is paired with a `6 x 5` velocity
matrix. The code does not store separate objective arrays for the current
population; objective and violation rows are passed alongside particles and
must remain in the same order.

`initialize_particle` uses zero velocity unless the caller supplies an initial
matrix. Supplied initial velocities are clipped to the caller's explicit
`velocity_limit`. The initial evaluated position becomes the personal best.
Particle velocity arrays are copied and read-only, so updates return new state
instead of mutating the input particle.

## 3. Velocity update

Let `x[e]` be the current operation on edge `e`, `p[e]` the personal-best
operation, and `g[e]` the selected leader operation. Let `onehot(q)` map one
operation code to a five-element one-hot row. The implemented update is:

```text
V[e, :] <- clip(
    w * V[e, :]
    + c1 * r1[e] * (onehot(p[e]) - onehot(x[e]))
    + c2 * r2[e] * (onehot(g[e]) - onehot(x[e])),
    -Vmax,
    Vmax,
)
```

`w` is `inertia`; `c1` is `cognitive`; `c2` is `social`; `r1[e]` and `r2[e]`
are independent uniform draws from the supplied `numpy.random.Generator`, one
per edge and attraction term; and `Vmax` is `velocity_limit`. Each random
coefficient is broadcast over the five operation logits for that edge. The
implementation clips every velocity entry after the update. No global random
state is used.

All four parameters are required by `MOPSOParameters` or by the relevant
keyword-only functions. Validation requires finite, non-negative coefficients
and a finite positive velocity limit. No coefficient values are selected by
this component.

## 4. Discrete sampling

For each edge, the clipped logits are transformed with a numerically stable
softmax:

```text
P(operation k at edge e) = exp(V[e,k] - max_j V[e,j])
                            / sum_j exp(V[e,j] - max_j V[e,j])
```

The supplied RNG samples exactly one code from `0..4` for each of the six
rows. Subtracting the row maximum prevents overflow; velocity clipping limits
the score range; and equal or all-zero logits produce a uniform distribution.
The resulting tuple is validated using the existing architecture
representation.

### Hand-calculated one-edge example

Use current operation 0, personal-best operation 1, leader operation 2,
zero initial velocity, `c1 = 2`, `c2 = 1`, `w = 0.5`, and `Vmax = 1.5`.
For the first edge, the seeded test's coefficients are `r1 = 0.84507479` and
`r2 = 0.42816450`. The raw scores are `[-2.11831408, 1.69014958,
0.42816450, 0, 0]`; after clipping they are `[-1.5, 1.5, 0.42816450, 0, 0]`.
Their softmax probabilities are approximately `[0.02708134, 0.54394331,
0.18623504, 0.12137016, 0.12137016]`. The test independently calculates the
velocity and replays the categorical draws from a reference generator.

## 5. Leader selection

`select_leader` and `move_population` call the existing
`constrained_non_dominated_sort`. They select only indices in its first front,
then choose uniformly using the supplied RNG. Thus feasible candidates take
the existing CDP precedence; if no candidate is feasible, the least-violating
CDP front supplies leaders. Equal positive violations remain mutually
non-dominating according to the shared CDP function. MOPSO does not implement a
second dominance rule.

## 6. Personal-best updating

`update_personal_best` calls the existing `constrained_dominates` in the
new-to-incumbent direction. It replaces the incumbent only if the newly
evaluated position CDP-dominates the personal best. A dominated candidate,
mutually non-dominating candidate, equal-positive-violation candidate, or
candidate with identical objectives and violation leaves the incumbent pbest
unchanged. This policy is deterministic and uses no random draw. The current
position is updated to the evaluated position supplied by the caller, which
may be the repaired architecture. Its existing velocity and particle identity
are retained.

## 7. Repair and duplicate handling

MOPSO only proposes architecture tuples. The future shared search adapter must
send each candidate through `src.proposal.process_proposal`, which performs
validity, connectivity checking, the existing repair, duplicate/cache handling,
and evaluation in the established order. It must use the existing
`ClassBudgetWrapper` and canonical hashing when configured. This module does
not call the evaluator, repair an architecture, hash a candidate, maintain an
archive, or account for a budget. Latency violations remain separate from
connectivity repair and are supplied by the shared caller.

After a proposal is repaired and evaluated, the caller can use
`update_personal_best` with the resulting architecture, objectives, and
violation. This keeps the moved velocity and identity with the accepted
position without introducing an MOPSO-specific repair path.

## 8. Particle-state preservation

The shared environmental selector returns original row indices. MOPSO's
`select_survivors` applies those indices to the aligned particle sequence and
returns the survivor records, indices, ranks, and crowding values. It does not
reconstruct state by architecture equality, so velocity, personal best, and
particle ID remain attached to the same row. A later loop integration must
align the concatenated parent/offspring particle records with the
concatenated objective and violation rows before calling this helper.

When an evaluated moved position was repaired, the caller first updates the
particle state using that repaired position; survivor selection then carries
the same state forward. A non-surviving particle's state is omitted from the
returned survivor list.

## 9. Component API

All functions are in `src/operators/mopso.py` and require explicit generators
for stochastic work.

| Function | Inputs | Outputs | Purpose |
|---|---|---|---|
| `MOPSOParameters` | Required `inertia`, `cognitive`, `social`, `velocity_limit` | Validated immutable parameter record | Carries caller-approved coefficients; no defaults |
| `Particle` | ID, position, `(6,5)` velocity, pbest position/objectives/violation | Immutable particle state with copied read-only velocity | Keeps state aligned |
| `initialize_particle` | Evaluated position/objectives/violation, ID, velocity limit, optional velocity | `Particle` | Initializes pbest from current evaluated position |
| `clip_velocity` | Finite `(6,5)` velocity and positive limit | Clipped copy | Enforces the configured logit bound |
| `operation_probabilities` | Velocity and limit | `(6,5)` probability matrix | Applies row-wise stable softmax |
| `sample_position` | Velocity, limit, supplied RNG | Six-code `Arch` tuple | Samples one operation per edge |
| `update_velocity` | Position, pbest, leader, velocity, explicit coefficients/limit, RNG | Updated `(6,5)` array | Applies categorical one-hot attraction |
| `select_leader` | Objectives, violations, RNG | Original row index | Uniformly samples the CDP rank-1 set |
| `move_particle` | Particle, leader, explicit coefficients/limit, RNG | New `Particle` | Updates one position and its velocity |
| `move_population` | Aligned particles/objectives/violations, coefficients/limit, RNG | Moved particles and leader row indices | Moves particles in input order |
| `update_personal_best` | Particle and evaluated (possibly repaired) position/objectives/violation | New `Particle` | Updates pbest by shared CDP comparison |
| `select_survivors` | Aligned particles/objectives/violations and `mu` | Survivor particles, row indices, ranks, crowding | Preserves state through constrained environmental selection |

Positions must pass the existing six-integer encoding validation. Velocities
must be finite and exactly `(6,5)`. Objective pairs must contain two finite
values; violations must be finite and non-negative. Population arrays and
particle records must be aligned. Empty leader or movement populations are
rejected. `rng` must be a `numpy.random.Generator` wherever randomness is
needed.

## 10. Interaction with NSGA-II and shared infrastructure

The Phase 3 search uses the shared proposal-source interface in
`src/proposal_components.py`. It emits one `ComponentProposal` per component
slot. The search sends each architecture to `process_proposal`; the component
interface performs no validation, repair, duplicate check, evaluation, archive
update, or budget accounting. Full uses no component source. Full+MOACO,
Full+MOPSO, and RandInject are separate modes.

| Stage | NSGA-II-Repair | MOPSO | Shared infrastructure |
|---|---|---|---|
| Initialization | Creates and evaluates the current population | Wraps evaluated rows in particles with zero velocity and initial personal best | Search and evaluator initialize the population |
| Candidate generation | Tournament, crossover, and mutation | Moved particle proposals use a CDP rank-1 leader | A component source fills its assigned proposal slots |
| Repair | Existing proposal repair | No MOPSO-specific repair | `process_proposal` performs validity and connectivity repair |
| Duplicate handling | Existing hash/class path when configured | No MOPSO archive or hash | Existing proposal and class-budget wrapper paths |
| Evaluation | Existing evaluator | No MOPSO evaluator calls | `process_proposal` and evaluator enforce the budget |
| CDP selection | Existing constrained sorting when enabled | Reuses CDP leader and personal-best comparison functions | Existing CDP and environmental selection |
| Survivor replacement | Environmental selection | Same survivor indices select aligned particle records | Search applies indices to population, objectives, violations, and state |
| State preservation | Architecture rows stay aligned | Particle ID, velocity, and pbest stay with their row | `MOPSOProposalComponent.set_survivors` validates unique IDs |

Each component proposal receives a new row record. MOPSO source particles are
sampled uniformly with replacement from the current particle rows using the
supplied variation generator. An MOPSO child gets a new deterministic ID and a
copied velocity/personal-best state from its source;
the parent record is unchanged. After successful shared evaluation, the child
position is replaced with the accepted (possibly repaired) encoding and its
personal best changes only under the approved CDP rule. Rejected, invalid, or
duplicate proposals do not enter the survivor state. NSGA-II offspring accepted
in a MOPSO run receive a new particle record with zero velocity and their own
evaluated state as personal best.

## 11. Shared proposal hook

`ProposalComponent` defines `begin_generation`, `propose`, `after_evaluation`,
`state_for_nsga2`, and `set_survivors`. `ComponentProposal` carries an
architecture, source name, and optional per-row state. The current adapters are
`MOACOProposalComponent`, `MOPSOProposalComponent`, and
`RandInjectProposalComponent`.

```text
component.begin_generation(population, objectives, violations, count, rng,
                           cdp_enabled)
proposal = component.propose(population, objectives, violations, rng)
result = process_proposal(proposal.architecture, evaluator, ...)
if result is EVALUATED:
    metadata = component.after_evaluation(proposal, accepted_arch, F, violation)
    append accepted_arch, F, violation, metadata in the same row order
survivors = environmental_selection(combined F, combined violations)
component.set_survivors(metadata[survivors])
```

MOACO retains one global pheromone matrix. Its adapter updates pheromones from
the current best front once per generation and calls the existing ant
constructor per MOACO slot. RandInject samples six codes uniformly using the
supplied variation generator. MOPSO retains particle records and uses the
existing MOPSO/CDP functions. No global RNG is used.

For offspring size `lambda`, the component source receives
`floor(0.3 * lambda)` slots and NSGA-II receives the remainder. The source
allocation is fixed for the generation; rejected or duplicate component
proposals are not silently replaced by a different source. Full retains all
NSGA-II slots. `moaco_gamma` is required to equal `0.3` when MOACO is enabled.
MOPSO requires explicit `mopso_inertia`, `mopso_cognitive`, `mopso_social`, and
`mopso_velocity_limit` configuration values; there are no experiment defaults.
The three component flags are mutually exclusive.

## 12. Complexity and limitations

With six edges and five operations, clipping, softmax, velocity update, and
position sampling are `O(6*5)` per particle, constant for this search space.
`move_population` obtains the CDP first front once at `O(MN^2)` time and
`O(N^2)` worst-case sorting storage, then moves `N` particles. Survivor
selection reuses the existing constrained environmental selection and has its
existing sorting/crowding cost. Benchmark lookup time is outside these bounds.

Limitations:

- This remains the approved minimal categorical-logit design, not equations
  recovered from the original Section 2.5.
- MOPSO coefficient values and the velocity limit are deliberately not chosen
  here. MOPSO configuration must supply all four explicitly before a run.
- Unit and search-integration tests use mock evaluators. No real NAS-Bench-201
  run was performed.
- Real latency-constrained experiments remain unavailable until a latency
  provider, target device and units, and an approved latency cap are established.
- Shared proposal integration is tested in this repository, but real
  experimental results and the separately assigned protocol/report work remain
  outstanding.
