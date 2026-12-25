# Deb's Constrained Dominance Principle

## Purpose

Deb's Constrained Dominance Principle (CDP) lets a multi-objective optimizer
compare candidates while respecting a constraint. In the A3 formulation
documented here, validation error and FLOPs are the two minimized objectives.
Latency is handled as a constraint, not as a third objective. CDP prioritizes
candidates that violate the latency limit less, and gives feasible candidates
priority over infeasible ones.

The selection functions receive objective vectors and violation values. They do
not measure latency, calculate the latency limit, or load NAS-Bench-201 data.
This documents the A3 selection interface and does not add a latency evaluator
or a latency limit to the existing experiment protocol.

## Constraint violation and feasibility

For candidate `a`, the violation supplied to the selection functions is

\[
v(a) = \max\left(0,\,\operatorname{Latency}(a)-L_{\max}\right).
\]

A candidate is feasible when `v(a) = 0`; it is infeasible when `v(a) > 0`.
Among infeasible candidates, a smaller positive value means a smaller
constraint violation. The implementation accepts these precomputed values and
validates that each is finite and non-negative. It does not calculate them from
latency measurements.

## Constrained dominance

For minimization objectives, the implemented relation is

\[
a \prec_{\mathrm{CDP}} b
\quad\Longleftrightarrow\quad
v(a) < v(b)
\;\lor\;
\left(v(a)=v(b)=0 \;\land\; a\prec_{\mathrm{P}}b\right),
\]

where ordinary Pareto dominance means that `a` is no worse than `b` in every
objective and strictly better in at least one.

This gives the following behavior:

1. A feasible candidate dominates every infeasible candidate.
2. Between candidates with positive violations, the one with lower violation
   dominates the one with higher violation.
3. Between feasible candidates, ordinary Pareto dominance applies.
4. Candidates with the same positive violation do not dominate one another,
   regardless of their objective values.
5. Identical objective vectors do not Pareto-dominate one another because
   neither is strictly better. A tie in one objective is allowed: a feasible
   candidate can still dominate if it is no worse in the other objective and
   strictly better there.

There is no tolerance or penalty weight in the comparison. If there is no
active latency cap, the caller supplies zero violations for every candidate;
CDP then reduces to ordinary Pareto dominance.

The public comparison function is:

```python
constrained_dominates(
    objectives_a: Sequence[float] | np.ndarray,
    violation_a: float,
    objectives_b: Sequence[float] | np.ndarray,
    violation_b: float,
) -> bool
```

Each objective vector must be a non-empty, finite, one-dimensional numeric
sequence, and both vectors must have the same length. Each violation must be a
finite, non-negative number. The function returns whether `a` CDP-dominates
`b`.

## Constrained non-dominated sorting

`constrained_non_dominated_sort` compares every candidate pair using CDP,
collects the candidates that each row dominates, and assigns candidates to
fronts in order. Front 0 contains candidates with no CDP dominator; the next
front contains candidates that become non-dominated after the previous front
is removed. Ranks are zero-based and match the front number.

```python
constrained_non_dominated_sort(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    violations: Sequence[float] | np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]
```

`objectives` has shape `(N, M)`, where `M >= 1`, and `violations` has one
value per row. The function returns fronts as `int64` arrays of original row
indices, followed by an `int64` rank array aligned with the input rows. Empty
input with shape `(0, M)` returns an empty front list and empty rank array.
Mismatched lengths, invalid dimensions, non-finite values, and negative
violations raise `ValueError`. No candidate is discarded. When all violations
are zero, the fronts match ordinary Pareto sorting.

`constrained_rank_and_crowding(objectives, violations)` is a convenience
function for callers that need row-aligned ranks and crowding values but do not
need the front index lists. It reuses constrained sorting and the per-front
crowding calculation; it does not implement a separate ranking rule.

```python
constrained_rank_and_crowding(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    violations: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]
```

It returns `(ranks, crowding)`: zero-based `int64` ranks followed by floating
point crowding distances, both aligned with the original rows. It has the same
input validation and empty-population behavior as the constrained sorter and
crowding function.

## Crowding distance

Crowding distance is calculated separately within each front using that
front's objective values. For each objective, candidates are sorted by value
with original row index as a deterministic tie-break. If the objective range
is nonzero, every candidate sharing its minimum or maximum receives infinite
distance. Other candidates receive the normalized gap between their adjacent
neighbors. Contributions are added across objectives.

An objective with zero range is skipped. A one-candidate front therefore has
distance zero. In a two-candidate front, both candidates receive infinite
distance for each nonzero-range objective; zero-range objectives add nothing.
Identical objective vectors in a front with zero range on every objective all
receive zero distance.

```python
crowding_distance_by_front(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    fronts: Iterable[Sequence[int] | np.ndarray],
) -> np.ndarray
```

The returned float array is aligned to the full population's original row
indices. The supplied fronts must cover every row exactly once. Objective
values must be finite, front indices must be in range and unique, and each
front must be one-dimensional; invalid input raises `ValueError`.

## Crowded comparison and binary tournament

Candidates are compared by rank first, then by crowding distance. Lower rank is
preferred; at equal rank, higher crowding distance is preferred. If both values
are equal, the candidates are tied.

```python
crowded_compare(rank_a: int, crowding_a: float, rank_b: int, crowding_b: float) -> int
```

The result is `-1` when `a` is preferred, `1` when `b` is preferred, and `0`
for a tie. Ranks must be non-negative integers. Crowding values must be
non-negative and may be positive infinity; NaN is invalid.

```python
constrained_tournament_select(
    pair: Sequence[int] | np.ndarray,
    ranks: Sequence[int] | np.ndarray,
    crowding: Sequence[float] | np.ndarray,
    rng: np.random.Generator,
) -> int
```

`pair` contains exactly two candidate row indices. The function returns the
winning row index; it does not sample the pair. A lower rank wins, then higher
crowding wins, and an exact tie is broken with `rng.integers(2)`. If both pair
entries identify the same candidate, that candidate wins without an RNG draw.
The supplied generator is the only source of randomness; global random state
is not used. Indices must be integers within the ranks/crowding arrays, the
arrays must be one-dimensional and the same length, and `rng` must be a
`numpy.random.Generator`.

`constrained_tournament_select_many(ranks, crowding, n, rng)` is the batch
interface used by the Phase 3 NSGA-II loop. It validates the arrays and count,
then performs `n` independent tournaments. Every tournament samples two
distinct row indices with `rng.choice(len(ranks), size=2, replace=False)` and
passes that pair to `constrained_tournament_select`. Winners can recur in later
tournaments. The supplied generator is used for pair sampling and, only when
needed, the existing exact-tie draw. The function returns an `int64` array of
length `n`; populations smaller than two are invalid, including when `n` is
zero.

```python
constrained_tournament_select_many(
    ranks: Sequence[int] | np.ndarray,
    crowding: Sequence[float] | np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray
```

## Three-candidate example

The following objective values are illustrative. Both objectives are
minimized.

| Candidate | Validation error (`f1`) | FLOPs (`f2`) | Violation | Status |
|---|---:|---:|---:|---|
| A | 0.10 | 100 | 0 | Feasible |
| B | 0.08 | 120 | 0 | Feasible |
| C | 0.15 | 150 | 0.02 | Infeasible |

Candidates A and B are both feasible. A has lower FLOPs than B, but B has lower
validation error. A is worse on `f1`, while B is worse on `f2`, so neither is
no worse on both objectives. They are mutually non-dominating under ordinary
Pareto dominance.

Both A and B have violation 0, which is less than C's violation 0.02. Thus,
both CDP-dominate C regardless of C's objective values. The fronts and ranks
are therefore:

| Candidate | Front | Rank | Reason |
|---|---:|---:|---|
| A | 0 | 0 | Feasible; not dominated by B |
| B | 0 | 0 | Feasible; not dominated by A |
| C | 1 | 1 | Dominated by feasible A and B |

Crowding is then calculated independently in each front. Front 0 contains A
and B. For `f1`, the range is `0.10 - 0.08 = 0.02`: B is at the minimum and A
at the maximum. For `f2`, the range is `120 - 100 = 20`: A is at the minimum
and B at the maximum. Both candidates are boundary candidates, so each
receives infinite crowding distance. Front 1 contains only C; each objective
has zero range within this singleton front, so C's crowding distance is 0.
The population-aligned distances are `[inf, inf, 0]`.

## Implementation and integration boundary

These functions are exported from `src.selection` and depend on NumPy, not on
the benchmark API. The Phase 3 NSGA-II loop supplies objective rows and
precomputed latency violations to constrained environmental selection, and
uses the batch tournament helper with its selection generator. The search
loop's latency callback and cap remain caller-supplied; these utilities do not
provide latency measurements or choose an `Lmax`.

Another population-based algorithm can reuse the API by keeping its objective
rows and violation values aligned, calling `constrained_non_dominated_sort`
or `constrained_rank_and_crowding`, using per-front crowding for diversity,
and passing ranks/crowding to `constrained_tournament_select_many` when it uses
binary tournaments. A future MOACO or MOPSO caller must define its own mapping
from algorithm state to these population rows and must supply violations; no
MOACO/MOPSO implementation or integration is present in this repository.
