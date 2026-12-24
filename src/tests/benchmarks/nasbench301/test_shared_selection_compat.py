"""NB301 objectives through the SHARED NSGA-II selection (src/selection, 2 objectives).

Skipped if src.selection is not importable (it is in the team repo). Uses a fake surrogate.
`genotype_aware=True` is NOT used: environmental_selection checks X.shape == (N, 6) and
codes 0..4, which is NAS-Bench-201 specific (see docs/nasbench301_setup.md).
"""
import numpy as np
import pytest

sel = pytest.importorskip("src.selection")

from src.benchmarks.nasbench301 import (  # noqa: E402
    NB301Evaluator, crossover, initial_population, is_valid, mutate,
)
from .fakes import FakeSurrogate  # noqa: E402


def run(seed, budget=200, mu=20):
    rng_init, rng_var, rng_sel = (np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[i]) for i in range(3))
    ev = NB301Evaluator(FakeSurrogate())
    pop = initial_population(rng_init, mu)
    F = np.array([ev.evaluate(x) for x in pop])
    proposals = mu
    while ev.n_unique() < budget and proposals < 20000:
        rank, crowd = sel.rank_and_crowding(F)
        idx = sel.tournament_select(rank, crowd, mu, rng_sel)
        kids = []
        for i in range(0, mu, 2):
            c1, c2 = crossover(pop[idx[i]], pop[idx[i + 1]], rng_var, pc=0.9)
            kids += [mutate(c1, rng_var), mutate(c2, rng_var)]
        new_x, new_f = [], []
        for k in kids:
            proposals += 1
            assert is_valid(k)
            if ev.is_cached(k) or ev.n_unique() >= budget:
                continue
            new_x.append(k)
            new_f.append(ev.evaluate(k))
        if new_x:
            X = np.vstack([pop, np.array(new_x)])
            Fa = np.vstack([F, np.array(new_f)])
            keep = sel.environmental_selection(Fa, mu)
            pop, F = X[keep], Fa[keep]
    return ev, pop, F, proposals


def test_nsga2_loop_runs_and_accounting_holds():
    ev, pop, F, proposals = run(0)
    assert ev.n_unique() == 200 == ev.n_calls()
    assert pop.shape == (20, 32) and F.shape == (20, 2) and np.isfinite(F).all()
    assert all(is_valid(x) for x in pop)


def test_front_does_not_get_worse():
    _, _, F0, _ = run(1, budget=40)
    _, _, F1, _ = run(1, budget=400)
    # NSGA-II is elitist and both runs share the initial population (same seed), so the best
    # value of each objective can only improve with more budget
    assert F1[:, 0].min() <= F0[:, 0].min() + 1e-12 and F1[:, 1].min() <= F0[:, 1].min() + 1e-12


def test_same_seed_reproducible():
    _, p1, F1, _ = run(2, budget=100)
    _, p2, F2, _ = run(2, budget=100)
    assert (p1 == p2).all() and (F1 == F2).all()
