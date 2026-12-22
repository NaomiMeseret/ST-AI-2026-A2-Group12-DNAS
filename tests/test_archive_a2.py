"""A2 tests (a)-(e): mock evaluator, seeds 0-29. No benchmark file."""
import numpy as np
import pytest

from src.archive import (
    AllClassesEvaluated, BudgetExhausted, ClassBudgetWrapper, HashFlags, ProposalCapReached,
    initial_population_classes, mutate_active_edge, mutate_child, unseen_class_fallback,
)
from src.archive.operators import active_edges
from src.baselines import run_random_search, run_regularized_evolution
from src.baselines.common import class_budget_adapter
from src.hashing import canonical_hash, canonical_representative, class_count
from src.operators import crossover, mutate
from src.proposal import ProposalCounters, process_proposal
from src.representation import make_rngs, initial_population, repair_connectivity, from_index
from tests.fakes import CountingEvaluator

SEEDS = range(30)


def state(rng):
    return rng.bit_generator.state


# (a) flags off == Phase 2, same output and same draw count
@pytest.mark.parametrize("seed", SEEDS)
def test_a_flags_off_identical_to_phase2(seed):
    r1, r2 = make_rngs(seed), make_rngs(seed)
    p_old = initial_population(r1.init, 40)
    p_new = initial_population_classes(r2.init, 40, hash_dedup=False)
    assert np.array_equal(p_old, p_new) and state(r1.init) == state(r2.init)
    for row in p_old[:10]:
        x = tuple(int(v) for v in row)
        assert mutate(x, r1.variation) == mutate_child(x, r2.variation, hash_dedup=False)
    assert state(r1.variation) == state(r2.variation)
    a, b = tuple(p_old[0]), tuple(p_old[1])
    assert crossover(a, b, r1.variation) == crossover(a, b, r2.variation)
    for row in p_old:
        x = tuple(int(v) for v in row)
        assert repair_connectivity(x, r1.repair) == repair_connectivity(x, r2.repair)
    assert state(r1.repair) == state(r2.repair)
    flags = HashFlags()
    assert not flags.hash_dedup and not flags.class_wrapper


def test_flags_validation():
    with pytest.raises(ValueError):
        HashFlags(hash_dedup=True, class_wrapper=False)
    assert HashFlags(True, True).mode == "class" and HashFlags(False, True).mode == "encoding"
    with pytest.raises(ValueError):
        HashFlags(hash_dedup=1)


def test_hashing_consumes_no_randomness():
    rng = make_rngs(0).variation
    before = state(rng)
    for i in range(0, 15625, 97):
        canonical_hash(from_index(i)); active_edges(from_index(i))
    assert state(rng) == before


# (b) encoding mode charges exactly the Phase 2 unique-encoding count
@pytest.mark.parametrize("seed", SEEDS)
def test_b_encoding_mode_matches_phase2_count(seed):
    rng = make_rngs(seed).variation
    seq = [from_index(int(i)) for i in rng.integers(0, 15625, size=400)] * 1
    plain = CountingEvaluator()
    for x in seq:
        plain.evaluate(x)
    base = CountingEvaluator()
    w = ClassBudgetWrapper(base, 10_000, mode="encoding")
    for x in seq:
        w.request(x)
    assert w.n_unique() == plain.n_unique() == len(set(seq))
    assert base.n_unique() == plain.n_unique()
    assert w.counters()["equivalent_reevaluations"] >= 0
    w.check_identities()


def test_b_equivalent_reevaluation_logged():
    w = ClassBudgetWrapper(CountingEvaluator(), 100, mode="encoding")
    w.request((1, 0, 0, 1, 0, 0)); w.request((1, 0, 0, 1, 0, 0))
    w.request((0, 1, 0, 1, 0, 0))     # different encoding, same class? node dead -> same class
    assert canonical_hash((1, 0, 0, 1, 0, 0)) == canonical_hash((0, 1, 0, 1, 0, 0))
    c = w.counters()
    assert c["unique_evaluations"] == 2 and c["equivalent_reevaluations"] == 1
    assert c["repeated_proposals"] == 1


# (c) hash_dedup on: no accepted proposal has an archived class; failures logged
@pytest.mark.parametrize("seed", SEEDS)
def test_c_no_accepted_proposal_in_archived_class(seed):
    rngs = make_rngs(seed)
    w = ClassBudgetWrapper(CountingEvaluator(), 500, mode="class")
    pop = initial_population_classes(rngs.init, 40, hash_dedup=True)
    assert len({canonical_hash(tuple(r)) for r in pop}) == 40
    for r in pop:
        w.request(tuple(int(v) for v in r))
    for _ in range(300):
        parent = tuple(int(v) for v in pop[int(rngs.selection.integers(40))])
        before = w.archived_classes()
        out = mutate_active_edge(parent, rngs.variation, w, attempt_limit=5)
        assert canonical_hash(out.arch) not in before
        lk = w.request(out.arch)
        assert lk.charged
    assert w.n_unique() == 340
    w.check_identities()


def test_c_failed_mutation_logged_with_fallback():
    w = ClassBudgetWrapper(CountingEvaluator(), 20_000, mode="class")
    parent = (1, 2, 3, 4, 2, 1)
    rng = make_rngs(0).variation
    table_hashes = {canonical_hash(from_index(i)) for i in range(15625)}
    # archive every class except two, so attempts fail and the fallback must pick one of two
    keep_free = sorted(table_hashes)[:2]
    for i in range(15625):
        x = from_index(i)
        if canonical_hash(x) not in keep_free and not w.class_archived(x):
            w.request(x)
    out = mutate_active_edge(parent, rng, w, attempt_limit=3)
    assert out.failed and out.fallback and out.attempts == 3
    assert canonical_hash(out.arch) in keep_free
    assert w.failed_mutations == 1
    info = w.failed_mutation_log[0]
    assert info["fallback"] == out.arch and info["attempts"] == 3
    assert w.counters()["failed_mutations"] == 1


def test_c_all_classes_evaluated_stops():
    w = ClassBudgetWrapper(CountingEvaluator(), 20_000, mode="class")
    for i in range(15625):
        if not w.class_archived(from_index(i)):
            w.request(from_index(i))
    assert w.n_unique() == class_count() == 8765
    with pytest.raises(AllClassesEvaluated):
        unseen_class_fallback(w.archived_classes(), make_rngs(0).variation)


def test_active_edge_only_and_no_path_case():
    # edge 0 (0->1) is dead here: mutating it never changes the class
    x = (1, 0, 0, 1, 0, 0)
    assert active_edges(x) == (3,)
    class W:
        def class_archived(self, c): return False
        def log_failed_mutation(self, **k): pass
        def archived_classes(self): return set()
    for s in range(30):
        out = mutate_active_edge(x, make_rngs(s).variation, W(), pm=0.0)
        assert out.arch[:3] == x[:3] and out.arch[4:] == x[4:] and out.arch[3] != 1
        assert out.attempts == 1  # only edge 3 changes
    assert active_edges((1, 2, 3, 0, 0, 0)) == ()
    out = mutate_active_edge((1, 2, 3, 0, 0, 0), make_rngs(1).variation, W(), pm=0.0)
    assert out.arch != (1, 2, 3, 0, 0, 0)


def test_mutate_child_on_requires_archive_and_off_switch():
    with pytest.raises(ValueError):
        mutate_child((1, 1, 1, 1, 1, 1), make_rngs(0).variation, hash_dedup=True)
    rng = make_rngs(0).variation
    s = state(rng)
    assert mutate_child((1, 1, 1, 1, 1, 1), rng, hash_dedup=True, archive=object(), enabled=False) == (1,) * 6
    assert state(rng) == s


# (d) counters in logs, identities, budget never exceeded mid-generation
@pytest.mark.parametrize("mode", ["class", "encoding"])
@pytest.mark.parametrize("seed", SEEDS)
def test_d_budget_never_exceeded(seed, mode):
    rng = make_rngs(seed).variation
    B = 120
    w = ClassBudgetWrapper(CountingEvaluator(), B, mode=mode)
    stopped = False
    for i in rng.integers(0, 15625, size=2000):
        try:
            w.request(from_index(int(i)))
        except BudgetExhausted:
            stopped = True
            break
        assert w.n_unique() <= B
    assert stopped and w.n_unique() == B
    w.check_identities()
    c = w.counters()
    for k in ("raw_proposals", "unique_evaluations", "repeated_proposals", "cache_hits",
              "equivalent_reevaluations", "failed_mutations", "benchmark_calls"):
        assert k in c
    # repeats stay free after exhaustion
    first = from_index(int(rng.integers(0, 15625)))
    w2 = ClassBudgetWrapper(CountingEvaluator(), 1, mode=mode)
    w2.request(first)
    assert w2.request(first).repeated
    with pytest.raises(BudgetExhausted):
        w2.request(canonical_representative((4, 4, 4, 4, 4, 4)) if mode == "class" else (4, 4, 4, 4, 4, 4))


def test_d_raw_cap_flagged():
    w = ClassBudgetWrapper(CountingEvaluator(), 100, max_raw_proposals=3)
    for i in range(3):
        w.request(from_index(i))
    with pytest.raises(ProposalCapReached):
        w.request(from_index(5))
    assert w.counters()["raw_cap_hit"] is True


def test_class_mode_returns_representative_record():
    base = CountingEvaluator()
    w = ClassBudgetWrapper(base, 10, mode="class")
    a, b = (1, 0, 0, 1, 0, 0), (0, 1, 0, 1, 0, 0)
    ra, rb = w.request(a).record, w.request(b).record
    assert ra == rb == base.evaluate(canonical_representative(a))
    assert w.n_unique() == 1
    entry = w.entries[0]
    assert entry.architecture == canonical_representative(a)
    assert entry.objectives == ra
    assert len(w.entries) == 1


# (e) wrapper around Random Search: same archive/budget tests, baseline rules unchanged
class _Log:
    def __init__(self): self.records = []
    def log(self, r): self.records.append(r)


def _cfg(max_unique):
    return {"seed": 0, "max_unique": max_unique, "mu": 40, "repair_enabled": True,
            "cache_enabled": True, "max_proposals": 10_000, "dataset": "cifar10",
            "name": "random_search"}


@pytest.mark.parametrize("seed", SEEDS)
def test_e_random_search_through_wrapper(seed):
    cfg = {**_cfg(300), "seed": seed}
    # encoding mode == bare evaluator
    bare = CountingEvaluator()
    r_bare = run_random_search(cfg, bare, make_rngs(seed), _Log())
    w = ClassBudgetWrapper(CountingEvaluator(), 300, mode="encoding")
    r_w = run_random_search(cfg, w, make_rngs(seed), _Log())
    assert r_w["history"] == r_bare["history"]
    assert r_w["total_proposals"] == r_bare["total_proposals"]
    w.check_identities()
    # class mode: one charge per class, budget respected
    wc = class_budget_adapter(CountingEvaluator(), cfg)
    r_c = run_random_search(cfg, wc, make_rngs(seed), _Log())
    assert wc.n_unique() == r_c["achieved_unique"] <= 300
    assert len(wc.archived_classes()) == wc.n_unique()
    assert r_c["archive"] == wc.counters()
    wc.check_identities()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("runner", [run_random_search, run_regularized_evolution])
def test_baseline_wrapper_adapter_logs_archive_counters_and_preserves_rules(seed, runner):
    variant = "random_search" if runner is run_random_search else "rea"
    cfg = {**_cfg(600), "variant": variant, "seed": seed, "max_proposals": 2_000}

    # The encoding wrapper is the baseline's original per-encoding cache path.
    plain_rngs, wrapped_rngs = make_rngs(seed), make_rngs(seed)
    plain = run_random_search if variant == "random_search" else run_regularized_evolution
    original = plain(cfg, CountingEvaluator(), plain_rngs, _Log())
    encoding_wrapper = ClassBudgetWrapper(
        CountingEvaluator(), cfg["max_unique"], mode="encoding",
        max_raw_proposals=cfg["max_proposals"],
    )
    same_rules = plain(cfg, encoding_wrapper, wrapped_rngs, _Log())
    assert same_rules["history"] == original["history"]
    assert same_rules["total_proposals"] == original["total_proposals"]
    assert wrapped_rngs.init.bit_generator.state == plain_rngs.init.bit_generator.state
    assert wrapped_rngs.variation.bit_generator.state == plain_rngs.variation.bit_generator.state
    assert wrapped_rngs.selection.bit_generator.state == plain_rngs.selection.bit_generator.state

    # The Phase 3 adapter uses canonical classes, logs every wrapper counter,
    # serves repeats from the archive and never exceeds the charged budget.
    class_wrapper = class_budget_adapter(CountingEvaluator(), cfg)
    logger = _Log()
    result = plain(cfg, class_wrapper, make_rngs(seed), logger)
    counts = result["archive"]
    assert logger.records[-1]["archive"] == counts == class_wrapper.counters()
    assert counts["mode"] == "class"
    assert counts["unique_evaluations"] == counts["benchmark_calls"] <= cfg["max_unique"]
    assert counts["raw_proposals"] == (
        counts["unique_evaluations"] + counts["repeated_proposals"]
    )
    assert counts["cache_hits"] == counts["repeated_proposals"]
    assert counts["raw_proposals"] <= cfg["max_proposals"]
    assert counts["raw_proposals"] == result["total_proposals"]
    assert counts["repeated_proposals"] > 0
    assert result["n_calls"] == counts["benchmark_calls"]
    class_wrapper.check_identities()


@pytest.mark.parametrize("runner", [run_random_search, run_regularized_evolution])
def test_baseline_wrapper_adapter_flags_proposal_cap(runner):
    variant = "random_search" if runner is run_random_search else "rea"
    cfg = {**_cfg(100), "variant": variant, "seed": 4, "repair_enabled": True,
           "max_proposals": 40}
    wrapped = class_budget_adapter(CountingEvaluator(), cfg)
    result = runner(cfg, wrapped, make_rngs(4), _Log())
    assert result["stopped_by"] == "safeguard"
    assert result["safeguard_hit"] is True
    assert result["total_proposals"] == result["archive"]["raw_proposals"] == 40
    assert result["archive"]["raw_proposals"] <= cfg["max_proposals"]
