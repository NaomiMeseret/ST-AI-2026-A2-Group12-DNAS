import pytest

from src.archive import BudgetExhausted, ClassBudgetWrapper, check_identities
from tests.fakes import CountingEvaluator


def test_cache_off_relooks_up_architecture_and_counts_proxy_calls():
    arch = (1, 2, 3, 4, 0, 1)
    wrapper = ClassBudgetWrapper(CountingEvaluator(cache_enabled=False), 3,
                                 mode="encoding", cache_enabled=False)
    wrapper.request(arch)
    wrapper.request(arch)
    assert wrapper.n_unique() == 1
    assert wrapper.n_calls() == 2
    counts = wrapper.counters()
    assert counts["raw_proposals"] == 2
    assert counts["repeated_proposals"] == 1
    assert counts["cache_off_relookups"] == 1
    assert counts["cache_hits"] == 0
    check_identities(wrapper)
    wrapper.request((1, 2, 3, 4, 0, 2))
    with pytest.raises(BudgetExhausted):
        wrapper.request((1, 2, 3, 4, 0, 3))
    check_identities(wrapper)


def test_failed_lookup_counts_call_but_not_unique_entry():
    class Failing:
        cache_enabled = True
        def evaluate(self, _arch):
            raise RuntimeError("simulated failed benchmark lookup")
        def is_cached(self, _arch):
            return False
        def n_unique(self):
            return 0
        def n_trials(self, _arch):
            return 1

    wrapper = ClassBudgetWrapper(Failing(), 2, mode="encoding")
    with pytest.raises(RuntimeError, match="simulated"):
        wrapper.request((1, 2, 3, 4, 0, 1))
    assert wrapper.n_calls() == 1
    assert wrapper.n_unique() == 0
    assert wrapper.counters()["other_rejections"] == 1
    check_identities(wrapper)


def test_failed_cache_off_repeat_is_counted_once_as_repeated():
    class FailsOnRepeat(CountingEvaluator):
        def evaluate(self, architecture):
            if self.n_calls() > 0:
                raise RuntimeError("repeat failed")
            return super().evaluate(architecture)

    wrapper = ClassBudgetWrapper(FailsOnRepeat(cache_enabled=False), 3,
                                 mode="encoding", cache_enabled=False)
    arch = (1, 2, 3, 4, 0, 1)
    wrapper.request(arch)
    with pytest.raises(RuntimeError, match="repeat failed"):
        wrapper.request(arch)
    counts = wrapper.counters()
    assert counts["raw_proposals"] == 2
    assert counts["repeated_proposals"] == 1
    assert counts["other_rejections"] == 0
    assert counts["proxy_calls"] == 2
    check_identities(wrapper)
