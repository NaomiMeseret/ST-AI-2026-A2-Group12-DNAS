import numpy as np, pandas as pd, pytest
from analysis.ablation import holm, paired_p, ablation_table


def test_holm_hand_worked():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_all_zero_differences_gives_p_one():
    assert paired_p(np.zeros(30)) == 1.0


def _df(full, var, reached_var=True, cps=(500, 1000)):
    rows = []
    for s in range(30):
        for m, val, ok in (("NSGA-II-Repair", full, True), ("NSGA-II-MutationOff", var, reached_var)):
            for c in cps:
                rows.append(dict(dataset="d", method=m, seed=s, checkpoint=c, hv_frac=val + 1e-4 * s, igd=0.0, reached=ok))
    return pd.DataFrame(rows)


def test_clear_difference_is_significant():
    t = ablation_table(_df(0.99, 0.98), "d", 1000)
    r = t.iloc[0]
    assert r.wins == 30 and r.losses == 0 and r.p_holm < 0.05 and r.compared_at == 1000


def test_identical_is_all_ties_and_not_significant():
    r = ablation_table(_df(0.99, 0.99), "d", 1000).iloc[0]
    assert r.ties == 30 and r.p_raw == 1.0 and not r.significant


def test_falls_back_to_last_common_checkpoint():
    df = _df(0.99, 0.98)
    df.loc[(df.method == "NSGA-II-MutationOff") & (df.checkpoint == 1000), "reached"] = False
    assert ablation_table(df, "d", 1000).iloc[0].compared_at == 500