"""Unit tests for analysis/stats.py (T16).

Run from the repository root:
    PYTHONPATH=src .venv/bin/python -m pytest src/tests/test_stats.py
"""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from analysis import stats

ALL_METHODS = [stats.REFERENCE, *stats.BASELINES, *stats.ABLATIONS]

REVERSE_METHOD_ALIASES = {v: k for k, v in stats.METHOD_ALIASES.items()}


def make_scores(hv_shift=None, igd_shift=None, noise=0.01, seed=123):
    """Synthetic scores table in stats.COLUMNS format."""
    hv_shift = hv_shift or {}
    igd_shift = igd_shift or {}
    rng = np.random.default_rng(seed)
    rows = []
    for ds in stats.DATASETS:
        for bu in stats.BUDGETS:
            for me in ALL_METHODS:
                for sd in stats.SEEDS:
                    rows.append({
                        "dataset": ds, "method": me, "seed": sd, "budget": bu,
                        "hv": 0.9 + hv_shift.get(me, 0.0) + rng.normal(0, noise),
                        "igd": 0.05 + igd_shift.get(me, 0.0) + rng.normal(0, noise / 10),
                    })
    return pd.DataFrame(rows)


def make_metrics_csv_df(hv_shift=None, igd_shift=None, noise=0.01, seed=123):
    """Synthetic metrics.csv DataFrame matching the normalized loader contract."""
    df = make_scores(hv_shift=hv_shift, igd_shift=igd_shift, noise=noise, seed=seed)
    df = df.rename(columns={"budget": "checkpoint", "hv": "hv_frac"})
    df["method"] = df["method"].replace(REVERSE_METHOD_ALIASES)
    df["count"] = np.where(df["method"] == "nsga2_cache_off", "calls", "unique")
    return df


# ---------------------------------------------------------------- Holm

def test_holm_matches_hand_calculation():
    adj = stats.holm_correct([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_holm_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.multitest")
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.2, size=12)
    expected = sm.multipletests(p, method="holm")[1]
    assert np.allclose(stats.holm_correct(p), expected)


def test_holm_never_below_raw_and_capped_at_one():
    p = np.array([0.9, 0.5, 0.0001, 0.3])
    adj = stats.holm_correct(p)
    assert np.all(adj >= p)
    assert np.all(adj <= 1.0)


def test_holm_empty_and_nan():
    assert stats.holm_correct([]).size == 0
    with pytest.raises(ValueError):
        stats.holm_correct([0.1, float("nan")])


# ------------------------------------------------------------ Wilcoxon

def test_wilcoxon_matches_scipy():
    rng = np.random.default_rng(1)
    a = rng.normal(0.9, 0.02, 30)
    b = a - rng.normal(0.01, 0.01, 30)
    stat, p = stats.paired_wilcoxon(a, b)
    ref = scipy_stats.wilcoxon(a, b, alternative="two-sided")
    assert stat == pytest.approx(ref.statistic)
    assert p == pytest.approx(ref.pvalue)


def test_wilcoxon_is_two_sided_symmetric():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 30)
    b = rng.normal(0.5, 1, 30)
    assert stats.paired_wilcoxon(a, b)[1] == pytest.approx(
        stats.paired_wilcoxon(b, a)[1])


def test_wilcoxon_identical_samples_give_p_one():
    x = np.linspace(0.8, 0.9, 30)
    assert stats.paired_wilcoxon(x, x.copy()) == (0.0, 1.0)


def test_wilcoxon_length_mismatch_raises():
    with pytest.raises(ValueError):
        stats.paired_wilcoxon(np.zeros(5), np.zeros(6))


# ----------------------------------------------------- Win/Tie/Loss rule

@pytest.mark.parametrize("p, ref, opp, higher, expected", [
    (0.001, 0.9, 0.8, True, "+"),
    (0.001, 0.8, 0.9, True, "-"),
    (0.001, 0.04, 0.05, False, "+"),
    (0.001, 0.05, 0.04, False, "-"),
    (0.20, 0.9, 0.8, True, "="),
    (0.05, 0.9, 0.8, True, "="),
    (0.001, 0.9, 0.9, True, "="),
])
def test_outcome_rule(p, ref, opp, higher, expected):
    assert stats.outcome(p, ref, opp, higher) == expected


# ------------------------------------------------------- data checking

def test_check_complete_passes_on_full_data():
    stats.check_complete(make_scores())


def test_check_complete_fails_on_missing_seed():
    df = make_scores()
    drop = ((df.dataset == "cifar100") & (df.method == "RS")
            & (df.budget == 1000) & (df.seed == 7))
    with pytest.raises(ValueError, match="missing seeds"):
        stats.check_complete(df[~drop])


def test_check_complete_fails_on_duplicate_seed():
    df = make_scores()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicated seeds"):
        stats.check_complete(df)


def test_load_scores_rejects_unknown_labels(tmp_path):
    df = make_metrics_csv_df()
    df.loc[0, "method"] = "nsga3"
    path = tmp_path / "metrics.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="unknown labels"):
        stats.load_scores(path)


def test_load_scores_rejects_missing_column(tmp_path):
    path = tmp_path / "metrics.csv"
    make_metrics_csv_df().drop(columns=["igd"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        stats.load_scores(path)


def test_load_scores_roundtrip(tmp_path):
    path = tmp_path / "metrics.csv"
    make_metrics_csv_df().to_csv(path, index=False)
    df = stats.load_scores(path)
    stats.check_complete(df)


# ---------------------------------------------------------- summaries

def test_summary_matches_numpy():
    df = make_scores()
    s = stats.summary_table(df, "hv")
    row = s[(s.dataset == "cifar10-valid") & (s.budget == 1000) & (s.method == "RS")].iloc[0]
    x = df[(df.dataset == "cifar10-valid") & (df.budget == 1000)
           & (df.method == "RS")].sort_values("seed")["hv"].to_numpy()
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    assert row["mean"] == pytest.approx(x.mean())
    assert row["std"] == pytest.approx(x.std(ddof=1))
    assert row["median"] == pytest.approx(med)
    assert row["iqr"] == pytest.approx(q3 - q1)
    assert "±" in row["mean_pm_std"]


def test_summary_covers_every_combination():
    s = stats.summary_table(make_scores(), "igd")
    assert len(s) == 3 * 2 * len(ALL_METHODS)


# ------------------------------------------------ comparison tables

def test_main_table_has_exactly_12_tests():
    t = stats.main_table(make_scores())
    assert len(t) == 12
    assert set(t.metric) == {"hv"} and set(t.budget) == {1000}
    assert set(t.opponent) == set(stats.BASELINES)
    assert set(t.dataset) == set(stats.DATASETS)


def test_holm_is_applied_within_the_table():
    t = stats.main_table(make_scores())
    assert np.allclose(t.p_holm, stats.holm_correct(t.p_raw))
    assert (t.p_holm >= t.p_raw).all()


def test_clear_hv_advantage_is_a_win_everywhere():
    shift = {m: -0.1 for m in stats.BASELINES}
    t = stats.main_table(make_scores(hv_shift=shift))
    assert (t.outcome == "+").all()


def test_clear_hv_disadvantage_is_a_loss_everywhere():
    shift = {m: +0.1 for m in stats.BASELINES}
    t = stats.main_table(make_scores(hv_shift=shift))
    assert (t.outcome == "-").all()


def test_igd_lower_is_better():
    shift = {m: +0.05 for m in stats.BASELINES}
    t = stats.compare_table(make_scores(igd_shift=shift), "igd", 1000, stats.BASELINES)
    assert (t.outcome == "+").all()


def test_no_real_difference_is_a_tie():
    df = make_scores()
    for ds in stats.DATASETS:
        for bu in stats.BUDGETS:
            ref = (df.dataset == ds) & (df.budget == bu) & (df.method == stats.REFERENCE)
            rs = (df.dataset == ds) & (df.budget == bu) & (df.method == "RS")
            base = df.loc[ref].sort_values("seed")["hv"].to_numpy()
            delta = np.array([(-1) ** i * (i + 1) * 1e-5 for i in range(30)])
            df.loc[rs, "hv"] = (base + delta)[df.loc[rs, "seed"].to_numpy()]
    t = stats.main_table(df)
    assert (t[t.opponent == "RS"].outcome == "=").all()


def test_pairing_uses_seed_not_row_order():
    df = make_scores(hv_shift={m: -0.02 for m in stats.BASELINES})
    shuffled = df.sample(frac=1.0, random_state=5).reset_index(drop=True)
    a = stats.main_table(df)
    b = stats.main_table(shuffled)
    assert np.allclose(a.p_raw, b.p_raw)
    assert list(a.outcome) == list(b.outcome)


def test_cache_off_row_carries_equal_calls_note():
    t = stats.compare_table(make_scores(), "hv", 1000, stats.ABLATIONS)
    note = t[t.opponent == "NSGA-II-CacheOff"].note.iloc[0]
    assert "equal benchmark calls" in note


def test_win_tie_loss_summary_counts():
    shift = {"RS": -0.1, "REA": +0.1}
    t = stats.main_table(make_scores(hv_shift=shift))
    s = stats.win_tie_loss_summary(t).set_index("opponent")
    assert s.loc["RS", "w_t_l"] == "3/0/0"
    assert s.loc["REA", "w_t_l"] == "0/0/3"
    assert (s[["wins", "ties", "losses"]].sum(axis=1) == 3).all()


# --------------------------------------------------------- end to end

def test_build_all_writes_tables(tmp_path):
    tables = stats.build_all(make_scores(), tmp_path)
    expected = {
        "main_hv_1000_vs_baselines",
        "compare_hv_500_baselines", "compare_hv_1000_baselines",
        "compare_igd_500_baselines", "compare_igd_1000_baselines",
        "compare_hv_500_ablation", "compare_hv_1000_ablation",
        "compare_igd_500_ablation", "compare_igd_1000_ablation",
        "summary_hv", "summary_igd", "win_tie_loss_summary",
    }
    paper = {f"paper_{m}_{b}_{kind}" for m in ("hv", "igd")
             for b in (500, 1000) for kind in ("baselines", "ablation")}
    assert expected | paper == set(tables)
    for name in expected | paper:
        assert (tmp_path / f"{name}.csv").exists()
    assert np.allclose(tables["main_hv_1000_vs_baselines"].p_holm,
                       tables["compare_hv_1000_baselines"].p_holm)


def test_build_all_refuses_incomplete_data(tmp_path):
    df = make_scores()
    df = df[~((df.method == "REA") & (df.seed == 3))]
    with pytest.raises(ValueError, match="seed check failed"):
        stats.build_all(df, tmp_path)


# ====================================================================
# Tier tables, paper-ready layout
# ====================================================================

def make_tiers(shift=None, empty=None, noise=0.3, seed=11):
    """Synthetic tier table. empty: set of (method, tier) that are all blank."""
    shift = shift or {}
    empty = empty or set()
    rng = np.random.default_rng(seed)
    rows = []
    for ds in stats.DATASETS:
        for bu in stats.BUDGETS:
            for ti in stats.TIERS:
                for me in stats.TIER_METHODS:
                    for sd in stats.SEEDS:
                        acc = 85.0 + ti + shift.get(me, 0.0) + rng.normal(0, noise)
                        if (me, ti) in empty:
                            acc = np.nan
                        rows.append({"dataset": ds, "method": me, "seed": sd,
                                     "budget": bu, "tier": ti, "test_acc": acc})
    return pd.DataFrame(rows)


def test_tiers_complete_passes_and_fails():
    stats.check_tiers_complete(make_tiers())
    df = make_tiers()
    df = df[~((df.method == "REA") & (df.tier == 2) & (df.seed == 4))]
    with pytest.raises(ValueError, match="tier seed check failed"):
        stats.check_tiers_complete(df)


def test_empty_tier_rows_are_allowed_but_counted():
    df = make_tiers(empty={("ZC-Rank", 1)})
    stats.check_tiers_complete(df)
    s = stats.tier_summary(df)
    cell = s[(s.method == "ZC-Rank") & (s.tier == 1)
             & (s.dataset == "cifar10-valid") & (s.budget == 1000)].iloc[0]
    assert cell.n_empty == 30 and cell.n_valid == 0
    assert cell.mean_pm_std == "empty"


def test_partly_empty_tier_mean_uses_valid_runs_only():
    df = make_tiers()
    mask = ((df.method == "RS") & (df.tier == 3) & (df.dataset == "cifar10-valid")
            & (df.budget == 1000) & (df.seed < 10))
    df.loc[mask, "test_acc"] = np.nan
    s = stats.tier_summary(df)
    cell = s[(s.method == "RS") & (s.tier == 3) & (s.dataset == "cifar10-valid")
             & (s.budget == 1000)].iloc[0]
    x = df[(df.method == "RS") & (df.tier == 3) & (df.dataset == "cifar10-valid")
           & (df.budget == 1000)]["test_acc"].dropna().to_numpy()
    assert cell.n_empty == 10 and cell.n_valid == 20
    assert cell["mean"] == pytest.approx(x.mean())
    assert cell["std"] == pytest.approx(x.std(ddof=1))


def test_tier_summary_size():
    s = stats.tier_summary(make_tiers())
    assert len(s) == 3 * 2 * 4 * len(stats.TIER_METHODS)


def test_tier_compare_win_when_reference_more_accurate():
    shift = {m: -2.0 for m in stats.BASELINES}
    t = stats.tier_compare_table(make_tiers(shift=shift), 1000)
    assert len(t) == 3 * 4 * 4
    assert (t.outcome == "+").all()
    assert np.allclose(t.p_holm, stats.holm_correct(t.p_raw))


def test_tier_compare_all_empty_opponent_is_untestable_tie():
    df = make_tiers(shift={m: -2.0 for m in stats.BASELINES},
                    empty={("ZC-Rank", 1)})
    t = stats.tier_compare_table(df, 1000)
    cell = t[(t.opponent == "ZC-Rank") & (t.tier == 1)]
    assert (cell.n_pairs == 0).all()
    assert (cell.outcome == "=").all() and (cell.p_raw == 1.0).all()
    assert cell.note.str.contains("untestable").all()


def test_tier_compare_pairs_only_seeds_valid_for_both():
    df = make_tiers(shift={"RS": -2.0})
    m = ((df.method == "RS") & (df.tier == 2) & (df.dataset == "cifar10-valid")
         & (df.budget == 1000) & (df.seed < 5))
    df.loc[m, "test_acc"] = np.nan
    t = stats.tier_compare_table(df, 1000)
    row = t[(t.opponent == "RS") & (t.tier == 2) & (t.dataset == "cifar10-valid")].iloc[0]
    assert row.n_pairs == 25 and row.opp_empty == 5


def test_load_tiers_blank_cell_is_empty_tier(tmp_path):
    path = tmp_path / "t.csv"
    make_tiers(empty={("RS", 4)}).to_csv(path, index=False)
    df = stats.load_tiers(path)
    assert df[(df.method == "RS") & (df.tier == 4)]["test_acc"].isna().all()
    stats.check_tiers_complete(df)


def test_load_tiers_rejects_bad_tier_and_missing_column(tmp_path):
    df = make_tiers()
    df.loc[0, "tier"] = 9
    path = tmp_path / "t.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="unknown labels"):
        stats.load_tiers(path)
    make_tiers().drop(columns=["tier"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        stats.load_tiers(path)


def test_load_tiers_json_handles_no_candidate_and_aliases(tmp_path):
    payload = {
        "schema_version": 1,
        "results": [
            {
                "dataset": "cifar10", "method": "nsga2_repair",
                "seed": 0, "tier": 1, "budget": 1000, "status": "evaluated",
                "test_accuracy": 91.25,
            },
            {
                "dataset": "cifar10-valid", "method": "NSGA-II-Repair",
                "seed": 0, "tier": 2, "budget": 1000, "status": "no_candidate",
                "test_accuracy": None,
            },
        ],
    }
    path = tmp_path / "tiers.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    df = stats.load_tiers_json(path, budget=1000)
    assert df.loc[0, "dataset"] == "cifar10-valid"
    assert df.loc[0, "method"] == "NSGA-II-Repair"
    assert df.loc[0, "test_acc"] == pytest.approx(91.25)
    assert np.isnan(df.loc[1, "test_acc"])


def test_load_tiers_json_raises_on_unavailable_record(tmp_path):
    payload = {
        "schema_version": 1,
        "results": [
            {
                "dataset": "cifar100", "method": "RS", "seed": 1, "tier": 1,
                "status": "unavailable_benchmark_record",
                "error": "LookupError: missing",
            }
        ],
    }
    path = tmp_path / "tiers_err.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="benchmark record unavailable"):
        stats.load_tiers_json(path)


def test_paper_ready_layout():
    t = stats.main_table(make_scores(hv_shift={m: -0.1 for m in stats.BASELINES}))
    w = stats.paper_ready(t)
    assert list(w.columns) == ["dataset", stats.REFERENCE, *stats.BASELINES]
    assert len(w) == 3
    assert w["RS"].str.contains(r"\[\+\]").all()
    assert w[stats.REFERENCE].str.contains("±").all()


def test_build_all_with_tiers(tmp_path):
    tables = stats.build_all(make_scores(), tmp_path, make_tiers())
    for name in ("tier_summary", "tier_compare_500_baselines",
                 "tier_compare_1000_baselines", "tier_win_tie_loss_summary",
                 "paper_hv_1000_baselines"):
        assert name in tables and (tmp_path / f"{name}.csv").exists()
    w = tables["tier_win_tie_loss_summary"]
    assert (w[["wins", "ties", "losses"]].sum(axis=1) == 3 * 4).all()


# ====================================================================
# Alignment with docs/protocol.md
# ====================================================================

def test_short_cifar10_label_is_mapped(tmp_path):
    df = make_metrics_csv_df()
    df["dataset"] = df["dataset"].replace({"cifar10-valid": "cifar10"})
    path = tmp_path / "metrics.csv"
    df.to_csv(path, index=False)
    loaded = stats.load_scores(path)
    assert "cifar10-valid" in set(loaded.dataset)
    stats.check_complete(loaded)


def test_zero_differences_are_dropped_like_scipy_wilcox():
    rng = np.random.default_rng(3)
    a = rng.normal(0.9, 0.02, 30)
    b = a - rng.normal(0.01, 0.01, 30)
    b[:5] = a[:5]
    _, p = stats.paired_wilcoxon(a, b)
    ref = scipy_stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    assert p == pytest.approx(ref.pvalue)


def test_tuning_seeds_in_scores_are_rejected():
    df = make_scores()
    extra = df[df.seed == 0].copy()
    extra["seed"] = 100
    with pytest.raises(ValueError, match="unexpected seeds"):
        stats.check_complete(pd.concat([df, extra], ignore_index=True))


def test_bootstrap_ci_is_reproducible_and_brackets_the_mean():
    x = np.random.default_rng(4).normal(0.9, 0.02, 30)
    lo, hi = stats.bootstrap_ci(x)
    assert (lo, hi) == stats.bootstrap_ci(x)
    assert lo < x.mean() < hi
    se = x.std(ddof=1) / np.sqrt(30)
    assert (hi - lo) == pytest.approx(4 * se, rel=0.35)


def test_bootstrap_columns_are_in_tables():
    s = stats.summary_table(make_scores(), "hv")
    assert (s.mean_ci_low < s["mean"]).all() and (s["mean"] < s.mean_ci_high).all()
    t = stats.main_table(make_scores(hv_shift={m: -0.1 for m in stats.BASELINES}))
    assert (t.diff_ci_low > 0).all()
    assert np.allclose(t.diff_mean, t.ref_mean - t.opp_mean)


def test_diversity_table_is_cifar10_only(tmp_path):
    df = make_scores()
    div = df[(df.method == stats.REFERENCE) & (df.dataset == "cifar10-valid")].copy()
    div["method"] = "NSGA-II-Diversity"
    div["hv"] = div["hv"] + 0.05
    tables = stats.build_all(pd.concat([df, div], ignore_index=True), tmp_path)
    t = tables["compare_hv_1000_diversity"]
    assert list(t.dataset) == ["cifar10-valid"] and len(t) == 1
    assert t.outcome.iloc[0] == "-"