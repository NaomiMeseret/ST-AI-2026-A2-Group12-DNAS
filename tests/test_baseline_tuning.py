import csv
import json

import pytest

from analysis import baseline_tuning as tuning


def test_grid_is_exact():
    grid = tuning.configurations()
    assert [c["tournament"] for c in grid["rea"]] == [5, 10, 20]
    assert {(c["neighbourhood"], c["pc"]) for c in grid["moead"]} == {
        (5, .8), (5, .9), (10, .8), (10, .9)}
    assert len(grid["rea"]) * 5 + len(grid["moead"]) * 5 == 35


def _fixture(root, exact_path, monkeypatch, incomplete=False):
    exact_path.write_text(json.dumps({"dataset": "cifar10-valid", "n_encodings": 15625,
        "exact_front": [{"f1": .1, "f2": 1},
        {"f1": .2, "f2": 2}], "normalization_bounds":
        {"f1_min": 0, "f1_max": 1, "f2_min": 0, "f2_max": 10}}))
    grid = {"rea": [{"tournament": 5, "run_label": "t5"},
                    {"tournament": 10, "run_label": "t10"}],
            "moead": [{"neighbourhood": 5, "pc": .8, "run_label": "n5p8"}]}
    monkeypatch.setattr(tuning, "configurations", lambda: grid)
    for method, configs in grid.items():
        for config in configs:
            for seed in (100, 101):
                base = root / "nasbench201/cifar10" / method / config["run_label"] / "budget_2"
                base.mkdir(parents=True, exist_ok=True)
                complete = not (incomplete and method == "rea" and config["run_label"] == "t10" and seed == 101)
                (base / f"seed_{seed:02d}.jsonl").write_text(
                    json.dumps({"seed": seed, "config": {**config, "seed": seed,
                                "max_unique": 2, "mu": 40,
                                "budget_unit": "canonical_class"}}) + "\n" +
                    json.dumps({"achieved_unique": 2 if complete else 1,
                                "stopped_by": "max_unique" if complete else "safeguard",
                                "archive": {"unique_evaluations": 2 if complete else 1}}) + "\n" +
                    json.dumps({"runner_runtime_seconds": 1.5}) + "\n")
                (base / f"seed_{seed:02d}.evals.jsonl").write_text(
                    json.dumps({"index": 1, "encoding": [0], "f1": .15, "f2": 1.5}) + "\n" +
                    json.dumps({"index": 2, "encoding": [1], "f1": .3, "f2": 3}) + "\n")


def test_analysis_outputs_metrics_selection_and_incomplete_status(tmp_path, monkeypatch):
    root, exact_path = tmp_path / "runs", tmp_path / "exact.json"
    _fixture(root, exact_path, monkeypatch, incomplete=True)
    rows, summaries, selected = tuning.analyze(root, exact_path, seeds=(100, 101), budget=2)
    incomplete = next(s for s in summaries if s["run_label"] == "t10")
    assert incomplete["status"] == "incomplete" and incomplete["missing_seeds"] == [101]
    assert incomplete["metric_seed_count"] == 1
    assert incomplete["median_hv"] is not None and incomplete["median_igd"] is not None
    assert incomplete["runtime_seed_count"] == 2
    assert incomplete["median_runtime_seconds"] == pytest.approx(1.5)
    assert selected["rea"]["run_label"] == "t5"
    assert selected["moead"]["run_label"] == "n5p8"
    assert all(r["status"] == "complete" for r in rows if r["run_label"] != "t10")
    out = tmp_path / "out"
    tuning.write_results(rows, summaries, selected, out)
    assert (out / "tuning_summary.csv").is_file()
    assert (out / "tuning_summary.json").is_file()
    assert (out / "selected_configurations.json").is_file()
    with (out / "tuning_summary.csv").open(encoding="utf-8", newline="") as stream:
        csv_summaries = [row for row in csv.DictReader(stream)
                         if row["record_type"] == "configuration_summary"]
    assert {row["run_label"] for row in csv_summaries} == {"t5", "t10", "n5p8"}
    csv_incomplete = next(row for row in csv_summaries if row["run_label"] == "t10")
    assert csv_incomplete["status"] == "incomplete"
    assert csv_incomplete["median_hv"] and csv_incomplete["median_igd"]
    assert csv_incomplete["median_runtime_seconds"] == "1.5"
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        tuning.write_results(rows, summaries, selected, out)


def _summary(method, label, *, hv, igd, status="complete", tournament=None,
             neighbourhood=None, pc=None):
    return {"method": method, "run_label": label, "status": status,
            "median_hv": hv, "median_igd": igd, "tournament": tournament,
            "neighbourhood": neighbourhood, "pc": pc}


def test_selection_uses_inclusive_hv_tolerance_then_igd():
    configs = [
        _summary("rea", "best-hv", hv=1.0, igd=1.0, tournament=20),
        # The binary representation of 1.0 - .999 is slightly above .001;
        # this boundary must still count as tied.
        _summary("rea", "at-tolerance", hv=.999, igd=.5, tournament=10),
        _summary("rea", "outside-tolerance", hv=.998999, igd=.1, tournament=5),
        _summary("rea", "incomplete", hv=1.1, igd=0.0, status="incomplete", tournament=1),
    ]
    selected = tuning._select_configuration("rea", configs)
    assert selected["run_label"] == "at-tolerance"


def test_selection_uses_rea_simplicity_after_equal_hv_and_igd():
    configs = [
        _summary("rea", "t20", hv=.9, igd=.2, tournament=20),
        _summary("rea", "t5", hv=.9, igd=.2, tournament=5),
        _summary("rea", "t10", hv=.9, igd=.2, tournament=10),
    ]
    assert tuning._select_configuration("rea", configs)["run_label"] == "t5"


def test_moead_simplicity_prefers_neighbourhood_before_pc():
    configs = [
        _summary("moead", "n10-pc08", hv=.9, igd=.2, neighbourhood=10, pc=.8),
        _summary("moead", "n5-pc09", hv=.9, igd=.2, neighbourhood=5, pc=.9),
        _summary("moead", "n5-pc08", hv=.9, igd=.2, neighbourhood=5, pc=.8),
    ]
    assert tuning._select_configuration("moead", configs)["run_label"] == "n5-pc08"


def test_incomplete_configurations_are_never_selected():
    configs = [
        _summary("moead", "incomplete-best", hv=1.0, igd=.0, status="incomplete",
                 neighbourhood=5, pc=.8),
        _summary("moead", "complete", hv=.9, igd=.2, neighbourhood=10, pc=.9),
    ]
    assert tuning._select_configuration("moead", configs)["run_label"] == "complete"
