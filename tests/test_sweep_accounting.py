import json

import numpy as np
import pytest

from experiments.run_sweep import build_config, main as sweep_main
from experiments.verify_accounting import verify_file, verify_files


def _log(path, *, seed=0, initial=(1, 2), budget=2, objectives=((0.1, 1), (0.2, 2)),
         stopped="max_unique", total_proposals=2, archive=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"seed": seed, "benchmark": "nasbench201", "config": {
        "seed": seed, "max_unique": budget, "mu": len(initial),
        "repair_enabled": False, "cache_enabled": True},
        "initial_population": list(initial)}
    indices = list(initial) if len(initial) == len(objectives) else list(range(len(objectives)))
    history = {"index": indices, "f1": [x[0] for x in objectives],
               "f2": [x[1] for x in objectives]}
    final = {"achieved_unique": budget if stopped == "max_unique" else len(initial),
             "n_calls": len(objectives), "total_proposals": total_proposals,
             "stopped_by": stopped, "n_invalid": 0, "n_duplicates": 0,
             "n_repair_failed": 0, "n_infeasible": 0, "history": history}
    if archive is not None:
        final["archive"] = archive
    path.write_text(json.dumps(header) + "\n" + json.dumps(final) + "\n", encoding="utf-8")
    return path


def test_sweep_dry_run_builds_valid_configs_and_maps_nsga2_variant(capsys):
    assert sweep_main(["--benchmark", "nasbench301", "--method", "nsga2",
                       "--budget", "100", "--seeds", "0", "1", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["benchmark"] == "nasbench301"
    assert plan["budget"] == 100
    assert plan["seeds"] == [0, 1]
    assert all(row["variant"] == "main" for row in plan["runs"])
    assert all(row["budget_unit"] == "encoding" for row in plan["runs"])
    assert all(row["max_generations"] == 24 for row in plan["runs"])
    assert build_config("nasbench201", "zc_rank", 5000, 0)["n_scored"] == 10000
    assert build_config("nasbench201", "nsga2", 100, 0)["budget_unit"] == "canonical_class"


@pytest.mark.parametrize("budget,seeds", [(99, [0]), (100, [-1]), (1000, [0, 0])])
def test_sweep_rejects_invalid_budget_or_seed(budget, seeds):
    with pytest.raises(ValueError):
        sweep_main(["--benchmark", "nasbench201", "--method", "nsga2",
                    "--budget", str(budget), "--seeds", *map(str, seeds), "--dry-run"])


def test_tuning_seed_range_is_accepted_in_dry_run(capsys):
    assert sweep_main(["--benchmark", "nasbench201", "--method", "rea",
                       "--budget", "100", "--seeds", "100", "101", "102", "103", "104",
                       "--dry-run"]) == 0
    assert '"seeds": [' in capsys.readouterr().out


def test_sweep_refuses_existing_output_before_benchmark_loading(tmp_path):
    target = (tmp_path / "nasbench201/cifar10/rea/budget_100/seed_00.jsonl")
    target.parent.mkdir(parents=True)
    target.write_text("historical run\n")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        sweep_main(["--benchmark", "nasbench201", "--method", "rea",
                    "--budget", "100", "--seeds", "0", "--output", str(tmp_path),
                    "--benchmark-file", str(tmp_path / "missing.pth")])
    assert target.read_text() == "historical run\n"


def test_baseline_tuning_overrides_and_labels_are_validated():
    rea_cfg = build_config("nasbench201", "rea", 1000, 100,
                           tournament=5, run_label="tournament_5")
    assert rea_cfg["mu"] == 40 and rea_cfg["max_unique"] == 1000
    assert rea_cfg["tournament"] == 5 and rea_cfg["pm"] == pytest.approx(1 / 6)
    assert rea_cfg["run_label"] == "tournament_5"
    moead_cfg = build_config("nasbench201", "moead", 1000, 104,
                             neighbourhood=10, pc=0.8)
    assert moead_cfg["n_weights"] == 40 and moead_cfg["neighbourhood"] == 10
    assert moead_cfg["pc"] == pytest.approx(0.8)
    with pytest.raises(ValueError, match="run-label"):
        sweep_main(["--benchmark", "nasbench201", "--method", "rea", "--budget", "100",
                    "--seeds", "0", "--run-label", "../escape", "--dry-run"])


def test_selected_tuning_configuration_is_applied_to_dry_run(tmp_path, capsys):
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps({"rea": {"status": "complete", "tournament": 20}}))
    assert sweep_main(["--benchmark", "nasbench201", "--method", "rea", "--budget", "1000",
                       "--seeds", "0", "--selected-configurations", str(selected), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["runs"][0]["tournament"] == 20


def test_zc_rank_dry_run_preserves_dataset_selection(capsys):
    assert sweep_main(["--benchmark", "nasbench201", "--method", "zc_rank",
                       "--dataset", "cifar100", "--budget", "1000",
                       "--seeds", "4", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["dataset"] == "cifar100"


def test_sweep_rejects_unsupported_method_benchmark_pair():
    with pytest.raises(ValueError, match="only for NAS-Bench-201"):
        sweep_main(["--benchmark", "evoxbench", "--method", "moead",
                    "--budget", "100", "--seeds", "0", "--dry-run"])


def test_jsonl_logger_serializes_final_numpy_population_and_objectives(tmp_path):
    from experiments.run_nsga2 import JsonlLogger

    path = tmp_path / "seed_00.jsonl"
    logger = JsonlLogger(path)
    logger.log({"population": np.asarray([[1, 2]]), "objectives": np.asarray([[0.1, 3.0]])})
    logger.close(True)
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["population"] == [[1, 2]]
    assert row["objectives"] == [[0.1, 3.0]]


def test_accounting_validates_header_stop_and_history(tmp_path):
    good = _log(tmp_path / "seed_00.jsonl")
    assert verify_file(good, 2)["unique"] == 2

    early = _log(tmp_path / "seed_00.jsonl", stopped="max_generations", total_proposals=2)
    with pytest.raises(ValueError, match="incomplete sweep"):
        verify_file(early, 2)

    mismatched_seed = _log(tmp_path / "seed_01.jsonl", seed=0)
    with pytest.raises(ValueError, match="filename seed"):
        verify_file(mismatched_seed, 2)


def test_accounting_checks_history_length_objectives_and_corrupted_json(tmp_path):
    path = _log(tmp_path / "seed_00.jsonl", budget=3)
    lines = path.read_text(encoding="utf-8").splitlines()
    final = json.loads(lines[1])
    final["n_calls"] = 3
    final["achieved_unique"] = 3
    path.write_text(lines[0] + "\n" + json.dumps(final) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="history has"):
        verify_file(path, 3)

    path = _log(tmp_path / "seed_00.jsonl", objectives=((float("nan"), 1), (0.2, 2)))
    with pytest.raises(ValueError, match="objectives"):
        verify_file(path, 2)

    corrupt = tmp_path / "seed_00.jsonl"
    corrupt.write_text('{"seed":0}\nnot-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        verify_file(corrupt, 2)


def test_accounting_checks_nonwrapper_proposal_identity(tmp_path):
    path = _log(tmp_path / "seed_00.jsonl", initial=(1, 2), budget=3,
                objectives=((0.1, 1), (0.2, 2), (0.3, 3)), total_proposals=2)
    with pytest.raises(ValueError, match="proposal identity"):
        verify_file(path, 3)


def test_accounting_checks_archive_identity(tmp_path):
    archive = {"raw_proposals": 3, "unique_evaluations": 2, "repeated_proposals": 0,
               "refused_at_budget": 0, "refused_at_raw_cap": 0, "other_rejections": 0,
               "proxy_calls": 2, "benchmark_calls": 2, "budget": 2}
    path = _log(tmp_path / "seed_00.jsonl", archive=archive)
    with pytest.raises(ValueError, match="archive proposal identity"):
        verify_file(path, 2)


def test_accounting_compares_initial_populations_across_methods(tmp_path):
    first = _log(tmp_path / "seed_00.jsonl")
    second = _log(tmp_path / "method_b" / "seed_00.jsonl", initial=(2, 3))
    with pytest.raises(ValueError, match="initial populations differ"):
        verify_files([first, second], 2)
