import csv
import json

from experiments.evoxbench.analyze_results import analyze


def test_analyzer_writes_tables_report_figures_and_tracks_missing_seeds(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    raw_dir = tmp_path / "raw" / "small"
    raw_dir.mkdir(parents=True)
    results_dir = tmp_path / "results"
    config = {
        "benchmark": "evoxbench", "task": "C-10/MOP3", "mu": 2,
        "max_unique": 2, "seeds": [0, 1], "output_dir": str(raw_dir),
    }
    (config_dir / "nsga2_test.json").write_text(json.dumps(config), encoding="utf-8")
    records = [
        {"record_type": "header", "run_metadata": {"flops_unit": "verified test scale"}},
        {"record_type": "generation", "generation": 0,
         "population_F": [[0.2, 10.0], [0.1, 20.0]]},
        {"record_type": "final", "seed": 0, "achieved_unique": 2,
         "generations_completed": 0, "total_proposals": 2, "stopped_by": "max_unique",
         "history": [{"encoding": [0, 0, 0, 0, 0], "f1": 0.2, "f2": 10.0},
                     {"encoding": [1, 1, 1, 1, 1], "f1": 0.1, "f2": 20.0}]},
    ]
    (raw_dir / "seed_00.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )

    summaries, aggregate = analyze(config_dir, results_dir)

    assert [row["status"] for row in summaries] == ["complete", "missing"]
    assert aggregate[0]["complete_seeds"] == 1
    assert aggregate[0]["missing_seeds"] == 1
    expected = [
        results_dir / "processed/per_seed_results.csv",
        results_dir / "processed/aggregate_metrics.csv",
        results_dir / "processed/evaluation_history.csv",
        results_dir / "processed/pareto_solutions.csv",
        results_dir / "report/EvoXBench_Experimental_Report.md",
        results_dir / "figures/nsga2_test_pareto.svg",
        results_dir / "figures/nsga2_test_validation_convergence.svg",
        results_dir / "figures/nsga2_test_flops_convergence.svg",
    ]
    assert all(path.exists() for path in expected)
    with (results_dir / "processed/per_seed_results.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["best_validation_error"] == "0.1"
    assert "verified test scale" in (results_dir / "report/EvoXBench_Experimental_Report.md").read_text(encoding="utf-8")
