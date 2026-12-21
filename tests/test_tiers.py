from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analysis import tiers
from src.representation import from_index


def record(index: int, f1: float, f2: float, **extra):
    return {"index": index, "encoding": list(from_index(index)), "f1": f1, "f2": f2, **extra}


class TierAnalysisTests(unittest.TestCase):
    def test_nearest_rank_caps_match_distinct_front_flops(self):
        rows = [record(i, 0.8 - i * 0.1, float(i + 1)) for i in range(4)]
        self.assertEqual(tiers.nearest_rank_caps(rows), [1.0, 2.0, 3.0, 4.0])

    def test_exact_front_loader_checks_dataset_caps_and_schema(self):
        rows = [record(i, 0.8 - i * 0.1, float(i + 1), feasible=True) for i in range(4)]
        artifact = {
            "dataset": "cifar10-valid", "n_encodings": 15625,
            "normalization_bounds": {"f1_min": 0.0, "f1_max": 1.0, "f2_min": 0.0, "f2_max": 5.0},
            "exact_front": rows, "exact_front_count": 4, "flops_caps": [1.0, 2.0, 3.0, 4.0],
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "exact.json"
            path.write_text(json.dumps(artifact), encoding="utf-8")
            self.assertEqual(tiers.load_exact_front(path, "cifar10-valid")["flops_caps"], artifact["flops_caps"])
            with self.assertRaisesRegex(tiers.TierAnalysisError, "dataset"):
                tiers.load_exact_front(path, "cifar100")

    def test_nondominated_selection_keeps_tied_architectures_and_uses_index_tie_break(self):
        rows = [
            record(11, 0.2, 2.0),
            record(3, 0.2, 2.0),
            record(20, 0.1, 2.5),
            record(21, 0.4, 3.0),  # dominated by index 11/3
        ]
        front = tiers.nondominated_records(rows)
        self.assertEqual({row["index"] for row in front}, {3, 11, 20})
        chosen = tiers.select_tier_candidate(rows, 2.0)
        self.assertEqual(chosen["index"], 3)

    def test_tier_selection_uses_only_validation_error_flops_and_project_index(self):
        rows = [
            record(0, 0.2, 2.0, test_accuracy=99.0),
            record(1, 0.1, 2.5, test_accuracy=1.0),
            record(2, 0.3, 1.0, test_accuracy=100.0),
        ]
        self.assertEqual(tiers.select_tier_candidate(rows, 2.0)["index"], 0)
        self.assertIsNone(tiers.select_tier_candidate(rows, 0.5))

    def test_cache_off_budget_counts_calls_and_cache_on_counts_unique(self):
        rows = [record(4, 0.3, 2.0), record(4, 0.3, 2.0), record(8, 0.2, 1.0)]
        self.assertEqual(len(tiers.records_at_budget(rows, 2, count_mode="calls")), 2)
        self.assertIsNone(tiers.records_at_budget(rows, 3, count_mode="unique"))

    def test_duplicate_architecture_with_changed_objectives_is_rejected(self):
        with self.assertRaisesRegex(tiers.TierAnalysisError, "inconsistent objectives"):
            tiers.unique_architectures([record(4, 0.3, 2.0), record(4, 0.31, 2.0)])

    def test_sidecar_records_are_validated_and_loaded(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "evals.jsonl"
            path.write_text(json.dumps(record(13, 0.4, 30.0)) + "\n", encoding="utf-8")
            self.assertEqual(tiers.load_jsonl(path)[0]["index"], 13)
            path.write_text(json.dumps({"index": 13, "encoding": [0], "f1": 0.4, "f2": 30.0}), encoding="utf-8")
            with self.assertRaises(tiers.TierAnalysisError):
                tiers.load_jsonl(path)

    def test_missing_run_pair_is_reported_and_not_treated_as_empty_tier(self):
        with TemporaryDirectory() as tmp:
            missing = tiers._load_run(Path(tmp), "cifar10", "nsga2_repair", 7)
            self.assertEqual(missing["status"], "missing")
            self.assertIn("missing input file", missing["error"])

    def test_seed_summary_reports_n_and_descriptive_statistics(self):
        summary = tiers._summarize([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["median"], 2.5)
        self.assertEqual(summary["q1"], 1.75)
        self.assertEqual(summary["q3"], 3.25)
        self.assertAlmostEqual(summary["std"], tiers.stdev([1.0, 2.0, 3.0, 4.0]))
        empty = tiers._summarize([])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["mean"])

    def test_budget_count_mode_is_explicit_for_cache_off(self):
        self.assertEqual(tiers.METHODS["cifar10"].count("nsga2_cache_off"), 1)
        self.assertEqual(tiers.DATASETS["cifar10"], "cifar10-valid")
        self.assertEqual(tiers.BUDGETS, (500, 1000))

    def test_csv_output_keeps_empty_values_blank_not_zero(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "table.csv"
            tiers._write_csv(path, [{"method": "x", "test_accuracy": None}], ["method", "test_accuracy"])
            self.assertEqual(path.read_text(encoding="utf-8").splitlines(), ["method,test_accuracy", "x,"])

    def test_hv_and_igd_match_existing_metric_helpers(self):
        from analysis.metrics import hv_fraction, igd

        bounds = {"f1_min": 0.0, "f1_max": 1.0, "f2_min": 0.0, "f2_max": 10.0}
        exact_rows = [record(0, 0.1, 8.0), record(1, 0.3, 4.0), record(2, 0.8, 1.0)]
        exact = {"exact_front": exact_rows, "normalization_bounds": bounds}
        run = [record(3, 0.2, 7.0), record(4, 0.5, 3.0), record(5, 0.9, 1.5)]
        actual = tiers.run_metrics(run, exact, 3, count_mode="unique")
        points = [(r["f1"], r["f2"]) for r in run]
        self.assertAlmostEqual(actual["hv_fraction"], hv_fraction(points, exact_rows, bounds))
        self.assertAlmostEqual(actual["igd"], igd(points, exact_rows, bounds))

    def test_incomplete_checkpoint_is_not_fabricated_as_zero(self):
        rows = [record(0, 0.1, 1.0)]
        exact = {"exact_front": rows, "normalization_bounds": {"f1_min": 0.0, "f1_max": 1.0, "f2_min": 0.0, "f2_max": 2.0}}
        result = tiers.run_metrics(rows, exact, 500, count_mode="unique")
        self.assertFalse(result["reached"])
        self.assertIsNone(result["hv_fraction"])
        self.assertIsNone(result["igd"])

    def test_svg_plot_writers_emit_metric_and_method_data(self):
        rows = [
            {"method": "nsga2_repair", "checkpoint": 500, "reached": True, "hv_fraction": 0.9, "igd": 0.1},
            {"method": "nsga2_repair", "checkpoint": 1000, "reached": True, "hv_fraction": 0.95, "igd": 0.05},
        ]
        with TemporaryDirectory() as tmp:
            curve = Path(tmp) / "curve.svg"
            box = Path(tmp) / "box.svg"
            tiers._write_curve_svg(curve, rows, ("nsga2_repair",), "hv_fraction", "HV fraction", "Test curve")
            tiers._write_boxplot_svg(box, rows, ("nsga2_repair",), "hv_fraction", "Test boxplot")
            curve_svg = curve.read_text(encoding="utf-8")
            box_svg = box.read_text(encoding="utf-8")
            self.assertIn('data-method="nsga2_repair"', curve_svg)
            self.assertIn("NSGA-II · Repair", curve_svg)
            self.assertIn("HV fraction", curve_svg)
            self.assertIn("IQR", curve_svg)
            self.assertNotIn("rotate(-55", box_svg)
            self.assertIn('data-method="nsga2_repair"', box_svg)
            self.assertIn("NSGA-II · Repair", box_svg)
            self.assertIn("Budget 500", box_svg)
            self.assertIn("Budget 1000", box_svg)
            self.assertIn("n=1", box_svg)


if __name__ == "__main__":
    unittest.main()
