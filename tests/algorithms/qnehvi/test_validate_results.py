import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.qnehvi.validate_results import validate
from src.algorithms.qnehvi import QNEHVIConfig, run_qnehvi
from src.algorithms.qnehvi.adapters.nasbench101 import NASBench101Adapter
from src.benchmarks.nasbench101.operators import initialize


class TestSavedResultValidation(unittest.TestCase):
    def test_checks_matched_records_and_detects_tampering(self):
        adapter = NASBench101Adapter(None)
        graphs = initialize(np.random.default_rng(4), 40)
        values = np.asarray([[0.2 + i / 1000, 60 - i] for i in range(40)])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            initial = root / "initial"; initial.mkdir()
            baseline = root / "baseline" / "raw"; baseline.mkdir(parents=True)
            run = root / "run" / "seed_00"
            records = [{"key": adapter.key(g), "architecture": adapter.serialize(g),
                        "f1": float(y[0]), "f2": float(y[1])} for g, y in zip(graphs, values)]
            (initial / "seed_00.json").write_text(json.dumps({"seed": 0, "records": records}))
            (baseline / "seed_00.json").write_text(json.dumps({"seed": 0, "status": "complete",
                "benchmark": "nasbench101", "dataset": "cifar10", "evaluations": [
                    {"canonical_hash": r["key"], "f1": r["f1"], "f2": r["f2"]} for r in records]}))
            front = root / "front.json"
            front.write_text(json.dumps({"normalization": {"bounds": {
                "f1_min": 0, "f1_max": 1, "f2_min": 0, "f2_max": 100}},
                "exact_front": [{"f1": 0.1, "f2": 1}]}))
            run_qnehvi(adapter, QNEHVIConfig(0, budget=40), [[0, 0], [1, 100]],
                       initial_candidates=graphs, initial_objectives=values, run_dir=run,
                       execution_metadata={"mode": "real"})
            args = (root / "run", root / "baseline", initial, front)
            self.assertEqual(validate(*args, seeds=[0], budget=40)["n_unique_total"], 40)
            result_path = run / "result.json"
            result = json.loads(result_path.read_text()); result["records"][0]["f1"] += 0.001
            result_path.write_text(json.dumps(result))
            with self.assertRaises(ValueError):
                validate(*args, seeds=[0], budget=40)


if __name__ == "__main__":
    unittest.main()
