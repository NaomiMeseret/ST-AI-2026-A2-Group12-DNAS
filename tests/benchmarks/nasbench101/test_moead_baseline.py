import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis.nasbench101_baselines import analyze
from experiments.nasbench101.run_baselines import execute, run_directory
from src.archive import ClassBudgetWrapper
from src.baselines import run_moead
from src.benchmarks.nasbench101.operators import Space, initialize
from src.representation import make_rngs
from tests.benchmarks.nasbench101.test_baselines import Logger, config, evaluator


class MOEADGraphTests(unittest.TestCase):
    def test_cached_child_and_neighbour_replacement(self):
        initial = initialize(np.random.default_rng(9), 5)

        class ControlledSpace(Space):
            def initialize(self, rng, n):
                return initial[:n]

            def crossover(self, a, b, rng, pc):
                return next(self.children), b

            def mutate(self, graph, rng, pm, enabled):
                return graph

        space = ControlledSpace()
        space.children = iter([initial[0], initial[4]])
        ev = evaluator()
        archive = ClassBudgetWrapper(ev, 5, space=space, max_raw_proposals=10000)
        cfg = {**config(5), "n_weights": 4, "neighbourhood": 2}
        log = Logger()
        result = run_moead(cfg, archive, make_rngs(0), log, space=space)
        self.assertEqual((result["achieved_unique"], ev.api.calls, result["stopped_by"]), (5, 5, "max_unique"))
        self.assertEqual(archive.counters()["cache_hits"], 1)
        self.assertGreater(result["n_replacements"], 0)
        self.assertEqual(len(result["history"]["records"]), 5)
        json.dumps(log.records, allow_nan=False)
        archive.check_identities()

    def test_seeded_budget_and_logging(self):
        runs = []
        for _ in range(2):
            ev, space = evaluator(), Space()
            cfg = {**config(1000), "mu": 40, "n_weights": 40, "neighbourhood": 5}
            result = run_moead(cfg, ev, make_rngs(0), Logger(), space=space)
            self.assertEqual((result["achieved_unique"], ev.api.calls, result["stopped_by"]),
                             (1000, 1000, "max_unique"))
            runs.append(result["history"])
        self.assertEqual(*runs)

    def test_runner_output_is_graph_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "mock.tfrecord"
            dataset.write_bytes(b"mock")
            cfg = {"dataset_path": str(dataset), "seeds": [0], "optimization": config(), "network": {}}
            root = execute(cfg, evaluator(), tmp, "moead", "synthetic")
            raw = json.loads((root / "raw/seed_00.json").read_text())
            meta = json.loads((root / "experiment_metadata.json").read_text())
            self.assertEqual(raw["status"], "complete")
            self.assertEqual(raw["counters"]["unique_evaluations"], 20)
            self.assertIn("matrix", raw["evaluations"][0]["graph"])
            self.assertEqual(meta["method_settings"]["neighbourhood"], 4)

    def test_named_run_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "mock.tfrecord"
            dataset.write_bytes(b"mock")
            cfg = {"dataset_path": str(dataset), "seeds": [0], "optimization": config(), "network": {}}
            root = execute(cfg, evaluator(), tmp, "moead", "synthetic", run_name="full_experiment")
            self.assertEqual(root, Path(tmp) / "moead/full_experiment")
            before = (root / "raw/seed_00.json").read_bytes()
            with self.assertRaises(FileExistsError):
                execute(cfg, evaluator(), tmp, "moead", "synthetic", run_name="full_experiment")
            self.assertEqual((root / "raw/seed_00.json").read_bytes(), before)
            for name in ("../other", "full/other", "run_01", ""):
                with self.assertRaises(ValueError):
                    run_directory(tmp, "moead", name)

    def test_focus_comparisons(self):
        reference = {"dataset_sha256": "mock", "network": {},
                     "exact_front": [{"f1": .1, "f2": 1}, {"f1": .4, "f2": 5}],
                     "normalization_bounds": {"f1_min": 0, "f1_max": 1, "f2_min": 0, "f2_max": 10}}
        with tempfile.TemporaryDirectory() as tmp:
            roots = []
            for label in ("NSGA-II-Repair", "RS", "REA", "MOEA/D"):
                root = Path(tmp) / label.replace("/", "_")
                (root / "raw").mkdir(parents=True)
                meta = {"benchmark": "nasbench101", "dataset": "cifar10", "epochs": 108,
                        "dataset_checksum": "mock", "algorithm": label,
                        "config": {"optimization": {"max_unique": 2}, "network": {}}}
                (root / "experiment_metadata.json").write_text(json.dumps(meta))
                raw = {"seed": 0, "status": "complete", "stopped_by": "max_unique",
                       "evaluations": [{"canonical_hash": "a", "f1": .1, "f2": 1},
                                       {"canonical_hash": "b", "f1": .4, "f2": 5}]}
                (root / "raw/seed_00.json").write_text(json.dumps(raw))
                roots.append(root)
            result = analyze(roots, reference, budget=2, focus="MOEA/D")
            self.assertEqual(len(result["comparisons"]), 6)
            self.assertEqual(result["difference"], "MOEA/D minus method")
            self.assertTrue(all(r["comparator"] == "MOEA/D" and r["n_pairs"] == 1
                                for r in result["comparisons"]))
