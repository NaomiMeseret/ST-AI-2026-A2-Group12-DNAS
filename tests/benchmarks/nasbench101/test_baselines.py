import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from analysis.nasbench101_baselines import analyze, score_run
from analysis.metrics import hv_fraction, igd
from experiments.nasbench101.run_baselines import execute, load_reference, DEFAULT_REFERENCE
from src.archive import ClassBudgetWrapper
from src.baselines import run_random_search, run_regularized_evolution
from src.benchmarks.nasbench101.encoding import encode
from src.benchmarks.nasbench101.evaluator import Evaluator101
from src.benchmarks.nasbench101.hashing import canonical_hash
from src.benchmarks.nasbench101.operators import Space, initialize, mutate, repair
from src.benchmarks.nasbench101.validity import is_valid
from src.representation import make_rngs


class FakeAPI:
    def __init__(self):
        self.calls = 0

    def is_valid(self, spec):
        return True

    def get_metrics_from_spec(self, spec):
        self.calls += 1
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True, default=lambda x: x.tolist()).encode()).digest()
        accuracy = .70 + .25 * int.from_bytes(digest[:4], "big") / (2**32 - 1)
        return {"trainable_parameters": 42}, {108: [
            {"final_validation_accuracy": accuracy}, {"final_validation_accuracy": accuracy}]}


def evaluator():
    return Evaluator101(api=FakeAPI(), model_spec=lambda **kwargs: kwargs)


class Logger:
    def __init__(self):
        self.records = []

    def log(self, record):
        self.records.append(record)


def config(budget=20):
    return dict(seed=0, mu=4, max_unique=budget, max_proposals=10000,
                budget_unit="canonical_class", pm=1/6, tournament=10)


class GraphBaselineTests(unittest.TestCase):
    def test_sampling_mutation_repair(self):
        rng = np.random.default_rng(7)
        graphs = initialize(rng, 10)
        self.assertTrue(all(map(is_valid, graphs)))
        for graph in graphs:
            child = repair(mutate(graph, rng, 1/6), rng)
            self.assertTrue(child is None or is_valid(child))
        disconnected = encode([[0, 0], [0, 0]], ["input", "output"])
        self.assertTrue(is_valid(repair(disconnected, rng)))

    def test_equivalent_graphs_reuse(self):
        a = encode([[0, 1, 0], [0, 0, 1], [0, 0, 0]],
                   ["input", "conv1x1-bn-relu", "output"])
        b = encode([[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
                   ["input", "conv1x1-bn-relu", "maxpool3x3", "output"])
        ev = evaluator()
        archive = ClassBudgetWrapper(ev, 2, space=Space())
        self.assertEqual(canonical_hash(a), canonical_hash(b))
        self.assertEqual(archive.evaluate(a), archive.evaluate(b))
        self.assertEqual((archive.n_unique(), ev.api.calls), (1, 1))
        self.assertEqual(archive.counters()["cache_hits"], 1)
        archive.check_identities()

    def test_budget_and_reproducibility(self):
        for search in (run_random_search, run_regularized_evolution):
            outcomes = []
            for _ in range(2):
                ev, space, log = evaluator(), Space(), Logger()
                cfg = config()
                archive = ClassBudgetWrapper(ev, cfg["max_unique"], space=space,
                                             max_raw_proposals=cfg["max_proposals"])
                result = search(cfg, archive, make_rngs(0), log, space=space)
                self.assertEqual((result["achieved_unique"], ev.api.calls), (20, 20))
                self.assertEqual(result["stopped_by"], "max_unique")
                self.assertEqual(len(result["history"]["records"]), 20)
                self.assertIn("graph", result["history"]["records"][0])
                if search is run_regularized_evolution:
                    self.assertEqual(len(log.records[0]["initial_population"]), 4)
                    self.assertEqual(ev.api.calls, len(archive.entries))
                archive.check_identities()
                outcomes.append(result["history"])
            self.assertEqual(*outcomes)

    def test_exact_thousand_classes(self):
        for search in (run_random_search, run_regularized_evolution):
            ev, space = evaluator(), Space()
            cfg = config(1000)
            cfg["mu"] = 40
            archive = ClassBudgetWrapper(ev, 1000, space=space, max_raw_proposals=cfg["max_proposals"])
            result = search(cfg, archive, make_rngs(0), Logger(), space=space)
            self.assertEqual((result["achieved_unique"], ev.api.calls, result["stopped_by"]),
                             (1000, 1000, "max_unique"))
            archive.check_identities()

    def test_aging_with_cached_child(self):
        class ControlledSpace(Space):
            def mutate(self, parent, rng, pm, enabled):
                child = next(self.children)
                return child

        space = ControlledSpace()
        initial = initialize(np.random.default_rng(12), 6)
        space.initialize = lambda rng, n: initial[:n]
        space.children = iter([initial[0], initial[4], initial[5]])
        cfg = config(6)
        ev = evaluator()
        archive = ClassBudgetWrapper(ev, 6, space=space, max_raw_proposals=cfg["max_proposals"])
        seen = []
        def winner(members, positions, lo, hi):
            seen.append([m[0] for m in members])
            return 0
        with patch("src.baselines.regularized_evolution.tournament_winner", side_effect=winner):
            result = run_regularized_evolution(cfg, archive, make_rngs(0), Logger(), space=space)
        self.assertEqual(seen[1], initial[:4])
        self.assertEqual(seen[2], initial[1:4] + [initial[4]])
        self.assertEqual(result["n_duplicates"], 1)
        self.assertEqual(ev.api.calls, 6)

    def test_saved_graphs_and_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "mock.tfrecord"
            dataset.write_bytes(b"mock")
            cfg = {"dataset_path": str(dataset), "seeds": [0], "optimization": config(), "network": {}}
            root = execute(cfg, evaluator(), tmp, "rea", "synthetic")
            run = json.loads((root / "raw/seed_00.json").read_text())
            self.assertEqual(run["status"], "complete")
            self.assertIn("matrix", run["evaluations"][0]["graph"])
            self.assertEqual(run["evaluations"][0]["metadata"]["n_trials"], 2)
            reference = {"exact_front": [{"f1": .1, "f2": 1}, {"f1": .5, "f2": 1e12}],
                         "normalization_bounds": {"f1_min": 0, "f1_max": 1, "f2_min": 0, "f2_max": 1e12}}
            score = score_run(run, reference, 20)
            self.assertTrue(np.isfinite(score["hv_fraction"]) and np.isfinite(score["igd"]))
            self.assertIsNone(score_run(run, reference, 21))

    def test_matched_analysis_excludes_incomplete(self):
        reference = {"dataset_sha256": "mock", "network": {},
                     "exact_front": [{"f1": .1, "f2": 1}, {"f1": .4, "f2": 5}],
                     "normalization_bounds": {"f1_min": 0, "f1_max": 1, "f2_min": 0, "f2_max": 10}}
        with tempfile.TemporaryDirectory() as tmp:
            roots = []
            for label in ("NSGA-II-Repair", "RS"):
                root = Path(tmp) / label
                (root / "raw").mkdir(parents=True)
                meta = {"benchmark": "nasbench101", "dataset": "cifar10", "epochs": 108,
                        "dataset_checksum": "mock", "algorithm": label,
                        "config": {"optimization": {"max_unique": 2}, "network": {}}}
                (root / "experiment_metadata.json").write_text(json.dumps(meta))
                for seed in (0, 1):
                    run = {"seed": seed, "status": "complete" if seed == 0 else "incomplete",
                           "stopped_by": "max_unique", "evaluations": [
                               {"canonical_hash": "a", "f1": .1, "f2": 1},
                               {"canonical_hash": "b", "f1": .4, "f2": 5}]}
                    (root / "raw" / f"seed_{seed:02d}.json").write_text(json.dumps(run))
                roots.append(root)
            result = analyze(roots, reference, budget=2)
            self.assertEqual([r["n_pairs"] for r in result["comparisons"]], [1, 1])
            self.assertEqual(result["comparisons"][0]["p_holm"], 1)
            self.assertIn(1, result["summaries"][1]["incomplete_or_missing"])

    @unittest.skipUnless(DEFAULT_REFERENCE.is_file(), "saved exact reference unavailable")
    def test_saved_reference_schema(self):
        reference = load_reference(DEFAULT_REFERENCE)
        self.assertEqual(len(reference["exact_front"]), 50)
        self.assertIn("f1_min", reference["normalization_bounds"])
        exact, bounds = reference["exact_front"], reference["normalization_bounds"]
        points = [[row["f1"], row["f2"]] for row in exact]
        self.assertAlmostEqual(hv_fraction(points, exact, bounds), 1.0)
        self.assertAlmostEqual(igd(points, exact, bounds), 0.0)


if __name__ == "__main__":
    unittest.main()
