import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.nasbench101.run import execute
from src.archive import ClassBudgetWrapper
from src.benchmarks.nasbench101.encoding import encode, decode
from src.benchmarks.nasbench101.evaluator import Evaluator101
from src.benchmarks.nasbench101.flops import network_flops
from src.benchmarks.nasbench101.hashing import canonical_hash
from src.benchmarks.nasbench101.operators import Space, initialize, repair, crossover, mutate
from src.benchmarks.nasbench101.validity import is_valid, prune
from src.representation import make_rngs
from src.proposal import ProposalCounters, Status, process_proposal
from src.search import run_nsga2

OP = "conv1x1-bn-relu"


def graph():
    return encode([[0, 1, 0], [0, 0, 1], [0, 0, 0]], ["input", OP, "output"])


class FakeAPI:
    def __init__(self):
        self.calls = 0
        self.environment = {"python": "test", "packages": {"tensorflow": "test"}}

    def is_valid(self, spec):
        return True

    def get_metrics_from_spec(self, spec):
        self.calls += 1
        return {"trainable_parameters": 100}, {108: [
            {"final_validation_accuracy": .8}, {"final_validation_accuracy": .9}
        ]}


class Logger:
    def log(self, record):
        json.dumps(record)


def evaluator():
    return Evaluator101(api=FakeAPI(), model_spec=lambda **kwargs: kwargs)


def config():
    return dict(seed=0, mu=4, lam=4, max_unique=8, max_generations=3, max_proposals=100)


class GraphTests(unittest.TestCase):
    def test_roundtrip_and_pruning(self):
        g = graph()
        a, ops = decode(g)
        self.assertEqual(encode(a, ops), g)
        extended = encode([[0,1,0,0], [0,0,0,1], [0,0,0,0], [0,0,0,0]],
                          ["input", OP, "maxpool3x3", "output"])
        self.assertEqual(prune(extended), g)
        self.assertEqual(canonical_hash(g), canonical_hash(extended))

    def test_invalid_and_repair(self):
        bad = encode([[0,0], [0,0]], ["input", "output"])
        self.assertFalse(is_valid(bad))
        self.assertTrue(is_valid(repair(bad, np.random.default_rng(1))))
        self.assertFalse(is_valid(encode([[0,0], [1,0]], ["input", "output"])))
        self.assertFalse(is_valid(encode([[0,1], [0,0]], ["input", "bad"])))

    def test_network_flops(self):
        g = graph()
        # One 1x1 projection and one 1x1 convolution, plus stem, pooling, head.
        self.assertEqual(network_flops(g, resolution=2, stem_channels=4, stacks=1,
                                       modules=1, classes=10),
                         2*4*3*3*3*4 + 2*4*4*4 + 2*4*4*4 + 4*4 + 2*4*10)

    def test_evaluation_and_cache(self):
        ev = evaluator()
        wrapper = ClassBudgetWrapper(ev, 2, space=Space())
        a = graph()
        self.assertAlmostEqual(wrapper.evaluate(a)[0], .15)
        wrapper.evaluate(a)
        self.assertEqual(wrapper.n_unique(), 1)
        self.assertEqual(ev.api.calls, 1)
        self.assertEqual(ev.n_trials(a), 2)

    def test_missing_repeats(self):
        ev = evaluator()
        ev.api.get_metrics_from_spec = lambda spec: ({}, {108: [{}]})
        with self.assertRaises(ValueError):
            ev.evaluate(graph())

    def test_variation_and_initialization(self):
        rng = np.random.default_rng(8)
        pop = initialize(rng, 20)
        self.assertEqual(len({canonical_hash(g) for g in pop}), 20)
        for child in crossover(pop[0], pop[1], rng, 1):
            fixed = repair(mutate(child, rng, 1), rng)
            self.assertTrue(is_valid(fixed))

    def test_repair_caps_edges_and_is_seed_deterministic(self):
        matrix = np.triu(np.ones((7, 7), dtype=np.int8), 1)
        dense = encode(matrix, ["input", *([OP] * 5), "output"])
        first = repair(dense, np.random.default_rng(19))
        second = repair(dense, np.random.default_rng(19))
        self.assertIsNotNone(first)
        self.assertEqual(first, second)
        self.assertTrue(is_valid(first))
        self.assertLessEqual(int(np.asarray(first.matrix).sum()), 9)

    def test_repair_rejects_uninterpretable_graphs(self):
        bad_op = encode([[0, 1, 0], [0, 0, 1], [0, 0, 0]],
                        ["input", "bad", "output"])
        bad_cycle = encode([[0, 1, 0], [1, 0, 1], [0, 0, 0]],
                           ["input", OP, "output"])
        self.assertIsNone(repair(bad_op, np.random.default_rng(0)))
        self.assertIsNone(repair(bad_cycle, np.random.default_rng(0)))

    def test_proposal_processing_records_repair_duplicate_and_failure(self):
        ev = evaluator()
        counters = ProposalCounters()
        disconnected = encode([[0, 0], [0, 0]], ["input", "output"])
        first = process_proposal(
            disconnected, ev, counters, repair_enabled=True,
            repair_rng=np.random.default_rng(4), space=Space(),
        )
        second = process_proposal(
            disconnected, ev, counters, repair_enabled=True,
            repair_rng=np.random.default_rng(4), space=Space(),
        )
        self.assertIs(first.status, Status.EVALUATED)
        self.assertIs(second.status, Status.DUPLICATE)
        self.assertEqual(counters.n_infeasible, 2)
        self.assertEqual(counters.n_repaired, 2)
        self.assertEqual(counters.n_duplicates, 1)
        self.assertEqual(counters.n_invalid, 0)
        self.assertEqual(counters.n_repair_failed, 0)
        self.assertEqual(ev.n_unique(), 1)
        self.assertEqual(ev.api.calls, 1)

        invalid = encode([[0, 1, 0], [0, 0, 1], [0, 0, 0]],
                         ["input", "bad", "output"])
        failed = process_proposal(
            invalid, ev, counters, repair_enabled=True,
            repair_rng=np.random.default_rng(4), space=Space(),
        )
        self.assertIs(failed.status, Status.REPAIR_FAILED)
        self.assertEqual(counters.n_infeasible, 3)
        self.assertEqual(counters.n_invalid, 1)
        self.assertEqual(counters.n_repair_failed, 1)

    def test_shared_search(self):
        ev = evaluator()
        wrapper = ClassBudgetWrapper(ev, 8, space=Space())
        result = run_nsga2(config(), wrapper, make_rngs(0), Logger(), space=Space())
        self.assertLessEqual(result["achieved_unique"], 8)
        self.assertEqual(len(result["history"]["records"]), wrapper.n_unique())
        self.assertTrue(all(is_valid(g) for g in result["population"]))

    def test_reporting(self):
        cfg = json.loads(Path("configs/nasbench101/nsga2_repair.json").read_text())
        cfg.update(seeds=[0, 1], optimization=config())
        with tempfile.TemporaryDirectory() as directory:
            ev = evaluator()
            root = execute(cfg, ev, directory)
            self.assertEqual(len(list((root / "raw").glob("seed_*.json"))), 2)
            self.assertTrue((root / "processed/aggregate_metrics.csv").is_file())
            self.assertTrue((root / "report/NASBench101_Experimental_Report.md").is_file())
            raw = json.loads((root / "raw/seed_00.json").read_text())
            self.assertEqual(raw["status"], "complete", raw["error"])
            metadata = json.loads((root / "report/experiment_metadata.json").read_text())
            self.assertEqual(metadata["nasbench101_worker_environment"], ev.environment)
            self.assertIn("started_at_utc", raw)
            self.assertIn("finished_at_utc", raw)
            self.assertIn("n_invalid", raw["proposal_counters"])
