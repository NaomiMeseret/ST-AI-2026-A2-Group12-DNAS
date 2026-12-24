from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.algorithms.qnehvi import QNEHVIConfig, run_qnehvi
from src.algorithms.qnehvi.objective_transform import normalize_minimization, reference_to_botorch, to_botorch_maximization
from src.algorithms.qnehvi.initialization import load_initial_observations
from src.algorithms.qnehvi.adapters.evoxbench import EvoXBenchAdapter
from src.algorithms.qnehvi.adapters.nasbench101 import NASBench101Adapter
from src.algorithms.qnehvi.adapters.nasbench201 import NASBench201Adapter
from src.algorithms.qnehvi.adapters.nasbench301 import NASBench301Adapter
from src.benchmarks.evoxbench.evaluator import EvoXEvaluator
from src.benchmarks.evoxbench.operators import random_architecture as random_evox_architecture
from tests.benchmarks.evoxbench.fakes import FakeC10MOP3
from experiments.qnehvi.process_results import process
from experiments.qnehvi.run import main as run_main
from src.algorithms.qnehvi import optimizer as qnehvi_optimizer
from src.benchmarks.nasbench101.operators import initialize
from src.benchmarks.nasbench301.operators import random_architecture
from src.benchmarks.nasbench301.evaluator import NB301Evaluator
from src.benchmark.evaluator import Evaluator as NB201Evaluator
from tests.test_evaluator import FakeAPI


class FormulaEvaluator:
    def __init__(self): self.calls = 0
    def evaluate(self, candidate):
        self.calls += 1
        digest = hashlib.sha256(repr(candidate).encode()).digest()
        x = np.frombuffer(digest, dtype=np.uint8).astype(float)
        return float((x[:8].mean() / 255.0) * 0.7 + 0.05), float(x[8:].var() * 1000.0 + 0.1)


class TestObjectiveTransform(unittest.TestCase):
    def test_minimization_normalization_and_negation(self):
        bounds = np.array([[0.0, 10.0], [1.0, 30.0]])
        values = np.array([[0.5, 20.0], [1.0, 10.0]])
        np.testing.assert_allclose(normalize_minimization(values, bounds), [[0.5, 0.5], [1, 0]])
        np.testing.assert_allclose(to_botorch_maximization(values, bounds), [[-0.5, -0.5], [-1, 0]])
        np.testing.assert_allclose(reference_to_botorch((1.1, 1.1)), [-1.1, -1.1])
        with self.assertRaises(ValueError): normalize_minimization(values, [[0, 0], [0, 1]])


class TestQNEHVIAdapters(unittest.TestCase):
    def _exercise(self, adapter, candidates, feature_dim):
        ev = adapter.evaluator
        initial = candidates[:4]
        initial_y = np.asarray([adapter.evaluate(c) for c in initial], dtype=float)
        self.assertEqual(initial_y.shape, (4, 2))
        self.assertTrue(all(adapter.valid(c) for c in initial))
        self.assertEqual(np.asarray(adapter.feature(initial[0])).shape, (feature_dim,))
        with tempfile.TemporaryDirectory() as td:
            result = run_qnehvi(adapter, QNEHVIConfig(seed=4, budget=5, candidate_pool_size=12,
                mc_samples=8, model_maxiter=50), np.array([[0, 0], [1, 2e9]], dtype=float),
                initial_candidates=initial, initial_objectives=initial_y,
                initial_evaluation_seconds=0.25, run_dir=td)
            self.assertEqual(result.counters["n_unique"], 5)
            self.assertEqual(result.counters["n_calls"], 1)
            self.assertEqual(result.status, "complete")
            self.assertTrue(Path(result.output).is_file())
            self.assertTrue(Path(result.checkpoint).is_file())
            saved = json.loads(Path(result.output).read_text())
            self.assertEqual(len(saved["records"]), 5)
            self.assertEqual(saved["records"][0]["f1"], initial_y[0, 0])
            self.assertIn("surrogate_fit_seconds", saved["runtime"])
            self.assertGreaterEqual(saved["runtime"]["benchmark_evaluation_seconds"], 0.25)

    def test_nasbench201_real_representation_mock_evaluator(self):
        ev = FormulaEvaluator(); adapter = NASBench201Adapter(ev, "cifar10-valid")
        candidates = [tuple((i + j) % 5 for j in range(6)) for i in range(20)]
        self._exercise(adapter, candidates, 30)

    def test_nasbench201_three_dataset_keys(self):
        for dataset in ("cifar10-valid", "cifar100", "ImageNet16-120"):
            api = FakeAPI()
            adapter = NASBench201Adapter(NB201Evaluator(api=api, dataset=dataset), dataset)
            candidate = (0, 1, 2, 3, 4, 0)
            self.assertEqual(adapter.dataset, dataset)
            self.assertTrue(adapter.valid(candidate))
            self.assertEqual(adapter.deserialize(adapter.serialize(candidate)), candidate)
            self.assertAlmostEqual(adapter.evaluate(candidate)[0], 0.085)
            self.assertEqual(api.infos[candidate].metric_calls, [(dataset, "x-valid", None, False)])
            self.assertEqual(api.infos[candidate].compute_cost_calls, [dataset])

    def test_per_seed_reset_preserves_adapter_but_resets_mock_call_counter(self):
        evaluator = FormulaEvaluator()
        adapter = NASBench201Adapter(evaluator, "cifar100")
        adapter.evaluate((0, 0, 0, 0, 0, 0))
        self.assertEqual(evaluator.calls, 1)
        adapter.reset_run_state()
        self.assertEqual(evaluator.calls, 0)

    def test_duplicate_filtering_and_budget(self):
        ev = FormulaEvaluator(); adapter = NASBench201Adapter(ev, "cifar10-valid")
        initial = [tuple((i + j) % 5 for j in range(6)) for i in range(4)]
        y = np.asarray([adapter.evaluate(x) for x in initial])
        fresh = (4, 4, 4, 4, 4, 4)
        adapter.generate_candidates = lambda rng, n: [initial[0], fresh, fresh]
        with tempfile.TemporaryDirectory() as td:
            result = run_qnehvi(adapter, QNEHVIConfig(3, budget=5, candidate_pool_size=3,
                mc_samples=8, model_maxiter=60), [[0, 0], [1, 2e9]], initial_candidates=initial,
                initial_objectives=y, run_dir=td)
        self.assertEqual(result.counters["n_unique"], 5)
        self.assertEqual(result.counters["n_calls"], 1)
        self.assertEqual(result.counters["n_cache_hits"], 0)
        self.assertGreaterEqual(result.counters["n_duplicates"], 2)

    def test_nasbench101_real_graph_representation_mock_evaluator(self):
        ev = FormulaEvaluator(); adapter = NASBench101Adapter(ev)
        candidates = initialize(np.random.default_rng(41), 20)
        self._exercise(adapter, candidates, 64)

    def test_nasbench301_real_encoding_mock_evaluator(self):
        class Surrogate:
            def predict(self, genotype):
                digest = hashlib.sha256(str(genotype).encode()).digest()
                return 80.0 + digest[0] / 20.0
        ev = NB301Evaluator(surrogate=Surrogate()); adapter = NASBench301Adapter(ev)
        rng = np.random.default_rng(42)
        candidates = [random_architecture(rng) for _ in range(20)]
        self._exercise(adapter, candidates, 32)

    def test_evoxbench_existing_representation_and_evaluator_with_mock_backend(self):
        ev = EvoXEvaluator(benchmark=FakeC10MOP3())
        adapter = EvoXBenchAdapter(ev)
        rng = np.random.default_rng(42)
        candidates = [random_evox_architecture(rng) for _ in range(20)]
        self._exercise(adapter, candidates, 40)


class TestInitializationAndRecovery(unittest.TestCase):
    def test_seeded_run_and_checkpoint_resume_match_uninterrupted_choices(self):
        adapter = NASBench201Adapter(FormulaEvaluator(), "cifar10-valid")
        initial = adapter.generate_candidates(np.random.default_rng(7), 4)
        y = [adapter.evaluate(x) for x in initial]
        config = QNEHVIConfig(7, budget=7, candidate_pool_size=12, mc_samples=8)
        bounds = [[0, 0], [1, 2e9]]
        snapshots = []
        write = qnehvi_optimizer._atomic_json

        def capture(path, data):
            write(path, data)
            if Path(path).name == "checkpoint.json" and data["counters"]["n_unique"] == 5:
                snapshots.append(json.loads(json.dumps(data)))

        with tempfile.TemporaryDirectory() as td:
            with patch.object(qnehvi_optimizer, "_atomic_json", side_effect=capture):
                full = run_qnehvi(adapter, config, bounds, initial_candidates=initial,
                                 initial_objectives=y, run_dir=Path(td) / "full")
            resume_dir = Path(td) / "resumed"; resume_dir.mkdir()
            (resume_dir / "checkpoint.json").write_text(json.dumps(snapshots[-1]))
            resumed = run_qnehvi(adapter, config, bounds, run_dir=resume_dir, resume=True)
            self.assertEqual([r["key"] for r in full.observations], [r["key"] for r in resumed.observations])
            self.assertEqual(full.counters, resumed.counters)

    def test_verified_initial_records_and_seed(self):
        ev = FormulaEvaluator(); adapter = NASBench201Adapter(ev, "cifar10-valid")
        rows = []
        for i in range(4):
            c = tuple((i + j) % 5 for j in range(6))
            rows.append({"architecture": list(c), "key": adapter.key(c), "f1": 0.1 + i * 0.1, "f2": 10 + i})
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "initial.json"; path.write_text(json.dumps({"seed": 7, "records": rows}))
            cands, y = load_initial_observations(path, adapter, expected_seed=7, bounds=[[0, 0], [1, 20]])
            self.assertEqual(len(cands), 4); self.assertEqual(y.shape, (4, 2))
            with self.assertRaises(ValueError): load_initial_observations(path, adapter, expected_seed=8)

    def test_checkpoint_detects_objective_tampering(self):
        ev = FormulaEvaluator(); adapter = NASBench201Adapter(ev, "cifar10-valid")
        initial = [tuple((i + j) % 5 for j in range(6)) for i in range(3)]
        y = np.asarray([adapter.evaluate(x) for x in initial])
        with tempfile.TemporaryDirectory() as td:
            run_qnehvi(adapter, QNEHVIConfig(1, budget=3, mc_samples=8), [[0, 0], [1, 2e9]],
                       initial_candidates=initial, initial_objectives=y, run_dir=td)
            cp = Path(td) / "checkpoint.json"; data = json.loads(cp.read_text())
            data["records"][0]["f1"] += 0.00001
            cp.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "integrity"):
                run_qnehvi(adapter, QNEHVIConfig(1, budget=3, mc_samples=8), [[0, 0], [1, 2e9]], run_dir=td, resume=True)

    def test_checkpoint_resume_continues_budget(self):
        ev = FormulaEvaluator(); adapter = NASBench201Adapter(ev, "cifar10-valid")
        initial = [tuple((i + j) % 5 for j in range(6)) for i in range(4)]
        y = np.asarray([adapter.evaluate(x) for x in initial])
        cfg = QNEHVIConfig(11, budget=5, candidate_pool_size=12, mc_samples=8, model_maxiter=60)
        with tempfile.TemporaryDirectory() as td:
            run_qnehvi(adapter, cfg, [[0, 0], [1, 2e9]], initial_candidates=initial,
                       initial_objectives=y, run_dir=td)
            cp = Path(td) / "checkpoint.json"
            state = json.loads(cp.read_text())
            previous_total = state["runtime"]["total_seconds"]
            state["status"] = "running"
            state["records"].pop()
            state["counters"]["n_unique"] = 4
            state["counters"]["n_calls"] = 0
            state["hypervolume_history"] = state["hypervolume_history"][:1]
            cp.write_text(json.dumps(state))
            resumed = run_qnehvi(adapter, cfg, [[0, 0], [1, 2e9]], run_dir=td, resume=True)
            self.assertEqual(resumed.counters["n_unique"], 5)
            self.assertEqual(resumed.status, "complete")
            self.assertGreaterEqual(resumed.runtime["total_seconds"], previous_total)

    def test_result_processing_uses_exact_front_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"; seed = root / "seed_00"; seed.mkdir(parents=True)
            (seed / "result.json").write_text(json.dumps({"status": "complete", "seed": 0,
                "records": [{"key": "a", "f1": .2, "f2": 20}, {"key": "b", "f1": .4, "f2": 10}],
                "pareto_front": [{"key": "a", "f1": .2, "f2": 20}],
                "counters": {"n_unique": 2, "n_calls": 2, "n_duplicates": 0, "n_invalid": 0},
                "runtime": {"total_seconds": 1, "surrogate_fit_seconds": 0.3,
                            "acquisition_selection_seconds": 0.2}}))
            front = Path(td) / "front.json"
            front.write_text(json.dumps({"normalization_bounds": {"f1_min": 0, "f1_max": 1,
                "f2_min": 0, "f2_max": 100}, "exact_front": [{"f1": .1, "f2": 90}]}))
            report = process(root, Path(td) / "summary.json", front)
            self.assertEqual(report["n_completed"], 1)
            self.assertIn("hv_fraction", report["runs"][0])
            self.assertTrue((Path(td) / "summary.json").is_file())

    def test_result_processing_writes_paired_tables_and_dependency_free_figures(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "q_run"; baseline = Path(td) / "baseline" / "raw"
            qseed = root / "seed_00"; qseed.mkdir(parents=True); baseline.mkdir(parents=True)
            q_records = [{"key": f"q{i}", "architecture": [i], "f1": .2, "f2": .4} for i in range(1000)]
            b_records = [{"canonical_hash": f"b{i}", "graph": [i], "f1": .3, "f2": .4} for i in range(1000)]
            qdata = {"status": "complete", "seed": 0, "benchmark": "nasbench101", "dataset": "cifar10",
                "records": q_records, "pareto_front": q_records[:1],
                "counters": {"n_unique": 1000, "n_calls": 960, "n_duplicates": 2, "n_invalid": 0},
                "runtime": {"total_seconds": 3.0, "surrogate_fit_seconds": 1.0, "acquisition_selection_seconds": 1.0}}
            (qseed / "result.json").write_text(json.dumps(qdata))
            (baseline / "seed_00.json").write_text(json.dumps({"status": "complete", "seed": 0, "evaluations": b_records}))
            front = Path(td) / "front.json"
            front.write_text(json.dumps({"exact_front": [{"f1": .1, "f2": .1}],
                "normalization_bounds": {"f1_min": 0, "f1_max": 1, "f2_min": 0, "f2_max": 1}}))
            output = Path(td) / "processed" / "summary.json"
            report = process(root, output, front, Path(td) / "baseline")
            self.assertEqual(report["n_completed"], 1)
            self.assertEqual(report["paired_comparison"]["n_pairs"], 1)
            self.assertTrue(output.with_name("per_seed_metrics.csv").is_file())
            self.assertTrue(output.with_name("aggregate_metrics.csv").is_file())
            self.assertTrue(output.with_name("pareto_solutions.csv").is_file())
            self.assertTrue((output.parent / "figures/hv_fraction_convergence.svg").is_file())
            self.assertTrue((output.parent / "figures/hv_fraction_boxplot.svg").is_file())

    def test_runner_resumes_partial_seed_set_and_keeps_incremental_summary(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "run"
            config_path = Path(td) / "config.json"
            config_path.write_text(json.dumps({
                "mode": "mock", "benchmark": "nasbench201", "dataset": "cifar10-valid",
                "mock_bounds": [[0, 0], [1, 2e9]], "budget": 5, "seeds": [0, 1],
                "output_root": str(Path(td) / "outputs"),
                "optimizer": {"candidate_pool_size": 12, "mc_samples": 8, "model_maxiter": 100},
            }))
            run_main(["--config", str(config_path), "--mock", "--seed", "0", "--run-dir", str(root)])
            first = json.loads((root / "summary.json").read_text())
            self.assertEqual([row["seed"] for row in first["runs"]], [0])
            run_main(["--config", str(config_path), "--mock", "--resume", "--run-dir", str(root)])
            final = json.loads((root / "summary.json").read_text())
            self.assertEqual([row["seed"] for row in final["runs"]], [0, 1])
            self.assertTrue(all(row["status"] == "complete" for row in final["runs"]))
            self.assertEqual(json.loads((root / "seed_00/result.json").read_text())["counters"]["n_unique"], 5)
            self.assertEqual(json.loads((root / "seed_01/result.json").read_text())["counters"]["n_unique"], 5)


if __name__ == "__main__": unittest.main()
