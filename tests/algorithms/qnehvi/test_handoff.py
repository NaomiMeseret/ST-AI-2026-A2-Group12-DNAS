import json
import hashlib
from contextlib import chdir
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.qnehvi import workflow
from experiments.qnehvi.run import main as run_main
from src.algorithms.qnehvi.adapters.evoxbench_backend import EvoXValidationBackend
from src.algorithms.qnehvi import QNEHVIConfig, run_qnehvi
from src.algorithms.qnehvi import optimizer
from src.algorithms.qnehvi.adapters.evoxbench import EvoXBenchAdapter
from src.algorithms.qnehvi.adapters.nasbench201 import NASBench201Adapter
from src.algorithms.qnehvi.adapters.nasbench301 import NASBench301Adapter
from src.benchmark.evaluator import Evaluator as NB201Evaluator
from src.benchmarks.nasbench301.evaluator import NB301Evaluator
from src.benchmarks.evoxbench.evaluator import EvoXEvaluator
from tests.test_evaluator import FakeArchResults
from tests.benchmarks.evoxbench.fakes import FakeC10MOP3
from src.benchmarks.evoxbench.decoding import decode
from src.benchmarks.evoxbench.encoding import from_index
from src.algorithms.qnehvi.adapters.nasbench101 import NASBench101Adapter
from src.benchmarks.nasbench101.evaluator import Evaluator101
from tests.benchmarks.nasbench101.test_integration import FakeAPI, graph
from src.representation import from_index as nb201_from_index


class TestEvoXValidationRecords(unittest.TestCase):
    def test_uses_only_validation_repeats_and_costs(self):
        record = SimpleNamespace(phenotype="8:8:8:8:8",
            cifar10_valid={"hp90": [{"valid-accuracy": 80, "test-accuracy": 10},
                                     {"valid-accuracy": 90, "test-accuracy": 20}]},
            cost={"cifar10": {"hp90": {"params": 9999, "flops": 123}}})
        values = EvoXValidationBackend._objectives(record)
        np.testing.assert_allclose(values, (0.15, 9999, 123))
        record.cifar10_valid["hp90"] = []
        with self.assertRaisesRegex(ValueError, "No validation"):
            EvoXValidationBackend._objectives(record)

    def test_reference_covers_all_records_and_uses_two_objectives(self):
        records = {}
        for i in range(4):
            name = ":".join(map(str, decode(from_index(i))))
            records[name] = SimpleNamespace(phenotype=name,
                cifar10_valid={"hp90": [{"valid-accuracy": 80 + i}]},
                cost={"cifar10": {"hp90": {"params": 1000, "flops": 10 + i}}})
        backend = EvoXValidationBackend.__new__(EvoXValidationBackend)
        backend.records = SimpleNamespace(filter=lambda phenotype__in: [records[n] for n in phenotype__in])
        with patch("src.benchmarks.evoxbench.encoding.SPACE_SIZE", 4):
            reference = backend.reference()
        self.assertEqual(reference["evaluated_encodings"], 4)
        self.assertEqual(len(reference["exact_front"]), 4)
        self.assertEqual(reference["normalization_bounds"]["f2_max"], 13)
        backend.records = SimpleNamespace(filter=lambda **kwargs: [])
        with patch("src.benchmarks.evoxbench.encoding.SPACE_SIZE", 4):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                backend.reference()


class TestAdapterRecovery(unittest.TestCase):
    def test_nasbench101_deterministic_mock_regression(self):
        def run():
            api = FakeAPI()
            evaluator = Evaluator101(api=api, model_spec=lambda **kwargs: kwargs)
            adapter = NASBench101Adapter(evaluator)
            first = evaluator.evaluate(graph())
            self.assertAlmostEqual(first[0], 0.15)
            self.assertEqual(evaluator.n_trials(graph()), 2)
            self.assertEqual(evaluator.evaluate(graph()), first)
            self.assertEqual(api.calls, 1)
            config = QNEHVIConfig(17, budget=6, candidate_pool_size=12, mc_samples=8)
            initial = adapter.generate_candidates(np.random.default_rng(17), 4)
            values = [adapter.evaluate(candidate) for candidate in initial]
            result = run_qnehvi(adapter, config, [[0, 0], [1, 2e9]],
                                initial_candidates=initial, initial_objectives=values)
            self.assertEqual(result.counters["n_unique"], 6)
            self.assertTrue(all(np.isfinite([row["f1"], row["f2"]]).all()
                                for row in result.observations))
            return [row["key"] for row in result.observations]

        self.assertEqual(run(), run())

    def test_real_adapters_with_fake_backends_resume_without_repeating(self):
        class API:
            def __init__(self):
                self.calls = []

            def query_index_by_arch(self, arch):
                self.calls.append(arch)
                return int(hashlib.sha256(arch.encode()).hexdigest()[:8], 16)

            def query_meta_info_by_index(self, index, hp):
                self.assert_hp = hp
                return FakeArchResults(accuracy=75 + index % 20, flops=20 + index % 100)

        class Surrogate:
            def predict(self, genotype):
                digest = hashlib.sha256(str(genotype).encode()).digest()
                return 80 + digest[0] / 20

        adapters = [NASBench201Adapter(NB201Evaluator(api=API(), dataset=d), d)
                    for d in ("cifar10-valid", "cifar100", "ImageNet16-120")]
        adapters += [NASBench301Adapter(NB301Evaluator(surrogate=Surrogate())),
                     EvoXBenchAdapter(EvoXEvaluator(benchmark=FakeC10MOP3()))]
        for adapter in adapters:
            with self.subTest(benchmark=adapter.benchmark, dataset=adapter.dataset), tempfile.TemporaryDirectory() as td:
                initial = adapter.generate_candidates(np.random.default_rng(17), 4)
                values = [adapter.evaluate(c) for c in initial]
                self.assertEqual(np.asarray(values).shape, (4, 2))
                self.assertTrue(np.isfinite(values).all())
                config = QNEHVIConfig(17, budget=6, candidate_pool_size=12, mc_samples=8)
                bounds = [[0, 0], [1, 2e9]]
                snapshots = []
                write = optimizer._atomic_json

                def capture(path, data):
                    write(path, data)
                    if Path(path).name == "checkpoint.json" and data["counters"]["n_unique"] == 5:
                        snapshots.append(json.loads(json.dumps(data)))

                with patch.object(optimizer, "_atomic_json", side_effect=capture):
                    full = run_qnehvi(adapter, config, bounds, initial_candidates=initial,
                                     initial_objectives=values, run_dir=Path(td) / "full")
                resume = Path(td) / "resume"
                resume.mkdir()
                (resume / "checkpoint.json").write_text(json.dumps(snapshots[-1]))
                restored = run_qnehvi(adapter, config, bounds, run_dir=resume, resume=True)
                self.assertEqual([r["key"] for r in full.observations], [r["key"] for r in restored.observations])
                self.assertEqual(restored.counters["n_unique"], 6)
                self.assertEqual(restored.counters["n_calls"], 2)
                self.assertEqual(len({r["key"] for r in restored.observations}), 6)


class TestHandoffWorkflow(unittest.TestCase):
    def test_exports_missing_initials_without_overwriting(self):
        with tempfile.TemporaryDirectory() as td, chdir(td):
            raw = Path("results/raw/cifar10/nsga2_repair")
            raw.mkdir(parents=True)
            (raw / "seed_00.jsonl").write_text(json.dumps({
                "seed": 0, "dataset": "cifar10", "initial_population": list(range(40))
            }) + "\n")
            (raw / "seed_00.evals.jsonl").write_text("".join(json.dumps({
                "index": i, "encoding": nb201_from_index(i), "f1": 0.2, "f2": i + 1
            }) + "\n" for i in range(40)))
            config = {"dataset": "cifar10-valid", "seeds": [0],
                      "initial_observations_template": "exports/seed_{seed02}.json"}
            workflow._prepare_initials(config)
            output = Path("exports/seed_00.json")
            first = output.read_bytes()
            self.assertEqual(len(json.loads(first)["records"]), 40)
            workflow._prepare_initials(config)
            self.assertEqual(output.read_bytes(), first)

    def test_nb301_reference_requires_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "reference.json"
            path.write_text(json.dumps({"benchmark": "nasbench301", "dataset": "cifar10"}))
            with self.assertRaisesRegex(ValueError, "source and domain"):
                workflow._bounds(path, "nasbench301", "cifar10")

    def test_real_configurations_and_missing_resources(self):
        for benchmark in workflow.CONFIGS:
            configs = workflow.configurations(benchmark)
            self.assertTrue(configs)
            for _, config in configs:
                self.assertEqual(config["seeds"], list(range(30)))
                self.assertEqual(config["budget"], 1000)
                self.assertEqual(config["initial_count"], 40)
        with patch.object(workflow, "_adapter", side_effect=AssertionError("must not initialize")):
            with patch.object(workflow, "configurations", return_value=[("test", {
                "dataset": "cifar10-valid", "dataset_path": "/missing/bench.pth",
                "exact_front_path": "/missing/front.json", "output_root": "results",
                "seeds": [0], "initial_observations_template": "/missing/initial_{seed02}.json"
            })]), patch.object(workflow, "_prepare_initials", return_value=None):
                report = workflow.preflight("nasbench201")
        self.assertEqual(report["status"], "blocked")
        self.assertTrue(any("Missing benchmark" in e for e in report["errors"]))

    def test_mock_runs_are_isolated_and_resumable(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for benchmark in ("nasbench201", "nasbench301", "evoxbench"):
                config = json.loads(Path(f"configs/qnehvi/{benchmark}/mock.json").read_text())
                config.update(budget=6, seeds=[0], output_root=str(base / benchmark / "qnehvi"))
                config["optimizer"].update(candidate_pool_size=12, mc_samples=8)
                config_file = base / f"{benchmark}.json"
                config_file.write_text(json.dumps(config))
                run_dir = base / benchmark / "qnehvi" / "mock" / "test"
                run_main(["--config", str(config_file), "--mock", "--run-dir", str(run_dir)])
                before = (run_dir / "seed_00/result.json").read_bytes()
                run_main(["--config", str(config_file), "--mock", "--run-dir", str(run_dir), "--resume"])
                self.assertEqual(before, (run_dir / "seed_00/result.json").read_bytes())
                manifest = json.loads((run_dir / "manifest.json").read_text())
                self.assertEqual(manifest["mode"], "mock")
                self.assertEqual(manifest["benchmark"], benchmark)
                self.assertFalse((base / benchmark / "qnehvi" / "real").exists())
                config["budget"] = 7
                config_file.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "configuration differs"):
                    run_main(["--config", str(config_file), "--mock", "--run-dir", str(run_dir), "--resume"])

    def test_status_uses_lock_and_counts_not_checkpoint_status(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "workflow.json").write_text(json.dumps({"benchmark": "nasbench301", "status": "running"}))
            seed = root / "cifar10/seed_00"
            seed.mkdir(parents=True)
            (seed / "checkpoint.json").write_text(json.dumps({"status": "running", "counters": {"n_unique": 42}}))
            configs = [("test", {"dataset": "cifar10", "seeds": [0, 1]})]
            with patch.object(workflow, "configurations", return_value=configs):
                self.assertEqual(workflow.status("nasbench301", root)["status"], "interrupted")
                with workflow._lock(root):
                    state = workflow.status("nasbench301", root)
                    self.assertEqual(state["status"], "running")
                    self.assertEqual(state["datasets"]["cifar10"]["total_unique"], 42)


if __name__ == "__main__":
    unittest.main()
