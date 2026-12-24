import json

from experiments.nasbench301.run_experiment import run_seed


class FakeSurrogate:
    name = "fake"
    version = "test"
    path = None

    def predict(self, genotype):
        return 70.0 + (sum(ord(char) for char in str(genotype)) % 20) / 10


def test_runner_logs_nb301_encodings_metadata_and_objectives(tmp_path):
    config = {
        "variant": "main", "mu": 4, "lam": 4,
        "max_generations": 2, "max_unique": 8, "max_proposals": 100,
        "pc": 0.9, "pm": 0.125, "mutation_enabled": True,
        "genotype_aware_selection": False, "repair_enabled": False,
        "cache_enabled": True,
    }
    path = tmp_path / "seed_00.jsonl"
    result = run_seed(config, 0, None, path, surrogate=FakeSurrogate())
    records = [json.loads(line) for line in path.read_text().splitlines()]

    assert result["achieved_unique"] == 8
    assert records[0]["run_metadata"]["objectives"] == ["validation_error", "flops_millions"]
    assert records[-1]["record_type"] == "final"
    assert all(len(row["encoding"]) == 32 for row in records[-1]["history"])
    assert all(row["f1"] >= 0 and row["f2"] > 0 for row in records[-1]["history"])
