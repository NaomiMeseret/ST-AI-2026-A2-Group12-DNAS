import json
import pytest

from src.representation import from_index, make_rngs, to_index
from src.runlog import EvaluationHistory, read_evaluation_history, write_evaluation_sidecar
from src.search import run_nsga2
from tests.fakes import CountingEvaluator
from tests.helpers import ListLogger


def test_sidecar_writes_index_encoding_and_objectives_for_index_history(tmp_path):
    arch = (0, 1, 2, 3, 4, 0)
    history = EvaluationHistory()
    history.add(arch, (0.125, 123.5))
    target = write_evaluation_sidecar(tmp_path / "seed_03.evals.jsonl", history.as_dict())

    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert rows == [{"index": to_index(arch), "encoding": list(arch), "f1": 0.125, "f2": 123.5}]


def test_sidecar_supports_moead_architecture_history(tmp_path):
    arch = (4, 3, 2, 1, 0, 4)
    target = write_evaluation_sidecar(
        tmp_path / "seed_04.evals.jsonl", [(arch, 0.25, 50.0)]
    )

    row = json.loads(target.read_text().strip())
    assert row == {"index": to_index(arch), "encoding": list(arch), "f1": 0.25, "f2": 50.0}


def test_sidecar_rejects_misaligned_history(tmp_path):
    history = {"index": [1], "f1": [], "f2": [2.0]}
    with pytest.raises(ValueError, match="equal lengths"):
        write_evaluation_sidecar(tmp_path / "bad.evals.jsonl", history)


def test_existing_run_history_is_recoverable_only_when_complete(tmp_path):
    run_path = tmp_path / "seed_01.jsonl"
    history = {"index": [1], "f1": [0.2], "f2": [5.0]}
    run_path.write_text(json.dumps({"n_calls": 1, "history": history}) + "\n")
    assert read_evaluation_history(run_path) == history

    run_path.write_text(json.dumps({"n_calls": 2, "history": history}) + "\n")
    with pytest.raises(ValueError, match="but n_calls is 2"):
        read_evaluation_history(run_path)

    run_path.write_text(json.dumps({"generation": 4}) + "\n")
    with pytest.raises(ValueError, match="no evaluation history"):
        read_evaluation_history(run_path)


def test_search_history_sidecar_keeps_architectures_aligned_with_objectives(tmp_path):
    result = run_nsga2(
        {"seed": 6, "mu": 4, "lam": 4, "max_generations": 0,
         "max_unique": 4, "max_proposals": 8},
        CountingEvaluator(), make_rngs(6), ListLogger(),
    )
    target = write_evaluation_sidecar(
        tmp_path / "seed_06.evals.jsonl", result["history"]
    )
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert len(rows) == 4
    for row, index, f1, f2 in zip(
        rows, result["history"]["index"], result["history"]["f1"], result["history"]["f2"]
    ):
        assert row["index"] == index
        assert row["encoding"] == list(from_index(index))
        assert row["f1"] == f1
        assert row["f2"] == f2
