"""Small helpers shared by the search methods for run logging."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from src.representation import from_index, population_to_indices, to_index


def revision() -> str:
    """Return the repository revision used for the run record."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("could not determine the Git revision for the run log") from exc


class EvaluationHistory:
    """Every benchmark evaluation of a run, in order: (index, f1, f2).

    Analysis scores a run as the non-dominated set of everything evaluated, and
    reads the first 500 / 1,000 entries for the two checkpoints. With the cache
    off the same architecture can appear more than once (each is a call).
    """

    def __init__(self, spec=None) -> None:
        self.spec = spec
        self.index: list = []
        self.f1: list[float] = []
        self.f2: list[float] = []
        self.encoding: list[list[int]] = []

    def add(self, arch, objectives) -> None:
        if self.spec is None:
            self.index.append(int(to_index(arch)))
        else:
            self.index.append(list(map(int, self.spec.as_arch(arch))))
            self.encoding.append(list(map(int, self.spec.as_arch(arch))))
        self.f1.append(float(objectives[0]))
        self.f2.append(float(objectives[1]))

    def __len__(self) -> int:
        return len(self.index)

    def as_dict(self) -> dict[str, list]:
        result = {"index": self.index, "f1": self.f1, "f2": self.f2}
        if self.spec is not None:
            result["encoding"] = self.encoding
        return result


def write_evaluation_sidecar(path: str | Path, history) -> Path:
    """Write per-evaluation records without changing the run's existing history.

    Search methods return indexed histories; MOEA/D returns ordered
    ``(architecture, f1, f2)`` tuples. The runner chooses ``path`` so output
    naming and directories remain outside the evaluator.
    """
    if isinstance(history, dict):
        indices = history["index"]
        f1_values, f2_values = history["f1"], history["f2"]
        if not (len(indices) == len(f1_values) == len(f2_values)):
            raise ValueError("evaluation history fields must have equal lengths")
        rows = ((int(i), float(f1), float(f2))
                for i, f1, f2 in zip(indices, f1_values, f2_values))
        if "encoding" in history:
            if len(history["encoding"]) != len(indices):
                raise ValueError("evaluation history encoding field has a different length")
            records = ((i, tuple(map(int, arch)), f1, f2)
                       for i, arch, f1, f2 in zip(indices, history["encoding"], f1_values, f2_values))
        else:
            records = ((i, from_index(i), f1, f2) for i, f1, f2 in rows)
    else:
        records = ((int(to_index(arch)), arch, float(f1), float(f2))
                   for arch, f1, f2 in history)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    with temporary.open("w", encoding="utf-8") as stream:
        for index, arch, f1, f2 in records:
            record = {"index": index, "encoding": list(arch), "f1": f1, "f2": f2}
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    temporary.replace(target)
    return target


def read_evaluation_history(run_path: str | Path):
    """Recover a complete evaluation history from a completed run JSONL log.

    A final ``n_calls`` value is required so a truncated or older partial
    history is not mistaken for a complete sidecar source.
    """
    history = None
    expected_calls = None
    source = Path(run_path)
    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number} of {source}") from exc
            if isinstance(record, dict) and "history" in record:
                history = record["history"]
                expected_calls = record.get("n_calls")

    if history is None or expected_calls is None:
        raise ValueError("completed run log has no evaluation history and n_calls record")
    if not isinstance(expected_calls, int) or expected_calls < 0:
        raise ValueError("completed run log has an invalid n_calls value")
    if isinstance(history, dict):
        try:
            lengths = (len(history["index"]), len(history["f1"]), len(history["f2"]))
        except (KeyError, TypeError) as exc:
            raise ValueError("run log contains an incomplete evaluation history") from exc
        if len(set(lengths)) != 1:
            raise ValueError("run log evaluation history fields have different lengths")
        history_length = lengths[0]
    elif isinstance(history, list):
        history_length = len(history)
    else:
        raise ValueError("run log contains an unsupported evaluation history format")
    if history_length != expected_calls:
        raise ValueError(
            f"run log history has {history_length} entries but n_calls is {expected_calls}"
        )
    return history
