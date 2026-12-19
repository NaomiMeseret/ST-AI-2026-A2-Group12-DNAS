"""Small helpers shared by the search methods for run logging."""
from __future__ import annotations

import subprocess

from src.representation import population_to_indices, to_index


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

    def __init__(self) -> None:
        self.index: list[int] = []
        self.f1: list[float] = []
        self.f2: list[float] = []

    def add(self, arch, objectives) -> None:
        self.index.append(int(to_index(arch)))
        self.f1.append(float(objectives[0]))
        self.f2.append(float(objectives[1]))

    def __len__(self) -> int:
        return len(self.index)

    def as_dict(self) -> dict[str, list]:
        return {"index": self.index, "f1": self.f1, "f2": self.f2}
