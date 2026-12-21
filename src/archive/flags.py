"""The two Phase 3 switches.

hash_dedup     False: classes are not used; operators behave exactly like Phase 2.
               True : the wrapper keys the archive by canonical class, initialization
                      draws distinct classes, mutation is MutateActiveEdge.
class_wrapper  False: the optimizer talks to the evaluator directly (Phase 2).
               True : every lookup goes through ClassBudgetWrapper (needed by baselines).
               With hash_dedup False the wrapper runs in encoding mode (HashOff).
hash_dedup=True requires class_wrapper=True, because the wrapper is the only path to
the benchmark and the only place that charges the budget.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HashFlags:
    hash_dedup: bool = False
    class_wrapper: bool = False

    def __post_init__(self):
        for name in ("hash_dedup", "class_wrapper"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        if self.hash_dedup and not self.class_wrapper:
            raise ValueError("hash_dedup=True requires class_wrapper=True")

    @property
    def mode(self) -> str:
        """'class' or 'encoding' (HashOff); only meaningful if class_wrapper is on."""
        return "class" if self.hash_dedup else "encoding"

    @classmethod
    def from_config(cls, cfg: dict) -> "HashFlags":
        return cls(hash_dedup=cfg.get("hash_dedup", False),
                   class_wrapper=cfg.get("class_wrapper", False))
