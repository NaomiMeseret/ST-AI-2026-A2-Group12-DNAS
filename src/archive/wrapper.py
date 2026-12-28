"""Evaluated-hash archive and class-level budget wrapper.

The wrapper is the only path from an optimizer to the benchmark. It keeps the archive,
charges the budget and enforces it BEFORE each lookup (plan Section 1.4).

mode="class"     one charge per distinct canonical class (hash methods). The class is
                 looked up through its representative, so every member of a class gets
                 the representative's record.
mode="encoding"  one charge per distinct encoding (HashOff = revised Phase 2). The
                 encoding itself is looked up; no record is substituted.

Counters (all logged by `counters()`):
  raw_proposals            every candidate that reached the wrapper
  unique_evaluations       charged lookups (= actual benchmark calls <= B)
  repeated_proposals       raw proposals whose key is already archived
  cache_hits               stored records returned for repeated proposals
  equivalent_reevaluations encoding mode only: a charged NEW encoding whose class was seen
  failed_mutations         MutateActiveEdge attempt-limit failures (logged by the operator)
  benchmark_calls          lookups sent to the base evaluator
Identities (checked by `check_identities`):
  raw = unique + repeated (+ refused_at_budget: the one proposal turned away at B);   charged = unique = benchmark_calls <= B

Evaluator-compatible interface, so the shared `process_proposal` and the baselines work
unchanged: `is_cached(x)`, `evaluate(x)`, `n_unique()`, `n_calls()`. Each raw proposal is
counted exactly once: by `is_cached` when it returns True, otherwise by `evaluate`.
`request(x)` is the direct entry point (one call = one raw proposal).
The wrapper uses no random numbers.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.hashing import canonical_hash, canonical_representative
from src.representation import as_arch

REPRESENTATIVE_RULES = ("min_encoding",)


class BudgetExhausted(RuntimeError):
    """A new key was requested but the charged count already equals the budget."""


class ProposalCapReached(RuntimeError):
    """The raw-proposal cap of the run was hit (the run is flagged)."""


@dataclass(frozen=True)
class Lookup:
    record: tuple
    charged: bool
    repeated: bool
    arch: tuple          # the encoding actually looked up (the representative in class mode)


@dataclass(frozen=True)
class ArchiveEntry:
    key: object
    architecture: tuple
    objectives: tuple[float, float]


class ClassBudgetWrapper:
    def __init__(self, base, budget: int, *, mode: str = "class",
                 representative_rule: str = "min_encoding", max_raw_proposals: int | None = None,
                 space=None, spec=None, cache_enabled: bool = True):
        if mode not in ("class", "encoding"):
            raise ValueError("mode must be 'class' or 'encoding'")
        if representative_rule not in REPRESENTATIVE_RULES:
            raise ValueError(f"representative_rule must be one of {REPRESENTATIVE_RULES}")
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
            raise ValueError("budget must be a positive integer")
        if max_raw_proposals is not None and (not isinstance(max_raw_proposals, int) or max_raw_proposals < 1):
            raise ValueError("max_raw_proposals must be a positive integer or None")
        if not isinstance(cache_enabled, bool):
            raise ValueError("cache_enabled must be a boolean")
        if space is not None and spec is not None:
            raise ValueError("space and spec are mutually exclusive")
        if spec is not None and mode == "class" and not spec.class_hash_verified:
            raise ValueError(f"mode='class' requires a verified canonical hash for {spec.name}; use mode='encoding'")
        self._base, self.budget, self.mode = base, budget, mode
        self.space = space
        self.spec, self._cache_enabled = spec, cache_enabled
        self.representative_rule, self.max_raw = representative_rule, max_raw_proposals
        self._records: dict = {}          # key -> record
        self._architectures: dict = {}    # key -> architecture actually looked up
        self._classes_seen: set = set()   # class hashes of every charged encoding
        self._encodings_seen: set[tuple[int, ...]] = set()
        self._order: list = []            # charged keys in order
        self.raw_proposals = self.repeated_proposals = self.cache_hits = 0
        self.encoding_duplicates = self.canonical_equivalence_detections = 0
        self.equivalent_reevaluations = self.failed_mutations = self.benchmark_calls = 0
        self.cache_off_relookups = self.proxy_calls = 0
        self.refused_at_budget = 0
        self.refused_at_raw_cap = 0
        self.other_rejections = 0
        self.raw_cap_hit = False
        self.failed_mutation_log: list[dict] = []
        self._precounted_proposals = 0

    # ---- keys -------------------------------------------------------------
    def key(self, x):
        arch = self._as_arch(x)
        if self.mode != "class":
            return arch
        if self.space is not None:
            return self.space.key(arch)
        if self.spec is not None:
            return self.spec.key(arch)
        return canonical_hash(arch)

    def _lookup_arch(self, x):
        arch = self._as_arch(x)
        if self.space is not None:
            return arch
        if self.spec is not None:
            return self.spec.representative(arch) if self.mode == "class" else arch
        return canonical_representative(arch) if self.mode == "class" else arch

    def _class_key(self, arch):
        if self.space is not None:
            return self.space.key(arch)
        return self.spec.key(arch) if self.spec is not None else canonical_hash(arch)

    def _record_identity_event(self, arch):
        """Count exact repeats and distinct encodings of an already seen class."""
        arch = self._as_arch(arch) if self.space is not None else tuple(map(int, arch))
        class_seen = self._class_key(arch) in self._classes_seen
        if arch in self._encodings_seen:
            self.encoding_duplicates += 1
        elif class_seen:
            self.canonical_equivalence_detections += 1
        self._encodings_seen.add(arch)

    def lookup_architecture(self, x):
        """Architecture whose benchmark record is used for this proposal."""
        return self._lookup_arch(x)

    def _as_arch(self, x):
        if self.space is not None:
            return self.space.normalize(x)
        return as_arch(x) if self.spec is None else self.spec.as_arch(x)

    def is_archived(self, x) -> bool:
        """Pure query: counts nothing."""
        return self.key(x) in self._records

    def archived_classes(self) -> set:
        return set(self._classes_seen)

    def class_archived(self, x) -> bool:
        if self.space is not None:
            return self.space.key(x) in self._classes_seen
        arch = self._as_arch(x)
        key = canonical_hash(arch) if self.spec is None else self.spec.key(arch)
        return key in self._classes_seen

    # ---- counting entry point ----------------------------------------------
    def _count_raw(self):
        if self.max_raw is not None and self.raw_proposals >= self.max_raw:
            self.raw_cap_hit = True
            self.raw_proposals += 1
            self.refused_at_raw_cap += 1
            raise ProposalCapReached(f"raw-proposal cap {self.max_raw} reached")
        self.raw_proposals += 1

    def request(self, x) -> Lookup:
        """One raw proposal. Returns the record; charges the budget for a new key."""
        if self._precounted_proposals:
            self._precounted_proposals -= 1
        else:
            self._count_raw()
        return self._resolve(x)

    def _resolve(self, x) -> Lookup:
        proposal_arch = self._as_arch(x)
        self._record_identity_event(proposal_arch)
        key = self.key(proposal_arch)
        if key in self._records and self._cache_enabled:
            self.repeated_proposals += 1
            self.cache_hits += 1
            return Lookup(self._records[key], False, True, self._lookup_arch(x))
        spent = self.proxy_calls if not self._cache_enabled else len(self._order)
        if spent >= self.budget:                             # enforced before the lookup
            self.refused_at_budget += 1
            raise BudgetExhausted(f"budget {self.budget} reached")
        arch = self._lookup_arch(x)
        h = self._class_key(arch)
        was_seen = key in self._records
        if was_seen:
            self.repeated_proposals += 1
            self.cache_off_relookups += 1
        if (self.mode == "encoding" and h in self._classes_seen
                and (self.space is not None or self.spec is None or self.spec.class_hash_verified)):
            self.equivalent_reevaluations += 1
        self.proxy_calls += 1
        self.benchmark_calls += 1
        try:
            value = self._base.evaluate(arch)
        except Exception:
            # A failed attempted lookup is still a proxy call and raw proposal,
            # but it does not create a unique evaluated archive entry.
            if not was_seen:
                self.other_rejections += 1
            raise
        rec = (float(value[0]), float(value[1]))
        self._records.setdefault(key, rec)
        self._architectures.setdefault(key, arch)
        self._classes_seen.add(h)
        if key not in self._order:
            self._order.append(key)
        return Lookup(rec, True, was_seen, arch)

    # ---- evaluator-compatible interface ---------------------------------------
    def is_cached(self, x) -> bool:
        arch = self._as_arch(x)
        key = self.key(arch)
        if self._cache_enabled and key in self._records:
            self._record_identity_event(arch)
            if self._precounted_proposals:
                self._precounted_proposals -= 1
            else:
                self._count_raw()
            self.repeated_proposals += 1
            self.cache_hits += 1
            return True
        return False

    def evaluate(self, x):
        if self._precounted_proposals:
            self._precounted_proposals -= 1
        else:
            self._count_raw()
        return self._resolve(x).record

    def n_trials(self, x):
        return self._base.n_trials(self._lookup_arch(x))

    def n_unique(self) -> int:
        return len(self._order)

    def n_calls(self) -> int:
        return self.proxy_calls

    @property
    def entries(self) -> tuple[ArchiveEntry, ...]:
        """Evaluated architectures and objective records in lookup order."""
        return tuple(
            ArchiveEntry(key, self._architectures[key], self._records[key])
            for key in self._order
        )

    @property
    def cache_enabled(self) -> bool:
        """Whether repeated keys are served from the archive without a lookup."""
        return self._cache_enabled

    def record_mutation_attempt(self, x) -> bool:
        """Count one MutateActiveEdge candidate; return True if its class is seen.

        A novel candidate is pre-counted for the next evaluator cache/evaluate
        operation, so repair and duplicate checks still account for one raw
        proposal, not one operator attempt plus another wrapper request.
        """
        self._count_raw()
        if self._cache_enabled and self.is_archived(x):
            self.repeated_proposals += 1
            self.cache_hits += 1
            return True
        self._precounted_proposals += 1
        return False

    def discard_precounted_proposal(self) -> None:
        """Close a pre-counted attempt rejected before the cache/evaluation step."""
        if self._precounted_proposals:
            self._precounted_proposals -= 1
            self.other_rejections += 1

    # ---- logging ------------------------------------------------------------
    def log_failed_mutation(self, **info):
        self.failed_mutations += 1
        self.failed_mutation_log.append(dict(info))

    def counters(self) -> dict:
        return {
            "raw_proposals": self.raw_proposals,
            "unique_evaluations": len(self._order),
            "repeated_proposals": self.repeated_proposals,
            "encoding_duplicates": self.encoding_duplicates,
            "canonical_equivalence_detections": self.canonical_equivalence_detections,
            "unique_graph_evaluations": len(self._classes_seen),
            "cache_hits": self.cache_hits,
            "equivalent_reevaluations": self.equivalent_reevaluations,
            "refused_at_budget": self.refused_at_budget,
            "refused_at_raw_cap": self.refused_at_raw_cap,
            "other_rejections": self.other_rejections,
            "failed_mutations": self.failed_mutations,
            "benchmark_calls": self.benchmark_calls,
            "proxy_calls": self.proxy_calls,
            "cache_off_relookups": self.cache_off_relookups,
            "budget": self.budget,
            "mode": self.mode,
            "raw_cap_hit": self.raw_cap_hit,
        }

    def check_identities(self) -> None:
        c = self.counters()
        assert c["raw_proposals"] == (c["unique_evaluations"] + c["repeated_proposals"]
                                      + c["refused_at_budget"] + c["refused_at_raw_cap"]
                                      + c["other_rejections"]), c
        charged = c["proxy_calls"] if not self._cache_enabled else c["unique_evaluations"]
        assert charged <= self.budget, c
        assert c["benchmark_calls"] == c["proxy_calls"], c
        assert c["unique_evaluations"] <= c["proxy_calls"], c
        assert c["cache_hits"] == c["repeated_proposals"] - c["cache_off_relookups"], c


def check_identities(wrapper: ClassBudgetWrapper) -> None:
    """Public accounting assertion shared by benchmark-specific tests."""
    wrapper.check_identities()
