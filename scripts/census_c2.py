from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.hashing.canonical import canonical_hash, canonical_representative, class_count
from src.representation.encoding import (
    SPACE_SIZE,
    as_arch,
    from_index,
    population_hash,
    population_to_indices,
    to_index,
)
from src.representation.repair import is_connected


def fallback_population_hash(pop: np.ndarray) -> str:
    """Fallback hash ONLY for empty-population --dry-run checks."""
    return hashlib.sha256(pop.tobytes()).hexdigest()


def run_census(
    input_path: Path | None,
    out_csv: Path,
    dry_run: bool = False,
) -> None:
    if dry_run and input_path is None:
        pop = np.array(
            [
                [3, 0, 0, 0, 2, 0],
                [0, 3, 0, 0, 0, 2],
                [0, 1, 2, 3, 4, 1],
            ],
            dtype=np.int64,
        )
        source = "canonical_hash_dry_run"
    else:
        if input_path is None or not input_path.exists():
            raise FileNotFoundError(f"Encodings JSONL not found: {input_path}")
        rows: list[list[int]] = []
        with input_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                arch = obj["arch"] if isinstance(obj, dict) and "arch" in obj else obj
                rows.append(arch)
        pop = np.asarray(rows, dtype=np.int64)
        source = "src.hashing.canonical"

    indices = population_to_indices(pop)
    if indices.size and (indices.min() < 0 or indices.max() >= SPACE_SIZE):
        raise ValueError(f"Encoding index outside 0..{SPACE_SIZE - 1}")

    pop_digest = population_hash(pop) if pop.size else fallback_population_hash(pop)

    class_counts: Counter[str] = Counter()
    for arch in pop:
        arch_tuple = as_arch(arch.tolist())
        class_counts[canonical_hash(arch_tuple)] += 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["canonical_hash", "count", "population_hash", "total_classes_15625", "source"])
        total_classes = class_count()
        for chash, cnt in class_counts.most_common():
            writer.writerow([chash, cnt, pop_digest, total_classes, source])

    print(
        f"C2 census OK | total={len(indices)} | unique_classes={len(class_counts)} | "
        f"pop_hash={pop_digest[:12]} | source={source} | out={out_csv}"
    )


def run_full_space_census(
    out_csv: Path,
    lookup_csv: Path | None = Path("data/exhaustive_lookup.csv"),
) -> None:
    """Enumerate all 15,625 encodings, group by canonical_hash, and check lookup values."""
    lookup_rows: list[tuple[float, float]] = []
    if lookup_csv is not None and lookup_csv.exists():
        with lookup_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                f1 = float(row.get("val_error", row.get("f1")))
                f2 = float(row.get("flops", row.get("f2")))
                lookup_rows.append((f1, f2))
        if len(lookup_rows) != SPACE_SIZE:
            raise ValueError(f"Expected {SPACE_SIZE} rows in {lookup_csv}, got {len(lookup_rows)}")

    pop = np.asarray([from_index(i) for i in range(SPACE_SIZE)], dtype=np.int64)
    pop_digest = population_hash(pop)
    by_class: dict[str, list[int]] = defaultdict(list)
    for idx in range(SPACE_SIZE):
        by_class[canonical_hash(from_index(idx))].append(idx)

    total_classes = class_count()
    if len(by_class) != total_classes:
        raise RuntimeError(f"Class count mismatch: {len(by_class)} != {total_classes}")

    source = "src.hashing.canonical+exhaustive_lookup" if lookup_rows else "src.hashing.canonical"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "canonical_hash",
            "count",
            "representative_index",
            "representative_encoding",
            "connected",
            "f1_span",
            "f2_span",
            "population_hash",
            "total_classes_15625",
            "source",
        ])
        for chash, indices in sorted(by_class.items(), key=lambda kv: (-len(kv[1]), kv[1][0])):
            rep = canonical_representative(from_index(indices[0]))
            rep_idx = to_index(rep)
            conn = int(is_connected(rep))
            if lookup_rows:
                f1s = [lookup_rows[i][0] for i in indices]
                f2s = [lookup_rows[i][1] for i in indices]
                f1_span = f"{max(f1s) - min(f1s):.8f}"
                f2_span = f"{max(f2s) - min(f2s):.5f}"
            else:
                f1_span, f2_span = "na", "na"
            writer.writerow([
                chash,
                len(indices),
                rep_idx,
                list(rep),
                conn,
                f1_span,
                f2_span,
                pop_digest,
                total_classes,
                source,
            ])

    size_hist = dict(sorted(Counter(len(v) for v in by_class.values()).items()))
    print(
        f"C2 full census OK | total={SPACE_SIZE} | unique_classes={len(by_class)} | "
        f"sizes={size_hist} | source={source} | out={out_csv}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonical equivalence census (C2).")
    parser.add_argument("--input", type=Path, default=None, help="JSONL of 6-int architectures")
    parser.add_argument("--out-csv", type=Path, default=Path("results/processed/c2_census.csv"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--all-encodings", action="store_true", help="Enumerate all 15,625 encodings.")
    parser.add_argument("--lookup-csv", type=Path, default=Path("data/exhaustive_lookup.csv"))
    args = parser.parse_args()
    if args.all_encodings:
        run_full_space_census(args.out_csv, args.lookup_csv)
    else:
        run_census(args.input, args.out_csv, args.dry_run)


if __name__ == "__main__":
    main()