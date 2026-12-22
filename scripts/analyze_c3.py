from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EVIDENCE_PROPS: list[tuple[str, str, str]] = [
    (
        "P1",
        "constraint repair",
        "src/representation/repair.py; Phase 2 logs (534/518/862 repairs, 0 failures)",
    ),
    (
        "P2",
        "diversity preservation",
        "NSGA-II crowding distance in environmental selection (src/selection)",
    ),
    (
        "P3",
        "predictor-free cost reduction",
        "NAS-Bench-201 lookup + canonical class archive (500/1,000 budget)",
    ),
    (
        "P4",
        "multi-run reporting",
        "30 paired seeds, exact-front HV/IGD, two-sided Wilcoxon + Holm",
    ),
    (
        "P5",
        "multi-objective search",
        "Constrained non-dominated sorting on (val_error, FLOPs)",
    ),
]


def write_evidence_rows(out_csv: Path, source_tag: str = "evidence_sheet_aligned") -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["prop_id", "property", "evidence_summary", "source", "status"])
        for prop_id, prop_name, summary in EVIDENCE_PROPS:
            writer.writerow([prop_id, prop_name, summary, source_tag, "pending_B3_and_test_links"])
    print(f"C3 evidence rows written | rows={len(EVIDENCE_PROPS)} | out={out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit C3 P1-P5 evidence rows.")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/processed/c3_evidence.csv"),
    )
    args = parser.parse_args()
    write_evidence_rows(args.out_csv)


if __name__ == "__main__":
    main()