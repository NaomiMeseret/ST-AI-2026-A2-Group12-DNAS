from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class LookupBackend:
    def __init__(
        self,
        csv_path: Path,
        key_col: str = "arch_id",
        expected_rows: int | None = None,
    ) -> None:
        self.csv_path = csv_path
        self.key_col = key_col
        self.expected_rows = expected_rows
        self._table: dict[str, dict[str, Any]] = {}
        self._rows: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Lookup CSV not found: {self.csv_path}")
        with self.csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            use_index = not self.key_col or (
                reader.fieldnames is not None and self.key_col not in reader.fieldnames
            )
            for idx, row in enumerate(reader):
                self._rows.append(row)
                key = str(idx) if use_index else str(row[self.key_col])
                self._table[key] = row

        if self.expected_rows is not None and len(self._rows) != self.expected_rows:
            raise ValueError(
                f"Expected {self.expected_rows} rows in {self.csv_path}, got {len(self._rows)}"
            )

    def __len__(self) -> int:
        return len(self._rows)

    def query(self, key: str) -> dict[str, Any]:
        return self._table[str(key)]

    def query_index(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self._rows):
            raise IndexError(f"Lookup index out of range: {index}")
        return self._rows[index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify BK1 CSV lookup backend.")
    parser.add_argument("--csv", type=Path, default=Path("data/exhaustive_lookup.csv"))
    parser.add_argument("--key-col", type=str, default="")
    parser.add_argument("--expected-rows", type=int, default=15625)
    args = parser.parse_args()

    expected = args.expected_rows if args.expected_rows > 0 else None
    backend = LookupBackend(args.csv, args.key_col, expected_rows=expected)
    print(f"BK1 lookup OK | rows={len(backend)} | csv={args.csv}")


if __name__ == "__main__":
    main()