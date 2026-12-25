
"""Recover a partial NAS-Bench-101 qNEHVI result from a saved checkpoint."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from analysis.metrics import hv_fraction, igd


ROOT = Path("results/nasbench101/qnehvi/real/20261225T093709Z")
SEED = 0
EXPECTED_RECORDS = 734
REFERENCE_POINT = [1.1, 1.1]


def pareto_front(records):
    """Return non-dominated records for two minimization objectives."""
    values = np.asarray(
        [[record["f1"], record["f2"]] for record in records],
        dtype=float,
    )

    keep = np.ones(len(records), dtype=bool)

    for i, point in enumerate(values):
        dominates_i = (
            np.all(values <= point, axis=1)
            & np.any(values < point, axis=1)
        )
        dominates_i[i] = False

        if dominates_i.any():
            keep[i] = False

    return [record for record, selected in zip(records, keep) if selected]


def main():
    manifest_path = ROOT / "manifest.json"
    checkpoint_path = ROOT / f"seed_{SEED:02d}" / "checkpoint.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    manifest = json.loads(manifest_path.read_text())
    checkpoint = json.loads(checkpoint_path.read_text())

    records = checkpoint["records"]
    counters = checkpoint["counters"]
    history = checkpoint["hypervolume_history"]

    # Validate the recovered records.
    if len(records) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDS} records, found {len(records)}."
        )

    if counters["n_unique"] != len(records):
        raise ValueError("Unique evaluation counter does not match record count.")

    if len({record["key"] for record in records}) != len(records):
        raise ValueError("Duplicate architecture keys found.")

    values = np.asarray(
        [[record["f1"], record["f2"]] for record in records],
        dtype=float,
    )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite objective values found.")

    if not history:
        raise ValueError("Hypervolume history is empty.")

    if history[-1]["n_unique"] != len(records):
        raise ValueError(
            "Hypervolume history does not end at the saved record count."
        )

    front = pareto_front(records)
    final_hv = float(history[-1]["hypervolume"])

    # Calculate normalized HV fraction and IGD against the exact front.
    exact_front_path = manifest.get("exact_front_path")
    hv_fraction_value = None
    igd_value = None

    if exact_front_path and Path(exact_front_path).is_file():
        artifact = json.loads(Path(exact_front_path).read_text())

        exact = artifact["exact_front"]
        ranges = artifact.get("normalization_bounds")

        if ranges is None:
            ranges = artifact["normalization"]["bounds"]

        hv_fraction_value = float(
            hv_fraction(values, exact, ranges)
        )

        igd_value = float(
            igd(values, exact, ranges)
        )
    else:
        print("WARNING: Exact reference front unavailable.")
        print("HV fraction and IGD will be saved as null.")

    # Keep this output separate from the original experiment files.
    output_dir = (
        Path("results/processed/qnehvi/nasbench101")
        / ROOT.name
        / "partial_734"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "benchmark": manifest["benchmark"],
        "dataset": manifest["dataset"],
        "algorithm": "qNEHVI",
        "seed": SEED,
        "status": "partial",
        "partial": True,
        "budget_target": manifest["budget"],
        "evaluations_completed": len(records),
        "objective_definition": [
            "validation_error",
            "FLOPs",
        ],
        "reference_point": REFERENCE_POINT,
        "records": records,
        "pareto_front": front,
        "hypervolume_history": history,
        "final_hypervolume": final_hv,
        "hv_fraction": hv_fraction_value,
        "igd": igd_value,
        "counters": counters,
        "runtime": checkpoint["runtime"],
        "execution_metadata": {
            "mode": manifest.get("mode", "real"),
            "recovered_from_checkpoint": True,
            "partial_result": True,
            "source_checkpoint": str(checkpoint_path),
        },
        "exact_front_path": exact_front_path,
    }

    result_path = output_dir / "partial_result.json"
    result_path.write_text(json.dumps(result, indent=2))

    # Save Pareto solutions.
    with (output_dir / "pareto_solutions.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["key", "f1", "f2", "architecture"],
        )
        writer.writeheader()

        for record in front:
            writer.writerow({
                "key": record["key"],
                "f1": record["f1"],
                "f2": record["f2"],
                "architecture": json.dumps(record["architecture"]),
            })

    # Save hypervolume progression.
    with (output_dir / "hypervolume_history.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["n_unique", "hypervolume"],
        )
        writer.writeheader()
        writer.writerows(history)

    # Save a concise summary.
    summary = {
        "status": "partial",
        "benchmark": manifest["benchmark"],
        "dataset": manifest["dataset"],
        "algorithm": "qNEHVI",
        "seed": SEED,
        "budget_target": manifest["budget"],
        "evaluations_completed": len(records),
        "pareto_size": len(front),
        "final_hypervolume": final_hv,
        "hv_fraction": hv_fraction_value,
        "igd": igd_value,
        "n_calls": counters["n_calls"],
        "n_duplicates": counters["n_duplicates"],
        "total_seconds": checkpoint["runtime"]["total_seconds"],
        "result_file": str(result_path),
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\nPartial qNEHVI result recovered successfully.")
    print(json.dumps(summary, indent=2))
    print(f"\nOutput directory: {output_dir}")


if __name__ == "__main__":
    main()
