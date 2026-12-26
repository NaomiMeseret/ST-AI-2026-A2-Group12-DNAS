"""Export the 40 seed-matched NSGA-II observations for qNEHVI without reevaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.algorithms.qnehvi.adapters.nasbench101 import NASBench101Adapter
from src.algorithms.qnehvi.adapters.nasbench201 import NASBench201Adapter
from src.benchmarks.nasbench101.encoding import encode
from src.benchmarks.nasbench101.hashing import canonical_hash
from src.representation import from_index, to_index


def export_nb101(source, output, seed):
    payload = json.loads(Path(source).read_text())
    if payload.get("benchmark") != "nasbench101" or payload.get("seed") != seed or payload.get("status") != "complete":
        raise ValueError("NAS-Bench-101 source run does not match benchmark, seed, or completion status")
    initial = payload["generation_records"][0]["initial_population"]
    by_key = {row["canonical_hash"]: row for row in payload["evaluations"]}
    adapter = NASBench101Adapter(None)
    records = []
    for graph_json in initial:
        graph = encode(graph_json["matrix"], graph_json["ops"])
        key = adapter.key(graph)
        row = by_key.get(key)
        if row is None:
            raise ValueError(f"missing initial objective record for {key}")
        if row.get("canonical_hash") != key or len(row.get("metadata", {}).get("objectives", [])) != 2:
            raise ValueError("saved NAS-Bench-101 objective identity is inconsistent")
        if any(abs(float(a) - float(b)) > 1e-12 for a, b in zip(row["metadata"]["objectives"], (row["f1"], row["f2"]))):
            raise ValueError("saved NAS-Bench-101 objectives disagree with evaluator metadata")
        records.append({"key": key, "architecture": adapter.serialize(graph), "f1": row["f1"], "f2": row["f2"]})
    _write(output, seed, records, 40)


def export_nb201(run_path, sidecar_path, output, seed):
    header = json.loads(Path(run_path).read_text().splitlines()[0])
    if header.get("seed") != seed or header.get("dataset") not in {"cifar10", "cifar100", "ImageNet16-120"}:
        raise ValueError("NAS-Bench-201 source run does not match seed or known dataset")
    dataset = {"cifar10": "cifar10-valid"}.get(header["dataset"], header["dataset"])
    adapter = NASBench201Adapter(None, dataset)
    sidecar = {}
    for line in Path(sidecar_path).read_text().splitlines():
        row = json.loads(line)
        idx = int(row["index"])
        arch = tuple(row["encoding"])
        if to_index(arch) != idx:
            raise ValueError("sidecar project index and encoding disagree")
        if idx in sidecar:
            raise ValueError("duplicate NAS-Bench-201 sidecar index")
        sidecar[idx] = row
    initial = header.get("initial_population")
    if not isinstance(initial, list) or len(initial) != 40 or len(set(initial)) != 40:
        raise ValueError("source run must have 40 distinct initial architectures")
    records = []
    for idx in initial:
        if int(idx) not in sidecar:
            raise ValueError(f"missing initial objective sidecar row: {idx}")
        row = sidecar[int(idx)]
        arch = from_index(int(idx))
        if tuple(row["encoding"]) != arch:
            raise ValueError("initial architecture identity mismatch")
        records.append({"key": adapter.key(arch), "architecture": adapter.serialize(arch),
                        "f1": float(row["f1"]), "f2": float(row["f2"])})
    _write(output, seed, records, 40)


def _write(path, seed, records, expected):
    if len(records) != expected or len({r["key"] for r in records}) != expected:
        raise ValueError("initial observation count/identity check failed")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"seed": seed, "records": records}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", choices=("nasbench101", "nasbench201"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--sidecar", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.benchmark == "nasbench101":
        export_nb101(a.run, a.output, a.seed)
    else:
        if a.sidecar is None: p.error("NAS-Bench-201 requires --sidecar")
        export_nb201(a.run, a.sidecar, a.output, a.seed)

if __name__ == "__main__": main()
