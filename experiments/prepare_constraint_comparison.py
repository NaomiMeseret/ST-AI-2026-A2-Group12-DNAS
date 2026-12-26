"""Audit trusted HW-NAS-Bench data and prepare fixed comparison configs.

No NAS-Bench-201 API is initialized and no search is run.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from src.benchmark.hw_latency import DATASETS, DEVICES, HW_PATH, HWLatency
from src.selection.static_penalty import WEIGHTS

DATASET_KEYS = ("cifar10-valid", "cifar100", "ImageNet16-120")
DEVICE = "edgegpu"
LEVELS = {"strict": 50, "relaxed": 75}
ACTIVE_LEVELS = ("strict",)
STRICT_CONFIG_NAMES = ("strict_cdp.json", "strict_penalty_0p1.json", "strict_penalty_1.json",
                       "strict_penalty_10.json", "strict_penalty_100.json")
CONFIG_DIR = Path("configs/phase3/constraint_comparison")
AUDIT_PATH = Path("results/processed/hw_nas_bench/latency_audit.json")


def prepare(path=HW_PATH):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with path.open("rb") as stream:
        data = pickle.load(stream)
    audit = {"source": path.name, "sha256": digest, "unit": "ms",
             "device": DEVICE, "percentile_method": "linear",
             "policy_status": "strict approved for current experiment; relaxed excluded",
             "datasets": {}}
    for dataset in DATASET_KEYS:
        provider = HWLatency(path, dataset=dataset, device=DEVICE, data=data)
        values = provider.distribution()
        records = data["nasbench201"][DATASETS[dataset]]
        coverage = {}
        for device in DEVICES:
            key = f"{device}_latency"
            array = np.asarray(records.get(key, []), dtype=float)
            coverage[device] = {"records": int(array.size),
                                "positive_finite": int(np.sum(np.isfinite(array) & (array > 0)))}
        limits = {level: float(np.percentile(values, q, method="linear"))
                  for level, q in LEVELS.items()}
        if not 0 < limits["strict"] < limits["relaxed"]:
            raise ValueError(f"Cannot establish distinct positive limits for {dataset}")
        audit["datasets"][dataset] = {
            "count": len(values), "missing_or_invalid": 0, "device_coverage": coverage,
            "min": float(values.min()), "mean": float(values.mean()),
            "median": float(np.median(values)), "max": float(values.max()),
            "limits": limits, "mapping": provider.metadata()["mapping"],
            "repeats_and_aggregation": "NR; published scalar per architecture",
        }
    return audit


def configurations(audit):
    """One fixed CIFAR-10 search design, with only constraint settings varied."""
    base = json.loads(Path("configs/revision/cifar10/nsga2_latency.json").read_text())
    base.update(seeds=list(range(30)), dataset="cifar10", hash_dedup=False,
                class_wrapper=False, latency_source="HW-NAS-Bench-v1_0",
                latency_device=DEVICE, latency_unit="ms", latency_dataset="cifar10",
                latency_sha256=audit["sha256"],
                reference_point=[1.1, 1.1],
                normalization="results/processed/exact/cifar10.json")
    configs = {}
    for level in LEVELS:
        for weight in (None, *WEIGHTS):
            label = "cdp" if weight is None else "penalty_" + f"{weight:g}".replace(".", "p")
            cfg = dict(base, constraint_method="cdp" if weight is None else "static_penalty",
                       cdp_enabled=weight is None, latency_level=level,
                       policy_status="approved" if level in ACTIVE_LEVELS else "excluded_from_current_experiment",
                       latency_cap=audit["datasets"]["cifar10-valid"]["limits"][level],
                       output_dir=f"results/raw/cifar10/constraint_comparison/edgegpu/{level}/{label}")
            if weight is not None:
                cfg["penalty_weight"] = weight
            configs[f"{level}_{label}.json"] = cfg
    return configs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hw-benchmark", type=Path, default=HW_PATH)
    parser.add_argument("--write-configs", action="store_true")
    args = parser.parse_args()
    audit = prepare(args.hw_benchmark)
    if args.write_configs:
        configs = configurations(audit)
        targets = [AUDIT_PATH, *(CONFIG_DIR / name for name in configs)]
        if any(path.exists() for path in targets):
            raise FileExistsError("Audit or configuration already exists; refusing to overwrite")
        AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n")
        for name, cfg in configs.items():
            (CONFIG_DIR / name).write_text(json.dumps(cfg, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
