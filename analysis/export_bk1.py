import csv
from pathlib import Path

from nas_201_api import NASBench201API
from src.benchmark.evaluator import DATASET, FIDELITY

BENCHMARK = "../Desktop/NAS-Bench-201-v1_1-096897.pth"
OUTPUT = Path("data/bk1_benchmark_api_dump.csv")

print("Loading NAS-Bench-201 benchmark...", flush=True)
api = NASBench201API(BENCHMARK, verbose=False)

total = len(api)
print(f"Exporting {total} architectures for {DATASET}...", flush=True)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["val_error", "flops"])
    writer.writeheader()

    for index in range(total):
        info = api.query_meta_info_by_index(index, hp=FIDELITY)

        metrics = info.get_metrics(
            DATASET, "x-valid", iepoch=None, is_random=False
        )
        accuracy = float(metrics["accuracy"])
        flops = float(info.get_compute_costs(DATASET)["flops"])

        writer.writerow({
            "val_error": 1.0 - accuracy / 100.0,
            "flops": flops,
        })

        if (index + 1) % 1000 == 0:
            print(f"Exported {index + 1}/{total}", flush=True)

print(f"Finished: {OUTPUT}", flush=True)