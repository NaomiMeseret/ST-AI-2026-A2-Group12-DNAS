"""Look up HW-NAS-Bench v1.0 latency by NAS-Bench-201 architecture string.

The HW file uses its own ordering. Its config entries identify each row, so
project indices must never be used directly as offsets into latency arrays.
Only load a trusted official pickle file.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import pickle

import numpy as np

from src.benchmark.architecture import arch_to_benchmark_string
from src.representation import as_arch, from_index, to_index

HW_PATH = Path("data/hw_nas_bench/HW-NAS-Bench-v1_0.pickle")
DATASETS = {"cifar10-valid": "cifar10", "cifar10": "cifar10",
            "cifar100": "cifar100", "ImageNet16-120": "ImageNet16-120"}
DEVICES = ("edgegpu", "raspi4", "edgetpu", "pixel3", "eyeriss", "fpga")
SPACE_SIZE = 15625


class HWLatency:
    """Cached, deterministic latency provider in milliseconds."""

    def __init__(self, path=HW_PATH, *, dataset="cifar10-valid", device, data=None):
        if dataset not in DATASETS or device not in DEVICES:
            raise ValueError("Unsupported HW-NAS-Bench dataset or device")
        self.path = Path(path)
        self.dataset, self.device = dataset, device
        self.hw_dataset = DATASETS[dataset]
        if data is None:
            with self.path.open("rb") as stream:
                self.sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            with self.path.open("rb") as stream:
                data = pickle.load(stream)
        else:
            self.sha256 = None
        try:
            records = data["nasbench201"][self.hw_dataset]
            configs = records["config"]
            values = np.asarray(records[f"{device}_latency"], dtype=float)
        except (KeyError, TypeError) as exc:
            raise ValueError("Missing HW-NAS-Bench dataset, device or architecture configs") from exc
        if len(configs) != SPACE_SIZE or values.shape != (SPACE_SIZE,):
            raise ValueError("HW-NAS-Bench must contain 15625 aligned configs and latencies")
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("HW-NAS-Bench latency must be finite and positive")
        strings = [config["arch_str"] for config in configs]
        if len(set(strings)) != SPACE_SIZE:
            raise ValueError("Duplicate HW-NAS-Bench architecture strings")
        by_string = dict(zip(strings, range(SPACE_SIZE)))
        try:
            self._order = np.asarray([
                by_string[arch_to_benchmark_string(from_index(i))] for i in range(SPACE_SIZE)
            ], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Missing project architecture in HW-NAS-Bench: {exc}") from exc
        self._values = values[self._order].copy()
        self._cache = {}

    def __call__(self, arch):
        index = to_index(as_arch(arch))
        if index not in self._cache:
            self._cache[index] = float(self._values[index])
        return self._cache[index]

    def distribution(self):
        """Return a copy in project index order for auditing and fixed limits."""
        return self._values.copy()

    def metadata(self):
        return {"source": "HW-NAS-Bench-v1_0.pickle", "sha256": self.sha256,
                "dataset": self.hw_dataset, "device": self.device,
                "unit": "ms", "architecture_count": len(self._values),
                "mapping": "exact arch_str match to HW config; project indices reordered",
                "aggregation": "published scalar; repeat details NR"}
