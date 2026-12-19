"""Zero-cost proxy scores from NAS-Bench-Suite-Zero, in our index order (owner: Mahi).

The file keys architectures by NASLib's own encoding. Mapping to ours, found by
matching the file against NAS-Bench-201 (see docs/zc_mapping.md):
  operations: file code (0,1,2,3,4) -> our code (1,0,3,2,4)
  edges: our position j takes file position EDGE_PERM[j]
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from src.representation import SPACE_SIZE, to_index

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "zc_scores" / "zc_nasbench201.json"
FILE_TO_OURS = (1, 0, 3, 2, 4)
EDGE_PERM = (0, 1, 3, 2, 4, 5)
DATASETS = ("cifar10", "cifar100", "ImageNet16-120")


def key_to_index(key) -> int:
    """Map a file key such as (4, 0, 3, 1, 4, 3) to our architecture index."""
    codes = tuple(int(c) for c in key)
    if len(codes) != 6 or any(c not in range(5) for c in codes):
        raise ValueError(f"bad key: {key!r}")
    return int(to_index(tuple(FILE_TO_OURS[codes[p]] for p in EDGE_PERM)))


def _value(v):
    return v["score"] if isinstance(v, dict) else v


def load_zc_scores(dataset: str, proxy: str = "nwot", path=DEFAULT_PATH) -> np.ndarray:
    """Return an array of SPACE_SIZE scores indexed like from_index(); higher is better."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}")
    with open(path) as f:
        table = json.load(f)[dataset]
    scores = np.full(SPACE_SIZE, np.nan)
    for key, entry in table.items():
        i = key_to_index(ast.literal_eval(key))
        if not np.isnan(scores[i]):
            raise ValueError(f"two file keys map to index {i}")
        scores[i] = float(_value(entry[proxy]))
    if np.isnan(scores).any():
        raise ValueError("some architectures have no score")
    return scores
