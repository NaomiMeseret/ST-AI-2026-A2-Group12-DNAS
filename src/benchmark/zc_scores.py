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


def _scores_for_proxy(table, proxy: str) -> np.ndarray | None:
    scores = np.full(SPACE_SIZE, np.nan)
    for key, entry in table.items():
        i = key_to_index(ast.literal_eval(key))
        if not np.isnan(scores[i]):
            raise ValueError(f"two file keys map to index {i}")
        if not isinstance(entry, dict) or proxy not in entry:
            continue
        try:
            value = float(_value(entry[proxy]))
        except (TypeError, ValueError, KeyError):
            continue
        if np.isfinite(value):
            scores[i] = value
    return scores if np.isfinite(scores).all() else None


def load_zc_scores(
    dataset: str,
    proxy: str = "nwot",
    path=DEFAULT_PATH,
    *,
    return_proxy: bool = False,
) -> np.ndarray | tuple[np.ndarray, str]:
    """Load one complete proxy vector; use SynFlow if NASWOT is incomplete.

    A single proxy must cover the whole dataset. Scores are never mixed between
    proxy methods. When ``return_proxy`` is true, also return the method used.
    """
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}")
    if proxy not in ("nwot", "synflow"):
        raise ValueError("proxy must be 'nwot' or 'synflow'")
    with open(path) as f:
        table = json.load(f)[dataset]
    scores = _scores_for_proxy(table, proxy)
    used = proxy
    if scores is None and proxy == "nwot":
        scores = _scores_for_proxy(table, "synflow")
        used = "synflow"
    if scores is None:
        raise ValueError(
            f"neither {proxy} nor an allowed fallback has complete finite coverage "
            f"for {dataset}"
        )
    return (scores, used) if return_proxy else scores
