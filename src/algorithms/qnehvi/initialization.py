"""Verified initial-observation loading."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def load_initial_observations(path, adapter, *, expected_seed=None, bounds=None, atol=1e-10):
    """Load records with schema {seed, records:[{architecture,f1,f2,key?}]}.

    Records are rejected if identities are duplicated, invalid, malformed, or if an
    optional stored key disagrees with the adapter's canonical key.
    """
    payload = json.loads(Path(path).read_text())
    if expected_seed is not None and payload.get("seed") != expected_seed:
        raise ValueError("initial-observation seed mismatch")
    rows, values, keys = [], [], set()
    for record in payload.get("records", []):
        candidate = adapter.deserialize(record["architecture"])
        key = adapter.key(candidate)
        if "key" in record and record["key"] != key:
            raise ValueError("initial-observation architecture identity mismatch")
        if key in keys or not adapter.valid(candidate):
            raise ValueError("duplicate or invalid initial architecture")
        objective = np.asarray([record["f1"], record["f2"]], dtype=float)
        if objective.shape != (2,) or not np.isfinite(objective).all():
            raise ValueError("initial objectives must be two finite values")
        if bounds is not None:
            b = np.asarray(bounds, dtype=float)
            if np.any(objective < b[0] - atol) or np.any(objective > b[1] + atol):
                raise ValueError("initial objective is inconsistent with normalization bounds")
        keys.add(key)
        rows.append(candidate)
        values.append(objective)
    if not rows:
        raise ValueError("initial-observation file contains no records")
    return rows, np.asarray(values, dtype=float)
