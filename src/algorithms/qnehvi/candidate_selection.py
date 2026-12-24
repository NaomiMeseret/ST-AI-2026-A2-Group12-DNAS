"""Acquisition scoring over a finite discrete candidate pool."""
from __future__ import annotations

import torch


def score_candidates(acquisition, features, *, chunk_size=128):
    """Score candidates as q=1 batches, never optimizing in continuous space."""
    if features.ndim != 2:
        raise ValueError("features must be a matrix")
    scores = []
    with torch.no_grad():
        for start in range(0, len(features), chunk_size):
            chunk = features[start:start + chunk_size].unsqueeze(1)
            values = acquisition(chunk).reshape(-1)
            scores.append(values.detach().cpu())
    return torch.cat(scores) if scores else torch.empty(0, dtype=features.dtype)
