"""qNEHVI construction and discrete pool scoring."""
from __future__ import annotations

import torch
from botorch.acquisition.multi_objective.monte_carlo import qNoisyExpectedHypervolumeImprovement
from botorch.sampling.normal import SobolQMCNormalSampler


def make_qnehvi(model, baseline, reference_point, *, seed, samples=64, pending=None):
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([int(samples)]), seed=int(seed))
    return qNoisyExpectedHypervolumeImprovement(
        model=model, ref_point=list(reference_point), X_baseline=baseline,
        X_pending=pending, sampler=sampler, prune_baseline=True,
    )
