"""Small exact-GP model construction and fitting helpers."""
from __future__ import annotations

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood


def fit_model(train_x, train_y, *, maxiter=100):
    """Fit one standardized SingleTaskGP per objective and return a ModelListGP."""
    if train_x.ndim != 2 or train_y.ndim != 2 or train_y.shape[1] != 2 or len(train_x) != len(train_y):
        raise ValueError("training data must have shapes (n,d) and (n,2)")
    if len(train_x) < 2:
        raise ValueError("at least two observations are required to fit the GP")
    # A shared scalar lengthscale is materially more stable than fitting one
    # lengthscale per architecture feature when the initial design is small.
    models = [SingleTaskGP(train_x, train_y[:, i:i + 1],
                           covar_module=ScaleKernel(MaternKernel(nu=2.5))) for i in range(2)]
    model = ModelListGP(*models)
    mll = SumMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll, optimizer_kwargs={"options": {"maxiter": int(maxiter)}})
    model.eval()
    return model
