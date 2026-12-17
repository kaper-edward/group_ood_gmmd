"""Experiment-2 ViM and ReAct image scores following OpenOOD v1.5.

The definitions transcribe ``openood/postprocessors/vim_postprocessor.py`` and
``openood/postprocessors/react_postprocessor.py`` at the OpenOOD v1.5 release
commit ``8c19644``. OpenOOD returns an ID confidence; the functions below
return its negation, so larger values indicate more OOD-like inputs, as in all
Experiment-2 score files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from sklearn.covariance import EmpiricalCovariance


def _logits(features: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return np.asarray(features, dtype=np.float64) @ np.asarray(weight, dtype=np.float64).T + np.asarray(
        bias, dtype=np.float64
    )


@dataclass(frozen=True)
class ViMState:
    weight: np.ndarray
    bias: np.ndarray
    origin: np.ndarray
    residual_basis: np.ndarray
    alpha: float
    principal_dim: int


def fit_vim(
    train_features: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    principal_dim: int | None = None,
) -> ViMState:
    """Fit ViM on raw (unnormalized) ID training features.

    The origin is ``u = -W^+ b``. The principal space is spanned by the top
    ``principal_dim`` eigenvectors of the uncentered second moment of
    ``z - u`` (default ``d/2``); the residual is the projection onto the
    remaining eigenvectors. ``alpha`` is the mean maximum training logit divided
    by the mean training residual norm.
    """
    features = np.asarray(train_features, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    if features.ndim != 2 or weight.shape != (len(bias), features.shape[1]):
        raise ValueError("expected features [rows, d], weight [classes, d], bias [classes]")
    dimension = features.shape[1]
    principal_dim = dimension // 2 if principal_dim is None else int(principal_dim)
    if not 0 < principal_dim < dimension:
        raise ValueError(f"principal_dim must lie in (0, {dimension})")
    origin = -np.linalg.pinv(weight) @ bias
    centered = features - origin
    covariance = EmpiricalCovariance(assume_centered=True).fit(centered).covariance_
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(-eigenvalues)
    residual_basis = np.ascontiguousarray(eigenvectors[:, order[principal_dim:]])
    residual_norm = np.linalg.norm(centered @ residual_basis, axis=1)
    alpha = float(_logits(features, weight, bias).max(axis=1).mean() / residual_norm.mean())
    return ViMState(weight, bias, origin, residual_basis, alpha, principal_dim)


def score_vim(features: np.ndarray, state: ViMState) -> np.ndarray:
    """Return ``alpha * ||residual(z - u)|| - logsumexp(W z + b)`` (larger = more OOD)."""
    values = np.asarray(features, dtype=np.float64)
    virtual_logit = state.alpha * np.linalg.norm((values - state.origin) @ state.residual_basis, axis=1)
    return virtual_logit - logsumexp(_logits(values, state.weight, state.bias), axis=1)


def fit_react_threshold(validation_features: np.ndarray, percentile: float = 90.0) -> float:
    """Return the activation percentile over all entries of the ID validation features."""
    return float(np.percentile(np.asarray(validation_features).flatten(), percentile))


def score_react(
    features: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Return ``-logsumexp(W min(z, c) + b)`` (larger = more OOD)."""
    clipped = np.minimum(np.asarray(features, dtype=np.float64), float(threshold))
    return -logsumexp(_logits(clipped, weight, bias), axis=1)
