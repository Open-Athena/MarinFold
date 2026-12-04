"""Local Laplace uncertainty for the existing identified Gaussian-MAP IRT model.

This is a local Gaussian approximation, not MCMC or a calibration guarantee.
Inverting the full Hessian before selecting respondent coordinates marginalizes
item-difficulty nuisance coordinates in that approximation. A curvature failure
is reported, never hidden by arbitrary diagonal jitter or tolerance changes.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, helmert
from scipy.special import expit

from analyze import Instrument, fit


def parameter_vector(instrument: Instrument, kind: str) -> np.ndarray:
    basis = helmert(len(instrument.theta), full=False).T
    parts = [basis.T @ instrument.theta, instrument.difficulty]
    if kind == "model_2pl":
        parts.append(basis.T @ np.log(instrument.slope))
    return np.concatenate(parts)


def hessian(x: np.ndarray, y: np.ndarray, kind: str) -> np.ndarray:
    """Return exact curvature including nonlinear log-slope second derivatives."""
    n, m = y.shape
    c = helmert(m, full=False).T
    theta = c @ x[: m - 1]
    b = x[m - 1 : m - 1 + n]
    eta = c @ x[m - 1 + n :] if kind == "model_2pl" else np.zeros(m)
    a = np.exp(eta)
    ii, mm = np.nonzero(np.isfinite(y))
    z = a[mm] * (theta[mm] - b[ii])
    p = expit(z)
    residual = p - y[ii, mm]
    jac = np.zeros((len(ii), len(x)))
    jac[:, : m - 1] = a[mm, None] * c[mm]
    jac[np.arange(len(ii)), m - 1 + ii] = -a[mm]
    if kind == "model_2pl":
        jac[:, m - 1 + n :] = z[:, None] * c[mm]
    result = jac.T @ ((p * (1 - p))[:, None] * jac)
    priors = np.concatenate(
        [
            np.full(m - 1, 1 / 2.0**2),
            np.full(n, 1 / 2.5**2),
            np.full(m - 1, 1 / 0.35**2) if kind == "model_2pl" else np.empty(0),
        ]
    )
    result += np.diag(priors)
    if kind == "model_2pl":
        split = m - 1 + n
        by_model = np.bincount(mm, weights=residual * a[mm], minlength=m)
        cross = c.T @ (by_model[:, None] * c)
        result[: m - 1, split:] += cross
        result[split:, : m - 1] += cross.T
        mixed = np.zeros((n, m - 1))
        np.add.at(mixed, ii, -residual[:, None] * a[mm, None] * c[mm])
        result[m - 1 : split, split:] += mixed
        result[split:, m - 1 : split] += mixed.T
        curvature = np.bincount(mm, weights=residual * z, minlength=m)
        result[split:, split:] += c.T @ (curvature[:, None] * c)
    return result


def laplace_anchors(y: np.ndarray, kind: str, draws: int, seed: int) -> list[Instrument]:
    """Draw respondent parameters from the marginal local Gaussian approximation."""
    if draws < 1:
        raise ValueError("Positive draw count required")
    point = fit(y, kind)
    if draws == 1:
        return [point]
    x = parameter_vector(point, kind)
    precision = hessian(x, y, kind)
    factor = cho_factor(precision, lower=True, check_finite=True)
    covariance = cho_solve(factor, np.eye(len(x)))
    n, m = y.shape
    indices = list(range(m - 1))
    if kind == "model_2pl":
        indices.extend(range(m - 1 + n, len(x)))
    marginal = covariance[np.ix_(indices, indices)]
    cholesky = np.linalg.cholesky(marginal)
    rng = np.random.default_rng(seed)
    free = x[indices] + rng.standard_normal((draws, len(indices))) @ cholesky.T
    c = helmert(m, full=False).T
    result = []
    for values in free:
        theta = c @ values[: m - 1]
        a = np.exp(c @ values[m - 1 :]) if kind == "model_2pl" else np.ones(m)
        result.append(Instrument(theta, a, point.difficulty, point.objective, point.iterations))
    return result
