"""
Moment estimation and annualization.

The optimizer works entirely in *annualized* return space. Daily log/simple
returns are annualized by mu_ann = mu_daily * P and Sigma_ann = Sigma_daily * P,
where P is the number of trading periods per year (252 for daily data).

Covariance estimation offers two options:

* ``sample``       - the plain MLE sample covariance. Unbiased-ish but noisy and
                     frequently non-invertible / ill-conditioned when the number
                     of assets approaches the number of observations.
* ``ledoit_wolf``  - Ledoit & Wolf (2004) linear shrinkage toward a scaled
                     identity target. This is the workhorse estimator in practice
                     because it guarantees a well-conditioned, invertible matrix
                     and materially reduces out-of-sample variance of the
                     resulting portfolio weights.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def annualize_returns(mean_daily: pd.Series, periods: int = TRADING_DAYS) -> pd.Series:
    """Annualize a vector of mean per-period (e.g. daily) returns."""
    return mean_daily * periods


def annualize_cov(cov_daily: pd.DataFrame, periods: int = TRADING_DAYS) -> pd.DataFrame:
    """Annualize a per-period covariance matrix (scales linearly with time)."""
    return cov_daily * periods


def sample_moments(returns: pd.DataFrame, periods: int = TRADING_DAYS):
    """Annualized mean vector and sample covariance matrix.

    Returns
    -------
    mu : pd.Series        annualized expected returns
    cov : pd.DataFrame    annualized covariance matrix
    """
    mu = annualize_returns(returns.mean(), periods)
    cov = annualize_cov(returns.cov(), periods)
    return mu, cov


def ledoit_wolf_cov(returns: pd.DataFrame, periods: int = TRADING_DAYS) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage covariance, annualized.

    Shrinks the sample covariance S toward the target F = mu_bar * I, where
    mu_bar is the average sample variance. The optimal intensity delta* is
    estimated from the data (Ledoit & Wolf, 2004, "A well-conditioned estimator
    for large-dimensional covariance matrices").

        Sigma_hat = delta* * F + (1 - delta*) * S
    """
    X = returns.values
    t, n = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)

    # Sample covariance (MLE, divide by t).
    S = (Xc.T @ Xc) / t

    # Shrinkage target: scaled identity using the average diagonal of S.
    mu_bar = np.trace(S) / n
    F = mu_bar * np.eye(n)

    # pi-hat: sum of asymptotic variances of the entries of S.
    Xc2 = Xc ** 2
    pi_mat = (Xc2.T @ Xc2) / t - S ** 2
    pi_hat = pi_mat.sum()

    # rho-hat: estimation error of the target. For a scaled-identity target the
    # off-diagonal covariation term drops out, leaving only the diagonal piece.
    rho_hat = np.trace(pi_mat)

    # gamma-hat: misspecification of the target (Frobenius distance S to F).
    gamma_hat = np.linalg.norm(S - F, "fro") ** 2

    # Optimal shrinkage intensity, clipped to [0, 1].
    kappa = (pi_hat - rho_hat) / gamma_hat if gamma_hat > 0 else 0.0
    delta = max(0.0, min(1.0, kappa / t))

    sigma_hat = delta * F + (1.0 - delta) * S

    cov = pd.DataFrame(sigma_hat, index=returns.columns, columns=returns.columns)
    return annualize_cov(cov, periods)
