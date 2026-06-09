"""
Black-Litterman model.

Plain mean-variance optimization is notoriously sensitive to the expected-return
vector: tiny changes in mu produce wildly different, concentrated, often
counter-intuitive weights. Black & Litterman (1992) fix this by *anchoring* on
the market and treating investor views as Bayesian updates.

Pipeline
--------
1. Reverse optimization. Given market-cap weights w_mkt and covariance Sigma,
   back out the **implied equilibrium excess returns** the market is pricing:

       pi = delta * Sigma @ w_mkt

   where delta is the market risk-aversion coefficient,
   delta = (E[r_mkt] - r_f) / sigma_mkt^2.

2. Views. The investor expresses K views as a linear system:

       P @ mu = Q + eps,   eps ~ N(0, Omega)

   P (K x N) picks the assets, Q (K) the expected magnitudes, and Omega (K x K)
   the *confidence* (smaller variance = stronger view). Views can be absolute
   ("NVDA returns 20%/yr") or relative ("Tech beats Energy by 5%").

3. Posterior. Combine the equilibrium prior N(pi, tau*Sigma) with the views to
   get the Black-Litterman posterior expected returns (and covariance):

       mu_bl = [ (tau*Sigma)^-1 + P' Omega^-1 P ]^-1
               [ (tau*Sigma)^-1 pi + P' Omega^-1 Q ]

4. Optimize. Feed mu_bl (+ the BL posterior covariance) into the *same*
   constrained mean-variance optimizer. Because mu_bl only departs from
   equilibrium in the direction of stated views, the resulting portfolios are
   stable and intuitive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class View:
    """A single Black-Litterman view.

    Absolute view:  assets={"NVDA": 1.0}, q=0.20      -> "NVDA returns 20%"
    Relative view:  assets={"AAPL": 1.0, "XOM": -1.0}, q=0.05
                    -> "AAPL outperforms XOM by 5%"

    ``confidence`` in (0, 1] is an intuitive knob: 1.0 = very confident
    (tight Omega), small = weak. It is translated into an Omega entry using the
    Idzorek-style scaling of the view's own prior variance.
    """

    assets: Dict[str, float]
    q: float
    confidence: float = 0.5


class BlackLitterman:
    """Black-Litterman posterior return/covariance estimator."""

    def __init__(
        self,
        cov: pd.DataFrame,
        market_weights: pd.Series,
        risk_free_rate: float = 0.02,
        delta: Optional[float] = None,
        tau: float = 0.05,
        market_excess_return: float = 0.055,
    ):
        """
        Parameters
        ----------
        cov : annualized covariance matrix (N x N).
        market_weights : market-cap (or benchmark) weights, indexed by ticker.
        risk_free_rate : annual risk-free rate.
        delta : market risk-aversion. If None it is implied from
                ``market_excess_return`` and the market variance.
        tau : scalar on the uncertainty of the prior mean (typically 0.01-0.05).
        market_excess_return : E[r_mkt] - r_f used to imply delta when not given.
        """
        self.tickers = list(market_weights.index)
        self.cov = cov.loc[self.tickers, self.tickers].values.astype(float)
        self.w_mkt = market_weights.values.astype(float)
        self.rf = float(risk_free_rate)
        self.tau = float(tau)

        if delta is None:
            var_mkt = float(self.w_mkt @ self.cov @ self.w_mkt)
            delta = market_excess_return / var_mkt if var_mkt > 0 else 2.5
        self.delta = float(delta)

        # Implied equilibrium excess returns.
        self.pi = self.delta * self.cov @ self.w_mkt

    # ------------------------------------------------------------------
    @property
    def implied_returns(self) -> pd.Series:
        """Reverse-optimized equilibrium excess returns pi (annualized)."""
        return pd.Series(self.pi, index=self.tickers, name="implied_excess_return")

    # ------------------------------------------------------------------
    def _build_view_matrices(self, views: Sequence[View]):
        """Assemble P (K x N), Q (K), and Omega (K x K) from View objects."""
        k, n = len(views), len(self.tickers)
        P = np.zeros((k, n))
        Q = np.zeros(k)
        idx = {t: i for i, t in enumerate(self.tickers)}

        for r, v in enumerate(views):
            for asset, coef in v.assets.items():
                if asset not in idx:
                    raise KeyError(f"view references unknown asset {asset!r}")
                P[r, idx[asset]] = coef
            Q[r] = v.q

        # Omega: diagonal. Base each view's uncertainty on its own prior
        # variance p' (tau Sigma) p, scaled by (1 - conf)/conf so that
        # confidence -> 1 tightens Omega toward zero (a near-hard view).
        tau_cov = self.tau * self.cov
        omega_diag = np.empty(k)
        for r, v in enumerate(views):
            base = float(P[r] @ tau_cov @ P[r])
            conf = min(max(v.confidence, 1e-3), 1.0)
            omega_diag[r] = base * (1.0 - conf) / conf
            omega_diag[r] = max(omega_diag[r], 1e-8)  # keep invertible
        Omega = np.diag(omega_diag)
        return P, Q, Omega

    # ------------------------------------------------------------------
    def posterior(self, views: Sequence[View]) -> Tuple[pd.Series, pd.DataFrame]:
        """Black-Litterman posterior (expected excess returns, covariance).

        Returns
        -------
        mu_bl : pd.Series        posterior expected EXCESS returns
        cov_bl : pd.DataFrame    posterior covariance of returns (Sigma + M)
        """
        tau_cov = self.tau * self.cov
        tau_cov_inv = np.linalg.inv(tau_cov)

        if not views:
            mu = self.pi.copy()
            cov_bl = self.cov + tau_cov
            return (pd.Series(mu, index=self.tickers),
                    pd.DataFrame(cov_bl, index=self.tickers, columns=self.tickers))

        P, Q, Omega = self._build_view_matrices(views)
        Omega_inv = np.linalg.inv(Omega)

        # Posterior precision and mean.
        A = tau_cov_inv + P.T @ Omega_inv @ P
        A_inv = np.linalg.inv(A)
        b = tau_cov_inv @ self.pi + P.T @ Omega_inv @ Q
        mu_bl = A_inv @ b

        # Posterior covariance of returns: Sigma + posterior var of the mean.
        cov_bl = self.cov + A_inv

        return (pd.Series(mu_bl, index=self.tickers, name="bl_excess_return"),
                pd.DataFrame(cov_bl, index=self.tickers, columns=self.tickers))

    # ------------------------------------------------------------------
    def expected_returns(self, views: Sequence[View],
                          total: bool = True) -> pd.Series:
        """Posterior expected returns, as total returns (add r_f) by default."""
        mu_bl, _ = self.posterior(views)
        return mu_bl + self.rf if total else mu_bl
