"""
Markowitz mean-variance optimization with real-world constraints.

The optimizer minimizes portfolio variance (optionally net of a return reward)
subject to linear constraints, using SLSQP from ``scipy.optimize`` — a general
nonlinear constrained solver that handles the box bounds, equality
(full-investment), and inequality (sector cap, turnover) constraints we need
without requiring a bespoke QP backend.

Objectives
----------
* ``min_variance()``      : global minimum-variance portfolio.
* ``max_sharpe()``        : tangency portfolio (max excess-return / vol).
* ``efficient_return(r)`` : min variance s.t. expected return >= r.
* ``efficient_frontier()``: the set of efficient-return portfolios.

Real-world constraints (see :class:`Constraints`)
-------------------------------------------------
* full investment        : sum(w) = 1
* box position limits     : w_min <= w_i <= w_max  (long-only is w_min=0)
* sector caps             : sum_{i in S} w_i <= cap_S
* turnover budget         : sum |w_i - w0_i| <= tau   (vs a prior portfolio w0)

All math is in annualized space; pass annualized ``mu`` and ``cov``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .estimators import TRADING_DAYS


# ----------------------------------------------------------------------------
# Constraints
# ----------------------------------------------------------------------------
@dataclass
class Constraints:
    """Real-world allocation constraints.

    Parameters
    ----------
    w_min, w_max : float
        Per-asset lower/upper bounds. ``w_min=0`` enforces long-only.
        A scalar applies to every asset.
    sector_caps : dict[str, float]
        Maximum aggregate weight per sector, e.g. {"Technology": 0.40}.
        Requires ``sector_map`` to be set on the optimizer.
    group_caps : dict[str, (list[str], float)]
        Arbitrary named groups of tickers with a cap, for ad-hoc baskets.
    max_turnover : float | None
        L1 turnover budget relative to ``prev_weights`` (sum of absolute trades).
    prev_weights : np.ndarray | None
        Current holdings the turnover budget is measured against.
    """

    w_min: float = 0.0
    w_max: float = 1.0
    sector_caps: Dict[str, float] = field(default_factory=dict)
    group_caps: Dict[str, Tuple[List[str], float]] = field(default_factory=dict)
    max_turnover: Optional[float] = None
    prev_weights: Optional[np.ndarray] = None


@dataclass
class OptimizationResult:
    """Solved portfolio plus its annualized risk/return characteristics."""

    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe: float
    success: bool
    message: str

    def summary(self, top: Optional[int] = None) -> str:
        w = self.weights[self.weights.abs() > 1e-4].sort_values(ascending=False)
        if top:
            w = w.head(top)
        lines = [
            f"  exp. return : {self.expected_return:7.2%}",
            f"  volatility  : {self.volatility:7.2%}",
            f"  Sharpe      : {self.sharpe:7.2f}",
            "  weights:",
        ]
        lines += [f"    {k:<6} {v:7.2%}" for k, v in w.items()]
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# Optimizer
# ----------------------------------------------------------------------------
class MeanVarianceOptimizer:
    """Constrained mean-variance optimizer over annualized moments."""

    def __init__(
        self,
        mu: pd.Series,
        cov: pd.DataFrame,
        risk_free_rate: float = 0.02,
        sector_map: Optional[Dict[str, str]] = None,
    ):
        self.tickers = list(mu.index)
        self.mu = mu.values.astype(float)
        self.cov = cov.loc[self.tickers, self.tickers].values.astype(float)
        self.rf = float(risk_free_rate)
        self.sector_map = sector_map or {}
        self.n = len(self.tickers)

    # --- constructors -------------------------------------------------------
    @classmethod
    def from_prices(cls, prices, risk_free_rate: float = 0.02,
                    cov_method: str = "ledoit_wolf", sector_map=None,
                    kind: str = "log"):
        """Build directly from a price DataFrame (estimates moments internally)."""
        from .data import AssetUniverse
        au = prices if isinstance(prices, AssetUniverse) else AssetUniverse(prices)
        mu, cov = au.moments(method=cov_method, kind=kind)
        return cls(mu, cov, risk_free_rate,
                   sector_map=sector_map or getattr(au, "sectors", None))

    # --- portfolio statistics ----------------------------------------------
    def portfolio_return(self, w: np.ndarray) -> float:
        return float(self.mu @ w)

    def portfolio_variance(self, w: np.ndarray) -> float:
        return float(w @ self.cov @ w)

    def portfolio_vol(self, w: np.ndarray) -> float:
        return float(np.sqrt(max(self.portfolio_variance(w), 0.0)))

    def sharpe(self, w: np.ndarray) -> float:
        vol = self.portfolio_vol(w)
        return (self.portfolio_return(w) - self.rf) / vol if vol > 0 else 0.0

    # --- constraint assembly ------------------------------------------------
    def _bounds(self, c: Constraints):
        return tuple((c.w_min, c.w_max) for _ in range(self.n))

    def _constraints(self, c: Constraints, target_return: Optional[float] = None):
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]  # full investment

        if target_return is not None:
            cons.append({
                "type": "ineq",
                "fun": lambda w, r=target_return: self.mu @ w - r,
            })

        # Sector caps: sum of weights in a sector must not exceed the cap.
        for sector, cap in c.sector_caps.items():
            idx = [i for i, t in enumerate(self.tickers)
                   if self.sector_map.get(t) == sector]
            if idx:
                cons.append({
                    "type": "ineq",
                    "fun": lambda w, idx=idx, cap=cap: cap - np.sum(w[list(idx)]),
                })

        # Arbitrary named group caps.
        for _, (members, cap) in c.group_caps.items():
            idx = [self.tickers.index(t) for t in members if t in self.tickers]
            if idx:
                cons.append({
                    "type": "ineq",
                    "fun": lambda w, idx=idx, cap=cap: cap - np.sum(w[list(idx)]),
                })

        # Turnover budget vs prior holdings (L1).
        if c.max_turnover is not None and c.prev_weights is not None:
            w0 = np.asarray(c.prev_weights, dtype=float)
            cons.append({
                "type": "ineq",
                "fun": lambda w, w0=w0, tau=c.max_turnover: tau - np.sum(np.abs(w - w0)),
            })

        return cons

    def _x0(self, c: Constraints) -> np.ndarray:
        """Feasible-ish warm start: clipped equal weight, renormalized."""
        w = np.clip(np.full(self.n, 1.0 / self.n), c.w_min, c.w_max)
        s = w.sum()
        return w / s if s > 0 else np.full(self.n, 1.0 / self.n)

    def _solve(self, objective, c: Constraints, target_return=None) -> np.ndarray:
        res = minimize(
            objective,
            self._x0(c),
            method="SLSQP",
            bounds=self._bounds(c),
            constraints=self._constraints(c, target_return),
            options={"maxiter": 500, "ftol": 1e-10},
        )
        return res

    def _package(self, res) -> OptimizationResult:
        w = np.asarray(res.x, dtype=float)
        w[np.abs(w) < 1e-9] = 0.0
        return OptimizationResult(
            weights=pd.Series(w, index=self.tickers),
            expected_return=self.portfolio_return(w),
            volatility=self.portfolio_vol(w),
            sharpe=self.sharpe(w),
            success=bool(res.success),
            message=str(res.message),
        )

    # --- objectives ---------------------------------------------------------
    def min_variance(self, constraints: Optional[Constraints] = None) -> OptimizationResult:
        """Global minimum-variance portfolio."""
        c = constraints or Constraints()
        res = self._solve(self.portfolio_variance, c)
        return self._package(res)

    def efficient_return(self, target_return: float,
                         constraints: Optional[Constraints] = None) -> OptimizationResult:
        """Minimum variance subject to expected return >= target_return."""
        c = constraints or Constraints()
        res = self._solve(self.portfolio_variance, c, target_return=target_return)
        return self._package(res)

    def max_sharpe(self, constraints: Optional[Constraints] = None) -> OptimizationResult:
        """Maximum-Sharpe (tangency) portfolio.

        Maximizing Sharpe is non-convex in w under a budget constraint, so we
        minimize the negative Sharpe ratio directly with SLSQP. To avoid the
        scale degeneracy of the ratio we keep the full-investment constraint;
        SLSQP with multiple restarts reliably finds the tangency point on the
        constrained frontier.
        """
        c = constraints or Constraints()

        def neg_sharpe(w):
            vol = np.sqrt(max(w @ self.cov @ w, 1e-18))
            return -(self.mu @ w - self.rf) / vol

        best = None
        # Multi-start: equal-weight plus random feasible points for robustness.
        starts = [self._x0(c)]
        rng = np.random.default_rng(0)
        for _ in range(8):
            r = np.clip(rng.random(self.n), c.w_min, c.w_max)
            starts.append(r / r.sum())
        for x0 in starts:
            res = minimize(
                neg_sharpe, x0, method="SLSQP",
                bounds=self._bounds(c),
                constraints=self._constraints(c),
                options={"maxiter": 500, "ftol": 1e-10},
            )
            if res.success and (best is None or res.fun < best.fun):
                best = res
        if best is None:  # fall back to last attempt
            best = res
        return self._package(best)

    # --- efficient frontier -------------------------------------------------
    def efficient_frontier(self, n_points: int = 40,
                           constraints: Optional[Constraints] = None
                           ) -> pd.DataFrame:
        """Trace the constrained efficient frontier.

        Sweeps target returns from the min-variance portfolio's return up to the
        maximum achievable return (subject to the constraints) and solves an
        ``efficient_return`` problem at each level.
        """
        c = constraints or Constraints()
        mv = self.min_variance(c)
        r_min = mv.expected_return

        # Max feasible return: a tiny LP solved as a min on -mu via SLSQP.
        res_max = self._solve(lambda w: -(self.mu @ w), c)
        r_max = self.portfolio_return(res_max.x)

        targets = np.linspace(r_min, r_max, n_points)
        rows = []
        for r in targets:
            sol = self.efficient_return(r, c)
            if sol.success:
                rows.append({
                    "target_return": r,
                    "return": sol.expected_return,
                    "volatility": sol.volatility,
                    "sharpe": sol.sharpe,
                    **{f"w_{t}": sol.weights[t] for t in self.tickers},
                })
        return pd.DataFrame(rows)
