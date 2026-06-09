"""
portfolio_opt
=============

A compact, production-minded toolkit for mean-variance portfolio construction.

Modules
-------
data            : price / return loading (yfinance live + offline fallback) and
                  robust moment estimation (sample, Ledoit-Wolf shrinkage).
estimators      : annualization helpers and covariance shrinkage.
optimizer       : Markowitz optimization via scipy.optimize (SLSQP) with
                  real-world constraints (box position limits, sector caps,
                  turnover budget) and the efficient frontier.
black_litterman : Reverse-optimization for implied equilibrium returns and the
                  Black-Litterman posterior blend of equilibrium + investor views.

Quick start
-----------
>>> from portfolio_opt import load_prices, MeanVarianceOptimizer
>>> prices = load_prices(["AAPL", "MSFT", "JPM", "XOM"], start="2021-01-01")
>>> mv = MeanVarianceOptimizer.from_prices(prices)
>>> w = mv.max_sharpe()
"""

from .data import load_prices, returns_from_prices, AssetUniverse
from .estimators import (
    annualize_returns,
    annualize_cov,
    sample_moments,
    ledoit_wolf_cov,
)
from .optimizer import (
    MeanVarianceOptimizer,
    Constraints,
    OptimizationResult,
)
from .black_litterman import BlackLitterman, View

__all__ = [
    "load_prices",
    "returns_from_prices",
    "AssetUniverse",
    "annualize_returns",
    "annualize_cov",
    "sample_moments",
    "ledoit_wolf_cov",
    "MeanVarianceOptimizer",
    "Constraints",
    "OptimizationResult",
    "BlackLitterman",
    "View",
]

__version__ = "0.1.0"
