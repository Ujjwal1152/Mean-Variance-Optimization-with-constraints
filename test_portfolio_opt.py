"""
Verification suite. Run with:  python -m pytest test_portfolio_opt.py -q
(or just `python test_portfolio_opt.py` to run a lightweight check.)

Covers:
* constraints are respected (budget, box bounds, sector caps, turnover)
* the constrained min-variance portfolio is never lower-variance than the
  unconstrained one (constraints can only hurt the objective)
* the frontier is monotone (return increases with vol) and concave-ish
* analytic cross-check: unconstrained min-variance matches the closed-form
  w = Sigma^-1 1 / (1' Sigma^-1 1)
* Black-Litterman: zero views => posterior mean equals equilibrium pi;
  a strong absolute view tilts the posterior toward the view.
"""

import numpy as np
import pandas as pd

from portfolio_opt import (
    load_prices, MeanVarianceOptimizer, Constraints, BlackLitterman, View,
)

UNIVERSE = ["AAPL", "MSFT", "NVDA", "JPM", "GS", "BAC",
            "XOM", "CVX", "JNJ", "PFE", "PG", "KO"]


def _setup():
    au = load_prices(UNIVERSE, start="2021-01-01", force_synthetic=True)
    mu, cov = au.moments(method="ledoit_wolf")
    return au, mu, cov


def test_budget_and_bounds():
    au, mu, cov = _setup()
    mv = MeanVarianceOptimizer(mu, cov, sector_map=au.sectors)
    cons = Constraints(w_min=0.0, w_max=0.25)
    r = mv.min_variance(cons)
    w = r.weights
    assert abs(w.sum() - 1) < 1e-6
    assert w.min() >= -1e-6 and w.max() <= 0.25 + 1e-6


def test_sector_caps_respected():
    au, mu, cov = _setup()
    mv = MeanVarianceOptimizer(mu, cov, sector_map=au.sectors)
    cons = Constraints(w_min=0.0, w_max=0.30,
                       sector_caps={"Technology": 0.30})
    r = mv.max_sharpe(cons)
    tech = sum(r.weights[t] for t in au.tickers if au.sectors[t] == "Technology")
    assert tech <= 0.30 + 1e-6


def test_turnover_budget():
    au, mu, cov = _setup()
    mv = MeanVarianceOptimizer(mu, cov, sector_map=au.sectors)
    w0 = np.full(len(au.tickers), 1 / len(au.tickers))
    cons = Constraints(w_min=0.0, w_max=1.0, max_turnover=0.20, prev_weights=w0)
    r = mv.min_variance(cons)
    turnover = np.sum(np.abs(r.weights.values - w0))
    assert turnover <= 0.20 + 1e-4


def test_constraints_raise_variance():
    au, mu, cov = _setup()
    mv = MeanVarianceOptimizer(mu, cov, sector_map=au.sectors)
    free = mv.min_variance(Constraints(w_min=-1.0, w_max=1.0))
    capped = mv.min_variance(Constraints(w_min=0.0, w_max=0.15))
    assert capped.volatility >= free.volatility - 1e-6


def test_frontier_monotone():
    au, mu, cov = _setup()
    mv = MeanVarianceOptimizer(mu, cov, sector_map=au.sectors)
    f = mv.efficient_frontier(25, Constraints(w_min=0.0, w_max=0.30))
    # Returns increase along the frontier; volatility is non-decreasing.
    assert f["return"].is_monotonic_increasing
    assert (f["volatility"].diff().dropna() >= -1e-4).all()


def test_min_variance_closed_form():
    """Unconstrained (sum=1 only) min-variance matches Sigma^-1 1 / 1'Sigma^-1 1."""
    au, mu, cov = _setup()
    mv = MeanVarianceOptimizer(mu, cov, sector_map=au.sectors)
    # allow shorts and >1 weights so only the budget constraint binds
    r = mv.min_variance(Constraints(w_min=-5.0, w_max=5.0))
    S_inv = np.linalg.inv(cov.values)
    ones = np.ones(len(mu))
    w_cf = S_inv @ ones / (ones @ S_inv @ ones)
    assert np.allclose(r.weights.values, w_cf, atol=1e-3)


def test_bl_zero_views_is_equilibrium():
    au, mu, cov = _setup()
    mkt = pd.Series(np.full(len(au.tickers), 1 / len(au.tickers)), index=au.tickers)
    bl = BlackLitterman(cov, mkt, risk_free_rate=0.04, tau=0.05)
    mu_bl, _ = bl.posterior([])
    assert np.allclose(mu_bl.values, bl.implied_returns.values, atol=1e-8)


def test_bl_view_tilts_posterior():
    au, mu, cov = _setup()
    mkt = pd.Series(np.full(len(au.tickers), 1 / len(au.tickers)), index=au.tickers)
    bl = BlackLitterman(cov, mkt, risk_free_rate=0.04, tau=0.05)
    eq = bl.implied_returns
    # strong bullish absolute view on NVDA well above its equilibrium value
    v = View(assets={"NVDA": 1.0}, q=eq["NVDA"] + 0.15, confidence=0.9)
    mu_bl, _ = bl.posterior([v])
    assert mu_bl["NVDA"] > eq["NVDA"] + 1e-4


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed")
