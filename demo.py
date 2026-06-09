"""
End-to-end demo: constrained Markowitz + Black-Litterman.

Run:
    python demo.py                 # tries yfinance, falls back to synthetic
    python demo.py --offline       # force the reproducible synthetic dataset

Outputs (written to ./outputs/):
    efficient_frontier.png         # constrained vs unconstrained frontier + key portfolios
    bl_weights_comparison.png      # market vs equilibrium vs BL-with-views weights
    weights.csv                    # tabulated weights for every portfolio
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from portfolio_opt import (
    load_prices,
    MeanVarianceOptimizer,
    Constraints,
    BlackLitterman,
    View,
)

OUTDIR = os.path.join(os.path.dirname(__file__), "outputs")
RF = 0.04  # annual risk-free rate

UNIVERSE = ["AAPL", "MSFT", "NVDA", "JPM", "GS", "BAC",
            "XOM", "CVX", "JNJ", "PFE", "PG", "KO"]


def banner(t):
    print("\n" + "=" * 68 + f"\n{t}\n" + "=" * 68)


def main(offline: bool):
    os.makedirs(OUTDIR, exist_ok=True)
    pd.set_option("display.width", 120)

    # ----------------------------------------------------------------- data
    banner("1. DATA")
    au = load_prices(UNIVERSE, start="2021-01-01", force_synthetic=offline)
    src = "SYNTHETIC (offline fallback)" if au.is_synthetic else "yfinance (live)"
    print(f"Universe : {', '.join(au.tickers)}")
    print(f"Source   : {src}")
    print(f"Window   : {au.prices.index[0].date()} -> {au.prices.index[-1].date()}"
          f"  ({len(au.prices)} days)")

    mu, cov = au.moments(method="ledoit_wolf")
    print("\nAnnualized expected return / volatility:")
    diag = pd.DataFrame({
        "exp_return": mu,
        "volatility": np.sqrt(np.diag(cov)),
        "sector": [au.sectors.get(t, "?") for t in au.tickers],
    })
    print(diag.round(3).to_string())

    # -------------------------------------------------- constrained Markowitz
    banner("2. MARKOWITZ WITH REAL-WORLD CONSTRAINTS")
    mv = MeanVarianceOptimizer(mu, cov, risk_free_rate=RF, sector_map=au.sectors)

    # Long-only, max 25% per name, sector caps, no single sector above 40%.
    cons = Constraints(
        w_min=0.0,
        w_max=0.25,
        sector_caps={"Technology": 0.40, "Financials": 0.35,
                     "Energy": 0.25, "Healthcare": 0.30, "ConsumerStaples": 0.30},
    )

    gmv = mv.min_variance(cons)
    tan = mv.max_sharpe(cons)
    print("\nGlobal minimum-variance portfolio:")
    print(gmv.summary())
    print("\nMax-Sharpe (tangency) portfolio:")
    print(tan.summary())

    # Verify the constraints actually bind / are respected.
    _check_constraints(tan, cons, au.sectors)

    # Unconstrained (long-only budget only) frontier for contrast.
    cons_loose = Constraints(w_min=0.0, w_max=1.0)
    front_c = mv.efficient_frontier(40, cons)
    front_u = mv.efficient_frontier(40, cons_loose)

    # ---------------------------------------------------- Black-Litterman
    banner("3. BLACK-LITTERMAN WITH VIEWS")
    # Proxy market-cap weights (would be real caps in production).
    mkt_w = _proxy_market_weights(au.tickers)
    bl = BlackLitterman(cov, mkt_w, risk_free_rate=RF, tau=0.05,
                        market_excess_return=0.05)

    print("\nImplied equilibrium excess returns (reverse-optimized):")
    print(bl.implied_returns.round(4).to_string())

    views = [
        View(assets={"NVDA": 1.0}, q=0.22, confidence=0.65),               # absolute
        View(assets={"AAPL": 1.0, "XOM": -1.0}, q=0.08, confidence=0.50),  # relative
        View(assets={"JPM": 0.5, "GS": 0.5}, q=0.12, confidence=0.40),     # basket
    ]
    print("\nViews:")
    print("  1. NVDA returns 22%/yr (abs, conf 0.65)")
    print("  2. AAPL outperforms XOM by 8%/yr (rel, conf 0.50)")
    print("  3. Financials basket (JPM,GS) returns 12%/yr (conf 0.40)")

    mu_bl = bl.expected_returns(views, total=True)
    _, cov_bl = bl.posterior(views)
    print("\nEquilibrium vs Black-Litterman expected (total) returns:")
    comp = pd.DataFrame({
        "equilibrium": bl.implied_returns + RF,
        "black_litterman": mu_bl,
        "delta": mu_bl - (bl.implied_returns + RF),
    })
    print(comp.round(4).to_string())

    # Optimize on the BL posterior with the SAME real-world constraints.
    mv_bl = MeanVarianceOptimizer(mu_bl, cov_bl, risk_free_rate=RF,
                                  sector_map=au.sectors)
    bl_port = mv_bl.max_sharpe(cons)
    print("\nBlack-Litterman max-Sharpe portfolio (constrained):")
    print(bl_port.summary())
    _check_constraints(bl_port, cons, au.sectors)

    # ----------------------------------------------------------- outputs
    banner("4. OUTPUTS")
    _save_weights_csv(au.tickers, {
        "market": mkt_w,
        "mv_min_variance": gmv.weights,
        "mv_max_sharpe": tan.weights,
        "bl_max_sharpe": bl_port.weights,
    })
    _plot_frontier(front_c, front_u, gmv, tan, bl_port, RF)
    _plot_bl_weights(au.tickers, mkt_w, tan.weights, bl_port.weights)
    print(f"Wrote weights.csv, efficient_frontier.png, bl_weights_comparison.png "
          f"to {OUTDIR}/")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _proxy_market_weights(tickers) -> pd.Series:
    """Crude cap proxy so the demo is self-contained; replace with real caps."""
    caps = {
        "AAPL": 3.0, "MSFT": 3.1, "NVDA": 2.9, "JPM": 0.6, "GS": 0.16,
        "BAC": 0.28, "XOM": 0.5, "CVX": 0.30, "JNJ": 0.38, "PFE": 0.16,
        "PG": 0.38, "KO": 0.27,
    }
    s = pd.Series({t: caps.get(t, 0.2) for t in tickers})
    return s / s.sum()


def _check_constraints(res, cons: Constraints, sectors):
    """Assert the solved weights respect bounds and sector caps."""
    w = res.weights
    assert w.min() >= cons.w_min - 1e-6, "lower bound violated"
    assert w.max() <= cons.w_max + 1e-6, "upper bound violated"
    assert abs(w.sum() - 1.0) < 1e-6, "budget violated"
    for sec, cap in cons.sector_caps.items():
        tot = sum(w[t] for t in w.index if sectors.get(t) == sec)
        assert tot <= cap + 1e-6, f"sector cap {sec} violated: {tot:.3f} > {cap}"
    print("  [constraints OK: bounds, budget, sector caps all satisfied]")


def _save_weights_csv(tickers, named_weights):
    df = pd.DataFrame({name: w.reindex(tickers) for name, w in named_weights.items()})
    df.index.name = "ticker"
    df.round(4).to_csv(os.path.join(OUTDIR, "weights.csv"))


def _plot_frontier(front_c, front_u, gmv, tan, bl_port, rf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(front_u["volatility"], front_u["return"], "--", color="#9aa0a6",
            label="Frontier (long-only, no caps)")
    ax.plot(front_c["volatility"], front_c["return"], "-", color="#1a73e8", lw=2,
            label="Frontier (caps + 25% position limit)")

    for port, name, color, mk in [
        (gmv, "Min-Variance", "#188038", "o"),
        (tan, "Max-Sharpe", "#d93025", "*"),
        (bl_port, "Black-Litterman", "#9334e6", "D"),
    ]:
        ax.scatter(port.volatility, port.expected_return, c=color, s=140,
                   marker=mk, zorder=5, label=name, edgecolors="white")

    # Capital market line from the constrained tangency portfolio.
    x = np.linspace(0, front_c["volatility"].max() * 1.05, 50)
    ax.plot(x, rf + tan.sharpe * x, ":", color="#d93025", alpha=0.7,
            label="Capital Market Line")

    ax.set_xlabel("Annualized volatility")
    ax.set_ylabel("Annualized expected return")
    ax.set_title("Efficient Frontier — constrained vs unconstrained")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "efficient_frontier.png"), dpi=130)
    plt.close(fig)


def _plot_bl_weights(tickers, mkt_w, mv_w, bl_w):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(tickers))
    width = 0.27
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - width, mkt_w.reindex(tickers).values, width, label="Market (equilibrium)",
           color="#9aa0a6")
    ax.bar(x, mv_w.reindex(tickers).values, width, label="MV Max-Sharpe",
           color="#1a73e8")
    ax.bar(x + width, bl_w.reindex(tickers).values, width, label="BL Max-Sharpe (views)",
           color="#9334e6")
    ax.set_xticks(x)
    ax.set_xticklabels(tickers, rotation=45, ha="right")
    ax.set_ylabel("Weight")
    ax.set_title("Portfolio weights: market vs mean-variance vs Black-Litterman")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "bl_weights_comparison.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true",
                   help="force the reproducible synthetic dataset")
    args = p.parse_args()
    main(offline=args.offline)
