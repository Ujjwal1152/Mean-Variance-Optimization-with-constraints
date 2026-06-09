# Constrained Mean-Variance & Black-Litterman Portfolio Optimization

A compact, production-minded quant toolkit. It implements Markowitz mean-variance
optimization with the constraints you actually face in practice (position limits,
sector caps, turnover budgets), then layers Black-Litterman on top so you can
blend the market's implied views with your own.

```
portfolio_opt/
  estimators.py      annualization + Ledoit-Wolf shrinkage covariance
  data.py            yfinance loader (+ reproducible offline fallback), moments
  optimizer.py       constrained Markowitz via scipy.optimize SLSQP
  black_litterman.py reverse optimization + BL posterior
demo.py              end-to-end pipeline, plots, weights CSV
test_portfolio_opt.py  verification suite (constraints, closed-form, BL)
ui/
  app.py             Flask backend wrapping the package
  catalog.py         curated 85-name catalog + thematic baskets
  templates/index.html   the single-page "Portfolio Architect" web app
```

## Quick start (Python API)

```bash
pip install -r requirements.txt
python demo.py            # pulls real prices via yfinance
python demo.py --offline  # reproducible synthetic dataset, no network
python test_portfolio_opt.py
```

## Quick start (web UI)

A point-and-click interface for the whole workflow — universe building, ticker
discovery, constraint configuration, Black-Litterman views, and live charts.

```bash
pip install -r requirements.txt
python ui/app.py
# open http://127.0.0.1:5000
```

The UI is built for users who don't know tickers off-hand:

* **Search** by company name or ticker ("Apple", "bank", "NVDA"); results fall
  back to a live data-provider lookup for names outside the curated catalog.
* **Recommended baskets** — one click loads a ready-made universe (Balanced Core,
  Mega-cap Tech, Dividend Defensives, Financials, Semiconductors, …).
* **Browse by sector** with checkboxes and a live sector-mix bar on your selection.
* **Constraints** — max weight per asset, per-sector caps, long-only/short toggle,
  risk-free rate, lookback window, covariance estimator.
* **Views** — add absolute ("NVDA returns 22%") or relative ("AAPL beats XOM by
  8%") Black-Litterman views with a confidence level.
* **Results** — min-variance, max-Sharpe and Black-Litterman portfolios with KPI
  cards, an interactive efficient-frontier chart, a weights comparison, and an
  equilibrium-vs-BL expected-return chart.

If live prices can't be reached, flip **Offline mode** to run on the calibrated
synthetic dataset; results are flagged as illustrative in the UI.

```python
from portfolio_opt import load_prices, MeanVarianceOptimizer, Constraints

au = load_prices(["AAPL", "MSFT", "JPM", "XOM", "JNJ"], start="2021-01-01")
mv = MeanVarianceOptimizer.from_prices(au, risk_free_rate=0.04)

cons = Constraints(w_min=0.0, w_max=0.25,
                   sector_caps={"Technology": 0.40, "Energy": 0.25})
print(mv.max_sharpe(cons).summary())
```

> **Data note.** The primary loader uses `yfinance` adjusted closes. In a
> locked-down environment (no network) it transparently falls back to a
> *calibrated synthetic* dataset — sector-driven drifts/vols with a block
> correlation structure — so the pipeline always runs and is reproducible. The
> flag `AssetUniverse.is_synthetic` tells you which path was taken. Swap in real
> caps and `force_synthetic=False` for production.

---

## 1. The Markowitz problem

For `N` assets with annualized expected returns `μ` (N×1) and covariance `Σ`
(N×N), a portfolio is a weight vector `w`. Its expected return and variance are

```
μ_p = wᵀμ            σ_p² = wᵀΣw
```

Markowitz (1952) seeks weights that are *mean-variance efficient*: minimum
variance for a given expected return. The **efficient frontier** is the locus of
those portfolios in (σ, μ) space.

We solve three standard problems:

**Global minimum variance**

```
min  wᵀΣw      s.t.  1ᵀw = 1,   (+ real-world constraints)
 w
```

**Efficient return** (one point on the frontier)

```
min  wᵀΣw      s.t.  1ᵀw = 1,  μᵀw ≥ r*,  (+ constraints)
 w
```

**Maximum Sharpe (tangency)** portfolio — the efficient portfolio with the
highest reward-to-risk ratio:

```
max  (μᵀw − r_f) / √(wᵀΣw)     s.t.  1ᵀw = 1,  (+ constraints)
 w
```

The tangency portfolio is where the **Capital Market Line** — the ray from the
risk-free rate `r_f` — touches the frontier.

### Why `scipy.optimize` / SLSQP

Minimum-variance and efficient-return are quadratic programs; max-Sharpe is a
non-convex ratio under a budget constraint. **SLSQP** (Sequential Least-Squares
Quadratic Programming) is a general nonlinear solver that natively handles the
mix we need: equality constraints (full investment), inequality constraints
(sector caps, turnover), and box bounds (position limits). For the non-convex
Sharpe objective we run a small **multi-start** (equal-weight + random feasible
seeds) and keep the best optimum, which reliably recovers the tangency point.

### Real-world constraints (`Constraints`)

| Constraint | Form | Why it matters |
|---|---|---|
| Full investment | `Σ wᵢ = 1` | weights are a portfolio |
| Position limits (box) | `w_min ≤ wᵢ ≤ w_max` | `w_min=0` ⇒ long-only; caps avoid single-name concentration |
| Sector caps | `Σ_{i∈S} wᵢ ≤ cap_S` | risk/mandate limits, e.g. "≤40% Tech" |
| Group caps | `Σ_{i∈G} wᵢ ≤ cap_G` | arbitrary baskets / factor sleeves |
| Turnover budget | `Σ |wᵢ − w⁰ᵢ| ≤ τ` | limits trading cost vs current book `w⁰` |

Constraints can only **shrink** the feasible set, so a constrained frontier
always sits *inside* (lower return for given risk than) the unconstrained one —
visible in `efficient_frontier.png`, and asserted in the test suite.

### Covariance estimation

The sample covariance is noisy and often ill-conditioned, which makes naive MV
weights unstable. The default estimator is **Ledoit-Wolf linear shrinkage**
toward a scaled-identity target,

```
Σ̂ = δ·F + (1−δ)·S,    F = (tr S / N)·I,
```

with the shrinkage intensity `δ` estimated from the data. This guarantees an
invertible, well-conditioned matrix and materially reduces out-of-sample weight
variance. `method="sample"` is available for comparison.

---

## 2. Black-Litterman

Pure MV optimization is hypersensitive to `μ`: small changes in expected returns
produce wildly different, concentrated portfolios. Black-Litterman (1992) solves
this by starting from the market and treating your views as Bayesian updates.

**Step 1 — Reverse optimization (the prior).** If the market-cap portfolio
`w_mkt` is itself mean-variance optimal, we can invert the optimality condition
to recover the **implied equilibrium excess returns** the market is pricing:

```
π = δ · Σ · w_mkt,     δ = (E[r_mkt] − r_f) / σ_mkt²
```

`δ` is the market's risk-aversion coefficient. `π` is our prior — far more stable
than historical mean returns.

**Step 2 — Views.** Express `K` views as a linear system

```
P·μ = Q + ε,     ε ~ N(0, Ω)
```

- `P` (K×N) picks the assets in each view,
- `Q` (K×1) the expected magnitudes,
- `Ω` (K×K, diagonal) the **uncertainty** — smaller = more confident.

Views can be **absolute** (`P=[0,…,1,…,0]`, "NVDA returns 22%") or **relative**
(`P=[…,+1,…,−1,…]`, "AAPL beats XOM by 8%"). The `View` class takes an intuitive
`confidence ∈ (0,1]` and translates it into `Ω` by scaling each view's own prior
variance `pᵀ(τΣ)p` by `(1−c)/c`, so `c→1` makes a near-hard view.

**Step 3 — Posterior.** Blend the equilibrium prior `N(π, τΣ)` with the views:

```
μ_BL = [ (τΣ)⁻¹ + PᵀΩ⁻¹P ]⁻¹ [ (τΣ)⁻¹π + PᵀΩ⁻¹Q ]
Σ_BL = Σ + [ (τΣ)⁻¹ + PᵀΩ⁻¹P ]⁻¹
```

`τ` (≈0.01–0.05) scales the uncertainty of the prior mean. With **no views**,
`μ_BL = π` exactly (verified in tests). Each view tilts the posterior *only* in
its own direction, by an amount governed by its confidence — so the result stays
diversified and intuitive instead of betting the book on one estimate.

**Step 4 — Optimize.** Feed `μ_BL` and `Σ_BL` into the *same* constrained
optimizer. In the demo, the views (bullish NVDA, AAPL over XOM, financials
basket) pull the BL portfolio toward NVDA (pinned at its 25% cap), lift JPM/GS,
and favor AAPL over XOM — exactly the stated tilts, all while respecting the
sector caps and position limits.

---

## 3. Verification

`test_portfolio_opt.py` checks the math rather than just running it:

- **Constraints respected** — budget, box bounds, sector caps, turnover all hold
  on solved weights.
- **Constraints raise variance** — capped min-variance ≥ unconstrained
  min-variance.
- **Frontier monotonicity** — return increases and volatility is non-decreasing
  along the frontier.
- **Closed-form cross-check** — the budget-only min-variance portfolio matches
  the analytic `w = Σ⁻¹1 / (1ᵀΣ⁻¹1)` to 1e-3.
- **Black-Litterman** — zero views reproduce equilibrium `π`; a strong absolute
  view provably tilts the posterior toward it.

All eight pass. Outputs land in `outputs/`: `efficient_frontier.png`,
`bl_weights_comparison.png`, `weights.csv`.

## Production notes

- Replace the proxy market weights in `demo.py` with real free-float market caps.
- Returns use log returns by default for time-additivity; switch with `kind=`.
- Add transaction-cost terms to the objective, or a tracking-error constraint vs
  a benchmark, by extending `Constraints` and the objective in `optimizer.py`.
- For very large universes, swap SLSQP for a dedicated QP backend (e.g. OSQP /
  cvxpy) on the quadratic problems; the BL and estimator code is unchanged.

## References

- Markowitz (1952), *Portfolio Selection*, Journal of Finance.
- Black & Litterman (1992), *Global Portfolio Optimization*, FAJ.
- Ledoit & Wolf (2004), *A well-conditioned estimator for large-dimensional
  covariance matrices*, J. Multivariate Analysis.
- Idzorek (2007), *A step-by-step guide to the Black-Litterman model*.
