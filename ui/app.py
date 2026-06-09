"""
Flask backend for the portfolio universe-builder UI.

Wraps the existing ``portfolio_opt`` package:

    GET  /                 -> the single-page app
    GET  /api/catalog      -> curated tickers, sectors, theme baskets
    GET  /api/search?q=    -> ticker discovery (catalog + optional live lookup)
    POST /api/optimize     -> run Markowitz (+ Black-Litterman) and return
                              weights, frontier points and risk/return stats

Run:
    pip install flask
    python ui/app.py           # then open http://127.0.0.1:5000
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

# Make the parent package importable when run as `python ui/app.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_opt import (  # noqa: E402
    load_prices, MeanVarianceOptimizer, Constraints, BlackLitterman, View,
)
import catalog as cat  # noqa: E402

app = Flask(__name__)

# Cache loaded universes within a process run so repeated optimizations on the
# same selection don't re-fetch/re-simulate prices.
_PRICE_CACHE: dict = {}


# ---------------------------------------------------------------------------
# Static metadata
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/catalog")
def api_catalog():
    return jsonify({
        "assets": cat.catalog_records(),
        "sectors": [{"key": s, "label": cat.SECTOR_LABELS[s]} for s in cat.SECTOR_ORDER],
        "themes": [
            {"key": k, "label": v["label"], "blurb": v["blurb"], "tickers": v["tickers"]}
            for k, v in cat.THEMES.items()
        ],
    })


@app.route("/api/search")
def api_search():
    """Discovery: substring match on the catalog, plus optional live lookup."""
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify({"results": []})

    ql = q.lower()
    results = []
    seen = set()
    for rec in cat.catalog_records():
        if ql in rec["ticker"].lower() or ql in rec["name"].lower():
            results.append({**rec, "source": "catalog"})
            seen.add(rec["ticker"])

    # Optional live lookup to reach names outside the curated catalog.
    if len(results) < 8:
        for r in _live_search(q):
            if r["ticker"] not in seen:
                results.append(r)
                seen.add(r["ticker"])

    return jsonify({"results": results[:25]})


def _live_search(q):
    """Best-effort live ticker lookup via yfinance; silent no-op if unavailable."""
    try:
        import yfinance as yf
        res = yf.Search(q, max_results=10)
        out = []
        for quote in getattr(res, "quotes", []) or []:
            sym = quote.get("symbol")
            if not sym:
                continue
            out.append({
                "ticker": sym,
                "name": quote.get("shortname") or quote.get("longname") or sym,
                "sector": quote.get("sector") or "Unknown",
                "sector_label": quote.get("sector") or "Unknown",
                "cap": 50.0,
                "source": "live",
            })
        return out
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------
def _load_universe(tickers, start, force_synthetic):
    key = (tuple(tickers), start, bool(force_synthetic))
    if key not in _PRICE_CACHE:
        sectors = cat.sector_map_for(tickers)
        _PRICE_CACHE[key] = load_prices(
            tickers, start=start, sectors=sectors, force_synthetic=force_synthetic
        )
    return _PRICE_CACHE[key]


@app.route("/api/optimize", methods=["POST"])
def api_optimize():
    body = request.get_json(force=True) or {}
    tickers = [t.upper() for t in body.get("tickers", [])]
    if len(tickers) < 2:
        return jsonify({"error": "Select at least 2 assets."}), 400

    start = body.get("start", "2021-01-01")
    rf = float(body.get("risk_free_rate", 0.04))
    w_max = float(body.get("max_weight", 0.25))
    cov_method = body.get("cov_method", "ledoit_wolf")
    force_syn = bool(body.get("force_synthetic", False))
    allow_short = bool(body.get("allow_short", False))
    w_min = -abs(float(body.get("min_weight", -0.10))) if allow_short else 0.0

    sector_caps = {k: float(v) for k, v in (body.get("sector_caps") or {}).items()}

    try:
        au = _load_universe(tickers, start, force_syn)
    except Exception as e:  # pragma: no cover
        return jsonify({"error": f"Failed to load data: {e}"}), 500

    mu, cov = au.moments(method=cov_method)
    sector_map = au.sectors

    constraints = Constraints(w_min=w_min, w_max=w_max, sector_caps=sector_caps)

    # ---- Markowitz on historical moments --------------------------------
    mv = MeanVarianceOptimizer(mu, cov, risk_free_rate=rf, sector_map=sector_map)
    gmv = mv.min_variance(constraints)
    tan = mv.max_sharpe(constraints)
    frontier = mv.efficient_frontier(35, constraints)

    payload = {
        "is_synthetic": au.is_synthetic,
        "window": {
            "start": str(au.prices.index[0].date()),
            "end": str(au.prices.index[-1].date()),
            "days": int(len(au.prices)),
        },
        "assets": [
            {
                "ticker": t,
                "name": cat.CATALOG.get(t, (t,))[0] if t in cat.CATALOG else t,
                "sector": sector_map.get(t, "Unknown"),
                "exp_return": float(mu[t]),
                "volatility": float(np.sqrt(cov.loc[t, t])),
            }
            for t in tickers
        ],
        "frontier": [
            {"return": float(r["return"]), "volatility": float(r["volatility"]),
             "sharpe": float(r["sharpe"])}
            for _, r in frontier.iterrows()
        ],
        "portfolios": {
            "min_variance": _port_dict(gmv),
            "max_sharpe": _port_dict(tan),
        },
        "method_used": cov_method,
    }

    # ---- Black-Litterman (optional) -------------------------------------
    views_in = body.get("views") or []
    if views_in:
        bl_result, err = _run_black_litterman(
            tickers, cov, sector_map, rf, constraints, views_in, body
        )
        if err:
            payload["bl_error"] = err
        else:
            payload["portfolios"]["black_litterman"] = bl_result["portfolio"]
            payload["bl_returns"] = bl_result["returns"]

    return jsonify(payload)


def _run_black_litterman(tickers, cov, sector_map, rf, constraints, views_in, body):
    # Market weights from catalog caps over the selection (fallback: equal).
    caps = np.array([cat.cap_of(t) for t in tickers], dtype=float)
    mkt_w = pd.Series(caps / caps.sum(), index=tickers)

    tau = float(body.get("tau", 0.05))
    mkt_prem = float(body.get("market_premium", 0.05))
    bl = BlackLitterman(cov, mkt_w, risk_free_rate=rf, tau=tau,
                        market_excess_return=mkt_prem)

    views = []
    for v in views_in:
        assets = {a.upper(): float(c) for a, c in (v.get("assets") or {}).items()}
        if not assets:
            continue
        # Guard: every referenced asset must be in the selected universe.
        if any(a not in tickers for a in assets):
            return None, "A view references an asset not in the selected universe."
        views.append(View(assets=assets, q=float(v.get("q", 0.0)),
                          confidence=float(v.get("confidence", 0.5))))
    if not views:
        return None, "No valid views provided."

    mu_bl = bl.expected_returns(views, total=True)
    _, cov_bl = bl.posterior(views)
    mv_bl = MeanVarianceOptimizer(mu_bl, cov_bl, risk_free_rate=rf,
                                  sector_map=sector_map)
    bl_port = mv_bl.max_sharpe(constraints)

    eq = bl.implied_returns + rf
    returns = [
        {"ticker": t, "equilibrium": float(eq[t]), "black_litterman": float(mu_bl[t])}
        for t in tickers
    ]
    return {"portfolio": _port_dict(bl_port), "returns": returns}, None


def _port_dict(res):
    w = res.weights
    return {
        "expected_return": float(res.expected_return),
        "volatility": float(res.volatility),
        "sharpe": float(res.sharpe),
        "success": bool(res.success),
        "weights": [
            {"ticker": t, "weight": float(w[t])}
            for t in w.index if abs(w[t]) > 1e-4
        ],
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=True)
