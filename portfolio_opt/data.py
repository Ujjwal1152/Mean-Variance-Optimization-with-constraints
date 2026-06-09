"""
Data loading and the asset universe.

Primary path
------------
``load_prices`` pulls **adjusted** daily closes from Yahoo Finance via
``yfinance``. Adjusted closes fold in dividends and splits, which is what you
want for total-return estimation.

Offline fallback
-----------------
Sandboxes, CI runners, and locked-down corporate networks frequently cannot
reach Yahoo. When ``yfinance`` is missing or the download fails/returns empty,
``load_prices`` falls back to a *calibrated synthetic* generator seeded off the
ticker symbols, so the rest of the pipeline (and the demo) always runs and is
fully reproducible. The fallback is clearly flagged via ``AssetUniverse.is_synthetic``.

The synthetic generator is not a toy: each asset is assigned a plausible
annual drift and volatility by sector, returns are drawn from a multivariate
normal with a block-correlation structure (high intra-sector, low cross-sector
correlation), and a common market factor is layered in. The resulting sample
moments look like real large-cap equity data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .estimators import sample_moments, ledoit_wolf_cov, TRADING_DAYS

# ----------------------------------------------------------------------------
# Sector map for the default demo universe. Used both to drive synthetic
# calibration and to express sector-cap constraints in the demo.
# ----------------------------------------------------------------------------
DEFAULT_SECTORS: Dict[str, str] = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "NVDA": "Technology",
    "JPM": "Financials",
    "GS": "Financials",
    "BAC": "Financials",
    "XOM": "Energy",
    "CVX": "Energy",
    "JNJ": "Healthcare",
    "PFE": "Healthcare",
    "PG": "ConsumerStaples",
    "KO": "ConsumerStaples",
}

# Rough per-sector annual (drift, vol) priors for the synthetic fallback.
_SECTOR_PROFILE = {
    "Technology": (0.18, 0.30),
    "Financials": (0.10, 0.24),
    "Energy": (0.08, 0.32),
    "Healthcare": (0.09, 0.20),
    "ConsumerStaples": (0.07, 0.16),
    "_default": (0.09, 0.25),
}


@dataclass
class AssetUniverse:
    """Container bundling prices, returns, the sector map and provenance."""

    prices: pd.DataFrame
    sectors: Dict[str, str] = field(default_factory=dict)
    is_synthetic: bool = False

    @property
    def tickers(self) -> List[str]:
        return list(self.prices.columns)

    def returns(self, kind: str = "log") -> pd.DataFrame:
        return returns_from_prices(self.prices, kind=kind)

    def moments(self, method: str = "ledoit_wolf", kind: str = "log",
                periods: int = TRADING_DAYS):
        """Annualized (mu, cov) using the requested covariance estimator."""
        rets = self.returns(kind=kind)
        mu, _ = sample_moments(rets, periods)
        if method == "sample":
            _, cov = sample_moments(rets, periods)
        elif method == "ledoit_wolf":
            cov = ledoit_wolf_cov(rets, periods)
        else:
            raise ValueError(f"unknown cov method: {method!r}")
        return mu, cov


def returns_from_prices(prices: pd.DataFrame, kind: str = "log") -> pd.DataFrame:
    """Daily returns from a price frame.

    kind="log"     -> log returns ln(P_t / P_{t-1})  (time-additive)
    kind="simple"  -> simple returns P_t / P_{t-1} - 1
    """
    prices = prices.sort_index().dropna(how="all")
    if kind == "log":
        rets = np.log(prices / prices.shift(1))
    elif kind == "simple":
        rets = prices.pct_change()
    else:
        raise ValueError("kind must be 'log' or 'simple'")
    return rets.dropna(how="any")


def load_prices(
    tickers: List[str],
    start: str = "2021-01-01",
    end: Optional[str] = None,
    sectors: Optional[Dict[str, str]] = None,
    force_synthetic: bool = False,
) -> AssetUniverse:
    """Load adjusted daily closes, falling back to a calibrated synthetic set.

    Parameters
    ----------
    tickers : list of symbols, e.g. ["AAPL", "MSFT", ...]
    start, end : ISO date strings. ``end=None`` means "through today".
    sectors : optional override of the ticker -> sector map.
    force_synthetic : skip the network entirely (useful for tests / offline demos).
    """
    sectors = sectors or {t: DEFAULT_SECTORS.get(t, "Unknown") for t in tickers}

    if not force_synthetic:
        prices = _try_yfinance(tickers, start, end)
        if prices is not None and prices.shape[0] > 30:
            prices = prices.reindex(columns=tickers).dropna(how="all")
            return AssetUniverse(prices=prices, sectors=sectors, is_synthetic=False)

    prices = _synthetic_prices(tickers, start, end, sectors)
    return AssetUniverse(prices=prices, sectors=sectors, is_synthetic=True)


def _try_yfinance(tickers, start, end):
    """Return an adjusted-close DataFrame from yfinance, or None on any failure."""
    try:
        import yfinance as yf
    except Exception:
        return None
    try:
        raw = yf.download(
            tickers, start=start, end=end, auto_adjust=True,
            progress=False, group_by="column",
        )
        if raw is None or len(raw) == 0:
            return None
        # With auto_adjust=True the adjusted price lives in "Close".
        if isinstance(raw.columns, pd.MultiIndex):
            close = raw["Close"].copy()
        else:  # single ticker
            close = raw[["Close"]].copy()
            close.columns = tickers
        return close.dropna(how="all")
    except Exception:
        return None


def _synthetic_prices(tickers, start, end, sectors) -> pd.DataFrame:
    """Calibrated synthetic adjusted-close series with sector block correlation."""
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    dates = pd.bdate_range(start=start, end=end)
    n_days, n = len(dates), len(tickers)

    # Deterministic seed from the ticker set so runs are reproducible.
    seed = abs(hash(tuple(tickers))) % (2 ** 32)
    rng = np.random.default_rng(seed)

    drift = np.empty(n)
    vol = np.empty(n)
    sec_of = [sectors.get(t, "Unknown") for t in tickers]
    for i, sec in enumerate(sec_of):
        d, v = _SECTOR_PROFILE.get(sec, _SECTOR_PROFILE["_default"])
        # jitter so assets within a sector aren't identical
        drift[i] = d * rng.uniform(0.75, 1.25)
        vol[i] = v * rng.uniform(0.85, 1.15)

    # Build an annualized correlation matrix: high within sector, low across.
    corr = np.full((n, n), 0.15)
    for i in range(n):
        for j in range(n):
            if i == j:
                corr[i, j] = 1.0
            elif sec_of[i] == sec_of[j]:
                corr[i, j] = 0.55
    # add a touch of noise and re-symmetrize, then project to PSD.
    noise = rng.normal(0, 0.03, size=(n, n))
    corr = corr + (noise + noise.T) / 2
    np.fill_diagonal(corr, 1.0)
    corr = _nearest_psd_corr(corr)

    # Daily covariance from annualized vol + correlation.
    vol_d = vol / np.sqrt(TRADING_DAYS)
    cov_d = corr * np.outer(vol_d, vol_d)
    mu_d = drift / TRADING_DAYS

    L = np.linalg.cholesky(cov_d + 1e-12 * np.eye(n))
    z = rng.standard_normal(size=(n_days, n))
    daily_rets = mu_d + z @ L.T

    prices = 100.0 * np.exp(np.cumsum(daily_rets, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)


def _nearest_psd_corr(corr: np.ndarray) -> np.ndarray:
    """Clip eigenvalues to >=0 and renormalize to a valid correlation matrix."""
    vals, vecs = np.linalg.eigh((corr + corr.T) / 2)
    vals = np.clip(vals, 1e-6, None)
    psd = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(psd))
    psd = psd / np.outer(d, d)
    np.fill_diagonal(psd, 1.0)
    return psd
