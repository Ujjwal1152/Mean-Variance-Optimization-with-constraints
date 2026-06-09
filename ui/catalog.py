"""
Curated ticker catalog + thematic baskets for the universe-builder UI.

The goal is *discovery*: a user who doesn't know tickers can browse by sector,
click a ready-made theme, or search by company name. ``cap`` is a rough market
capitalization in USD billions, used only as a sensible default for
Black-Litterman market weights (replace with live free-float caps in production).

This is intentionally a static, offline-safe list of well-known, liquid US
large-caps. The /api/search endpoint can extend beyond it via a live lookup.
"""

from __future__ import annotations

# ticker: (Company name, GICS-style sector, approx market cap $B)
CATALOG = {
    # --- Technology -------------------------------------------------------
    "AAPL":  ("Apple",                  "Technology", 3300),
    "MSFT":  ("Microsoft",              "Technology", 3100),
    "NVDA":  ("NVIDIA",                 "Technology", 2900),
    "GOOGL": ("Alphabet (Google)",      "Technology", 2100),
    "AMZN":  ("Amazon",                 "Technology", 1900),
    "META":  ("Meta Platforms",         "Technology", 1300),
    "AVGO":  ("Broadcom",               "Technology", 700),
    "ORCL":  ("Oracle",                 "Technology", 380),
    "CRM":   ("Salesforce",             "Technology", 270),
    "ADBE":  ("Adobe",                  "Technology", 230),
    "AMD":   ("Advanced Micro Devices", "Technology", 260),
    "INTC":  ("Intel",                  "Technology", 130),
    "QCOM":  ("Qualcomm",               "Technology", 190),
    "TXN":   ("Texas Instruments",      "Technology", 170),
    "MU":    ("Micron Technology",      "Technology", 120),
    "CSCO":  ("Cisco Systems",          "Technology", 200),
    "IBM":   ("IBM",                    "Technology", 160),
    "NOW":   ("ServiceNow",             "Technology", 160),
    "ACN":   ("Accenture",              "Technology", 200),

    # --- Communication ----------------------------------------------------
    "NFLX":  ("Netflix",                "Communication", 280),
    "DIS":   ("Walt Disney",            "Communication", 190),
    "VZ":    ("Verizon",                "Communication", 170),
    "T":     ("AT&T",                   "Communication", 130),
    "CMCSA": ("Comcast",                "Communication", 160),

    # --- Financials -------------------------------------------------------
    "JPM":   ("JPMorgan Chase",         "Financials", 600),
    "BAC":   ("Bank of America",        "Financials", 300),
    "WFC":   ("Wells Fargo",            "Financials", 230),
    "GS":    ("Goldman Sachs",          "Financials", 160),
    "MS":    ("Morgan Stanley",         "Financials", 160),
    "C":     ("Citigroup",              "Financials", 130),
    "BLK":   ("BlackRock",              "Financials", 150),
    "SCHW":  ("Charles Schwab",         "Financials", 130),
    "AXP":   ("American Express",       "Financials", 190),
    "V":     ("Visa",                   "Financials", 560),
    "MA":    ("Mastercard",             "Financials", 430),
    "BRK-B": ("Berkshire Hathaway",     "Financials", 950),

    # --- Healthcare -------------------------------------------------------
    "UNH":   ("UnitedHealth Group",     "Healthcare", 470),
    "LLY":   ("Eli Lilly",              "Healthcare", 780),
    "JNJ":   ("Johnson & Johnson",      "Healthcare", 360),
    "MRK":   ("Merck",                  "Healthcare", 320),
    "ABBV":  ("AbbVie",                 "Healthcare", 310),
    "PFE":   ("Pfizer",                 "Healthcare", 160),
    "TMO":   ("Thermo Fisher",          "Healthcare", 210),
    "ABT":   ("Abbott Laboratories",    "Healthcare", 200),
    "DHR":   ("Danaher",                "Healthcare", 190),
    "BMY":   ("Bristol-Myers Squibb",   "Healthcare", 100),
    "AMGN":  ("Amgen",                  "Healthcare", 150),

    # --- Consumer Discretionary ------------------------------------------
    "TSLA":  ("Tesla",                  "ConsumerDiscretionary", 800),
    "HD":    ("Home Depot",             "ConsumerDiscretionary", 350),
    "MCD":   ("McDonald's",             "ConsumerDiscretionary", 210),
    "NKE":   ("Nike",                   "ConsumerDiscretionary", 110),
    "SBUX":  ("Starbucks",              "ConsumerDiscretionary", 100),
    "LOW":   ("Lowe's",                 "ConsumerDiscretionary", 140),
    "BKNG":  ("Booking Holdings",       "ConsumerDiscretionary", 130),
    "TGT":   ("Target",                 "ConsumerDiscretionary", 70),

    # --- Consumer Staples -------------------------------------------------
    "PG":    ("Procter & Gamble",       "ConsumerStaples", 390),
    "KO":    ("Coca-Cola",              "ConsumerStaples", 270),
    "PEP":   ("PepsiCo",                "ConsumerStaples", 230),
    "COST":  ("Costco Wholesale",       "ConsumerStaples", 380),
    "WMT":   ("Walmart",                "ConsumerStaples", 540),
    "MDLZ":  ("Mondelez",               "ConsumerStaples", 90),
    "CL":    ("Colgate-Palmolive",      "ConsumerStaples", 80),

    # --- Energy -----------------------------------------------------------
    "XOM":   ("Exxon Mobil",            "Energy", 470),
    "CVX":   ("Chevron",                "Energy", 280),
    "COP":   ("ConocoPhillips",         "Energy", 130),
    "SLB":   ("Schlumberger",           "Energy", 60),
    "EOG":   ("EOG Resources",          "Energy", 70),

    # --- Industrials ------------------------------------------------------
    "CAT":   ("Caterpillar",            "Industrials", 170),
    "BA":    ("Boeing",                 "Industrials", 110),
    "HON":   ("Honeywell",              "Industrials", 140),
    "UPS":   ("United Parcel Service",  "Industrials", 110),
    "GE":    ("GE Aerospace",           "Industrials", 180),
    "RTX":   ("RTX (Raytheon)",         "Industrials", 150),
    "LMT":   ("Lockheed Martin",        "Industrials", 110),
    "DE":    ("Deere & Co",             "Industrials", 110),

    # --- Utilities --------------------------------------------------------
    "NEE":   ("NextEra Energy",         "Utilities", 150),
    "DUK":   ("Duke Energy",            "Utilities", 80),
    "SO":    ("Southern Company",       "Utilities", 90),
    "D":     ("Dominion Energy",        "Utilities", 45),

    # --- Real Estate ------------------------------------------------------
    "AMT":   ("American Tower",         "RealEstate", 90),
    "PLD":   ("Prologis",               "RealEstate", 110),
    "SPG":   ("Simon Property Group",   "RealEstate", 55),

    # --- Materials --------------------------------------------------------
    "LIN":   ("Linde",                  "Materials", 220),
    "SHW":   ("Sherwin-Williams",       "Materials", 90),
    "FCX":   ("Freeport-McMoRan",       "Materials", 65),
}

# Friendly, descriptive sector order for the UI.
SECTOR_ORDER = [
    "Technology", "Communication", "Financials", "Healthcare",
    "ConsumerDiscretionary", "ConsumerStaples", "Energy", "Industrials",
    "Utilities", "RealEstate", "Materials",
]

SECTOR_LABELS = {
    "Technology": "Technology",
    "Communication": "Communication",
    "Financials": "Financials",
    "Healthcare": "Healthcare",
    "ConsumerDiscretionary": "Consumer Discretionary",
    "ConsumerStaples": "Consumer Staples",
    "Energy": "Energy",
    "Industrials": "Industrials",
    "Utilities": "Utilities",
    "RealEstate": "Real Estate",
    "Materials": "Materials",
}

# One-click thematic baskets. Each: label, blurb, ticker list.
THEMES = {
    "balanced_core": {
        "label": "Balanced Core",
        "blurb": "Diversified across every major sector — a sensible all-weather starting universe.",
        "tickers": ["AAPL", "MSFT", "JPM", "V", "UNH", "JNJ", "PG", "KO",
                    "XOM", "HON", "NEE", "LIN"],
    },
    "mega_tech": {
        "label": "Mega-cap Tech",
        "blurb": "The largest, most liquid technology and platform names.",
        "tickers": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "AVGO"],
    },
    "dividend_defensive": {
        "label": "Dividend Defensives",
        "blurb": "Lower-volatility staples, healthcare and utilities for income and ballast.",
        "tickers": ["JNJ", "PG", "KO", "PEP", "MRK", "VZ", "MCD", "DUK", "SO"],
    },
    "financials": {
        "label": "Financials & Payments",
        "blurb": "Money-center banks, brokers and payment networks.",
        "tickers": ["JPM", "BAC", "WFC", "GS", "MS", "V", "MA", "AXP", "BLK"],
    },
    "semiconductors": {
        "label": "Semiconductors",
        "blurb": "The chip complex — a high-beta, highly correlated growth sleeve.",
        "tickers": ["NVDA", "AVGO", "AMD", "QCOM", "TXN", "MU", "INTC"],
    },
    "healthcare": {
        "label": "Healthcare & Pharma",
        "blurb": "Diversified pharma, managed care and life-science tools.",
        "tickers": ["UNH", "LLY", "JNJ", "MRK", "ABBV", "PFE", "TMO", "ABT"],
    },
    "energy_materials": {
        "label": "Energy & Materials",
        "blurb": "Real-asset, inflation-sensitive exposure.",
        "tickers": ["XOM", "CVX", "COP", "SLB", "LIN", "FCX"],
    },
    "dividend_aristocrat_lite": {
        "label": "Low-Volatility Income",
        "blurb": "Staples and utilities tilted toward stability over growth.",
        "tickers": ["PG", "KO", "PEP", "CL", "DUK", "SO", "D", "NEE"],
    },
}


def catalog_records():
    """List of dicts for the front-end."""
    out = []
    for tkr, (name, sector, cap) in CATALOG.items():
        out.append({
            "ticker": tkr, "name": name, "sector": sector,
            "sector_label": SECTOR_LABELS.get(sector, sector), "cap": cap,
        })
    out.sort(key=lambda r: (-r["cap"], r["ticker"]))
    return out


def sector_of(ticker: str) -> str:
    rec = CATALOG.get(ticker.upper())
    return rec[1] if rec else "Unknown"


def cap_of(ticker: str) -> float:
    rec = CATALOG.get(ticker.upper())
    return float(rec[2]) if rec else 50.0


def sector_map_for(tickers):
    return {t: sector_of(t) for t in tickers}
