"""Where the data comes from: finding a security, describing it, and pulling its price history
and the history of the markets that drive it.

Sources, tried in this order for prices:
    1. Tiingo            adjusted daily bars back to the listing date (needs TIINGO_API_KEY)
    2. Yahoo Finance     through the yfinance package (no key; often blocked on cloud servers)
    3. Stooq             a free CSV download (no key)
    4. data_cache/       the last copy saved on disk, if nothing live can be reached
Levels such as Treasury yields and the VIX come from FRED (needs FRED_API_KEY).

Every download is saved to data_cache/ so a study can be re-run, offline, on the same numbers.
"""

import io
import json
import logging
import os
import re
import time
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

CACHE = Path(__file__).parent / "data_cache"
logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # its download errors are handled below


def offline() -> bool:
    """STRATEGY_LAB_OFFLINE=1 skips every download and uses data_cache/ only: an exact re-run."""
    return os.environ.get("STRATEGY_LAB_OFFLINE", "") == "1"
TIINGO = "https://api.tiingo.com"
COLUMNS = ["open", "high", "low", "close", "volume"]


def _get(url: str, params: dict | None = None, timeout: int = 40) -> httpx.Response:
    last = None
    for attempt in range(3):
        try:
            response = httpx.get(url, params=params, timeout=timeout, follow_redirects=True, headers={"User-Agent": "strategy-lab/0.1"})
            if response.status_code in (429, 500, 502, 503):
                raise httpx.HTTPStatusError(f"HTTP {response.status_code}", request=response.request, response=response)
            response.raise_for_status()
            return response
        except Exception as e:
            last = e
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code in (400, 401, 403, 404):
                break
            time.sleep(0.6 * (attempt + 1))
    raise ConnectionError(f"{url.split('?')[0]}: {type(last).__name__}: {str(last)[:160]}")


# ----------------------------------------------------------------------------------------------
# Finding and describing a security
# ----------------------------------------------------------------------------------------------


def resolve(query: str, search: bool = False) -> dict:
    """Turn what the user typed into a ticker. 'HYG', 'hyg' and 'HYG: iShares High-Yield Corporate
    Bond' all resolve to HYG; a name such as 'iShares high yield' is searched on Tiingo."""
    text = query.strip()
    head = re.split(r"[:\s,(]", text, maxsplit=1)[0]
    looks_like_ticker = re.fullmatch(r"[A-Za-z][A-Za-z0-9.\-]{0,6}", head) is not None
    if not search and looks_like_ticker and (head.isupper() or (len(text.split()) == 1 and len(head) <= 5)):
        return {"ticker": head.upper().replace(".", "-"), "matched_by": "ticker"}
    if os.environ.get("TIINGO_API_KEY") and not offline():
        try:
            hits = _get(f"{TIINGO}/tiingo/utilities/search", {"query": text, "token": os.environ["TIINGO_API_KEY"]}).json()
            active = [h for h in hits if h.get("isActive", True) and h.get("ticker")]
            # Prefer plain US-listed stocks and funds ('BAC') over preferred shares, foreign listings
            # and odd share classes ('BOAPL'); keep Tiingo's order otherwise.
            def rank(h):
                return (h.get("countryCode", "us").lower() not in ("us", ""), h.get("assetType", "Stock") not in ("Stock", "ETF", "Mutual Fund"), not re.fullmatch(r"[A-Za-z]{1,5}", h["ticker"]))
            active.sort(key=rank)
            if active:
                best = active[0]
                return {"ticker": best["ticker"].upper(), "matched_by": "name search", "name": best.get("name", ""),
                        "candidates": [(h["ticker"].upper(), h.get("name", "")) for h in active[:6]]}
        except ConnectionError:
            pass
    if not search and looks_like_ticker and len(text.split()) == 1:
        return {"ticker": head.upper(), "matched_by": "ticker (name search unavailable)"}
    raise ValueError(f"Could not find a ticker for '{query}'. Type the ticker symbol itself, for example HYG or SPY.")


ASSET_CLASSES = {
    "high-yield credit": (r"high.yield|junk|below investment grade|sub-investment", ["IEF", "LQD", "SPY", "fred:VIXCLS", "fred:DGS10"]),
    "investment-grade credit": (r"investment.grade|corporate bond", ["IEF", "HYG", "SPY", "fred:VIXCLS", "fred:DGS10"]),
    "government bonds": (r"treasur|government bond|aggregate bond|municipal", ["SPY", "LQD", "fred:DGS2", "fred:VIXCLS"]),
    "commodity": (r"\bgold\b|silver|commodit|crude|\boil\b|natural gas", ["UUP", "SPY", "IEF", "fred:DGS10"]),
    "crypto": (r"bitcoin|ethereum|crypto", ["SPY", "QQQ", "fred:VIXCLS"]),
    "equity fund": (r"s&p 500|nasdaq|russell|equity|stocks|index fund|\betf\b|fund seeks", ["IEF", "HYG", "fred:VIXCLS", "fred:DGS10"]),
}
STOCK_DRIVERS = ["SPY", "QQQ", "IEF", "fred:VIXCLS"]


def classify(name: str, description: str) -> str:
    """A rough asset class from the security's name and description. The Lead agent can overrule it."""
    text = f"{name} {description}".lower()
    for asset_class, (pattern, _) in ASSET_CLASSES.items():
        if re.search(pattern, text):
            return asset_class
    return "single stock"


def default_drivers(asset_class: str, ticker: str) -> list[str]:
    drivers = ASSET_CLASSES.get(asset_class, (None, STOCK_DRIVERS))[1]
    return [d for d in drivers if d != ticker]


def security_profile(ticker: str) -> dict:
    """What the security is: name, description, exchange, first and last day of price history."""
    profile = {"ticker": ticker, "name": ticker, "description": "", "source": "none: no metadata source reachable"}
    if os.environ.get("TIINGO_API_KEY") and not offline():
        try:
            meta = _get(f"{TIINGO}/tiingo/daily/{ticker}", {"token": os.environ["TIINGO_API_KEY"]}).json()
            profile.update(
                name=(meta.get("name") or ticker).strip(),
                description=(meta.get("description") or "").strip(),
                exchange=meta.get("exchangeCode", ""),
                listed_from=meta.get("startDate", ""),
                source=f"Tiingo metadata, {TIINGO}/tiingo/daily/{ticker}",
            )
        except ConnectionError:
            pass
    saved = CACHE / "profiles.json"
    known = json.loads(saved.read_text()) if saved.exists() else {}
    if profile["source"].startswith("none") and ticker in known:
        profile = known[ticker]  # offline: the description saved by an earlier run
    elif not profile["source"].startswith("none"):
        known[ticker] = profile
        CACHE.mkdir(exist_ok=True)
        saved.write_text(json.dumps(known, indent=1))
    profile["asset_class"] = classify(profile["name"], profile["description"])
    return profile


# ----------------------------------------------------------------------------------------------
# Prices
# ----------------------------------------------------------------------------------------------


def _from_tiingo(ticker: str, start: str) -> pd.DataFrame:
    rows = _get(f"{TIINGO}/tiingo/daily/{ticker}/prices", {"startDate": start, "token": os.environ["TIINGO_API_KEY"]}).json()
    if not rows:
        raise ConnectionError(f"Tiingo has no prices for {ticker}")
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"].str[:10])
    frame = frame.rename(columns={"adjOpen": "open", "adjHigh": "high", "adjLow": "low", "adjClose": "close", "adjVolume": "volume"})
    return frame.set_index("date")[COLUMNS]


def _from_yahoo(ticker: str, start: str) -> pd.DataFrame:
    import yfinance

    frame = yfinance.download(ticker, start=start, auto_adjust=True, progress=False)
    if frame is None or frame.empty:
        raise ConnectionError(f"Yahoo Finance returned no prices for {ticker}")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame.columns = [str(c).lower() for c in frame.columns]
    frame.index = pd.to_datetime(frame.index).tz_localize(None)
    frame.index.name = "date"
    return frame[COLUMNS]


def _from_stooq(ticker: str, start: str) -> pd.DataFrame:
    text = _get("https://stooq.com/q/d/l/", {"s": f"{ticker.lower()}.us", "i": "d"}).text
    if not text.startswith("Date,"):
        raise ConnectionError(f"Stooq returned no price table for {ticker}")
    frame = pd.read_csv(io.StringIO(text), parse_dates=["Date"]).rename(columns=str.lower).set_index("date")
    return frame.loc[start:, COLUMNS]


def fetch_prices(ticker: str, start: str = "2000-01-01", refresh: bool = False) -> tuple[pd.DataFrame, str]:
    """Daily adjusted prices for one ticker, and where they came from."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{ticker}.csv"
    stamps_path = CACHE / "sources.json"
    stamps = json.loads(stamps_path.read_text()) if stamps_path.exists() else {}
    today = date.today().isoformat()
    if path.exists() and not refresh and stamps.get(ticker, {}).get("fetched") == today:
        return _clean(pd.read_csv(path, parse_dates=["date"]).set_index("date")).loc[start:], stamps[ticker]["source"] + " (cached today)"

    sources = []
    if os.environ.get("TIINGO_API_KEY"):
        sources.append(("Tiingo", _from_tiingo))
    sources += [("Yahoo Finance", _from_yahoo), ("Stooq", _from_stooq)]
    if offline():
        sources = []
    problems = []
    for name, fetch in sources:
        try:
            frame = _clean(fetch(ticker, start))
            if len(frame) < 30:
                raise ConnectionError(f"only {len(frame)} rows")
            frame.to_csv(path)
            stamps[ticker] = {"source": name, "fetched": today, "rows": len(frame)}
            stamps_path.write_text(json.dumps(stamps, indent=1))
            return frame, name
        except Exception as e:
            problems.append(f"{name}: {str(e)[:120]}")
    if path.exists():  # nothing live worked: fall back on the saved copy
        frame = _clean(pd.read_csv(path, parse_dates=["date"]).set_index("date")).loc[start:]
        saved = stamps.get(ticker, {})
        return frame, f"{saved.get('source', 'a saved file')} (saved copy in data_cache/, ends {frame.index[-1].date()})"
    raise ValueError(
        f"No price history found for '{ticker}'. Tried: {'; '.join(problems)}. Check the ticker, set TIINGO_API_KEY in .env, "
        f"or save a CSV with columns date,open,high,low,close,volume as data_cache/{ticker}.csv."
    )


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per trading day, oldest first, no missing or non-positive closes."""
    frame = frame.copy()
    frame.columns = [str(c).lower() for c in frame.columns]
    for column in COLUMNS:
        if column not in frame:
            frame[column] = np.nan
    frame = frame[COLUMNS].apply(pd.to_numeric, errors="coerce")
    frame = frame[frame["close"].notna() & (frame["close"] > 0)]
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    for column in ("open", "high", "low"):
        frame[column] = frame[column].fillna(frame["close"])
    frame.index.name = "date"
    return frame


# ----------------------------------------------------------------------------------------------
# FRED levels, drivers and the cash rate
# ----------------------------------------------------------------------------------------------


def fetch_fred(series_id: str, start: str = "2000-01-01") -> tuple[pd.Series, str]:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"fred_{series_id}.csv"
    if os.environ.get("FRED_API_KEY") and not offline():
        try:
            params = {"series_id": series_id, "api_key": os.environ["FRED_API_KEY"], "file_type": "json", "observation_start": start}
            rows = _get("https://api.stlouisfed.org/fred/series/observations", params).json().get("observations", [])
            values = {pd.Timestamp(r["date"]): float(r["value"]) for r in rows if r["value"] not in (".", "")}
            if values:
                series = pd.Series(values, name=series_id).sort_index()
                series.rename_axis("date").to_csv(path)
                return series, "FRED"
        except ConnectionError:
            pass
    if path.exists():
        series = pd.read_csv(path, parse_dates=["date"]).set_index("date").iloc[:, 0]
        return series, "FRED (saved copy in data_cache/)"
    raise ValueError(f"FRED series '{series_id}' could not be loaded. Set FRED_API_KEY in .env, or check the series id on fred.stlouisfed.org.")


def load_driver(name: str, index: pd.DatetimeIndex, start: str = "2000-01-01") -> tuple[pd.Series, str]:
    """One driver, lined up on the security's trading days.

    'IEF' is an ETF: its adjusted close. 'fred:DGS10' is a FRED level. FRED publishes a day late,
    so a level is shifted one day: the value used on day t is the one for day t-1.
    A day with no new value keeps the last known one (never a later one).
    """
    if name.startswith("fred:"):
        series, source = fetch_fred(name.split(":", 1)[1], start)
        aligned = series.reindex(index.union(series.index)).ffill().reindex(index).shift(1)
    else:
        frame, source = fetch_prices(name.upper(), start)
        series = frame["close"]
        aligned = series.reindex(index.union(series.index)).ffill().reindex(index)
    return aligned.rename(name), source


def cash_rate(index: pd.DatetimeIndex) -> tuple[pd.Series | None, str]:
    """What idle cash earns each day: the 3-month Treasury yield, known the day before, over 252."""
    try:
        series, source = fetch_fred("DGS3MO", "1990-01-01")
    except ValueError:
        return None, "none available: cash earns 0%"
    aligned = series.reindex(index.union(series.index)).ffill().reindex(index).shift(1).fillna(0.0)
    return (aligned / 100 / 252).rename("cash"), f"3-month Treasury yield (DGS3MO), {source}"
