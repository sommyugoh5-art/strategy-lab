"""The back-testing engine: turns a daily position into returns and measures them.

One rule makes every back-test here honest: a position decided with the close of day t earns the
return of day t+1, never the return of day t. `strategy_returns` enforces it with `shift`, and
`lookahead_audit` checks each strategy for it by re-running the strategy on shortened history.

This file has no model and no network in it. The same functions produce the numbers in the app,
in the reports and in every strategy's stand-alone script, so they always agree.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd

TRADING_DAYS = 252  # trading days in a year, for annualising


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------


def load_prices(path) -> pd.DataFrame:
    """Read a price file: a `date` column and `close`, plus `open`, `high`, `low`, `volume` when
    the source has them. Prices are adjusted for dividends and splits, so a ratio of two closes is
    a total return."""
    data = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    data.columns = [c.lower() for c in data.columns]
    if "close" not in data:
        raise ValueError(f"{path} has no 'close' column. Columns found: {list(data.columns)}.")
    data = data[data["close"].notna() & (data["close"] > 0)]
    # A close-only file still works: the price-bar features then carry no extra information.
    for column in ("open", "high", "low"):
        if column not in data:
            data[column] = data["close"]
        data[column] = data[column].fillna(data["close"])
    if "volume" not in data:
        data["volume"] = np.nan
    return data[["open", "high", "low", "close", "volume"]].astype(float)


def has_price_bars(data: pd.DataFrame) -> bool:
    """True when open, high and low are real, not copies of the close."""
    return bool(((data["high"] - data["low"]).abs() > 1e-12).mean() > 0.5)


def split_periods(index: pd.DatetimeIndex, train: float = 0.6, validation: float = 0.2) -> dict:
    """Cut history into three periods, in time order.

    train        where rules are tuned and models learn
    validation   where strategies are ranked and one is picked
    test         touched once, at the end: the out-of-sample result
    """
    n = len(index)
    if n < 750:
        raise ValueError(f"Only {n} trading days of history: at least 750 (about 3 years) are needed to split into train, validation and test.")
    a, b = int(n * train), int(n * (train + validation))
    as_text = lambda i: index[i].strftime("%Y-%m-%d")  # noqa: E731
    return {
        "train": [as_text(0), as_text(a - 1)],
        "validation": [as_text(a), as_text(b - 1)],
        "test": [as_text(b), as_text(n - 1)],
    }


# ----------------------------------------------------------------------------------------------
# From positions to returns
# ----------------------------------------------------------------------------------------------


def strategy_returns(
    close: pd.Series, position: pd.Series, cost_bps: float = 2.0, cash_rate: pd.Series | None = None, delay: int = 1
) -> pd.DataFrame:
    """Daily returns of holding `position` (a number from 0 to 1: the share of capital invested).

    position[t] is decided with data up to the close of day t and is traded at that close, so it
    earns the asset's return on day t+1. `delay=2` trades one day later: a robustness check.
    Capital that is not invested earns `cash_rate`. Each change in position pays `cost_bps`
    hundredths of a percent of the amount traded.
    """
    asset = close.pct_change(fill_method=None).fillna(0.0)
    held = position.reindex(close.index).fillna(0.0).clip(0.0, 1.0).shift(delay).fillna(0.0)
    traded = held.diff().abs()
    traded.iloc[0] = abs(held.iloc[0])
    cost = traded * cost_bps / 10_000
    cash = cash_rate.reindex(close.index).fillna(0.0) if cash_rate is not None else pd.Series(0.0, index=close.index)
    strategy = held * asset + (1 - held) * cash - cost
    return pd.DataFrame({"asset": asset, "held": held, "traded": traded, "cost": cost, "cash": cash, "strategy": strategy})


def metrics(returns: pd.Series, cash: pd.Series | None = None, held: pd.Series | None = None, traded: pd.Series | None = None) -> dict:
    """The statistics of one stream of daily returns.

    mean_daily, std_daily         the expected daily return and its standard deviation
    mean_annual, std_annual       the same, annualised: mean x 252 and std x sqrt(252)
    cagr                          the compound growth rate actually earned per year
    cumulative_return             growth of 1 unit over the whole period, minus 1
    sharpe                        annualised mean return above cash, divided by annualised std
    max_drawdown                  the worst fall from a peak, as a negative number
    """
    r = returns.dropna()
    n = len(r)
    if n < 2:
        raise ValueError("Need at least two days of returns to compute statistics.")
    mean, std = float(r.mean()), float(r.std(ddof=1))
    excess = r - cash.reindex(r.index).fillna(0.0) if cash is not None else r
    excess_std = float(excess.std(ddof=1))
    equity = np.concatenate([[1.0], (1 + r).cumprod().to_numpy()])  # starts at 1, so day one can be a drawdown
    drawdown = equity / np.maximum.accumulate(equity) - 1
    trough = int(drawdown.argmin())
    downside = float(np.sqrt((np.minimum(excess, 0) ** 2).mean()))
    years = n / TRADING_DAYS
    result = {
        "days": n,
        "start": r.index[0].strftime("%Y-%m-%d"),
        "end": r.index[-1].strftime("%Y-%m-%d"),
        "mean_daily": mean,
        "std_daily": std,
        "mean_annual": mean * TRADING_DAYS,
        "std_annual": std * np.sqrt(TRADING_DAYS),
        "cagr": float(equity[-1] ** (1 / years) - 1),
        "cumulative_return": float(equity[-1] - 1),
        "sharpe": float(excess.mean() / excess_std * np.sqrt(TRADING_DAYS)) if excess_std > 1e-12 else 0.0,
        "sortino": float(excess.mean() / downside * np.sqrt(TRADING_DAYS)) if downside > 1e-12 else 0.0,
        "max_drawdown": float(drawdown.min()),
        "max_drawdown_date": r.index[max(trough - 1, 0)].strftime("%Y-%m-%d"),
        "best_day": float(r.max()),
        "worst_day": float(r.min()),
        "positive_days": float((r > 0).mean()),
    }
    if held is not None:
        h = held.reindex(r.index)
        result["exposure"] = float(h.mean())  # average share of capital invested
    if traded is not None:
        t = traded.reindex(r.index)
        result["trades"] = int((t > 1e-6).sum())
        result["turnover_annual"] = float(t.sum() / years)  # 1.0 means the whole portfolio traded once a year
    return result


def evaluate(data: pd.DataFrame, position: pd.Series, study: dict, cash_rate: pd.Series | None = None, delay: int = 1, cost_bps: float | None = None) -> dict:
    """Back-test one position series, and report statistics for each period of the study."""
    cost = study["cost_bps"] if cost_bps is None else cost_bps
    daily = strategy_returns(data["close"], position, cost, cash_rate, delay)
    periods = {}
    for name, (start, end) in {**study["periods"], "full": [study["periods"]["train"][0], study["periods"]["test"][1]]}.items():
        part = daily.loc[start:end]
        periods[name] = metrics(part["strategy"], part["cash"], part["held"], part["traded"])
    return {"periods": periods, "daily": daily}


# ----------------------------------------------------------------------------------------------
# Is the difference from buy-and-hold real, or luck?
# ----------------------------------------------------------------------------------------------


def _sharpe_rows(x: np.ndarray) -> np.ndarray:
    std = x.std(axis=1, ddof=1)
    return np.where(std > 1e-12, x.mean(axis=1) / np.where(std > 1e-12, std, 1) * np.sqrt(TRADING_DAYS), 0.0)


def compare_to_benchmark(strategy: pd.Series, benchmark: pd.Series, cash: pd.Series | None = None, resamples: int = 2000, block: int = 21, seed: int = 0) -> dict:
    """Compare a strategy with buy-and-hold over the same days.

    The bootstrap redraws the period many times in blocks of 21 days (blocks keep the day-to-day
    dependence of returns) and asks how often the strategy's Sharpe ratio fails to beat the
    benchmark's. That share is the p-value: small means the edge is unlikely to be luck.
    """
    s, b = strategy.to_numpy(), benchmark.reindex(strategy.index).to_numpy()
    c = cash.reindex(strategy.index).fillna(0.0).to_numpy() if cash is not None else np.zeros(len(s))
    n = len(s)
    difference = s - b
    t_stat = float(difference.mean() / (difference.std(ddof=1) / np.sqrt(n))) if difference.std(ddof=1) > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(resamples, blocks))
    index = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(resamples, -1)[:, :n]
    sharpe_gap = _sharpe_rows(s[index] - c[index]) - _sharpe_rows(b[index] - c[index])
    excess_annual = difference[index].mean(axis=1) * TRADING_DAYS
    return {
        "excess_return_annual": float(difference.mean() * TRADING_DAYS),
        "excess_return_annual_ci90": [float(np.quantile(excess_annual, 0.05)), float(np.quantile(excess_annual, 0.95))],
        "tracking_error_annual": float(difference.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "t_stat_excess_return": t_stat,
        "sharpe_gap": float(_sharpe_rows((s - c)[None, :])[0] - _sharpe_rows((b - c)[None, :])[0]),
        "sharpe_gap_ci90": [float(np.quantile(sharpe_gap, 0.05)), float(np.quantile(sharpe_gap, 0.95))],
        "p_value_sharpe_not_better": float((sharpe_gap <= 0).mean()),
        "correlation": float(np.corrcoef(s, b)[0, 1]) if s.std() > 1e-12 and b.std() > 1e-12 else 0.0,
    }


def luck_hurdle(trials: int, years: float) -> float:
    """The Sharpe ratio the best of `trials` worthless strategies would show by luck alone over
    `years` years (Bailey and Lopez de Prado's expected maximum). A winner picked from many tries
    has to clear this before its Sharpe ratio means anything."""
    if trials < 2 or years <= 0:
        return 0.0
    normal, euler = NormalDist(), 0.5772156649
    expected_max = (1 - euler) * normal.inv_cdf(1 - 1 / trials) + euler * normal.inv_cdf(1 - 1 / (trials * np.e))
    return float(expected_max / np.sqrt(years))


# ----------------------------------------------------------------------------------------------
# Look-ahead audit
# ----------------------------------------------------------------------------------------------


def lookahead_audit(compute, data: pd.DataFrame, drivers: pd.DataFrame | None, cuts=(0.55, 0.8, 0.95)) -> dict:
    """Prove a strategy cannot see the future.

    Run it on the full history, then again on history cut short at several dates. If any position
    before a cut differs between the two runs, the strategy used data from after that day.
    """
    full = compute(data, drivers)
    worst, checked = 0.0, []
    for cut in cuts:
        k = int(len(data) * cut)
        short = compute(data.iloc[:k], drivers.iloc[:k] if drivers is not None else None)
        gap = float((short - full.iloc[:k]).abs().max())
        worst = max(worst, gap)
        checked.append(data.index[k - 1].strftime("%Y-%m-%d"))
    return {"passed": bool(worst < 1e-9), "largest_difference": worst, "cut_dates": checked}
