"""The strategy library: every family of trading strategy the lab can test.

A strategy is a function from price history to a daily position between 0 (all cash) and 1 (fully
invested). The position for day t may use data up to the close of day t and nothing later; the
engine in backtest.py then applies it to the next day's return.

Three kinds of family:
    rules              fixed formulas on prices (moving averages, momentum, breakouts, ...)
    cross-asset rules  formulas that read a related market (a "driver") as well
    learned models     logistic regression, gradient boosting and a neural network, re-fitted
                       through time on past data only ("walk-forward")
"""

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Family:
    name: str
    title: str
    kind: str  # 'rule', 'cross-asset rule', 'statistical model', 'machine learning', 'neural network'
    idea: str  # what it does, in plain words
    formula: str  # the rule in LaTeX
    limits: list[str]  # known weaknesses of this kind of strategy
    compute: callable  # (data, drivers, **params) -> position series
    grid: callable  # (drivers) -> list of parameter sets to try
    selects_on: str = "train"  # the period used to choose among the parameter sets
    needs_drivers: bool = False
    params_help: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------
# Building blocks. Each one is causal: the value at day t uses data up to day t only.
# ----------------------------------------------------------------------------------------------


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, window: int) -> pd.Series:
    """Wilder's relative strength index: 0 to 100, low after falls, high after rises."""
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def daily_returns(close: pd.Series) -> pd.Series:
    return close.pct_change(fill_method=None)


def realized_vol(close: pd.Series, window: int) -> pd.Series:
    return daily_returns(close).rolling(window, min_periods=window).std() * np.sqrt(252)


def hold_between(enter: pd.Series, leave: pd.Series) -> pd.Series:
    """1 from each day `enter` is true until the next day `leave` is true, else 0."""
    state = pd.Series(np.nan, index=enter.index)
    state[enter.fillna(False)] = 1.0
    state[leave.fillna(False)] = 0.0
    return state.ffill().fillna(0.0)


def as_position(condition: pd.Series) -> pd.Series:
    """True/False to 1/0. A day whose inputs are not yet available (warm-up) is 0."""
    return condition.fillna(False).astype(float)


def price_drivers(drivers: pd.DataFrame | None) -> list[str]:
    """Drivers that are prices (ETFs), as opposed to levels such as a yield or the VIX."""
    return [c for c in drivers.columns if not c.startswith("fred:")] if drivers is not None else []


def _driver(drivers: pd.DataFrame | None, name: str) -> pd.Series:
    if drivers is None or name not in drivers:
        have = list(drivers.columns) if drivers is not None else []
        raise ValueError(f"Driver '{name}' is not loaded. Drivers available: {have or 'none'}.")
    return drivers[name]


# ----------------------------------------------------------------------------------------------
# Rules on the security's own prices
# ----------------------------------------------------------------------------------------------


def buy_and_hold(data, drivers):
    return pd.Series(1.0, index=data.index)


def sma_crossover(data, drivers, short: int, long: int):
    if short >= long:
        raise ValueError(f"short ({short}) must be smaller than long ({long}).")
    return as_position(sma(data["close"], short) > sma(data["close"], long))


def trend_filter(data, drivers, window: int):
    return as_position(data["close"] > sma(data["close"], window))


def momentum(data, drivers, lookback: int):
    return as_position(data["close"] / data["close"].shift(lookback) - 1 > 0)


def macd(data, drivers, fast: int, slow: int, signal: int):
    line = ema(data["close"], fast) - ema(data["close"], slow)
    position = as_position(line > ema(line, signal))
    position.iloc[: slow + signal] = 0.0  # warm-up: the averages are not meaningful yet
    return position


def rsi_reversion(data, drivers, window: int, buy_below: float, sell_above: float):
    value = rsi(data["close"], window)
    return hold_between(value < buy_below, value > sell_above)


def bollinger_reversion(data, drivers, window: int, width: float):
    close = data["close"]
    z = (close - sma(close, window)) / close.rolling(window, min_periods=window).std()
    return hold_between(z < -width, z > 0)


def donchian_breakout(data, drivers, entry: int, exit: int):
    close = data["close"]
    high = data["high"].rolling(entry, min_periods=entry).max().shift(1)  # the highest high of the PREVIOUS days
    low = data["low"].rolling(exit, min_periods=exit).min().shift(1)
    return hold_between(close > high, close < low)


def vol_target(data, drivers, lookback: int, target: float):
    """Hold less when the market is more volatile than usual. `target` is a multiple of the
    security's own typical volatility so far (an expanding median, so it never looks ahead)."""
    vol = realized_vol(data["close"], lookback)
    typical = vol.expanding(min_periods=252).median()
    return (target * typical / vol).clip(0, 1).fillna(0.0)


def trend_vol_target(data, drivers, window: int, lookback: int, target: float):
    return trend_filter(data, drivers, window) * vol_target(data, drivers, lookback, target)


# ----------------------------------------------------------------------------------------------
# Rules that read a related market
# ----------------------------------------------------------------------------------------------


def relative_strength(data, drivers, driver: str, window: int):
    """Hold the security while it is beating the driver: their price ratio is above its average."""
    ratio = data["close"] / _driver(drivers, driver)
    return as_position(ratio > sma(ratio, window))


def driver_trend(data, drivers, driver: str, window: int, when: str):
    """Hold the security while the driver is above (or below) its own moving average."""
    if when not in ("above", "below"):
        raise ValueError("when must be 'above' or 'below'.")
    series = _driver(drivers, driver)
    average = sma(series, window)
    return as_position(series > average) if when == "above" else as_position(series < average)


# ----------------------------------------------------------------------------------------------
# Learned models, walk-forward
# ----------------------------------------------------------------------------------------------


def feature_table(data: pd.DataFrame, drivers: pd.DataFrame | None) -> pd.DataFrame:
    """What the statistical and machine-learning models see each day: recent returns, volatility,
    technical indicators, the day's price bar, and the recent behaviour of each driver."""
    close = data["close"]
    f = {}
    for days in (1, 2, 5, 10, 21, 63):
        f[f"return_{days}d"] = close / close.shift(days) - 1
    for days in (10, 21, 63):
        f[f"vol_{days}d"] = realized_vol(close, days)
    f["rsi_14"] = rsi(close, 14) / 100
    for days in (20, 50, 200):
        f[f"gap_to_sma_{days}"] = close / sma(close, days) - 1
    f["bollinger_z_20"] = (close - sma(close, 20)) / close.rolling(20, min_periods=20).std()
    f["macd_hist"] = ((ema(close, 12) - ema(close, 26)) - ema(ema(close, 12) - ema(close, 26), 9)) / close
    f["bar_range"] = (data["high"] - data["low"]) / close
    f["bar_body"] = (close - data["open"]) / data["open"]
    f["overnight_gap"] = data["open"] / close.shift(1) - 1
    if drivers is not None:
        for name in drivers.columns:
            series = drivers[name]
            label = name.replace("fred:", "")
            if name.startswith("fred:"):  # a level, such as a yield or the VIX
                f[f"{label}_change_5d"] = series.diff(5)
                f[f"{label}_change_21d"] = series.diff(21)
                f[f"{label}_z_252d"] = (series - series.rolling(252, min_periods=252).mean()) / series.rolling(252, min_periods=252).std()
            else:  # a price
                f[f"{label}_return_5d"] = series / series.shift(5) - 1
                f[f"{label}_return_21d"] = series / series.shift(21) - 1
                f[f"vs_{label}_gap_to_sma_50"] = (close / series) / sma(close / series, 50) - 1
    table = pd.DataFrame(f, index=data.index).replace([np.inf, -np.inf], np.nan)
    table.iloc[:252] = np.nan  # warm-up: one year, so every row sees the same kind of history
    return table


def price_bar_window(data: pd.DataFrame, lags: int = 10) -> pd.DataFrame:
    """What the neural network sees: the open, high, low and close of the previous `lags` trading
    days, expressed as returns so that prices from different years are comparable."""
    close = data["close"]
    f = {}
    for lag in range(lags):
        f[f"close_return_lag{lag}"] = daily_returns(close).shift(lag)
        f[f"high_low_range_lag{lag}"] = ((data["high"] - data["low"]) / close).shift(lag)
        f[f"open_to_close_lag{lag}"] = ((close - data["open"]) / data["open"]).shift(lag)
        f[f"overnight_gap_lag{lag}"] = (data["open"] / close.shift(1) - 1).shift(lag)
    table = pd.DataFrame(f, index=data.index).replace([np.inf, -np.inf], np.nan)
    table.iloc[: lags + 1] = np.nan
    return table


def walk_forward(features: pd.DataFrame, close: pd.Series, make_model, horizon: int, threshold: float, min_train: int = 756, refit_every: int = 63) -> pd.Series:
    """Train on the past, predict the next stretch, move forward, repeat.

    The model learns to predict whether the price will be higher `horizon` days later. At each
    re-fit day t0 it trains on rows whose answer was already known before t0 (rows up to
    t0 - horizon - 1), then predicts days t0 to t0 + refit_every - 1. Nothing it predicts was in
    its training data, so the whole position series is out-of-sample from the first re-fit on.
    """
    x = features.to_numpy(float)
    n = len(x)
    label = (close.shift(-horizon) / close - 1 > 0).to_numpy().astype(int)
    usable = np.isfinite(x).all(axis=1)
    position = np.zeros(n)
    enough = np.where(np.cumsum(usable) >= min_train)[0]
    if len(enough) == 0:
        return pd.Series(position, index=features.index)
    start = enough[0] + horizon + 1  # fixed by the start of history, so shorter history gives the same schedule
    for t0 in range(start, n, refit_every):
        rows = np.where(usable[: t0 - horizon])[0]
        if len(rows) < min_train or len(np.unique(label[rows])) < 2:
            continue
        model = make_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x[rows], label[rows])
        block = np.arange(t0, min(t0 + refit_every, n))
        ready = block[usable[block]]
        if len(ready):
            position[ready] = (model.predict_proba(x[ready])[:, 1] > threshold).astype(float)
    return pd.Series(position, index=features.index)


def logistic_regression(data, drivers, horizon: int, strength: float, threshold: float = 0.5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=500))  # noqa: E731
    return walk_forward(feature_table(data, drivers), data["close"], make, horizon, threshold)


def gradient_boosting(data, drivers, horizon: int, threshold: float):
    from sklearn.ensemble import HistGradientBoostingClassifier

    make = lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, l2_regularization=1.0, random_state=0)  # noqa: E731
    return walk_forward(feature_table(data, drivers), data["close"], make, horizon, threshold, refit_every=126)


def neural_network(data, drivers, horizon: int, threshold: float, lags: int = 10):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    make = lambda: make_pipeline(  # noqa: E731
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=256, early_stopping=True, n_iter_no_change=6, max_iter=200, random_state=0),
    )
    return walk_forward(price_bar_window(data, lags), data["close"], make, horizon, threshold, refit_every=126)


# ----------------------------------------------------------------------------------------------
# The registry
# ----------------------------------------------------------------------------------------------

LEARNED_LIMITS = [
    "It can fit noise: daily price direction is close to a coin flip, so small apparent skill in the past often vanishes.",
    "It is re-fitted on a schedule, so it reacts to a new market regime only after enough new data has arrived.",
    "It is a black box next to a moving-average rule: when it stops working there is no simple reason to point to.",
]

FAMILIES: dict[str, Family] = {}


def _register(family: Family):
    FAMILIES[family.name] = family


_register(Family(
    "buy_and_hold", "Buy and hold", "benchmark",
    "Stay fully invested the whole time. Every other strategy is measured against this.",
    r"w_t = 1",
    ["It takes every drawdown in full."],
    buy_and_hold, lambda drivers: [{}],
))
_register(Family(
    "sma_crossover", "Moving-average crossover", "rule",
    "Hold the security while its short-term average price is above its long-term average price, and sit in cash otherwise. The idea: trends persist, and a falling short average warns that one has turned.",
    r"w_t = \mathbf{1}\left[\tfrac{1}{S}\sum_{k=0}^{S-1} P_{t-k} > \tfrac{1}{L}\sum_{k=0}^{L-1} P_{t-k}\right]",
    ["It is always late: it sells after the fall has begun and buys back after the recovery has begun.", "In a sideways market it trades back and forth and loses a little each time (whipsaw)."],
    sma_crossover, lambda drivers: [{"short": s, "long": l} for s in (10, 20, 50) for l in (50, 100, 200) if s < l],
    params_help={"short": "days in the short average", "long": "days in the long average"},
))
_register(Family(
    "trend_filter", "Price above its moving average", "rule",
    "Hold the security while its price is above its own moving average. A simpler cousin of the crossover.",
    r"w_t = \mathbf{1}\left[P_t > \tfrac{1}{N}\sum_{k=0}^{N-1} P_{t-k}\right]",
    ["Late at turning points, and it whipsaws when the price hovers around the average."],
    trend_filter, lambda drivers: [{"window": w} for w in (50, 100, 150, 200)],
    params_help={"window": "days in the average"},
))
_register(Family(
    "momentum", "Time-series momentum", "rule",
    "Hold the security if it is higher than it was some months ago. Assets that have risen tend to keep rising for a while.",
    r"w_t = \mathbf{1}\left[P_t / P_{t-N} - 1 > 0\right]",
    ["It gives back gains in sharp reversals, such as a V-shaped recovery."],
    momentum, lambda drivers: [{"lookback": n} for n in (21, 63, 126, 252)],
    params_help={"lookback": "days to look back"},
))
_register(Family(
    "macd", "MACD", "rule",
    "Hold the security while the gap between a fast and a slow exponential average is above its own recent average: momentum that is still building.",
    r"m_t = \mathrm{EMA}_{f}(P)_t - \mathrm{EMA}_{s}(P)_t, \qquad w_t = \mathbf{1}\left[m_t > \mathrm{EMA}_{g}(m)_t\right]",
    ["It trades often, so costs matter, and it whipsaws in quiet markets."],
    macd, lambda drivers: [{"fast": 12, "slow": 26, "signal": 9}, {"fast": 8, "slow": 17, "signal": 9}, {"fast": 19, "slow": 39, "signal": 9}],
    params_help={"fast": "days in the fast average", "slow": "days in the slow average", "signal": "days in the average of the gap"},
))
_register(Family(
    "rsi_reversion", "RSI mean reversion", "rule",
    "Buy after a sharp fall (RSI below a threshold) and sell once the price has bounced (RSI back above a higher threshold). It bets that short-term falls overshoot.",
    r"\text{enter when } \mathrm{RSI}_N(t) < a, \qquad \text{exit when } \mathrm{RSI}_N(t) > b",
    ["It buys falling markets: in a real crash it buys early and holds through the fall.", "It is in cash most of the time, so it misses long rallies."],
    rsi_reversion, lambda drivers: [{"window": w, "buy_below": a, "sell_above": b} for w, a, b in ((2, 10, 60), (2, 20, 70), (5, 25, 60), (5, 30, 70), (14, 30, 55), (14, 35, 60))],
    params_help={"window": "days in the RSI", "buy_below": "enter below this RSI", "sell_above": "exit above this RSI"},
))
_register(Family(
    "bollinger_reversion", "Bollinger-band mean reversion", "rule",
    "Buy when the price falls unusually far below its recent average (measured in standard deviations), and sell when it returns to the average.",
    r"z_t = \frac{P_t - \mu_N(t)}{\sigma_N(t)}, \qquad \text{enter when } z_t < -k, \quad \text{exit when } z_t > 0",
    ["Like every dip-buying rule, it suffers when a fall keeps going.", "Few trades, so its record is statistically thin."],
    bollinger_reversion, lambda drivers: [{"window": w, "width": k} for w in (10, 20) for k in (1.5, 2.0)],
    params_help={"window": "days in the average", "width": "standard deviations below the average to enter"},
))
_register(Family(
    "donchian_breakout", "Donchian channel breakout", "rule",
    "Buy when the price closes above its highest high of the last N days, and sell when it closes below its lowest low of the last M days. The classic trend-following entry.",
    r"\text{enter when } P_t > \max_{1 \le k \le N} H_{t-k}, \qquad \text{exit when } P_t < \min_{1 \le k \le M} L_{t-k}",
    ["Many small losses from false breakouts, paid for by a few large wins: long stretches of underperformance are normal."],
    donchian_breakout, lambda drivers: [{"entry": n, "exit": n // 2} for n in (20, 55, 100)],
    params_help={"entry": "days in the entry channel", "exit": "days in the exit channel"},
))
_register(Family(
    "vol_target", "Volatility targeting", "rule",
    "Stay invested, but hold less when the market is more volatile than usual. Volatility clusters, and the worst losses tend to come when it is high.",
    r"w_t = \min\left(1,\; \frac{c \cdot \mathrm{median}_{s \le t}\, \sigma_s}{\sigma_t}\right)",
    ["It cuts exposure after volatility has already risen, so it does not avoid the first leg of a crash.", "It lags in sharp rebounds, which happen while volatility is still high."],
    vol_target, lambda drivers: [{"lookback": n, "target": c} for n in (21, 63) for c in (0.5, 0.75, 1.0)],
    params_help={"lookback": "days used to measure volatility", "target": "target volatility as a multiple of the security's typical volatility"},
))
_register(Family(
    "trend_vol_target", "Trend filter with volatility targeting", "rule",
    "A combination: be invested only while the price is above its moving average, and scale that position down when volatility is high.",
    r"w_t = \mathbf{1}\left[P_t > \mathrm{SMA}_N(t)\right] \cdot \min\left(1,\; \frac{c \cdot \mathrm{median}_{s \le t}\, \sigma_s}{\sigma_t}\right)",
    ["It inherits the lateness of the trend filter and gives up return in calm rising markets."],
    trend_vol_target, lambda drivers: [{"window": w, "lookback": 21, "target": c} for w in (100, 200) for c in (0.75, 1.0)],
    params_help={"window": "days in the trend average", "lookback": "days used to measure volatility", "target": "volatility target multiple"},
))
_register(Family(
    "relative_strength", "Relative strength against a driver", "cross-asset rule",
    "Hold the security while it is outperforming a related market: their price ratio is above its moving average. For a credit fund against Treasuries, this reads the market's appetite for credit risk.",
    r"R_t = \frac{P_t}{D_t}, \qquad w_t = \mathbf{1}\left[R_t > \mathrm{SMA}_N(R)_t\right]",
    ["It depends on the relationship with the driver staying stable, and relationships between markets change.", "Late at turning points, like any moving-average rule."],
    relative_strength, lambda drivers: [{"driver": d, "window": w} for d in price_drivers(drivers) for w in (50, 100, 200)],
    needs_drivers=True, params_help={"driver": "a loaded price driver, e.g. IEF", "window": "days in the average of the ratio"},
))
_register(Family(
    "driver_trend", "Trend of a driver", "cross-asset rule",
    "Hold the security while a related market is above (or below) its own moving average: for example, hold a risky asset while stocks are trending up, or while the VIX is below its average.",
    r"w_t = \mathbf{1}\left[D_t \gtrless \mathrm{SMA}_N(D)_t\right]",
    ["The direction (above or below) is chosen from past data, so it can be a coincidence of the training period."],
    driver_trend, lambda drivers: [{"driver": d, "window": w, "when": side} for d in (drivers.columns if drivers is not None else []) for w in (50, 200) for side in ("above", "below")],
    needs_drivers=True, params_help={"driver": "a loaded driver, e.g. SPY or fred:VIXCLS", "window": "days in the average", "when": "'above' or 'below'"},
))
_register(Family(
    "logistic_regression", "Logistic regression", "statistical model",
    "A statistical model that weighs about twenty indicators (recent returns, volatility, RSI, distance from moving averages, the drivers' recent moves) into one probability that the price will be higher in a few days. Invested when that probability is above a threshold.",
    r"\hat p_t = \sigma\left(\beta_0 + \beta^{\top} x_t\right), \qquad w_t = \mathbf{1}\left[\hat p_t > \tau\right]",
    LEARNED_LIMITS + ["It can only add the indicators up: it cannot learn that one matters only when another is high."],
    logistic_regression, lambda drivers: [{"horizon": h, "strength": c, "threshold": 0.5} for h in (1, 5) for c in (0.1, 1.0)],
    selects_on="validation", params_help={"horizon": "days ahead to predict", "strength": "inverse regularisation (smaller = simpler model)", "threshold": "probability needed to invest"},
))
_register(Family(
    "gradient_boosting", "Gradient-boosted trees", "machine learning",
    "A machine-learning model built from many small decision trees, trained on the same indicators as the logistic regression. Trees can learn interactions, such as 'a fall matters more when volatility is high'.",
    r"\hat p_t = \sigma\Big(\sum_{m=1}^{M} f_m(x_t)\Big), \qquad w_t = \mathbf{1}\left[\hat p_t > \tau\right]",
    LEARNED_LIMITS,
    gradient_boosting, lambda drivers: [{"horizon": h, "threshold": t} for h in (1, 5) for t in (0.5, 0.55)],
    selects_on="validation", params_help={"horizon": "days ahead to predict", "threshold": "probability needed to invest"},
))
_register(Family(
    "neural_network", "Neural network on price bars", "neural network",
    "A small neural network (two hidden layers of 32 and 16 units) that reads the open, high, low and close of the previous ten trading days and predicts whether the price will be higher a few days later. Invested when it says the odds are above a threshold.",
    r"x_t = \{\text{open, high, low, close of days } t-9,\dots,t\}, \qquad \hat p_t = \mathrm{NN}_{\theta}(x_t), \qquad w_t = \mathbf{1}\left[\hat p_t > \tau\right]",
    LEARNED_LIMITS + ["Ten days of price bars carry little information about the next few days: the network has more freedom than the data has signal."],
    neural_network, lambda drivers: [{"horizon": h, "threshold": t} for h in (1, 5) for t in (0.5, 0.55)],
    selects_on="validation", params_help={"horizon": "days ahead to predict", "threshold": "probability needed to invest"},
))

ENSEMBLE_IDEA = "Hold the average position of several strategies. When they disagree the position is partial, which smooths the ride and reduces the damage when any one of them is wrong."
ENSEMBLE_FORMULA = r"w_t = \frac{1}{K}\sum_{k=1}^{K} w^{(k)}_t"
ENSEMBLE_LIMITS = ["It is only as good as its members: averaging strategies that share a weakness does not remove it.", "The members were chosen on the validation period, so the ensemble inherits that selection."]


def describe(spec: dict) -> str:
    """'sma_crossover(short=20, long=100)'"""
    if spec["family"] == "ensemble":
        return "ensemble of " + ", ".join(describe(m) for m in spec["members"])
    inside = ", ".join(f"{k}={v}" for k, v in spec.get("params", {}).items())
    return f"{spec['family']}({inside})"


def compute(spec: dict, data: pd.DataFrame, drivers: pd.DataFrame | None) -> pd.Series:
    """The daily position of one strategy. `spec` is {"family": name, "params": {...}} or
    {"family": "ensemble", "members": [spec, ...]}."""
    if spec["family"] == "ensemble":
        return sum(compute(member, data, drivers) for member in spec["members"]) / len(spec["members"])
    if spec["family"] not in FAMILIES:
        raise ValueError(f"Unknown strategy family '{spec['family']}'. Families: {', '.join(FAMILIES)}.")
    family = FAMILIES[spec["family"]]
    try:
        position = family.compute(data, drivers, **spec.get("params", {}))
    except TypeError as e:
        raise ValueError(f"Wrong parameters for {family.name}: {e}. It takes: {family.params_help or 'no parameters'}.") from e
    return position.reindex(data.index).fillna(0.0).clip(0.0, 1.0)
