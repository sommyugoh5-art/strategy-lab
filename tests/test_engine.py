"""Checks that the engine's arithmetic is right and that no strategy can see the future.

    uv run pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backtest  # noqa: E402
import strategies  # noqa: E402


def make_market(days=1600, seed=7, trend=0.0003):
    """A made-up market with price bars and two drivers."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-01", periods=days)
    returns = rng.normal(trend, 0.01, days)
    close = 100 * np.cumprod(1 + returns)
    open_ = np.r_[100, close[:-1]] * (1 + rng.normal(0, 0.002, days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, days)))
    data = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": 1e6}, index=index)
    drivers = pd.DataFrame(
        {"PEER": 50 * np.cumprod(1 + rng.normal(0.0002, 0.008, days)), "fred:LEVEL": 20 + np.cumsum(rng.normal(0, 0.3, days))}, index=index
    )
    return data, drivers


def test_metrics_match_hand_calculation():
    r = pd.Series([0.01, -0.02, 0.03], index=pd.bdate_range("2024-01-01", periods=3))
    m = backtest.metrics(r)
    assert m["mean_daily"] == pytest.approx(0.02 / 3)
    assert m["std_daily"] == pytest.approx(np.std([0.01, -0.02, 0.03], ddof=1))
    assert m["mean_annual"] == pytest.approx(0.02 / 3 * 252)
    assert m["std_annual"] == pytest.approx(np.std([0.01, -0.02, 0.03], ddof=1) * np.sqrt(252))
    assert m["cumulative_return"] == pytest.approx(1.01 * 0.98 * 1.03 - 1)
    assert m["max_drawdown"] == pytest.approx(-0.02)


def test_drawdown_counts_a_loss_on_the_first_day():
    r = pd.Series([-0.10, 0.05], index=pd.bdate_range("2024-01-01", periods=2))
    assert backtest.metrics(r)["max_drawdown"] == pytest.approx(-0.10)


def test_buy_and_hold_earns_the_asset_return():
    data, _ = make_market()
    daily = backtest.strategy_returns(data["close"], pd.Series(1.0, index=data.index), cost_bps=0)
    # The first position is decided at the first close, so it earns from the second day on.
    assert np.allclose(daily["strategy"].iloc[1:], data["close"].pct_change().iloc[1:])
    assert daily["strategy"].iloc[0] == 0


def test_a_position_earns_the_next_days_return_not_the_same_days():
    index = pd.bdate_range("2024-01-01", periods=4)
    close = pd.Series([100.0, 110.0, 99.0, 99.0], index=index)  # +10% on day 1, -10% on day 2
    position = pd.Series([0.0, 1.0, 0.0, 0.0], index=index)  # decide to be invested at the close of day 1
    daily = backtest.strategy_returns(close, position, cost_bps=0)
    assert daily["strategy"].iloc[1] == 0  # not the +10% of the day it was decided on
    assert daily["strategy"].iloc[2] == pytest.approx(-0.10)  # the next day's return


def test_costs_are_charged_on_every_trade():
    index = pd.bdate_range("2024-01-01", periods=5)
    close = pd.Series(100.0, index=index)
    position = pd.Series([1.0, 0.0, 1.0, 1.0, 1.0], index=index)
    daily = backtest.strategy_returns(close, position, cost_bps=10)
    assert daily["cost"].sum() == pytest.approx(3 * 0.001)  # in, out, in


def test_idle_cash_earns_the_cash_rate():
    index = pd.bdate_range("2024-01-01", periods=3)
    daily = backtest.strategy_returns(pd.Series(100.0, index=index), pd.Series(0.0, index=index), cash_rate=pd.Series(0.0002, index=index))
    assert np.allclose(daily["strategy"], 0.0002)


def test_periods_are_in_time_order_and_do_not_overlap():
    data, _ = make_market()
    p = backtest.split_periods(data.index)
    assert p["train"][1] < p["validation"][0] <= p["validation"][1] < p["test"][0]


def test_a_strategy_that_peeks_fails_the_audit():
    data, drivers = make_market()
    peek = lambda d, dr: (d["close"].shift(-1) > d["close"]).astype(float)  # noqa: E731  uses tomorrow's close
    assert not backtest.lookahead_audit(peek, data, drivers)["passed"]


@pytest.mark.parametrize("name", list(strategies.FAMILIES))
def test_every_family_passes_the_lookahead_audit(name):
    data, drivers = make_market()
    family = strategies.FAMILIES[name]
    params = family.grid(drivers)[0]
    compute = lambda d, dr: strategies.compute({"family": name, "params": params}, d, dr)  # noqa: E731
    audit = backtest.lookahead_audit(compute, data, drivers)
    assert audit["passed"], audit
    position = compute(data, drivers)
    assert position.between(0, 1).all() and position.notna().all()


@pytest.mark.parametrize("name", ["logistic_regression", "gradient_boosting", "neural_network"])
def test_learned_models_find_no_edge_in_pure_noise(name):
    """On a random walk there is nothing to learn. A model that shows a strong edge is leaking the future."""
    data, drivers = make_market(days=2200, seed=11, trend=0.0)
    family = strategies.FAMILIES[name]
    position = strategies.compute({"family": name, "params": family.grid(drivers)[0]}, data, drivers)
    daily = backtest.strategy_returns(data["close"], position, cost_bps=0)
    live = daily[daily.index >= position[position > 0].index[0]] if (position > 0).any() else daily
    t_stat = live["strategy"].mean() / (live["strategy"].std(ddof=1) / np.sqrt(len(live)))
    assert abs(t_stat) < 3, f"{name} shows a t-statistic of {t_stat:.1f} on noise"


def test_bootstrap_separates_a_real_edge_from_none():
    rng = np.random.default_rng(1)
    index = pd.bdate_range("2020-01-01", periods=1000)
    bench = pd.Series(rng.normal(0.0002, 0.01, 1000), index=index)
    same = backtest.compare_to_benchmark(bench, bench)
    better = backtest.compare_to_benchmark(bench + 0.001, bench)
    assert same["p_value_sharpe_not_better"] == 1.0
    assert better["p_value_sharpe_not_better"] < 0.01
    assert better["excess_return_annual"] == pytest.approx(0.252)


def test_luck_hurdle_grows_with_the_number_of_tries():
    assert backtest.luck_hurdle(100, 4) > backtest.luck_hurdle(10, 4) > 0
