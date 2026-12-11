"""A study, start to finish: load the data, choose each strategy's parameters, test everything
once on the held-out period, and write the reports, the code and the data to a folder.

Nothing here needs a language model. The agents in app.py decide WHAT to test (which drivers to
load, which strategies to try); this file does the testing, so the numbers are the same whether
an agent or a person asked for them.

The order matters, because it is what keeps the result honest:
    1. prepare    load prices and drivers, cut history into train / validation / test
    2. select     for each strategy family, choose parameters WITHOUT looking at the test period
    3. finalize   rank on validation, name the pick, then open the test period, once
    4. package    write reports, charts, data and stand-alone code, and re-run that code to
                  confirm it reproduces the reported numbers
"""

import json
import os
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import backtest
import market_data
import report
import strategies

HERE = Path(__file__).parent
RUNS = Path(os.environ.get("STRATEGY_LAB_RUNS", HERE / "runs"))
ALWAYS = ["buy_and_hold", "sma_crossover", "neural_network"]  # every study includes these


@dataclass
class Study:
    ticker: str
    profile: dict
    data: pd.DataFrame
    price_source: str
    config: dict  # cost_bps and the three periods
    emit: callable = lambda event: None
    drivers: pd.DataFrame | None = None
    driver_info: list[dict] = field(default_factory=list)
    cash: pd.Series | None = None
    cash_source: str = "none: cash earns 0%"
    trials: int = 0  # how many configurations have been tried, for the luck check
    positions: dict = field(default_factory=dict)  # computed positions, so nothing is computed twice
    tested: dict = field(default_factory=dict)  # family -> [(spec, daily returns)] for every configuration tried

    def position(self, spec: dict, data: pd.DataFrame | None = None, drivers: pd.DataFrame | None = None) -> pd.Series:
        """The strategy's daily position. Results are remembered by strategy and history length."""
        data = self.data if data is None else data
        drivers = self.drivers if data is self.data else drivers
        key = (strategies.describe(spec), len(data), tuple(drivers.columns) if drivers is not None else ())
        if key not in self.positions:
            if spec["family"] == "ensemble":
                self.positions[key] = sum(self.position(m, data, drivers) for m in spec["members"]) / len(spec["members"])
            else:
                self.positions[key] = strategies.compute(spec, data, drivers)
        return self.positions[key]

    def evaluate(self, position: pd.Series, **changes) -> dict:
        return backtest.evaluate(self.data, position, self.config, self.cash, **changes)


# ----------------------------------------------------------------------------------------------
# 1. Prepare
# ----------------------------------------------------------------------------------------------


MIN_DAYS = 750  # backtest.split_periods needs about 3 years


def find_security(query: str, start: str = "2000-01-01", emit=lambda event: None) -> tuple[str, pd.DataFrame, str]:
    """What the user typed -> (ticker, prices, source).

    Tried as a ticker first. A word that only looks like a ticker ('NVIDIA', 'Apple') has no prices,
    so it is then searched by name. A name search can rank odd listings first ('BOAPL' for Bank of
    America, a recent listing for 'google'), so the top matches are tried in turn and the first
    with enough history wins."""
    found = market_data.resolve(query)
    if found["matched_by"].startswith("ticker"):
        emit({"type": "stage", "text": f"Loading {found['ticker']}: description and price history"})
        try:
            data, source = market_data.fetch_prices(found["ticker"], start)
            return found["ticker"], data, source  # a real ticker, even with short history: say so later, don't swap it
        except ValueError:
            pass
        try:
            found = market_data.resolve(query, search=True)
        except ValueError:
            raise ValueError(f"No security found for '{query}'. Type its ticker symbol, for example NVDA or SPY.") from None

    tried = []
    for ticker, name in found.get("candidates", [(found["ticker"], found.get("name", ""))])[:5]:
        try:
            data, source = market_data.fetch_prices(ticker, start)
        except ValueError:
            tried.append(f"{ticker} (no prices)")
            continue
        if len(data) < MIN_DAYS:
            tried.append(f"{ticker} (only {len(data)} days)")
            continue
        emit({"type": "stage", "text": f"'{query}' matched {ticker} ({name}) by name search" + (f"; skipped {', '.join(tried)}" if tried else "")})
        return ticker, data, source
    raise ValueError(f"No security with enough history found for '{query}' (tried {', '.join(tried)}). Type its ticker symbol, for example BAC or GOOGL.")


def prepare(query: str, cost_bps: float = 2.0, start: str = "2000-01-01", drivers: list[str] | None = None, emit=lambda event: None) -> Study:
    ticker, data, source = find_security(query, start, emit)
    profile = market_data.security_profile(ticker)
    study = Study(ticker, profile, data, source, {"cost_bps": cost_bps, "periods": backtest.split_periods(data.index)}, emit)
    study.cash, study.cash_source = market_data.cash_rate(data.index)
    for name in market_data.default_drivers(profile["asset_class"], ticker) if drivers is None else drivers:
        add_driver(study, name)
    emit({"type": "stage", "text": f"{len(data):,} trading days from {data.index[0].date()} to {data.index[-1].date()} ({source}); drivers: {', '.join(d['name'] for d in study.driver_info if d['loaded']) or 'none'}"})
    return study


def add_driver(study: Study, name: str) -> dict:
    """Load one related market and line it up on the security's trading days."""
    name = name.strip() if name.startswith("fred:") else name.strip().upper()
    if study.drivers is not None and name in study.drivers:
        return {"name": name, "loaded": True, "note": "already loaded"}
    if name == study.ticker:
        raise ValueError(f"{name} is the security under study: a driver must be a different market.")
    try:
        series, source = market_data.load_driver(name, study.data.index)
    except ValueError as e:
        info = {"name": name, "loaded": False, "note": str(e)}
        study.driver_info.append(info)
        return info
    coverage = float(series.notna().mean())
    if coverage < 0.9:
        info = {"name": name, "loaded": False, "source": source, "note": f"covers only {coverage:.0%} of {study.ticker}'s history (starts {series.first_valid_index().date() if coverage else 'never'}), so it was left out"}
    else:
        study.drivers = series.to_frame() if study.drivers is None else study.drivers.join(series)
        info = {"name": name, "loaded": True, "source": source, "note": f"covers {coverage:.0%} of the history"}
    study.driver_info.append(info)
    return info


def behavior(study: Study) -> dict:
    """How the security behaved, measured on the TRAIN period only: strategies are designed from
    this, so it must not include the periods they will be judged on."""
    start, end = study.config["periods"]["train"]
    close = study.data["close"].loc[start:end]
    r = close.pct_change(fill_method=None).dropna()
    log_r = np.log(close).diff().dropna()
    ratio = lambda k: float(log_r.rolling(k).sum().dropna().var() / (k * log_r.var()))  # noqa: E731
    return {
        **backtest.metrics(r),
        "autocorrelation_1d": float(r.autocorr(1)),
        "variance_ratio_5d": ratio(5),
        "variance_ratio_21d": ratio(21),
        "volatility_clustering": float(r.abs().autocorr(1)),
        "skew": float(r.skew()),
        "share_of_days_up": float((r > 0).mean()),
        "note": "Train period only. Variance ratio above 1 suggests trending, below 1 mean reversion.",
    }


def relationships(study: Study) -> list[dict]:
    """How each driver relates to the security in the train period."""
    if study.drivers is None:
        return []
    start, end = study.config["periods"]["train"]
    close = study.data["close"].loc[start:end]
    rows = []
    for name in study.drivers.columns:
        d = study.drivers[name].loc[start:end]
        change = (lambda k: d.diff(k)) if name.startswith("fred:") else (lambda k: d / d.shift(k) - 1)
        rows.append({
            "driver": name,
            "same_day_correlation": float(close.pct_change(fill_method=None).corr(change(1))),
            "lead_correlation_21d": float(change(21).corr(close.shift(-21) / close - 1)),
        })  # fmt: skip
    return rows


def default_slate(study: Study, families: list[str] | None = None) -> dict:
    """Every family and its parameter grid. Families that need drivers are skipped if none loaded."""
    slate = {}
    for name, family in strategies.FAMILIES.items():
        if families and name not in families and name not in ALWAYS:
            continue
        grid = family.grid(study.drivers)
        if grid:
            slate[name] = grid
    return slate


# ----------------------------------------------------------------------------------------------
# 2. Select parameters, without the test period
# ----------------------------------------------------------------------------------------------


def select(study: Study, slate: dict, done: dict | None = None) -> dict:
    """For each family, back-test every parameter set and keep the one with the best Sharpe ratio
    in the family's selection period (train for rules, validation for learned models).
    Returns {family: finalist}. `done` carries finalists from an earlier call, to add to."""
    finalists = dict(done or {})
    for name, grid in slate.items():
        family = strategies.FAMILIES[name]
        study.emit({"type": "stage", "text": f"Back-testing {family.title}: {len(grid)} configuration{'s' if len(grid) != 1 else ''}"})
        scored = []
        for params in grid:
            spec = {"family": name, "params": params}
            try:
                result = study.evaluate(study.position(spec))
            except ValueError as e:
                study.emit({"type": "stage", "text": f"  skipped {strategies.describe(spec)}: {e}"})
                continue
            periods = result["periods"]
            study.tested.setdefault(name, []).append((spec, result["daily"]))
            chosen_on = periods[family.selects_on]
            # A configuration that is almost never invested is not a strategy: rank it last.
            score = chosen_on["sharpe"] if chosen_on.get("exposure", 0) >= 0.05 else -99.0
            scored.append({"spec": spec, "score": score, "validation_sharpe": periods["validation"]["sharpe"]})
        if not scored:
            continue
        study.trials += len(scored)
        scored.sort(key=lambda row: -row["score"])
        previous = finalists.get(name)
        if previous and previous["score"] >= scored[0]["score"]:
            previous["tried"] += len(scored)
            continue
        finalists[name] = {
            "id": name,
            "spec": scored[0]["spec"],
            "score": scored[0]["score"],
            "tried": len(scored) + (previous["tried"] if previous else 0),
            "selected_on": family.selects_on,
            "validation_sharpe": scored[0]["validation_sharpe"],
            "alternatives": [{"params": _params_text(row["spec"]), "score": row["score"]} for row in scored[:5]] if len(scored) > 1 else [],
        }
        study.emit({"type": "selected", "family": name, "title": family.title, "params": _params_text(scored[0]["spec"]), "selected_on": family.selects_on, "score": round(scored[0]["score"], 2), "validation_sharpe": round(scored[0]["validation_sharpe"], 2), "tried": len(scored)})
    return finalists


def _params_text(spec: dict) -> str:
    return ", ".join(f"{k} = {v}" for k, v in spec.get("params", {}).items())


def validation_board(study: Study, finalists: dict) -> list[dict]:
    """What the strategist agent may see while designing: train and validation results only."""
    rows = []
    for f in finalists.values():
        periods = study.evaluate(study.position(f["spec"]))["periods"]
        rows.append({
            "strategy": strategies.describe(f["spec"]),
            "configurations_tried": f["tried"],
            "train_sharpe": round(periods["train"]["sharpe"], 2),
            "validation_sharpe": round(periods["validation"]["sharpe"], 2),
            "validation_return_annual_pct": round(100 * periods["validation"]["mean_annual"], 2),
            "validation_std_annual_pct": round(100 * periods["validation"]["std_annual"], 2),
            "validation_max_drawdown_pct": round(100 * periods["validation"]["max_drawdown"], 1),
            "validation_time_invested_pct": round(100 * periods["validation"].get("exposure", 0)),
        })  # fmt: skip
    return sorted(rows, key=lambda row: -row["validation_sharpe"])


# ----------------------------------------------------------------------------------------------
# A longer out-of-sample record: walk-forward
# ----------------------------------------------------------------------------------------------

WALK_START, WALK_STEP = 1260, 252  # five years of history before the first choice, then re-choose yearly


def walk_forward(study: Study) -> dict | None:
    """Replay history the way the strategy would have been run in real time.

    Once a year, for each family, choose the parameter set with the best Sharpe ratio on all data
    up to that day, and trade it for the following year. Stitched together, those years form an
    out-of-sample record far longer than the test period, covering more kinds of market.
    'follow_the_leader' does the same across ALL families at once: each year it trades the single
    best configuration so far (or buy-and-hold, if nothing has beaten it), which tests the whole
    selection process and not just one family.
    """
    n = len(study.data)
    starts = list(range(WALK_START, n - 60, WALK_STEP))
    if len(starts) < 2 or not study.tested:
        return None
    cash = study.cash.to_numpy() if study.cash is not None else np.zeros(n)

    def sharpe_so_far(daily: pd.DataFrame, t: int) -> float:
        """Sharpe ratio using days before t only."""
        if daily["held"].iloc[1:t].mean() < 0.05:
            return -99.0
        excess = daily["strategy"].to_numpy()[1:t] - cash[1:t]
        return float(excess.mean() / excess.std(ddof=1) * np.sqrt(252)) if excess.std(ddof=1) > 1e-12 else -99.0

    def stitch(choose) -> tuple[pd.Series, list]:
        position, choices = pd.Series(0.0, index=study.data.index), []
        for k, t in enumerate(starts):
            spec = choose(t)
            end = starts[k + 1] if k + 1 < len(starts) else n
            position.iloc[t:end] = study.position(spec).iloc[t:end]
            choices.append([study.data.index[t].strftime("%Y-%m-%d"), strategies.describe(spec)])
        return position, choices

    window = [study.data.index[starts[0]].strftime("%Y-%m-%d"), study.data.index[-1].strftime("%Y-%m-%d")]
    benchmark = study.evaluate(pd.Series(1.0, index=study.data.index))["daily"].loc[window[0] :]

    def record(position: pd.Series, choices: list) -> dict:
        daily = study.evaluate(position)["daily"].loc[window[0] :]
        return {
            "metrics": backtest.metrics(daily["strategy"], daily["cash"], daily["held"], daily["traded"]),
            "vs_benchmark": backtest.compare_to_benchmark(daily["strategy"], benchmark["strategy"], daily["cash"]),
            "choices": choices,
            "distinct_choices": len({c[1] for c in choices}),
        }

    families = {}
    for name, tested in study.tested.items():
        if name == "buy_and_hold":
            continue
        families[name] = record(*stitch(lambda t, tested=tested: max(tested, key=lambda pair: sharpe_so_far(pair[1], t))[0]))

    everything = [pair for name, tested in study.tested.items() if name != "buy_and_hold" for pair in tested]
    hold = {"family": "buy_and_hold", "params": {}}

    def leader(t: int) -> dict:
        best = max(everything, key=lambda pair: sharpe_so_far(pair[1], t))
        return best[0] if sharpe_so_far(best[1], t) > sharpe_so_far(benchmark_full, t) else hold

    benchmark_full = study.evaluate(pd.Series(1.0, index=study.data.index))["daily"]
    return {
        "window": window,
        "years": round(len(benchmark) / 252, 1),
        "benchmark": backtest.metrics(benchmark["strategy"], benchmark["cash"], benchmark["held"], benchmark["traded"]),
        "families": families,
        "follow_the_leader": record(*stitch(leader)),
    }


# ----------------------------------------------------------------------------------------------
# 3. Rank on validation, pick, then open the test period
# ----------------------------------------------------------------------------------------------


def finalize(study: Study, finalists: dict) -> tuple[dict, dict]:
    """Returns (results, daily): results is everything the reports need, as plain data; daily holds
    each strategy's daily returns for the charts."""
    study.emit({"type": "stage", "text": "Ranking on validation, then opening the test period"})
    finalists = dict(finalists)
    if "buy_and_hold" not in finalists:
        finalists["buy_and_hold"] = {"id": "buy_and_hold", "spec": {"family": "buy_and_hold", "params": {}}, "tried": 1, "selected_on": "train", "alternatives": []}
    benchmark = study.evaluate(study.position(finalists["buy_and_hold"]["spec"]))
    periods = study.config["periods"]

    # The ensemble: the three best strategies in validation, held in equal parts.
    ranked = sorted((f for f in finalists.values() if f["id"] != "buy_and_hold"), key=lambda f: -study.evaluate(study.position(f["spec"]))["periods"]["validation"]["sharpe"])
    if len(ranked) >= 2:
        members = ranked[:3]
        finalists["ensemble"] = {"id": "ensemble", "spec": {"family": "ensemble", "members": [m["spec"] for m in members]}, "tried": 1, "selected_on": "validation", "alternatives": [], "member_titles": [f"{strategies.FAMILIES[m['id']].title} ({_params_text(m['spec'])})" for m in members]}
        study.trials += 1

    entries, daily = [], {}
    for f in finalists.values():
        study.emit({"type": "stage", "text": f"Testing {f['id']}: out-of-sample result, look-ahead audit, robustness"})
        spec = f["spec"]
        position = study.position(spec)
        result = study.evaluate(position)
        daily[f["id"]] = result["daily"]
        family = strategies.FAMILIES.get(spec["family"])
        entry = {
            "id": f["id"],
            "family": spec["family"],
            "title": family.title if family else "Ensemble of the top three",
            "kind": family.kind if family else "combination",
            "idea": family.idea if family else strategies.ENSEMBLE_IDEA,
            "formula": family.formula if family else strategies.ENSEMBLE_FORMULA,
            "limits": family.limits if family else strategies.ENSEMBLE_LIMITS,
            "spec": spec,
            "params_text": _params_text(spec) if family else "equal weights",
            "member_titles": f.get("member_titles", []),
            "selected_on": f["selected_on"],
            "tried": f["tried"],
            "alternatives": f["alternatives"],
            "periods": result["periods"],
        }
        changed = position[position.diff().abs() > 1e-9]
        entry["current"] = {
            "as_of": position.index[-1].strftime("%Y-%m-%d"),
            "position": float(position.iloc[-1]),
            "since": (changed.index[-1] if len(changed) else position.index[0]).strftime("%Y-%m-%d"),
        }
        if f["id"] != "buy_and_hold":
            entry["vs_benchmark"] = {
                name: backtest.compare_to_benchmark(result["daily"]["strategy"].loc[a:b], benchmark["daily"]["strategy"].loc[a:b], result["daily"]["cash"].loc[a:b])
                for name, (a, b) in periods.items() if name != "train"
            }  # fmt: skip
            entry["audit"] = backtest.lookahead_audit(lambda d, dr: study.position(spec, d, dr), study.data, study.drivers)
            entry["robustness"] = {
                "one_day_late": study.evaluate(position, delay=2)["periods"]["test"],
                "triple_costs": study.evaluate(position, cost_bps=3 * study.config["cost_bps"])["periods"]["test"],
            }
        entries.append(entry)

    bench = next(e for e in entries if e["id"] == "buy_and_hold")
    others = sorted((e for e in entries if e["id"] != "buy_and_hold"), key=lambda e: -e["periods"]["validation"]["sharpe"])
    for e in others:
        t, b, p = e["periods"]["test"], bench["periods"]["test"], e["vs_benchmark"]["test"]["p_value_sharpe_not_better"]
        e["verdict"] = ("beat" if p < 0.10 else "ahead") if t["sharpe"] > b["sharpe"] else "behind"
        e["verdict_text"] = _versus_text(t, b)
    bench["verdict"], bench["verdict_text"] = "benchmark", f"In the test period it had an expected return of {report.pct(bench['periods']['test']['mean_annual'])} a year with a standard deviation of {report.pct(bench['periods']['test']['std_annual'])}."

    # The pick is made on validation alone. If nothing beat buy-and-hold there, the pick is buy-and-hold.
    qualified = [e for e in others if e["periods"]["validation"]["sharpe"] > bench["periods"]["validation"]["sharpe"]]
    pick = qualified[0] if qualified else bench
    years = lambda name: bench["periods"][name]["days"] / backtest.TRADING_DAYS  # noqa: E731
    hurdle = {name: backtest.luck_hurdle(study.trials, years(name)) for name in ("validation", "test")}
    ahead = [e for e in others if e["verdict"] != "behind"]
    proven = [e for e in others if e["verdict"] == "beat"]
    if pick is bench:
        headline = f"No strategy beat buy-and-hold in the validation period, so the pick is buy-and-hold. {bench['verdict_text']}"
        pick_reason = f"No strategy had a higher validation Sharpe ratio than buy-and-hold ({report.num(bench['periods']['validation']['sharpe'])}), so none was picked."
    else:
        headline = f"The pick is **{pick['title']}** ({pick['params_text']}), chosen on the validation period before the test period was opened. It {report.VERDICTS[pick['verdict']]}. {pick['verdict_text']}"
        pick_reason = f"The pick is the strategy with the highest validation Sharpe ratio that also beat buy-and-hold there: **{pick['title']}**, {report.num(pick['periods']['validation']['sharpe'])} against {report.num(bench['periods']['validation']['sharpe'])}. The best of {study.trials} worthless configurations would be expected to reach about {report.num(hurdle['validation'])} by luck, so {'the pick clears the luck hurdle' if pick['periods']['validation']['sharpe'] > hurdle['validation'] else 'the pick does not clear the luck hurdle and should be read with caution'}."
    headline += f" Across all {len(others)} strategies, {len(ahead)} had a better Sharpe ratio than buy-and-hold out of sample, and {len(proven)} of those by a margin unlikely to be luck (p below 0.10)."

    # The longer record: parameters re-chosen every year on past data only.
    study.emit({"type": "stage", "text": "Walk-forward: re-choosing parameters each year on past data only"})
    walk = walk_forward(study)
    if walk:
        for e in others:
            e["walk_forward"] = walk["families"].get(e["id"])
        wf = [w for w in walk["families"].values()]
        better = [w for w in wf if w["metrics"]["sharpe"] > walk["benchmark"]["sharpe"]]
        sure = [w for w in better if w["vs_benchmark"]["p_value_sharpe_not_better"] < 0.10]
        lead = walk["follow_the_leader"]
        headline += (
            f" On the longer walk-forward record ({walk['window'][0]} to {walk['window'][1]}, {walk['years']} years, parameters re-chosen yearly on past data), "
            f"{len(better)} of {len(wf)} strategy families had a better Sharpe ratio than buy-and-hold ({report.num(walk['benchmark']['sharpe'])}), {len(sure)} of them with p below 0.10 "
            f"(about {max(1, round(0.1 * len(wf)))} would be expected by chance alone). "
            f"Following the best configuration to date each year earned a Sharpe ratio of {report.num(lead['metrics']['sharpe'])}."
        )

    results = {
        "ticker": study.ticker,
        "name": study.profile["name"],
        "description": study.profile.get("description", ""),
        "asset_class": study.profile["asset_class"],
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data": {
            "source": study.price_source,
            "first": study.data.index[0].strftime("%Y-%m-%d"),
            "last": study.data.index[-1].strftime("%Y-%m-%d"),
            "days": len(study.data),
            "has_price_bars": backtest.has_price_bars(study.data),
            "drivers": [d for d in study.driver_info if d["loaded"]],
            "drivers_skipped": [d for d in study.driver_info if not d["loaded"]],
            "cash": study.cash_source,
        },
        "config": study.config,
        "behavior": behavior(study),
        "relationships": relationships(study),
        "trials": study.trials,
        "luck_hurdle": hurdle,
        "walk_forward": {k: v for k, v in walk.items() if k != "families"} if walk else None,
        "pick": pick["id"],
        "pick_reason": pick_reason,
        "headline": headline,
        "strategies": [bench] + others,
    }
    return results, daily


def _versus_text(t: dict, b: dict) -> str:
    return (
        f"In the test period it had an expected return of {report.pct(t['mean_annual'])} a year with a standard deviation of {report.pct(t['std_annual'])} "
        f"(Sharpe {report.num(t['sharpe'])}), against {report.pct(b['mean_annual'])} and {report.pct(b['std_annual'])} (Sharpe {report.num(b['sharpe'])}) for buy-and-hold; "
        f"its worst fall was {report.pct(t['max_drawdown'], 1)} against {report.pct(b['max_drawdown'], 1)}."
    )


# ----------------------------------------------------------------------------------------------
# 4. Package: reports, charts, data, stand-alone code
# ----------------------------------------------------------------------------------------------

SCRIPT = '''"""{title} on {ticker}: the complete back-test, stand-alone.

    python strategy.py

Reads the historical data in ../../data, computes this strategy's daily position with the code in
../../code, back-tests it, prints the statistics for each period next to buy-and-hold, and writes
returns.csv and metrics.json here. Needs pandas, numpy and scikit-learn.

The strategy: {idea}
"""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))

import backtest  # noqa: E402  the engine: positions -> returns -> statistics
import strategies  # noqa: E402  the strategy library

# The strategy and its parameters, frozen as they were chosen in the study.
SPEC = {spec}

# The study's settings: trading cost and the train / validation / test dates.
study = json.loads((ROOT / "study.json").read_text())

# The historical data.
data = backtest.load_prices(ROOT / "data" / "prices.csv")
drivers = pd.read_csv(ROOT / "data" / "drivers.csv", parse_dates=["date"]).set_index("date") if (ROOT / "data" / "drivers.csv").exists() else None
cash = pd.read_csv(ROOT / "data" / "cash.csv", parse_dates=["date"]).set_index("date")["cash"] if (ROOT / "data" / "cash.csv").exists() else None

# 1. The position for every day, each one using data up to that day's close only.
position = strategies.compute(SPEC, data, drivers)

# 2. The back-test: the position decided at one close earns the next day's return, minus costs.
result = backtest.evaluate(data, position, study, cash)
benchmark = backtest.evaluate(data, strategies.compute({{"family": "buy_and_hold", "params": {{}}}}, data, drivers), study, cash)

# 3. The statistics.
print(f"{{'period':<12}}{{'':<14}}{{'mean daily':>12}}{{'std daily':>11}}{{'mean annual':>13}}{{'std annual':>12}}{{'Sharpe':>8}}{{'cumulative':>12}}{{'max drawdown':>14}}")
for period in ("train", "validation", "test"):
    for label, m in (("strategy", result["periods"][period]), ("buy and hold", benchmark["periods"][period])):
        print(f"{{period:<12}}{{label:<14}}{{m['mean_daily']:>12.5%}}{{m['std_daily']:>11.4%}}{{m['mean_annual']:>13.2%}}{{m['std_annual']:>12.2%}}{{m['sharpe']:>8.2f}}{{m['cumulative_return']:>12.1%}}{{m['max_drawdown']:>14.1%}}")

result["daily"].to_csv(HERE / "returns.csv")
(HERE / "metrics.json").write_text(json.dumps(result["periods"], indent=1))
'''


def package(study: Study, results: dict, daily: dict, notes: dict | None = None) -> Path:
    """Write the study to runs/<TICKER>_<time>/ and zip it."""
    study.emit({"type": "stage", "text": "Writing reports, charts, data and stand-alone code"})
    run = RUNS / f"{study.ticker}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    for folder in ("data", "code", "charts", "strategies"):
        (run / folder).mkdir(parents=True, exist_ok=True)

    # Data and code: everything a stranger needs to re-run the study.
    study.data.to_csv(run / "data" / "prices.csv")
    if study.drivers is not None:
        study.drivers.to_csv(run / "data" / "drivers.csv")
    if study.cash is not None:
        study.cash.to_frame("cash").to_csv(run / "data" / "cash.csv")
    for name in ("backtest.py", "strategies.py", "pipeline.py", "report.py", "market_data.py", "run.py"):
        shutil.copy(HERE / name, run / "code" / name)
    (run / "study.json").write_text(json.dumps({"ticker": study.ticker, **study.config}, indent=1))
    for s in results["strategies"]:
        folder = run / "strategies" / s["id"]
        folder.mkdir(exist_ok=True)
        (folder / "strategy.py").write_text(SCRIPT.format(title=s["title"], ticker=study.ticker, idea=s["idea"], spec=json.dumps(s["spec"], indent=4)))

    # Run every stand-alone script and check that it reproduces the study's numbers.
    def reproduce(s: dict) -> str | None:
        folder = run / "strategies" / s["id"]
        done = subprocess.run([sys.executable, "strategy.py"], cwd=folder, capture_output=True, text=True, env={**os.environ, "STRATEGY_LAB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
        if done.returncode != 0:
            return f"{s['id']}: the script failed ({done.stderr.strip().splitlines()[-1][:200] if done.stderr.strip() else 'no output'})"
        again = json.loads((folder / "metrics.json").read_text())["test"]
        gap = max(abs(again[k] - s["periods"]["test"][k]) for k in ("mean_daily", "std_daily", "cumulative_return", "max_drawdown"))
        s["reproduced"] = bool(gap < 1e-9)
        return None if gap < 1e-9 else f"{s['id']}: differs by {gap:.2e}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        problems = [p for p in pool.map(reproduce, results["strategies"]) if p]
    results["reproduction"] = (
        f"All {len(results['strategies'])} stand-alone scripts were run after the study and reproduced the reported test-period numbers exactly."
        if not problems else "Reproduction check found differences: " + "; ".join(problems) + "."
    )  # fmt: skip

    # Charts.
    periods, by_id = study.config["periods"], {s["id"]: s for s in results["strategies"]}
    shown = ["buy_and_hold"] + ([results["pick"]] if results["pick"] != "buy_and_hold" else [])
    shown += [s["id"] for s in results["strategies"] if s["id"] not in shown][: 5 - len(shown) + 1]
    curves = {by_id[i]["title"]: report.growth(daily[i]) for i in shown}
    report.chart_growth(curves, periods, run / "charts" / "growth.png", f"{study.ticker}: growth of 1 unit, each strategy against buy-and-hold (log scale)")
    report.chart_drawdown(dict(list(curves.items())[:3]), periods, run / "charts" / "drawdown.png", f"{study.ticker}: fall from the previous peak")
    points = [{"label": s["title"], "risk": s["periods"]["test"]["std_annual"], "return": s["periods"]["test"]["mean_annual"], "benchmark": s["id"] == "buy_and_hold", "pick": s["id"] == results["pick"]} for s in results["strategies"]]
    report.chart_risk_return(points, run / "charts" / "risk_return.png", f"{study.ticker}: risk and return out of sample (test period)")

    # Reports: one per strategy, and the study's main report.
    notes = notes or {}
    bench = by_id["buy_and_hold"]
    for s in results["strategies"]:
        folder = run / "strategies" / s["id"]
        report.chart_strategy(daily[s["id"]], daily["buy_and_hold"], periods, folder / "equity.png", f"{s['title']} on {study.ticker}: growth of 1 unit (log scale)")
        text = report.strategy_report(results, s, bench, notes.get(s["id"], ""))
        (folder / "report.md").write_text(text)
        (folder / "report.html").write_text(report.to_html(text, f"{s['title']} on {study.ticker}"))
    text = report.overall_report(results, notes)
    (run / "report.md").write_text(text)
    (run / "report.html").write_text(report.to_html(text, f"{study.ticker}: trading strategy study"))
    (run / "results.json").write_text(json.dumps(results, indent=1))
    (run / "README.md").write_text(
        f"# {study.ticker} strategy study, {results['generated']}\n\n"
        "- `report.html` (or `report.md`): the main report. Start here.\n"
        "- `strategies/<name>/report.html`: one report per strategy, with `strategy.py`, `returns.csv` and `metrics.json` beside it.\n"
        "- `data/`: the historical data. `code/`: the back-testing engine and the strategy library.\n"
        "- `results.json`: every number, machine-readable.\n\n"
        "To reproduce a strategy: `pip install pandas numpy scikit-learn`, then `python strategies/<name>/strategy.py`.\n"
    )
    with zipfile.ZipFile(run.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(run.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(run.parent))
    study.emit({"type": "stage", "text": f"Done: {run.name}"})
    return run


def run_study(query: str, cost_bps: float = 2.0, start: str = "2000-01-01", families: list[str] | None = None, drivers: list[str] | None = None, emit=lambda event: None) -> tuple[dict, Path]:
    """The whole study with the default slate: no language model involved."""
    study = prepare(query, cost_bps, start, drivers, emit)
    finalists = select(study, default_slate(study, families))
    results, daily = finalize(study, finalists)
    return results, package(study, results, daily)


def current_signals(ticker: str, emit=lambda event: None) -> dict:
    """What each strategy of the latest study on `ticker` says today, on freshly downloaded data.

    This is the 'execution' step, on paper: it re-computes every chosen strategy's position with
    the newest prices. It places no orders.
    """
    runs = sorted(RUNS.glob(f"{ticker.upper()}_*/results.json"))
    if not runs:
        raise ValueError(f"No study of {ticker.upper()} found in {RUNS}. Run one first: uv run run.py {ticker.upper()}")
    results = json.loads(runs[-1].read_text())
    study = prepare(ticker, results["config"]["cost_bps"], results["data"]["first"], [d["name"] for d in results["data"]["drivers"]], emit)
    rows = []
    for s in results["strategies"]:
        position = study.position(s["spec"])
        changed = position[position.diff().abs() > 1e-9]
        rows.append({
            "strategy": s["title"],
            "id": s["id"],
            "position": float(position.iloc[-1]),
            "previous_position": float(position.iloc[-2]),
            "since": (changed.index[-1] if len(changed) else position.index[0]).strftime("%Y-%m-%d"),
            "is_pick": s["id"] == results["pick"],
        })  # fmt: skip
    return {"ticker": study.ticker, "as_of": study.data.index[-1].strftime("%Y-%m-%d"), "study": runs[-1].parent.name, "price_source": study.price_source, "signals": rows}
