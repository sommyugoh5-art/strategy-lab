"""Turns a study's results into charts and written reports.

Every number in a report is read from the results the engine computed. The wording around the
numbers is built here from rules ("lower drawdown than buy-and-hold" is written only when the
numbers say so), so a report can never claim something its own tables contradict.
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files: no screen needed, on a laptop or a server
import markdown as markdown_lib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Chart colours: a fixed order, checked for colour-blind separation. Buy-and-hold is always grey.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
BENCHMARK, SURFACE, INK, SECONDARY, MUTED, GRID = "#52514e", "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e6e5e0"


# ----------------------------------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------------------------------


def pct(x, digits=2) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def num(x, digits=2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def metrics_row(label: str, m: dict) -> list:
    return [
        label, pct(m["mean_daily"], 4), pct(m["std_daily"], 3), pct(m["mean_annual"]), pct(m["std_annual"]), num(m["sharpe"]),
        pct(m["cagr"]), pct(m["cumulative_return"], 1), pct(m["max_drawdown"], 1), pct(m.get("exposure"), 0), m.get("trades", "n/a"),
    ]  # fmt: skip


METRICS_HEADER = [
    "Strategy", "Mean daily return", "Std daily", "Expected return (annual)", "Std (annual)", "Sharpe",
    "Compound return (annual)", "Cumulative return", "Max drawdown", "Time invested", "Trades",
]  # fmt: skip


# ----------------------------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------------------------


def _style(ax, title: str):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _shade_periods(ax, periods: dict):
    """Mark where validation and test begin, so the eye can separate in-sample from out-of-sample."""
    top = ax.get_ylim()[1]
    for name, tint in (("validation", "#f1f0ec"), ("test", "#e6e5e0")):
        start, end = pd.Timestamp(periods[name][0]), pd.Timestamp(periods[name][1])
        ax.axvspan(start, end, color=tint, zorder=0, linewidth=0)
        ax.text(start, top, f" {name}", va="top", ha="left", fontsize=8, color=SECONDARY)
    ax.text(pd.Timestamp(periods["train"][0]), top, " train", va="top", ha="left", fontsize=8, color=SECONDARY)


def _end_labels(ax, ends: list[tuple], log: bool):
    """Label each line at its right end, nudged apart so labels never sit on top of each other."""
    lo, hi = ax.get_ylim()
    place = (lambda v: np.log(v)) if log else (lambda v: v)
    back = (lambda v: np.exp(v)) if log else (lambda v: v)
    gap = (place(hi) - place(lo)) * 0.045
    last = -np.inf
    for value, text, x in sorted(ends):
        y = max(place(value), last + gap)
        ax.annotate(text, (x, back(y)), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK, annotation_clip=False)
        last = y


def _growth_ticks(ax):
    """Readable tick marks on a log axis: 0.5, 0.75, 1, 1.5, 2, 3, ... inside the plotted range."""
    lo, hi = ax.get_ylim()
    nice = [v for v in (0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000) if lo <= v <= hi]
    ax.set_yticks(nice)
    ax.set_yticks([], minor=True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def growth(daily: pd.DataFrame) -> pd.Series:
    """What 1 unit grows to."""
    return (1 + daily["strategy"]).cumprod()


def chart_growth(curves: dict[str, pd.Series], periods: dict, path: Path, title: str):
    """Growth of 1 for buy-and-hold (grey, first) and up to five strategies. Log scale, so equal
    slopes mean equal rates of return."""
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=SURFACE)
    ends = []
    for i, (label, curve) in enumerate(curves.items()):
        color = BENCHMARK if i == 0 else SERIES[(i - 1) % len(SERIES)]
        ax.plot(curve.index, curve.values, color=color, linewidth=2 if i else 1.6, linestyle="-" if i else (0, (4, 2)), label=label)
        ends.append((float(curve.iloc[-1]), f"{label}  {curve.iloc[-1]:.2f}", curve.index[-1]))
    ax.set_yscale("log")
    _growth_ticks(ax)
    _style(ax, title)
    _shade_periods(ax, periods)
    _end_labels(ax, ends, log=True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, frameon=False, fontsize=8, labelcolor=SECONDARY)
    fig.subplots_adjust(right=0.74, bottom=0.2)
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def chart_drawdown(curves: dict[str, pd.Series], periods: dict, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(10, 3.6), facecolor=SURFACE)
    for i, (label, curve) in enumerate(curves.items()):
        drawdown = curve / curve.cummax() - 1
        color = BENCHMARK if i == 0 else SERIES[(i - 1) % len(SERIES)]
        ax.plot(drawdown.index, drawdown.values * 100, color=color, linewidth=1.6, linestyle="-" if i else (0, (4, 2)), label=f"{label} (worst {drawdown.min() * 100:.1f}%)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    _style(ax, title)
    _shade_periods(ax, periods)
    ax.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=SECONDARY)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def chart_risk_return(points: list[dict], path: Path, title: str):
    """Each strategy as a dot: risk across, return up. Up and to the left is better."""
    fig, ax = plt.subplots(figsize=(7.5, 5), facecolor=SURFACE)
    for p in points:
        color = BENCHMARK if p["benchmark"] else SERIES[0] if p["pick"] else MUTED
        ax.scatter(p["risk"] * 100, p["return"] * 100, s=70 if (p["benchmark"] or p["pick"]) else 40, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
    xs, ys = [p["risk"] * 100 for p in points], [p["return"] * 100 for p in points]
    ax.set_xlim(min(xs) - 0.12 * (max(xs) - min(xs) + 0.5), max(xs) + 0.3 * (max(xs) - min(xs) + 0.5))
    ax.set_ylim(min(ys) - 0.1 * (max(ys) - min(ys) + 0.5), max(ys) + 0.1 * (max(ys) - min(ys) + 0.5))
    fig.canvas.draw()
    placed = []  # boxes of labels already drawn, in pixels, so the next label can avoid them
    for p in sorted(points, key=lambda p: -(p["benchmark"] or p["pick"])):
        x, y = ax.transData.transform((p["risk"] * 100, p["return"] * 100))
        width, height = 6.6 * len(p["label"]), 14
        for dx, dy, align in ((9, 5, "left"), (9, -13, "left"), (-9, 5, "right"), (-9, -13, "right"), (9, 20, "left"), (9, -28, "left")):
            left = x + dx * 1.4 if align == "left" else x + dx * 1.4 - width
            box = (left, y + dy * 1.4 - 3, left + width, y + dy * 1.4 + height)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                break
        placed.append(box)
        ax.annotate(p["label"], (p["risk"] * 100, p["return"] * 100), xytext=(dx, dy), textcoords="offset points", ha=align, fontsize=7.5, color=INK if (p["benchmark"] or p["pick"]) else SECONDARY)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax.set_xlabel("Standard deviation of returns, annualised", fontsize=8, color=SECONDARY)
    ax.set_ylabel("Expected return, annualised", fontsize=8, color=SECONDARY)
    _style(ax, title)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def chart_strategy(daily: pd.DataFrame, benchmark: pd.DataFrame, periods: dict, path: Path, title: str):
    """One strategy against buy-and-hold, with the share of capital it held underneath."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.6), facecolor=SURFACE, sharex=True, gridspec_kw={"height_ratios": [3.2, 1]})
    mine, theirs = growth(daily), growth(benchmark)
    top.plot(theirs.index, theirs.values, color=BENCHMARK, linewidth=1.6, linestyle=(0, (4, 2)), label="Buy and hold")
    top.plot(mine.index, mine.values, color=SERIES[0], linewidth=2, label="Strategy")
    top.set_yscale("log")
    _growth_ticks(top)
    _style(top, title)
    _shade_periods(top, periods)
    _end_labels(top, [(float(theirs.iloc[-1]), f"Buy and hold  {theirs.iloc[-1]:.2f}", theirs.index[-1]), (float(mine.iloc[-1]), f"Strategy  {mine.iloc[-1]:.2f}", mine.index[-1])], log=True)
    top.legend(loc="lower right", ncol=2, frameon=False, fontsize=8, labelcolor=SECONDARY)
    bottom.fill_between(daily.index, 0, daily["held"].values * 100, step="post", color=SERIES[0], alpha=0.35, linewidth=0)
    bottom.set_ylim(0, 105)
    bottom.set_yticks([0, 50, 100])
    bottom.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    _style(bottom, "Share of capital invested")
    fig.subplots_adjust(right=0.8, hspace=0.3)
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Words built from the numbers
# ----------------------------------------------------------------------------------------------

VERDICTS = {
    "benchmark": "the benchmark",
    "beat": "beat buy-and-hold in the test period, and the gap is unlikely to be luck",
    "ahead": "finished ahead of buy-and-hold in the test period on return per unit of risk, but the gap is within what luck alone produces",
    "behind": "did not beat buy-and-hold in the test period",
}

GENERAL_LIMITS = [
    "This is one security over one stretch of history. The future can differ from every period tested here.",
    "The test period is short. A few years of daily returns cannot separate a small real edge from luck, which is why the p-values matter more than the ranking.",
    "Trades are assumed to fill at the closing price for a fixed cost. Real fills move the price, and an ETF can trade away from the value of its holdings in stressed markets.",
    "Prices are adjusted for dividends, so results are total returns before taxes. A strategy that trades often pays more tax than buy-and-hold.",
    "Many configurations were tried. The validation winner benefits from that search, which is why the test period was kept untouched until the end.",
]


def conclusions(s: dict, bench: dict, r_walk: dict | None = None) -> dict:
    """Strengths, weaknesses and limitations of one strategy, each stated only if the numbers support it."""
    t, b, v = s["periods"]["test"], bench["periods"]["test"], s["periods"]["validation"]
    strengths, weaknesses = [], []
    if s["id"] == "buy_and_hold":
        return {
            "strengths": ["No decisions, no trading costs after the first purchase, and no risk of a model going wrong.", f"Captures the full return of the asset: {pct(t['mean_annual'])} a year expected in the test period."],
            "weaknesses": [f"Takes every loss in full: a worst fall of {pct(t['max_drawdown'], 1)} in the test period and {pct(s['periods']['full']['max_drawdown'], 1)} over the whole history."],
            "limitations": s["limits"],
        }
    cmp = s["vs_benchmark"]["test"]
    if t["sharpe"] > b["sharpe"]:
        strengths.append(f"More return per unit of risk out of sample: a Sharpe ratio of {num(t['sharpe'])} against {num(b['sharpe'])} for buy-and-hold.")
    else:
        weaknesses.append(f"Less return per unit of risk out of sample: a Sharpe ratio of {num(t['sharpe'])} against {num(b['sharpe'])} for buy-and-hold.")
    if t["cagr"] > b["cagr"]:
        strengths.append(f"Higher out-of-sample return: {pct(t['cagr'])} a year compounded against {pct(b['cagr'])}.")
    else:
        weaknesses.append(f"Lower out-of-sample return: {pct(t['cagr'])} a year compounded against {pct(b['cagr'])}.")
    if t["max_drawdown"] > 0.8 * b["max_drawdown"]:
        strengths.append(f"Shallower worst loss out of sample: {pct(t['max_drawdown'], 1)} against {pct(b['max_drawdown'], 1)}.")
    if t["std_annual"] < 0.8 * b["std_annual"]:
        strengths.append(f"Lower volatility: {pct(t['std_annual'])} a year against {pct(b['std_annual'])}.")
    if t["sharpe"] > b["sharpe"] and cmp["p_value_sharpe_not_better"] >= 0.10:
        weaknesses.append(f"The gap to buy-and-hold is not distinguishable from luck (bootstrap p-value {num(cmp['p_value_sharpe_not_better'])}; below 0.10 would be evidence).")
    if v["sharpe"] - t["sharpe"] > 0.5:
        weaknesses.append(f"Performance decayed after selection: Sharpe {num(v['sharpe'])} in validation, {num(t['sharpe'])} in test. Part of the validation result was luck or specific to that period.")
    if t.get("trades", 0) < 10:
        weaknesses.append(f"Only {t.get('trades', 0)} trades in the test period: the evidence is thin.")
    if t.get("exposure", 1) < 0.5:
        weaknesses.append(f"Invested only {pct(t['exposure'], 0)} of the time in the test period, so it misses much of any rally.")
    late, costly = s["robustness"]["one_day_late"], s["robustness"]["triple_costs"]
    if t["sharpe"] - late["sharpe"] > 0.3:
        weaknesses.append(f"Sensitive to timing: trading one day late cuts the test Sharpe ratio from {num(t['sharpe'])} to {num(late['sharpe'])}.")
    elif t["sharpe"] > 0:
        strengths.append(f"Not sensitive to timing: trading one day late leaves the test Sharpe ratio at {num(late['sharpe'])} (from {num(t['sharpe'])}).")
    if t["sharpe"] - costly["sharpe"] > 0.3:
        weaknesses.append(f"Sensitive to costs: at three times the assumed trading cost the test Sharpe ratio falls to {num(costly['sharpe'])}.")
    w = s.get("walk_forward")
    if w and r_walk:
        wm, wb, p = w["metrics"], r_walk["benchmark"], w["vs_benchmark"]["p_value_sharpe_not_better"]
        span = f"the {r_walk['years']}-year walk-forward record ({r_walk['window'][0]} to {r_walk['window'][1]})"
        if wm["sharpe"] > wb["sharpe"] and p < 0.10:
            strengths.append(f"Over {span} it beat buy-and-hold by a margin unlikely to be luck: Sharpe {num(wm['sharpe'])} against {num(wb['sharpe'])} (p-value {num(p)}), worst fall {pct(wm['max_drawdown'], 1)} against {pct(wb['max_drawdown'], 1)}.")
        elif wm["sharpe"] > wb["sharpe"]:
            strengths.append(f"Over {span} it was ahead of buy-and-hold, Sharpe {num(wm['sharpe'])} against {num(wb['sharpe'])}, though not by enough to rule out luck (p-value {num(p)}). Worst fall {pct(wm['max_drawdown'], 1)} against {pct(wb['max_drawdown'], 1)}.")
        else:
            weaknesses.append(f"Over {span} it also trailed buy-and-hold: Sharpe {num(wm['sharpe'])} against {num(wb['sharpe'])}.")
        if wm["max_drawdown"] > 0.6 * wb["max_drawdown"] and wm["sharpe"] <= wb["sharpe"]:
            strengths.append(f"It did cut the worst fall over that record: {pct(wm['max_drawdown'], 1)} against {pct(wb['max_drawdown'], 1)}.")
    return {"strengths": strengths or ["None that the out-of-sample numbers support."], "weaknesses": weaknesses or ["None beyond the general limitations below."], "limitations": s["limits"]}


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _procedure(r: dict) -> str:
    p, d = r["config"]["periods"], r["data"]
    drivers = ", ".join(f"{x['name']} ({x['source']})" for x in d["drivers"]) or "none loaded"
    return f"""**Data.** Daily prices for {r['ticker']} from {d['first']} to {d['last']} ({d['days']:,} trading days), from {d['source']}, adjusted for dividends and splits so that price changes are total returns. {"Open, high, low and close are available." if d["has_price_bars"] else "Only closing prices are available in this data, so strategies that read the day's high and low use the close instead."} Related markets (drivers): {drivers}. Idle cash earns: {d['cash']}.

**Three periods, in time order.**

{table(["Period", "From", "To", "Used for"], [["Train", p["train"][0], p["train"][1], "tuning rule parameters; first fitting of the learned models"], ["Validation", p["validation"][0], p["validation"][1], "tuning the learned models; ranking strategies; choosing the pick"], ["Test", p["test"][0], p["test"][1], "nothing, until the end: the out-of-sample result"]])}

**Rules of the back-test.**

- *No look-ahead.* A position decided with the close of day $t$ earns the return of day $t+1$: $r^{{\\text{{strategy}}}}_{{t+1}} = w_t \\, r_{{t+1}} + (1 - w_t)\\, r^{{\\text{{cash}}}}_{{t+1}} - c\\,|w_t - w_{{t-1}}|$, where $w_t \\in [0, 1]$ is the share of capital invested and $c$ is the trading cost.
- *Look-ahead audit.* Each strategy is re-run on history cut short at three dates. Its positions before each cut must be identical to the full run; if they differ, it used future data. All strategies in this report passed unless stated.
- *Costs.* {r['config']['cost_bps']:g} basis points (hundredths of a percent) of the amount traded, on every change of position.
- *Learned models* are re-fitted through time on past data only (walk-forward), and predict only days they have not been trained on.
- *Expected return and standard deviation* are the mean and standard deviation of daily returns; annual values are the mean times 252 and the standard deviation times $\\sqrt{{252}}$. The Sharpe ratio is the annual mean return above cash divided by the annual standard deviation.
- *Luck check.* The strategy's edge over buy-and-hold is re-drawn 2,000 times from the test period in 21-day blocks. The p-value is the share of draws in which the strategy's Sharpe ratio is not better.
- *Search check.* {r['trials']} configurations were tried. The best of that many worthless strategies would be expected to show a Sharpe ratio of about {num(r['luck_hurdle']['validation'])} in the validation period by luck alone."""


def strategy_report(r: dict, s: dict, bench: dict, notes: str = "") -> str:
    """The report for one strategy: problem, method, data and procedure, results, conclusions."""
    c = conclusions(s, bench, r.get("walk_forward"))
    rows = []
    for period in ("train", "validation", "test"):
        rows.append(metrics_row(f"**{period.capitalize()}**: strategy", s["periods"][period]))
        if s["id"] != "buy_and_hold":
            rows.append(metrics_row(f"{period.capitalize()}: buy and hold", bench["periods"][period]))
    alternatives = ""
    if s.get("alternatives"):
        alt_rows = [[a["params"], num(a["score"])] for a in s["alternatives"]]
        alternatives = f"\n\nParameters were chosen on the {s['selected_on']} period only, from {s['tried']} candidates. The best five, by Sharpe ratio in that period:\n\n{table(['Parameters', 'Sharpe in ' + s['selected_on']], alt_rows)}"
    members = ""
    if s["family"] == "ensemble":
        members = "\n\nMembers: " + "; ".join(s["member_titles"]) + ". They are the three best strategies in the validation period."
    versus = ""
    if s["id"] != "buy_and_hold":
        cmp = s["vs_benchmark"]["test"]
        late, costly = s["robustness"]["one_day_late"], s["robustness"]["triple_costs"]
        versus = f"""

**Against buy-and-hold in the test period.** Expected return {pct(cmp['excess_return_annual'])} a year {"above" if cmp['excess_return_annual'] >= 0 else "below"} buy-and-hold (90% interval {pct(cmp['excess_return_annual_ci90'][0])} to {pct(cmp['excess_return_annual_ci90'][1])}). Sharpe ratio {"higher" if cmp['sharpe_gap'] >= 0 else "lower"} by {num(abs(cmp['sharpe_gap']))} (90% interval {num(cmp['sharpe_gap_ci90'][0])} to {num(cmp['sharpe_gap_ci90'][1])}); p-value {num(cmp['p_value_sharpe_not_better'])}. Correlation with buy-and-hold: {num(cmp['correlation'])}.

**Robustness in the test period.** Trading one day late: Sharpe {num(late['sharpe'])}, expected return {pct(late['mean_annual'])}. At three times the trading cost: Sharpe {num(costly['sharpe'])}, expected return {pct(costly['mean_annual'])}.

**Look-ahead audit:** {"passed" if s['audit']['passed'] else "FAILED"} (history cut at {", ".join(s['audit']['cut_dates'])}; largest difference in positions {s['audit']['largest_difference']:.1e})."""
        w, rw = s.get("walk_forward"), r.get("walk_forward")
        if w and rw:
            versus += f"""

**A longer out-of-sample record (walk-forward).** From {rw['window'][0]} to {rw['window'][1]} ({rw['years']} years), the parameters were re-chosen once a year using only the data available on that day, then traded for the following year. That record: expected return {pct(w['metrics']['mean_annual'])} a year, standard deviation {pct(w['metrics']['std_annual'])}, Sharpe {num(w['metrics']['sharpe'])}, worst fall {pct(w['metrics']['max_drawdown'], 1)}. Buy-and-hold over the same days: {pct(rw['benchmark']['mean_annual'])}, {pct(rw['benchmark']['std_annual'])}, Sharpe {num(rw['benchmark']['sharpe'])}, worst fall {pct(rw['benchmark']['max_drawdown'], 1)}. P-value that the strategy's Sharpe ratio is not better: {num(w['vs_benchmark']['p_value_sharpe_not_better'])}. The yearly choice settled on {w['distinct_choices']} different parameter set{"s" if w['distinct_choices'] != 1 else ""} over the record."""
    note_block = f"\n\n### Analyst notes (written by the AI from the tables above)\n\n{notes}" if notes else ""
    return f"""# {s['title']} on {r['ticker']}

*{r['name']} · generated {r['generated']} · data through {r['data']['last']}*

**In one line:** this strategy {VERDICTS[s['verdict']]}. {s['verdict_text']}

## 1. The trading problem and objectives

The question is whether a rule for when to hold {r['ticker']} and when to hold cash can do better than simply holding it. "Better" means a higher expected return for the risk taken, or the same return with smaller losses along the way, measured on data the strategy was not built on. The benchmark is buy-and-hold: stay fully invested throughout.

Each day the strategy chooses a position $w_t$ between 0 (all cash) and 1 (fully invested), using only information available at that day's close.

## 2. The strategy and its method

**Kind:** {s['kind']}.

{s['idea']}

$$
{s['formula']}
$$

**Chosen parameters:** {s['params_text'] or "none"}.{alternatives}{members}

## 3. The data and the back-testing procedure

{_procedure(r)}

## 4. Results

![Growth of 1 unit: strategy against buy-and-hold](equity.png)

{table(METRICS_HEADER, rows)}

The test rows are the out-of-sample result. Train and validation rows show how the strategy looked while it was being built.{versus}

**What it says today ({s['current']['as_of']}):** hold {pct(s['current']['position'], 0)} of capital in {r['ticker']}{"" if s['id'] == 'buy_and_hold' else f", unchanged since {s['current']['since']}"}.

## 5. Conclusions

**Strengths**

{_bullets(c['strengths'])}

**Weaknesses**

{_bullets(c['weaknesses'])}

**Limitations of this kind of strategy**

{_bullets(c['limitations'])}

**Limitations of any back-test**

{_bullets(GENERAL_LIMITS)}{note_block}

## Files

- `strategy.py`: the complete, stand-alone code. Run `python strategy.py` in this folder to reproduce every number above.
- `returns.csv`: the daily position, asset return, cost and strategy return.
- `metrics.json`: the statistics by period.
- `../../data/`: the historical data used. `../../code/`: the engine and the strategy library.

*Research and education only. Not investment advice.*
"""


def overall_report(r: dict, notes: dict | None = None) -> str:
    """The study's main report: every strategy side by side."""
    notes = notes or {}
    strategies = r["strategies"]
    bench = next(s for s in strategies if s["id"] == "buy_and_hold")
    pick = next(s for s in strategies if s["id"] == r["pick"])
    b = r["behavior"]

    def results_table(period: str) -> str:
        return table(METRICS_HEADER, [metrics_row(("**" + s["title"] + "**") if s["id"] == r["pick"] else s["title"], s["periods"][period]) for s in strategies])

    method_rows = [[s["title"], s["kind"], s["params_text"] or "none", f"{s['selected_on']} ({s['tried']} tried)" if s["tried"] > 1 else "fixed", f"[report](strategies/{s['id']}/report.html) · [code](strategies/{s['id']}/strategy.py)"] for s in strategies]
    versus_rows = [
        [s["title"], pct(s["vs_benchmark"]["test"]["excess_return_annual"]), f"{pct(s['vs_benchmark']['test']['excess_return_annual_ci90'][0])} to {pct(s['vs_benchmark']['test']['excess_return_annual_ci90'][1])}", num(s["vs_benchmark"]["test"]["sharpe_gap"]), num(s["vs_benchmark"]["test"]["p_value_sharpe_not_better"]), s["verdict"]]
        for s in strategies if s["id"] != "buy_and_hold"
    ]  # fmt: skip
    robust_rows = [[s["title"], num(s["periods"]["test"]["sharpe"]), num(s["robustness"]["one_day_late"]["sharpe"]), num(s["robustness"]["triple_costs"]["sharpe"]), "passed" if s["audit"]["passed"] else "FAILED"] for s in strategies if s["id"] != "buy_and_hold"]
    today_rows = [[s["title"], pct(s["current"]["position"], 0), s["current"]["since"]] for s in strategies]
    relationship = ""
    if r["relationships"]:
        rel_rows = [[x["driver"], num(x["same_day_correlation"]), num(x["lead_correlation_21d"])] for x in r["relationships"]]
        relationship = f"\n\n**Related markets (train period).** Same-day correlation shows what moves with {r['ticker']}; the lead correlation shows whether the driver's last month says anything about {r['ticker']}'s next month.\n\n{table(['Driver', 'Same-day correlation', 'Driver past 21 days vs ' + r['ticker'] + ' next 21 days'], rel_rows)}"
    conclusion_blocks = []
    for s in strategies:
        c = conclusions(s, bench, r.get("walk_forward"))
        extra = f"\n\n*Analyst note:* {notes[s['id']]}" if notes.get(s["id"]) else ""
        conclusion_blocks.append(f"### {s['title']}\n\nThis strategy {VERDICTS[s['verdict']]}.\n\n**Strengths**\n\n{_bullets(c['strengths'])}\n\n**Weaknesses**\n\n{_bullets(c['weaknesses'])}\n\n**Limitations**\n\n{_bullets(c['limitations'])}{extra}")
    walk_section = ""
    rw = r.get("walk_forward")
    if rw:
        def walk_row(label, w, vs=None):
            m = w
            return [label, pct(m["mean_annual"]), pct(m["std_annual"]), num(m["sharpe"]), pct(m["cagr"]), pct(m["max_drawdown"], 1), pct(m.get("exposure"), 0),
                    pct(vs["excess_return_annual"]) if vs else "", num(vs["p_value_sharpe_not_better"]) if vs else ""]
        walk_rows = [walk_row("Buy and hold", rw["benchmark"])]
        walk_rows += [walk_row(s["title"], s["walk_forward"]["metrics"], s["walk_forward"]["vs_benchmark"]) for s in strategies if s.get("walk_forward")]
        walk_rows.append(walk_row("*Follow the leader (any family)*", rw["follow_the_leader"]["metrics"], rw["follow_the_leader"]["vs_benchmark"]))
        walk_section = f"""### 5.3b A longer out-of-sample record: walk-forward ({rw['window'][0]} to {rw['window'][1]}, {rw['years']} years)

The test period is short. This record is longer: once a year, each family's parameters are re-chosen using only the data available on that day, then traded for the next year. Every day in it is out of sample, and it spans more kinds of market than the test period. "Follow the leader" trades, each year, the single best configuration so far from any family (or buy-and-hold if nothing has beaten it): a test of the selection process itself.

{table(["Strategy", "Expected return (annual)", "Std (annual)", "Sharpe", "Compound return (annual)", "Max drawdown", "Time invested", "Return vs buy-and-hold", "p-value"], walk_rows)}

Read the p-values with the number of strategies in mind: among {len(walk_rows) - 2} families that were all worthless, about {max(1, round(0.1 * (len(walk_rows) - 2)))} would still show a p-value below 0.10 by chance.

"""
    research = f"\n\n### Research notes (written by the AI agents)\n\n{notes['research']}" if notes.get("research") else ""
    summary = f"\n\n### Analyst summary (written by the AI from the tables)\n\n{notes['summary']}" if notes.get("summary") else ""
    description = f"\n\n> {r['description'][:600]}{'…' if len(r['description']) > 600 else ''}" if r.get("description") else ""

    return f"""# {r['ticker']}: trading strategy study

*{r['name']} · {r['asset_class']} · generated {r['generated']} · data through {r['data']['last']}*

**Result.** {r['headline']}

## 1. The trading problem and objectives

Can a rule for when to hold {r['ticker']} and when to hold cash beat simply holding it? This study designs {len(strategies) - 1} strategies of different kinds, back-tests each on historical data without letting it see the future, estimates the expected return and standard deviation of each, and compares them with a buy-and-hold benchmark on a period none of them was built on.

The objective is risk-adjusted: a strategy earns its place by delivering more return per unit of risk than buy-and-hold out of sample, or a similar return with materially smaller losses.

## 2. The security

{r['name']} ({r['ticker']}), classified here as **{r['asset_class']}**.{description}

**How it behaved in the train period** ({b['start']} to {b['end']}; later periods are not looked at when designing strategies):

- Expected return {pct(b['mean_annual'])} a year, standard deviation {pct(b['std_annual'])} a year, worst fall {pct(b['max_drawdown'], 1)}.
- Day-to-day returns have a correlation of {num(b['autocorrelation_1d'])} with the previous day's. {"Positive: moves tend to continue, which favours trend rules." if b['autocorrelation_1d'] > 0.03 else "Negative: moves tend to reverse, which favours mean-reversion rules." if b['autocorrelation_1d'] < -0.03 else "Near zero: yesterday says little about today."}
- Variance ratio at 21 days: {num(b['variance_ratio_21d'])}. {"Above 1: monthly moves are larger than independent days would produce, a sign of trending." if b['variance_ratio_21d'] > 1.1 else "Below 1: monthly moves are smaller than independent days would produce, a sign of mean reversion." if b['variance_ratio_21d'] < 0.9 else "Close to 1: little sign of trending or mean reversion at that horizon."}
- Volatility clusters: the size of today's move has a correlation of {num(b['volatility_clustering'])} with the size of yesterday's. {"Strong, which is what volatility targeting relies on." if b['volatility_clustering'] > 0.15 else "Weak."}{relationship}{research}

## 3. The strategies and methods

{table(["Strategy", "Kind", "Chosen parameters", "Chosen on", "Deliverables"], method_rows)}

Rule parameters were chosen by Sharpe ratio in the train period. Learned models were tuned by Sharpe ratio in the validation period, on predictions for days they had not been trained on. The ensemble averages the three best strategies in validation. Each strategy's own report gives its formula and reasoning.

## 4. The data and the back-testing procedure

{_procedure(r)}

## 5. Results

### 5.1 Out of sample: the test period ({r['config']['periods']['test'][0]} to {r['config']['periods']['test'][1]})

{results_table('test')}

![Risk and return in the test period](charts/risk_return.png)

### 5.2 Is the difference from buy-and-hold real?

{table(["Strategy", "Expected return vs buy-and-hold (annual)", "90% interval", "Sharpe gap", "p-value", "Verdict"], versus_rows)}

A p-value below 0.10 means the strategy's better Sharpe ratio would rarely arise by luck. "ahead" means better in this sample but not distinguishable from luck; "behind" means not better.

### 5.3 Robustness and audit (test period)

{table(["Strategy", "Sharpe", "Sharpe, trading one day late", "Sharpe, triple costs", "Look-ahead audit"], robust_rows)}

{walk_section}### 5.4 How the pick was made: the validation period ({r['config']['periods']['validation'][0]} to {r['config']['periods']['validation'][1]})

{results_table('validation')}

{r['pick_reason']}

### 5.5 In sample: the train period ({r['config']['periods']['train'][0]} to {r['config']['periods']['train'][1]})

{results_table('train')}

### 5.6 Charts

![Growth of 1 unit](charts/growth.png)

![Drawdowns](charts/drawdown.png)

## 6. Conclusions: strengths, weaknesses and limitations

{chr(10).join([chr(10) + block + chr(10) for block in conclusion_blocks])}

### Limitations of the whole study

{_bullets(GENERAL_LIMITS)}{summary}

## 7. What each strategy says today ({pick['current']['as_of']})

{table(["Strategy", "Share of capital in " + r['ticker'], "Unchanged since"], today_rows)}

These are the positions the rules produce on the latest data. They are a back-test's output, not a recommendation.

## 8. Reproducing this study

Everything needed is in this folder:

- `data/`: the historical data (`prices.csv`, `drivers.csv`, `cash.csv`).
- `code/`: the back-testing engine (`backtest.py`) and the strategy library (`strategies.py`).
- `strategies/<name>/`: for each strategy, its report, its stand-alone `strategy.py`, its daily returns and its metrics.
- `results.json`: every number in this report.

Run `python strategies/<name>/strategy.py` to reproduce a strategy's numbers. {r.get('reproduction', '')}

*Research and education only. Not investment advice.*
"""


# ----------------------------------------------------------------------------------------------
# Markdown to HTML
# ----------------------------------------------------------------------------------------------

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script>window.MathJax = {{tex: {{inlineMath: [['$', '$']]}}}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<style>
  body {{ font: 16px/1.6 Georgia, 'Iowan Old Style', serif; color: #0b0b0b; background: #f9f9f7; margin: 0; }}
  main {{ max-width: 980px; margin: 0 auto; padding: 32px 28px 80px; background: #fcfcfb; }}
  h1 {{ font-size: 28px; margin: 0 0 4px; }} h2 {{ font-size: 21px; margin-top: 38px; border-top: 1px solid #e6e5e0; padding-top: 22px; }} h3 {{ font-size: 17px; margin-top: 26px; }}
  table {{ border-collapse: collapse; font: 12.5px/1.4 ui-monospace, Menlo, Consolas, monospace; margin: 14px 0; display: block; overflow-x: auto; }}
  th, td {{ border-bottom: 1px solid #e6e5e0; padding: 6px 10px; white-space: nowrap; }} th {{ color: #52514e; font-weight: 500; text-align: left; }}
  img {{ max-width: 100%; }} code {{ font: 13px ui-monospace, Menlo, monospace; background: #f1f0ec; padding: 1px 4px; }}
  blockquote {{ margin: 12px 0; padding: 2px 16px; border-left: 3px solid #e6e5e0; color: #52514e; font-size: 14.5px; }}
  a {{ color: #1c5cab; }} em {{ color: #52514e; }}
</style></head><body><main>
{body}
</main></body></html>"""


def to_html(text: str, title: str) -> str:
    """Markdown to a self-contained page. Formulas are set aside first so the markdown converter
    cannot mangle their underscores and backslashes, then put back for MathJax to draw."""
    formulas = []

    def stash(match: re.Match) -> str:
        formulas.append(match.group(0))
        return f"@@FORMULA{len(formulas) - 1}@@"

    text = re.sub(r"\$\$.+?\$\$", stash, text, flags=re.S)
    text = re.sub(r"(?<!\\)\$[^$\n]+?\$", stash, text)
    text = re.sub(r"\]\(([^)]+?)\.md\)", r"](\1.html)", text)
    body = markdown_lib.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    for i, formula in enumerate(formulas):
        body = body.replace(f"@@FORMULA{i}@@", formula.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    return PAGE.format(title=title, body=body)
