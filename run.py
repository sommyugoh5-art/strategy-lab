"""Run a study from the command line, with no language model: the default slate of strategies.

    uv run run.py HYG
    uv run run.py SPY --cost-bps 1 --start 2005-01-01
    uv run run.py HYG --families sma_crossover neural_network relative_strength

The study is written to runs/<TICKER>_<time>/: open report.html.
"""

import argparse
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")  # the data keys, before market_data reads them

import pipeline  # noqa: E402
import strategies  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Research a security, back-test strategies on it, and write the reports.")
    parser.add_argument("security", help="a ticker such as HYG, or a name")
    parser.add_argument("--cost-bps", type=float, default=2.0, help="trading cost per unit traded, in basis points (default 2)")
    parser.add_argument("--start", default="2000-01-01", help="first date of history to use")
    parser.add_argument("--families", nargs="*", help=f"strategy families to test (default: all). Choices: {', '.join(strategies.FAMILIES)}")
    parser.add_argument("--drivers", nargs="*", help="related markets to load, e.g. IEF SPY fred:VIXCLS (default: chosen from the asset class)")
    args = parser.parse_args()

    started = time.time()
    results, run = pipeline.run_study(args.security, args.cost_bps, args.start, args.families, args.drivers, emit=lambda e: print(e.get("text") or f"  -> {e['title']}: {e['params'] or 'no parameters'} (Sharpe {e['score']} on {e['selected_on']}, {e['tried']} tried)"))
    print(f"\n{results['headline'].replace('**', '')}\n")
    print(f"{'strategy':<42}{'exp. return':>12}{'std':>8}{'Sharpe':>8}{'max DD':>9}   verdict (test period)")
    for s in results["strategies"]:
        t = s["periods"]["test"]
        print(f"{s['title']:<42}{t['mean_annual']:>12.2%}{t['std_annual']:>8.2%}{t['sharpe']:>8.2f}{t['max_drawdown']:>9.1%}   {s['verdict']}")
    print(f"\n{results['reproduction']}\nReport: {run / 'report.html'}\nEverything, zipped: {run.with_suffix('.zip')}\n({time.time() - started:.0f} seconds)")
