"""What the strategies say today: re-compute each chosen strategy's position on fresh data.

    uv run today.py HYG

Uses the latest study of that ticker in runs/. Prints the positions and adds a line per strategy
to signals_log.csv, so you build a paper-trading record over time. It places no orders.
"""

import csv
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import pipeline  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: uv run today.py TICKER")
    signals = pipeline.current_signals(sys.argv[1])
    print(f"\n{signals['ticker']} as of the close of {signals['as_of']} (study {signals['study']}, prices from {signals['price_source']})\n")
    print(f"{'strategy':<42}{'hold':>7}{'yesterday':>11}   unchanged since")
    for row in signals["signals"]:
        change = "  <- changed today" if abs(row["position"] - row["previous_position"]) > 1e-9 else ""
        print(f"{row['strategy'] + (' (the pick)' if row['is_pick'] else ''):<42}{row['position']:>7.0%}{row['previous_position']:>11.0%}   {row['since']}{change}")
    log = Path(__file__).parent / "signals_log.csv"
    new = not log.exists()
    with log.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["logged_at", "ticker", "as_of", "strategy", "position", "previous_position"])
        for row in signals["signals"]:
            writer.writerow([datetime.now().isoformat(timespec="seconds"), signals["ticker"], signals["as_of"], row["id"], round(row["position"], 4), round(row["previous_position"], 4)])
    print(f"\nLogged to {log.name}. These are back-test rules applied to today's data: no orders are placed.")
