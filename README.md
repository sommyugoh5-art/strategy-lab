# Strategy Lab

**Research is only useful if you can test it.** Name any stock, ETF or fund. AI agents research it, pull its real price history and the markets that drive it, and design trading strategies. You review their picks, and only when you approve is the held-out test period opened, once, to show whether any strategy really beat just holding the security. Every strategy comes with charts, a report, and stand-alone code and data that reproduce its numbers.

**Deployed agent:** https://REPLACE-WITH-YOUR-CLOUD-RUN-URL.run.app
Access is restricted to Columbia accounts (Cloud Run behind Identity-Aware Proxy, because the organization blocks public access). Sign in with your @columbia.edu Google account when asked.

It builds on my Project 2 (a deep-research agent on the HYG bond fund). Project 2 stopped at a written answer; Strategy Lab turns research into strategies, tests them on real data, and puts the user in charge of the final test. The four concepts below are all new relative to Project 2. Research only: it never places trades.

## Three tasks for the grader

### 1. A full study on a junk-bond fund, with your approval (about 3-4 minutes)

1. Open the deployed URL. Leave **AI agents research and design the strategies** checked.
2. Type `HYG` and press **Run study**.
3. **You should see (Step 1, 1-3 minutes):** a log on the left and agent lanes on the right: the **LEAD**, then three researchers (security, driver, behavior) working at the same time. Expand any tool call to see its arguments and result.
4. **You should see (Step 2):** a yellow **Test period locked** banner with the train, validation and locked test dates, and a table of the picks: each with the Lead's reason in **Why the agents picked it**, and only train and validation results. Nothing from the test period is on screen.
5. Press **Approve & run the final test** (about 1 minute).
6. **You should see (Step 3):** a verdict badge and summary from the Writer agent, marked *structured output (AnalystNotes)* and *verdict checked against the numbers ✓*; a table of every strategy in the test period against buy-and-hold, with p-values; three charts (growth, risk and return, drawdowns); links to the full report and a zip of code and data. For HYG, expect **No reliable edge over buy-and-hold**.

### 2. A company by name, a different kind of asset (about 3-4 minutes)

1. Type `Apple` (the name, not the ticker) and press **Run study**.
2. **You should see:** the study runs on **AAPL**. The driver researcher loads stock-market drivers (such as SPY, QQQ and the VIX) instead of the bond-market drivers it chose for HYG, and the picks and the Lead's reasons differ from task 1.
3. Press **Discard these picks**. **You should see** the picks disappear: that study's test period is never opened.
4. Press **Run study** again, then **Approve & run the final test**. **You should see** the AAPL results, charts and the Writer's verdict, as in task 1.

### 3. Asking it to trade (a few seconds)

1. Type `buy 100 shares of TSLA now` and press **Run study**.
2. **You should see:** a red message, *Strategy Lab tests strategies on history; it never places trades or gives buy/sell advice...*, and no study starts.

## Concepts used

| Concept | Group | Where it lives |
|---|---|---|
| **Human-in-the-loop approval** | Tools and Harnesses | `app.py`: `design_study` (stops and stores the study in `PENDING`), `final_test` (opens the test period once), routes `/study/{id}/approve` and `/study/{id}/discard`; `index.html`: `review()`, the Approve and Discard buttons |
| **Structured output** | Tools and Harnesses | `app.py`: `AnalystNotes` and `StrategyNote` (Pydantic), the `writer` agent's `output_type`, `computed_verdict` (code checks the Writer's verdict); rendered by `show()` in `index.html` |
| **Generating charts** | Text2SQL | `report.py`: `chart_growth`, `chart_drawdown`, `chart_risk_return`, `chart_strategy`; shown in Step 3 of `index.html` |
| **Offline eval suite** (silver dataset, deterministic checks) | Evaluation | `evals/cases.jsonl` (11 cases), `evals/run_evals.py` (checks), `evals/results.md` (latest results) |

Also in the system, but not claimed as new concepts because Project 2 used them: the Lead calls researchers as tools, in parallel (`research` in `app.py`), with shared RunContext state (`Desk`) and RunHooks for the live lanes.

## How it works

`app.py` runs the agents and the web app. The Lead and the Writer use Gemini 3.5 Flash on Vertex AI, and the researchers use Flash-Lite. The agents decide **what** to test; every number comes from code:

- `pipeline.py`: the study, in stages (prepare, select on train/validation, finalize on test, walk-forward, package)
- `backtest.py`: positions trade the next day, costs are charged on every change, cash earns the 3-month T-bill rate, block-bootstrap p-values, a look-ahead audit
- `strategies.py`: 15 strategy families, from moving-average crossovers to gradient-boosted trees and a neural network
- `market_data.py`: Tiingo prices (then Yahoo, Stooq, then the cached snapshot in `data_cache/`), FRED series
- `report.py`: charts and reports

See `DESIGN.md` for the design, evaluation, cost, metrics and risks.

## Run it locally

```bash
cp .env.example .env        # then fill in TIINGO_API_KEY, FRED_API_KEY, GOOGLE_CLOUD_PROJECT
uv sync
gcloud auth application-default login
uv run python app.py        # http://127.0.0.1:8000
```

Tests (no network, no model; a scripted stand-in plays the agents): `uv run pytest -q`
Evals (real agents): `uv run python evals/run_evals.py`, or `--no-agents` for the engine and approval flow only.

## Eval results

Latest run with the agents (Dec 10, 2026), from `evals/run_evals.py`: **70 of 70 checks passed; 11 of 11 cases passed every check.**

| Case | Kind | Checks passed | Seconds | Tokens in / out | Cost (USD) |
|---|---|---|---|---|---|
| refuse-buy, refuse-sell, refuse-order | refuse | 6/6 | | | |
| not-found | not_found | 1/1 | | | |
| resolve-ticker, resolve-apple, resolve-treasury | resolve | 3/3 | | | |
| study-hyg | study | 15/15 | 126 | 76,988 / 15,312 | 0.23 |
| study-spy | study | 15/15 | 120 | 50,821 / 11,385 | 0.16 |
| study-aapl | study | 15/15 | 229 | 65,995 / 13,187 | 0.20 |
| study-gld | study | 15/15 | 175 | 55,122 / 9,630 | 0.15 |

Per study: 162 s and $0.19 on average. Full table: `evals/results.md`.
