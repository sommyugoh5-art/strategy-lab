# Strategy Lab: Design

## User Story

As a retail financial market participant, I want to test numerous trading strategies on financial securities like stocks and ETFs with real market data and verified checks, so that I don’t put money behind losing strategies, better inform existing trading strategies and create winning strategies.

## Design

For the design part, after a lot of iterations, I landed on this approach.

I created 5 agents: a Lead, a Security Researcher, a Behavior Researcher, a Driver Researcher, and a Writer.

```
user types a security ──► Lead (Gemini 3.5 Flash)
                            │ research(...) ×3, in parallel
                            ├─► Security researcher ─┐
                            ├─► Driver researcher ───┤ Flash-Lite; tools read prices, FRED, profiles
                            └─► Behavior researcher ─┘
                            │ propose_strategy(family, params, why) ×5-8
                            │ backtest_proposals() → TRAIN + VALIDATION results only (max 2 rounds)
                            ▼
                 code fills the slate, picks one configuration per family
                            ▼
        ┌──────── STOP: the user reviews every pick, its validation result and the Lead's reason ────────┐
        │  Approve → test period opened ONCE         Discard → test period never opened              │
        └───────────────────────────────────────────────────────────────────────────────────┘
                            ▼
   pipeline.finalize: test period, look-ahead audit, bootstrap p-values, walk-forward replay
                            ▼
   Writer (Flash) → AnalystNotes (structured output) → verdict checked against the numbers by code
                            ▼
   charts + report + stand-alone code and data for every strategy (re-run to prove they reproduce)
```

*Diagram made by AI (Claude).*

The Lead agent serves in more of a managerial role, it leads and plans the study, where it is given a security, then it calls the researchers as tools (agent-as-tool), sending the researchers out in parallel. It gives each researcher agent the security and they perform research based on their duties which I will describe below for each researcher. Once the researchers are done, the Lead analyzes their research and findings then selects which strategies the researchers should test, after this, the researchers take the selected strategies and perform deep research on each strategy. The results of the deep research are then presented to the user to evaluate, and approve or stop the agent from proceeding with the full-scale backtesting. Finally, the Writer agent delivers structured output that contains a verdict, research summary, and graphs displaying results. Also, the code produces a downloadable zip that contains the full detailed analysis and code.

**Agents Description:**

- **Security Researcher** – This agent looks up securities across Tiingo, YFinance, Stooq, or any public verified source, and finds out the security's profile and what affects the price of the security.
- **Behavior Researcher** – This agent explores how the prices of the security has behaved over time, it identifies trends across periods.
- **Driver Researcher** – This agent explores what related markets affect and drive price movements in the given security. For example, for HYG the driver would explore and find trends with VIX, SPY or other related market across all asset classes.
- **Writer** – As you might imagine, it writes. It writes the results in structured outputs.

## Evaluation

I structured the evals based on my user story. In order to fulfill my user story these three criteria need to met, it must: be able to process many kinds of securities across asset classes, provide an honest out-of-sample test period that the agents and users can not view before approval, and the final outputs are accurate and reproducible.

On how the test cases were sourced, there were 11 cases total: 3 name lookups, 3 trade orders, 4 full studies, and a nonsense name. For each of the studies, evals/run\_evals.py approves and runs checks in the code like:

- No test period result appears in anything shown previously.
- Lead proposing at least 3 families (ML or Rule based), each with a reason, and running parallel researchers.
- Every strategy passing the look-ahead audit.
- Writer returning valid structured outputs cross-referenced with numbers.

## Token Cost

I measured this for 4 studies on HYG, SPY, AAPL, GLD.

There were \~51k – 77k input and 10k – 15k output tokens per study, which is \~$0.19 on average. This is based on the Lead and Writer on Gemini 3.5 Flash and 3 researchers on Flash-Lite.

## Metrics

Scaling this, I would track a lot of metrics that may emerge as use cases vary but right now three metrics I would track are: data fallback rate (there are tools connected in order for the agents to retrieve data with backup in case the first tool call fails.), latency per stage (this is important right now because some runs took longer than others by a considerable amount of time, tracking this will help provide solutions to reduce latency.), and cost of tokens.

## Risks

Honestly, I was not sure if any strategy would beat buy-and-hold, largely due to the fact that this is an already saturated market where most money-winning strategies have been arbitraged away by the pros. Some strategies turned out to beat the default strategy on names like Vanguard etc. Also runtime, I was not sure how to reduce the runtime for the entire process to under 5 minutes but through some Cloud work and script optimization I was able to cut run time to \~168 seconds per study.
