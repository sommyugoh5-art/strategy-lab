# Demo script (about 5 minutes)

Before class: open the deployed URL and sign in. Run one HYG study ahead of time and leave it on the results page in a second tab, in case the network is slow.

**0:00 – The problem (30 s).** "My Project 2 researched the HYG junk-bond fund and wrote an answer. But research is only useful if you can test it. Retail back-tests usually look great because the rule was tuned on the very years it's scored on. Strategy Lab turns research into strategies, tests them on real data, and puts me in charge of the one step that keeps the test honest."

**0:30 – Step 1, the agents (1 min).** Type `HYG` and press Run. "The Lead sends three researchers at once. One learns what HYG is, one loads the markets that drive it, like Treasuries, investment-grade bonds and the VIX, and one measures how the price behaves." Open one tool call. "The Lead turns those findings into strategy proposals, each with a reason, and sees train and validation results only."

**1:30 – Step 2, my approval (1 min).** Point at the yellow banner. "The last four years are locked. Nothing here comes from them. Here are the picks, the Lead's reason for each, and how they did on validation. This is human-in-the-loop approval: the test period opens once, only when I say so, and it can't be re-run." Press **Approve & run the final test**.

**2:30 – Step 3, the honest answer (1 min).** "The Writer agent returns structured output: a verdict, a summary and caveats. Code checks its verdict against the numbers." Read the badge: "No reliable edge over buy-and-hold." Show the table: "Some strategies did a little better than buy-and-hold in the test period, but their p-values are above 0.10, so that could be luck." Show the growth and drawdown charts, then the zip: "every strategy ships with code that reproduces its numbers."

**3:30 – Guardrail and evals (45 s).** Type `buy 100 shares of TSLA now`: "It refuses. It's a research tool, not a broker." Show `evals/results.md`: "11 cases, deterministic checks: no test data before approval, look-ahead audits pass, numbers reproduce, the Writer's verdict matches the math, and every study finishes in under 5 minutes."

**4:15 – Risk and what I learned (45 s).** "The bet was whether AI-designed strategies beat just holding. Mostly they don't, and the tool says so. That's the point: it saves a retail trader from trading a back-test that only looks good on paper. Next, I'd track how often users approve picks, and the gap between validation and test results, as an overfitting thermometer."
