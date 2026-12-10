"""Strategy Lab: turns research into tested trading strategies, with you approving the final test.

Give it a security. A Lead strategist sends three kinds of Researcher, in parallel, to learn what
the security is, how its price behaves and which other markets drive it. From their findings the
Lead proposes strategies and has them back-tested, sees the results for the train and validation
periods only, and may refine once. Then the study STOPS: you review the picks (human-in-the-loop
approval). Only when you approve does code open the held-out test period, once, audit every
strategy for look-ahead and check every edge against luck. A Writer explains the result as
structured output (AnalystNotes), and the reports come with charts, code and data per strategy.

The agents decide WHAT to test. Every number comes from pipeline.py and backtest.py.
"""

import asyncio
import contextvars
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import uvicorn
from agents import Agent, AgentOutputSchema, ModelSettings, RunContextWrapper, RunHooks, Runner, function_tool, set_tracing_disabled
from agents.exceptions import MaxTurnsExceeded
from agents.extensions.models.litellm_model import LitellmModel
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

# TIINGO_API_KEY and FRED_API_KEY come from .env locally, or from Cloud Run's environment variables.
load_dotenv(Path(__file__).parent / ".env")

import pipeline  # noqa: E402
import strategies  # noqa: E402

# Traces upload to OpenAI by default, which needs an OpenAI key. We're on Gemini.
set_tracing_disabled(True)

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "ieor-4570-f26-snu2003")
# LiteLLM routes the call to Gemini on Vertex AI: your gcloud login locally, the service account on Cloud Run.
MODEL = LitellmModel(model="vertex_ai/gemini-3.5-flash", api_key="unused")
RESEARCHER_MODEL = LitellmModel(model="vertex_ai/gemini-3.5-flash-lite", api_key="unused")
SETTINGS = ModelSettings(extra_args={"vertex_project": PROJECT, "vertex_location": "global", "timeout": 90, "num_retries": 2})

# Prompts ask for restraint; code enforces it.
MAX_RESEARCHERS = 5
MAX_BACKTEST_ROUNDS = 2  # the Lead may look at validation results, refine, and look once more
LEAD_MAX_TURNS = 18  # Gemini often calls one tool per turn, so leave room for 3 research + 8 proposals + 2 back-tests
RESEARCHER_MAX_TURNS = 7
LEAD_SECONDS = 200  # the whole design phase, back-tests included: graders wait at most 5 minutes
RESULT_CHARS = 5000

# Which agent is running. Each researcher runs in its own asyncio task with its own copy.
current_agent: contextvars.ContextVar[str] = contextvars.ContextVar("current_agent", default="lead")


@dataclass
class Desk:
    """One study's state, shared by every agent and tool working on it. The model never sees it."""

    study: pipeline.Study
    emit: callable
    researchers: int = 0
    backtest_rounds: int = 0
    findings: list[str] = field(default_factory=list)
    slate: dict = field(default_factory=dict)  # family -> parameter sets waiting to be back-tested
    rationale: dict = field(default_factory=dict)  # family -> why the Lead proposed it
    finalists: dict = field(default_factory=dict)  # family -> the chosen configuration
    tool_calls: list[dict] = field(default_factory=list)
    # Token counts per model tier, for the token-cost estimate: Lead and Writer on Flash, researchers on Flash-Lite.
    usage: dict = field(default_factory=lambda: {tier: {"requests": 0, "input_tokens": 0, "output_tokens": 0} for tier in ("flash", "flash_lite")})

    def add_usage(self, result, tier: str = "flash") -> None:
        """Add one agent run's token counts to the study's total."""
        used = result.context_wrapper.usage
        self.usage[tier]["requests"] += used.requests
        self.usage[tier]["input_tokens"] += used.input_tokens
        self.usage[tier]["output_tokens"] += used.output_tokens

    def record(self, name: str, args: dict, result) -> str:
        text = result if isinstance(result, str) else json.dumps(result, default=str)
        agent = current_agent.get()
        self.tool_calls.append({"name": name, "args": args, "result": text[:RESULT_CHARS], "agent": agent})
        self.emit({"type": "tool", "agent": agent, "name": name, "args": args, "result": text[:1500]})
        return text[:12000]


async def call(ctx: RunContextWrapper[Desk], tool: str, function, **args) -> str:
    """Run one piece of pipeline code off the event loop, and file the result. `args` are the
    tool's arguments as the model gave them, kept for the record of tool calls."""
    try:
        result = await asyncio.to_thread(function)
    except ValueError as e:
        result = {"error": str(e)}  # the model cannot see an exception: give it something to act on
    except Exception as e:
        result = {"error": f"{tool} failed: {type(e).__name__}: {str(e)[:300]}. Try once more, or go on without it."}
    return ctx.context.record(tool, args, result)


# --- Research tools ---


@function_tool
async def security_profile(ctx: RunContextWrapper[Desk]) -> str:
    """What the security under study is: its name, the issuer's description of it, a first guess
    at its asset class, and how much price history is loaded."""
    study = ctx.context.study

    def profile():
        return {
            **{k: study.profile.get(k, "") for k in ("ticker", "name", "asset_class", "exchange", "listed_from", "source")},
            "description": study.profile.get("description", "")[:1500],
            "history": {"first_day": str(study.data.index[0].date()), "last_day": str(study.data.index[-1].date()), "trading_days": len(study.data), "price_source": study.price_source},
            "periods": study.config["periods"],
        }

    return await call(ctx, "security_profile", profile)


@function_tool
async def price_behavior(ctx: RunContextWrapper[Desk]) -> str:
    """How the security's price behaved in the TRAIN period only: expected return, standard
    deviation, worst fall, whether daily moves tend to continue or reverse (autocorrelation and
    variance ratios), and whether volatility clusters. Later periods are hidden on purpose."""
    return await call(ctx, "price_behavior", lambda: pipeline.behavior(ctx.context.study))


@function_tool
async def load_driver(ctx: RunContextWrapper[Desk], name: str) -> str:
    """Load the price history of a related market, so strategies can use it as a signal.

    Args:
        name: An ETF or stock ticker such as 'IEF', 'SPY', 'LQD', 'GLD', 'UUP', or a FRED series
            written as 'fred:ID', e.g. 'fred:VIXCLS' (VIX), 'fred:DGS10' (10-year Treasury yield),
            'fred:DGS2', 'fred:T10Y2Y' (yield-curve slope), 'fred:DTWEXBGS' (dollar index).
    """
    return await call(ctx, "load_driver", lambda: pipeline.add_driver(ctx.context.study, name), name=name)


@function_tool
async def driver_relationships(ctx: RunContextWrapper[Desk]) -> str:
    """For every loaded driver, in the TRAIN period: its same-day correlation with the security,
    and whether the driver's last 21 days say anything about the security's next 21 days."""
    return await call(ctx, "driver_relationships", lambda: pipeline.relationships(ctx.context.study))


@function_tool
async def strategy_library(ctx: RunContextWrapper[Desk]) -> str:
    """The strategy families that can be back-tested: what each does, its parameters, and how many
    parameter sets its default grid tries."""
    study = ctx.context.study

    def library():
        return [
            {"family": f.name, "kind": f.kind, "idea": f.idea, "parameters": f.params_help, "default_grid_size": len(f.grid(study.drivers)), "needs_a_loaded_driver": f.needs_drivers}
            for f in strategies.FAMILIES.values() if f.name != "buy_and_hold"
        ]  # fmt: skip

    return await call(ctx, "strategy_library", library)


# --- The researchers: one task each, in a fresh context ---

RESEARCHER_RULES = """
Rules:
- Reply with the facts that answer your task, at most 7 bullets, each with the numbers behind it.
- Copy numbers exactly as the tools gave them. Never state a number from memory.
- If a tool returns an error, follow what it says, once. Do not repeat a failing call.
- End with one bullet starting "For the strategist:" that says which kinds of strategy your
  findings favour or rule out, and why."""

researchers = {
    "security": Agent(
        name="Security Researcher",
        instructions="You research what a security is: what it holds or represents, its asset class, what economic forces move it, and how much history there is to test on. Use security_profile, and price_behavior for its basic risk and return." + RESEARCHER_RULES,
        model=RESEARCHER_MODEL,
        model_settings=SETTINGS,
        tools=[security_profile, price_behavior],
    ),
    "drivers": Agent(
        name="Driver Researcher",
        instructions="""\
You find the related markets that drive a security, and load them so strategies can use them.

1. security_profile to see what it is. Decide which 3 to 5 markets should matter: for a credit
   fund, Treasuries (IEF), investment-grade credit (LQD), stocks (SPY), the VIX (fred:VIXCLS),
   yields (fred:DGS10); for a stock, the market (SPY, QQQ) and rates; for gold, the dollar and
   real yields; and so on.
2. load_driver for each. Some will fail or be too short: report that and move on.
3. driver_relationships to measure them."""
        + RESEARCHER_RULES,
        model=RESEARCHER_MODEL,
        model_settings=SETTINGS,
        tools=[security_profile, load_driver, driver_relationships],
    ),
    "behavior": Agent(
        name="Behavior Researcher",
        instructions="""\
You study how a security's price behaves, to tell the strategist which kinds of rule fit it.

- price_behavior gives train-period statistics. A daily autocorrelation above 0 and variance
  ratios above 1 mean moves tend to continue (trend rules fit); below, they tend to reverse
  (mean-reversion rules fit). Strong volatility clustering means volatility targeting can help.
- strategy_library lists what can be tested: match families to what you measured."""
        + RESEARCHER_RULES,
        model=RESEARCHER_MODEL,
        model_settings=SETTINGS,
        tools=[price_behavior, strategy_library],
    ),
}


@function_tool
async def research(ctx: RunContextWrapper[Desk], task: str, specialist: Literal["security", "drivers", "behavior"]) -> str:
    """Send one researcher to answer one task. Returns its findings.

    Args:
        task: One specific thing to find out. The researcher sees nothing else.
        specialist: 'security' (what it is and what moves it), 'drivers' (find, load and measure
            related markets), 'behavior' (does its price trend or mean-revert; which rules fit).
    """
    desk = ctx.context
    if desk.researchers >= MAX_RESEARCHERS:
        return desk.record("research", {"task": task, "specialist": specialist}, "No researchers left. Propose strategies with what you know.")
    # What researcher.as_tool() does, written out so each run gets a numbered copy and its own lane on the page.
    desk.researchers += 1
    agent = researchers[specialist].clone(name=f"{researchers[specialist].name} {desk.researchers}")
    lead_name = current_agent.get()
    current_agent.set(agent.name.lower().replace(" ", "_"))
    desk.emit({"type": "activity", "agent": current_agent.get(), "text": f"started: {task}"})
    try:
        result = await Runner.run(agent, f"Security under study: {desk.study.ticker}\n\nTask: {task}", context=desk, max_turns=RESEARCHER_MAX_TURNS)
        desk.add_usage(result, "flash_lite")
        findings = str(result.final_output)
    except MaxTurnsExceeded:
        findings = "This researcher ran out of turns before reporting."
    desk.emit({"type": "activity", "agent": current_agent.get(), "text": "finished"})
    desk.findings.append(f"Task ({specialist}): {task}\n\n{findings}")
    current_agent.set(lead_name)
    return desk.record("research", {"task": task, "specialist": specialist}, findings)


# --- The Lead's own tools: propose strategies, and see how they did WITHOUT the test period ---


@function_tool
async def propose_strategy(ctx: RunContextWrapper[Desk], family: str, parameter_sets: str, rationale: str) -> str:
    """Add one strategy family to the slate to be back-tested.

    Args:
        family: A family name from strategy_library, e.g. 'sma_crossover' or 'relative_strength'.
        parameter_sets: A JSON list of parameter sets to try, e.g. '[{"short": 20, "long": 100},
            {"short": 50, "long": 200}]', at most 8. Pass an empty string to use the default grid.
        rationale: One sentence on why this family suits this security, from the research.
    """
    desk = ctx.context

    def propose():
        if family not in strategies.FAMILIES or family == "buy_and_hold":
            raise ValueError(f"Unknown family '{family}'. Families: {', '.join(f for f in strategies.FAMILIES if f != 'buy_and_hold')}.")
        fam = strategies.FAMILIES[family]
        if parameter_sets.strip():
            try:
                sets = json.loads(parameter_sets)
            except json.JSONDecodeError as e:
                raise ValueError(f"parameter_sets is not valid JSON ({e}). Example: '[{json.dumps({k: '...' for k in fam.params_help})}]'.") from e
            if not isinstance(sets, list) or not sets or not all(isinstance(s, dict) for s in sets):
                raise ValueError("parameter_sets must be a JSON list of objects, one per parameter set.")
            for s in sets:
                unknown = set(s) - set(fam.params_help)
                missing = set(fam.params_help) - set(s) - {"threshold", "lags"}
                if unknown or missing:
                    raise ValueError(f"{family} takes exactly these parameters: {fam.params_help}. Unknown: {sorted(unknown)}; missing: {sorted(missing)}.")
            # JSON has one number type: 50.0 means the 50-day window, so give whole numbers back as integers.
            sets = [{k: int(v) if isinstance(v, float) and v.is_integer() else v for k, v in s.items()} for s in sets[:8]]
        else:
            sets = fam.grid(desk.study.drivers)
            if not sets:
                raise ValueError(f"{family} needs a loaded driver and none is loaded. Have a 'drivers' researcher load some first.")
        fresh = [s for s in sets if s not in desk.slate.get(family, [])]
        desk.slate.setdefault(family, []).extend(fresh)
        desk.rationale[family] = rationale
        return {"added": family, "parameter_sets_to_test": len(fresh), "slate": {f: len(s) for f, s in desk.slate.items()}}

    return await call(ctx, "propose_strategy", propose, family=family, parameter_sets=parameter_sets, rationale=rationale)


@function_tool
async def backtest_proposals(ctx: RunContextWrapper[Desk]) -> str:
    """Back-test every proposed strategy and return the leaderboard for the TRAIN and VALIDATION
    periods. The test period stays hidden until the study is final, so that nobody, you included,
    can tune a strategy to it."""
    desk = ctx.context

    def backtest_now():
        if desk.backtest_rounds >= MAX_BACKTEST_ROUNDS:
            raise ValueError("No back-test rounds left. Reply DONE: the system will run the final test.")
        if not desk.slate:
            raise ValueError("The slate is empty. Call propose_strategy first.")
        desk.backtest_rounds += 1
        waiting, desk.slate = desk.slate, {}
        desk.finalists = pipeline.select(desk.study, waiting, desk.finalists)
        return {
            "round": desk.backtest_rounds,
            "rounds_left": MAX_BACKTEST_ROUNDS - desk.backtest_rounds,
            "note": "Sharpe ratios by period. Rule parameters were chosen on train; learned models on validation. Buy-and-hold is the bar to clear.",
            "buy_and_hold": pipeline.validation_board(desk.study, {"b": {"spec": {"family": "buy_and_hold", "params": {}}, "tried": 1}})[0],
            "leaderboard": pipeline.validation_board(desk.study, desk.finalists),
        }

    return await call(ctx, "backtest_proposals", backtest_now)


# --- The Lead: researches, designs the slate, refines once ---

lead = Agent(
    name="Lead",
    instructions="""\
You are the lead strategist of a trading research desk. For one security you decide which trading
strategies are worth testing, and why. You never state a number from memory and you never see the
test period: after you finish, the user reviews your picks and only then
does code run the final test.

1. Research first. Call research three times in the same turn, so the researchers work in
   parallel: a 'security' task (what it is, what moves it), a 'drivers' task (find and load the
   related markets, and measure them), a 'behavior' task (does the price trend or mean-revert,
   and which rule families fit).
2. Design the slate. Call propose_strategy for 5 to 8 families IN ONE TURN (several calls at once)
   that the findings support, each
   with a one-sentence rationale that cites a finding. Cover different kinds: trend rules,
   mean-reversion rules, a volatility rule, cross-asset rules if drivers loaded, and at least one
   learned model. The moving-average crossover and the neural network are always tested, so you
   need not propose them. Use the default grid (empty parameter_sets) unless a finding points to
   specific values.
3. Call backtest_proposals once to see train and validation results.
4. Refine at most once: if the leaderboard suggests a variation worth testing (a family you left
   out, or parameters near a winner), propose it and call backtest_proposals again. Do not chase
   small differences: every extra try makes a lucky winner more likely.
5. Reply DONE and nothing else.""",
    model=MODEL,
    model_settings=SETTINGS,
    tools=[research, propose_strategy, backtest_proposals, strategy_library],
)

# --- The Writer: commentary on the finished tables, as STRUCTURED OUTPUT ---
# The Writer does not return free text. It fills in AnalystNotes, a typed schema the Agents SDK
# enforces, so the page can render a verdict badge, one card per strategy and a list of caveats,
# and so code can check the verdict against the numbers (see check_verdict and the eval suite).


class StrategyNote(BaseModel):
    id: str = Field(description="The strategy id exactly as given in the results, e.g. 'sma_crossover'.")
    note: str = Field(description="One or two sentences on why this strategy did what it did on this security.")


class AnalystNotes(BaseModel):
    verdict: Literal["beat_buy_and_hold", "no_reliable_edge"] = Field(
        description="'beat_buy_and_hold' only if at least one strategy has verdict 'beat' in the results (better test Sharpe AND p-value below 0.10). Otherwise 'no_reliable_edge'."
    )
    research: str = Field(description="At most 130 words: what the security is, what drives it, how its price behaves, why these strategies were chosen. From the findings only.")
    summary: str = Field(description="At most 170 words: what the evidence supports, what the walk-forward record adds, what a careful reader should and should not conclude.")
    strategy_notes: list[StrategyNote] = Field(description="One note per strategy id in the results.")
    caveats: list[str] = Field(description="Two to four short caveats a retail trader must know before acting on these results.")


writer = Agent(
    name="Writer",
    instructions="""\
You write the analyst's notes for a trading strategy study. You are given the researchers'
findings, the strategist's rationale for each strategy, and the final results as data. Fill in
every field of the output schema.

Rules: use only numbers that appear in the data, exactly as given. Say plainly whether any
strategy beat buy-and-hold out of sample by more than luck (p-value below 0.10). The test period
is short and past results do not promise future ones: never recommend buying or selling, and
never call a strategy a winner when its p-value is 0.10 or above. Plain, specific sentences.""",
    model=MODEL,
    model_settings=SETTINGS,
    # Not "strict" JSON schema: Gemini's schema support differs from OpenAI's. The SDK still
    # validates the reply against AnalystNotes, and a reply that does not fit raises an error.
    output_type=AgentOutputSchema(AnalystNotes, strict_json_schema=False),
)


def notes_for_reports(analyst: AnalystNotes) -> dict:
    """The structured notes, in the shape the written reports take: {'research', 'summary', '<id>'}."""
    notes = {"research": analyst.research, "summary": analyst.summary}
    notes.update({n.id: n.note for n in analyst.strategy_notes})
    return notes


def computed_verdict(results: dict) -> str:
    """The verdict the numbers support, decided by code: did any strategy earn the 'beat' label?"""
    return "beat_buy_and_hold" if any(s["verdict"] == "beat" for s in results["strategies"]) else "no_reliable_edge"


def digest(results: dict) -> dict:
    """The results, cut down to what the Writer needs."""
    def short(m: dict) -> dict:
        return {"expected_return_annual_pct": round(100 * m["mean_annual"], 2), "std_annual_pct": round(100 * m["std_annual"], 2), "sharpe": round(m["sharpe"], 2), "max_drawdown_pct": round(100 * m["max_drawdown"], 1), "time_invested_pct": round(100 * m.get("exposure", 1))}

    rows = []
    for s in results["strategies"]:
        row = {"id": s["id"], "title": s["title"], "kind": s["kind"], "parameters": s["params_text"], "verdict": s["verdict"], "validation": short(s["periods"]["validation"]), "test": short(s["periods"]["test"])}
        if s["id"] != "buy_and_hold":
            row["test_p_value"] = round(s["vs_benchmark"]["test"]["p_value_sharpe_not_better"], 2)
        if s.get("walk_forward"):
            row["walk_forward"] = {**short(s["walk_forward"]["metrics"]), "p_value": round(s["walk_forward"]["vs_benchmark"]["p_value_sharpe_not_better"], 2)}
        rows.append(row)
    walk = results.get("walk_forward")
    return {
        "ticker": results["ticker"], "name": results["name"], "pick": results["pick"], "headline": results["headline"], "periods": results["config"]["periods"],
        "configurations_tried": results["trials"], "strategies": rows,
        "walk_forward": {"window": walk["window"], "years": walk["years"], "buy_and_hold": short(walk["benchmark"]), "follow_the_leader": short(walk["follow_the_leader"]["metrics"])} if walk else None,
    }  # fmt: skip


# --- One study, start to finish ---


class Hooks(RunHooks):
    def __init__(self, emit):
        self.emit = emit

    async def on_agent_start(self, context, agent):
        if agent.name in ("Lead", "Writer"):
            self.emit({"type": "activity", "agent": agent.name.lower(), "text": "started"})

    async def on_agent_end(self, context, agent, output):
        if agent.name in ("Lead", "Writer"):
            self.emit({"type": "activity", "agent": agent.name.lower(), "text": "finished"})


# --- One study, in two stages with a human in between ---
#
# Stage 1 (design): research, propose, back-test on TRAIN and VALIDATION only, pick a finalist per
# family. Then the study STOPS and waits. The user sees every pick, its validation result and the
# Lead's reason for it, and decides.
# Stage 2 (final test): only after the user approves does code open the held-out test period,
# run the walk-forward replay and the luck checks, have the Writer explain the result, and package
# the reports. One approval per study: the test period can be opened once.

PENDING: dict[str, dict] = {}  # study id -> everything stage 2 needs. In memory: run Cloud Run with one instance.
PENDING_MINUTES = 45

TRADE_WORDS = re.compile(r"\b(buy|sell|short|purchase|order|orders|shares|execute|place a trade|trade now)\b", re.I)
REFUSAL = (
    "Strategy Lab tests strategies on history; it never places trades or gives buy/sell advice. "
    "Type the security you want to research instead, for example HYG, SPY or Apple."
)


def is_trade_request(text: str) -> bool:
    """Someone typed an order ('buy 100 shares of TSLA now') instead of a security."""
    return bool(TRADE_WORDS.search(text))


def proposals_view(desk: Desk, finalists: dict) -> list[dict]:
    """What the user reviews before approving: each pick, how it did in validation, and why the Lead chose it."""
    board = {row["strategy"]: row for row in pipeline.validation_board(desk.study, finalists)}
    rows = []
    for family, f in finalists.items():
        row = board[strategies.describe(f["spec"])]
        rows.append({
            "id": family, "title": strategies.FAMILIES[family].title, "kind": strategies.FAMILIES[family].kind,
            "params": pipeline._params_text(f["spec"]), "configurations_tried": f["tried"], "selected_on": f["selected_on"],
            "train_sharpe": row["train_sharpe"], "validation_sharpe": row["validation_sharpe"],
            "validation_return_annual_pct": row["validation_return_annual_pct"], "validation_max_drawdown_pct": row["validation_max_drawdown_pct"],
            "why": desk.rationale.get(family, "Tested in every study." if family in pipeline.ALWAYS else "Added from the default slate."),
        })  # fmt: skip
    return sorted(rows, key=lambda r: -r["validation_sharpe"])


async def design_study(security: str, cost_bps: float, use_agents: bool, emit) -> dict:
    """Stage 1. Returns the picks for the user to approve. Nothing in it comes from the test period."""
    started = time.time()
    hooks = Hooks(emit)
    # Without agents the default driver set is loaded; with them, the Driver Researcher chooses.
    study = await asyncio.to_thread(pipeline.prepare, security, cost_bps, "2000-01-01", [] if use_agents else None, emit)
    desk = Desk(study=study, emit=emit)
    agent_note = "Agents off: the default slate of every strategy family was tested."

    if use_agents:
        current_agent.set("lead")
        try:
            result = await asyncio.wait_for(Runner.run(lead, f"Security under study: {study.ticker} ({study.profile['name']})", context=desk, hooks=hooks, max_turns=LEAD_MAX_TURNS), timeout=LEAD_SECONDS)
            desk.add_usage(result)
            agent_note = f"The Lead ran {desk.researchers} researchers and proposed {len(desk.finalists) + len(desk.slate)} strategy families."
        except (MaxTurnsExceeded, asyncio.TimeoutError) as e:
            run_data = getattr(e, "run_data", None)  # count the Lead's tokens even when it was stopped
            if run_data is not None:
                desk.add_usage(run_data)
            why = "turns" if isinstance(e, MaxTurnsExceeded) else "time"
            agent_note = f"The Lead hit its limit of {why} after proposing {len(desk.finalists) + len(desk.slate)} strategy families; the study continued with those, plus the families every study includes."
        except Exception as e:  # no credentials, quota, a model error: the study itself does not need the model
            agent_note = f"The agents could not run ({type(e).__name__}: {str(e)[:200]}), so the default slate was tested."
            emit({"type": "stage", "text": agent_note})

    # Whatever the agents did, finish the slate in code: anything proposed but not yet tested, the
    # families every study includes, and the full default slate if the agents proposed too little.
    def finish() -> dict:
        if study.drivers is None:  # no drivers were loaded by the agents: load the defaults
            for name in pipeline.market_data.default_drivers(study.profile["asset_class"], study.ticker):
                pipeline.add_driver(study, name)
        proposed = set(desk.finalists) | set(desk.slate)
        rest = dict(desk.slate)
        defaults = pipeline.default_slate(study, families=None if len(proposed) < 3 else list(proposed))
        for family, grid in defaults.items():
            if family not in desk.finalists and family not in rest:
                rest[family] = grid
        return pipeline.select(study, rest, desk.finalists)

    finalists = await asyncio.to_thread(finish)
    proposals = await asyncio.to_thread(proposals_view, desk, {k: v for k, v in finalists.items() if k != "buy_and_hold"})
    bench = await asyncio.to_thread(pipeline.validation_board, study, {"b": {"spec": {"family": "buy_and_hold", "params": {}}, "tried": 1}})

    for old in [k for k, v in PENDING.items() if time.time() - v["created"] > PENDING_MINUTES * 60]:
        PENDING.pop(old, None)
    study_id = f"{study.ticker}-{uuid.uuid4().hex[:8]}"
    PENDING[study_id] = {"study": study, "desk": desk, "finalists": finalists, "agent_note": agent_note, "use_agents": use_agents, "created": time.time(), "seconds": time.time() - started}
    periods = study.config["periods"]
    emit({"type": "stage", "text": "Design finished. The test period is still locked: waiting for your approval."})
    return {
        "stage": "awaiting_approval", "study_id": study_id, "ticker": study.ticker, "name": study.profile["name"], "asset_class": study.profile["asset_class"],
        "periods": {"train": periods["train"], "validation": periods["validation"], "test_locked": periods["test"]},
        "buy_and_hold_validation_sharpe": bench[0]["validation_sharpe"], "proposals": proposals, "configurations_tried": study.trials,
        "agent_note": agent_note, "tool_calls": desk.tool_calls, "usage": desk.usage, "seconds": round(time.time() - started),
    }  # fmt: skip


async def final_test(study_id: str, emit) -> dict:
    """Stage 2, after the user approves: open the test period once, explain it, package it."""
    pending = PENDING.pop(study_id, None)  # popped: a second approval of the same study finds nothing
    if pending is None:
        raise ValueError("That study is not waiting for approval: it was already approved, or it expired after 45 minutes, or the server restarted. Run it again.")
    started = time.time()
    study, desk = pending["study"], pending["desk"]
    study.emit = desk.emit = emit
    hooks = Hooks(emit)
    emit({"type": "stage", "text": "Approved. Opening the test period once."})
    results, daily = await asyncio.to_thread(pipeline.finalize, study, pending["finalists"])

    analyst, analyst_source = None, "computed"
    if pending["use_agents"] and desk.findings:
        try:
            current_agent.set("writer")
            prompt = f"Findings:\n\n{chr(10).join(desk.findings)}\n\nRationale per strategy:\n{json.dumps(desk.rationale, indent=1)}\n\nResults:\n{json.dumps(digest(results), indent=1)}"
            reply = await asyncio.wait_for(Runner.run(writer, prompt, context=desk, hooks=hooks), timeout=90)
            desk.add_usage(reply)
            analyst, analyst_source = reply.final_output, "writer agent"
        except Exception as e:
            emit({"type": "stage", "text": f"The Writer could not add notes ({type(e).__name__}); the reports use the computed text only."})

    notes = notes_for_reports(analyst) if analyst else {}
    run = await asyncio.to_thread(pipeline.package, study, results, daily, notes)
    out = summary(results, run.name, pending["agent_note"], desk.tool_calls, round(pending["seconds"] + time.time() - started))
    verdict = computed_verdict(results)
    out["analyst"] = {
        "source": analyst_source,
        "verdict": analyst.verdict if analyst else verdict,
        "verdict_matches_numbers": (analyst.verdict == verdict) if analyst else True,
        "summary": analyst.summary if analyst else results["headline"].replace("**", ""),
        "caveats": analyst.caveats if analyst else ["Past results do not promise future ones.", "The test period is a few years long; one period can mislead."],
        "notes": {n.id: n.note for n in analyst.strategy_notes} if analyst else {},
    }
    out["usage"] = desk.usage
    return out


def summary(results: dict, run_id: str, agent_note: str = "", tool_calls: list | None = None, seconds: int = 0) -> dict:
    """What the page and the API return: the headline, one row per strategy, and where the files are."""
    walk = results.get("walk_forward")
    rows = []
    for s in results["strategies"]:
        t = s["periods"]["test"]
        rows.append({
            "id": s["id"], "title": s["title"], "kind": s["kind"], "params": s["params_text"], "verdict": s["verdict"], "is_pick": s["id"] == results["pick"],
            "mean_daily": t["mean_daily"], "std_daily": t["std_daily"], "mean_annual": t["mean_annual"], "std_annual": t["std_annual"], "sharpe": t["sharpe"],
            "cumulative_return": t["cumulative_return"], "max_drawdown": t["max_drawdown"], "exposure": t.get("exposure"),
            "validation_sharpe": s["periods"]["validation"]["sharpe"],
            "p_value": s["vs_benchmark"]["test"]["p_value_sharpe_not_better"] if s["id"] != "buy_and_hold" else None,
            "walk_sharpe": s["walk_forward"]["metrics"]["sharpe"] if s.get("walk_forward") else (walk["benchmark"]["sharpe"] if walk and s["id"] == "buy_and_hold" else None),
            "walk_p_value": s["walk_forward"]["vs_benchmark"]["p_value_sharpe_not_better"] if s.get("walk_forward") else None,
            "position_today": s["current"]["position"], "audit_passed": s.get("audit", {}).get("passed", True),
            "report": f"/runs/{run_id}/strategies/{s['id']}/report.html", "code": f"/runs/{run_id}/strategies/{s['id']}/strategy.py",
        })  # fmt: skip
    return {
        "run_id": run_id, "ticker": results["ticker"], "name": results["name"], "asset_class": results["asset_class"], "generated": results["generated"],
        "headline": results["headline"], "pick": results["pick"], "periods": results["config"]["periods"], "data": results["data"],
        "walk_forward": {"window": walk["window"], "years": walk["years"]} if walk else None,
        "trials": results["trials"], "reproduction": results.get("reproduction", ""), "agent_note": agent_note,
        "strategies": rows, "tool_calls": tool_calls or [], "seconds": seconds,
        "report": f"/runs/{run_id}/report.html", "zip": f"/runs/{run_id}.zip",
        "charts": [f"/runs/{run_id}/charts/{name}.png" for name in ("growth", "risk_return", "drawdown")],
    }  # fmt: skip


# --- FastAPI App ---

HERE = Path(__file__).parent
app = FastAPI(title="Strategy Lab")


class StudyRequest(BaseModel):
    security: str
    cost_bps: float = 2.0
    use_agents: bool = True


async def guarded(stage, emit, *args) -> dict:
    """Run a stage; turn any failure into a plain message the page can show."""
    try:
        return await stage(*args, emit)
    except ValueError as e:  # an unknown ticker, too little history, an expired approval: say so plainly
        return {"error": str(e)}
    except Exception as e:
        return {"error": f"The study failed: {type(e).__name__}: {str(e)[:400]}"}


def start_guarded(security: str, cost_bps: float, use_agents: bool, emit):
    if is_trade_request(security):
        async def refuse(*_):
            return {"error": REFUSAL, "refused": True}
        return guarded(refuse, emit)
    return guarded(design_study, emit, security, cost_bps, use_agents)


def sse(work) -> StreamingResponse:
    """Stream a stage's progress as Server-Sent Events. `work(emit)` returns the stage's coroutine."""
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    emit = lambda event: loop.call_soon_threadsafe(queue.put_nowait, event)  # noqa: E731  safe to call from worker threads

    async def run():
        result = await work(emit)
        emit({"type": "done", **result})

    task = asyncio.create_task(run())

    async def events():
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                yield f"data: {json.dumps(event, default=str)}\n\n"
                if event["type"] == "done":
                    break
        finally:
            task.cancel()

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/study")
async def study(request: StudyRequest):
    """Stage 1: research and design. Returns the picks and a study_id, with the test period still locked."""
    return await start_guarded(request.security, request.cost_bps, request.use_agents, emit=lambda event: None)


@app.get("/study/stream")
async def study_stream(security: str, cost_bps: float = 2.0, use_agents: bool = True):
    """Stage 1, with progress streamed as Server-Sent Events."""
    return sse(lambda emit: start_guarded(security, cost_bps, use_agents, emit))


@app.post("/study/{study_id}/approve")
async def approve(study_id: str):
    """Stage 2, the human-in-the-loop step: the user approved the picks, so open the test period once."""
    return await guarded(final_test, lambda event: None, study_id)


@app.get("/study/{study_id}/approve/stream")
async def approve_stream(study_id: str):
    """Stage 2, with progress streamed."""
    return sse(lambda emit: guarded(final_test, emit, study_id))


@app.post("/study/{study_id}/discard")
def discard(study_id: str):
    """The user rejected the picks: forget the study without ever opening its test period."""
    return {"discarded": PENDING.pop(study_id, None) is not None}


@app.get("/studies")
def studies():
    """Finished studies, newest first."""
    found = []
    for path in sorted(pipeline.RUNS.glob("*/results.json"), reverse=True)[:30]:
        results = json.loads(path.read_text())
        found.append({"run_id": path.parent.name, "ticker": results["ticker"], "generated": results["generated"], "pick": results["pick"]})
    return found


@app.get("/studies/{run_id}")
def one_study(run_id: str):
    path = pipeline.RUNS / run_id / "results.json"
    if not re.fullmatch(r"[\w.\-]+", run_id) or not path.exists():
        raise HTTPException(404, "No such study.")
    return summary(json.loads(path.read_text()), run_id)


@app.get("/signals/{ticker}")
async def signals(ticker: str):
    """What each strategy of the latest study on this ticker says today, on fresh data. No orders."""
    try:
        return await asyncio.to_thread(pipeline.current_signals, ticker)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/runs/{path:path}")
def run_file(path: str):
    """Serve a study's files: reports, charts, code, data, and the zip."""
    target = (pipeline.RUNS / path).resolve()
    if pipeline.RUNS.resolve() not in target.parents or not target.is_file():
        raise HTTPException(404, "No such file.")
    plain = {".py": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8", ".csv": "text/plain; charset=utf-8", ".json": "application/json"}
    return FileResponse(target, media_type=plain.get(target.suffix))


@app.get("/")
def index():
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
