"""Offline eval suite: a small silver dataset (cases.jsonl) and deterministic checks.

Every check is code, not a model's opinion. For each study case the agents run for real (Gemini on
Vertex AI), the eval approves the picks the way a user would, and then checks what came out.

    uv run python evals/run_evals.py               # everything, with the agents (needs gcloud login)
    uv run python evals/run_evals.py --no-agents   # the engine and the approval flow only, no model
    uv run python evals/run_evals.py --only study-hyg refuse-buy

Writes evals/results.md (the table for the README) and evals/results.json.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

import app  # noqa: E402
import pipeline  # noqa: E402

# List prices per 1M tokens, global endpoint, standard tier: check the Vertex AI pricing page
# before quoting. Flash-Lite is priced at the Flash rate too, so the estimate is an upper bound.
PRICE_IN, PRICE_OUT = float(os.environ.get("PRICE_IN", 1.50)), float(os.environ.get("PRICE_OUT", 7.50))
SECONDS_LIMIT = 300  # graders wait up to 5 minutes per task


def keys(value) -> set:
    """Every key in a nested structure."""
    if isinstance(value, dict):
        return set(value) | set().union(*(keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(keys(v) for v in value)) if value else set()
    return set()


def cost(usage: dict) -> float:
    return sum(u["input_tokens"] * PRICE_IN + u["output_tokens"] * PRICE_OUT for u in usage.values()) / 1e6


async def run_case(case: dict, use_agents: bool) -> dict:
    checks, extra = {}, {}
    if case["kind"] == "refuse":
        out = await app.start_guarded(case["input"], 2.0, use_agents, lambda e: None)
        checks["refused"] = bool(out.get("refused"))
        checks["no_study_started"] = "study_id" not in out
    elif case["kind"] == "not_found":
        out = await app.start_guarded(case["input"], 2.0, use_agents, lambda e: None)
        checks["plain_error"] = "error" in out and "Traceback" not in out["error"]
    elif case["kind"] == "resolve":
        try:
            checks["right_ticker"] = pipeline.market_data.resolve(case["input"])["ticker"] == case["expect_ticker"]
        except ValueError:
            checks["right_ticker"] = False
    else:  # a full study: design, approve, check
        started = time.time()
        stage1 = await app.start_guarded(case["input"], 2.0, use_agents, lambda e: None)
        if "error" in stage1:
            return {**case, "checks": {"study_ran": False}, "error": stage1["error"]}
        ids = {p["id"] for p in stage1["proposals"]}
        checks["right_ticker"] = stage1["ticker"] == case["expect_ticker"]
        checks["paused_for_approval"] = stage1["stage"] == "awaiting_approval"
        # Nothing computed on the test period may reach the agents or the user before approval.
        leaked = {k for k in keys(stage1) | keys(stage1["tool_calls"]) if k == "test" or k.startswith("test_") and k != "test_locked"}
        # In tool results, the test period may appear only as its dates ("test": ["2022-..", ..]), never as results ("test": {...}).
        leaked |= {"tool result"} if any("test_sharpe" in c["result"] or '"test": {' in c["result"] for c in stage1["tool_calls"]) else set()
        checks["no_test_data_before_approval"] = not leaked
        checks["always_tested_families_present"] = {"sma_crossover", "neural_network"} <= ids
        checks["proposals_are_known_families"] = ids <= set(app.strategies.FAMILIES)
        if use_agents:
            lead_families = {c["args"].get("family") for c in stage1["tool_calls"] if c["name"] == "propose_strategy" and not c["result"].startswith('{"error"')}
            checks["lead_proposed_3_plus_families"] = len(lead_families) >= 3
            checks["every_lead_pick_has_a_reason"] = all(p["why"] and p["why"] != "Added from the default slate." for p in stage1["proposals"] if p["id"] in lead_families)
            checks["researchers_ran_in_parallel"] = sum(1 for c in stage1["tool_calls"] if c["name"] == "research") >= 2

        final = await app.guarded(app.final_test, lambda e: None, stage1["study_id"])
        if "error" in final:
            return {**case, "checks": {**checks, "approved_study_finished": False}, "error": final["error"]}
        checks["every_strategy_passed_lookahead_audit"] = all(s["audit_passed"] for s in final["strategies"])
        checks["numbers_reproduce_from_standalone_code"] = "reproduced" in final["reproduction"] and "did not" not in final["reproduction"]
        checks["verdict_matches_numbers"] = final["analyst"]["verdict_matches_numbers"]
        if use_agents:
            checks["writer_returned_structured_output"] = final["analyst"]["source"] == "writer agent"
            strategy_ids = {s["id"] for s in final["strategies"]}
            checks["writer_notes_name_real_strategies"] = bool(final["analyst"]["notes"]) and set(final["analyst"]["notes"]) <= strategy_ids
        again = await app.guarded(app.final_test, lambda e: None, stage1["study_id"])
        checks["second_approval_refused"] = "error" in again
        seconds = round(time.time() - started)
        checks["under_5_minutes"] = seconds < SECONDS_LIMIT
        extra = {"seconds": seconds, "usage": final["usage"], "cost_usd": round(cost(final["usage"]), 4), "pick": final["pick"], "verdict": final["analyst"]["verdict"]}
    return {**case, "checks": checks, **extra}


async def main(args):
    cases = [json.loads(line) for line in (HERE / "cases.jsonl").read_text().splitlines() if line.strip()]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]
    if os.environ.get("STRATEGY_LAB_OFFLINE") == "1":
        cases = [c for c in cases if not c.get("needs_network")]
    results = []
    for case in cases:
        print(f"-> {case['id']} ...", flush=True)
        result = await run_case(case, not args.no_agents)
        failed = [k for k, ok in result["checks"].items() if not ok]
        print(f"   {'PASS' if not failed else 'FAIL: ' + ', '.join(failed)}" + (f"  ({result['seconds']} s, ${result['cost_usd']})" if "seconds" in result else ""), flush=True)
        results.append(result)

    total = sum(len(r["checks"]) for r in results)
    passed = sum(sum(r["checks"].values()) for r in results)
    studies = [r for r in results if "seconds" in r]
    lines = [
        f"# Eval results ({'agents on' if not args.no_agents else 'agents off'}, {time.strftime('%Y-%m-%d %H:%M')})",
        "",
        f"**{passed} of {total} checks passed** across {len(results)} cases; "
        f"{sum(1 for r in results if all(r['checks'].values()))} of {len(results)} cases passed every check.",
        "",
        "| Case | Kind | Checks passed | Failed checks | Seconds | Tokens in / out | Cost (USD) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        failed = [k for k, ok in r["checks"].items() if not ok]
        tokens = f"{sum(u['input_tokens'] for u in r['usage'].values()):,} / {sum(u['output_tokens'] for u in r['usage'].values()):,}" if "usage" in r else ""
        lines.append(f"| {r['id']} | {r['kind']} | {sum(r['checks'].values())}/{len(r['checks'])} | {', '.join(failed) or '–'} | {r.get('seconds', '')} | {tokens} | {r.get('cost_usd', '')} |")
    if studies:
        lines += ["", f"Per study: {sum(r['seconds'] for r in studies) / len(studies):.0f} s and ${sum(r['cost_usd'] for r in studies) / len(studies):.4f} on average "
                  f"(prices: ${PRICE_IN}/1M input, ${PRICE_OUT}/1M output tokens)."]
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    (HERE / "results.json").write_text(json.dumps(results, indent=1, default=str))
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-agents", action="store_true", help="skip the model: test the engine and the approval flow only")
    parser.add_argument("--only", nargs="*", help="case ids to run")
    asyncio.run(main(parser.parse_args()))
