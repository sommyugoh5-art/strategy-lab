"""The whole two-stage flow, agents included, with a scripted stand-in for Gemini.

No network and no model: FakeModel answers like the real agents would (the Lead calls its tools,
researchers report, the Writer returns AnalystNotes as JSON), so this checks the wiring: tool
calls, the human-in-the-loop pause, structured output, and that nothing from the test period
reaches the agents or the user before approval.

    uv run pytest tests/test_flow.py -q
"""

import asyncio
import json
import os

os.environ["STRATEGY_LAB_OFFLINE"] = "1"  # cached data only

import pytest
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

import app


def message(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(id="m", type="message", role="assistant", status="completed", content=[ResponseOutputText(type="output_text", text=text, annotations=[])])


def tool_call(name: str, args: dict, n: int) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(id=f"c{n}", call_id=f"call_{name}_{n}", type="function_call", name=name, arguments=json.dumps(args), status="completed")


class FakeModel(Model):
    """Plays every agent. It tells them apart by their instructions, and the Lead's turn by how many
    tool results it has seen so far."""

    def __init__(self):
        self.writer_inputs = []

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs):
        usage = Usage(requests=1, input_tokens=1000, output_tokens=100, total_tokens=1100)
        seen = sum(1 for item in input if isinstance(item, dict) and item.get("type") == "function_call_output") if isinstance(input, list) else 0
        if system_instructions.startswith("You write the analyst's notes"):
            self.writer_inputs.append(input if isinstance(input, str) else json.dumps(input))
            notes = {
                "verdict": "no_reliable_edge", "research": "HYG is a high-yield bond fund.", "summary": "No strategy beat buy-and-hold by more than luck.",
                "strategy_notes": [{"id": "sma_crossover", "note": "Lagged the rally."}], "caveats": ["The test period is short.", "Past results do not promise future ones."],
            }  # fmt: skip
            return ModelResponse(output=[message(json.dumps(notes))], usage=usage, response_id=None)
        if not system_instructions.startswith("You are the lead strategist"):  # a researcher
            return ModelResponse(output=[message("- Daily moves cluster in volatility.\n- For the strategist: try volatility targeting and trend rules.")], usage=usage, response_id=None)
        script = {
            0: [tool_call("research", {"task": "What is HYG?", "specialist": "security"}, 1), tool_call("research", {"task": "How does it behave?", "specialist": "behavior"}, 2)],
            2: [tool_call("propose_strategy", {"family": "vol_target", "parameter_sets": "", "rationale": "Volatility clusters."}, 3),
                tool_call("propose_strategy", {"family": "momentum", "parameter_sets": "", "rationale": "Moves persist."}, 4),
                tool_call("propose_strategy", {"family": "rsi_reversion", "parameter_sets": "", "rationale": "Sharp falls revert."}, 5)],
            5: [tool_call("backtest_proposals", {}, 6)],
        }  # fmt: skip
        return ModelResponse(output=script.get(seen, [message("DONE")]), usage=usage, response_id=None)

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(app.pipeline, "RUNS", tmp_path)
    model = FakeModel()
    for agent in [app.lead, app.writer, *app.researchers.values()]:
        monkeypatch.setattr(agent, "model", model)
    return model


def test_two_stage_flow_with_agents(fake):
    events = []
    stage1 = asyncio.run(app.guarded(app.design_study, events.append, "HYG", 2.0, True))
    assert stage1["stage"] == "awaiting_approval", stage1

    # The Lead's proposals reached the user with its reasons, and nothing from the test period did.
    ids = {p["id"] for p in stage1["proposals"]}
    assert {"vol_target", "momentum", "rsi_reversion", "sma_crossover", "neural_network"} <= ids
    assert next(p for p in stage1["proposals"] if p["id"] == "momentum")["why"] == "Moves persist."
    assert "test_sharpe" not in json.dumps(stage1) and '"test"' not in json.dumps(stage1)
    assert stage1["usage"]["flash"]["requests"] >= 4 and stage1["usage"]["flash_lite"]["requests"] == 2

    # Approve: the test period opens once, the Writer's structured output is parsed and checked.
    final = asyncio.run(app.guarded(app.final_test, events.append, stage1["study_id"]))
    assert "error" not in final, final
    assert final["analyst"]["source"] == "writer agent"
    assert final["analyst"]["verdict_matches_numbers"]
    assert final["analyst"]["notes"] == {"sma_crossover": "Lagged the rally."}
    assert all(s["audit_passed"] for s in final["strategies"])
    assert "reproduced" in final["reproduction"]

    # A second approval of the same study is refused: one look at the test period per study.
    again = asyncio.run(app.guarded(app.final_test, events.append, stage1["study_id"]))
    assert "not waiting for approval" in again["error"]


def test_trade_requests_are_refused():
    for text in ["buy 100 shares of TSLA now", "Sell all my SPY", "place an order for AAPL"]:
        assert app.is_trade_request(text)
    for text in ["HYG", "Apple", "iShares 20+ Year Treasury Bond ETF", "gold"]:
        assert not app.is_trade_request(text)
