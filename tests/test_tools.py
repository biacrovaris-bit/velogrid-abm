"""Step 5: what-if tool and the function-calling loop (fake chat, no API)."""
import json

from mobility_sim import MobilityModel, SimConfig
from mobility_sim.llm_agent import LLMOperatorAgent
from mobility_sim.tools import compare_options_tool, evaluate_plan_tool, simulate_plan

HUBS = list(MobilityModel(SimConfig(n_ticks=1)).hub_index)


def allocs(fleet=40, price=60.0):
    return [{"hub": h, "fleet": fleet, "price": price} for h in HUBS]


def test_what_if_does_not_touch_the_real_model():
    m = MobilityModel(SimConfig())
    m.step()
    before = (m.tick, len(m.model_records), dict(m.operators["VeloGrid"].fleet))
    r = evaluate_plan_tool(m, "VeloGrid", {"allocations": allocs()})
    assert r["ok"] and r["plan"]["total_fleet"] == 40 * len(HUBS)
    assert len(r["plan"]["profit_per_tick"]) == 6 and "keep_last_plan" in r
    assert (m.tick, len(m.model_records), dict(m.operators["VeloGrid"].fleet)) == before


def test_what_if_is_reproducible_and_flags_discount():
    m = MobilityModel(SimConfig())
    m.step()
    a = simulate_plan(m, "VeloGrid", None)
    b = simulate_plan(m, "VeloGrid", None)
    assert a == b
    big = evaluate_plan_tool(m, "VeloGrid", {"allocations": allocs(fleet=70)})
    assert any("discount" in w for w in big["plan"]["warnings"])


def test_tool_rejects_bad_arguments():
    m = MobilityModel(SimConfig())
    assert not evaluate_plan_tool(m, "VeloGrid", '{"allocations": [{"hub": "Atlantis", "fleet": 1, "price": 50}]}')["ok"]
    assert not evaluate_plan_tool(m, "VeloGrid", "not json")["ok"]


def final_json(fleet=40, price=60.0):
    return json.dumps({"plan": "p", "rationale": "based on tool", "allocations": allocs(fleet, price)})


class FakeChat:
    """Scripted function-calling model: a list of replies, one per call."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def __call__(self, messages, tools=None):
        self.calls.append((messages, tools))
        return self.script.pop(0)


def tool_call(args, cid="c1", name="evaluate_plan"):
    return {"content": "", "tool_calls": [{"id": cid, "name": name, "arguments": json.dumps(args)}]}


def run_with(chat, ticks=1):
    agent = LLMOperatorAgent(llm=lambda p: "{}", chat=chat, reflect_with_llm=False, api_backoff_s=0.0)
    model = MobilityModel(SimConfig(n_ticks=ticks), policies={"VeloGrid": agent})
    agent.bind(model)
    model.run()
    return agent, model


def test_tool_loop_happy_path():
    chat = FakeChat([tool_call({"allocations": allocs()}), {"content": final_json(), "tool_calls": []}])
    agent, model = run_with(chat)
    e = agent.log[0]
    assert e["status"] == "ok" and e["tool_calls"] == 1 and e["tool_errors"] == 0
    assert e["final_was_evaluated"] and e["projected_avg_profit"] is not None
    tool_msg = [m for m in chat.calls[1][0] if m["role"] == "tool"][0]
    assert json.loads(tool_msg["content"])["ok"]
    assert model.operators["VeloGrid"].total_fleet == 40 * len(HUBS)


def test_tool_bypass_is_logged_and_nudged():
    chat = FakeChat([{"content": final_json(), "tool_calls": []},
                     tool_call({"allocations": allocs()}),
                     {"content": final_json(50), "tool_calls": []}])
    agent, _ = run_with(chat)
    e = agent.log[0]
    assert e["tool_bypass"] and e["tool_calls"] == 1 and e["status"] == "ok"
    assert not e["final_was_evaluated"]  # final plan (50/hub) differs from the evaluated one (40/hub)


def test_bad_tool_call_gets_error_back():
    chat = FakeChat([tool_call({"allocations": [{"hub": "Atlantis", "fleet": 1, "price": 9}]}),
                     tool_call({"allocations": allocs()}, cid="c2"),
                     {"content": final_json(), "tool_calls": []}])
    agent, _ = run_with(chat)
    assert agent.log[0]["tool_errors"] == 1 and agent.log[0]["tool_calls"] == 2


def test_no_tools_without_bind():
    agent = LLMOperatorAgent(llm=lambda p: final_json(), chat=FakeChat([]), reflect_with_llm=False)
    MobilityModel(SimConfig(n_ticks=1), policies={"VeloGrid": agent}).run()
    assert agent.log[0]["status"] == "ok" and "tool_calls" not in agent.log[0]


def test_raw_assistant_message_is_sent_back_unchanged():
    raw = {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "extra_content": {"sig": "x"},
           "function": {"name": "evaluate_plan", "arguments": json.dumps({"allocations": allocs()})}}]}
    first = tool_call({"allocations": allocs()})
    first["raw"] = raw
    chat = FakeChat([first, {"content": final_json(), "tool_calls": []}])
    agent, _ = run_with(chat)
    assert agent.log[0]["status"] == "ok"
    assert raw in chat.calls[1][0]  # signature preserved in the second request


def test_bad_request_is_not_retried():
    class E400(Exception):
        status_code = 400
    n = []
    def chat(messages, tools=None):
        n.append(1)
        raise E400("missing thought_signature")
    agent, _ = run_with(chat)
    assert agent.log[0]["status"] == "fallback" and len(n) == 1


def test_compare_options_ranks_grid_and_leaves_model_untouched():
    import time
    m = MobilityModel(SimConfig())
    m.step()
    before = (m.tick, len(m.model_records))
    t0 = time.time()
    r = compare_options_tool(m, "VeloGrid", "{}")
    assert time.time() - t0 < 30
    opts = r["options_ranked_by_avg_profit"]
    assert r["ok"] and len(opts) == 12
    assert [o["avg_profit"] for o in opts] == sorted((o["avg_profit"] for o in opts), reverse=True)
    assert "allocations" in opts[0] and "allocations" not in opts[3]
    assert "_evaluated" not in json.loads(__import__("mobility_sim.tools", fromlist=["x"]).to_tool_message(r))
    assert (m.tick, len(m.model_records)) == before


def test_compare_options_before_entry_and_bad_args():
    m = MobilityModel(SimConfig())  # VeloGrid has no fleet yet
    r = compare_options_tool(m, "VeloGrid", {"fleet_scales": [1.0], "price_changes": [0.0]})
    assert r["ok"] and 400 < r["options_ranked_by_avg_profit"][0]["total_fleet"] < 600
    assert not compare_options_tool(m, "VeloGrid", '{"fleet_scales": "big"}')["ok"]


def test_agent_copies_a_compared_option():
    m0 = MobilityModel(SimConfig())
    best = compare_options_tool(m0, "VeloGrid", {"fleet_scales": [1.0], "price_changes": [0.0]})
    chosen = best["options_ranked_by_avg_profit"][0]["allocations"]
    chat = FakeChat([{"content": "", "tool_calls": [{"id": "c1", "name": "compare_options",
                      "arguments": json.dumps({"fleet_scales": [1.0], "price_changes": [0.0]})}]},
                     {"content": json.dumps({"plan": "p", "rationale": "r", "allocations": chosen}), "tool_calls": []}])
    agent, _ = run_with(chat)
    e = agent.log[0]
    assert e["status"] == "ok" and e["tools_used"] == "compare_options" and e["final_was_evaluated"]
