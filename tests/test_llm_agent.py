"""Offline tests of the LLM agent with fake models (no API calls)."""
import json

import pytest

from mobility_sim import MobilityModel, SimConfig
from mobility_sim.llm_agent import LLMOperatorAgent


def _hubs():
    m = MobilityModel(SimConfig(n_ticks=1))
    return list(m.hub_index)


HUBS = _hubs()


def good(prompt, fleet=50, price=60.0, hubs=None):
    hubs = HUBS if hubs is None else hubs
    return json.dumps({"plan": "test plan", "rationale": "test",
                       "allocations": [{"hub": h, "fleet": fleet, "price": price} for h in hubs]})


def run(llm, ticks=3):
    agent = LLMOperatorAgent(llm, api_backoff_s=0.0)
    model = MobilityModel(SimConfig(n_ticks=ticks), policies={"VeloGrid": agent}).run()
    return agent, model


def test_valid_llm_runs_and_builds_memory():
    agent, model = run(good, ticks=4)
    log = agent.log_df()
    assert (log.status == "ok").all()
    assert len(agent.memory) == 3 and "profit" in agent.memory[0]["lesson"]
    assert "MEMORY" in agent._build_prompt(model.build_observation("VeloGrid"))
    assert model.decisions_df().query("operator=='VeloGrid'").valid.all()


def test_fenced_json_is_accepted():
    agent, _ = run(lambda p: "Sure!\n```json\n" + good(p) + "\n```", ticks=1)
    assert agent.log[0]["status"] == "ok"


def test_missing_and_miscased_hubs_are_repaired():
    def llm(p):
        d = json.loads(good(p, hubs=HUBS[:-2]))
        d["allocations"][0]["hub"] = HUBS[0].upper()
        return json.dumps(d)
    agent, _ = run(llm, ticks=1)
    assert agent.log[0]["status"] == "ok+repaired"
    assert agent.log[0]["repaired_hubs"].split(",") == HUBS[-2:]


def test_retry_with_error_feedback():
    calls = []
    def llm(p):
        calls.append(p)
        return "not json" if len(calls) == 1 else good(p)
    agent, _ = run(llm, ticks=1)
    assert agent.log[0]["status"] == "ok_after_retry" and agent.log[0]["attempts"] == 2
    assert "YOUR PREVIOUS ANSWER WAS INVALID" in calls[1]


@pytest.mark.parametrize("llm", [lambda p: "garbage", lambda p: (_ for _ in ()).throw(RuntimeError("503"))])
def test_fallback_never_crashes(llm):
    agent, model = run(llm, ticks=2)
    assert (agent.log_df().status == "fallback").all()
    assert model.decisions_df().query("operator=='VeloGrid'").valid.all()


def test_unknown_hub_rejected():
    agent, _ = run(lambda p: good(p, hubs=["Atlantis"] + HUBS[1:]), ticks=1)
    assert agent.log[0]["status"] == "fallback" and "unknown hub" in agent.log[0]["error"]


def test_api_error_is_retried_then_succeeds():
    calls = []
    def llm(p):
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("503 high demand")
        return good(p)
    agent, _ = run(llm, ticks=1)
    assert agent.log[0]["status"] == "ok" and len(calls) == 3


def critic_aware(prompt):
    if "strategy critic" in prompt:
        assert "FACTS" in prompt and "market share:" in prompt
        return json.dumps({"assessment": "share fell because rival was cheaper",
                           "lesson": "cut price at central hubs", "strategy_notes": ["match rival price at hubs", "n2"]})
    return good(prompt)


def test_llm_reflection_updates_long_term_memory():
    agent, model = run(critic_aware, ticks=3)
    refl = agent.reflection_df()
    assert len(refl) == 2 and (refl["mode"] == "llm").all() and (refl["status"] == "ok").all()
    assert agent.strategy_notes == ["match rival price at hubs", "n2"]
    assert agent.memory[-1]["lesson"] == "cut price at central hubs"
    prompt = agent._build_prompt(model.build_observation("VeloGrid"))
    assert "STRATEGY NOTES" in prompt and "match rival price at hubs" in prompt


def test_rule_reflection_mode_makes_no_extra_calls():
    calls = []
    def llm(p):
        calls.append(p)
        return good(p)
    agent = LLMOperatorAgent(llm, reflect_with_llm=False, api_backoff_s=0.0)
    MobilityModel(SimConfig(n_ticks=3), policies={"VeloGrid": agent}).run()
    assert len(calls) == 3 and (agent.reflection_df()["mode"] == "rules").all()


def test_bad_critic_output_falls_back_to_rule_lesson():
    agent, _ = run(good, ticks=2)  # critic receives a decision JSON -> invalid reflection
    r = agent.reflection_log[0]
    assert r["status"] == "fallback" and "profit" in r["lesson"]
