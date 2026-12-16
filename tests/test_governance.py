"""Steps 6-7: Managing Partner SDG guardrail and Executive Brief."""
import json

import pytest

from mobility_sim import MobilityModel, NodeAllocation, OperatorDecision, SimConfig
from mobility_sim.governance import ExecutiveBrief, ManagingPartner
from mobility_sim.llm_agent import LLMOperatorAgent
from mobility_sim.metrics import peripheral_access_equity_ratio


class CentreOnly:
    """Strategist that starves the periphery (to trigger the guardrail)."""

    def decide(self, obs):
        return OperatorDecision(allocations=[NodeAllocation(hub=n.hub, fleet=5 if n.peripheral else 90, price=55)
                                             for n in obs.nodes], rationale="centre only")


def run_mp(strategist, thr, ticks=3, llm=None):
    mp = ManagingPartner(strategist, equity_threshold=thr, llm=llm)
    m = MobilityModel(SimConfig(n_ticks=ticks), policies={"VeloGrid": mp})
    mp.bind(m)
    m.run()
    return mp, m


def test_guardrail_fires_and_restores_equity():
    mp, m = run_mp(CentreOnly(), 0.70)
    b = mp.briefs_df()
    assert b.guardrail_triggered.all() and (b.equity_ratio_proposed < 0.70).all()
    assert (b.equity_ratio_approved >= 0.70).all()
    assert (b.peripheral_fleet_approved > b.peripheral_fleet_proposed).all()
    assert (b.total_fleet_approved <= 750).all()
    realised = peripheral_access_equity_ratio(m.hub_df(), m.operator_names)
    assert realised.iloc[1:].min() >= 0.70  # the market really gets the corrected plan
    assert b.price_of_equity.notna().all()


def test_no_trigger_when_threshold_is_low():
    mp, _ = run_mp(CentreOnly(), 0.0)
    b = mp.briefs_df()
    assert not b.guardrail_triggered.any() and (b.vehicles_moved_to_periphery == 0).all()


def test_brief_schema_has_sdg_fields_and_llm_rationale():
    mp, _ = run_mp(CentreOnly(), 0.70, ticks=1, llm=lambda p: json.dumps({"rationale": "board text"}))
    brief = mp.briefs[0]
    assert isinstance(brief, ExecutiveBrief) and brief.rationale == "board text"
    d = brief.model_dump()
    for k in ("sdg_primary", "sdg_secondary", "sdg_metric", "equity_threshold", "guardrail_triggered"):
        assert k in d
    assert "SDG 11" in brief.sdg_primary and "SDG 10" in brief.sdg_secondary


def test_bad_llm_rationale_falls_back_to_template():
    mp, _ = run_mp(CentreOnly(), 0.70, ticks=1, llm=lambda p: "garbage")
    assert "unavailable" in mp.briefs[0].rationale


def test_strategist_is_told_about_the_override():
    def llm(p):
        if "strategy critic" in p:
            return json.dumps({"assessment": "a", "lesson": "l", "strategy_notes": []})
        return json.dumps({"plan": "centre", "rationale": "r",
                           "allocations": [{"hub": h, "fleet": 90 if i < 4 else 5, "price": 55.0}
                                           for i, h in enumerate(HUBS)]})
    agent = LLMOperatorAgent(llm, api_backoff_s=0.0)
    mp, _ = run_mp(agent, 0.70, ticks=2)
    assert "MANAGING PARTNER OVERRIDE" in agent.log[0]["override"]
    assert "MANAGING PARTNER OVERRIDE" in agent.memory[0]["plan"]
    assert mp.log_df() is not None  # strategist logs reachable through the Managing Partner


HUBS = list(MobilityModel(SimConfig(n_ticks=1)).hub_index)


class Shrink:
    """Normal plan, then starves the market from tick 4 (surge-exploitation pattern seen with the LLM)."""

    def decide(self, obs):
        f = 50 if obs.tick < 4 else 4
        return OperatorDecision(allocations=[NodeAllocation(hub=n.hub, fleet=f, price=50) for n in obs.nodes])


def test_service_guardrail_prevents_overload():
    loads = {}
    for ml in (None, 1.5):
        mp = ManagingPartner(Shrink(), equity_threshold=0.70, max_load=ml)
        m = MobilityModel(SimConfig(n_ticks=6), policies={"VeloGrid": mp})
        mp.bind(m)
        m.run()
        loads[ml] = m.hub_df().groupby("tick").VeloGrid_load.max().max()
        b = mp.briefs_df()
        if ml:
            assert b.service_guardrail_triggered.any() and b.vehicles_added_for_service.sum() > 0
            fired = b[b.service_guardrail_triggered]
            assert (fired.max_hub_load_approved < fired.max_hub_load_proposed).all()
            assert (fired.max_hub_load_approved <= 2.0).all()
        else:
            assert "service_guardrail_triggered" in b and not b.service_guardrail_triggered.any()
    assert loads[None] > 5 and loads[1.5] < 2.5
