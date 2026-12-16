"""Integration template for the agentic layer (teammate B).

Shows how an LLM-driven operator plugs into the simulation through the
``OperatorPolicy`` protocol, structured as the agentic loop
Observe -> Recall -> Plan -> Act -> Reflect -> Update.

The LLM backend is injected as a plain callable ``llm(prompt: str) -> str`` so it
works with CrewAI, LangGraph, the class ``llm_config.get_crew_llm()`` or a fake
model for offline testing. Replace ``fake_llm`` with your real call.

Run offline:  python examples/llm_policy_template.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mobility_sim import HeuristicPolicy, MarketObservation, MobilityModel, OperatorDecision, SimConfig  # noqa: E402

SYSTEM = (
    "You are the fleet & pricing strategist of {operator}, an e-scooter operator in Porto-North competing "
    "with {rival}. Each tick you choose, for EVERY hub, a fleet size (vehicles) and a monthly pass price (EUR). "
    "Marginal cost is {c} EUR per vehicle-month. Combined fleet cap: {cap}. Above {thr} vehicles you must give "
    "a {disc:.0%} discount at low-income hubs. Reply ONLY with JSON: "
    '{{"allocations": [{{"hub": str, "fleet": int, "price": float}}, ...], "rationale": str}}'
)


class LLMOperatorPolicy:
    def __init__(self, llm: Callable[[str], str], memory_size: int = 5):
        self.llm = llm
        self.memory: list[dict] = []          # episodic memory: past decisions + outcomes + reflections
        self.memory_size = memory_size
        self.fallback = HeuristicPolicy()     # deterministic safety net if the LLM output is invalid
        self._pending: dict | None = None

    def decide(self, obs: MarketObservation) -> OperatorDecision:
        # REFLECT + UPDATE on the outcome of the previous decision (now observable)
        if self._pending is not None:
            self._pending["profit_after"] = obs.my_profit_last_tick
            self._pending["share_after"] = obs.my_market_share
            self._pending["reflection"] = self._reflect(self._pending)
            self.memory = (self.memory + [self._pending])[-self.memory_size:]

        # OBSERVE + RECALL
        recall = "\n".join(
            f"- tick {m['tick']}: fleet {m['fleet']}, avg price {m['avg_price']:.1f} -> profit "
            f"{m['profit_after']:.0f}, share {m['share_after']:.1%}. Lesson: {m['reflection']}"
            for m in self.memory
        ) or "(no memory yet)"

        # PLAN + ACT
        prompt = (
            SYSTEM.format(operator=obs.operator, rival=obs.rival, c=obs.marginal_cost, cap=obs.fleet_cap,
                          thr=obs.discount_threshold, disc=obs.low_income_discount)
            + "\n\nMARKET:\n" + obs.to_prompt_table() + "\n\nMEMORY:\n" + recall
        )
        try:
            decision = OperatorDecision.model_validate_json(self.llm(prompt))
        except Exception:
            decision = self.fallback.decide(obs)
            decision.rationale = "FALLBACK (invalid LLM output): " + decision.rationale

        self._pending = {
            "tick": obs.tick, "fleet": decision.total_fleet,
            "avg_price": sum(a.price for a in decision.allocations) / max(1, len(decision.allocations)),
            "profit_before": obs.my_profit_last_tick,
        }
        return decision

    def _reflect(self, m: dict) -> str:
        """Cheap deterministic reflection; replace with an LLM critique call if desired."""
        delta = m["profit_after"] - m["profit_before"]
        return "keep direction" if delta >= 0 else "previous move reduced profit; reconsider"


def fake_llm(prompt: str) -> str:
    """Offline stand-in: parses the hub table and returns a valid JSON decision."""
    table = prompt.split("MARKET:\n")[1].split("\n\nMEMORY")[0].splitlines()[2:]
    allocs = []
    for row in table:
        cells = row.split("|")
        if len(cells) < 14:
            continue
        allocs.append({"hub": cells[0], "fleet": 55, "price": 58.0})
    return json.dumps({"allocations": allocs, "rationale": "fake LLM: uniform allocation"})


if __name__ == "__main__":
    model = MobilityModel(SimConfig(n_ticks=6), policies={"VeloGrid": LLMOperatorPolicy(fake_llm)}).run()
    print(model.model_df()[["tick", "VeloGrid_fleet", "VeloGrid_share", "VeloGrid_profit", "MetroMove_profit"]])
    print(model.decisions_df().query("operator == 'VeloGrid'")[["tick", "valid", "rationale"]])
