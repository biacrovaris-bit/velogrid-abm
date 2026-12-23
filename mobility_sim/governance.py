"""Managing Partner + SDG guardrail + Executive Brief (steps 6 and 7).

The ``ManagingPartner`` sits between the LLM strategist and the market:

    strategist (LLMOperatorAgent) --proposed plan--> MANAGING PARTNER --approved plan--> simulation

Every tick it:
1. computes the SDG indicator (Peripheral Access Equity Ratio, see metrics.py) that
   the PROPOSED plan would produce, given the rival's current fleet;
2. GUARDRAIL: if it is below ``equity_threshold``, it rewrites the plan by moving
   vehicles from central hubs to peripheral hubs (in steps of 5% of the fleet,
   proportional to peripheral population) until the threshold is met, then, if
   still needed, adds vehicles in the periphery (never crossing the 750 discount
   threshold); the correction is deterministic, so it is auditable and testable;
3. measures the "price of equity": projected 6-month profit before vs after;
4. writes an ``ExecutiveBrief`` (Pydantic schema with the SDG audit fields). When the
   guardrail fires, an LLM call writes the board-level justification; otherwise a
   template is used (saves API calls);
5. tells the strategist about the override, so it learns from it (memory).

Second guardrail (service level, added after the first multi-run experiment): the
equity ratio is RELATIVE, so a plan that starves centre AND periphery passes it
(Goodhart's law: in 3 of 6 runs the agent learned to run tiny fleets, flood hubs with
riders and earn surge revenue, with waits of 26-60 min at the worst hub). The Managing Partner now also
projects next month's load per hub (what-if, 1 month) and adds vehicles wherever the
load would exceed ``max_load`` subscribers per vehicle capacity (1.5 = about 6 min
of waiting). This protects consumers (SDG 11.2: safe, affordable, accessible transport).

SDGs: primary SDG 11 (target 11.2, accessible transport for all), secondary SDG 10
(reduced inequalities: peripheral hubs are mostly low-income).
"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .llm_backend import extract_json
from .schemas import MarketObservation, NodeAllocation, OperatorDecision
from .tools import simulate_plan


class ExecutiveBrief(BaseModel):
    """Board memo produced every tick (team deliverable: SDG audit inside the schema)."""

    tick: int
    operator: str
    sdg_primary: str = Field("SDG 11 - Sustainable Cities and Communities (target 11.2: accessible transport for all)")
    sdg_secondary: str = Field("SDG 10 - Reduced Inequalities (peripheral, mostly low-income districts)")
    sdg_metric: str = Field("Peripheral Access Equity Ratio (accessible vehicles per resident, periphery / centre)")
    equity_threshold: float
    equity_ratio_proposed: float = Field(..., description="SDG indicator if the strategist's plan were applied")
    equity_ratio_approved: float = Field(..., description="SDG indicator of the plan actually approved")
    guardrail_triggered: bool = Field(..., description="Equity guardrail fired")
    service_max_load: float | None = Field(None, description="Service guardrail: max projected load per hub")
    max_hub_load_proposed: float | None = Field(None, description="Highest projected hub load of the proposed plan")
    max_hub_load_approved: float | None = None
    service_guardrail_triggered: bool = False
    vehicles_added_for_service: int = 0
    action_taken: str
    vehicles_moved_to_periphery: int = 0
    vehicles_added_in_periphery: int = 0
    total_fleet_proposed: int
    total_fleet_approved: int
    peripheral_fleet_proposed: int
    peripheral_fleet_approved: int
    projected_avg_profit_proposed: float | None = Field(None, description="6-month projection, rival unchanged")
    projected_avg_profit_approved: float | None = None
    price_of_equity: float | None = Field(None, description="Projected avg monthly profit given up by the guardrail")
    rationale: str = Field(..., description="Managing Partner's justification for the board")


class _MPText(BaseModel):
    rationale: str


MP_PROMPT = """You are the Managing Partner of {operator}. The strategy team proposed a plan that breaches the
company's SDG guardrails (peripheral equity and/or service level), so you modified it before deployment. Write the justification for the board.

FACTS:
- SDG indicator: Peripheral Access Equity Ratio (1.0 = periphery as well served as the centre).
- Guardrail threshold: {thr:.2f}. Proposed plan: {before:.3f}. Approved plan: {after:.3f}.
- Service guardrail (max load per hub {max_load}): highest projected load {l0} -> {l1}.
- Correction: {action}
- Projected average monthly profit over 6 months: proposed {p0}, approved {p1} (price of equity: {cost}).
- SDGs: primary SDG 11 (target 11.2, accessible transport for all); secondary SDG 10 (reduced inequalities).

Answer ONLY with JSON: {{"rationale": "<3-4 sentences: why the guardrail fired, what changed, the trade-off
between profit and access/service quality for residents, and why it is acceptable>"}}"""


class ManagingPartner:
    def __init__(
        self,
        strategist,
        equity_threshold: float = 0.70,
        llm: Callable[[str], str] | None = None,
        shift_step: float = 0.05,
        max_shift_share: float = 0.5,
        margin: float = 0.01,
        project_profit: bool = True,
        max_load: float | None = 1.5,
        service_rounds: int = 3,
    ):
        self.strategist = strategist
        self.equity_threshold = equity_threshold
        self.llm = llm
        self.shift_step = shift_step
        self.max_shift_share = max_shift_share
        self.margin = margin
        self.project_profit = project_profit
        self.max_load = max_load if max_load and max_load > 0 else None
        self.service_rounds = service_rounds
        self.model = None
        self.briefs: list[ExecutiveBrief] = []

    def bind(self, model) -> "ManagingPartner":
        self.model = model
        if hasattr(self.strategist, "bind"):
            self.strategist.bind(model)
        return self

    # ------------------------------------------------------------------ SDG indicator
    def equity_ratio(self, fleet: dict[str, int], obs: MarketObservation) -> float:
        """Peripheral Access Equity Ratio for ``fleet`` + the rival's current fleet (same formula as metrics.py)."""
        m = self.model
        rival = {n.hub: n.rival_fleet for n in obs.nodes}
        f = np.array([fleet.get(h, 0) + rival.get(h, 0) for h in m.hubs], dtype=float)
        acc = m.A @ f
        per, pop = m.peripheral, m.population
        per_pc = acc[per].sum() / pop[per].sum()
        cen_pc = acc[~per].sum() / pop[~per].sum()
        return float(per_pc / cen_pc) if cen_pc > 0 else float("inf")

    # ------------------------------------------------------------------ guardrail
    def _correct(self, fleet: dict[str, int], obs: MarketObservation) -> tuple[dict[str, int], int, int]:
        m = self.model
        target = self.equity_threshold + self.margin
        hubs = m.hubs
        per = {h for h, i in m.hub_index.items() if m.peripheral[i]}
        pop = {h: float(m.population[i]) for h, i in m.hub_index.items()}
        f = dict(fleet)
        total = sum(f.values())
        central_start = sum(v for h, v in f.items() if h not in per)
        moved = added = 0
        step = max(1, math.ceil(self.shift_step * max(total, 1)))
        per_pop = sum(pop[h] for h in per)

        def give_periphery(k: int) -> None:
            shares = {h: pop[h] / per_pop * k for h in per}
            for h, x in shares.items():
                f[h] = f.get(h, 0) + int(round(x))

        # 1) move vehicles centre -> periphery (keeps the total fleet and its cost)
        while self.equity_ratio(f, obs) < target and moved < self.max_shift_share * central_start:
            central = {h: f[h] for h in hubs if h not in per and f.get(h, 0) > 0}
            ctot = sum(central.values())
            if ctot == 0:
                break
            k = min(step, ctot)
            taken = 0
            for h, v in central.items():
                t = min(v, int(round(k * v / ctot)))
                f[h] -= t
                taken += t
            if taken == 0:
                break
            give_periphery(taken)
            moved += taken
        # 2) still below: add vehicles in the periphery, never crossing the discount threshold
        limit = obs.discount_threshold
        while self.equity_ratio(f, obs) < target and sum(f.values()) + step <= limit:
            give_periphery(step)
            added += step
        return f, moved, added

    def _projected_loads(self, fleet: dict[str, int], price: dict[str, float], obs) -> dict[str, tuple[float, float]]:
        """Next-month (riders, load) per hub if ``fleet`` is deployed (what-if, rival unchanged)."""
        alloc = [NodeAllocation(hub=h, fleet=fleet[h], price=price.get(h, n.my_price))
                 for h, n in ((n.hub, n) for n in obs.nodes)]
        r = simulate_plan(self.model, obs.operator, alloc, horizon=1)
        return {h["hub"]: (h["riders"], h["load"] if h["load"] is not None else 0.0) for h in r["hubs"]}

    def _service_correct(self, fleet, price, obs) -> tuple[dict[str, int], int, float, float]:
        """Add vehicles where projected load > max_load (repeated, since more vehicles attract riders)."""
        f = dict(fleet)
        rpv = obs.riders_per_vehicle
        loads = self._projected_loads(f, price, obs)
        max0 = max(l for _, l in loads.values())
        added = 0
        for _ in range(self.service_rounds):
            over = {h: r for h, (r, l) in loads.items() if l > self.max_load}
            if not over:
                break
            for h, riders in over.items():
                need = math.ceil(riders / (rpv * self.max_load)) - f[h]
                if need > 0:
                    f[h] += need
                    added += need
            loads = self._projected_loads(f, price, obs)
        max1 = max(l for _, l in loads.values())
        return f, added, max0, max1

    # ------------------------------------------------------------------ policy interface
    def decide(self, obs: MarketObservation) -> OperatorDecision:
        proposed = self.strategist.decide(obs)
        if self.model is None:  # not bound: cannot audit, pass through
            return proposed
        fleet0 = {a.hub: a.fleet for a in proposed.allocations}
        for n in obs.nodes:  # hubs the plan omits keep their current fleet
            fleet0.setdefault(n.hub, n.my_fleet)
        price = {a.hub: a.price for a in proposed.allocations}
        eq0 = self.equity_ratio(fleet0, obs)
        per = {h for h, i in self.model.hub_index.items() if self.model.peripheral[i]}

        triggered = eq0 < self.equity_threshold
        fleet1, moved, added = (self._correct(fleet0, obs) if triggered else (fleet0, 0, 0))
        s_added, l0, l1 = 0, None, None
        if self.max_load:
            fleet1, s_added, l0, l1 = self._service_correct(fleet1, price, obs)
            if s_added and self.equity_ratio(fleet1, obs) < self.equity_threshold:  # service fix hurt equity
                fleet1, m2, a2 = self._correct(fleet1, obs)
                moved, added, triggered = moved + m2, added + a2, True
        s_trig = s_added > 0
        eq1 = self.equity_ratio(fleet1, obs)
        approved = OperatorDecision(
            allocations=[NodeAllocation(hub=h, fleet=fleet1[h], price=price.get(h, n.my_price))
                         for h, n in ((n.hub, n) for n in obs.nodes)],
            rationale=proposed.rationale,
        )

        p0 = p1 = None
        if self.project_profit and (triggered or s_trig):
            p0 = simulate_plan(self.model, obs.operator, proposed.allocations)["avg_profit"]
            p1 = simulate_plan(self.model, obs.operator, approved.allocations)["avg_profit"]
        parts = []
        if triggered:
            parts.append(f"moved {moved} vehicles from central to peripheral hubs"
                         + (f" and added {added} vehicles in the periphery" if added else ""))
            if eq1 < self.equity_threshold:
                parts.append("equity threshold still not reached (limited by the 750-vehicle discount rule)")
        if s_trig:
            parts.append(f"added {s_added} vehicles at congested hubs (projected max load {l0:.2f} -> {l1:.2f}, "
                         f"limit {self.max_load:.2f})")
        action = "; ".join(parts) if parts else "plan approved without changes"

        brief = ExecutiveBrief(
            tick=obs.tick, operator=obs.operator, equity_threshold=self.equity_threshold,
            equity_ratio_proposed=round(eq0, 3), equity_ratio_approved=round(eq1, 3),
            guardrail_triggered=triggered, action_taken=action,
            service_max_load=self.max_load, max_hub_load_proposed=None if l0 is None else round(l0, 2),
            max_hub_load_approved=None if l1 is None else round(l1, 2),
            service_guardrail_triggered=s_trig, vehicles_added_for_service=s_added,
            vehicles_moved_to_periphery=moved, vehicles_added_in_periphery=added,
            total_fleet_proposed=sum(fleet0.values()), total_fleet_approved=sum(fleet1.values()),
            peripheral_fleet_proposed=sum(v for h, v in fleet0.items() if h in per),
            peripheral_fleet_approved=sum(v for h, v in fleet1.items() if h in per),
            projected_avg_profit_proposed=p0, projected_avg_profit_approved=p1,
            price_of_equity=(p0 - p1) if (p0 is not None and p1 is not None) else None,
            rationale=self._rationale(obs, triggered or s_trig, eq0, eq1, action, p0, p1, l0, l1),
        )
        self.briefs.append(brief)
        if (triggered or s_trig) and hasattr(self.strategist, "note_override"):
            why = []
            if triggered:
                why.append(f"peripheral equity {eq0:.2f} < {self.equity_threshold:.2f}")
            if s_trig:
                why.append(f"projected hub load {l0:.2f} > {self.max_load:.2f} (riders waiting, surge)")
            self.strategist.note_override(
                f"MANAGING PARTNER OVERRIDE (SDG guardrails): your plan gave {' and '.join(why)}; {action}.", approved)
        if triggered or s_trig:
            approved.rationale = f"[SDG guardrail: {action}] " + proposed.rationale
        return approved

    def _rationale(self, obs, triggered, eq0, eq1, action, p0, p1, l0=None, l1=None) -> str:
        if not triggered:
            svc = f" and projected max hub load {l0:.2f} <= {self.max_load:.2f}" if l0 is not None else ""
            return (f"Equity ratio {eq0:.3f} >= threshold {self.equity_threshold:.2f}{svc}: "
                    "the strategy team's plan is approved unchanged.")
        template = (f"The proposed plan breached an SDG guardrail (equity {eq0:.3f} vs {self.equity_threshold:.2f}"
                    + (f"; max hub load {l0:.2f} vs {self.max_load:.2f}" if l0 is not None else "")
                    + f"). Action: {action}. Equity after correction: {eq1:.3f}.")
        if self.llm is None:
            return template
        cost = f"{p0 - p1:+.0f} EUR/month" if (p0 is not None and p1 is not None) else "not computed"
        try:
            t0 = time.time()
            txt = _MPText.model_validate_json(extract_json(self.llm(MP_PROMPT.format(
                operator=obs.operator, thr=self.equity_threshold, before=eq0, after=eq1, action=action,
                p0=p0, p1=p1, cost=cost, max_load=self.max_load or "off",
                l0="n/a" if l0 is None else f"{l0:.2f}", l1="n/a" if l1 is None else f"{l1:.2f}"))))
            _ = time.time() - t0
            return txt.rationale
        except Exception:
            return template + " (LLM justification unavailable)"

    # ------------------------------------------------------------------ outputs
    def briefs_df(self) -> pd.DataFrame:
        return pd.DataFrame([b.model_dump() for b in self.briefs])

    def __getattr__(self, name):  # expose the strategist's logs (log_df, memory, ...) transparently
        if name in ("strategist",):
            raise AttributeError(name)
        return getattr(self.strategist, name)
