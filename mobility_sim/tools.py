"""Deterministic tools for the LLM agent (step 5).

Two tools, both built on the same what-if simulator:
* ``compare_options``: tests a grid of fleet sizes x price levels around the current
  plan and returns the best options (with their full allocations, ready to copy);
* ``evaluate_plan``: projects one specific plan written by the LLM (fine-tuning).
Default horizon: 6 months, because commuters switch slowly (growing costs money now
and pays off later; a 2-month view made the agent myopic).

Golden rule from the class: the LLM never does arithmetic or predicts market
outcomes in its head. Instead it calls ``evaluate_plan``: a *what-if simulator*
that copies the current simulation, applies the candidate plan, assumes the rival
keeps its current fleet and prices, runs ``horizon`` ticks forward on the copy and
reports the projected results. The real simulation is never touched.

``TOOL_SPEC`` is the OpenAI/Gemini function-calling schema of the same tool.
"""
from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from .metrics import peripheral_access_equity_ratio
from .policies import StaticPolicy
from .schemas import NodeAllocation

if TYPE_CHECKING:
    from .model import MobilityModel


class EvaluatePlanArgs(BaseModel):
    allocations: list[NodeAllocation] = Field(..., description="Candidate fleet and price for each hub")


TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "evaluate_plan",
        "description": (
            "What-if simulator. Projects what happens if you deploy this fleet/price plan, assuming the rival keeps "
            "its current fleet and prices. Returns projected profit, market share, fleet cost, peripheral equity "
            "ratio, rule warnings (discount threshold, fleet cap) and a per-hub table (riders, load, wait). "
            "Compare it with 'keep last month's plan'. Call it BEFORE giving your final answer; you may call it "
            "several times to compare alternatives. Hubs you omit keep their current fleet and price."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "allocations": {
                    "type": "array",
                    "description": "One entry per hub you want to set",
                    "items": {
                        "type": "object",
                        "properties": {
                            "hub": {"type": "string", "description": "Exact hub name"},
                            "fleet": {"type": "integer", "description": "Vehicles at this hub (0-2000)"},
                            "price": {"type": "number", "description": "Monthly pass price in EUR (5-300)"},
                        },
                        "required": ["hub", "fleet", "price"],
                    },
                }
            },
            "required": ["allocations"],
        },
    },
}


COMPARE_SPEC = {
    "type": "function",
    "function": {
        "name": "compare_options",
        "description": (
            "Tests a grid of alternatives around your current plan: total fleet scaled by each factor in "
            "fleet_scales (vehicles keep their current split across hubs) x every price change in price_changes "
            "(applied to all hub prices). Each option is simulated over the next months assuming the rival keeps its "
            "current fleet and prices. Returns options ranked by average monthly profit, with first/last-month profit, "
            "market share, peripheral equity ratio, rule warnings, and the full allocations of the top 3 so you can "
            "copy one into your answer. Call this FIRST."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "fleet_scales": {"type": "array", "items": {"type": "number"},
                                 "description": "Fleet multipliers, e.g. [0.8, 1.0, 1.25, 1.5] (default)"},
                "price_changes": {"type": "array", "items": {"type": "number"},
                                  "description": "Relative price changes, e.g. [-0.1, 0.0, 0.1] (default)"},
            },
        },
    },
}


class CompareArgs(BaseModel):
    fleet_scales: list[float] = Field(default_factory=lambda: [0.8, 1.0, 1.25, 1.5], max_length=5)
    price_changes: list[float] = Field(default_factory=lambda: [-0.1, 0.0, 0.1], max_length=4)


def _copy_model(model: "MobilityModel") -> "MobilityModel":
    # policies (LLM clients, memories) are not copied: they are replaced below
    memo = {id(op.policy): None for op in model.operators.values()}
    return copy.deepcopy(model, memo=memo)


def simulate_plan(model: "MobilityModel", operator: str, allocations: list[NodeAllocation] | None,
                  horizon: int = 6) -> dict:
    """Project ``horizon`` ticks with ``allocations`` for ``operator`` (None = keep current plan)."""
    sim = _copy_model(model)
    # Fresh random numbers for the projection: the tool is a FORECAST, not a peek at
    # the exact future draws of the real simulation (same seed per tick = reproducible).
    seed = 10_000 + model.tick
    sim.py_rng.seed(seed)
    sim.np_rng = np.random.default_rng(seed)
    sim.random.seed(seed)
    if hasattr(sim, "rng"):
        sim.rng = np.random.default_rng(seed)
    me = sim.operators[operator]
    fleet, price = dict(me.fleet), dict(me.price)
    for a in allocations or []:
        fleet[a.hub], price[a.hub] = a.fleet, a.price
    for name, op in sim.operators.items():  # rival holds its current plan
        op.policy = StaticPolicy(fleet, price) if name == operator else StaticPolicy(dict(op.fleet), dict(op.price))
    start = len(sim.model_records)
    for _ in range(horizon):
        # call the model's own step directly: Mesa's event scheduler may be empty in a
        # copy taken in the middle of a tick (the next step event is not scheduled yet)
        type(sim).step(sim)
    rows = sim.model_records[start:]
    hub_df = sim.hub_df()
    eq = peripheral_access_equity_ratio(hub_df, sim.operator_names)
    last = hub_df[hub_df.tick == sim.tick]
    total_fleet = int(sum(fleet.values()))
    s = sim.service[operator]
    return {
        "profit_per_tick": [round(r[f"{operator}_profit"]) for r in rows],
        "avg_profit": round(float(np.mean([r[f"{operator}_profit"] for r in rows]))),
        "market_share_end": round(float(rows[-1][f"{operator}_share"]), 3),
        "subscribers_end": round(rows[-1][f"{operator}_subscribers"]),
        "total_fleet": total_fleet,
        "fleet_cost_per_tick": round(total_fleet * me.marginal_cost),
        "peripheral_equity_ratio_end": round(float(eq.loc[sim.tick]), 3),
        "warnings": [w for w in (
            f"total fleet {total_fleet} > {sim.cfg.discount_threshold}: {sim.cfg.low_income_discount:.0%} "
            "discount at low-income hubs" if s["discount_on"] else "",
            "combined fleet above the cap: all fleets were cut proportionally" if rows[-1]["cap_binding"] else "",
        ) if w],
        "hubs": [
            {"hub": h["hub"], "fleet": int(h[f"{operator}_fleet"]), "price": round(h[f"{operator}_price"], 1),
             "riders": round(h[f"{operator}_subs"]), "load": None if np.isnan(h[f"{operator}_load"]) else round(h[f"{operator}_load"], 2),
             "rival_riders": round(h[[c for c in h.index if c.endswith("_subs") and not c.startswith(operator)][0]])}
            for _, h in last.iterrows()
        ],
    }


def evaluate_plan_tool(model: "MobilityModel", operator: str, raw_args: str | dict, horizon: int = 6) -> dict:
    """Entry point used by the agent: validates the LLM's arguments, then simulates.

    Returns ``{"ok": True, "plan": ..., "keep_last_plan": ...}`` or ``{"ok": False, "error": ...}``
    (errors are sent back to the LLM so it can fix the call).
    """
    try:
        args = EvaluatePlanArgs.model_validate_json(raw_args) if isinstance(raw_args, str) \
            else EvaluatePlanArgs.model_validate(raw_args)
    except (ValidationError, ValueError) as e:
        return {"ok": False, "error": f"invalid arguments: {str(e)[:300]}"}
    valid = {h.lower(): h for h in model.hubs}
    fixed = []
    for a in args.allocations:
        hub = valid.get(a.hub.strip().lower())
        if hub is None:
            return {"ok": False, "error": f"unknown hub '{a.hub}'. Valid hubs: {', '.join(model.hubs)}"}
        fixed.append(NodeAllocation(hub=hub, fleet=a.fleet, price=a.price))
    plan = simulate_plan(model, operator, fixed, horizon)
    base = simulate_plan(model, operator, None, horizon)
    return {
        "ok": True,
        "plan": plan,
        "keep_last_plan": {k: base[k] for k in ("avg_profit", "market_share_end", "total_fleet",
                                                 "peripheral_equity_ratio_end")},
        "note": f"projection over {horizon} months (profit_per_tick = each month), rival assumed unchanged",
    }


def _base_plan(model: "MobilityModel", operator: str, min_total: int = 50, entry_total: int = 500):
    """Current fleet/price of the operator; before entry, a population-proportional plan."""
    op = model.operators[operator]
    fleet = {h: int(op.fleet.get(h, 0)) for h in model.hubs}
    price = {h: float(op.price.get(h, 0.0)) or 60.0 for h in model.hubs}
    if sum(fleet.values()) < min_total:
        pop = model.population
        fleet = {h: int(round(entry_total * pop[i] / pop.sum())) for h, i in model.hub_index.items()}
    return fleet, price


def compare_options_tool(model: "MobilityModel", operator: str, raw_args: str | dict | None = None,
                         horizon: int = 6, top_k: int = 3) -> dict:
    try:
        if not raw_args:
            args = CompareArgs()
        elif isinstance(raw_args, str):
            args = CompareArgs.model_validate_json(raw_args or "{}")
        else:
            args = CompareArgs.model_validate(raw_args)
    except (ValidationError, ValueError) as e:
        return {"ok": False, "error": f"invalid arguments: {str(e)[:300]}"}
    scales = [x for x in args.fleet_scales if 0.0 < x <= 3.0] or [1.0]
    changes = [x for x in args.price_changes if -0.5 <= x <= 0.5] or [0.0]
    fleet, price = _base_plan(model, operator)
    options = []
    for sc in scales:
        for ch in changes:
            alloc = [NodeAllocation(hub=h, fleet=min(2000, int(round(fleet[h] * sc))),
                                    price=round(min(300.0, max(5.0, price[h] * (1 + ch))), 1)) for h in model.hubs]
            r = simulate_plan(model, operator, alloc, horizon)
            options.append({
                "option": f"fleet x{sc:g}, price {ch:+.0%}", "total_fleet": r["total_fleet"],
                "avg_profit": r["avg_profit"], "first_month_profit": r["profit_per_tick"][0],
                "last_month_profit": r["profit_per_tick"][-1], "market_share_end": r["market_share_end"],
                "peripheral_equity_ratio_end": r["peripheral_equity_ratio_end"], "warnings": r["warnings"],
                "_alloc": alloc, "_proj": r,
            })
    options.sort(key=lambda o: o["avg_profit"], reverse=True)
    out = []
    for i, o in enumerate(options):
        row = {k: v for k, v in o.items() if not k.startswith("_")}
        if i < top_k:
            row["allocations"] = [{"hub": a.hub, "fleet": a.fleet, "price": a.price} for a in o["_alloc"]]
        out.append(row)
    return {
        "ok": True,
        "horizon_months": horizon,
        "assumption": "rival keeps its current fleet and prices (it may react in reality: be prudent)",
        "options_ranked_by_avg_profit": out,
        "_evaluated": [({a.hub: (a.fleet, a.price) for a in o["_alloc"]}, o["_proj"]) for o in options],
    }


def to_tool_message(result: dict) -> str:
    return json.dumps({k: v for k, v in result.items() if not k.startswith("_")}, ensure_ascii=False)
