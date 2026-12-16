"""Operator decision policies.

Any object with ``decide(obs: MarketObservation) -> OperatorDecision`` can drive an
operator. This module provides deterministic, non-LLM baselines:

* ``StaticPolicy``    – fixed allocation (useful for tests and counterfactuals).
* ``HeuristicPolicy`` – adaptive rule-based competitor (reacts to load, rival
                        prices and own share). Used as the rival / benchmark for
                        the LLM agent and for the topology sweep.

The LLM agent (agentic layer) implements the same ``OperatorPolicy`` protocol.
"""
from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

from .schemas import MarketObservation, NodeAllocation, OperatorDecision


@runtime_checkable
class OperatorPolicy(Protocol):
    def decide(self, obs: MarketObservation) -> OperatorDecision: ...


class StaticPolicy:
    def __init__(self, fleet: dict[str, int], price: float | dict[str, float]):
        self.fleet = fleet
        self.price = price

    def decide(self, obs: MarketObservation) -> OperatorDecision:
        allocs = []
        for n in obs.nodes:
            p = self.price[n.hub] if isinstance(self.price, dict) else self.price
            allocs.append(NodeAllocation(hub=n.hub, fleet=self.fleet.get(n.hub, 0), price=p))
        return OperatorDecision(allocations=allocs, rationale="static")


class HeuristicPolicy:
    """Adaptive rule-based operator.

    Fleet: target ``riders_per_vehicle * target_load`` expected subscribers per vehicle, where
    expected = own subscribers + a fraction of unserved willing commuters + a
    fraction of the rival's subscribers (contestable demand). Scaled to a fleet budget.

    Price: raise when congested (load > 1.15), cut when idle (load < 0.6) or when
    undercut by the rival while losing subscribers; floor at 1.15 × marginal cost.
    """

    def __init__(
        self,
        fleet_budget: int = 750,
        target_load: float = 1.0,
        capture_unserved: float = 0.35,
        contest_rival: float = 0.15,
        step: float = 0.05,
        avoid_discount_threshold: bool = True,
    ):
        self.fleet_budget = fleet_budget
        self.target_load = target_load
        self.capture_unserved = capture_unserved
        self.contest_rival = contest_rival
        self.step = step
        self.avoid_discount_threshold = avoid_discount_threshold
        self._prev_subs: dict[str, float] = {}

    def decide(self, obs: MarketObservation) -> OperatorDecision:
        budget = self.fleet_budget
        if self.avoid_discount_threshold:
            budget = min(budget, obs.discount_threshold)

        targets: dict[str, float] = {}
        for n in obs.nodes:
            expected = n.my_subscribers + self.capture_unserved * n.unsubscribed_willing + self.contest_rival * n.rival_subscribers
            if expected <= 0:  # entry: seed proportional to potential demand
                expected = 0.15 * n.population
            targets[n.hub] = expected / (obs.riders_per_vehicle * self.target_load)

        total = sum(targets.values())
        scale = min(1.0, budget / total) if total > 0 else 0.0
        fleets = {h: int(math.floor(t * scale)) for h, t in targets.items()}

        allocs = []
        for n in obs.nodes:
            p = n.my_price
            if n.my_load is not None and n.my_load > 1.15:
                p *= 1 + self.step
            elif n.my_load is not None and n.my_load < 0.6:
                p *= 1 - self.step
            prev = self._prev_subs.get(n.hub)
            if prev is not None and n.my_subscribers < prev and n.rival_price < p - 5:
                p *= 1 - self.step
            p = max(1.15 * obs.marginal_cost, min(p, 0.9 * n.a_v))
            allocs.append(NodeAllocation(hub=n.hub, fleet=fleets[n.hub], price=round(p, 2)))
            self._prev_subs[n.hub] = n.my_subscribers

        return OperatorDecision(allocations=allocs, rationale="heuristic: load-based pricing, demand-proportional fleet")


def default_policies() -> dict[str, OperatorPolicy]:
    """Baseline rule-based duopoly: VeloGrid provisions for load 1.0; the legacy incumbent
    MetroMove runs a leaner fleet (target load 1.25) to save costs, which creates congestion."""
    return {
        "VeloGrid": HeuristicPolicy(fleet_budget=750, target_load=1.0),
        "MetroMove": HeuristicPolicy(fleet_budget=750, target_load=1.25),
    }
