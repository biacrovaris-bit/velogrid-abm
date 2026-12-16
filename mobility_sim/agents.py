"""Mesa agents.

CommuterAgent  – rule-based consumer living at a hub. Holds at most one monthly
                 pass (VeloGrid, MetroMove or none). Reviews its choice when
                 (a) its last experience was bad (wait above tolerance or surge),
                 (b) word-of-mouth: the share of friends on another operator
                     reaches its personal threshold (Granovetter), or
                 (c) a small spontaneous review probability.
OperatorAgent  – firm (VeloGrid / MetroMove). Delegates decisions to a policy
                 object implementing ``OperatorPolicy`` (rule-based or LLM).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import mesa

if TYPE_CHECKING:  # pragma: no cover
    from .model import MobilityModel
    from .policies import OperatorPolicy

NONE = "none"


class CommuterAgent(mesa.Agent):
    def __init__(self, model: "MobilityModel", hub: str, wtp: float, wait_tolerance: float, wom_threshold: float):
        super().__init__(model)
        self.hub = hub
        self.wtp = wtp
        self.wait_tolerance = wait_tolerance
        self.wom_threshold = wom_threshold
        self.choice: str = NONE
        self.dissatisfied = False
        self.last_experienced_price: float | None = None
        self._next_choice: str | None = None
        self._cause: str | None = None

    # --- phase 1: decide (on a frozen snapshot of everyone's choices) ---
    def plan(self) -> None:
        m = self.model
        cfg = m.cfg
        friend_share = m.friend_shares(self.unique_id)
        cause = None
        if self.dissatisfied:
            cause = "experience"
        else:
            other_ops = [o for o in m.operator_names if o != self.choice]
            if other_ops and max(friend_share.get(o, 0.0) for o in other_ops) >= self.wom_threshold:
                cause = "word_of_mouth"
            elif m.py_rng.random() < cfg.random_review_prob:
                cause = "random"
        if cause is None:
            self._next_choice, self._cause = self.choice, None
            return

        best, best_u = NONE, (cfg.loyalty_bonus if self.choice == NONE else 0.0)
        for o in m.operator_names:
            svc = m.service[o]
            i = m.hub_index[self.hub]
            if not svc["available"][i]:
                continue
            u = (
                self.wtp
                - svc["eff_price"][i]
                - cfg.wait_cost_per_min * svc["wait"][i]
                + cfg.social_weight * friend_share.get(o, 0.0)
                + (cfg.loyalty_bonus if self.choice == o else 0.0)
            )
            if u > best_u:
                best, best_u = o, u
        self._next_choice, self._cause = best, cause

    # --- phase 2: commit simultaneously ---
    def commit(self) -> None:
        if self._next_choice is not None and self._next_choice != self.choice:
            self.model.log_switch(self, self.choice, self._next_choice, self._cause)
            self.choice = self._next_choice
        self._next_choice = None

    # --- phase 3: experience after the market clears ---
    def experience(self) -> None:
        if self.choice == NONE:
            self.dissatisfied = False
            return
        svc = self.model.service[self.choice]
        i = self.model.hub_index[self.hub]
        wait = svc["wait"][i]
        surged = svc["surge"][i] > self.model.cfg.surge_dissatisfaction
        self.dissatisfied = (wait > self.wait_tolerance) or surged or (not svc["available"][i])
        self.last_experienced_price = float(svc["eff_price"][i])


class OperatorAgent(mesa.Agent):
    def __init__(self, model: "MobilityModel", name: str, marginal_cost: float, policy: "OperatorPolicy"):
        super().__init__(model)
        self.name = name
        self.marginal_cost = marginal_cost
        self.policy = policy
        self.fleet: dict[str, int] = {}
        self.price: dict[str, float] = {}
        self.last_profit = 0.0
        self.invalid_decisions = 0
        self.last_rationale = ""

    @property
    def total_fleet(self) -> int:
        return int(sum(self.fleet.values()))
