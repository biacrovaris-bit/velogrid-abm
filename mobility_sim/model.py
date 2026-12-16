"""MobilityModel — multi-layer ABM of the VeloGrid vs MetroMove market.

Tick loop (1 tick = 1 month)
----------------------------
1. Exogenous events scheduled for this tick fire (shocks, regulator notices).
2. Each operator observes last tick's market (``MarketObservation``) and returns
   an ``OperatorDecision`` (fleet + price per hub). Invalid decisions are logged
   and the previous allocation is kept.
3. Municipal fleet cap is enforced (pro-rata scaling if combined fleet > cap);
   operators above ``discount_threshold`` vehicles must give the low-income discount.
4. Expected service is computed (fleet reachable over transit corridors, load,
   waits, surge).
5. Commuters review their pass (experience / word-of-mouth / random) and choose
   simultaneously.
6. Market clears with the new subscriptions: waits, surge, revenue, profits.
7. Commuters record their experience (dissatisfaction feeds next tick's contagion).
8. Data is recorded (model-level, hub-level, switch events, decisions).

Service model (gravity over the transit graph)
----------------------------------------------
A subscriber at hub v uses vehicles at hub u in proportion to A[v,u]·f_u, where
A is the corridor access matrix (1 for own hub, decaying with travel time for
neighbours). Vehicle load at u = demand pressure / (f_u · riders_per_vehicle);
wait(u) = base_wait · max(1, load)^2. Wait and surge felt at v are the
usage-weighted averages over reachable hubs.

Individual WTP ~ Uniform(0, a_v) ⇒ hub-level linear inverse demand
P_v(Q) = a_v (1 − Q/N_v), consistent with the class Cournot baseline.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Callable

import mesa
import networkx as nx
import numpy as np
import pandas as pd
from pydantic import ValidationError

from .agents import NONE, CommuterAgent, OperatorAgent
from .config import SimConfig
from .network import build_transit_graph, neighbour_access_weights
from .policies import HeuristicPolicy, OperatorPolicy, default_policies
from .schemas import MarketObservation, NodeObservation, OperatorDecision
from .social import build_social_network

MAX_WAIT_MIN = 60.0


class MobilityModel(mesa.Model):
    def __init__(self, cfg: SimConfig | None = None, policies: dict[str, OperatorPolicy] | None = None):
        cfg = cfg or SimConfig()
        try:
            super().__init__(rng=cfg.seed)
        except TypeError:  # older Mesa 3.x
            super().__init__(seed=cfg.seed)
        self.cfg = cfg
        self.py_rng = random.Random(cfg.seed)
        self.np_rng = np.random.default_rng(cfg.seed)
        self.tick = 0

        # ---------- Layer 1: transit graph ----------
        self.G = build_transit_graph(cfg)
        self.hubs: list[str] = list(self.G.nodes)
        self.hub_index = {h: i for i, h in enumerate(self.hubs)}
        access = neighbour_access_weights(self.G, cfg.neighbour_access)
        n = len(self.hubs)
        self.A = np.zeros((n, n))
        for v, row in access.items():
            for u, w in row.items():
                self.A[self.hub_index[v], self.hub_index[u]] = w
        self.low_income = np.array([self.G.nodes[h]["income"] == "low" for h in self.hubs])
        self.peripheral = np.array([self.G.nodes[h]["peripheral"] for h in self.hubs])

        # ---------- Operators ----------
        policies = {**default_policies(), **(policies or {})}
        self.operators: dict[str, OperatorAgent] = {}
        for oc in cfg.operators:
            pol = policies.get(oc.name) or HeuristicPolicy()
            op = OperatorAgent(self, oc.name, oc.marginal_cost, pol)
            op.fleet = self._spread_fleet(oc.initial_fleet)
            op.price = {h: oc.initial_price for h in self.hubs}
            self.operators[oc.name] = op
        self.operator_names = list(self.operators)

        # ---------- Commuters ----------
        weights = np.array([self.G.nodes[h]["population_weight"] for h in self.hubs])
        counts = self._apportion(cfg.n_commuters, weights)
        self.commuters: list[CommuterAgent] = []
        for h, k in zip(self.hubs, counts):
            a_v = self.G.nodes[h]["a_v"]
            for _ in range(k):
                c = CommuterAgent(
                    self,
                    hub=h,
                    wtp=self.py_rng.uniform(0, a_v),
                    wait_tolerance=self.py_rng.uniform(*cfg.wait_tolerance_range),
                    wom_threshold=self.py_rng.uniform(*cfg.wom_threshold_range),
                )
                self.commuters.append(c)
        self.population = np.array(counts, dtype=float) * cfg.agent_scale
        self._by_id = {c.unique_id: c for c in self.commuters}

        # ---------- Layer 2: social network ----------
        self.social = build_social_network(
            {c.unique_id: c.hub for c in self.commuters},
            self.G,
            cfg.friends_per_commuter,
            cfg.p_friend_same_hub,
            cfg.p_friend_adjacent_hub,
            self.py_rng,
            cfg.p_triadic_closure,
        )

        # initial subscriptions (incumbent already in the market)
        for oc in cfg.operators:
            if oc.initial_share <= 0:
                continue
            for c in self.commuters:
                if c.choice == NONE and c.wtp > oc.initial_price + cfg.wait_cost_per_min * cfg.base_wait_min:
                    if self.py_rng.random() < oc.initial_share:
                        c.choice = oc.name

        # ---------- logs ----------
        self.model_records: list[dict] = []
        self.hub_records: list[dict] = []
        self.switch_events: list[dict] = []
        self.decision_log: list[dict] = []
        self._events: dict[int, list[tuple[str, Callable[["MobilityModel"], None] | None]]] = {}
        self._current_events: list[str] = []
        self._snapshot: dict[int, str] = {}
        self.cap_binding = False

        self.service = self._compute_service()
        for op in self.operators.values():
            op.last_profit = self._profit(op)
        self._record()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _apportion(total: int, weights: np.ndarray) -> list[int]:
        raw = total * weights / weights.sum()
        out = np.floor(raw).astype(int)
        for i in np.argsort(-(raw - out))[: total - out.sum()]:
            out[i] += 1
        return out.tolist()

    def _spread_fleet(self, total: int) -> dict[str, int]:
        w = np.array([self.G.nodes[h]["population_weight"] * self.G.nodes[h]["a_v"] for h in self.hubs])
        return dict(zip(self.hubs, self._apportion(total, w))) if total > 0 else {h: 0 for h in self.hubs}

    def add_shock(self, tick: int, message: str, effect: Callable[["MobilityModel"], None] | None = None) -> None:
        """Register an exogenous shock / notice. ``effect(model)`` runs at the start of ``tick``."""
        self._events.setdefault(tick, []).append((message, effect))

    def friend_shares(self, cid: int) -> dict[str, float]:
        friends = list(self.social.neighbors(cid))
        if not friends:
            return {}
        cnt = Counter(self._snapshot.get(f, NONE) for f in friends)
        return {k: v / len(friends) for k, v in cnt.items()}

    def log_switch(self, c: CommuterAgent, old: str, new: str, cause: str | None) -> None:
        self.switch_events.append(
            {"tick": self.tick, "commuter": c.unique_id, "hub": c.hub, "from": old, "to": new, "cause": cause}
        )

    def subscriber_counts(self, op: str) -> np.ndarray:
        s = np.zeros(len(self.hubs))
        for c in self.commuters:
            if c.choice == op:
                s[self.hub_index[c.hub]] += 1
        return s * self.cfg.agent_scale

    # ------------------------------------------------------------------ service
    def _compute_service(self) -> dict[str, dict[str, np.ndarray]]:
        cfg = self.cfg
        out = {}
        for name, op in self.operators.items():
            f = np.array([op.fleet.get(h, 0) for h in self.hubs], dtype=float)
            p = np.array([op.price.get(h, 0.0) for h in self.hubs], dtype=float)
            subs = self.subscriber_counts(name)
            reach = self.A * f[None, :]
            reach_sum = reach.sum(axis=1)
            available = reach_sum > 0
            S = np.divide(reach, reach_sum[:, None], out=np.zeros_like(reach), where=reach_sum[:, None] > 0)
            pressure = subs @ S
            cap = f * cfg.riders_per_vehicle
            load_u = np.divide(pressure, cap, out=np.zeros_like(pressure), where=cap > 0)
            wait_u = np.minimum(MAX_WAIT_MIN, cfg.base_wait_min * np.maximum(1.0, load_u) ** 2)
            if cfg.surge_pricing:
                surge_u = np.minimum(cfg.surge_cap, 1 + cfg.surge_sensitivity * np.maximum(0.0, load_u - 1))
            else:
                surge_u = np.ones_like(load_u)
            wait_v = np.where(available, S @ wait_u, MAX_WAIT_MIN)
            load_v = np.where(available, S @ load_u, np.nan)
            surge_v = np.where(available, S @ surge_u, 1.0)
            disc = op.total_fleet > cfg.discount_threshold
            eff_price = p * surge_v * np.where(self.low_income & disc, 1 - cfg.low_income_discount, 1.0)
            accessible_fleet = self.A @ f
            out[name] = {
                "fleet": f, "price": p, "subs": subs, "available": available, "wait": wait_v,
                "load": load_v, "surge": surge_v, "eff_price": eff_price, "discount_on": disc,
                "accessible_fleet": accessible_fleet,
            }
        return out

    def _profit(self, op: OperatorAgent) -> float:
        s = self.service[op.name]
        revenue = float((s["eff_price"] * s["subs"]).sum())
        return revenue - op.marginal_cost * op.total_fleet

    # ------------------------------------------------------------------ observation / decision
    def build_observation(self, name: str) -> MarketObservation:
        op = self.operators[name]
        rival_name = next(o for o in self.operator_names if o != name)
        rival = self.operators[rival_name]
        me, rv = self.service[name], self.service[rival_name]
        total_subs = sum(self.service[o]["subs"].sum() for o in self.operator_names)
        nodes = []
        for h, i in self.hub_index.items():
            cheapest = min(me["eff_price"][i] if me["available"][i] else np.inf,
                           rv["eff_price"][i] if rv["available"][i] else np.inf)
            if not np.isfinite(cheapest):
                cheapest = min(op.price[h], rival.price[h])
            willing = sum(1 for c in self.commuters if c.hub == h and c.choice == NONE and c.wtp > cheapest)
            shares = [self.service[o]["subs"][i] for o in self.operator_names]
            tot = sum(shares)
            hhi = sum((10000 * (s / tot) ** 2) for s in shares) if tot > 0 else 0.0
            nodes.append(NodeObservation(
                hub=h, population=float(self.population[i]), a_v=self.G.nodes[h]["a_v"],
                income=self.G.nodes[h]["income"], peripheral=bool(self.peripheral[i]),
                low_income_discount_applies=bool(self.low_income[i]),
                betweenness=self.G.nodes[h]["betweenness"],
                my_fleet=int(me["fleet"][i]), my_price=float(me["price"][i]),
                my_effective_price=round(float(me["eff_price"][i]), 2),
                my_subscribers=float(me["subs"][i]),
                my_wait_min=round(float(me["wait"][i]), 2) if me["available"][i] else None,
                my_load=round(float(me["load"][i]), 3) if me["available"][i] else None,
                rival_fleet=int(rv["fleet"][i]), rival_price=float(rv["price"][i]),
                rival_subscribers=float(rv["subs"][i]),
                rival_wait_min=round(float(rv["wait"][i]), 2) if rv["available"][i] else None,
                unsubscribed_willing=willing * self.cfg.agent_scale, hhi=round(hhi, 1),
            ))
        return MarketObservation(
            tick=self.tick, operator=name, rival=rival_name, marginal_cost=op.marginal_cost,
            riders_per_vehicle=self.cfg.riders_per_vehicle, fleet_cap=self.cfg.fleet_cap,
            discount_threshold=self.cfg.discount_threshold, low_income_discount=self.cfg.low_income_discount,
            my_total_fleet=op.total_fleet, rival_total_fleet=rival.total_fleet,
            my_profit_last_tick=round(op.last_profit, 2), rival_profit_last_tick=round(rival.last_profit, 2),
            my_market_share=float(me["subs"].sum() / total_subs) if total_subs else 0.0,
            nodes=nodes, events=list(self._current_events),
        )

    def _apply_decision(self, op: OperatorAgent, decision) -> None:
        valid, error = True, ""
        try:
            if not isinstance(decision, OperatorDecision):
                decision = OperatorDecision.model_validate(decision)
            unknown = [a.hub for a in decision.allocations if a.hub not in self.hub_index]
            if unknown:
                raise ValueError(f"unknown hubs {unknown}")
        except (ValidationError, ValueError, TypeError) as e:
            valid, error = False, str(e)[:300]
        if valid:
            for a in decision.allocations:
                op.fleet[a.hub] = a.fleet
                op.price[a.hub] = a.price
            op.last_rationale = decision.rationale
        else:
            op.invalid_decisions += 1
        self.decision_log.append({
            "tick": self.tick, "operator": op.name, "valid": valid, "error": error,
            "total_fleet": op.total_fleet, "rationale": op.last_rationale if valid else "",
        })

    def _enforce_cap(self) -> None:
        total = sum(op.total_fleet for op in self.operators.values())
        self.cap_binding = total > self.cfg.fleet_cap
        if self.cap_binding:
            scale = self.cfg.fleet_cap / total
            for op in self.operators.values():
                op.fleet = {h: int(np.floor(v * scale)) for h, v in op.fleet.items()}

    # ------------------------------------------------------------------ step
    def step(self) -> None:
        self.tick += 1
        self._current_events = []
        for msg, effect in self._events.get(self.tick, []):
            self._current_events.append(msg)
            if effect:
                effect(self)

        observations = {name: self.build_observation(name) for name in self.operator_names}
        for name, op in self.operators.items():
            try:
                decision = op.policy.decide(observations[name])
            except Exception as e:  # LLM failures must not crash the simulation
                decision = {"error": repr(e)}
            self._apply_decision(op, decision)
        self._enforce_cap()

        self.service = self._compute_service()            # expected service for choices
        self._snapshot = {c.unique_id: c.choice for c in self.commuters}
        commuter_set = self.agents_by_type[CommuterAgent]
        commuter_set.shuffle_do("plan")
        commuter_set.do("commit")

        self.service = self._compute_service()            # market clears
        for op in self.operators.values():
            op.last_profit = self._profit(op)
        commuter_set.do("experience")
        self._record()

    def run(self, n_ticks: int | None = None) -> "MobilityModel":
        for _ in range(n_ticks or self.cfg.n_ticks):
            self.step()
        return self

    # ------------------------------------------------------------------ recording
    def _record(self) -> None:
        cfg = self.cfg
        row = {"tick": self.tick, "topology": cfg.topology, "seed": cfg.seed, "cap_binding": self.cap_binding}
        cs = 0.0
        for c in self.commuters:
            if c.choice != NONE:
                s, i = self.service[c.choice], self.hub_index[c.hub]
                cs += c.wtp - s["eff_price"][i] - cfg.wait_cost_per_min * s["wait"][i]
        row["consumer_surplus"] = cs * cfg.agent_scale
        total_subs = 0.0
        for name, op in self.operators.items():
            s = self.service[name]
            subs = s["subs"].sum()
            total_subs += subs
            revenue = float((s["eff_price"] * s["subs"]).sum())
            row.update({
                f"{name}_fleet": op.total_fleet,
                f"{name}_subscribers": subs,
                f"{name}_mean_price": float(np.average(s["eff_price"], weights=np.maximum(s["subs"], 1e-9))),
                f"{name}_revenue": revenue,
                f"{name}_cost": op.marginal_cost * op.total_fleet,
                f"{name}_profit": revenue - op.marginal_cost * op.total_fleet,
                f"{name}_discount_on": bool(s["discount_on"]),
            })
        for name in self.operator_names:
            row[f"{name}_share"] = row[f"{name}_subscribers"] / total_subs if total_subs else 0.0
        row["served_share"] = total_subs / self.population.sum()
        row["total_welfare"] = row["consumer_surplus"] + sum(row[f"{o}_profit"] for o in self.operator_names)
        ev = [e for e in self.switch_events if e["tick"] == self.tick]
        for cause in ("experience", "word_of_mouth", "random"):
            row[f"switches_{cause}"] = sum(1 for e in ev if e["cause"] == cause)
        row["choice_assortativity"] = self._assortativity()
        self.model_records.append(row)

        for h, i in self.hub_index.items():
            hrow = {"tick": self.tick, "topology": cfg.topology, "seed": cfg.seed, "hub": h,
                    "population": self.population[i], "peripheral": bool(self.peripheral[i]),
                    "income": self.G.nodes[h]["income"], "betweenness": self.G.nodes[h]["betweenness"]}
            for name in self.operator_names:
                s = self.service[name]
                hrow.update({
                    f"{name}_fleet": s["fleet"][i], f"{name}_price": s["price"][i],
                    f"{name}_eff_price": s["eff_price"][i], f"{name}_subs": s["subs"][i],
                    f"{name}_wait": s["wait"][i], f"{name}_load": s["load"][i],
                    f"{name}_accessible_fleet": s["accessible_fleet"][i],
                })
            self.hub_records.append(hrow)

    def _assortativity(self) -> float:
        nx.set_node_attributes(self.social, {c.unique_id: c.choice for c in self.commuters}, "choice")
        try:
            r = nx.attribute_assortativity_coefficient(self.social, "choice")
        except (ZeroDivisionError, ValueError):
            return float("nan")
        return float(r)

    # ------------------------------------------------------------------ outputs
    def model_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.model_records)

    def hub_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.hub_records)

    def switches_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.switch_events, columns=["tick", "commuter", "hub", "from", "to", "cause"])

    def decisions_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.decision_log)
